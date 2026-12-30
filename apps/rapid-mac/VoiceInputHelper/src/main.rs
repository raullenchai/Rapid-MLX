// SPDX-License-Identifier: GPL-3.0-or-later
//! One voice-input recording, as a separate process.
//!
//! stdin: mono 16 kHz little-endian f32 samples; end of file finishes the recording.
//! stdout: one JSON object per line.
//!   {"type":"text","committed":"...","tentative":"..."}  the whole transcript so far
//!   {"type":"need","language":"de","file":"fr-de.tzf"}   waits until that file is in <extra-models-dir>
//!   {"type":"done","text":"..."}                         the final transcript, then exit 0
//!   {"type":"error","message":"..."}                     then exit 1
//!
//! usage: rapid-voice-input <models-dir> <extra-models-dir> <language> [word...]
//! The language (a code from LANGUAGES, or zh-Hans or zh-Hant) is only the first guess: the spoken
//! one is detected from the audio.
//! The words are names and terms to prefer when the audio is close to them.

use std::io::{Read, Write};
use std::os::unix::process::parent_id;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};
use tinyasr::{DEFAULT_CONTEXT_SCORE, Event, Files, Models, Options, Session, Word, lid};

const RATE: usize = tinyasr::SAMPLE_RATE as usize;
/// Seconds of speech at which the language is checked, and how sure an early answer must be to switch.
const CHECKS: [(f32, f32); 3] = [(1.0, 0.9), (2.0, 0.8), (5.0, 0.7)];
/// What can be spoken, as the detector calls it, and the file that recognizes it. Files that are not
/// in the models directory are asked for the first time they are needed.
const LANGUAGES: [(&str, &str); 16] = [
    ("en", "en-ru-uk.tzf"),
    ("zh", "zh.tzf"),
    ("ru", "en-ru-uk.tzf"),
    ("uk", "en-ru-uk.tzf"),
    ("de", "fr-de.tzf"),
    ("fr", "fr-de.tzf"),
    ("ja", "ja.tzf"),
    ("yue", "yue.tzf"),
    ("ko", "ko.tzf"),
    ("es", "en-es-it-pt.tzf"),
    ("it", "en-es-it-pt.tzf"),
    ("pt", "en-es-it-pt.tzf"),
    ("nl", "nl-sv-no-da-is-af.tzf"),
    ("sv", "nl-sv-no-da-is-af.tzf"),
    ("no", "nl-sv-no-da-is-af.tzf"),
    ("da", "nl-sv-no-da-is-af.tzf"),
];

fn json(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn say(line: String) {
    let mut out = std::io::stdout().lock();
    // A closed pipe means the app abandoned the recording: nothing is left to do.
    if writeln!(out, "{line}").and_then(|_| out.flush()).is_err() {
        std::process::exit(0);
    }
}

fn fail(message: &str) -> ! {
    say(format!("{{\"type\":\"error\",\"message\":{}}}", json(message)));
    std::process::exit(1)
}

fn append(text: &mut String, words: &[Word]) {
    for w in words {
        if !w.join && !text.is_empty() && !text.ends_with(char::is_whitespace) && !w.text.starts_with('\n') {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
}

#[derive(Default)]
struct Transcript {
    committed: Vec<Word>,
    partial: Vec<Word>,
}

impl Transcript {
    fn apply(&mut self, events: Vec<Event>) -> bool {
        let mut changed = false;
        for e in events {
            match e {
                Event::Commit(w) => {
                    self.committed.extend(w);
                    self.partial.clear();
                }
                Event::Replace(w) => {
                    self.committed = w;
                    self.partial.clear();
                }
                Event::Partial { open, tail } => self.partial = open.into_iter().chain(tail).collect(),
                Event::Eou { .. } => continue,
            }
            changed = true;
        }
        changed
    }
    fn text(&self) -> String {
        let mut t = String::new();
        append(&mut t, &self.committed);
        t
    }
    fn report(&self) {
        let committed = self.text();
        let mut all = committed.clone();
        append(&mut all, &self.partial);
        let tentative = &all[committed.len()..];
        say(format!("{{\"type\":\"text\",\"committed\":{},\"tentative\":{}}}", json(&committed), json(tentative)));
    }
}

struct Library {
    bundled: PathBuf,
    extra: PathBuf,
}

impl Library {
    fn path(&self, lang: &str) -> (&'static str, Option<PathBuf>) {
        let file = LANGUAGES.iter().find(|l| l.0 == lang).map_or(LANGUAGES[0].1, |l| l.1);
        (file, [&self.bundled, &self.extra].map(|d| d.join(file)).into_iter().find(|p| p.exists()))
    }

    fn has(&self, lang: &str) -> bool {
        self.path(lang).1.is_some()
    }

    /// The file for `lang`, once the app has put it there. What is said meanwhile queues up.
    fn get(&self, lang: &str) -> PathBuf {
        if let (_, Some(path)) = self.path(lang) {
            return path;
        }
        say(format!("{{\"type\":\"need\",\"language\":{},\"file\":{}}}", json(lang), json(self.path(lang).0)));
        let app = parent_id();
        loop {
            std::thread::sleep(Duration::from_millis(50));
            if let (_, Some(path)) = self.path(lang) {
                return path;
            }
            if parent_id() != app {
                std::process::exit(0);
            }
        }
    }
}

fn load(file: &Path, vad: &[u8]) -> Result<Models, String> {
    let asr = std::fs::read(file).map_err(|e| format!("speech model: {e}"))?;
    let mut m = Models::load(Files { asr: &asr, vad })?;
    m.set_threads(4);
    Ok(m)
}

fn options() -> Options {
    let t = Instant::now();
    Options { clock: Some(Box::new(move || t.elapsed().as_secs_f64())), ..Options::default() }
}

struct Input {
    rx: Receiver<Vec<f32>>,
    heard: Vec<f32>,
    ended: bool,
}

impl Input {
    /// Waits for audio, then takes everything that has queued up. Returns where the new samples start.
    fn next(&mut self) -> usize {
        let from = self.heard.len();
        match self.rx.recv() {
            Ok(x) => self.heard.extend(x),
            Err(_) => self.ended = true,
        }
        while let Ok(x) = self.rx.try_recv() {
            self.heard.extend(x);
        }
        from
    }
}

fn read_stdin() -> Receiver<Vec<f32>> {
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        let mut stdin = std::io::stdin().lock();
        let (mut buf, mut have) = ([0u8; 16384], 0);
        loop {
            let n = match stdin.read(&mut buf[have..]) {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            have += n;
            let whole = have / 4 * 4;
            let x = buf[..whole]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .map(|v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 })
                .collect();
            buf.copy_within(whole..have, 0);
            have -= whole;
            if tx.send(x).is_err() {
                break;
            }
        }
    });
    rx
}

struct Detector {
    model: lid::Model,
    step: usize,
}

impl Detector {
    /// Whether anything was said, however short.
    fn heard_speech(&mut self, heard: &[f32]) -> bool {
        self.model.speech(lid::first_30s(heard, RATE as u32)).is_some_and(|s| !s.is_empty())
    }

    /// The language when a check is due and the answer is sure enough; at the end, whatever is likeliest.
    fn check(&mut self, heard: &[f32], ended: bool) -> Option<&'static str> {
        let Some(&(seconds, sure)) = CHECKS.get(self.step) else { return None };
        if !ended && heard.len() < (seconds * RATE as f32) as usize {
            return None;
        }
        let speech = self.model.speech(lid::first_30s(heard, RATE as u32))?;
        let spoken = speech.len() as f32 / RATE as f32;
        if spoken < if ended { 0.4 } else { seconds } {
            return None;
        }
        self.step += 1;
        let (lang, p) = self.model.detect(&speech, &LANGUAGES.map(|l| l.0))?;
        if p < if ended { 0.6 } else { sure } {
            return None;
        }
        LANGUAGES.iter().map(|l| l.0).find(|l| *l == lang)
    }
}

/// What the recognizer calls a language.
fn spelling<'a>(lang: &'a str, chinese: &'a str) -> &'a str {
    match lang {
        "zh" => chinese,
        "no" => "no-Bokmål",
        _ => lang,
    }
}

/// What to try when `lang` gave no text: the user's own language, or else English or Chinese.
fn second(lang: &str, own: &'static str) -> &'static str {
    match lang {
        _ if lang != own => own,
        "en" => "zh",
        _ => "en",
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, extra, hint, words @ ..] = args.as_slice() else {
        fail("usage: rapid-voice-input <models-dir> <extra-models-dir> <language> [word...]")
    };
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    let dir = PathBuf::from(dir);
    let library = Library { bundled: dir.clone(), extra: PathBuf::from(extra) };
    let mut input = Input { rx: read_stdin(), heard: Vec::new(), ended: false };

    let chinese = if hint == "zh-Hant" || hint == "yue" { "zh-Hant" } else { "zh-Hans" };
    // A guess is not worth a download.
    let own = LANGUAGES
        .iter()
        .map(|l| l.0)
        .find(|l| *l == hint.strip_suffix("-Hans").or(hint.strip_suffix("-Hant")).unwrap_or(hint))
        .filter(|l| library.has(l))
        .unwrap_or("en");
    let mut lang = own;

    let vad = std::fs::read(dir.join("silero_vad.onnx")).unwrap_or_else(|e| fail(&format!("voice detector: {e}")));
    let tinylid = std::fs::read(dir.join("tinylid.bin")).unwrap_or_else(|e| fail(&format!("language detector: {e}")));
    let mut detector = Detector { model: lid::Model::from_bytes(&tinylid).unwrap_or_else(|e| fail(e)), step: 0 };
    detector.model.set_vad(&vad).unwrap_or_else(|e| fail(e));
    detector.model.set_threads(4);

    let mut retried = false;
    // Each turn of this loop recognizes in one language; a switch starts over on everything heard so far.
    'language: loop {
        let file = library.get(lang);
        let models = load(&file, &vad).unwrap_or_else(|e| {
            // A downloaded file that was damaged since: ask for it once more.
            if !file.starts_with(&library.extra) || std::fs::remove_file(&file).is_err() {
                fail(&e);
            }
            load(&library.get(lang), &vad).unwrap_or_else(|e| fail(&e))
        });
        let mut session = Session::new(&models, spelling(lang, chinese), options()).unwrap_or_else(|e| fail(&e));
        session.set_context_phrases(&words, DEFAULT_CONTEXT_SCORE);
        let mut transcript = Transcript::default();
        let mut from = 0;
        loop {
            if from == input.heard.len() && !input.ended {
                from = input.next();
            }
            if let Some(found) = detector.check(&input.heard, input.ended) {
                if !retried && found != lang {
                    lang = found;
                    continue 'language;
                }
            }
            if transcript.apply(session.push(&input.heard[from..])) && !input.ended {
                transcript.report();
            }
            from = input.heard.len();
            if input.ended {
                transcript.apply(session.finish());
                // A word or two is too short to detect the language from: no text means the wrong one was tried.
                if !retried && transcript.text().trim().is_empty() && detector.heard_speech(&input.heard) {
                    retried = true;
                    lang = second(lang, own);
                    continue 'language;
                }
                say(format!("{{\"type\":\"done\",\"text\":{}}}", json(transcript.text().trim())));
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, join: bool) -> Word {
        Word { text: text.into(), start: 0.0, end: 0.0, join }
    }

    #[test]
    fn joins_chinese_and_spaces_english() {
        let mut t = String::new();
        append(&mut t, &[word("看", false), word("下", true), word("PR", false), word("review", false)]);
        assert_eq!(t, "看下 PR review");
    }

    #[test]
    fn tries_the_users_language_before_giving_up() {
        assert_eq!(second("de", "en"), "en");
        assert_eq!(second("en", "de"), "de");
        assert_eq!(second("en", "en"), "zh");
        assert_eq!(second("zh", "zh"), "en");
        assert_eq!(second("de", "de"), "en");
    }

    #[test]
    fn spells_languages_as_the_recognizer_does() {
        assert_eq!(["zh", "no", "de"].map(|l| spelling(l, "zh-Hant")), ["zh-Hant", "no-Bokmål", "de"]);
    }

    #[test]
    fn escapes_json() {
        assert_eq!(json("a\"b\\c\n\u{1}"), "\"a\\\"b\\\\c\\n\\u0001\"");
    }

    #[test]
    fn a_commit_replaces_the_partial() {
        let mut t = Transcript::default();
        assert!(t.apply(vec![Event::Partial { open: vec![word("helo", false)], tail: vec![] }]));
        assert_eq!(t.text(), "");
        assert!(t.apply(vec![Event::Commit(vec![word("hello", false)])]));
        assert_eq!((t.text().as_str(), t.partial.len()), ("hello", 0));
        assert!(!t.apply(vec![Event::Eou { at: 0.0, p: 1.0 }]));
    }
}
