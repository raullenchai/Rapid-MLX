import Foundation

/// "Copy a report": what a person can paste into an issue so a "does not
/// work" report arrives with evidence. It never holds a key, the text of a
/// request, or anything seen on screen:
///
/// - facts are settings and states the app already shows (versions, mode,
///   provider and model name, which grants are on, whether a key is saved);
/// - the last task is its state, mode, step count and duration, never its
///   title (the title is the request);
/// - from the brain logs only an allowlist of line shapes is kept (startup,
///   task status, provider and push-to-talk errors, Python tracebacks), each
///   with keys redacted, quoted text blanked and the home folder shortened.
///   A finished task's summary (model text about the screen) is dropped.
///   Every other line is counted, not copied.
public enum DiagnosticReport {
    public struct Facts: Equatable, Sendable {
        public var appVersion: String
        public var macOS: String
        public var macModel: String
        public var mode: String
        public var captureMode: String
        public var provider: String
        public var model: String
        /// "saved", "missing" or "not-needed".
        public var modelKey: String
        public var brain: String
        public var permissions: InputReadiness.Permissions
        public var lastTask: LastTask?
        /// The problem the app showed last (its own words), if any.
        public var lastProblem: String?
        /// Current capture hold/failure as observed by this process.
        public var captureProblem: String?

        public init(appVersion: String, macOS: String, macModel: String, mode: String, captureMode: String,
                    provider: String, model: String, modelKey: String, brain: String,
                    permissions: InputReadiness.Permissions, lastTask: LastTask? = nil, lastProblem: String? = nil,
                    captureProblem: String? = nil) {
            self.appVersion = appVersion
            self.macOS = macOS
            self.macModel = macModel
            self.mode = mode
            self.captureMode = captureMode
            self.provider = provider
            self.model = model
            self.modelKey = modelKey
            self.brain = brain
            self.permissions = permissions
            self.lastTask = lastTask
            self.lastProblem = lastProblem
            self.captureProblem = captureProblem
        }
    }

    public struct LastTask: Equatable, Sendable {
        public var state: String
        public var mode: String
        public var steps: Int
        public var seconds: Double

        public init(state: String, mode: String, steps: Int, seconds: Double) {
            self.state = state
            self.mode = mode
            self.steps = steps
            self.seconds = seconds
        }
    }

    /// What the user is told before copying.
    public static let contents = "Copies the app and macOS versions, mode, model name, which permissions are on, "
        + "whether a key is saved, the last task's state, and error lines from the brain logs, for a GitHub issue. "
        + "No keys, no request text and nothing seen on screen."

    /// Lines kept from each log, newest last.
    public static let logLines = 200
    static let lineLimit = 300

    /// The report as plain text. `logs` are (file name, contents), current
    /// first. `secrets` are the saved keys, removed wherever they appear.
    public static func text(_ f: Facts, logs: [(name: String, text: String)], secrets: [String],
                            home: String = NSHomeDirectory()) -> String {
        func clean(_ s: String) -> String { scrub(s, secrets: secrets, home: home) }
        var out = ["Freefall report (no keys, no request text, no screen content)", ""]
        out.append("App: \(f.appVersion)")
        out.append("macOS: \(f.macOS)")
        out.append("Mac: \(f.macModel)")
        out.append("Mode: \(f.mode), capture: \(f.captureMode)")
        out.append("Model: \(clean(f.provider)) / \(clean(f.model)), key: \(f.modelKey)")
        out.append("Brain: \(clean(withoutURLSecrets(f.brain)))")
        let p = f.permissions
        out.append("Screen Recording: preflight \(onOff(p.screenRecording)), frames seen \(yesNo(p.screenFramesSeen))")
        out.append("Accessibility: \(onOff(p.accessibility))")
        out.append("Microphone: \(p.microphone.rawValue)")
        if let t = f.lastTask {
            out.append(String(format: "Last task: %@, %@ mode, %d steps, %.1f s", t.state, t.mode, t.steps, t.seconds))
        }
        if let problem = f.captureProblem { out.append("Current capture problem: \(clean(problem))") }
        if let problem = f.lastProblem, problem != f.captureProblem {
            out.append("Last problem shown (may be historical): \(clean(problem))")
        }
        for log in logs {
            let kept = safeLines(log.text, secrets: secrets, home: home)
            out.append("")
            out.append("--- \(log.name): \(kept.lines.count) lines kept, \(kept.left) left out ---")
            out.append(contentsOf: kept.lines)
        }
        return out.joined(separator: "\n") + "\n"
    }

    /// The allowlisted lines of one log (the last `logLines`), and how many
    /// other lines were left out.
    public static func safeLines(_ text: String, secrets: [String], home: String = NSHomeDirectory(),
                                 limit: Int = logLines) -> (lines: [String], left: Int) {
        var kept: [String] = []
        var left = 0
        var inTraceback = false
        for raw in text.split(separator: "\n", omittingEmptySubsequences: true).map(String.init) {
            let line = raw.trimmingCharacters(in: CharacterSet(charactersIn: "\r"))
            if line.hasPrefix("Traceback (most recent call last)") {
                inTraceback = true
                kept.append(line)
                continue
            }
            if inTraceback {
                if line.hasPrefix(" ") || line.hasPrefix("\t") {
                    kept.append(scrub(line, secrets: secrets, home: home))  // frames and source lines
                    continue
                }
                inTraceback = false
                kept.append(scrub(line, secrets: secrets, home: home))  // the exception itself
                continue
            }
            if let safe = allowed(line) {
                kept.append(scrub(safe, secrets: secrets, home: home))
            } else {
                left += 1
            }
        }
        if kept.count > limit {
            left += kept.count - limit
            kept = Array(kept.suffix(limit))
        }
        return (kept, left)
    }

    /// The line to keep (maybe shortened), or nil to leave it out.
    static func allowed(_ line: String) -> String? {
        // "task 3 done: <summary>": the summary is the model's words about
        // the screen. Keep the status only. Other statuses keep their message
        // up to its first ": " ("task 3 stopped: Task stopped"): what follows
        // ("Task stopped: <summary>", an error's echoed body) can carry model
        // or instruction text. A colon inside a word (a model spec such as
        // openai:gpt-6-luna) is not a separator.
        if let m = line.firstMatch(of: #/^task (\S+) (\w+)(?:: (.*))?$/#) {
            let head = "task \(m.1) \(m.2)"
            guard m.2 != "done", let message = m.3.map(String.init) else { return head }
            let first = message.range(of: ": ").map { String(message[..<$0.lowerBound]) } ?? message
            let kept = first.trimmingCharacters(in: .whitespaces)
            return kept.isEmpty ? head : "\(head): \(kept)"
        }
        let prefixes = ["brain listening", "freefall ", "provider ", "push to talk:", "refused ", "Could not ",
                        "WARNING", "ERROR", "error:", "warning:"]
        if prefixes.contains(where: { line.hasPrefix($0) }) { return line }
        if line.firstMatch(of: #/^[A-Za-z_][\w.]*(Error|Exception|Warning|Exit|Interrupt)\b/#) != nil { return line }
        return nil
    }

    /// Keys out, quoted text blanked (a typed line or a title in quotes),
    /// the home folder shortened, one line at most `lineLimit` characters.
    /// Traceback `File "..."` paths keep their path.
    public static func scrub(_ line: String, secrets: [String], home: String = NSHomeDirectory()) -> String {
        var t = BrainLaunch.redact(line, secrets: secrets)
        if !home.isEmpty, home != "/" { t = t.replacingOccurrences(of: home, with: "~") }
        let isFrame = t.trimmingCharacters(in: .whitespaces).hasPrefix("File \"")
        if !isFrame { t = blankQuotes(t) }
        return t.count > lineLimit ? String(t.prefix(lineLimit - 1)) + "…" : t
    }

    /// Quoted text blanked, escaped quotes included (`"a \"b\" c"` is one
    /// string), and an unclosed quote blanks to the end of the line, so a
    /// cut-off typed line never leaks its tail.
    static func blankQuotes(_ line: String) -> String {
        var t = line
        t = t.replacingOccurrences(of: #""(?:[^"\\]|\\.?)*(?:"|$)"#, with: "\"…\"", options: .regularExpression)
        t = t.replacingOccurrences(of: #"“[^”]*(?:”|$)"#, with: "“…”", options: .regularExpression)
        t = t.replacingOccurrences(of: #"(^|[\s(\[=:])'(?:[^'\\]|\\.?)*(?:'|$)"#, with: "$1'…'",
                                   options: .regularExpression)
        return t
    }

    /// Every ws, wss, http or https URL in `text` (up to a space, quote or
    /// bracket) with its user and password and its whole query and fragment
    /// cut: a brain URL can carry a token
    /// in any query key (`?t=`, not only the names `BrainLaunch.redact`
    /// knows) or as `user:password@`. Scheme, host, port and path stay.
    public static func withoutURLSecrets(_ text: String) -> String {
        guard let re = try? NSRegularExpression(pattern: #"(?i)\b(?:wss?|https?)://[^\s"'<>()]*"#) else { return text }
        var out = text
        for m in re.matches(in: text, range: NSRange(text.startIndex..., in: text)).reversed() {
            guard let r = Range(m.range, in: out) else { continue }
            out.replaceSubrange(r, with: addressOnly(String(out[r])))
        }
        return out
    }

    /// `scheme://user:password@host:port/path?query#fragment` as
    /// `scheme://host:port/path`. The userinfo is cut first, through the
    /// last @ in the URL: a raw ?, # or / in a hand-typed password would end
    /// a shorter reading early and leave part of it. An @ later in a path or
    /// query also counts, so such a URL shows less of itself, never a
    /// password.
    static func addressOnly(_ url: String) -> String {
        guard let sep = url.range(of: "://") else { return url }
        let scheme = url[..<sep.upperBound]
        var rest = url[sep.upperBound...]
        if let at = rest.lastIndex(of: "@") { rest = rest[rest.index(after: at)...] }
        if let cut = rest.firstIndex(where: { $0 == "?" || $0 == "#" }) { rest = rest[..<cut] }
        return String(scheme) + rest
    }

    static func onOff(_ b: Bool) -> String { b ? "on" : "off" }
    static func yesNo(_ b: Bool) -> String { b ? "yes" : "no" }
}
