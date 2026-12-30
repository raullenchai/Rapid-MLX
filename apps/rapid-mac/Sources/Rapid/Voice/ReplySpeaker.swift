import AVFoundation
import Observation

/// Reads one reply aloud with the Mac's own voices: no download, no model
/// memory, and it works with the model stopped.
@MainActor
@Observable
final class ReplySpeaker {
    /// Speaks passages in order, then calls `onFinish` once; not after `stop`.
    @MainActor
    protocol Engine: AnyObject {
        func speak(_ passages: [ReplySpeechText.Passage], onFinish: @escaping @MainActor () -> Void)
        func stop()
    }

    /// The reply being read.
    private(set) var messageID: UUID?
    @ObservationIgnored private var engine: (any Engine)?
    @ObservationIgnored private let makeEngine: @MainActor () -> any Engine

    init(makeEngine: @escaping @MainActor () -> any Engine = { SystemSpeechEngine() }) {
        self.makeEngine = makeEngine
    }

    /// Starts this reply, replacing any other, or stops it if it is the one
    /// being read.
    func toggle(_ id: UUID, text: String) {
        let wasReading = messageID == id
        stop()
        guard !wasReading else { return }
        var passages = ReplySpeechText.passages(from: text)
        if passages.isEmpty {
            passages = [.init(text: String(localized: "This reply has nothing to read aloud."), language: nil)]
        }
        let engine = engine ?? makeEngine()
        self.engine = engine
        messageID = id
        engine.speak(passages) { [weak self] in
            if self?.messageID == id { self?.messageID = nil }
        }
    }

    func stop() {
        guard messageID != nil else { return }
        messageID = nil
        engine?.stop()
    }
}

private final class SystemSpeechEngine: NSObject, ReplySpeaker.Engine, AVSpeechSynthesizerDelegate {
    private let synthesizer = AVSpeechSynthesizer()
    private var last: ObjectIdentifier?
    private var onFinish: (@MainActor () -> Void)?

    override init() {
        super.init()
        synthesizer.delegate = self
    }

    func speak(_ passages: [ReplySpeechText.Passage], onFinish: @escaping @MainActor () -> Void) {
        let utterances = passages.map { passage in
            let utterance = AVSpeechUtterance(string: passage.text)
            utterance.voice = passage.language.flatMap(Self.voice)
            utterance.postUtteranceDelay = 0.15
            return utterance
        }
        self.onFinish = onFinish
        last = utterances.last.map(ObjectIdentifier.init)
        utterances.forEach(synthesizer.speak)
    }

    func stop() {
        last = nil
        onFinish = nil
        synthesizer.stopSpeaking(at: .immediate)
    }

    /// The Mac's voice for the language, or a better one the user installed.
    private static func voice(for language: String) -> AVSpeechSynthesisVoice? {
        let code = switch language {
        case "zh-Hans": "zh-CN"
        case "zh-Hant": "zh-TW"
        default: Locale.preferredLanguages.first { $0.hasPrefix(language + "-") }
            // The system answers plain "fr" with the Canadian voice.
            ?? (language == "fr" ? "fr-FR" : language)
        }
        guard let standard = AVSpeechSynthesisVoice(language: code) else { return nil }
        return AVSpeechSynthesisVoice.speechVoices()
            .filter { $0.language == standard.language && $0.quality.rawValue > standard.quality.rawValue }
            .max { $0.quality.rawValue < $1.quality.rawValue } ?? standard
    }

    nonisolated func speechSynthesizer(_: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        let finished = ObjectIdentifier(utterance)
        Task { @MainActor in
            guard finished == last else { return }
            last = nil
            let done = onFinish
            onFinish = nil
            done?()
        }
    }
}
