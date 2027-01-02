import Foundation
import Observation

/// Speaking into the chat box: one button, no setup, words appear as they are said.
///
/// What was heard is always kept. Stopping, pressing Esc, typing, switching
/// chats and errors all leave the text in the draft it was spoken into.
@MainActor
@Observable
final class VoiceInputSession {
    enum Phase: Equatable { case idle, starting, listening, finishing }
    enum Notice: Equatable { case microphoneDenied, nothingHeard, failed, languageUnavailable(String) }

    /// The microphone, as this session uses it.
    struct Microphone {
        var requestAccess: @MainActor () async -> Bool
        /// Starts capture; samples and levels arrive on the audio thread.
        var start: @MainActor (
            _ onSamples: @escaping @Sendable (Data) -> Void,
            _ onLevel: @escaping @Sendable (Float) -> Void
        ) throws -> Void
        var stop: @MainActor () -> Void
    }

    typealias MakeTranscriber = @MainActor (
        @escaping @Sendable (VoiceTranscriptEvent) -> Void
    ) throws -> any VoiceTranscriber

    private(set) var phase: Phase = .idle
    private(set) var notice: Notice?
    /// 0…1, for the meter.
    private(set) var level: Float = 0

    /// The language being downloaded, while it is.
    private(set) var fetching: String?

    var isActive: Bool { phase != .idle }
    let isAvailable: Bool

    private let microphone: Microphone
    private let makeTranscriber: MakeTranscriber
    private let silenceLimit: Duration
    private let finishLimit: Duration
    /// Enough for a language file on a slow connection.
    static let fetchLimit: Duration = .seconds(120)

    private var transcriber: (any VoiceTranscriber)?
    private var recording = 0
    private var read: (() -> String?)?
    private var write: ((String) -> Void)?
    private var base = ""
    private var written = ""
    private var heard = ""
    private var afterFinish: (() -> Void)?
    private var onlyIfHeard = false
    private var pause: (limit: Duration, action: () -> Void)?
    private var deadline: Task<Void, Never>?

    init(
        isAvailable: Bool,
        microphone: Microphone,
        silenceLimit: Duration = .seconds(20),
        finishLimit: Duration = .seconds(10),
        makeTranscriber: @escaping MakeTranscriber
    ) {
        self.isAvailable = isAvailable
        self.microphone = microphone
        self.silenceLimit = silenceLimit
        self.finishLimit = finishLimit
        self.makeTranscriber = makeTranscriber
    }

    /// - Parameters:
    ///   - read: the chat box's text, or nil once it shows another chat. The
    ///     spoken words go after what it holds now.
    ///   - write: replaces the chat box's text.
    ///   - pause: once something was said, that long without a new word
    ///     finishes and runs the action, as pressing Send would.
    func start(
        read: @escaping () -> String?,
        write: @escaping (String) -> Void,
        pause: (limit: Duration, action: () -> Void)? = nil
    ) {
        guard isAvailable, phase == .idle, let draft = read() else { return }
        LiveMicrophoneArbiter.shared.acquire(ownerID: "voice-input-session") { [weak self] in
            self?.cancel()
        }
        recording += 1
        let id = recording
        notice = nil
        phase = .starting
        base = draft
        written = draft
        heard = ""
        level = 0
        self.read = read
        self.write = write
        self.pause = pause
        Task {
            guard await microphone.requestAccess() else {
                if id == recording { end(.microphoneDenied) }
                return
            }
            // Cancelled, or already finished, while the system was asking.
            guard id == recording, phase == .starting else { return }
            open(id)
        }
    }

    private func open(_ id: Int) {
        do {
            let transcriber = try makeTranscriber { [weak self] event in
                Task { @MainActor in self?.receive(event, id) }
            }
            self.transcriber = transcriber
            try microphone.start(
                { [weak self] samples in
                    transcriber.append(samples)
                    Task { @MainActor in self?.samplesArrived(id) }
                },
                { [weak self] level in Task { @MainActor in self?.show(level, id) } }
            )
            expire(after: silenceLimit) { $0.finish() }
        } catch {
            end(.failed)
        }
    }

    /// Stops listening and keeps what was said; `then` runs once the last
    /// words are in, and not at all if they could not be recognized or, with
    /// `onlyIfHeard`, if nothing was said. Finishing again replaces `then`, so
    /// Escape after Send keeps the words without sending them.
    func finish(onlyIfHeard: Bool = false, then: (() -> Void)? = nil) {
        afterFinish = then
        self.onlyIfHeard = onlyIfHeard
        switch phase {
        case .idle, .finishing:
            return
        case .starting where transcriber == nil:
            // Nothing was recorded yet, so there is nothing to wait for.
            let next = self.onlyIfHeard ? nil : afterFinish
            end(nil)
            next?()
        case .starting, .listening:
            phase = .finishing
            microphone.stop()
            transcriber?.finish()
            expire(after: fetching == nil ? finishLimit : Self.fetchLimit) { $0.giveUp() }
        }
    }

    /// Stops at once, without waiting for the last words.
    func cancel() {
        guard isActive else { return }
        end(nil)
    }

    /// The chat box changed. If the user typed, their text wins.
    func draftChanged(to text: String) {
        if isActive, text != written { cancel() }
        if !isActive, text != written { notice = nil }
    }

    func dismissNotice() { notice = nil }

    // MARK: - Events

    private func samplesArrived(_ id: Int) {
        if id == recording, phase == .starting { phase = .listening }
    }

    private func show(_ level: Float, _ id: Int) {
        guard id == recording, phase == .listening else { return }
        // Fall slowly, so the meter follows the voice instead of flickering.
        self.level = max(min(level, 1), self.level * 0.8)
    }

    private func receive(_ event: VoiceTranscriptEvent, _ id: Int) {
        guard id == recording, isActive else { return }
        // Checked in the same step as the write, so words that arrive just
        // after a keystroke or a chat switch cannot overwrite or send anything.
        guard read?() == written else { return cancel() }
        switch event {
        case .text(let text):
            if fetching != nil {
                fetching = nil
                expire(after: phase == .finishing ? finishLimit : silenceLimit) {
                    if $0.phase == .finishing { $0.end(.failed) } else { $0.finish() }
                }
            }
            guard text != heard else { return }
            put(text)
            guard phase != .finishing else { return }
            if let pause, !text.isEmpty {
                expire(after: pause.limit) { $0.finish(then: pause.action) }
            } else {
                expire(after: silenceLimit) { $0.finish() }
            }
        case .finished(let text):
            put(text)
            let next = text.isEmpty && onlyIfHeard ? nil : afterFinish
            end(text.isEmpty && next == nil ? .nothingHeard : nil)
            next?()
        case .fetching(let language):
            fetching = language
            expire(after: Self.fetchLimit) { $0.giveUp() }
        case .unavailable(let language):
            end(.languageUnavailable(language))
        case .failed:
            end(.failed)
        }
    }

    private func giveUp() {
        end(fetching.map(Notice.languageUnavailable) ?? .failed)
    }

    private func put(_ text: String) {
        heard = text
        written = Self.join(base, text)
        write?(written)
    }

    private func end(_ notice: Notice?) {
        recording += 1
        deadline?.cancel()
        deadline = nil
        if transcriber != nil { microphone.stop() }
        transcriber?.cancel()
        transcriber = nil
        read = nil
        write = nil
        afterFinish = nil
        onlyIfHeard = false
        pause = nil
        fetching = nil
        level = 0
        phase = .idle
        LiveMicrophoneArbiter.shared.release(ownerID: "voice-input-session")
        self.notice = notice
    }

    private func expire(after limit: Duration, _ action: @escaping @MainActor (VoiceInputSession) -> Void) {
        deadline?.cancel()
        deadline = Task { [weak self] in
            try? await Task.sleep(for: limit)
            guard !Task.isCancelled, let self else { return }
            action(self)
        }
    }

    /// Spoken words after typed ones: a space between them, except where
    /// Chinese is on either side or the draft already ends in one.
    static func join(_ draft: String, _ spoken: String) -> String {
        guard let last = draft.unicodeScalars.last, let first = spoken.unicodeScalars.first else {
            return draft + spoken
        }
        let tight = CharacterSet.whitespacesAndNewlines.contains(last) || isCJK(last) || isCJK(first)
        return draft + (tight ? "" : " ") + spoken
    }

    private static func isCJK(_ scalar: Unicode.Scalar) -> Bool {
        (0x3000...0x30FF).contains(scalar.value) || (0x3400...0x9FFF).contains(scalar.value)
            || (0xFF00...0xFFEF).contains(scalar.value)
    }
}

extension VoiceInputSession {
    /// The bundled engine and the Mac's microphone.
    static func live(installation: VoiceEngineInstallation? = .bundled) -> VoiceInputSession {
        // SwiftUI builds this value more often than it keeps it, so the audio
        // engine waits for the first recording.
        var recorder: DictationRecorder?
        return VoiceInputSession(
            isAvailable: installation != nil,
            microphone: Microphone(
                requestAccess: { await DictationRecorder.requestMicrophoneAccess() },
                start: { onSamples, onLevel in
                    let microphone = recorder ?? DictationRecorder()
                    recorder = microphone
                    // The microphone light goes out the moment recording ends.
                    microphone.keepWarmInterval = 0
                    microphone.onSamples = onSamples
                    microphone.onLevel = onLevel
                    try microphone.startCapture()
                },
                stop: { recorder?.cancelCapture() }
            )
        ) { onEvent in
            guard let installation else { throw CocoaError(.fileNoSuchFile) }
            return try VoiceHelperTranscriber(
                installation: installation,
                languageHint: VoiceEngineInstallation.languageHint(),
                terms: VoiceEngineInstallation.commonTerms,
                onEvent: onEvent
            )
        }
    }
}
