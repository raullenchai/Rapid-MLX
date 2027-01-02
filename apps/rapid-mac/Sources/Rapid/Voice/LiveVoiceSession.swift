import Foundation
import Observation

/// Local fast-path safety commands recognized directly on partial/final voice
/// transcripts without waiting for a local LLM round trip.
enum LiveVoiceFastCommand: Equatable, Sendable {
    case pause
    case interrupt

    private static let pausePhrases: Set<String> = [
        "stop", "pause", "halt", "abort", "freeze", "cancel",
        "stop it", "stop now", "pause it",
        "停", "停止", "暂停", "别动", "停下", "停下来", "取消",
    ]

    private static let interruptPhrases: Set<String> = [
        "wait", "hold on", "one second", "hang on", "wait a second",
        "等等", "等一下", "等会儿", "先等等",
    ]

    static func match(_ raw: String) -> LiveVoiceFastCommand? {
        let trimmed = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .trimmingCharacters(in: .punctuationCharacters)
        guard !trimmed.isEmpty, trimmed.count <= 24 else { return nil }
        if pausePhrases.contains(trimmed) { return .pause }
        if interruptPhrases.contains(trimmed) { return .interrupt }
        return nil
    }
}

/// Continuous voice pipeline for Live Voice CUA.
///
/// Reuses the existing bundled `VoiceTranscriber` subprocess boundary
/// (one fresh helper process per spoken utterance so memory stays bounded and
/// the GPL-3.0-or-later `VoiceInputHelper` binary remains untouched) while
/// adding Swift-side speech-onset barge-in, recording-generation guards,
/// echo-safe `ReplySpeaker` coordination, and fast local stop/wait handling.
@MainActor
@Observable
final class LiveVoiceSession {
    enum Phase: Equatable, Sendable {
        case off
        case listening
        case speakingToAgent
        case transcribing
        case muted
        case unavailable(String)
    }

    struct CaptureDriver {
        var requestAccess: @MainActor () async -> Bool
        var start: @MainActor (
            _ onVADEvent: @escaping @Sendable (LiveVoiceVAD.Output) -> Void,
            _ onLevel: @escaping @Sendable (Float) -> Void
        ) throws -> Void
        var stop: @MainActor () -> Void
        var setSuppressOnset: @MainActor (Bool) -> Void
        var setMuted: @MainActor (Bool) -> Void
        var outputRoute: @MainActor () -> LiveVoiceAudioRoute
    }

    typealias MakeTranscriber = @MainActor (
        @escaping @Sendable (VoiceTranscriptEvent) -> Void
    ) throws -> any VoiceTranscriber

    private(set) var phase: Phase = .off
    private(set) var partialTranscript: String = ""
    private(set) var level: Float = 0
    private(set) var audioRoute: LiveVoiceAudioRoute = .unknown
    private(set) var isMuted: Bool = false
    private(set) var isAssistantSpeaking: Bool = false
    /// Echo-safe default: duplex barge-in is enabled automatically only on
    /// qualified headphone/external routes unless the user overrides it.
    var allowDuplexOverride: Bool = false {
        didSet { updateEchoSuppression() }
    }

    var isDuplexBargeInEnabled: Bool {
        allowDuplexOverride || audioRoute.supportsDuplexBargeInByDefault
    }

    var isActive: Bool {
        switch phase {
        case .listening, .speakingToAgent, .transcribing, .muted: return true
        case .off, .unavailable: return false
        }
    }

    let isVoiceEngineAvailable: Bool

    /// Fired immediately on speech onset (before ASR completes) so the session
    /// can silence TTS and send `/interrupt` right away.
    var onSpeechOnsetBargeIn: (() -> Void)?
    /// Fired when a local safety phrase (`stop`, `pause`, `wait`, `停`, `暂停`)
    /// is recognized without waiting for an LLM turn.
    var onFastCommand: ((LiveVoiceFastCommand) -> Void)?
    /// Fired when a finalized non-empty utterance is ready to send to Live CUA.
    var onFinalUtterance: ((String) -> Void)?
    /// Fired immediately whenever live partial transcript text or phase updates
    /// so the floating Skydive HUD reflects words in real time (<16ms).
    var onPartialTranscriptChanged: (() -> Void)?

    @ObservationIgnored private let capture: CaptureDriver
    @ObservationIgnored private let makeTranscriber: MakeTranscriber
    @ObservationIgnored private let speaker: ReplySpeaker
    @ObservationIgnored private let arbiter: LiveMicrophoneArbiter
    @ObservationIgnored private let arbiterOwnerID = "live-voice-cua"
    @ObservationIgnored private let finishTimeout: Duration
    @ObservationIgnored private let ttsTailGuard: Duration

    @ObservationIgnored private var transcriber: (any VoiceTranscriber)?
    @ObservationIgnored private var utteranceGeneration = 0
    @ObservationIgnored private var activeUtteranceID = 0
    @ObservationIgnored private var fastCommandTriggeredForGeneration = false
    @ObservationIgnored private var finishWatchdog: Task<Void, Never>?
    @ObservationIgnored private var ttsTailTask: Task<Void, Never>?
    @ObservationIgnored private var speakerObservationTask: Task<Void, Never>?

    init(
        isVoiceEngineAvailable: Bool,
        capture: CaptureDriver,
        speaker: ReplySpeaker = ReplySpeaker(),
        arbiter: LiveMicrophoneArbiter = .shared,
        finishTimeout: Duration = .seconds(8),
        ttsTailGuard: Duration = .milliseconds(150),
        makeTranscriber: @escaping MakeTranscriber
    ) {
        self.isVoiceEngineAvailable = isVoiceEngineAvailable
        self.capture = capture
        self.speaker = speaker
        self.arbiter = arbiter
        self.finishTimeout = finishTimeout
        self.ttsTailGuard = ttsTailGuard
        self.makeTranscriber = makeTranscriber
    }

    static func live(
        installation: VoiceEngineInstallation? = .bundled,
        speaker: ReplySpeaker = ReplySpeaker(),
        arbiter: LiveMicrophoneArbiter = .shared
    ) -> LiveVoiceSession {
        let captureEngine = LiveVoiceCapture()
        let driver = CaptureDriver(
            requestAccess: { await DictationRecorder.requestMicrophoneAccess() },
            start: { onVAD, onLevel in
                captureEngine.onVADEvent = onVAD
                captureEngine.onLevel = onLevel
                try captureEngine.start()
            },
            stop: {
                captureEngine.stop()
                captureEngine.onVADEvent = nil
                captureEngine.onLevel = nil
            },
            setSuppressOnset: { captureEngine.setSuppressOnset($0) },
            setMuted: { captureEngine.setMuted($0) },
            outputRoute: { LiveVoiceCapture.currentOutputRoute() }
        )
        return LiveVoiceSession(
            isVoiceEngineAvailable: installation != nil,
            capture: driver,
            speaker: speaker,
            arbiter: arbiter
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

    func start() async -> Bool {
        guard isVoiceEngineAvailable else {
            phase = .unavailable("Voice engine is unavailable in this build.")
            return false
        }
        guard !isActive else { return true }

        guard await capture.requestAccess() else {
            phase = .unavailable("Microphone permission is required for Live Voice.")
            return false
        }

        arbiter.acquire(ownerID: arbiterOwnerID) { [weak self] in
            self?.stop()
        }

        audioRoute = capture.outputRoute()
        isMuted = false
        partialTranscript = ""
        level = 0
        capture.setMuted(false)
        updateEchoSuppression()

        do {
            try capture.start(
                { [weak self] vadEvent in
                    Task { @MainActor [weak self] in
                        self?.handleVAD(vadEvent)
                    }
                },
                { [weak self] peak in
                    Task { @MainActor [weak self] in
                        guard let self, self.isActive, !self.isMuted else { return }
                        self.level = max(min(peak, 1), self.level * 0.78)
                    }
                }
            )
        } catch {
            arbiter.release(ownerID: arbiterOwnerID)
            phase = .unavailable(error.localizedDescription)
            return false
        }

        phase = .listening
        return true
    }

    func stop() {
        utteranceGeneration += 1
        finishWatchdog?.cancel()
        finishWatchdog = nil
        ttsTailTask?.cancel()
        ttsTailTask = nil
        speakerObservationTask?.cancel()
        speakerObservationTask = nil
        transcriber?.cancel()
        transcriber = nil
        stopSpeaking()
        capture.stop()
        arbiter.release(ownerID: arbiterOwnerID)
        partialTranscript = ""
        level = 0
        isMuted = false
        isAssistantSpeaking = false
        phase = .off
    }

    func toggleMute() {
        guard isActive else { return }
        isMuted.toggle()
        capture.setMuted(isMuted)
        if isMuted {
            cancelActiveUtterance()
            level = 0
            phase = .muted
        } else {
            phase = .listening
        }
    }

    /// Speaks a short assistant reply aloud with echo-safe mic gating.
    func speakAssistant(_ text: String) {
        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return }

        ttsTailTask?.cancel()
        ttsTailTask = nil
        speakerObservationTask?.cancel()
        speakerObservationTask = nil

        audioRoute = capture.outputRoute()
        isAssistantSpeaking = true
        updateEchoSuppression()

        let msgID = UUID()
        speaker.toggle(msgID, text: cleaned)

        // Observe ReplySpeaker completion cleanly so echo suppression lifts
        // shortly after speech finishes.
        speakerObservationTask = Task { @MainActor [weak self] in
            guard let self else { return }
            while !Task.isCancelled, self.speaker.messageID == msgID {
                try? await Task.sleep(for: .milliseconds(40))
            }
            guard !Task.isCancelled else { return }
            self.assistantSpeechEnded()
        }
    }

    func stopSpeaking() {
        ttsTailTask?.cancel()
        ttsTailTask = nil
        speakerObservationTask?.cancel()
        speakerObservationTask = nil
        if speaker.messageID != nil {
            speaker.stop()
        }
        isAssistantSpeaking = false
        updateEchoSuppression()
    }

    // MARK: - Internal VAD & Transcriber Flow

    /// Exposed internally for deterministic testing.
    func handleVAD(_ event: LiveVoiceVAD.Output) {
        guard isActive, !isMuted else { return }

        switch event {
        case .speechStarted(let preRoll):
            // Immediate speech-onset barge-in before ASR even produces a word.
            if isAssistantSpeaking {
                guard isDuplexBargeInEnabled else { return }
                stopSpeaking()
            }
            onSpeechOnsetBargeIn?()
            beginUtterance(preRoll: preRoll)

        case .speechAudio(let chunk):
            guard activeUtteranceID == utteranceGeneration else { return }
            transcriber?.append(chunk)

        case .speechEnded:
            guard activeUtteranceID == utteranceGeneration, let active = transcriber else { return }
            phase = .transcribing
            active.finish()
            let gen = utteranceGeneration
            finishWatchdog?.cancel()
            finishWatchdog = Task { @MainActor [weak self] in
                guard let self else { return }
                try? await Task.sleep(for: self.finishTimeout)
                guard !Task.isCancelled, self.utteranceGeneration == gen else { return }
                let fallback = self.partialTranscript.trimmingCharacters(in: .whitespacesAndNewlines)
                self.finishCurrentUtterance(finalText: fallback, generation: gen)
            }
        }
    }

    private func beginUtterance(preRoll: Data) {
        cancelActiveUtterance()
        utteranceGeneration += 1
        let gen = utteranceGeneration
        activeUtteranceID = gen
        fastCommandTriggeredForGeneration = false
        partialTranscript = ""
        phase = .speakingToAgent

        do {
            let helper = try makeTranscriber { [weak self] event in
                Task { @MainActor [weak self] in
                    self?.receiveTranscriptEvent(event, generation: gen)
                }
            }
            self.transcriber = helper
            if !preRoll.isEmpty {
                helper.append(preRoll)
            }
        } catch {
            activeUtteranceID = 0
            phase = .listening
        }
    }

    private func receiveTranscriptEvent(_ event: VoiceTranscriptEvent, generation: Int) {
        // Strict generation guard drops stale callbacks from previous utterances.
        guard generation == utteranceGeneration, isActive else { return }

        switch event {
        case .text(let partial):
            let cleaned = partial.trimmingCharacters(in: .whitespacesAndNewlines)
            partialTranscript = cleaned
            onPartialTranscriptChanged?()
            if !fastCommandTriggeredForGeneration,
               let fast = LiveVoiceFastCommand.match(cleaned) {
                fastCommandTriggeredForGeneration = true
                onFastCommand?(fast)
                cancelActiveUtterance()
                if isActive && !isMuted { phase = .listening }
            }

        case .finished(let finalText):
            finishCurrentUtterance(finalText: finalText, generation: generation)

        case .fetching:
            // Strict local-only mode: never stall silently; surface status in partial.
            break

        case .failed, .unavailable:
            cancelActiveUtterance()
            if isActive && !isMuted { phase = .listening }
        }
    }

    private func finishCurrentUtterance(finalText: String, generation: Int) {
        guard generation == utteranceGeneration else { return }
        finishWatchdog?.cancel()
        finishWatchdog = nil
        transcriber?.cancel()
        transcriber = nil
        activeUtteranceID = 0

        let cleaned = finalText.trimmingCharacters(in: .whitespacesAndNewlines)
        partialTranscript = ""
        if isActive && !isMuted {
            phase = .listening
        }
        guard !cleaned.isEmpty, !fastCommandTriggeredForGeneration else { return }

        if let fast = LiveVoiceFastCommand.match(cleaned) {
            onFastCommand?(fast)
        } else {
            onFinalUtterance?(cleaned)
        }
    }

    private func cancelActiveUtterance() {
        utteranceGeneration += 1
        activeUtteranceID = 0
        finishWatchdog?.cancel()
        finishWatchdog = nil
        transcriber?.cancel()
        transcriber = nil
        partialTranscript = ""
    }

    private func assistantSpeechEnded() {
        guard isAssistantSpeaking else { return }
        ttsTailTask?.cancel()
        ttsTailTask = nil
        if isDuplexBargeInEnabled {
            isAssistantSpeaking = false
            updateEchoSuppression()
            onPartialTranscriptChanged?()
            return
        }
        ttsTailTask = Task { @MainActor [weak self] in
            guard let self else { return }
            try? await Task.sleep(for: self.ttsTailGuard)
            guard !Task.isCancelled else { return }
            self.isAssistantSpeaking = false
            self.updateEchoSuppression()
            self.onPartialTranscriptChanged?()
        }
    }

    private func updateEchoSuppression() {
        let shouldSuppress = isAssistantSpeaking && !isDuplexBargeInEnabled
        capture.setSuppressOnset(shouldSuppress)
    }
}
