import Foundation
import Testing
@testable import Rapid

private final class StubVoiceTranscriber: VoiceTranscriber, @unchecked Sendable {
    let onEvent: @Sendable (VoiceTranscriptEvent) -> Void
    private let lock = NSLock()
    private(set) var appendedBytes = 0
    private(set) var finished = false
    private(set) var cancelled = false

    init(onEvent: @escaping @Sendable (VoiceTranscriptEvent) -> Void) {
        self.onEvent = onEvent
    }

    func append(_ samples: Data) {
        lock.lock()
        appendedBytes += samples.count
        lock.unlock()
    }

    func finish() {
        lock.lock()
        finished = true
        lock.unlock()
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    func emit(_ event: VoiceTranscriptEvent) {
        onEvent(event)
    }
}

@MainActor
private final class StubSpeechEngine: ReplySpeaker.Engine {
    private(set) var spokenCount = 0
    private(set) var stopCount = 0
    private var onFinish: (@MainActor () -> Void)?

    func speak(_ passages: [ReplySpeechText.Passage], onFinish: @escaping @MainActor () -> Void) {
        spokenCount += 1
        self.onFinish = onFinish
    }

    func stop() {
        stopCount += 1
        onFinish = nil
    }

    func finishNow() {
        let cb = onFinish
        onFinish = nil
        cb?()
    }
}

@Suite("Live Voice capture, VAD & barge-in session")
struct LiveVoiceCaptureAndSessionTests {
    @Test("VAD preserves 300ms pre-roll, ends on 600ms silence, and caps at 20s")
    func vadPreRollEndpointAndCap() {
        var vad = LiveVoiceVAD(config: .init(
            sampleRate: 16_000,
            preRollSeconds: 0.30,
            minSpeechRMS: 0.02,
            noiseFloorMultiplier: 2.0,
            onsetHoldSeconds: 0.06,
            endpointSilenceSeconds: 0.60,
            maxUtteranceSeconds: 1.0
        ))
        // 20 ms chunks = 320 samples
        let quiet = [Float](repeating: 0.001, count: 320)
        let voiced = [Float](repeating: 0.25, count: 320)

        // Feed 400 ms of quiet pre-roll
        for _ in 0..<20 {
            #expect(vad.process(samples: quiet).isEmpty)
        }

        // Suppressed onset (e.g. TTS on built-in speaker) must NOT start speech.
        for _ in 0..<6 {
            #expect(vad.process(samples: voiced, suppressOnset: true).isEmpty)
        }
        #expect(!vad.isInSpeech)

        // Unsuppressed onset: 3 chunks (60 ms) triggers speechStarted with bounded pre-roll!
        var startedPreRoll: Data?
        for _ in 0..<4 {
            for ev in vad.process(samples: voiced, suppressOnset: false) {
                if case let .speechStarted(preRoll) = ev {
                    startedPreRoll = preRoll
                }
            }
        }
        #expect(startedPreRoll != nil)
        #expect((startedPreRoll?.count ?? 0) >= 320 * 10 * MemoryLayout<Float>.size)
        #expect(vad.isInSpeech)

        // Feed 620 ms of silence -> speechEnded(.silence)
        var endReason: LiveVoiceVAD.EndReason?
        for _ in 0..<32 {
            for ev in vad.process(samples: quiet) {
                if case let .speechEnded(reason) = ev {
                    endReason = reason
                }
            }
        }
        #expect(endReason == .silence)
        #expect(!vad.isInSpeech)

        // Max utterance cap (1.0s in this config) closes continuous speech cleanly
        var cappedReason: LiveVoiceVAD.EndReason?
        for _ in 0..<60 {
            for ev in vad.process(samples: voiced) {
                if case let .speechEnded(reason) = ev {
                    cappedReason = reason
                }
            }
        }
        #expect(cappedReason == .maxDuration)
    }

    @Test("Fast-path command recognizer matches EN and ZH stop/wait without catching normal commands")
    func fastCommandMatching() {
        #expect(LiveVoiceFastCommand.match("Stop!") == .pause)
        #expect(LiveVoiceFastCommand.match("pause") == .pause)
        #expect(LiveVoiceFastCommand.match("停下") == .pause)
        #expect(LiveVoiceFastCommand.match("暂停。") == .pause)
        #expect(LiveVoiceFastCommand.match("Wait") == .interrupt)
        #expect(LiveVoiceFastCommand.match("等等") == .interrupt)
        #expect(LiveVoiceFastCommand.match("Open the pricing page") == nil)
        #expect(LiveVoiceFastCommand.match("帮我点击定价按钮") == nil)
    }

    @Test("Speech onset triggers barge-in before ASR finishes; generation guard drops stale callbacks")
    @MainActor
    func bargeInPerUtteranceHelperAndGenerationGuard() async {
        let speechEngine = StubSpeechEngine()
        let speaker = ReplySpeaker(makeEngine: { speechEngine })
        var suppressedFlags: [Bool] = []
        var createdHelpers: [StubVoiceTranscriber] = []
        final class RouteBox: @unchecked Sendable { var value: LiveVoiceAudioRoute = .headphonesOrExternal }
        let route = RouteBox()

        let driver = LiveVoiceSession.CaptureDriver(
            requestAccess: { true },
            start: { _, _ in },
            stop: {},
            setSuppressOnset: { suppressedFlags.append($0) },
            setMuted: { _ in },
            outputRoute: { route.value }
        )

        let session = LiveVoiceSession(
            isVoiceEngineAvailable: true,
            capture: driver,
            speaker: speaker,
            arbiter: LiveMicrophoneArbiter(),
            finishTimeout: .seconds(2),
            ttsTailGuard: .milliseconds(20)
        ) { onEvent in
            let helper = StubVoiceTranscriber(onEvent: onEvent)
            createdHelpers.append(helper)
            return helper
        }

        var bargeInCount = 0
        var fastCommands: [LiveVoiceFastCommand] = []
        var finalUtterances: [String] = []
        session.onSpeechOnsetBargeIn = { bargeInCount += 1 }
        session.onFastCommand = { fastCommands.append($0) }
        session.onFinalUtterance = { finalUtterances.append($0) }

        #expect(await session.start() == true)
        #expect(session.isDuplexBargeInEnabled == true)

        // Assistant speaks; on headset route, speech onset immediately stops TTS and triggers barge-in!
        session.speakAssistant("Opening pricing now.")
        #expect(session.isAssistantSpeaking == true)
        session.handleVAD(.speechStarted(preRoll: Data([1, 2, 3, 4])))
        #expect(bargeInCount == 1)
        #expect(speechEngine.stopCount == 1)
        #expect(createdHelpers.count == 1)
        #expect(createdHelpers[0].appendedBytes == 4)

        // Second utterance starts before first finishes: stale callback from helper[0] must be dropped!
        session.handleVAD(.speechStarted(preRoll: Data([5, 6, 7, 8])))
        #expect(createdHelpers.count == 2)
        #expect(createdHelpers[0].cancelled == true)
        createdHelpers[0].emit(.finished("stale old words"))
        try? await Task.sleep(for: .milliseconds(30))
        #expect(finalUtterances.isEmpty)

        // Fast-path "停" on partial transcript fires immediately without final utterance!
        createdHelpers[1].emit(.text("停"))
        try? await Task.sleep(for: .milliseconds(30))
        #expect(fastCommands == [.pause])
        #expect(finalUtterances.isEmpty)

        // Built-in speaker switches to echo-safe suppression while speaking.
        route.value = .builtInSpeaker
        session.speakAssistant("Done.")
        #expect(suppressedFlags.last == true)
        #expect(session.isDuplexBargeInEnabled == false)

        session.stop()
        #expect(session.phase == .off)
    }
}
