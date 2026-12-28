import Foundation
import Testing
@testable import Rapid

/// Hotkey dictation through the bundled engine: nothing to choose or load.
@Suite("Dictation — built-in engine")
@MainActor
struct BuiltInDictationTests {
    final class FakeTranscriber: VoiceTranscriber, @unchecked Sendable {
        let onEvent: @Sendable (VoiceTranscriptEvent) -> Void
        let answer: VoiceTranscriptEvent?
        private(set) var cancelled = false
        init(answer: VoiceTranscriptEvent?, onEvent: @escaping @Sendable (VoiceTranscriptEvent) -> Void) {
            self.answer = answer
            self.onEvent = onEvent
        }
        func append(_ samples: Data) { onEvent(.text("so far")) }
        func finish() { if let answer { onEvent(answer) } }
        func cancel() { cancelled = true }
    }

    private func withDefaults(_ body: (UserDefaults) async throws -> Void) async throws {
        let suite = "BuiltInDictationTests.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        try await body(defaults)
    }

    private func controller(
        _ defaults: UserDefaults, hasEngine: Bool = true, used: Bool = false,
        make: VoiceDictationRecording.Make? = nil
    ) -> DictationController {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("dictation-\(UUID().uuidString)")
        let history = DictationHistory(directory: directory)
        if used {
            history.record(text: "hi", audio: Data(), duration: 1, latency: 1, appName: nil, archiveAudio: false)
        }
        let engine: VoiceDictationRecording.Make = make ?? { _, onEvent in
            FakeTranscriber(answer: .finished("hi"), onEvent: onEvent)
        }
        return DictationController(
            server: ServerManager(testingState: .idle, binaryPath: nil),
            defaults: defaults,
            vocabulary: DictationVocabulary(storeURL: directory.appendingPathComponent("vocabulary.json")),
            history: history,
            testingPermissions: { (true, true) },
            testingHotkeyStart: { true },
            testingRecorderStart: {},
            testingRecorderCancel: {},
            builtInEngine: hasEngine ? engine : nil,
            audioCatalogLoader: { _ in nil }
        )
    }

    @Test("A new user is ready without choosing a model, and the hotkey arms with no server or catalog")
    func newUser() async throws {
        try await withDefaults { defaults in
            let dictation = controller(defaults)
            defer { dictation.disable() }
            #expect(dictation.usesBuiltInEngine)
            #expect(dictation.readiness.isReady)
            dictation.isEnabled = true
            await dictation._testingWaitForLifecycleTask()
            #expect(dictation.phase == .idle && dictation.isHotkeyArmed && dictation.lastError == nil)
            // Chat models coming and going do not concern it.
            dictation.serverStateDidChange(.starting(alias: "chat"))
            dictation.serverStateDidChange(.ready(alias: "chat"))
            dictation.serverStateDidChange(.stopped)
            #expect(dictation.phase == .idle)
        }
    }

    @Test("After a relaunch the hotkey works before the chat model has started")
    func relaunch() async throws {
        try await withDefaults { defaults in
            defaults.set(true, forKey: "dictation.enabled")
            defaults.set(DictationController.builtInAlias, forKey: "dictation.model")
            defaults.set(true, forKey: "dictation.engineChosen")
            let dictation = controller(defaults)
            defer { dictation.disable() }
            await dictation.bootstrap(deferModelPreparation: true)
            #expect(dictation.phase == .idle && dictation.isHotkeyArmed)
        }
    }

    @Test("The default engine is still there after a relaunch, though it was never picked")
    func defaultSurvivesRelaunch() async throws {
        try await withDefaults { defaults in
            // What the setup page of an earlier version may have left behind.
            defaults.set("whisper-small", forKey: "dictation.model")
            let first = controller(defaults)
            first.isEnabled = true
            await first._testingWaitForLifecycleTask()
            let relaunched = controller(defaults)
            #expect(relaunched.isEnabled && relaunched.usesBuiltInEngine)
            first.disable()
        }
    }

    @Test("Someone who dictated before keeps their model even with a cleared history")
    func migrationWithClearedHistory() async throws {
        try await withDefaults { defaults in
            defaults.set("whisper-small", forKey: "dictation.model")
            EffectiveUse(defaults: defaults).record(.dictationTranscript)
            #expect(controller(defaults).modelAlias == "whisper-small")
        }
    }

    @Test("Existing users keep their model; a model the setup page filled in does not count")
    func migration() async throws {
        for (enabled, used, keeps) in [(true, false, true), (false, true, true), (false, false, false)] {
            try await withDefaults { defaults in
                defaults.set("whisper-small", forKey: "dictation.model")
                defaults.set(enabled, forKey: "dictation.enabled")
                let dictation = controller(defaults, used: used)
                #expect(dictation.usesBuiltInEngine != keeps)
                #expect(dictation.modelAlias == (keeps ? "whisper-small" : DictationController.builtInAlias))
            }
        }
    }

    @Test("A choice made later survives a relaunch, and a build without the engine forgets the built-in one")
    func choice() async throws {
        try await withDefaults { defaults in
            controller(defaults).modelAlias = "whisper-small"
            #expect(controller(defaults).modelAlias == "whisper-small")
            controller(defaults).modelAlias = DictationController.builtInAlias
            #expect(controller(defaults).usesBuiltInEngine)
            #expect(controller(defaults, hasEngine: false).modelAlias.isEmpty)
        }
    }

    @Test("The hotkey starts listening with the user's vocabulary; turning dictation off stops the engine")
    func hotkey() async throws {
        try await withDefaults { defaults in
            var started: FakeTranscriber?
            var given: [String] = []
            let dictation = controller(defaults) { terms, onEvent in
                given = terms
                let transcriber = FakeTranscriber(answer: nil, onEvent: onEvent)
                started = transcriber
                return transcriber
            }
            defer { dictation.disable() }
            dictation.vocabulary.add("Zürich")
            dictation.isEnabled = true
            await dictation._testingWaitForLifecycleTask()
            dictation.toggleFromUI()
            for _ in 0..<200 where dictation.phase != .starting { try await Task.sleep(for: .milliseconds(5)) }
            #expect(dictation.phase == .starting)
            #expect(given.contains("Zürich"))
            dictation.isEnabled = false
            #expect(started?.cancelled == true)
        }
    }

    @Test("When the engine dies, a fresh one gets the whole recording; failing that, what was heard is kept")
    func engineDies() async throws {
        for (second, expected) in [
            (VoiceTranscriptEvent.finished("all of it"), "all of it"), (.failed("x"), "so far"),
        ] {
            try await withDefaults { defaults in
                var engines: [FakeTranscriber] = []
                let dictation = controller(defaults) { _, onEvent in
                    let engine = FakeTranscriber(answer: engines.isEmpty ? .failed("x") : second, onEvent: onEvent)
                    engines.append(engine)
                    return engine
                }
                let recording = try VoiceDictationRecording(terms: []) { _, onEvent in
                    let engine = FakeTranscriber(answer: .failed("x"), onEvent: onEvent)
                    engines.append(engine)
                    return engine
                }
                recording.transcriber.append(Data())
                let wav = DictationRecorder.wavData(from: [0, 1], sampleRate: 16_000)
                let outcome = await dictation.outcome(of: recording, audio: wav)
                #expect(outcome == (expected == "all of it" ? .complete(expected) : .partial(expected)))
                #expect(engines.count == 2 && engines.allSatisfy(\.cancelled))
            }
        }
    }

    @Test("The final text is returned; a failure or an engine that never answers gives what was heard")
    func recording() async throws {
        for (answer, expected) in [
            (.finished("done"), .complete("done")), (.failed("x"), .partial("so far")), (nil, .partial("so far")),
            (.unavailable("de"), .unavailable("de")), (.fetching("de"), .complete("late")),
        ] as [(VoiceTranscriptEvent?, VoiceDictationRecording.Outcome)] {
            let recording = try VoiceDictationRecording(terms: []) { _, onEvent in
                FakeTranscriber(answer: answer, onEvent: onEvent)
            }
            recording.transcriber.append(Data())
            var shown: [String?] = []
            let outcome = await recording.finish(within: .milliseconds(50)) { language in
                shown.append(language)
                guard language != nil, let engine = recording.transcriber as? FakeTranscriber else { return }
                // The download takes longer than the engine normally may.
                Task {
                    try? await Task.sleep(for: .milliseconds(150))
                    engine.onEvent(.text("lat"))
                    engine.onEvent(.finished("late"))
                }
            }
            #expect(outcome == expected)
            #expect(shown == (answer == .fetching("de") ? ["de", nil] : []))
            #expect((recording.transcriber as? FakeTranscriber)?.cancelled == true)
        }
    }

    @Test("A saved recording converts back to the samples the engine reads")
    func samples() {
        let wav = DictationRecorder.wavData(from: [0, 16_384, -32_768], sampleRate: 16_000)
        let floats = VoiceDictationRecording.samples(fromWAV: wav).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        #expect(floats == [0, 0.5, -1])
    }

    /// `RAPID_VOICE_E2E=<app Contents>|<16-bit wav>|<expected text>`
    @Test("The packaged engine transcribes a recording", .enabled(if: ProcessInfo.processInfo.environment["RAPID_VOICE_E2E"] != nil))
    func packagedEngine() async throws {
        let parts = try #require(ProcessInfo.processInfo.environment["RAPID_VOICE_E2E"]).components(separatedBy: "|")
        let engine = try #require(VoiceDictationRecording.bundled(.locate(in: URL(fileURLWithPath: parts[0]))))
        let recording = try VoiceDictationRecording(terms: [], make: engine)
        recording.transcriber.append(
            VoiceDictationRecording.samples(fromWAV: try Data(contentsOf: URL(fileURLWithPath: parts[1])))
        )
        #expect(await recording.finish(within: .seconds(60)) == .complete(parts[2]))
    }
}
