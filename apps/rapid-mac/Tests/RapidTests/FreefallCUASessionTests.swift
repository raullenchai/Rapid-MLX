import Foundation
import FreefallCore
import Testing
@testable import Rapid

@Suite("Freefall Computer Use integration")
struct FreefallCUASessionTests {
    @Test("Cloud target builds openai-compatible spec with local safety decider and no ambient leaks")
    func cloudTargetEnvironment() {
        let target = FreefallBrainTarget.rapidCloud(
            modelID: "gpt-6-luna",
            baseURL: URL(string: "https://api.quicksilverpro.io/v1")!,
            apiKey: "qs-secret-token-12345678"
        )
        #expect(target.providerSpec == "openai-compatible:gpt-6-luna")
        #expect(!target.isLocalPrivate)

        let runtime = FreefallBrainManager.RuntimePaths(
            pythonExecutable: URL(fileURLWithPath: "/tmp/python3.12"),
            pythonHome: URL(fileURLWithPath: "/tmp/python"),
            sitePackages: [URL(fileURLWithPath: "/tmp/site-packages")]
        )
        let env = FreefallBrainManager.childEnvironment(
            runtime: runtime,
            target: target,
            ownerToken: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
            baseEnvironment: [
                "PATH": "/usr/bin",
                "OPENAI_API_KEY": "sk-ambient-must-be-stripped",
                "ANTHROPIC_API_KEY": "sk-ant-ambient-must-be-stripped",
            ]
        )

        #expect(env["OPENAI_API_KEY"] == nil)
        #expect(env["ANTHROPIC_API_KEY"] == nil)
        #expect(env["FREEFALL_OPENAI_COMPATIBLE_BASE_URL"] == "https://api.quicksilverpro.io/v1")
        #expect(env["OPENAI_COMPATIBLE_API_KEY"] == "qs-secret-token-12345678")
        #expect(env["FREEFALL_DECIDER"] == "split:structured:openai-compatible:gpt-6-luna|local")
        #expect(env["FREEFALL_GATE_PROFILE"] == "floor")
        #expect(env["FREEFALL_STT"] == "off")
        #expect(env["FREEFALL_MAX_TOKENS"] == "2648")
        #expect(target.secretValues == ["qs-secret-token-12345678"])
        #expect(env["FREEFALL_EXIT_WITH_APP"] == "1")
        #expect(env["FREEFALL_OWNER_TOKEN"]?.count == 64)
        #expect(env["PYTHONHOME"] == "/tmp/python")
        #expect(env["PYTHONPATH"] == "/tmp/site-packages")
    }

    @Test("Local MLX target targets loopback and disables thinking tokens")
    func localTargetEnvironment() {
        let target = FreefallBrainTarget.localMLX(
            modelAlias: "qwen3.5-4b-4bit",
            port: 8123,
            bearer: "local-bearer-9999"
        )
        #expect(target.providerSpec == "openai-compatible:qwen3.5-4b-4bit")
        #expect(target.isLocalPrivate)

        let keys = target.childKeys()
        #expect(keys["FREEFALL_OPENAI_COMPATIBLE_BASE_URL"] == "http://127.0.0.1:8123/v1")
        #expect(keys["OPENAI_COMPATIBLE_API_KEY"] == "local-bearer-9999")
        #expect(keys["FREEFALL_REASONING_EFFORT"] == "none")
        #expect(keys["FREEFALL_DECIDER"] == "split:structured:openai-compatible:qwen3.5-4b-4bit|local")
        #expect(keys["FREEFALL_GATE_PROFILE"] == "floor")
        #expect(keys["FREEFALL_STT"] == "off")
        #expect(keys["FREEFALL_MAX_EDGE"] == "1024")
        #expect(keys["FREEFALL_EARLY_DONE"] == "0")

        let args = FreefallBrainManager.launchArguments(
            port: 18765,
            target: target,
            usesBundledPython: true
        )
        #expect(args.prefix(5) == ["-P", "-u", "-s", "-m", "rapid_mlx.cua.freefall_brain"])
        #expect(args.contains("openai-compatible:qwen3.5-4b-4bit"))
        #expect(args.contains("18765"))
    }

    @MainActor
    @Test("Session defaults to Rapid Cloud when enabled and cleanly switches to Local Private mode")
    func cloudFirstAndLocalSwitch() {
        let suite = "rapid.freefall-session-tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let account = CloudAccountModel(
            store: CloudDeviceKeyStore(keychain: InMemoryKeychain()),
            defaults: defaults
        )
        let session = FreefallCUASession(
            server: ServerManager(),
            cloudAccount: account,
            defaults: defaults
        )

        #expect(session.brainMode == .cloud)
        #expect(session.activeCloudModel.id == CloudModel.standardID)
        #expect(session.needsCloudOnboarding)
        #expect(session.activeCloudNoticeProblem == .signIn)
        #expect(session.confirmationsEnabled)
        #expect(session.controlMode == .drive)

        session.switchToLocalPrivate()
        #expect(session.brainMode == .local)
        #expect(!session.needsCloudOnboarding)
        #expect(session.activeCloudNoticeProblem == nil)
    }

    @MainActor
    @Test("Cloud account Keychain or sign-in failures surface through 1.3 CloudNoticeCard")
    func cloudAccountProblemSurfacesThroughNoticeCard() {
        struct LockedTestKeychain: KeychainStoring {
            func read(account: String) -> String? { nil }
            func readWithoutUserInteraction(account: String) -> KeychainReadResult { .unavailable }
            func write(account: String, secret: String) -> Bool { false }
            func delete(account: String) -> Bool { false }
        }

        let suite = "rapid.freefall-cloud-problem-tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let account = CloudAccountModel(
            store: CloudDeviceKeyStore(keychain: LockedTestKeychain()),
            openPage: { _ in },
            defaults: defaults
        )
        let session = FreefallCUASession(
            server: ServerManager(),
            cloudAccount: account,
            defaults: defaults
        )
        #expect(session.activeCloudNoticeProblem == .signIn)
        account.signIn()
        #expect(session.activeCloudNoticeProblem == .failed(code: "keychain"))
    }

    @MainActor
    @Test("Session defaults directly to Local when Cloud is turned off")
    func defaultsLocalWhenCloudOff() {
        let suite = "rapid.freefall-local-tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let session = FreefallCUASession(
            server: ServerManager(),
            cloudAccount: nil,
            defaults: defaults
        )

        #expect(session.brainMode == .local)
        #expect(!session.isCloudEnabledInApp)
        #expect(!session.needsCloudOnboarding)
    }

    @MainActor
    @Test("Compact local model hint appears only for small <=4B local models")
    func smallLocalModelAdvisory() {
        let suite = "rapid.freefall-hint-tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let session = FreefallCUASession(
            server: ServerManager(),
            cloudAccount: nil,
            defaults: defaults
        )

        session.selectedLocalModelAlias = "qwen3.5-4b-4bit"
        #expect(session.localSmallModelHint != nil)

        session.selectedLocalModelAlias = "qwen3.5-27b-4bit"
        #expect(session.localSmallModelHint == nil)
    }

    @Test("Coordinate space inference handles custom local aliases via HF repo")
    func customAliasCoordinateSpace() {
        #expect(
            FreefallBrainTarget.inferredCoordinateSpace(
                alias: "local-9b",
                hfRepo: "mlx-community/Qwen3.5-9B-8bit"
            ) == "norm1000"
        )
        #expect(
            FreefallBrainTarget.inferredCoordinateSpace(
                alias: "qwen3.6-35b-a3b-4bit",
                hfRepo: nil
            ) == "norm1000"
        )
        #expect(
            FreefallBrainTarget.inferredCoordinateSpace(
                alias: "gemma-4-26b-4bit",
                hfRepo: "mlx-community/gemma-4-26b-a4b-it-4bit"
            ) == "norm1000"
        )
        #expect(
            FreefallBrainTarget.inferredCoordinateSpace(
                alias: "llama-3.3-70b",
                hfRepo: "mlx-community/Llama-3.3-70B-Instruct-4bit"
            ) == nil
        )

        let local = FreefallBrainTarget.localMLX(
            modelAlias: "local-9b",
            port: 8000,
            bearer: "tok",
            coordinateSpace: "norm1000"
        )
        #expect(local.childKeys()["FREEFALL_COORDINATE_SPACE"] == "norm1000")
    }

    @MainActor
    @Test("Friendly action labels translate wire commands into readable Skydive steps")
    func friendlyTimelineLabels() {
        #expect(FreefallCUASession.friendlyActionLabel(for: #"open "Calculator""#) == "Open Calculator")
        #expect(FreefallCUASession.friendlyActionLabel(for: "click 412 520") == "Click on screen")
        #expect(FreefallCUASession.friendlyActionLabel(for: "drag 120 200 420 200") == "Drag on screen")
        #expect(FreefallCUASession.friendlyActionLabel(for: "scroll down 300") == "Scroll down")
        #expect(FreefallCUASession.friendlyActionLabel(for: #"type "hello world""#) == "Type “hello world”")
        #expect(FreefallCUASession.friendlyActionLabel(for: "key Return") == "Press Return")
        #expect(FreefallCUASession.friendlyActionLabel(for: #"box 256 288 128 72 "DRAG ME""#) == "Highlight on screen")
        #expect(FreefallCUASession.extractQuotedPayload(from: #"answer "The code is RAPID-SKY-8429.""#) == "The code is RAPID-SKY-8429.")
    }

    @MainActor
    @Test("Capture maxEdge and RAM-tier local vision recommendations follow benchmarked tiers")
    func localTiersAndCaptureEdge() {
        #expect(FreefallCUASession.preferredCaptureMaxEdge(for: .local) == 1024)
        #expect(FreefallCUASession.preferredCaptureMaxEdge(for: .cloud) == 1280)

        #expect(FreefallCUASession.localGoldenVisionAliases(forPhysicalRAMGB: 64).prefix(2) == [
            "gemma-4-26b-4bit",
            "qwen3.5-35b-4bit",
        ])
        #expect(FreefallCUASession.localGoldenVisionAliases(forPhysicalRAMGB: 24).first == "gemma-4-26b-4bit")
        #expect(FreefallCUASession.localGoldenVisionAliases(forPhysicalRAMGB: 18).first == "qwen3.5-9b-8bit")
        #expect(FreefallCUASession.localGoldenVisionAliases(forPhysicalRAMGB: 16).first == "qwen3.5-4b-8bit")
    }

    @MainActor
    @Test("HybridVoiceSpeechEngine picks bilingual Qwen3-TTS voices and falls back cleanly on error or nil route")
    func hybridNeuralSpeechFallbackAndVoiceSelection() async {
        #expect(
            HybridVoiceSpeechEngine.preferredVoice(
                for: [.init(text: "好了，已经点击完成。", language: "zh-Hans")],
                joinedText: "好了，已经点击完成。"
            ) == "Serena"
        )
        #expect(
            HybridVoiceSpeechEngine.preferredVoice(
                for: [.init(text: "Done, I clicked Launch Rocket.", language: "en")],
                joinedText: "Done, I clicked Launch Rocket."
            ) == "Ryan"
        )

        final class MockFallbackEngine: ReplySpeaker.Engine {
            var spoken: [String] = []
            var stopCount = 0
            func speak(_ passages: [ReplySpeechText.Passage], onFinish: @escaping @MainActor () -> Void) {
                spoken.append(passages.map(\.text).joined(separator: " "))
                onFinish()
            }
            func stop() { stopCount += 1 }
        }

        // 1. Nil route -> immediate fallback without calling neural synth
        final class FlagBox: @unchecked Sendable { var called = false }
        let fallback1 = MockFallbackEngine()
        let synthFlag = FlagBox()
        let engine1 = HybridVoiceSpeechEngine(
            routeProvider: { nil },
            fallback: fallback1,
            synthesize: { _, _, _ in
                synthFlag.called = true
                return Data()
            }
        )
        var finished1 = false
        engine1.speak([.init(text: "Hello", language: "en")]) { finished1 = true }
        #expect(!synthFlag.called)
        #expect(fallback1.spoken == ["Hello"])
        #expect(finished1)

        // 2. Neural synth throws -> seamless fallback
        let fallback2 = MockFallbackEngine()
        let engine2 = HybridVoiceSpeechEngine(
            routeProvider: { NeuralTTSRoute(modelAlias: "qwen3-tts-4bit", port: 8000, bearer: "tok") },
            fallback: fallback2,
            synthesize: { _, _, _ in throw URLError(.cannotConnectToHost) }
        )
        var finished2 = false
        engine2.speak([.init(text: "Fallback test", language: "en")]) { finished2 = true }
        for _ in 0..<20 where !finished2 {
            try? await Task.sleep(for: .milliseconds(20))
        }
        #expect(fallback2.spoken == ["Fallback test"])
        #expect(finished2)
    }

    @MainActor
    @Test("Catalog application ranks RAM-tier local VLMs and discovers cached Qwen3-TTS")
    func catalogRankingAndNeuralTTSDiscovery() {
        let suite = "rapid.freefall-catalog-tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let session = FreefallCUASession(
            server: ServerManager(),
            cloudAccount: nil,
            physicalRAMGB: 64,
            defaults: defaults
        )
        session.applyLocalCatalogEntries([
            ModelEntry(alias: "qwen3.5-4b-4bit", hfRepo: "mlx-community/Qwen3.5-4B-MLX-4bit", sizeOnDisk: "3.1 GB", cached: true),
            ModelEntry(alias: "qwen3.5-35b-4bit", hfRepo: "mlx-community/Qwen3.5-35B-A3B-4bit", sizeOnDisk: "20.4 GB", cached: true),
            ModelEntry(alias: "gemma-4-26b-4bit", hfRepo: "mlx-community/gemma-4-26b-a4b-it-4bit", sizeOnDisk: "15.4 GB", cached: true),
            ModelEntry(alias: "qwen3.5-9b-8bit", hfRepo: "mlx-community/Qwen3.5-9B-8bit", sizeOnDisk: "10.5 GB", cached: true),
            ModelEntry(alias: "uncached-vlm", hfRepo: "mlx-community/Qwen3.5-27B-4bit", sizeOnDisk: nil, cached: false),
        ])

        #expect(session.localModels.map(\.alias) == [
            "gemma-4-26b-4bit",
            "qwen3.5-35b-4bit",
            "qwen3.5-9b-8bit",
            "qwen3.5-4b-4bit",
        ])
        #expect(session.recommendedLocalVisionAlias == "gemma-4-26b-4bit")
        #expect(session.selectedLocalModelAlias == "gemma-4-26b-4bit")

        session.applyAudioCatalogEntries([
            ModelEntry(alias: "qwen3-tts", hfRepo: "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", sizeOnDisk: nil, cached: false, kind: .audio, audioCapability: .speech, audioFamily: "qwen3_tts"),
            ModelEntry(alias: "qwen3-tts-4bit", hfRepo: "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit", sizeOnDisk: "2.3 GB", cached: true, kind: .audio, audioCapability: .speech, audioFamily: "qwen3_tts"),
        ])
        #expect(session.cachedNeuralTTSAlias == "qwen3-tts-4bit")
    }

    @MainActor
    @Test("Friendly session errors convert raw Freefall stop details into calm notices")
    func friendlySessionErrors() {
        let unconfirmed = FreefallCUASession.friendlySessionError(
            "Task stopped: click 150 186 left did not run: it needed your confirmation and was not confirmed (always asks: no element names what this click lands on). Nothing was sent"
        )
        #expect(unconfirmed.isNoticeOnly)
        #expect(!unconfirmed.message.contains("always asks"))

        let maxTurns = FreefallCUASession.friendlySessionError("Stopped after 10 turns without finishing")
        #expect(maxTurns.isNoticeOnly)

        let generic = FreefallCUASession.friendlySessionError("Task stopped: Network connection lost")
        #expect(!generic.isNoticeOnly)
        #expect(generic.message == "Network connection lost")

        let confirmLine = FreefallCUASession.friendlyConfirmationSummary(
            #"press #39 (button "Pay $99.00 Now") (always asks: payment: button "Pay $99.00 Now")"#
        )
        #expect(confirmLine == #"Confirm required: Payment: button "Pay $99.00 Now""#)
    }
}
