import Foundation
import Testing
@testable import Rapid

@Suite("Voice input — session")
@MainActor
struct VoiceInputSessionTests {
    final class FakeTranscriber: VoiceTranscriber, @unchecked Sendable {
        private(set) var finished = false
        private(set) var cancelled = false
        func append(_ samples: Data) {}
        func finish() { finished = true }
        func cancel() { cancelled = true }
    }

    /// A session with a scripted microphone and engine, writing into ``draft``.
    @MainActor
    final class Fixture {
        var draft: String! = ""
        var micOpen = false
        var transcriber = FakeTranscriber()
        private var onSamples: (@Sendable (Data) -> Void)?
        private var onLevel: (@Sendable (Float) -> Void)?
        private var onEvent: (@Sendable (VoiceTranscriptEvent) -> Void)?
        private let allowed: Bool
        private let silence: Duration
        private let finishing: Duration

        init(allowed: Bool = true, silence: Duration = .seconds(60), finishing: Duration = .seconds(60)) {
            self.allowed = allowed
            self.silence = silence
            self.finishing = finishing
        }

        private(set) lazy var session: VoiceInputSession = {
            let allowed = self.allowed
            return VoiceInputSession(
                isAvailable: true,
                microphone: .init(
                    requestAccess: { allowed },
                    start: { [weak self] onSamples, onLevel in
                        self?.onSamples = onSamples
                        self?.onLevel = onLevel
                        self?.micOpen = true
                    },
                    stop: { [weak self] in self?.micOpen = false }
                ),
                silenceLimit: silence,
                finishLimit: finishing
            ) { [weak self] onEvent in
                guard let self else { throw CancellationError() }
                self.onEvent = onEvent
                self.transcriber = FakeTranscriber()
                return self.transcriber
            }
        }()

        func listen(pause: (limit: Duration, action: () -> Void)? = nil) async throws {
            session.start(
                read: { [weak self] in self?.draft }, write: { [weak self] in self?.draft = $0 }, pause: pause
            )
            try await until { self.onSamples != nil && self.micOpen }
            sound()
            try await until { self.session.phase == .listening }
        }

        func sound() { onSamples?(Data()) }
        func loud() { onLevel?(0.3) }

        func hear(_ event: VoiceTranscriptEvent) async throws {
            onEvent?(event)
            for _ in 0..<20 { await Task.yield() }
            try await Task.sleep(for: .milliseconds(20))
        }

        func until(_ condition: @MainActor () -> Bool) async throws {
            for _ in 0..<500 where !condition() { try await Task.sleep(for: .milliseconds(10)) }
            try #require(condition())
        }
    }

    @Test("While a language downloads the recording waits for it, past the usual limit")
    func fetching() async throws {
        let fixture = Fixture(finishing: .milliseconds(100))
        try await fixture.listen()
        try await fixture.hear(.fetching("de"))
        #expect(fixture.session.fetching == "de")
        fixture.session.finish()
        try await Task.sleep(for: .milliseconds(200))
        #expect(fixture.session.phase == .finishing)
        try await fixture.hear(.text("Guten"))
        #expect(fixture.session.fetching == nil)
        try await fixture.hear(.finished("Guten Tag"))
        #expect(fixture.draft == "Guten Tag" && fixture.session.notice == nil)
    }

    @Test("A language that cannot be downloaded says so and keeps every word shown so far")
    func languageUnavailable() async throws {
        let fixture = Fixture()
        fixture.draft = "typed"
        try await fixture.listen()
        try await fixture.hear(.text("Good n"))
        try await fixture.hear(.fetching("de"))
        try await fixture.hear(.unavailable("de"))
        #expect(fixture.session.notice == .languageUnavailable("de") && fixture.session.fetching == nil)
        #expect(fixture.draft == "typed Good n" && !fixture.micOpen)
    }

    @Test("Words appear after the typed text while speaking, and the final text replaces them")
    func liveText() async throws {
        let f = Fixture()
        f.draft = "Note:"
        try await f.listen()
        try await f.hear(.text("hello wor"))
        #expect(f.draft == "Note: hello wor")
        f.session.finish()
        #expect(f.session.phase == .finishing)
        #expect(!f.micOpen && f.transcriber.finished)
        try await f.hear(.finished("Hello, world."))
        #expect(f.draft == "Note: Hello, world.")
        #expect(f.session.phase == .idle && f.session.notice == nil)
    }

    @Test("In a conversation a pause after words sends them, and silence before any does not")
    func pauseSends() async throws {
        let f = Fixture()
        var sent: [String] = []
        try await f.listen(pause: (.milliseconds(100), { sent.append(f.draft) }))
        try await f.hear(.text(""))
        try await Task.sleep(for: .milliseconds(200))
        #expect(f.session.phase == .listening)
        try await f.hear(.text("what is the"))
        try await f.until { f.session.phase == .finishing }
        try await f.hear(.finished("What is the time?"))
        #expect(sent == ["What is the time?"])

        // Cancelling after the pause keeps the words and sends nothing.
        f.draft = ""
        try await f.listen(pause: (.milliseconds(100), { sent.append(f.draft) }))
        try await f.hear(.text("not this"))
        try await f.until { f.session.phase == .finishing }
        f.session.cancel()
        try await f.hear(.finished("not this"))
        #expect(sent.count == 1 && f.draft == "not this")

        // The next plain recording does not inherit it.
        try await f.listen()
        try await f.hear(.text("more"))
        try await Task.sleep(for: .milliseconds(200))
        #expect(f.session.phase == .listening)
    }

    @Test("Send while speaking waits for the last words")
    func sendWaits() async throws {
        let f = Fixture()
        try await f.listen()
        var sent: [String] = []
        f.session.finish { sent.append(f.draft) }
        #expect(sent.isEmpty)
        try await f.hear(.finished("done"))
        #expect(sent == ["done"])
    }

    @Test("Escape after Send keeps the words and does not send them")
    func escapeAfterSend() async throws {
        let f = Fixture()
        try await f.listen()
        var sent: [String] = []
        f.session.finish { sent.append(f.draft) }
        f.session.finish()
        try await f.hear(.finished("done"))
        #expect(sent.isEmpty && f.draft == "done")
    }

    @Test("Send with nothing said still sends what was typed")
    func sendTypedOnly() async throws {
        let f = Fixture()
        f.draft = "typed"
        try await f.listen()
        var sent: [String] = []
        f.session.finish { sent.append(f.draft) }
        try await f.hear(.finished(""))
        #expect(sent == ["typed"] && f.session.notice == nil)
    }

    @Test("Done sends what was said, but never typed text alone")
    func doneSends() async throws {
        let f = Fixture()
        f.draft = "typed"
        var sent: [String] = []
        try await f.listen()
        f.session.finish(onlyIfHeard: true) { sent.append(f.draft) }
        try await f.hear(.finished(""))
        #expect(sent.isEmpty && f.draft == "typed" && f.session.notice == .nothingHeard)

        try await f.listen()
        f.session.finish(onlyIfHeard: true) { sent.append(f.draft) }
        try await f.hear(.finished("and said"))
        #expect(sent == ["typed and said"])

        // Pressing Send meanwhile sends the typed text as usual.
        f.draft = "typed"
        try await f.listen()
        f.session.finish(onlyIfHeard: true) { sent.append("done") }
        f.session.finish { sent.append(f.draft) }
        try await f.hear(.finished(""))
        #expect(sent.last == "typed")
    }

    @Test("A failure keeps the words, says so, and does not send")
    func failure() async throws {
        let f = Fixture()
        try await f.listen()
        try await f.hear(.text("half a"))
        var sent = false
        f.session.finish { sent = true }
        try await f.hear(.failed("gone"))
        #expect(!sent && f.draft == "half a" && f.session.notice == .failed)
        #expect(f.session.phase == .idle && !f.micOpen)
    }

    @Test("Typing while speaking stops listening and the typed text wins")
    func typingWins() async throws {
        let f = Fixture()
        try await f.listen()
        try await f.hear(.text("hello"))
        f.session.draftChanged(to: f.draft)
        #expect(f.session.isActive, "the session's own text is not typing")
        f.draft = "hello!"
        f.session.draftChanged(to: f.draft)
        #expect(!f.session.isActive && !f.micOpen && f.transcriber.cancelled)
        try await f.hear(.text("hello there"))
        #expect(f.draft == "hello!", "a late event must not overwrite the user")
    }

    @Test("Words that land right after a keystroke or a chat switch change and send nothing", arguments: ["hello!", nil])
    func raceWithUser(newDraft: String?) async throws {
        let f = Fixture()
        try await f.listen()
        try await f.hear(.text("hello"))
        var sent = false
        f.session.finish { sent = true }
        // The view has not reported the change yet.
        f.draft = newDraft
        try await f.hear(.finished("hello there"))
        #expect(f.draft == newDraft && !sent && f.session.phase == .idle && f.session.notice == nil)
    }

    @Test("A silent recording ends by itself and says nothing was heard")
    func silence() async throws {
        let f = Fixture(silence: .milliseconds(60))
        try await f.listen()
        try await f.until { f.session.phase == .finishing }
        try await f.hear(.finished(""))
        #expect(f.session.notice == .nothingHeard)
    }

    @Test("An engine that never answers does not leave the button spinning")
    func hungEngine() async throws {
        let f = Fixture(finishing: .milliseconds(60))
        try await f.listen()
        f.session.finish()
        try await f.until { f.session.phase == .idle }
        #expect(f.session.notice == .failed && f.transcriber.cancelled)
    }

    @Test("Without microphone access nothing starts, and the notice says why")
    func denied() async throws {
        let f = Fixture(allowed: false)
        f.session.start(read: { "" }, write: { _ in })
        try await f.until { f.session.phase == .idle }
        #expect(f.session.notice == .microphoneDenied && !f.micOpen)
    }

    @Test("Cancelled while macOS asks for access, the microphone never opens")
    func cancelledDuringPermission() async throws {
        let f = Fixture()
        f.session.start(read: { "" }, write: { _ in })
        f.session.cancel()
        try await Task.sleep(for: .milliseconds(50))
        #expect(!f.micOpen && f.session.phase == .idle && f.session.notice == nil)
    }

    @Test("Send before the microphone opens sends at once")
    func sendBeforeOpen() {
        let f = Fixture()
        f.session.start(read: { "typed" }, write: { _ in })
        var sent = false
        f.session.finish { sent = true }
        #expect(sent && !f.session.isActive)
    }

    @Test("In the chat: press the microphone, watch the words arrive, and Send sends them")
    func journey() async throws {
        let f = Fixture()
        let alias = "qwen3.5-4b-4bit"
        let model = ChatViewModel(persistsConversations: false)
        model.composerDraft = "Note:"
        let server = ServerManager(testingState: .starting(alias: alias))
        let size = CGSize(width: 900, height: 560)
        let stage = GoldenStage(
            ChatView(
                viewModel: model, server: server, alias: .constant(alias),
                readiness: .ready(alias: alias), voice: f.session
            )
            .environment(server).environment(DownloadManager()).environment(QuickstartCoordinator())
            .frame(width: size.width, height: size.height),
            size: size
        )
        try await stage.waitForIdentifier("ChatView.VoiceInput")
        #expect(stage.label(of: "ChatView.VoiceInput") == "Voice input")
        try stage.press("ChatView.VoiceInput")
        try await f.until { f.micOpen }
        f.sound()
        try await f.until { f.session.phase == .listening }
        try await f.hear(.text("buy milk"))
        #expect(model.composerDraft == "Note: buy milk")
        #expect(f.session.isActive, "the words it wrote itself must not count as typing")
        try await stage.wait(for: "the button to offer Send") { stage.label(of: "ChatView.VoiceInput") == "Stop and send" }

        try stage.press("ChatView.VoiceInput")
        try await f.hear(.finished("Buy milk."))
        #expect(model.messages.first?.content == "Note: Buy milk." && model.composerDraft.isEmpty && !f.micOpen)
        model.stop()

        // Typing during the next recording ends it and wins.
        try stage.press("ChatView.VoiceInput")
        try await f.until { f.micOpen }
        model.composerDraft = "typed"
        try await f.until { !f.session.isActive }
        #expect(model.composerDraft == "typed" && !f.micOpen)
    }

    @Test("Spacing between typed and spoken text", arguments: [
        ("", "hi", "hi"), ("a", "b", "a b"), ("a ", "b", "a b"), ("你好", "世界", "你好世界"),
        ("看下", "PR", "看下PR"), ("好。", "行", "好。行"), ("typed", "", "typed"),
    ])
    func spacing(draft: String, spoken: String, joined: String) {
        #expect(VoiceInputSession.join(draft, spoken) == joined)
    }
}

@Suite("Voice input — engine process")
struct VoiceHelperTranscriberTests {
    private final class Events: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: [VoiceTranscriptEvent] = []
        var all: [VoiceTranscriptEvent] { lock.withLock { stored } }
        func add(_ event: VoiceTranscriptEvent) { lock.withLock { stored.append(event) } }
    }

    /// Runs `script` in place of the engine and waits for its last event.
    private func run(
        _ script: String, packs: VoiceLanguagePacks = .shared, drive: (VoiceHelperTranscriber) -> Void
    ) async throws -> [VoiceTranscriptEvent] {
        let files = FileManager.default
        let contents = files.temporaryDirectory.appendingPathComponent("voice-\(UUID().uuidString)")
        defer { try? files.removeItem(at: contents) }
        #expect(VoiceEngineInstallation.locate(in: contents) == nil, "a build without the engine")
        try files.createDirectory(at: contents.appendingPathComponent("Helpers"), withIntermediateDirectories: true)
        try files.createDirectory(
            at: contents.appendingPathComponent("Resources/voice-input"), withIntermediateDirectories: true)
        let executable = contents.appendingPathComponent("Helpers/rapid-voice-input")
        try "#!/bin/sh\n\(script)\n".write(to: executable, atomically: true, encoding: .utf8)
        try files.setAttributes([.posixPermissions: 0o755], ofItemAtPath: executable.path)

        let events = Events()
        let helper = try VoiceHelperTranscriber(
            installation: try #require(VoiceEngineInstallation.locate(in: contents)),
            languageHint: "en", terms: ["PR"], packs: packs, onEvent: { events.add($0) }
        )
        drive(helper)
        for _ in 0..<1000 {
            if let last = events.all.last, !last.isText { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        return events.all
    }

    @Test("Streams audio in, text out, and ends when the audio ends")
    func roundTrip() async throws {
        let events = try await run(#"""
        printf '{"type":"text","committed":"a \\"q\\"","tentative":" b"}\n'
        n=$(/usr/bin/wc -c); printf '{"type":"done","text":"%s %s %s"}\n' $n $3 $4
        """#) { helper in
            for _ in 0..<100 { helper.append(Data(count: 4096)) }
            helper.finish()
        }
        #expect(events == [.text(#"a "q" b"#), .finished("409600 en PR")])
    }

    @Test("An engine that dies reports a failure instead of hanging or killing the app")
    func crash() async throws {
        let events = try await run("exit 3") { helper in
            for _ in 0..<100 { helper.append(Data(count: 65536)) }
        }
        #expect(events.count == 1 && events.last?.isFailure == true)
    }

    /// Asks for a file like the engine does, and waits for it.
    private static let asking = #"""
        printf '{"type":"need","language":"de","file":"x.tzf"}\n'
        while [ ! -e "$2/x.tzf" ]; do /bin/sleep 0.02; done
        printf '{"type":"done","text":"%s"}\n' "$(/bin/cat "$2/x.tzf")"
        """#

    private func packs(serving content: String?) -> VoiceLanguagePacks {
        let temporary = FileManager.default.temporaryDirectory
        return VoiceLanguagePacks(
            directory: temporary.appendingPathComponent("packs-\(UUID().uuidString)"),
            files: ["x.tzf": "2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae"] // "foo"
        ) { _ in
            guard let content else { throw URLError(.notConnectedToInternet) }
            let file = temporary.appendingPathComponent(UUID().uuidString)
            try Data(content.utf8).write(to: file)
            return file
        }
    }

    @Test("A language the app does not include is downloaded once, and the recording goes on with it")
    func languagePack() async throws {
        let packs = packs(serving: "foo")
        defer { try? FileManager.default.removeItem(at: packs.directory) }
        #expect(try await run(Self.asking, packs: packs) { _ in } == [.fetching("de"), .finished("foo")])
        #expect(await packs.fetch("x.tzf"), "already there")
        #expect(await !packs.fetch("other.tzf"), "not one of ours")
    }

    @Test("Offline, or with a damaged file, the language is unavailable and nothing is kept", arguments: [nil, "bar"])
    func languagePackFails(content: String?) async throws {
        let packs = packs(serving: content)
        let events = try await run(Self.asking, packs: packs) { _ in }
        #expect(events.prefix(2) == [.fetching("de"), .unavailable("de")])
        #expect(!FileManager.default.fileExists(atPath: packs.directory.appendingPathComponent("x.tzf").path))
    }

    @Test("The app can provide every file the engine may ask for, and no others")
    func languageFiles() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let source = try String(contentsOf: root.appendingPathComponent("VoiceInputHelper/src/main.rs"), encoding: .utf8)
        let named = Set(source.matches(of: /\("[a-z]+", "([a-z-]+\.tzf)"\)/).map { String($0.output.1) })
        #expect(named.subtracting(["en-ru-uk.tzf", "zh.tzf"]) == Set(VoiceLanguagePacks.files.keys))
    }

    @Test("Cancel stops an engine that is not reading")
    func cancel() async throws {
        let events = try await run("exec /bin/sleep 60") { helper in
            for _ in 0..<10 { helper.append(Data(count: 65536)) }
            helper.cancel()
        }
        #expect(events.last?.isFailure == true)
    }

    @Test("The first language guess follows the user's languages", arguments: [
        (["en-US"], "en"), (["zh-Hans-CN"], "zh-Hans"), (["en-US", "zh-Hans-US"], "zh-Hans"),
        (["zh-Hant-TW"], "zh-Hant"), (["zh-HK"], "zh-Hant"), (["zh-Hans-HK"], "zh-Hans"), ([], "en"),
        (["de-AT", "en-US"], "de"), (["nb-NO"], "no"), (["yue-Hant-HK"], "yue"),
    ])
    func hint(languages: [String], expected: String) {
        #expect(VoiceEngineInstallation.languageHint(preferred: languages) == expected)
    }
}

private extension VoiceTranscriptEvent {
    var isText: Bool {
        switch self {
        case .text, .fetching: true
        default: false
        }
    }
    var isFailure: Bool { if case .failed = self { true } else { false } }
}
