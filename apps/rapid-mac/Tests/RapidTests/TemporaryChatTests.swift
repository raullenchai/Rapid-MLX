import Foundation
import Observation
import SwiftUI
import Testing
@testable import Rapid

@MainActor
@Suite("Temporary chats", .serialized)
struct TemporaryChatTests {
    // MARK: - Helpers

    private func scratchDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("rapid-temp-chat-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func makeSession(
        storageRoot: URL = TemporaryChatStorage.root(),
        id: UUID = UUID(),
        sampling: SamplingConfig? = nil,
        backend: ChatBackend = .legacy,
        ownerClientFactory: (@Sendable () async throws -> any ChatTurnClient)? = nil,
        protocolClass: AnyClass = TemporaryChatCaptureProtocol.self,
        makeTools: @escaping (DocumentContentCache, BrowseContentCache, URLSession) -> any ToolRegistry = { _, _, _ in
            EmptyToolRegistry()
        }
    ) -> TemporaryChatSession {
        TemporaryChatCaptureProtocol.reset()
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [protocolClass]
        return TemporaryChatSession(
            id: id,
            storageRoot: storageRoot,
            server: nil,
            sampling: sampling,
            backend: backend,
            client: ChatStreamClient(
                baseURL: URL(string: "fake://temporary-chat")!,
                session: URLSession(configuration: config)
            ),
            ownerClientFactory: ownerClientFactory,
            makeTools: makeTools
        )
    }

    private func waitForTurn(_ chat: ChatViewModel) async throws {
        for _ in 0..<300 where chat.isStreaming {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(!chat.isStreaming)
    }

    /// Every regular file under `root`, by relative path. Empty directories are
    /// not content, so they are ignored.
    private func snapshot(of root: URL) -> [String: Data] {
        var result: [String: Data] = [:]
        let keys: [URLResourceKey] = [.isRegularFileKey]
        guard let walker = FileManager.default.enumerator(
            at: root, includingPropertiesForKeys: keys
        ) else { return result }
        // The enumerator can report /private/var for a /var temp directory.
        let base = root.resolvingSymlinksInPath().path
        for case let url as URL in walker {
            guard (try? url.resourceValues(forKeys: Set(keys)).isRegularFile) == true else { continue }
            let relative = String(url.resolvingSymlinksInPath().path.dropFirst(base.count))
            result[relative] = try? Data(contentsOf: url)
        }
        return result
    }

    private func withHome<T>(_ home: URL, _ body: () async throws -> T) async rethrows -> T {
        let previous = ProcessInfo.processInfo.environment["HOME"]
        setenv("HOME", home.path, 1)
        defer {
            if let previous { setenv("HOME", previous, 1) } else { unsetenv("HOME") }
        }
        return try await body()
    }

    private func requestSystemPrompt() throws -> String {
        let body = try #require(TemporaryChatCaptureProtocol.lastRequestBody)
        let json = try #require(JSONSerialization.jsonObject(with: body) as? [String: Any])
        let messages = try #require(json["messages"] as? [[String: Any]])
        return try #require(messages.first { $0["role"] as? String == "system" }?["content"] as? String)
    }

    // MARK: - No trace

    @Test("A temporary chat leaves no trace on disk once it is closed")
    func leavesNoTrace() async throws {
        let home = try scratchDirectory()
        let sources = try scratchDirectory()
        defer {
            try? FileManager.default.removeItem(at: home)
            try? FileManager.default.removeItem(at: sources)
        }
        let suite = "rapid-temp-chat-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        try await withHome(home) {
            // A populated, enabled memory file in the place the app keeps it.
            let memoryURL = ApplicationSupportLocator.applicationSupportRoot()
                .appendingPathComponent("memory-library-v1.json")
            try FileManager.default.createDirectory(
                at: memoryURL.deletingLastPathComponent(), withIntermediateDirectories: true
            )
            let memory = MemoryStore(fileURL: memoryURL, defaults: defaults)
            memory.isEnabled = true
            _ = memory.upsert(content: "Prefers green tea", conversationID: UUID())
            let before = snapshot(of: home)
            #expect(!before.isEmpty)

            let document = sources.appendingPathComponent("notes.txt")
            try "Quarterly numbers, at some length.".write(to: document, atomically: true, encoding: .utf8)

            let session = makeSession()
            let attachment = try ChatFileAttachment(
                contentsOf: document, cache: session.documentCache
            )
            session.chat.send(
                "Summarise this", alias: "test-model", fileAttachments: [attachment]
            )
            try await waitForTurn(session.chat)
            session.chat.regenerateLast(alias: "test-model")
            try await waitForTurn(session.chat)

            let sessionDirectory = TemporaryChatStorage.directory(for: session.id)
            #expect(FileManager.default.fileExists(atPath: sessionDirectory.path))

            session.close()
            ConversationStore.flush()
            ConversationDraftStore.flush()
            ConversationFolderStore.flush()

            #expect(!FileManager.default.fileExists(atPath: sessionDirectory.path))
            #expect(snapshot(of: home) == before)
        }
    }

    @Test("Attachments go to the chat's own cache, never the shared one")
    func attachmentsStayInTheWindowCache() throws {
        let root = try scratchDirectory()
        let sources = try scratchDirectory()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: sources)
        }
        let session = makeSession(storageRoot: root)
        defer { session.close() }

        let document = sources.appendingPathComponent("notes.txt")
        try "Private text.".write(to: document, atomically: true, encoding: .utf8)
        let attachment = try ChatFileAttachment(contentsOf: document, cache: session.documentCache)

        #expect(session.documentCache.get(attachment.id) != nil)
        #expect(DocumentContentCache.shared.get(attachment.id) == nil)
        let files = snapshot(of: root).keys
        #expect(!files.isEmpty)
        #expect(
            files.allSatisfy { $0.hasPrefix("/\(session.id.uuidString)/documents/") },
            "unexpected paths: \(Array(files))"
        )
    }

    @Test("read_document and browse use the caches the registry was given")
    func registryUsesInjectedCaches() async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        var seenDocuments: DocumentContentCache?
        var seenPages: BrowseContentCache?
        let session = makeSession(storageRoot: root, makeTools: { documents, pages, _ in
            seenDocuments = documents
            seenPages = pages
            return BuiltinToolRegistry(documentCache: documents, browseCache: pages)
        })
        defer { session.close() }
        #expect(seenDocuments === session.documentCache)
        #expect(seenPages != nil)

        let id = UUID()
        session.documentCache.put(
            id, entry: DocumentContentCache.Entry(filename: "a.txt", text: "session-private body")
        )
        let registry = BuiltinToolRegistry(documentCache: session.documentCache)
        let found = await registry.run(ToolCall(
            id: "1", name: "read_document", arguments: #"{"document_id":"\#(id.uuidString)"}"#
        ))
        #expect(found.content.contains("session-private body"))

        let shared = await BuiltinToolRegistry().run(ToolCall(
            id: "2", name: "read_document", arguments: #"{"document_id":"\#(id.uuidString)"}"#
        ))
        #expect(shared.isError)
    }

    @Test("Search in a temporary chat runs on its own ephemeral session, not the shared one")
    func temporaryRegistryAvoidsTheSharedSession() async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let probe = NetworkSessionProbe()
        let session = makeSession(storageRoot: root, makeTools: { documents, pages, network in
            BuiltinToolRegistry(
                webSearchRunner: { _, _, _ in
                    probe.seen = ToolNetworkSession.current
                    return ToolCallResult(toolCallID: "", content: "ok", isError: false)
                },
                documentCache: documents,
                browseCache: pages,
                networkSession: network
            )
        })
        defer { session.close() }

        let configuration = session.networkSession.configuration
        #expect(session.networkSession !== URLSession.shared)
        #expect(configuration.urlCache !== URLCache.shared)
        #expect(configuration.httpCookieStorage !== HTTPCookieStorage.shared)

        _ = await session.chat.tools.run(ToolCall(
            id: "1", name: "web_search", arguments: #"{"query":"private query"}"#
        ))
        #expect(probe.seen === session.networkSession)
    }

    @Test("Weather fetches through the registry's session")
    func weatherUsesTheRegistrySession() async throws {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ToolRequestRecorder.self]
        ToolRequestRecorder.reset()
        let network = URLSession(configuration: configuration)
        defer { network.invalidateAndCancel() }

        let result = await BuiltinToolRegistry(networkSession: network).run(ToolCall(
            id: "1", name: "weather", arguments: #"{"location":"Lisbon"}"#
        ))

        #expect(result.isError)
        #expect(ToolRequestRecorder.hosts.contains { $0.hasSuffix("open-meteo.com") })
    }

    // MARK: - Lifecycle

    @Test("The launch sweep removes leftovers from a crashed run")
    func sweepRemovesLeftovers() throws {
        let appSupport = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: appSupport) }
        let root = TemporaryChatStorage.root(applicationSupport: appSupport)
        let leftover = TemporaryChatStorage.directory(for: UUID(), in: root)
        try FileManager.default.createDirectory(at: leftover, withIntermediateDirectories: true)
        try Data("x".utf8).write(to: leftover.appendingPathComponent("extract.json"))

        TemporaryChatStorage.removeAll(in: root)

        #expect(!FileManager.default.fileExists(atPath: root.path))
    }

    @Test("Closing one session deletes only its own directory")
    func closeIsPerWindow() throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let first = makeSession(storageRoot: root)
        let second = makeSession(storageRoot: root)
        defer { second.close() }
        for session in [first, second] {
            let directory = TemporaryChatStorage.directory(for: session.id, in: root)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try Data("x".utf8).write(to: directory.appendingPathComponent("f"))
        }

        first.close()
        first.close()

        #expect(!FileManager.default.fileExists(
            atPath: TemporaryChatStorage.directory(for: first.id, in: root).path))
        #expect(FileManager.default.fileExists(
            atPath: TemporaryChatStorage.directory(for: second.id, in: root).path))
    }

    @Test("Closing cancels a turn that is still streaming")
    func closeStopsInFlightWork() async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let session = makeSession(storageRoot: root, protocolClass: TemporaryChatStallProtocol.self)
        session.chat.send("Hello", alias: "test-model")
        #expect(session.chat.isStreaming)

        session.close()
        for _ in 0..<300 where session.chat.isStreaming {
            try await Task.sleep(for: .milliseconds(10))
        }

        #expect(!session.chat.isStreaming)
    }

    // MARK: - Instructions, memory, backend

    @Test("Global instructions and memory are absent from the request; base and date remain")
    func requestCarriesNeitherInstructionsNorMemory() async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let session = makeSession(storageRoot: root)
        defer { session.close() }
        #expect(session.chat.memoryStore == nil)
        #expect(session.chat.customInstructions.global.isEmpty)

        session.chat.send("Hello", alias: "test-model")
        try await waitForTurn(session.chat)

        let system = try requestSystemPrompt()
        #expect(system.hasPrefix(ChatViewModel.baseAssistantInstruction + "\n\n[CURRENT DATE]"))
        #expect(!system.contains("[GLOBAL USER INSTRUCTIONS]"))
        #expect(!system.contains("[CONVERSATION INSTRUCTIONS"))
    }

    @Test("Temporary chat requests disable disk prefix caching", arguments: [false, true])
    func temporaryRequestsDisableDiskCache(withSampling: Bool) async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let suite = "rapid-temp-cache-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let session = makeSession(
            storageRoot: root,
            sampling: withSampling ? SamplingConfig(defaults: defaults) : nil
        )
        defer { session.close() }

        session.chat.send("Hello", alias: "test-model")
        try await waitForTurn(session.chat)
        let body = try #require(TemporaryChatCaptureProtocol.lastRequestBody)
        let json = try #require(JSONSerialization.jsonObject(with: body) as? [String: Any])
        #expect(json["cache_persist"] as? Bool == false)

        TemporaryChatCaptureProtocol.reset()
        session.chat.regenerateLast(alias: "test-model")
        try await waitForTurn(session.chat)
        let retryBody = try #require(TemporaryChatCaptureProtocol.lastRequestBody)
        let retryJSON = try #require(JSONSerialization.jsonObject(with: retryBody) as? [String: Any])
        #expect(retryJSON["cache_persist"] as? Bool == false)
    }

    @Test("Background requests inherit the chat's disk cache policy", arguments: [false, true])
    func backgroundRequestsRespectDiskCachePolicy(temporary: Bool) async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let temporarySession = makeSession(storageRoot: root)
        defer { temporarySession.close() }
        let chat = temporary ? temporarySession.chat : ChatViewModel(persistsConversations: false)
        var client = chat.backgroundCompletionClient
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [TemporaryChatCaptureProtocol.self]
        let network = URLSession(configuration: config)
        defer { network.invalidateAndCancel() }
        client.session = network
        // The suite is serialized, so the two cases never overlap; reset the
        // shared capture anyway so each case reads only its own request.
        TemporaryChatCaptureProtocol.reset()

        let reply = await client.complete(
            [ChatMessage(role: .user, content: "Suggest a follow-up")],
            target: .init(port: 8000, bearer: nil, alias: "test-model"),
            maxTokens: 96, temperature: 0.6, deadline: .seconds(5)
        )
        #expect(reply == "ok")
        let body = try #require(TemporaryChatCaptureProtocol.lastRequestBody)
        let json = try #require(JSONSerialization.jsonObject(with: body) as? [String: Any])
        if temporary {
            #expect(json["cache_persist"] as? Bool == false)
        } else {
            #expect(json["cache_persist"] == nil)
        }
    }

    @Test("The ephemeral instructions config never touches preferences")
    func ephemeralInstructionsDoNotPersist() {
        let key = CustomInstructionsConfig.storageKey
        let before = UserDefaults.standard.string(forKey: key)

        let config = CustomInstructionsConfig.ephemeral()
        #expect(config.global.isEmpty)
        config.global = "Always answer in rhyme."

        #expect(config.global == "Always answer in rhyme.")
        #expect(UserDefaults.standard.string(forKey: key) == before)
    }

    @Test("A temporary chat uses the engine the other chats use, and keeps it", arguments: [ChatBackend.legacy, .ownerV1])
    func followsTheSharedBackend(backend: ChatBackend) throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        var shared = backend
        let controller = TemporaryChatController(
            server: nil, sampling: nil, backend: { shared }, storageRoot: root,
            makeTools: { _, _, _ in EmptyToolRegistry() }
        )
        controller.toggle()
        defer { controller.toggle() }
        shared = backend == .legacy ? .ownerV1 : .legacy
        #expect(controller.session?.chat.folderChatAvailable == (backend == .ownerV1))
    }

    @Test("Its chat process gets a private directory that closing takes away")
    func processDirectoryGoesWithTheChat() throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let session = makeSession(storageRoot: root, backend: .ownerV1)
        let directory = TemporaryChatStorage.directory(for: session.id, in: root)
        let environment = TemporaryChatStorage.ownerEnvironment(in: directory, base: ["HOME": "/h"])
        let home = try #require(environment["RAPID_MLX_CHAT_HOME"])
        #expect(home == directory.appendingPathComponent("chat").path)
        #expect(environment["RAPID_MLX_CHAT_TEMPORARY_FOR"] == String(ProcessInfo.processInfo.processIdentifier))
        #expect(environment["HOME"] == "/h")
        #expect(try FileManager.default.attributesOfItem(atPath: home)[.posixPermissions] as? Int == 0o700)

        session.close()
        #expect(!FileManager.default.fileExists(atPath: directory.path))
    }

    @Test("When its process was replaced, the chat continues from what is on screen")
    func continuesAfterItsProcessWasReplaced() async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let client = try await ChatViewModelOwnerRoutingTests().fake()
        let events = OwnerChatSessionTests()
        await client.setFrames([
            events.frame(#"{"type":"text.delta","part_id":"p","text":"An answer"}"#, 1),
            events.frame(#"{"type":"turn.terminal","outcome":"completed"}"#, 2),
        ])
        let session = makeSession(storageRoot: root, backend: .ownerV1, ownerClientFactory: { client })
        defer { session.close() }
        session.chat.send("First question", alias: "test-model")
        try await waitForTurn(session.chat)
        #expect(session.chat.messages.last?.content == "An answer")

        await client.forgetConversation()
        session.chat.send("Second question", alias: "test-model")
        try await waitForTurn(session.chat)

        #expect(session.chat.messages.last?.content == "An answer")
        let sent = await client.calls.compactMap { if case .submit(let request, _) = $0 { request } else { nil } }
        #expect(sent.map(\.text) == ["First question", "Second question"])
        #expect(sent.last?.earlier?.map(\.text) == ["First question", "An answer"])
        #expect(sent.allSatisfy { $0.instructions == nil })
    }

    // MARK: - Toggle and exit warning

    private func makeController(root: URL) -> TemporaryChatController {
        TemporaryChatController(
            server: nil, sampling: nil, storageRoot: root,
            makeTools: { _, _, _ in EmptyToolRegistry() }
        )
    }

    private func use(_ controller: TemporaryChatController) {
        controller.session?.chat.devSeedMessages([
            ChatMessage(role: .user, content: "question"),
            ChatMessage(role: .assistant, content: "answer"),
        ])
    }

    @Test("The toggle turns temporary mode on and off; an unused chat leaves without a warning")
    func toggleRoundTripWithoutInteraction() throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let controller = makeController(root: root)
        #expect(!controller.isActive)

        controller.toggle()
        #expect(controller.isActive)
        #expect(!controller.hasInteraction)

        controller.toggle()
        #expect(!controller.isActive)
        #expect(!controller.isConfirmingExit)
    }

    @Test("A used chat asks before it is lost, and Cancel keeps it")
    func usedChatWarnsAndCancelKeepsIt() throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let controller = makeController(root: root)
        controller.toggle()
        use(controller)
        #expect(controller.hasInteraction)

        var ran = false
        controller.leave { ran = true }
        #expect(controller.isConfirmingExit)
        #expect(controller.isActive)
        #expect(!ran)

        controller.cancelExit()
        #expect(controller.isActive)
        #expect(!controller.isConfirmingExit)
        #expect(!ran)
    }

    @Test("Discarding deletes the chat's files and then runs the pending action")
    func discardRunsTheAction() throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let controller = makeController(root: root)
        controller.toggle()
        use(controller)
        let id = try #require(controller.session?.id)
        let directory = TemporaryChatStorage.directory(for: id, in: root)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data("x".utf8).write(to: directory.appendingPathComponent("f"))

        var ran = false
        controller.leave { ran = true }
        controller.confirmDiscard()

        #expect(!controller.isActive)
        #expect(ran)
        #expect(!FileManager.default.fileExists(atPath: directory.path))
    }

    @Test("Leaving with nothing active just runs the action")
    func leaveWhenInactiveRunsImmediately() throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let controller = makeController(root: root)
        var ran = false
        controller.leave { ran = true }
        #expect(ran)
        #expect(!controller.isConfirmingExit)
    }

    @Test("The export snapshot carries the visible transcript")
    func exportSnapshotHasTheTranscript() throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let controller = makeController(root: root)
        controller.toggle()
        use(controller)
        let snapshot = try #require(controller.session?.exportSnapshot())

        #expect(snapshot.messages.map(\.content) == ["question", "answer"])
        #expect(ConversationExport.markdown(snapshot).contains("answer"))
    }

    // MARK: - Discard while work is still running

    /// Registers an extraction that ignores cancellation and publishes once
    /// released, the way a long scanned-PDF pass does.
    private func startBlockedExtraction(
        in cache: DocumentContentCache, id: UUID
    ) -> (release: () -> Void, task: Task<Void, Never>) {
        cache.beginPending(id)
        let generation = cache.generation(for: id)
        let (gate, open) = AsyncStream.makeStream(of: Void.self)
        let task = Task.detached {
            for await _ in gate {}
            defer { cache.finishPending(id) }
            cache.publish(
                id,
                entry: DocumentContentCache.Entry(filename: "scan.pdf", text: "late extracted text"),
                ifGenerationIs: generation
            )
        }
        cache.registerExtraction(id, task: task)
        return ({ open.finish() }, task)
    }

    @Test("An extraction that finishes after discard cannot write the folder back")
    func lateExtractionAfterDiscardWritesNothing() async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let session = makeSession(storageRoot: root)
        let id = UUID()
        let (release, task) = startBlockedExtraction(in: session.documentCache, id: id)

        session.close()
        release()
        await task.value

        #expect(!FileManager.default.fileExists(
            atPath: TemporaryChatStorage.directory(for: session.id, in: root).path))
        #expect(snapshot(of: root).isEmpty)
        #expect(session.documentCache.get(id) == nil)
    }

    @Test("Quit closes an unused temporary chat before the sweep, so a late extraction writes nothing")
    func lateExtractionAfterQuitWritesNothing() async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let controller = makeController(root: root)
        controller.toggle()
        let session = try #require(controller.session)
        let id = UUID()
        let (release, task) = startBlockedExtraction(in: session.documentCache, id: id)

        controller.closeForTermination()
        release()
        await task.value

        #expect(!controller.isActive)
        #expect(!FileManager.default.fileExists(atPath: root.path))
        #expect(session.documentCache.get(id) == nil)
    }

    @Test("An extraction registered after the cache closed is cancelled")
    func extractionRegisteredAfterCloseIsCancelled() async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = DocumentContentCache(diskDirectory: root.appendingPathComponent("documents"))
        cache.close()
        let id = UUID()
        cache.beginPending(id)
        let task = Task.detached {
            while !Task.isCancelled { await Task.yield() }
            cache.finishPending(id)
        }

        #expect(!cache.registerExtraction(id, task: task))
        await task.value
        #expect(task.isCancelled)
    }

    @Test("A page fetched after discard cannot write the folder back")
    func latePageAfterDiscardWritesNothing() throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let directory = root.appendingPathComponent("pages")
        let cache = BrowseContentCache(diskDirectory: directory)
        cache.put("https://example.com/a", entry: BrowseContentCache.Entry(
            title: nil, markdown: "before", finalURL: "https://example.com/a"))
        #expect(FileManager.default.fileExists(atPath: directory.path))

        cache.close()
        cache.put("https://example.com/b", entry: BrowseContentCache.Entry(
            title: nil, markdown: "after", finalURL: "https://example.com/b"))

        #expect(!FileManager.default.fileExists(atPath: directory.path))
        #expect(cache.get("https://example.com/a") == nil)
        #expect(cache.get("https://example.com/b") == nil)
    }

    // MARK: - Exit paths

    private final class ObservationFlag: @unchecked Sendable {
        var changed = false
    }

    @Test("The temporary toggle observes transcript changes without subscribing its parent")
    func toggleIsolatesTranscriptObservation() throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let chat = ChatViewModel(persistsConversations: false)
        let controller = makeController(root: root)
        var reply = ChatMessage(role: .assistant, content: "First token")
        chat.devSeedMessages([reply])
        let parent = ObservationFlag()
        withObservationTracking {
            _ = Color.clear.overlay(alignment: .topTrailing) {
                TemporaryChatToggleOverlay(chat: chat, controller: controller)
            }
        } onChange: {
            parent.changed = true
        }
        for _ in 0..<25 {
            reply.content += " next token"
            chat.devSeedMessages([reply])
        }
        #expect(!parent.changed)

        // The leaf still observes emptiness, so returning to New Chat reveals
        // the toggle without making the window shell observe the transcript.
        let leaf = ObservationFlag()
        withObservationTracking {
            _ = TemporaryChatToggleOverlay(chat: chat, controller: controller).body
        } onChange: {
            leaf.changed = true
        }
        chat.newConversation()
        #expect(leaf.changed)
        #expect(!parent.changed)
    }

    @Test("The window shell delegates temporary-toggle visibility to its leaf view")
    func toggleVisibilityStaysOutOfWindowShell() throws {
        let content = try strippedSource("Sources/Rapid/UI/ContentView.swift")
        #expect(content.contains("TemporaryChatToggleOverlay(chat:chat,controller:temporaryChat)"))
        #expect(!content.contains("chat.messages.isEmpty"))
    }

    private func strippedSource(_ relativePath: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let body = try String(
            contentsOf: root.appendingPathComponent(relativePath), encoding: .utf8)
        return CapabilityChipRenderGateSourceGuardTests.stripCommentsAndWhitespace(body)
    }

    @Test("Toggling temporary mode keeps the chat view and the normal chat's attachment drafts")
    func toggleKeepsTheChatViewState() throws {
        let content = try strippedSource("Sources/Rapid/UI/ContentView.swift")
        #expect(!content.contains(".id(temporaryChat"))
        #expect(content.contains("retainedDraftOwners:temporaryChat.isActive"))
        let chatView = try strippedSource("Sources/Rapid/UI/ChatView.swift")
        #expect(chatView.contains(".union(retainedDraftOwners)"))
    }

    @Test("Quit and the tray's New Chat go through the temporary chat exit path")
    func quitAndTrayUseTheExitPath() throws {
        let app = try strippedSource("Sources/Rapid/RapidApp.swift")
        #expect(app.contains("funcapplicationShouldTerminate("))
        #expect(app.contains("TemporaryChatController.askBeforeQuitting()"))
        #expect(app.contains("temporaryChat.closeForTermination()"))
        #expect(app.contains("browseCache:pages,networkSession:network"))
        let tray = try strippedSource("Sources/Rapid/UI/MenuBarController.swift")
        #expect(tray.contains("temporaryChat.leave{chat?.newConversation()}"))
        #expect(!tray.contains("AppDelegate.shared.chat?.newConversation()"))
    }

    // MARK: - Ordinary chats

    @Test("An ordinary chat still persists and keeps its memory store")
    func ordinaryChatStillPersists() async throws {
        let root = try scratchDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = root.appendingPathComponent("conversations.json")
        let suite = "rapid-temp-chat-memory-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let memory = MemoryStore(fileURL: root.appendingPathComponent("memory.json"), defaults: defaults)

        TemporaryChatCaptureProtocol.reset()
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [TemporaryChatCaptureProtocol.self]
        let chat = ChatViewModel(
            client: ChatStreamClient(
                baseURL: URL(string: "fake://temporary-chat")!,
                session: URLSession(configuration: config)
            ),
            memoryStore: memory,
            conversationStoreURL: store
        )
        chat.send("Remember this chat", alias: "test-model")
        try await waitForTurn(chat)
        ConversationStore.flush()

        let body = try #require(TemporaryChatCaptureProtocol.lastRequestBody)
        let json = try #require(JSONSerialization.jsonObject(with: body) as? [String: Any])
        #expect(json["cache_persist"] == nil)
        #expect(chat.memoryStore === memory)
        #expect(FileManager.default.fileExists(atPath: store.path))
        #expect(chat.conversations.count == 1)
    }
}

private final class NetworkSessionProbe: @unchecked Sendable {
    var seen: URLSession?
}

/// Records the host of every request and fails it, so nothing leaves the test.
private final class ToolRequestRecorder: URLProtocol, @unchecked Sendable {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var recorded: [String] = []

    static var hosts: [String] { lock.withLock { recorded } }
    static func reset() { lock.withLock { recorded = [] } }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.lock.withLock { Self.recorded.append(request.url?.host ?? "") }
        let response = HTTPURLResponse(
            url: request.url!, statusCode: 503, httpVersion: "HTTP/1.1", headerFields: nil
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

private final class TemporaryChatCaptureProtocol: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var lastRequestBody: Data?

    static func reset() { lastRequestBody = nil }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.lastRequestBody = Self.bodyData(from: request)
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: 200,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "text/event-stream"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        let body = """
        data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n
        data: [DONE]\n
        """.data(using: .utf8)!
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}

    private static func bodyData(from request: URLRequest) -> Data? {
        guard let stream = request.httpBodyStream else { return request.httpBody }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while true {
            let count = buffer.withUnsafeMutableBufferPointer { pointer in
                stream.read(pointer.baseAddress!, maxLength: pointer.count)
            }
            if count > 0 { data.append(buffer, count: count) }
            if count == 0 { return data }
            if count < 0 { return nil }
        }
    }
}

/// Accepts the request and never answers, so the turn stays in flight.
private final class TemporaryChatStallProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {}
    override func stopLoading() {}
}
