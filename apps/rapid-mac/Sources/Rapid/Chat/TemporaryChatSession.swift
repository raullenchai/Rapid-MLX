import Foundation

/// Where temporary chats keep the few things that must live on disk while one
/// is open. Everything under here is deleted when it ends, on quit, and at
/// the next launch.
enum TemporaryChatStorage {
    static let folderName = "temp-chat"

    static func root(
        applicationSupport: URL = ApplicationSupportLocator.applicationSupportRoot()
    ) -> URL {
        applicationSupport.appendingPathComponent(folderName, isDirectory: true)
    }

    static func directory(for windowID: UUID, in root: URL = root()) -> URL {
        root.appendingPathComponent(windowID.uuidString, isDirectory: true)
    }

    /// Gives one temporary chat its own chat process. That process keeps the
    /// chat in memory and ends when this app or the directory is gone.
    static func ownerEnvironment(
        in directory: URL,
        base: [String: String] = ProcessInfo.processInfo.environment
    ) -> [String: String] {
        let home = directory.appendingPathComponent("chat", isDirectory: true)
        // The process never creates this itself, so a closed chat stays gone.
        try? FileManager.default.createDirectory(
            at: home, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]
        )
        return base.merging([
            "RAPID_MLX_CHAT_HOME": home.path,
            "RAPID_MLX_CHAT_TEMPORARY_FOR": String(ProcessInfo.processInfo.processIdentifier),
        ]) { $1 }
    }

    static func remove(windowID: UUID, in root: URL = root()) {
        try? FileManager.default.removeItem(at: directory(for: windowID, in: root))
    }

    /// Crash recovery and quit: no window survives either, so nothing under
    /// the root is still wanted.
    static func removeAll(in root: URL = root()) {
        try? FileManager.default.removeItem(at: root)
    }
}

/// One temporary chat's state. Owns a view model that persists
/// nothing, and the private stores its tools and attachments write to.
@MainActor
final class TemporaryChatSession {
    let id: UUID
    let chat: ChatViewModel
    let documentCache: DocumentContentCache
    /// Search and weather go through this instead of `URLSession.shared`, whose
    /// cache and cookies persist on disk.
    let networkSession: URLSession

    private let pageCache: BrowseContentCache
    private let storageRoot: URL
    private var isClosed = false

    /// - Parameter makeTools: builds the window's tool registry around its own
    ///   document and page caches and ephemeral network session, so nothing
    ///   reaches the shared ones.
    init(
        id: UUID = UUID(),
        storageRoot: URL = TemporaryChatStorage.root(),
        server: ServerManager?,
        sampling: SamplingConfig?,
        backend: ChatBackend,
        client: ChatStreamClient = ChatStreamClient(),
        ownerClientFactory: (@Sendable () async throws -> any ChatTurnClient)? = nil,
        makeTools: (DocumentContentCache, BrowseContentCache, URLSession) -> any ToolRegistry
    ) {
        self.id = id
        self.storageRoot = storageRoot
        let directory = TemporaryChatStorage.directory(for: id, in: storageRoot)
        let documents = DocumentContentCache(
            diskDirectory: directory.appendingPathComponent("documents", isDirectory: true)
        )
        let pages = BrowseContentCache(
            diskDirectory: directory.appendingPathComponent("pages", isDirectory: true)
        )
        self.documentCache = documents
        self.pageCache = pages
        let network = URLSession(configuration: .ephemeral)
        self.networkSession = network
        self.chat = ChatViewModel(
            client: client,
            chatBackendConfig: ChatBackendConfig(pinnedTo: backend),
            ownerClientFactory: ownerClientFactory,
            ownerEnvironment: backend == .ownerV1
                ? TemporaryChatStorage.ownerEnvironment(in: directory) : ProcessInfo.processInfo.environment,
            tools: makeTools(documents, pages, network),
            sampling: sampling,
            customInstructions: .ephemeral(),
            memoryStore: nil,
            server: server,
            persistsConversations: false,
            documentCache: documents,
            generatesTitles: false,
            persistsPrefixCache: false
        )
    }

    /// The visible transcript as an exportable conversation.
    func exportSnapshot(now: Date = Date()) -> ChatConversation {
        ChatConversation(
            id: chat.activeConversationID,
            title: ConversationStore.title(from: chat.messages),
            messages: chat.messages,
            createdAt: now,
            updatedAt: now
        )
    }

    /// Idempotent. Stops in-flight work, closes both caches so late extractions
    /// and fetches cannot write again, then deletes this session's directory.
    func close() {
        guard !isClosed else { return }
        isClosed = true
        chat.stopAndPersist()
        networkSession.invalidateAndCancel()
        documentCache.close()
        pageCache.close()
        TemporaryChatStorage.remove(windowID: id, in: storageRoot)
    }
}
