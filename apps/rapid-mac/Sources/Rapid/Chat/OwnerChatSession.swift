import Foundation

/// Owns one in-memory projection and its inseparable applied cursor.
actor OwnerChatSession {
    /// Where a turn goes in the chat: after `message` ("" is the start), or as
    /// another answer to it.
    struct Position: Equatable, Sendable {
        var message: String
        var answersAgain = false
        /// The screen shows one of several versions of this chat.
        var branched = false
    }
    typealias Upload = (name: String, data: Data)
    /// A row on screen the harness never saw: a chat begun before it, or the
    /// part of an answer that was stopped.
    struct Earlier: Sendable {
        let role: ChatMessage.Role
        let text: String
        var attachments: [Upload] = []
        var localOnly = false
    }
    struct Target: Sendable {
        let url: URL
        let bearer: String?
        let model: String
        var settings = Settings()
        /// Answered by the cloud service, with `bearer` as its key.
        var isCloud = false

        func request(turnID: String, conversationID: String, branchID: String, revision: Int = 0, text: String = "", attachmentIDs: [String] = [], place: Position? = nil, earlier: [ChatWireEarlierMessage] = [], localSearch: FolderChatScope? = nil) -> ChatTurnRequest {
            ChatTurnRequest(turnID: turnID, conversationID: conversationID, branchID: branchID, expectedRevision: revision, text: text, attachmentIDs: attachmentIDs, inferenceURL: url.absoluteString, model: model, thinking: settings.thinking, actionTools: localSearch == nil, approvals: .default, temperature: settings.temperature, topP: settings.topP, repetitionPenalty: settings.repetitionPenalty, instructions: settings.instructions, reasoningEffort: settings.reasoningEffort, maxTokens: settings.maxTokens, mode: place?.answersAgain == true ? .regenerate : .append, fromMessageID: place?.message, earlier: earlier.isEmpty ? nil : earlier, inferenceAPIKey: bearer, localSearch: localSearch, disabledTools: settings.tools.disabled.isEmpty ? nil : settings.tools.disabled, askBeforeFetch: settings.tools.askBeforeFetch ? true : nil, webSearchProvider: settings.tools.searchProvider, webSearchAPIKey: settings.tools.searchKey, connectorTools: settings.tools.connectors.isEmpty ? nil : settings.tools.connectors, approvedConnectorTools: settings.tools.approvedConnectors.isEmpty ? nil : settings.tools.approvedConnectors)
        }
    }
    /// What Settings, this chat and saved memory ask of a turn, fixed when it is sent.
    struct Settings: Equatable, Sendable {
        var thinking = false
        var temperature = 0.7
        var topP: Double?
        var repetitionPenalty: Double?
        var maxTokens = 32768
        var instructions: String?
        var reasoningEffort: String?
        var tools = Tools()
    }
    /// What the person allows the model to use, from Settings.
    struct Tools: Equatable, Sendable {
        var disabled: [String] = []
        /// Show each web address before the model opens it.
        var askBeforeFetch = false
        var searchProvider: String?
        var searchKey: String?
        var connectors: [String] = []
        /// Connector tools that need no question.
        var approvedConnectors: [String] = []
    }
    enum State: Equatable, Sendable { case idle, streaming, reconnecting, finished, failed(String) }
    enum SessionError: Error { case busy, invalidConversation, permissionUnavailable }
    struct Snapshot: Sendable {
        let projection: ChatTurnProjection?
        var thinking: [Int: String] = [:]
        let state: State
        let unavailablePermissions: Set<String>
        /// Answered here and accepted; the harness is already acting on it.
        var answeredPermissions: Set<String> = []
    }
    private enum Resume: Error { case gap }
    private let clientProvider: @Sendable () async throws -> any ChatTurnClient
    private var client: (any ChatTurnClient)?
    private var reducer: ChatTurnReducer?
    private var state: State = .idle
    private var unavailable: [String: Int] = [:]
    private var answered: Set<String> = []
    private var observers: [UUID: AsyncStream<Snapshot>.Continuation] = [:]
    /// The folder the model may work in. None unless the person chose one.
    private let workspace: URL?
    private var conversationID: String?
    private var branchID: String?
    private var task: Task<Void, Never>?
    private var preparing = false
    private var stoppedWhilePreparing = false
    private var resolving: Set<String> = []

    init(connection: ChatOwnerConnection, conversationID: String? = nil, workspace: URL? = nil) {
        self.workspace = workspace?.resolvingSymlinksInPath().standardizedFileURL
        self.clientProvider = { try await connection.reconnect() }
        self.conversationID = conversationID
    }
    init(client: any ChatTurnClient, conversationID: String? = nil, workspace: URL? = nil) {
        self.workspace = workspace?.resolvingSymlinksInPath().standardizedFileURL
        self.clientProvider = { client }
        self.conversationID = conversationID
    }
    init(clientProvider: @escaping @Sendable () async throws -> any ChatTurnClient) {
        self.workspace = nil
        self.clientProvider = clientProvider
    }
    func close() {
        task?.cancel()
        task = nil
        for observer in observers.values { observer.finish() }
        observers.removeAll()
    }
    func ownerConversationID() -> String? { conversationID }
    func snapshot() -> Snapshot { Snapshot(projection: reducer?.projection, thinking: reducer?.thinking ?? [:], state: state, unavailablePermissions: Set((reducer?.projection.pendingPermissions ?? []).filter { unavailable[$0.opID] == $0.revision }.map(\.opID)), answeredPermissions: answered) }
    func snapshots() -> AsyncStream<Snapshot> {
        let id = UUID()
        return AsyncStream { continuation in
            observers[id] = continuation
            continuation.yield(snapshot())
            continuation.onTermination = { [weak self] _ in Task { await self?.removeObserver(id) } }
        }
    }
    private func removeObserver(_ id: UUID) { observers.removeValue(forKey: id) }
    private func publish() { let value = snapshot(); for observer in observers.values { observer.yield(value) } }

    func submit(text: String, target: Target, position: Position? = nil, earlier: [Earlier] = [], attachments: [Upload] = [], localSearch: FolderChatScope? = nil, onConversation: @Sendable (String) async -> Void = { _ in }, onAuthority: @Sendable (String, UUID?, String?) async throws -> Void = { _, _, _ in }) async throws {
        guard task == nil, !preparing else { throw SessionError.busy }
        preparing = true
        stoppedWhilePreparing = false
        defer { preparing = false }
        try checkPreparation()
        let client = try await clientProvider()
        try checkPreparation()
        self.client = client
        if localSearch != nil {
            guard attachments.isEmpty, try await client.supportsFolderChat() else {
                throw ChatOwnerTurnRejection(message: String(localized: "An older copy of Rapid-MLX is still running chat. Quit it, then send again."))
            }
        }
        try checkPreparation()
        let needsTurnSettings = target.settings.topP != nil || target.settings.repetitionPenalty != nil || target.settings.instructions != nil
        var isCurrent = true
        if target.isCloud { isCurrent = try await client.supportsCloud() }
        if isCurrent, needsTurnSettings { isCurrent = try await client.supportsTurnSettings() }
        let tools = target.settings.tools
        if isCurrent, tools != Tools() { isCurrent = try await client.supportsTurnTools() }
        if !isCurrent {
            // Never answer while quietly ignoring what the person asked for.
            throw ChatOwnerTurnRejection(message: String(localized: "An older copy of Rapid-MLX is still running chat. Quit it, then send again."))
        }
        try checkPreparation()
        // A chat the harness has not seen has only one place to go.
        let position = conversationID == nil ? nil : position
        if position != nil || !earlier.isEmpty, try await !client.supportsFromMessage() {
            throw ChatOwnerTurnRejection(message: String(localized: "An older copy of Rapid-MLX is still running chat. Quit it, then send again."))
        }
        try checkPreparation()
        let storeUUID = try await client.ownerStoreUUID()
        try checkPreparation()
        let conversation: ChatWireJSON
        if let conversationID { conversation = try await client.conversation(id: conversationID) }
        else { conversation = try await client.createConversation(workspace: workspace?.path) }
        guard case .object(let object) = conversation, case .string(let id) = object["id"] else { throw SessionError.invalidConversation }
        conversationID = id
        try await onAuthority(id, storeUUID, nil)
        await onConversation(id)
        try checkPreparation()
        guard case .string(let branch) = object["branch_id"],
              case .array(let branches) = object["branches"],
              let selected = branches.first(where: { if case .object(let b) = $0 { return b["id"] == .string(branch) }; return false }),
              case .object(let fields) = selected, case .integer(let revision) = fields["revision"] else { throw SessionError.invalidConversation }
        conversationID = id; branchID = branch
        // No row on screen has an id, yet the harness has answered here: a chat
        // from before ids were kept. Its own history is the complete one, until
        // a question is edited or asked again and only the screen is right.
        let continues = position?.message == "" && position?.branched != true && !earlier.isEmpty && revision > 0
        let place = continues ? nil : position
        var unseen: [ChatWireEarlierMessage] = []
        for row in continues ? [] : earlier {
            unseen.append(.init(role: row.role.rawValue, text: row.text, attachmentIDs: try await upload(row.attachments, to: id, client: client), localOnly: row.localOnly ? true : nil))
        }
        let attachmentIDs = try await upload(attachments, to: id, client: client)
        if localSearch != nil || object["local_search"] != nil { try await client.setFolderScope(conversationID: id, scope: localSearch) }
        try checkPreparation()
        let turnID = UUID().uuidString.lowercased()
        let request = target.request(turnID: turnID, conversationID: id, branchID: branch, revision: revision, text: text, attachmentIDs: attachmentIDs, place: place, earlier: unseen, localSearch: localSearch)
        try await onAuthority(id, storeUUID, turnID)
        try checkPreparation()
        reducer = ChatTurnReducer(turnID: turnID); unavailable = [:]; answered = []; state = .streaming; publish()
        task = Task { await self.run(request, client: client) }
    }
    private func upload(_ attachments: [Upload], to id: String, client: any ChatTurnClient) async throws -> [String] {
        var ids: [String] = []
        for attachment in attachments {
            try checkPreparation()
            ids.append(try await client.uploadAttachment(conversationID: id, name: attachment.name, data: attachment.data))
            try checkPreparation()
        }
        return ids
    }
    private func checkPreparation() throws {
        try Task.checkCancellation()
        if stoppedWhilePreparing { throw CancellationError() }
    }
    private func apply(_ event: ChatWireEnvelope) throws {
        guard var current = reducer else { return }
        let effect = try current.apply(event)
        reducer = current
        if effect == .resume(after: current.lastApplied) { throw Resume.gap }
        if effect == .applied { publish() }
    }
    private func run(_ request: ChatTurnRequest, client initialClient: any ChatTurnClient) async {
        var client = initialClient
        var initial = true
        var failures = 0
        while !Task.isCancelled, reducer?.projection.terminal == nil {
            let cursor = reducer?.lastApplied ?? 0
            do {
                let handler: ChatTurnEventHandler = { [weak self] event in try await self?.apply(event) }
                if initial { try await client.submit(request, after: 0, onEvent: handler); initial = false }
                else { try await client.stream(turnID: request.turnID, after: cursor, onEvent: handler) }
            } catch is CancellationError { break }
            catch {
                if case ChatTurnClientError.beforeHeaders = error {} else { initial = false }
                if Self.isPermanent(error) {
                    // A turn the UI can no longer follow must not keep running tools.
                    _ = try? await client.cancel(turnID: request.turnID)
                    state = .failed(error.localizedDescription); publish(); break
                }
            }
            if reducer?.projection.terminal == nil && !Task.isCancelled {
                failures = (reducer?.lastApplied ?? 0) > cursor ? 1 : failures + 1
                if failures >= 4 {
                    _ = try? await client.cancel(turnID: request.turnID)
                    state = .failed(String(localized: "Lost the connection to this answer. Try again.")); publish(); break
                }
                state = .reconnecting; publish()
                while !Task.isCancelled {
                    do {
                        try await Task.sleep(for: .milliseconds(250))
                        client = try await clientProvider()
                        self.client = client
                        break
                    } catch is CancellationError { break }
                    catch {
                        if Self.isPermanent(error) {
                            _ = try? await client.cancel(turnID: request.turnID)
                            state = .failed(error.localizedDescription); publish(); break
                        }
                        failures += 1
                        if failures >= 4 {
                            _ = try? await client.cancel(turnID: request.turnID)
                            state = .failed(String(localized: "Lost the connection to this answer. Try again.")); publish(); break
                        }
                    }
                }
                if Task.isCancelled { break }
                if case .failed = state { break }
                state = .streaming; publish()
            }
        }
        if reducer?.projection.terminal != nil { state = .finished; publish() }
        task = nil
    }
    /// Captured while the completed projection is current; reading never owns a turn.
    func completedGenerationReader() -> CompletedGenerationReader? {
        guard let client, let conversationID, let projection = reducer?.projection,
              projection.terminal?.outcome == .completed,
              let messageID = projection.terminal?.finalMessageID else { return nil }
        return CompletedGenerationReader(client: client, conversationID: conversationID,
                                         turnID: projection.turnID, messageID: messageID)
    }

    private static func isPermanent(_ error: Error) -> Bool {
        if error is ChatOwnerTurnRejection { return true }
        if let error = error as? ChatTurnClientError {
            switch error {
            case .http(let status): return (400..<500).contains(status) && status != 401
            case .invalidResponse, .invalidEndpoint, .invalidCursor: return true
            case .disconnected, .beforeHeaders: return false
            }
        }
        if let wire = error as? ChatWireError { return wire != .unexpectedEOF }
        return error is DecodingError
    }
    func stop() async throws {
        if preparing { stoppedWhilePreparing = true }
        guard let client, let turnID = reducer?.projection.turnID, reducer?.projection.terminal == nil else { return }
        var current = client
        var lastError: Error?
        for attempt in 0..<3 {
            do {
                if attempt > 0 { current = try await clientProvider(); self.client = current }
                _ = try await current.cancel(turnID: turnID)
                return
            } catch { lastError = error }
        }
        throw lastError!
    }
    func resolve(opID: String, decision: ChatPermissionResponse.Decision) async throws {
        guard let client, let permission = reducer?.projection.pendingPermissions.first(where: { $0.opID == opID }), unavailable[opID] != permission.revision, !resolving.contains(opID) else { throw SessionError.permissionUnavailable }
        resolving.insert(opID)
        defer { resolving.remove(opID) }
        do {
            let receipt = try await client.operation(opID: opID)
            guard case .object(let obj) = receipt, obj["id"] == .string(opID), obj["state"] == .string("intent"), obj["revision"] == .integer(permission.revision),
                  let expiry = Self.number(obj["expires_at"]), expiry > Date().timeIntervalSince1970,
                  permission.expiresAt > Date().timeIntervalSince1970,
                  reducer?.projection.pendingPermissions.contains(permission) == true else { throw SessionError.permissionUnavailable }
            _ = try await client.respond(ChatPermissionResponse(opID: opID, revision: permission.revision, decision: decision))
            answered.insert(opID)
            unavailable[opID] = permission.revision; publish()
        } catch {
            if case SessionError.permissionUnavailable = error {
                unavailable[opID] = permission.revision; publish()
            } else if case ChatTurnClientError.http(let status) = error, status == 404 || status == 409 {
                unavailable[opID] = permission.revision; publish()
            }
            throw error
        }
    }
    private static func number(_ value: ChatWireJSON?) -> Double? {
        switch value { case .integer(let n): Double(n); case .number(let n): n; default: nil }
    }
}

struct CompletedGenerationReader: Sendable {
    let client: any ChatTurnClient
    let conversationID: String
    let turnID: String
    let messageID: String
    func read() async -> SavedGenerationMetrics? {
        guard !Task.isCancelled,
              let saved = try? await client.generationMetrics(conversationID: conversationID, turnID: turnID),
              !Task.isCancelled, saved.turnID == turnID, saved.messageID == messageID else { return nil }
        return saved
    }
}
