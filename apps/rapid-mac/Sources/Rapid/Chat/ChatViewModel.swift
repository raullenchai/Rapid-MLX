import AppKit
import Foundation
import Observation

/// Per-window controller that ties ``SessionStore`` to a
/// ``ChatStreamClient``. The view owns a ``ChatViewModel`` and the model
/// owns the active streaming ``Task`` — that makes "stop" a single
/// ``task.cancel()`` instead of state-machine bookkeeping.
///
/// v0.3: the chat loop now drives the tool round-trip. When the model
/// returns ``finish_reason: "tool_calls"``, we run the referenced tools
/// (in parallel via ``TaskGroup``), append the ``role: "tool"`` results
/// to the transcript, open a fresh assistant placeholder, and start
/// another stream. The loop terminates on any non-tool finish reason
/// or after a tools-disabled synthesis round when ``maxToolExecutions`` is hit.
@MainActor
@Observable
final class ChatViewModel {
    /// Advances only for a completed, non-empty live reply, never restored history.
    private(set) var successfulReplyCount = 0
    /// Whether the reply that last advanced ``successfulReplyCount`` had code.
    private(set) var lastSuccessfulReplyHasCode = false

    private func noteSuccessfulReply(_ text: String) {
        lastSuccessfulReplyHasCode = ChatNextStepHint.containsCode(text)
        successfulReplyCount += 1
    }

    /// The ACTIVE conversation's live message buffer. All streaming /
    /// append / update goes through here; ``persistActive()`` snapshots it
    /// into ``conversations`` + disk at each turn boundary (M3 history).
    ///
    /// This is the visible root-to-leaf PATH, not the whole tree. Branching
    /// deliberately did not change that: every streaming write addresses a
    /// message by its index in this array, so keeping it linear left all of
    /// that untouched. The turns the user has branched away from live in
    /// ``branchedAway`` and are re-joined at persist time.
    ///
    /// Observation is written by hand for one reason: a streamed token that
    /// only lengthens the live answer must not invalidate everything that
    /// lists messages. The whole transcript, the composer and the model picker
    /// used to be rebuilt for every token, at a cost that grew with the length
    /// of the conversation. ``updateMessage(at:with:)`` changes the row
    /// without announcing it here and bumps ``liveTextRevision`` instead, which
    /// only ``streamingBody`` and ``liveReasoning(for:)`` observe. The value
    /// read from this property is always current; only the notification is
    /// narrower.
    private(set) var messages: [ChatMessage] {
        get {
            access(keyPath: \.messages)
            return messageStorage
        }
        set {
            withMutation(keyPath: \.messages) { messageStorage = newValue }
        }
        _modify {
            access(keyPath: \.messages)
            _$observationRegistrar.willSet(self, keyPath: \.messages)
            defer { _$observationRegistrar.didSet(self, keyPath: \.messages) }
            yield &messageStorage
        }
    }

    @ObservationIgnored private var messageStorage: [ChatMessage] = []

    /// Bumped when streamed text grew a row without changing anything else
    /// about it. See ``messages``.
    private var liveTextRevision = 0

    /// Nodes of the active conversation's tree that are NOT on the visible
    /// path — the answers a Regenerate replaced, the prompts an edit
    /// superseded, and everything that hung below them.
    ///
    /// Held apart from ``messages`` purely so the live buffer stays a plain
    /// linear array (see above). The two are concatenated back into one bag
    /// of nodes by ``persistActive`` and split apart again on load, so
    /// ``ChatConversation.messages`` remains the single serialised tree.
    private var branchedAway: [ChatMessage] = []

    /// Parent → last-chosen-child for the active conversation's forks. Kept
    /// alongside the split buffers and persisted with them; see
    /// ``ChatConversation/branchChoices`` for why it exists.
    private var branchChoices: [UUID: UUID] = [:]

    /// Monotonic stamp of the tree's SHAPE — bumped when nodes are added,
    /// moved between the two buffers, or removed. Streamed tokens landing in
    /// an existing row leave it alone.
    ///
    /// Exists for ``treeSnapshot``: the per-row queries (`branchPosition`,
    /// `deletionImpact`, `siblings`) run inside the transcript's ForEach, so
    /// they re-execute for every visible row on every render pass — including
    /// the pass after each streamed token. Rescanning and re-sorting
    /// `branchedAway + messages` there is quadratic in transcript length at
    /// thirty invalidations a second; reading a snapshot rebuilt only on
    /// shape changes is not.
    private var treeShapeVersion = 0

    /// The whole tree, indexed: rebuilt lazily whenever ``treeShapeVersion``
    /// moves. ``children`` groups are pre-sorted in sibling order.
    ///
    /// READ-ONLY by contract. Because content writes do not move the shape
    /// version, a snapshot built while an answer streams holds that row's
    /// EARLY value; only the fields that never mutate after append — id,
    /// role, parentID, createdAt — may be trusted from it. Every structural
    /// mutation (``selectBranch``, ``deleteMessage``) re-reads node VALUES
    /// from the live buffers via ``liveTree()`` before adopting or
    /// persisting; feeding ``nodes`` back into ``adoptTree`` would restore a
    /// truncated mid-stream answer over the finished one.
    private struct TreeSnapshot {
        var version = -1
        var nodes: [ChatMessage] = []
        var byID: [UUID: ChatMessage] = [:]
        var children: [UUID: [ChatMessage]] = [:]
        var roots: [ChatMessage] = []

        func childGroup(of parentID: UUID?) -> [ChatMessage] {
            guard let parentID else { return roots }
            return children[parentID] ?? []
        }
    }

    private var cachedTree = TreeSnapshot()

    /// The current tree snapshot, rebuilding it first if the shape moved.
    private func treeSnapshot() -> TreeSnapshot {
        if cachedTree.version == treeShapeVersion { return cachedTree }
        // Path first: if a corrupt store ever produces the same id in both
        // buffers, the visible row is the one that wins everywhere.
        let nodes = MessageTree.deduplicatingByID(messages + branchedAway)
        var snapshot = TreeSnapshot()
        snapshot.version = treeShapeVersion
        snapshot.nodes = nodes
        snapshot.byID.reserveCapacity(nodes.count)
        for node in nodes { snapshot.byID[node.id] = node }
        for node in nodes {
            if let parent = node.parentID {
                snapshot.children[parent, default: []].append(node)
            } else {
                snapshot.roots.append(node)
            }
        }
        for key in snapshot.children.keys {
            snapshot.children[key]?.sort(by: MessageTree.precedes)
        }
        snapshot.roots.sort(by: MessageTree.precedes)
        cachedTree = snapshot
        return snapshot
    }

    /// The whole tree with CURRENT node values, straight from the live
    /// buffers. The input to every structural mutation — never the cached
    /// snapshot, whose values may predate the tokens that streamed in since
    /// it was built.
    private func liveTree() -> [ChatMessage] {
        MessageTree.deduplicatingByID(messages + branchedAway)
    }

    /// Saved conversations, newest-updated first — the sidebar "Older"
    /// list. Loaded from disk on init; upserted whenever the active
    /// conversation gains a user turn.
    private(set) var conversations: [ChatConversation] = []

    /// User-created folders for filing conversations. Loaded from their own
    /// `folders.json` on init; see ``ConversationFolderStore`` for why the
    /// list is not stored alongside the transcripts.
    private(set) var folders: [ChatFolder] = []

    /// Identity of the conversation ``messages`` currently holds. A fresh
    /// UUID on launch (opens to an empty "Ask anything"); ``persistActive``
    /// upserts under this id once the user sends.
    private(set) var activeConversationID = UUID() {
        didSet {
            startAndSendIntent = StartAndSendIntent()
            if oldValue != activeConversationID { ownerApprovals = [:] }
        }
    }

    var startAndSendIntent = StartAndSendIntent()

    /// User-authored instructions for the open conversation. They are kept
    /// outside the visible transcript and merged into the wire-only system row.
    private(set) var conversationInstructions: String = ""

    /// Bumped on every conversation switch (new / select / delete). Each
    /// send captures the epoch; any streaming write or completion whose
    /// captured epoch no longer matches is discarded — so a stream that
    /// outlives a switch can't bleed tokens into, or persist over, the
    /// conversation the user moved to (codex BLOCKING).
    private var conversationEpoch = 0

    /// ``var`` not ``let`` because ``ChatStreamClient`` is a struct
    /// and ``send()`` re-targets ``client.baseURL`` to track
    /// ``ServerManager.activePort`` (v0.5.6 port-fallback) before each
    /// request. A class wrapper would have been an alternative but
    /// would force every test that constructs a model to either
    /// inject a real URLSession or thread a mock through both layers.
    private var client: ChatStreamClient
    private let chatBackendConfig: ChatBackendConfig
    let ownerDeletions: OwnerConversationDeletion
    /// Messages being handed to the chat server, which names a new chat then.
    @ObservationIgnored private var unnamedSends: [UUID: Int] = [:]
    private let ownerWorkspace: URL?
    private let ownerClientFactory: (@Sendable () async throws -> any ChatTurnClient)?
    /// Where this chat's process keeps itself; a temporary chat has its own.
    private let ownerEnvironment: [String: String]
    private(set) var folderChatScope: FolderChatScope?
    private(set) var folderChatTitle: String?

    func folderSourcePreview(_ source: ChatWireSource) async throws -> FolderSourcePreview {
        guard let id = conversations.first(where: { $0.id == activeConversationID })?.ownerConversationID,
              let attachmentID = source.attachmentID, source.url == nil,
              source.sourceID.hasPrefix("local-search:") else { throw ChatTurnClientError.invalidResponse }
        if let ownerClientFactory { return try await ownerClientFactory().sourcePreview(conversationID: id, attachmentID: attachmentID) }
        guard let connection = try await ChatOwnerConnection.connectIfEnabled(backend: .ownerV1, environment: ownerEnvironment) else { throw ChatOwnerConnectionError.ownerUnavailable }
        do {
            let client = try await connection.reconnect()
            let preview = try await client.sourcePreview(conversationID: id, attachmentID: attachmentID)
            await connection.close()
            return preview
        } catch { await connection.close(); throw error }
    }

    func startFolderChat(folderID: String, title: String) {
        newConversation()
        folderChatScope = FolderChatScope(folderIDs: [folderID])
        folderChatTitle = title
    }
    func removeFolderChatScope() {
        guard !isStreaming else { return }
        folderChatScope = nil
        folderChatTitle = nil
        persistActive(touching: false)
    }

    // MARK: Cloud conversations

    @ObservationIgnored private let cloudAccount: CloudAccountModel?
    /// Set only when a conversation is created, so one that started on this
    /// Mac can never be sent anywhere else.
    private(set) var cloudModelID: String?
    var isCloudChat: Bool { cloudModelID != nil }

    /// The cloud models to choose from: the account's, once one is connected.
    var cloudModels: [CloudModel] {
        guard let models = cloudAccount?.account?.models, !models.isEmpty else { return CloudModel.builtIn }
        return models
    }

    /// What to call this conversation's model.
    var cloudModelName: String {
        (cloudModels + CloudModel.builtIn).first { $0.id == cloudModelID }?.displayName ?? cloudModelID ?? ""
    }

    /// Later messages of this cloud conversation go to another cloud model.
    func changeCloudModel(to id: String) {
        guard isCloudChat, !isStreaming else { return }
        cloudModelID = id
    }

    /// Tied to the row it happened on, so deleting or branching away from that
    /// row can never leave an instruction that acts on another one.
    private var cloudStop: (row: UUID?, problem: CloudChatError, credit: Decimal?)?
    /// Why the newest cloud message has no complete answer.
    var cloudProblem: CloudChatError? {
        cloudStop.flatMap { $0.row == messages.last?.id ? $0.problem : nil }
    }

    /// The balance left when the last message was refused. A little credit can
    /// remain that is too small for a request, so only more than this is news.
    var cloudCreditWhenStopped: Decimal? { cloudStop?.credit }
    /// The newest message has no answer: refused, waiting for sign-in, or left
    /// over from an earlier launch.
    var cloudMessageIsUnanswered: Bool {
        isCloudChat && !isStreaming && (cloudProblem != nil || messages.last?.role == .user)
    }

    func startCloudConversation(model: String = CloudModel.standardID) {
        newConversation()
        startAndSendIntent = StartAndSendIntent()
        cloudModelID = model
    }

    /// A cloud model was picked: the text being written moves to a new cloud
    /// conversation, and goes out only if Send was already pressed.
    func continueInCloud(model: String = CloudModel.standardID) {
        let wasSent = startAndSendIntent.pending?.conversationID == activeConversationID
        let text = composerDraft
        let source = composerDraftKey
        if wasSent { clearComposerDraft() }
        startCloudConversation(model: model)
        if wasSent {
            send(text, alias: "")
        } else if !text.isEmpty, composerDraft.isEmpty {
            // With a new chat already being written, that text is shown and
            // this one stays in the conversation it belongs to.
            drafts.set("", for: source)
            composerDraft = text
        }
    }

    /// The way back: an unanswered message comes along as a draft.
    func continueOnThisMac() {
        let text = messages.last.flatMap { $0.role == .user ? $0.content : nil }
        newConversation()
        if let text, composerDraft.isEmpty { composerDraft = text }
    }

    /// Call when the account becomes available. Only a message that was
    /// refused for want of an account goes out by itself.
    func answerAfterSignIn() {
        guard cloudProblem == .signIn, messages.last?.role == .user else { return }
        answerCloudMessageAgain()
    }

    /// Ask again for the newest message's answer, without adding a copy of it.
    func answerCloudMessageAgain() {
        guard isCloudChat, !isStreaming,
              let index = messages.lastIndex(where: { $0.role == .user }) else { return }
        regenerateAnswer(afterUserAt: index, alias: "", supportsImageInput: false)
    }

    private var ownerSessions: [UUID: OwnerChatSession] = [:]
    private var ownerTurnIsRunning = false
    private var ownerStopRequested = false
    private var ownerConnections: [UUID: ChatOwnerConnection] = [:]
    struct OwnerApproval: Equatable {
        let opID: String
        let tool: String
        let title: String
        let summary: String
        let preview: String
        let unavailable: Bool
    }
    private(set) var ownerApprovals: [String: OwnerApproval] = [:]

    /// Tool runner. An ``EmptyToolRegistry`` short-circuits the tool-call
    /// request shape (we send no ``tools:`` field and the server emits plain
    /// content), which is what unit tests and the no-tools build get.
    let tools: any ToolRegistry

    /// Hard cap on tool executions within a single user turn. Three leaves
    /// room for the useful search → open page → refine pattern without making
    /// a user wait through a long local-model loop. After the budget is spent
    /// we give the model one tools-disabled round to synthesize what it has.
    private let maxToolExecutions: Int = 3

    /// Local document paging does not consume the general external-tool budget.
    private let maxDocumentReads: Int = 12

    nonisolated static let documentToolNames: Set<String> = ["read_document"]

    /// File readers are useful only when a document exists in the untrimmed history.
    /// Images have their own input path and cannot be read by read_document.
    nonisolated static func conversationHasAttachedDocument(_ messages: [ChatMessage]) -> Bool {
        messages.contains { !$0.fileAttachments.isEmpty }
    }

    nonisolated static func offeredDefinitions(
        enabled: [ToolDefinition],
        hasAttachedDocument: Bool,
        toolExecutionsLeft: Int,
        documentReadsLeft: Int,
        maxDocumentReads: Int
    ) -> [ToolDefinition] {
        var offered = enabled.filter {
            hasAttachedDocument || !documentToolNames.contains($0.function.name)
        }
        if toolExecutionsLeft == 0 {
            // Document reads may outlive the external tool budget — but
            // only for a model that actually reads. Without this gate a
            // runaway caller of external tools just spins on
            // budget-exhausted error rows instead of reaching the bounded
            // synthesis (golden journey: tool-loop-budget).
            if documentReadsLeft < maxDocumentReads {
                offered = offered.filter { Self.documentToolNames.contains($0.function.name) }
            } else {
                offered = []
            }
        }
        if documentReadsLeft == 0 {
            offered = offered.filter { !Self.documentToolNames.contains($0.function.name) }
        }
        return offered
    }

    nonisolated static let toolBudgetSynthesisPreamble = """
    The tool-use budget for this turn is exhausted. Do not request or describe any more tool calls. Answer the user's question now using the evidence already present in the conversation. If that evidence is insufficient, say what remains uncertain.
    """

    /// Per-tool on/off flags, persisted in ``UserDefaults`` under keys of the
    /// form ``rapid.tools.enabled.<name>``. Every tool defaults to enabled;
    /// an explicit stored Bool wins. ``enabledDefinitions`` filters disabled
    /// tools out before they reach the model, and the loop also gates dispatch
    /// so a model that invents a disabled name gets a clean refusal instead.
    private(set) var disabledTools: Set<String>

    /// ``UserDefaults`` suite the tool flags live in. Injectable so tests can
    /// use a fresh in-memory suite per case.
    private let toolDefaults: UserDefaults

    private static func toolEnabledKey(_ name: String) -> String {
        "rapid.tools.enabled.\(name)"
    }

    /// Set while a stream is in flight. UI reads this to show the stop
    /// button instead of send.
    /// The assistant message currently streaming, as (id, text).
    ///
    /// A projection rather than a stored property: it exists so exactly one
    /// view can observe the growing string, instead of every row observing
    /// the whole `messages` array. Nil once nothing is streaming.
    var streamingBody: StreamingBody? {
        _ = liveTextRevision
        guard isStreaming,
              let m = messages.last(where: { $0.role == .assistant && $0.status == .streaming })
        else { return nil }
        return StreamingBody(id: m.id, text: m.content)
    }

    /// The live turn's thinking text, for the one view that shows it growing.
    /// Nil once that message is no longer streaming.
    func liveReasoning(for id: UUID) -> String? {
        _ = liveTextRevision
        return messages.last(where: { $0.id == id && $0.status == .streaming })?.reasoning
    }

    struct StreamingBody: Equatable {
        let id: UUID
        let text: String
    }

    private(set) var isStreaming: Bool = false {
        didSet {
            // A turn just ended (stream finished, failed, or was stopped) —
            // snapshot the final exchange into history + disk. Covers every
            // completion path without hooking each one.
            if oldValue && !isStreaming && !suppressesTurnBoundaryActions {
                persistActive()
                scheduleBackgroundAssist()
                scheduleMemoryExtraction()
            }
        }
    }

    /// Switches snapshot the interrupted conversation explicitly with
    /// `touching: false`; their `isStreaming` transition must not also run the
    /// ordinary completed-turn persistence path.
    private var suppressesTurnBoundaryActions = false

    /// The model alias used for the most recent turn, captured at
    /// ``beginAssistantTurn`` so the background memory extractor can
    /// address the same engine after the stream finishes.
    private var lastTurnAlias: String?
    /// Most recent transport / parse error. Cleared on the next ``send``.
    /// Shown as a banner above the compose bar so the user knows what
    /// went wrong without scraping the log tail.
    private(set) var lastError: String?
    /// Structured counterpart to ``lastError`` used by the shared failure
    /// view to choose a recovery action without parsing display copy.
    private(set) var lastFailureKind: FailureDiagnosis.Kind?
    /// Which model ``lastError`` is about.
    ///
    /// Without this the readiness surface had to guess, and it guessed
    /// "whatever is selected right now" — so after `kimi-k2.6` failed to
    /// start, choosing `bonsai-1.7b-2bit` re-labelled Kimi's error as
    /// Bonsai's. A failure belongs to the model that actually failed;
    /// recording the alias is what lets a later surface decide whether
    /// the failure is still the user's current problem.
    ///
    /// Cleared in lockstep with ``lastError``. Note this scopes only the
    /// BANNER — the failed turn stays in the transcript either way.
    private(set) var lastFailureAlias: String?

    private var inflight: Task<Void, Never>?

    /// Follow-ups belong to the visible turn and are cancelled when it moves.
    private var backgroundAssist: Task<Void, Never>?

    private struct TitleTask {
        let token: UUID
        let task: Task<Void, Never>
    }

    /// Titles belong to saved conversation identities, not the visible turn.
    private var titleTasks: [UUID: TitleTask] = [:]

    /// Chips under the last answer. Never persisted — a restored transcript
    /// shows no suggestions, which is right: they were about a moment.
    private(set) var followUp: FollowUpState = .idle

    /// The message the current chips belong to. Publishing is gated on this
    /// still being the last row, which covers a new turn, an edit, a retry,
    /// and a conversation switch in one condition.
    private(set) var followUpAnchorID: UUID?

    enum FollowUpState: Equatable {
        /// Nothing asked for, or nothing came back.
        case idle
        /// Asked; the rail is holding its space so the arrival costs no layout.
        case pending
        case ready([String])
    }

    /// Tests that exercise turn replay can disable disk I/O so seeded
    /// transcripts never read or overwrite the user's conversation history.
    /// Production keeps the default enabled.
    private let persistsConversations: Bool
    private let persistsPrefixCache: Bool
    private let conversationStoreURL: URL?
    private var drafts = ConversationDrafts()
    @ObservationIgnored private var draftSaveTask: Task<Void, Never>?

    private var composerDraftKey: String {
        conversations.contains(where: { $0.id == activeConversationID })
            ? activeConversationID.uuidString : ConversationDrafts.newChatKey
    }

    var composerDraft: String {
        get { drafts.text(for: composerDraftKey) }
        set {
            drafts.set(newValue, for: composerDraftKey)
            guard persistsConversations else { return }
            draftSaveTask?.cancel()
            draftSaveTask = Task { [weak self] in
                do { try await Task.sleep(for: .milliseconds(500)) }
                catch { return }
                self?.saveDrafts()
            }
        }
    }

    /// Preserve the draft until submission is accepted, then clear it before sending.
    @discardableResult
    func submitComposerDraft(
        hasAttachments: Bool,
        canSubmit: () -> Bool,
        submit: (String) -> Void
    ) -> Bool {
        let text = composerDraft
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || hasAttachments else { return false }
        guard canSubmit() else { return false }
        clearComposerDraft()
        submit(text)
        return true
    }

    /// Called after the readiness gate, before send can save a new conversation.
    func clearComposerDraft() {
        drafts.set("", for: composerDraftKey)
        saveDrafts()
    }

    private func saveDrafts() {
        draftSaveTask?.cancel()
        draftSaveTask = nil
        guard persistsConversations else { return }
        ConversationDraftStore.save(
            drafts,
            to: ConversationDraftStore.companionURL(forConversationStore: conversationStoreURL)
        )
    }

    /// v0.4.14: user-mutable sampling knobs. Optional in the init
    /// signature so existing tests don't have to spin one up — they
    /// fall back to the v0.4.12 hard-coded defaults via
    /// ``ChatStreamClient.Request``'s own default parameters.
    /// Production code (``RapidApp.init``) always passes a real
    /// ``SamplingConfig`` reading from ``UserDefaults``.
    let sampling: SamplingConfig?

    /// Global custom instructions shared with Settings.
    let customInstructions: CustomInstructionsConfig

    /// Persistent memory entries. Injected into the system prompt and
    /// updated by the background extractor after each completed turn.
    /// Optional so unit tests can construct a viewmodel without a real
    /// memory store; production wires this from ``RapidApp.init``.
    let memoryStore: MemoryStore?

    /// v0.5.1: live handle on the embedded server so the chat loop can
    /// resolve `request.model` against the alias currently being served
    /// instead of trusting the picker bar's state. Mirrors the global
    /// "loaded model" model used by Ollama and LM Studio — outgoing
    /// requests follow whatever the backend has resident. Optional so
    /// unit tests can construct a viewmodel without spinning up a real
    /// process; production wires this from ``RapidApp.init``.
    private weak var server: ServerManager?

    /// App-owned lifecycle signal for a real, visible assistant completion.
    /// Kept as a callback so chat has no dependency on telemetry policy.
    private let onProductValueDelivered: @MainActor (ProductValueKind) -> Void
    private let onImageReplyDelivered: @MainActor () -> Void
    /// Injectable so conversation deletion can remove extracts in isolated tests.
    private let documentCache: DocumentContentCache
    /// Off for surfaces with no conversation list to name.
    private let generatesTitles: Bool

    init(
        client: ChatStreamClient = ChatStreamClient(),
        chatBackendConfig: ChatBackendConfig = ChatBackendConfig(pinnedTo: .legacy),
        ownerClientFactory: (@Sendable () async throws -> any ChatTurnClient)? = nil,
        ownerWorkspace: URL? = nil,
        ownerEnvironment: [String: String] = ProcessInfo.processInfo.environment,
        tools: any ToolRegistry = EmptyToolRegistry(),
        toolDefaults: UserDefaults = .standard,
        sampling: SamplingConfig? = nil,
        customInstructions: CustomInstructionsConfig? = nil,
        memoryStore: MemoryStore? = nil,
        server: ServerManager? = nil,
        persistsConversations: Bool = true,
        conversationStoreURL: URL? = nil,
        onProductValueDelivered: @escaping @MainActor (ProductValueKind) -> Void = { _ in },
        onImageReplyDelivered: @escaping @MainActor () -> Void = {},
        documentCache: DocumentContentCache = .shared,
        generatesTitles: Bool = true,
        persistsPrefixCache: Bool = true,
        cloudAccount: CloudAccountModel? = nil
    ) {
        self.client = client
        self.cloudAccount = cloudAccount
        self.chatBackendConfig = chatBackendConfig
        self.ownerClientFactory = ownerClientFactory
        self.ownerWorkspace = ownerWorkspace
        self.ownerEnvironment = ownerEnvironment
        self.ownerDeletions = OwnerConversationDeletion(url: persistsConversations ? OwnerConversationDeletion.companionURL(for: conversationStoreURL) : nil, clientProvider: ownerClientFactory ?? { try await ChatOwnerConnection.deletionClient(environment: ownerEnvironment) })
        self.tools = tools
        self.toolDefaults = toolDefaults
        self.sampling = sampling
        self.customInstructions = customInstructions ?? CustomInstructionsConfig()
        self.memoryStore = memoryStore
        self.server = server
        self.persistsConversations = persistsConversations
        self.persistsPrefixCache = persistsPrefixCache
        self.conversationStoreURL = conversationStoreURL
        self.onProductValueDelivered = onProductValueDelivered
        self.onImageReplyDelivered = onImageReplyDelivered
        self.documentCache = documentCache
        self.generatesTitles = generatesTitles
        // Absent preferences enable tools; explicit stored false disables them.
        var disabled = Set<String>()
        for def in tools.definitions {
            let name = def.function.name
            let enabled = toolDefaults.object(forKey: Self.toolEnabledKey(name)) as? Bool
                ?? true
            if !enabled { disabled.insert(name) }
        }
        self.disabledTools = disabled
        let loaded = persistsConversations
            ? ConversationStore.load(from: conversationStoreURL)
            : []
        let deletionIDs = Set(ownerDeletions.intents.map(\.id))
        let repaired = Self.repairInterruptedStreams(loaded.filter { !deletionIDs.contains($0.id) })
        self.conversations = repaired.conversations
        if persistsConversations && (repaired.changed || repaired.conversations.count != loaded.count) {
            ConversationStore.save(repaired.conversations, to: conversationStoreURL)
        }
        self.folders = persistsConversations
            ? ConversationFolderStore.load(from: Self.folderStoreURL(for: conversationStoreURL))
            : []
        if persistsConversations {
            drafts = ConversationDraftStore.load(
                from: ConversationDraftStore.companionURL(forConversationStore: conversationStoreURL)
            ).pruned(keeping: Set(conversations.map(\.id)))
        }
        ownerDeletions.commitLocalRemoval = { [weak self] in
            guard let self else { throw OwnerConversationDeletion.Failure.unavailable }
            if self.persistsConversations { try await ConversationStore.saveAuthority(self.conversations, to: self.conversationStoreURL) }
        }
        ownerDeletions.awaitsName = { [weak self] id in self?.unnamedSends[id] != nil }
        ownerDeletions.scheduleRetry()
    }

    /// The folder file that sits beside whichever conversation store is in
    /// use, so an injected test store keeps its folders in the same temp
    /// directory instead of touching the real one.
    private static func folderStoreURL(for conversationStore: URL?) -> URL? {
        ConversationFolderStore.companionURL(forConversationStore: conversationStore)
    }

    /// Toggle a tool from the UI. Persists to ``UserDefaults`` so the choice
    /// survives an app restart.
    func setToolEnabled(_ name: String, _ enabled: Bool) {
        toolDefaults.set(enabled, forKey: Self.toolEnabledKey(name))
        if enabled {
            disabledTools.remove(name)
        } else {
            disabledTools.insert(name)
        }
    }

    /// Active tool definitions — the registry minus anything the user has
    /// toggled off. Computed every send so a mid-session toggle takes effect on
    /// the next turn without re-initialising the chat loop.
    var enabledDefinitions: [ToolDefinition] {
        tools.definitions.filter { !disabledTools.contains($0.function.name) }
    }

    /// Just the built-in tools, for Settings → Tools.
    ///
    /// Issue #1716: since the registry became a ``CompositeToolRegistry``,
    /// ``tools/definitions`` also carries connector tools. Those get their own
    /// switch in Settings → Experimental, backed by a different defaults key
    /// (``MCPToolRegistry``). Listing them in both panels would give one tool
    /// two independent off switches — flip the wrong one and the tool stays
    /// live with no indication why. Each surface owns exactly its own set.
    ///
    /// Falls back to the whole registry when it isn't a composite, which is
    /// what unit tests and the dev-snapshot harness construct.
    var builtinDefinitions: [ToolDefinition] {
        (tools as? CompositeToolRegistry)?.builtin.definitions ?? tools.definitions
    }

    // MARK: - Conversation history (M3)

    /// Snapshot the active conversation into ``conversations`` + disk. A
    /// no-op until the user has actually sent something (no empty rows in
    /// the sidebar). Title is derived from the first user message.
    ///
    /// - Parameter touching: whether this counts as *activity*. Only a real
    ///   change to the transcript should refresh ``updatedAt`` and bubble the
    ///   row to the top. Merely opening a conversation to read it, or leaving
    ///   it to start a new one, archives the buffer without claiming the user
    ///   did anything to it — otherwise clicking through history silently
    ///   reshuffles the sidebar, and the list stops reflecting when each
    ///   conversation was last *worked on*.
    private func persistActive(touching: Bool = true) {
        guard messages.contains(where: { $0.role == .user }) else { return }
        let now = Date()
        // Title comes from the VISIBLE path: the sidebar row must match the
        // conversation the user sees, not a prompt they branched away from.
        let title = ConversationStore.title(from: messages)
        // The visible path and the branches it was split from go to SEPARATE
        // fields. `messages` stays a linear transcript so a downgrade renders
        // the conversation the user was looking at instead of a flattened pile
        // of alternatives; `branches` is a new key an old build ignores.
        //
        // The leaf pointer is only meaningful once alternatives exist — for a
        // linear conversation the decoder's `messages.last` fallback IS the
        // leaf. Omitting it keeps every branching key absent from a
        // conversation that never branched.
        let leaf = branchedAway.isEmpty ? nil : messages.last?.id
        if conversations.contains(where: { $0.id == activeConversationID }) {
            conversations = ConversationOrdering.updating(
                conversations,
                id: activeConversationID,
                touching: touching,
                at: now
            ) { conversation in
                conversation.folderChatScope = folderChatScope
                conversation.folderChatTitle = folderChatTitle
                conversation.cloudModel = cloudModelID
                conversation.messages = messages
                conversation.branches = branchedAway
                conversation.activeLeafID = leaf
                conversation.branchChoices = branchChoices
                // A renamed row keeps its name. Re-deriving unconditionally
                // meant the next streamed token silently reverted the user's
                // rename back to the first prompt's opening words.
                // Two owners can take the title away from the derivation:
                // the user (a rename) and the background titler. Neither may
                // be reverted by the next streamed token.
                if !conversation.hasCustomTitle && !conversation.hasGeneratedTitle {
                    conversation.title = title
                }
                conversation.customInstructions = Self.normalizedInstruction(
                    conversationInstructions
                )
            }
        } else {
            // A suggestion sends without consuming the composer. Carry its
            // untouched text through the unsaved -> saved identity transition.
            // Normal sends have already cleared the reserved slot at the gate.
            drafts.set(drafts.text(for: ConversationDrafts.newChatKey), for: activeConversationID.uuidString)
            drafts.set("", for: ConversationDrafts.newChatKey)
            saveDrafts()
            conversations.insert(
                ChatConversation(
                    id: activeConversationID,
                    title: title,
                    messages: messages,
                    branches: branchedAway,
                    activeLeafID: leaf,
                    branchChoices: branchChoices,
                    createdAt: now,
                    updatedAt: now,
                    customInstructions: Self.normalizedInstruction(conversationInstructions),
                    backend: isOwnerBackedChat ? .ownerV1 : nil,
                    folderChatScope: folderChatScope, folderChatTitle: folderChatTitle,
                    cloudModel: cloudModelID
                ),
                at: 0
            )
        }
        saveConversations()
    }

    // MARK: - Background assist (titles, follow-ups)

    /// A persisted streaming row has no task that can ever finish it. Repair
    /// assistant rows on both the visible path and stored branches without
    /// changing conversation ordering metadata.
    nonisolated static func repairInterruptedStreams(
        _ conversations: [ChatConversation]
    ) -> (conversations: [ChatConversation], changed: Bool) {
        var repaired = conversations
        var changed = false
        for conversationIndex in repaired.indices {
            for messageIndex in repaired[conversationIndex].messages.indices
            where repaired[conversationIndex].messages[messageIndex].role == .assistant
                && repaired[conversationIndex].messages[messageIndex].status == .streaming {
                finaliseCancellation(
                    message: &repaired[conversationIndex].messages[messageIndex]
                )
                changed = true
            }
            for messageIndex in repaired[conversationIndex].branches.indices
            where repaired[conversationIndex].branches[messageIndex].role == .assistant
                && repaired[conversationIndex].branches[messageIndex].status == .streaming {
                finaliseCancellation(
                    message: &repaired[conversationIndex].branches[messageIndex]
                )
                changed = true
            }
        }
        return (repaired, changed)
    }

    /// The reader's stream and visible turn's follow-up request.
    ///
    /// Folded into one helper so every navigation and replay path applies the
    /// same turn-scoped cancellation and rail cleanup.
    /// Every discarded session's live turn is cancelled first: once its
    /// transcript and approval controls are gone, the owner must not keep
    /// running tools on the user's behalf.
    private func discardOwnerSessions() {
        let sessions = Array(ownerSessions.values)
        ownerSessions.removeAll()
        let connections = Array(ownerConnections.values)
        ownerConnections.removeAll()
        Task {
            for session in sessions { try? await session.stop() }
            for session in sessions { await session.close() }
            for connection in connections { await connection.close() }
        }
    }

    private func cancelInflightWork() {
        inflight?.cancel()
        inflight = nil
        backgroundAssist?.cancel()
        backgroundAssist = nil
        // The rail belongs to the assist, so it is torn down with it. Keeping
        // this here rather than at the call sites is the same argument the
        // helper was created for, and the same bug: of the six sites, three
        // remembered to put the rail away and three did not. A cancelled
        // assist exits without publishing, so nothing downstream clears the
        // anchor — and `ChatView` mounts the rail on the anchor alone, at a
        // fixed height whatever it shows.
        clearFollowUps()
    }

    private func cancelTitleTask(for conversationID: UUID) {
        titleTasks.removeValue(forKey: conversationID)?.task.cancel()
    }

    /// A settled assistant answer worth building on.
    struct SettledTurn: Equatable {
        let assistantID: UUID
        let lastUserText: String
        /// The answer being followed up on. Used as the language reference,
        /// because it is longer and more representative of the conversation
        /// than a user message that might be one English word.
        let assistantText: String
    }

    /// The transcript ends in an answer a reader could act on, or nil.
    ///
    /// Mirrors ``MessageRow``'s `showsAssistantActions`: an answer worth a
    /// Copy button is an answer worth following up on, and keeping the two
    /// judgements the same means chips never appear under a row that offers
    /// no other affordance. Adds one clause of its own — a turn the reader
    /// stopped is one they did not want more of.
    nonisolated static func settledTurn(_ messages: [ChatMessage]) -> SettledTurn? {
        // Sources and notices follow an answer without being part of it.
        guard let last = messages.last(where: { $0.wireVisibility == .model }),
              last.role == .assistant,
              last.status == .complete,
              // ``finaliseCancellation`` marks a stopped turn this way.
              last.errorMessage != ChatMessage.stoppedMarker,
              !last.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              // A tool-dispatch shell is scaffolding, not an answer.
              (last.toolCalls?.isEmpty ?? true),
              let user = messages.last(where: { $0.role == .user })
        else { return nil }
        return SettledTurn(
            assistantID: last.id, lastUserText: user.content, assistantText: last.content
        )
    }

    /// Is this the first exchange — the only one that gets a title?
    nonisolated static func isFirstExchange(_ messages: [ChatMessage]) -> Bool {
        messages.filter { $0.role == .user }.count == 1
    }

    /// Whether text-only background requests can run alongside the reader's.
    ///
    /// The vision lane is not inherently serialised: the live engine reports
    /// concurrency through `concurrentTextRequests`. Older engines without
    /// that field keep the conservative lane-name rule: text or an absent
    /// lane allows. Unknown profiles and mismatched aliases also allow.
    /// Requests remain bounded by max_tokens, a deadline, and cancellation
    /// on send.
    nonisolated static func laneAllowsBackgroundWork(
        _ profile: ServerModelProfile?, alias: String
    ) -> Bool {
        guard let profile,
              profile.id.caseInsensitiveCompare(alias) == .orderedSame
        else { return true }
        if let concurrent = profile.concurrentTextRequests { return concurrent }
        guard let servingLane = profile.servingLane else { return true }
        return servingLane == "text"
    }

    var backgroundCompletionClient: BackgroundCompletionClient {
        BackgroundCompletionClient(cachePersist: persistsPrefixCache ? nil : false)
    }

    /// Ask the model to name this conversation and to propose what to ask
    /// next. Runs at the turn boundary; every reason not to is checked here,
    /// on the main actor, before anything is spawned.
    private func scheduleBackgroundAssist() {
        // Last turn's chips are stale the moment this turn ends, whatever
        // happens next.
        followUp = .idle
        followUpAnchorID = nil

        // A cloud conversation is answered by the cloud alone, and only when
        // the person asks: no titles or suggestions on either side.
        guard !isCloudChat else { return }
        guard let server, case .ready(let alias) = server.state else { return }
        guard Self.laneAllowsBackgroundWork(server.activeModelProfile, alias: alias) else { return }
        guard let turn = Self.settledTurn(messages) else { return }

        let conversationID = activeConversationID
        let epoch = conversationEpoch
        let transcript = messages
        let client = backgroundCompletionClient
        followUp = .pending
        followUpAnchorID = turn.assistantID
        // Alias, endpoint, and credential are one lifecycle snapshot. Reading
        // port/bearer later from inside the task could pair a stale alias with
        // a replacement server after a model switch.
        let scheduledTarget = BackgroundCompletionClient.Target(
            port: server.activePort,
            bearer: server.activeBearer,
            alias: alias
        )

        if generatesTitles {
            scheduleTitle(for: conversationID, transcript: transcript) { _ in
                guard let target = Self.revalidatedBackgroundTarget(
                    scheduledTarget,
                    state: server.state,
                    activePort: server.activePort,
                    activeBearer: server.activeBearer
                ) else { return nil }
                guard let prompt = ConversationTitleSuggestion.messages(forFirstExchange: transcript)
                else { return nil }
                return await client.complete(
                    prompt, target: target, maxTokens: 24,
                    temperature: 0.2, deadline: .seconds(15)
                )
            }
        }

        backgroundAssist = Task { [weak self] in
            guard let self else { return }
            guard let target = Self.revalidatedBackgroundTarget(
                scheduledTarget,
                state: server.state,
                activePort: server.activePort,
                activeBearer: server.activeBearer
            ) else {
                self.clearFollowUps(anchoredTo: turn.assistantID)
                return
            }
            let followUpPrompt = FollowUpSuggestion.messages(forTurn: transcript)
            let suggestions: String?
            if let followUpPrompt {
                suggestions = await client.complete(
                    followUpPrompt, target: target, maxTokens: 96,
                    temperature: 0.6, topP: 0.95, deadline: .seconds(8)
                )
            } else {
                suggestions = nil
            }
            guard !Task.isCancelled, epoch == self.conversationEpoch else {
                self.clearFollowUps(anchoredTo: turn.assistantID)
                return
            }
            self.publishFollowUps(
                suggestions, anchoredTo: turn.assistantID,
                excluding: turn.lastUserText, reference: turn.assistantText
            )
        }
    }

    /// Schedule one title attempt for a saved conversation. The injected
    /// completer keeps identity and cancellation behavior independently
    /// testable from server readiness.
    func scheduleTitle(
        for conversationID: UUID,
        transcript: [ChatMessage],
        completer: @escaping @MainActor @Sendable ([ChatMessage]) async -> String?
    ) {
        guard titleTasks[conversationID] == nil,
              let conversation = conversations.first(where: { $0.id == conversationID }),
              !conversation.hasCustomTitle,
              // Do not require a first exchange here: a cancelled or failed
              // attempt must remain eligible on a later completed turn.
              !conversation.hasGeneratedTitle,
              ConversationTitleSuggestion.messages(forFirstExchange: transcript) != nil
        else { return }

        let reference = ConversationTitleSuggestion.reference(forFirstExchange: transcript)
        let token = UUID()
        let task = Task { [weak self] in
            let title = await completer(transcript)
            guard !Task.isCancelled else { return }
            self?.finishTitleTask(title, for: conversationID, token: token, reference: reference)
        }
        titleTasks[conversationID] = TitleTask(token: token, task: task)
    }

    private func finishTitleTask(
        _ title: String?, for conversationID: UUID, token: UUID, reference: String?
    ) {
        guard titleTasks[conversationID]?.token == token else { return }
        titleTasks.removeValue(forKey: conversationID)
        if let title { applyGeneratedTitle(title, to: conversationID, reference: reference) }
    }

    func hasPendingTitleTask(for conversationID: UUID) -> Bool {
        titleTasks[conversationID] != nil
    }

    /// Keep a background request bound to the server generation that
    /// scheduled it.
    ///
    /// The task starts cooperatively, so a stop, restart, or model switch can
    /// occur after ``scheduleBackgroundAssist`` captures `.ready` but before
    /// this check executes. Returning the original snapshot only when all
    /// lifecycle-facing fields still agree prevents a stale alias from being
    /// sent to a replacement endpoint.
    static func revalidatedBackgroundTarget(
        _ scheduled: BackgroundCompletionClient.Target,
        state: ServerState,
        activePort: Int,
        activeBearer: String?
    ) -> BackgroundCompletionClient.Target? {
        guard state == .ready(alias: scheduled.alias),
              activePort == scheduled.port,
              activeBearer == scheduled.bearer
        else { return nil }
        return scheduled
    }

    /// Show the chips, if they are still about the answer on screen.
    ///
    /// Split out rather than left inline so the staleness rule is reachable
    /// from a test without a server — the same reason
    /// ``finishStartupCancellation`` is its own method.
    func publishFollowUps(
        _ raw: String?,
        anchoredTo anchorID: UUID,
        excluding lastUserText: String,
        reference: String? = nil
    ) {
        // One condition covers a switched conversation, a deleted one, a new
        // turn, and an edit or retry that rewrote the tail.
        guard messages.last?.id == anchorID else {
            clearFollowUps()
            return
        }
        guard let raw else { clearFollowUps(); return }
        let questions = FollowUpSuggestion.parse(
            raw, excluding: lastUserText, reference: reference
        )
        guard !questions.isEmpty else { clearFollowUps(); return }
        // Sets the anchor as well as the state. `scheduleBackgroundAssist`
        // already set it before spawning, but publishing one without the other
        // is a combination the screen can never show — ``ChatView`` mounts the
        // rail on the anchor — so the two are written together here rather
        // than depending on a caller having done half the job.
        followUpAnchorID = anchorID
        followUp = .ready(questions)
    }

    /// Put the rail away.
    ///
    /// Clearing the anchor as well as the state is the load-bearing half:
    /// ``ChatView`` mounts the rail on the anchor alone, and the rail holds a
    /// fixed 40pt whatever it is showing. Leaving the anchor set after a
    /// failure — a deadline, unparseable output, a script mismatch, all of
    /// which are common — left an empty band under the answer until the next
    /// turn. Shrinking the document is safe; it is growth the scroll probe
    /// cannot absorb.
    func clearFollowUps() {
        followUp = .idle
        followUpAnchorID = nil
    }

    /// Clear a rail only while it still belongs to the finishing assist.
    ///
    /// Cancellation is cooperative. A superseded request may resume after a
    /// newer turn has already installed its own rail, so task-local cleanup
    /// must compare ownership rather than clearing shared presentation state
    /// unconditionally.
    func clearFollowUps(anchoredTo anchorID: UUID) {
        guard followUpAnchorID == anchorID else { return }
        clearFollowUps()
    }

    /// Land a machine-generated title. Silent on every rejection.
    ///
    /// Addresses the conversation by id rather than by "whichever is active",
    /// so a late reply cannot rename the wrong row — the epoch check above
    /// already dropped it, and this makes the write safe even if that check
    /// were ever relaxed.
    ///
    /// Deliberately does not touch `updatedAt`: naming a row is not working
    /// on it, so the sidebar must not reshuffle. Same choice
    /// ``renameConversation`` makes, and for the same reason.
    func applyGeneratedTitle(_ raw: String, to id: UUID, reference: String? = nil) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        guard !conversations[index].hasCustomTitle else { return }
        guard !conversations[index].hasGeneratedTitle else { return }
        guard let title = ConversationTitleSuggestion.parse(raw, reference: reference) else { return }
        conversations[index].title = title
        conversations[index].hasGeneratedTitle = true
        saveConversations()
    }

    // MARK: - Conversation row actions (rename / pin / archive)

    /// Rename a saved conversation.
    ///
    /// Trimmed, and blank input is rejected rather than accepted as an empty
    /// row label — an unnamed row already has a sensible derived title, so
    /// "clear the name" is better served by the caller not committing.
    /// Setting ``hasCustomTitle`` is what stops ``persistActive`` re-deriving
    /// the title from the transcript on the next save.
    ///
    /// A rename is not conversation *activity*, so ``updatedAt`` and the row's
    /// position are left alone — the same reasoning ``ConversationOrdering``
    /// applies to merely opening a conversation.
    @discardableResult
    func renameConversation(_ id: UUID, to newTitle: String) -> Bool {
        let trimmed = newTitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return false }
        conversations[index].title = trimmed
        conversations[index].hasCustomTitle = true
        saveConversations()
        return true
    }

    /// Pin / unpin a conversation. Pinned rows get their own sidebar section
    /// above the date buckets.
    func setConversationPinned(_ id: UUID, _ pinned: Bool) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        guard conversations[index].isPinned != pinned else { return }
        conversations[index].isPinned = pinned
        // Pinning something archived is contradictory — the row would be
        // pinned to a list it isn't in. Surfacing it is the intent.
        if pinned { conversations[index].isArchived = false }
        saveConversations()
    }

    /// Archive / unarchive a conversation. Archiving is deliberately NOT a
    /// delete: the transcript stays on disk and the row remains reachable
    /// from the sidebar's Archived section, which is why — unlike Delete —
    /// it needs no confirmation and is one click to undo.
    ///
    /// Archiving the OPEN conversation leaves it open. Closing the transcript
    /// out from under the user would turn a filing action into an unexpected
    /// navigation, and re-reading what you just archived is normal.
    func setConversationArchived(_ id: UUID, _ archived: Bool) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        guard conversations[index].isArchived != archived else { return }
        conversations[index].isArchived = archived
        if archived { conversations[index].isPinned = false }
        saveConversations()
    }

    /// Update the instruction layer for the open conversation. Existing saved
    /// chats are written immediately; a brand-new empty chat is persisted with
    /// its first user turn, avoiding an empty row in the sidebar.
    func setConversationInstructions(_ value: String) {
        guard value != conversationInstructions else { return }
        conversationInstructions = value
        guard let index = conversations.firstIndex(where: { $0.id == activeConversationID }) else {
            return
        }
        conversations[index].customInstructions = Self.normalizedInstruction(value)
        saveConversations()
    }

    private func saveConversations() {
        guard persistsConversations else { return }
        ConversationStore.save(conversations, to: conversationStoreURL)
    }

    // MARK: - Folders

    /// Create a folder. Returns nil for a blank name rather than making an
    /// unnamed row the user then can't tell apart from any other.
    ///
    @discardableResult
    func createFolder(named rawName: String) -> ChatFolder? {
        guard let name = ChatFolder.normalizedName(rawName) else { return nil }
        guard !folderNameExists(name) else { return nil }
        let folder = ChatFolder(name: name)
        folders.append(folder)
        saveFolders()
        return folder
    }

    @discardableResult
    func renameFolder(_ id: UUID, to rawName: String) -> Bool {
        guard let name = ChatFolder.normalizedName(rawName) else { return false }
        guard let index = folders.firstIndex(where: { $0.id == id }) else { return false }
        guard folders[index].name != name else { return true }
        guard !folderNameExists(name, excluding: id) else { return false }
        folders[index].name = name
        saveFolders()
        return true
    }

    /// Delete a folder WITHOUT deleting the conversations filed in it.
    ///
    /// The transcripts are the valuable thing; the folder is just where the
    /// user put them. Unfiling them returns the rows to the date buckets,
    /// which is recoverable — deleting them would not be. Same restraint
    /// ``setConversationArchived`` shows for the same reason.
    ///
    /// Clearing ``folderID`` eagerly (rather than leaning on the render-time
    /// orphan fallback) is what keeps a later folder created with a recycled
    /// id from silently adopting rows that were never filed into it.
    func deleteFolder(_ id: UUID) {
        guard folders.contains(where: { $0.id == id }) else { return }
        folders.removeAll { $0.id == id }
        var unfiled = false
        for index in conversations.indices where conversations[index].folderID == id {
            conversations[index].folderID = nil
            unfiled = true
        }
        saveFolders()
        if unfiled { saveConversations() }
    }

    /// File a conversation into a folder, or pass nil to unfile it.
    ///
    /// Filing is not conversation *activity*: ``updatedAt`` and the row's
    /// position are left alone, matching rename / pin / archive and the
    /// contract ``ConversationOrdering`` states.
    ///
    /// **Filing un-archives.** The sidebar shows archived rows only in the
    /// Archived disclosure, ahead of any folder, so filing one without this
    /// would record the folder and change nothing you can see — the row stays
    /// where it was and the action reads as broken. Putting something in a
    /// folder means wanting it in that folder; surfacing it is what makes the
    /// gesture honest. Unfiling (`nil`) deliberately does NOT re-archive:
    /// there is no earlier state to restore, and silently archiving a row the
    /// user only wanted out of a folder would hide it entirely.
    func moveConversation(_ id: UUID, toFolder folderID: UUID?) {
        guard let index = conversations.firstIndex(where: { $0.id == id }) else { return }
        // An id for a folder that no longer exists would file the row into a
        // section that never renders — i.e. it would look deleted.
        if let folderID, !folders.contains(where: { $0.id == folderID }) { return }
        let needsSurfacing = folderID != nil && conversations[index].isArchived
        guard conversations[index].folderID != folderID || needsSurfacing else { return }
        conversations[index].folderID = folderID
        if needsSurfacing { conversations[index].isArchived = false }
        saveConversations()
    }

    private func saveFolders() {
        guard persistsConversations else { return }
        ConversationFolderStore.save(
            folders,
            to: Self.folderStoreURL(for: conversationStoreURL)
        )
    }

    func folderNameExists(_ name: String, excluding excludedID: UUID? = nil) -> Bool {
        folders.contains {
            $0.id != excludedID
                && $0.name.compare(name, options: [.caseInsensitive, .diacriticInsensitive])
                    == .orderedSame
        }
    }

    /// Load a saved conversation into the transcript, archiving whatever is
    /// currently open first. Cancels any in-flight stream.
    func selectConversation(_ id: UUID) {
        saveDrafts()
        guard id != activeConversationID else { return }
        discardOwnerSessions()
        cancelInflightWork()
        finaliseInterruptedLiveTurn()
        persistActive(touching: false)
        conversationEpoch &+= 1
        // No stored conversation can hold a `.streaming` row here: init repairs
        // the loaded history, and every switch finalises the live turn above
        // before archiving it.
        guard let conv = conversations.first(where: { $0.id == id }) else { return }
        // Seed BEFORE adopting — the stored map is what tells ``adoptTree``
        // where the user was inside each branch of the incoming conversation.
        branchChoices = conv.branchChoices
        adoptTree(conv.allMessages, activeLeafID: conv.activeLeafID ?? conv.messages.last?.id)
        conversationInstructions = conv.customInstructions ?? ""
        folderChatScope = conv.folderChatScope
        folderChatTitle = conv.folderChatTitle
        cloudModelID = conv.cloudModel
        cloudStop = nil
        activeConversationID = id
        lastError = nil
        lastFailureKind = nil
        lastFailureAlias = nil
    }

    /// Deletes a conversation and all document extracts in its full branch tree.
    func deleteConversation(_ id: UUID) {
        if let row = conversations.first(where: { $0.id == id }), row.backend == .ownerV1 {
            do {
                try ownerDeletions.enqueue(OwnerDeletionIntent(id: id, conversationID: row.ownerConversationID, storeUUID: row.ownerStoreUUID, turnID: row.ownerTurnID))
            } catch {
                lastError = String(localized: "Couldn't save the server deletion request. Conversation was kept.")
                return
            }
        }
        if id == activeConversationID { discardOwnerSessions() }
        cancelTitleTask(for: id)
        var attachmentIDs: Set<UUID> = []
        if id == activeConversationID {
            attachmentIDs.formUnion(liveTree().flatMap { $0.fileAttachments.map(\.id) })
        }
        if let stored = conversations.first(where: { $0.id == id }) {
            attachmentIDs.formUnion(stored.allMessages.flatMap { $0.fileAttachments.map(\.id) })
        }

        // If deleting the OPEN conversation, tear down the live transcript
        // FIRST — otherwise the `isStreaming = false` below fires
        // persistActive() via didSet while the deleted messages + id are
        // still active, re-inserting the conversation we just removed.
        if id == activeConversationID {
            cancelInflightWork()
            conversationEpoch &+= 1
            messages.removeAll()
            branchedAway.removeAll()
            treeShapeVersion += 1
            branchChoices.removeAll()
            conversationInstructions = ""
            folderChatScope = nil
            folderChatTitle = nil
            cloudModelID = nil
            cloudStop = nil
            activeConversationID = UUID()
            isStreaming = false          // messages now empty → persistActive no-ops
            lastError = nil
            lastFailureKind = nil
            lastFailureAlias = nil
        }
        conversations.removeAll { $0.id == id }
        drafts.remove(id)
        saveDrafts()
        saveConversations()
        documentCache.remove(contentsOf: attachmentIDs)
        ownerDeletions.scheduleRetry()
    }

    // MARK: - In-memory message storage

    /// Load a stored tree into the split live representation: the visible
    /// path into ``messages``, everything else into ``branchedAway``.
    ///
    /// The inverse of the re-join in ``persistActive``. Splitting on load and
    /// merging on save is what lets the streaming path keep addressing
    /// messages by index into a plain linear array while the conversation as
    /// a whole is still a tree.
    private func adoptTree(_ tree: [ChatMessage], activeLeafID: UUID?) {
        let path = MessageTree.activePath(
            in: tree,
            activeLeafID: activeLeafID,
            preferring: branchChoices
        )
        let visible = Set(path.map(\.id))
        messages = path
        branchedAway = tree.filter { !visible.contains($0.id) }
        treeShapeVersion += 1
        // Record which way this path went at every fork it crosses. MERGED,
        // not replaced: forks that are not on this path keep the position
        // they had, which is the whole point — stepping to a sibling must not
        // wipe out where the user was inside the branch they just left.
        branchChoices.merge(MessageTree.choices(along: path)) { _, new in new }
    }

    /// Append a message and return its index in ``messages``.
    @discardableResult
    private func appendMessage(_ message: ChatMessage) -> Int {
        // Every append extends the visible path, so the new node's parent is
        // whatever currently ends it. Setting the link here — at the single
        // funnel every send / stream / tool-result append already goes
        // through — is what keeps the tree connected without touching any of
        // those call sites.
        var linked = message
        if linked.parentID == nil {
            linked.parentID = messages.last?.id
        }
        messages.append(linked)
        treeShapeVersion += 1
        return messages.count - 1
    }

    /// Overwrite the message at ``index`` when it is still in range.
    private func updateMessage(at index: Int, with message: ChatMessage) {
        guard messages.indices.contains(index) else { return }
        // Streamed tokens replace a row's CONTENT, which the branch metadata
        // snapshot does not care about. Only a write that moves the row to a
        // different node — new id or new parent — is a shape change; today no
        // caller does that, and this guard keeps the invariant honest if one
        // ever starts to.
        if messages[index].id != message.id || messages[index].parentID != message.parentID {
            treeShapeVersion += 1
        }
        if Self.onlyLiveTextGrew(from: messageStorage[index], to: message) {
            messageStorage[index] = message
            liveTextRevision &+= 1
        } else {
            messages[index] = message
        }
    }

    /// Whether a write to a streaming answer changed nothing but the length of
    /// its answer or thinking text. The first visible character of either is
    /// NOT such a write: it swaps the typing indicator for the text's own row.
    static func onlyLiveTextGrew(from old: ChatMessage, to new: ChatMessage) -> Bool {
        guard old.role == .assistant, old.status == .streaming, new.status == .streaming,
              old.content.isEmpty == new.content.isEmpty,
              old.reasoning.contains(where: { !$0.isWhitespace })
                == new.reasoning.contains(where: { !$0.isWhitespace })
        else { return false }
        var expected = old
        expected.content = new.content
        expected.reasoning = new.reasoning
        return expected == new
    }

    /// Streaming write guarded on the sending conversation's epoch: a
    /// no-op once the user has switched conversations under the stream, so
    /// a stale/cancelled stream can't overwrite a message in — or, via the
    /// completion path, persist — the conversation now on screen.
    private func writeStreamMessage(at index: Int, epoch: Int, _ message: ChatMessage) {
        guard epoch == conversationEpoch else { return }
        updateMessage(at: index, with: message)
    }

    /// Snapshot of the message at ``index``, or ``nil`` when out of range.
    private func currentMessage(index: Int) -> ChatMessage? {
        guard messages.indices.contains(index) else { return nil }
        return messages[index]
    }

    /// Persist attachment delivery progress on the user turn itself. Failed
    /// empty assistant placeholders are intentionally removed from later wire
    /// history, so they cannot safely own this focus state or retry budget.
    private func applyImageDeliveryEvent(
        messageID: UUID?,
        event: ImageDeliveryEvent,
        epoch: Int
    ) {
        guard epoch == conversationEpoch else { return }
        Self.applyImageDeliveryEvent(
            in: &messages,
            messageID: messageID,
            event: event
        )
    }

    enum ImageDeliveryEvent: Sendable {
        case accepted
        case terminalRejection
        case transientFailure
        case abandoned
    }

    /// Pure state machine for the request lifecycle. Matching by persisted
    /// message identity prevents a late response from changing a newer image
    /// turn after conversation branching or editing. A first pre-token failure
    /// remains eligible for one implicit retry; the second quarantines that
    /// image. Cancellation or startup failure does not spend the retry budget.
    static func applyImageDeliveryEvent(
        in messages: inout [ChatMessage],
        messageID: UUID?,
        event: ImageDeliveryEvent
    ) {
        guard let messageID,
              let index = messages.firstIndex(where: { $0.id == messageID })
        else { return }

        switch event {
        case .accepted:
            // An explicit Retry may prove a previously rejected image works.
            messages[index].imageDeliveryStatus = .accepted
        case .terminalRejection:
            // Once the server emits a token, a later transport failure means
            // the response was interrupted, not that the image was rejected.
            guard messages[index].imageDeliveryStatus != .accepted else { return }
            messages[index].imageDeliveryStatus = .rejected
        case .transientFailure:
            switch messages[index].imageDeliveryStatus {
            case .accepted, .rejected:
                return
            case .retryable:
                messages[index].imageDeliveryStatus = .rejected
            case .pending, nil:
                messages[index].imageDeliveryStatus = .retryable
            }
        case .abandoned:
            // Only a newly-created request owns `.pending`. A cancelled retry
            // preserves its prior retryable/rejected state by identity.
            if messages[index].imageDeliveryStatus == .pending {
                messages[index].imageDeliveryStatus = nil
            }
        }
    }

    /// Start a fresh conversation — drops the transcript and any stale
    /// error banner. The in-flight stream (if any) is cancelled first.
    func newConversation() {
        discardOwnerSessions()
        saveDrafts()
        cancelInflightWork()
        finaliseInterruptedLiveTurn()
        persistActive(touching: false)
        conversationEpoch &+= 1
        let isUnsentChat = messages.isEmpty && conversationInstructions.isEmpty && folderChatScope == nil
        let queued = startAndSendIntent
        messages.removeAll()
        branchedAway.removeAll()
        treeShapeVersion += 1
        branchChoices.removeAll()
        conversationInstructions = ""
        folderChatScope = nil
        folderChatTitle = nil
        cloudModelID = nil
        cloudStop = nil
        activeConversationID = UUID()
        if isUnsentChat { startAndSendIntent = queued.following(emptyChatTo: activeConversationID) }
        lastError = nil
        lastFailureKind = nil
        lastFailureAlias = nil
    }

    /// DEV-ONLY: replace the transcript with a fixed set of messages so
    /// the `DevSnapshot` harness can render a populated chat. Never called
    /// in normal use (only from the env-gated snapshot path).
    func devSeedMessages(_ seeded: [ChatMessage]) {
        // Chain the fixture into a tree. Callers hand over a plain linear
        // array, which in tree terms is a set of parentless roots — the
        // transcript would render as a single turn, and a Regenerate on it
        // would branch from nothing. Same repair the ``ChatConversation``
        // initialiser applies, for the same reason.
        messages = MessageTree.repairingLegacyChain(seeded)
        branchedAway.removeAll()
        treeShapeVersion += 1
        branchChoices.removeAll()
    }

    /// Fires a detached background task to review the completed exchange
    /// and upsert any durable facts into ``memoryStore``. Called from the
    /// ``isStreaming`` didSet when a turn ends; never blocks the UI or
    /// competes with an active stream because it runs on a separate task.
    private func scheduleMemoryExtraction() {
        guard !isCloudChat, let memoryStore, memoryStore.isEnabled else { return }
        guard let alias = lastTurnAlias else { return }
        guard messages.count >= 2 else { return }
        let conversationID = activeConversationID
        let turnMessages: [(role: String, content: String)] = messages
            .filter { $0.role == .user || $0.role == .assistant }
            .map { (role: $0.role.rawValue, content: $0.content) }
        let baseURL = client.baseURL
        let bearer = server?.activeBearer

        Task { [weak self] in
            // The network call hops off MainActor via URLSession's async
            // implementation; we only return to the main actor for the
            // store mutation below.
            guard !Task.isCancelled else { return }
            let extractor = MemoryExtractor(
                baseURL: baseURL,
                bearerToken: bearer
            )
            do {
                let operations = try await extractor.extract(
                    model: alias,
                    messages: turnMessages
                )
                for operation in operations {
                    switch operation {
                    case .add(let content):
                        memoryStore.upsert(content: content, conversationID: conversationID)
                    case .remove(let content):
                        let matching = memoryStore.entries.first {
                            $0.content.localizedCaseInsensitiveContains(content)
                                || content.localizedCaseInsensitiveContains($0.content)
                        }
                        if let match = matching {
                            memoryStore.remove(id: match.id)
                        }
                    }
                }
            } catch {
                // Memory extraction is best-effort; a failure here is
                // invisible to the user and logged only if diagnostics
                // capture it. The next completed turn gets another chance.
            }
        }
    }

    /// Whether the harness answers the next message. A chat begun with the
    /// previous engine moves over with that message; one the harness has
    /// stored never moves back, whatever the setting says by then. One it
    /// could not be reached for can, which is when the setting is needed.
    var isOwnerBackedChat: Bool {
        if isCloudChat || folderChatScope != nil || chatBackendConfig.chatBackend == .ownerV1 { return true }
        let row = conversations.first { $0.id == activeConversationID }
        return row?.backend == .ownerV1 && row?.ownerConversationID != nil
    }

    /// Append the user message, open a placeholder assistant row, and
    /// kick off the streaming task. The text field clears immediately on
    /// the caller's side.
    func send(
        _ text: String,
        alias: String,
        supportsImageInput: Bool? = nil,
        imageAttachments: [ChatImageAttachment] = [],
        fileAttachments: [ChatFileAttachment] = []
    ) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !imageAttachments.isEmpty || !fileAttachments.isEmpty else { return }
        guard !isStreaming else { return }
        if isCloudChat && (!imageAttachments.isEmpty || !fileAttachments.isEmpty) {
            lastError = String(localized: "Cloud conversations are text only for now. Remove the attachments to send.")
            return
        }
        if folderChatScope != nil && (!imageAttachments.isEmpty || !fileAttachments.isEmpty) {
            lastError = String(localized: "Folder chat uses saved folder passages. Remove attachments before sending.")
            return
        }

        // The reader has taken the wheel. Anything we were asking the model
        // on our own account stops now — it would land on a transcript that
        // has moved on, and on the serialised vision lane it would be sitting
        // in front of the turn they just asked for.
        cancelInflightWork()
        cancelTitleTask(for: activeConversationID)

        let user = ChatMessage(
            role: .user,
            content: trimmed,
            imageAttachments: imageAttachments,
            imageDeliveryStatus: imageAttachments.isEmpty ? nil : .pending,
            fileAttachments: ChatFileAttachment.fittedForMessage(fileAttachments),
            status: .complete
        )
        _ = appendMessage(user)
        // Surface the conversation in the sidebar immediately — before the
        // (possibly cold, ~minute) model load — so "Older" reflects the
        // send the instant it happens, not only once the reply lands.
        persistActive()

        let resolvedImageCapability = supportsImageInput
            ?? ModelBrandStyle.supportsImageInput(forAlias: alias)
        beginAssistantTurn(
            alias: alias,
            supportsImageInput: resolvedImageCapability,
            imageMessageID: imageAttachments.isEmpty ? nil : user.id
        )
    }

    /// Test seam for lifecycle assertions that need the current turn to be
    /// fully drained. Awaiting the owned task is deterministic under runner
    /// load; polling ``isStreaming`` with a wall-clock deadline is not.
    func _testingWaitForCurrentTurn() async {
        await inflight?.value
    }

    /// Open a streaming assistant turn under whatever currently ends the
    /// visible path, and drive it to completion.
    ///
    /// Split out of ``send`` so a regeneration can answer the user turn ALREADY
    /// in the transcript instead of appending a copy of it. Getting that wrong
    /// branches at the wrong level: the replacement answer would hang under a
    /// duplicate prompt, making it a sibling of the original *question* rather
    /// than of the original *answer*, and the `‹ n/m ›` control would never
    /// see the two answers as alternatives at all.
    private func beginAssistantTurn(
        alias: String,
        supportsImageInput: Bool,
        imageMessageID: UUID? = nil
    ) {
        let placeholder = ChatMessage(role: .assistant, status: .streaming)
        let placeholderIndex = appendMessage(placeholder)

        lastError = nil
        lastFailureKind = nil
        lastFailureAlias = nil
        lastTurnAlias = alias
        isStreaming = true

        let answeredByOwner = isOwnerBackedChat
        if answeredByOwner, let index = conversations.firstIndex(where: { $0.id == activeConversationID }) {
            conversations[index].backend = .ownerV1
        }
        let epoch = conversationEpoch
        if isCloudChat {
            cloudStop = nil
            inflight = Task { [weak self] in
                await self?.sendViaCloud(placeholderIndex: placeholderIndex, epoch: epoch)
            }
            return
        }
        // Freeze both user-authored layers for this turn. Changing Settings in
        // another window takes effect on the next send, not halfway through a
        // multi-round tool exchange.
        let globalInstruction = customInstructions.global
        let chatInstruction = conversationInstructions
        let memoryContext = memoryStore?.formattedForPrompt()
        inflight = Task { [weak self] in
            guard let self else { return }

            // Bring the model up if it isn't serving yet. The user's
            // turn is already in the transcript, so a load that takes a
            // minute — or fails — costs them nothing they typed.
            // `ensureServing` short-circuits when we are already serving
            // this alias, so the warm path pays only a state read.
            if let server {
                let ready = await server.ensureServing(
                    alias: alias,
                    hfPath: startupHFPath,
                    estimatedMemoryGB: nil,
                    replacementGroup: .assistant
                )
                // A user Stop during the (possibly cold, multi-second)
                // bring-up cancels THIS task. That is a deliberate
                // cancel, not a start failure — route it through the
                // cancel contract, never the "Couldn't start" failure
                // row + error banner. Checked BEFORE `ready`: a Stop
                // that lands the instant the model reaches ``.ready``
                // returns `ready == true`, yet must still not stream and
                // must still reset `isStreaming`.
                guard !Task.isCancelled else {
                    finishStartupCancellation(
                        placeholderIndex: placeholderIndex,
                        imageMessageID: imageMessageID,
                        epoch: epoch
                    )
                    return
                }
                guard ready else {
                    finishWithStartupFailure(
                        placeholderIndex: placeholderIndex,
                        alias: alias,
                        imageMessageID: imageMessageID,
                        epoch: epoch
                    )
                    return
                }
            }
            guard !Task.isCancelled else {
                finishStartupCancellation(
                    placeholderIndex: placeholderIndex,
                    imageMessageID: imageMessageID,
                    epoch: epoch
                )
                return
            }

            // v0.5.6: re-target the chat client at
            // ``ServerManager.activePort`` so a PortAllocator fallback
            // from the default port → +1 routes to the actual rapid-mlx
            // the child started. MUST run after the ensureServing await:
            // ``activePort`` is only assigned inside ``start``.
            if let server, server.activePort != 0 {
                client.baseURL = ChatStreamClient.loopbackURL(port: server.activePort)
            }

            if answeredByOwner {
                // Read only now: a model that was just started brings its own limits.
                let settings = ownerTurnSettings(global: globalInstruction, conversation: chatInstruction, memoryContext: memoryContext)
                await sendViaOwner(text: messages[placeholderIndex - 1].content, alias: alias, settings: settings, placeholderIndex: placeholderIndex, epoch: epoch)
                return
            }
            await self.runToolLoop(
                alias: alias,
                initialPlaceholder: placeholderIndex,
                epoch: epoch,
                supportsImageInput: supportsImageInput,
                globalInstruction: globalInstruction,
                conversationInstruction: chatInstruction,
                memoryContext: memoryContext
            )
        }
    }

    /// Answers the turn from the cloud, through the same harness as a model on
    /// this Mac. Custom instructions, memories, files and folders stay here.
    private func sendViaCloud(placeholderIndex: Int, epoch: Int) async {
        // The chat can be left or deleted before this starts.
        guard epoch == conversationEpoch else { return }
        let placeholder = messages[placeholderIndex]
        let askedUnder = cloudAccount?.identity
        var problem: CloudChatError?
        do {
            let model = try await currentCloudModel(epoch: epoch)
            guard let account = cloudAccount else { throw CloudChatError.notAvailableYet }
            let identity = account.identity
            func answer(renewing: Bool) async throws -> String? {
                let credential = try await account.inferenceCredential(renewing: renewing, for: identity)
                try Task.checkCancellation()
                guard epoch == conversationEpoch else { throw CancellationError() }
                var settings = OwnerChatSession.Settings()
                settings.maxTokens = min(model.requestDefaults.maxTokens, settings.maxTokens)
                settings.reasoningEffort = model.requestDefaults.reasoningEffort
                settings.tools = ownerTools()
                // Connectors can read this Mac, so they never answer to a cloud model.
                settings.tools.connectors = []
                settings.tools.approvedConnectors = []
                return try await ownerTurn(
                    text: messages[placeholderIndex - 1].content,
                    target: .init(url: credential.baseURL, bearer: credential.apiKey, model: model.id, settings: settings, isCloud: true),
                    placeholderIndex: placeholderIndex, epoch: epoch
                )?.errorCode
            }
            var code = try await answer(renewing: false)
            if code == "cloud_key_rejected", epoch == conversationEpoch, !Task.isCancelled,
               messages[placeholderIndex...].allSatisfy({ $0.content.isEmpty && $0.toolCalls?.isEmpty != false }) {
                // The key ran out or was replaced, and nothing was answered or
                // searched: one new key, then its answer stands.
                messages.replaceSubrange(placeholderIndex..<messages.count, with: [placeholder])
                treeShapeVersion += 1
                code = try await answer(renewing: true)
            }
            problem = CloudChatError(harnessCode: code)
        } catch where Self.isCancellation(error) {
            guard epoch == conversationEpoch else { return }
            finishStartupCancellation(placeholderIndex: placeholderIndex, epoch: epoch)
            persistActive()
            return
        } catch {
            guard epoch == conversationEpoch else { return }
            problem = switch error {
            case let error as CloudChatError: error
            case let error as CloudAccountError: CloudChatError(error)
            default: .temporary
            }
            failRow(placeholder.id, message: error.localizedDescription)
            // Nothing the service or the account can fix.
            if let rejection = error as? ChatOwnerTurnRejection { lastError = rejection.message }
        }
        guard epoch == conversationEpoch else { return }
        let wasRefusedWhileSignedIn = problem == .signIn && cloudAccount?.account != nil
        if problem == .modelUnavailable || problem == .outOfCredit || wasRefusedWhileSignedIn {
            await cloudAccount?.refresh()
        }
        guard epoch == conversationEpoch else { return }
        // Still connected, so another sign-in would change nothing: offer to
        // try again instead of waiting for one that never comes.
        if wasRefusedWhileSignedIn, cloudAccount?.account != nil { problem = .temporary }
        // Signed out by hand meanwhile. `.signIn` would send the message by
        // itself under whichever account comes next, so leave it to a press.
        if problem == .signIn, let cloudAccount, cloudAccount.identity != askedUnder,
           cloudAccount.problem != .revoked {
            problem = .temporary
        }
        finishCloudTurn(placeholderIndex: placeholderIndex, problem: problem)
    }

    private func failRow(_ id: UUID, message: String) {
        guard let index = messages.firstIndex(where: { $0.id == id }) else { return }
        var row = messages[index]
        row.status = .failed
        row.errorMessage = message
        updateMessage(at: index, with: row)
    }

    /// The model this conversation was given. Never another one in its place:
    /// that would send the text to, and charge for, something nobody picked.
    private func currentCloudModel(epoch: Int) async throws -> CloudModel {
        guard let cloudAccount else { throw CloudChatError.notAvailableYet }
        guard !cloudAccount.isOff else { throw CloudChatError.turnedOff }
        let identity = cloudAccount.identity
        if cloudAccount.account == nil { await cloudAccount.refresh() }
        try Task.checkCancellation()
        // The account changed meanwhile, and whoever signs in next did not send
        // this message. Not `.signIn`, which would send it by itself then.
        guard identity == cloudAccount.identity else {
            // Unless the service just disconnected this Mac: then nobody
            // changed accounts, and signing in is what helps.
            throw cloudAccount.problem == .revoked ? CloudChatError.signIn : .temporary
        }
        guard epoch == conversationEpoch else { throw CancellationError() }
        guard let account = cloudAccount.account else {
            throw cloudAccount.problem.map(CloudChatError.init) ?? .signIn
        }
        guard let model = account.models.first(where: { $0.id == cloudModelID }) else {
            throw CloudChatError.modelUnavailable
        }
        return model
    }

    private func finishCloudTurn(placeholderIndex: Int, problem: CloudChatError?) {
        // Its own rows only: an answer can come with tool and source rows.
        let rows = messages[placeholderIndex...]
        // An answer the person stopped is not a problem to offer help with.
        let wasStopped = ownerStopRequested && problem == nil
        if !wasStopped, let failed = rows.lastIndex(where: { $0.role == .assistant && $0.status == .failed }) {
            let hasAnswer = rows.contains { !$0.content.isEmpty || $0.toolCalls?.isEmpty == false }
            if !hasAnswer, siblings(of: messages[placeholderIndex].id).count <= 1 {
                // Nothing arrived, so the message is simply still waiting.
                messages.removeSubrange(placeholderIndex...)
                treeShapeVersion += 1
            } else {
                var row = messages[failed]
                row.failureKind = nil
                row.errorMessage = hasAnswer
                    ? String(localized: "The answer was interrupted.")
                    : String(localized: "No answer arrived.")
                updateMessage(at: failed, with: row)
            }
            cloudStop = (messages.last?.id, problem ?? .temporary, cloudAccount?.account?.credit.availableUSD)
        }
        isStreaming = false
        persistActive()
        inflight = nil
    }

    private func captureOwnerAuthority(localID: UUID, ownerID: String, store: UUID?, turn: String?) async throws {
        if let index = conversations.firstIndex(where: { $0.id == localID }) {
            if let old = conversations[index].ownerConversationID, old != ownerID { throw OwnerConversationDeletion.Failure.identityChanged }
            if let old = conversations[index].ownerStoreUUID, old != store { throw OwnerConversationDeletion.Failure.identityChanged }
            let newlyCreated = conversations[index].ownerConversationID == nil
            conversations[index].ownerConversationID = ownerID
            if newlyCreated || conversations[index].ownerStoreUUID != nil { conversations[index].ownerStoreUUID = store }
            if let turn { conversations[index].ownerTurnID = turn }
            if persistsConversations { try await ConversationStore.saveAuthority(conversations, to: conversationStoreURL) }
        } else {
            try ownerDeletions.capture(localID: localID, conversationID: ownerID, storeUUID: store, turnID: turn)
            ownerDeletions.scheduleRetry()
        }
    }

    /// The harness row this turn follows, read off the answers on screen.
    private func ownerPosition(beforePlaceholder index: Int) -> OwnerChatSession.Position? {
        guard messages.indices.contains(index - 1) else { return nil }
        if let asked = messages[index - 1].ownerMessageID { return .init(message: asked, answersAgain: true) }
        return .init(message: messages[..<(index - 1)].last { $0.ownerMessageID != nil }?.ownerMessageID ?? "", branched: !branchedAway.isEmpty)
    }

    /// Rows after the last one the harness stored, so it answers what is on screen.
    /// Without any stored id that is the whole chat: one begun before the harness.
    private func rowsOwnerNeverSaw(beforePlaceholder index: Int) async throws -> [OwnerChatSession.Earlier] {
        guard messages.indices.contains(index - 1), messages[index - 1].ownerMessageID == nil else { return [] }
        let before = messages[..<(index - 1)]
        let start = before.lastIndex { $0.ownerMessageID != nil }.map { $0 + 1 } ?? before.startIndex
        // An answer may quote a passage found turns ago, so one marks them all.
        let quotesFiles = liveTree().contains { $0.ownerSource?.sourceID.hasPrefix("local-search:") == true }
        var rows: [OwnerChatSession.Earlier] = []
        for row in before[start...] where (row.role == .user || row.role == .assistant) && row.wireVisibility == .model {
            rows.append(.init(role: row.role, text: String(row.content.prefix(200_000)), attachments: row.role == .user ? try await ownerUploads(row) : [], localOnly: quotesFiles))
        }
        return rows.filter { !$0.attachments.isEmpty || !$0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.suffix(4096)
    }

    /// True while an answer waits for a long scan to be read.
    private(set) var isReadingFiles = false

    private func ownerUploads(_ message: ChatMessage) async throws -> [OwnerChatSession.Upload] {
        var uploads = try message.imageAttachments.enumerated().map { try $1.ownerUpload(index: $0 + 1) }
        defer { if isReadingFiles { isReadingFiles = false } }
        for file in message.fileAttachments {
            if documentCache.isPending(file.id) { isReadingFiles = true }
            uploads.append(try await file.ownerUpload(from: documentCache))
        }
        return uploads
    }

    /// Lets a model that was just loaded read what every new chat begins with,
    /// so the first answer starts as fast as the next ones. Best effort: a
    /// question that comes first simply reads it itself.
    func prepareFirstAnswer(alias: String) async {
        guard isOwnerBackedChat, !isCloudChat, folderChatScope == nil, !isStreaming else { return }
        let settings = ownerTurnSettings(global: customInstructions.global, conversation: conversationInstructions, memoryContext: memoryStore?.formattedForPrompt())
        let request = ownerTarget(alias: alias, settings: settings).request(turnID: "new", conversationID: "new", branchID: "new")
        if let ownerClientFactory {
            try? await ownerClientFactory().prepare(request)
        } else if let connection = try? await ChatOwnerConnection.connectIfEnabled(backend: .ownerV1, environment: ownerEnvironment) {
            try? await connection.turnClient().prepare(request)
            await connection.close()
        }
    }

    private func ownerTarget(alias: String, settings: OwnerChatSession.Settings) -> OwnerChatSession.Target {
        .init(url: server.map { ChatStreamClient.loopbackURL(port: $0.activePort) } ?? client.baseURL, bearer: server?.activeBearer, model: alias, settings: settings)
    }

    private func sendViaOwner(text: String, alias: String, settings: OwnerChatSession.Settings, placeholderIndex: Int, epoch: Int) async {
        let id = messages[placeholderIndex].id
        let target = ownerTarget(alias: alias, settings: settings)
        do {
            let terminal: ChatWireTurnTerminal?
            do {
                terminal = try await ownerTurn(text: text, target: target, placeholderIndex: placeholderIndex, epoch: epoch)
            } catch ChatTurnClientError.http(status: 404) where !persistsConversations && epoch == conversationEpoch {
                // Only the process knew this chat and it was replaced. What is
                // on screen is complete, so a new one continues from that.
                forgetOwnerConversation()
                terminal = try await ownerTurn(text: text, target: target, placeholderIndex: placeholderIndex, epoch: epoch)
            }
            guard epoch == conversationEpoch else { return }
            if terminal?.outcome == .error, let kind = ownerFailureKind(terminal?.errorCode) {
                lastFailureKind = kind
                lastFailureAlias = alias
                lastError = ownerFailureMessage(terminal?.errorCode, alias: alias)
            } else if terminal?.outcome == .completed, messages.last(where: { $0.role == .assistant })?.content.isEmpty == false {
                // Same signal as the built-in loop: an image counts on its own.
                if messages[..<placeholderIndex].contains(where: { !$0.imageAttachments.isEmpty }) { onImageReplyDelivered() }
                else { onProductValueDelivered(.chatReply) }
            }
        } catch {
            guard epoch == conversationEpoch else { return }
            if error is CancellationError {
                finishStartupCancellation(placeholderIndex: placeholderIndex, epoch: epoch)
                persistActive()
                return
            }
            failRow(id, message: error.localizedDescription)
        }
        isStreaming = false
        persistActive()
    }

    private func forgetOwnerConversation() {
        discardOwnerSessions()
        for index in messages.indices { messages[index].ownerMessageID = nil }
        for index in branchedAway.indices { branchedAway[index].ownerMessageID = nil }
        if let index = conversations.firstIndex(where: { $0.id == activeConversationID }) {
            conversations[index].ownerConversationID = nil
            conversations[index].ownerStoreUUID = nil
            conversations[index].ownerTurnID = nil
        }
    }

    /// Runs one harness turn and shows it as it arrives. The caller settles it.
    @discardableResult
    private func ownerTurn(text: String, target: OwnerChatSession.Target, placeholderIndex: Int, epoch: Int) async throws -> ChatWireTurnTerminal? {
        let conversationID = activeConversationID
        let placeholder = messages[placeholderIndex]
        let session: OwnerChatSession
        if let existing = ownerSessions[conversationID] { session = existing }
        else {
            let storedID = conversations.first(where: { $0.id == conversationID })?.ownerConversationID
            var newConnection: ChatOwnerConnection?
            if let ownerClientFactory {
                session = OwnerChatSession(client: try await ownerClientFactory(), conversationID: storedID, workspace: ownerWorkspace)
            } else {
                guard let connection = try await ChatOwnerConnection.connectIfEnabled(backend: .ownerV1, environment: ownerEnvironment) else { throw ChatOwnerConnectionError.ownerUnavailable }
                newConnection = connection
                session = OwnerChatSession(connection: connection, conversationID: storedID, workspace: ownerWorkspace)
            }
            guard epoch == conversationEpoch else { await newConnection?.close(); return nil }
            if Task.isCancelled { await newConnection?.close(); throw CancellationError() }
            if let newConnection { ownerConnections[conversationID] = newConnection }
            ownerSessions[conversationID] = session
        }
        let position = ownerPosition(beforePlaceholder: placeholderIndex)
        // A question asked again keeps the attachments it was first sent with.
        let attachments = messages.indices.contains(placeholderIndex - 1) && position?.answersAgain != true
            ? try await ownerUploads(messages[placeholderIndex - 1]) : []
        let earlier = try await rowsOwnerNeverSaw(beforePlaceholder: placeholderIndex)
        // Reading files can take a while: the person may have left or stopped.
        guard epoch == conversationEpoch else { return nil }
        try Task.checkCancellation()
        ownerDeletions.scheduleRetry()
        ownerTurnIsRunning = true
        ownerStopRequested = false
        unnamedSends[conversationID, default: 0] += 1
        defer {
            ownerTurnIsRunning = false
            unnamedSends[conversationID] = unnamedSends[conversationID].flatMap { $0 > 1 ? $0 - 1 : nil }
            if unnamedSends[conversationID] == nil, !conversations.contains(where: { $0.id == conversationID }) { ownerDeletions.scheduleRetry() }
        }
        try await session.submit(text: text, target: target, position: position, earlier: earlier, attachments: attachments, localSearch: folderChatScope, onAuthority: { [weak self] id, store, turn in
            try await self?.captureOwnerAuthority(localID: conversationID, ownerID: id, store: store, turn: turn)
        })
        if Task.isCancelled || ownerStopRequested { try? await session.stop() }
        let snapshots = await session.snapshots()
        // Looked up after the wait: chats can be added or deleted during it.
        let ownerConversationID = await session.ownerConversationID()
        if let index = conversations.firstIndex(where: { $0.id == conversationID }) {
            conversations[index].ownerConversationID = ownerConversationID
            saveConversations()
        }
        var terminal: ChatWireTurnTerminal?
        // Timed from the last tool result, so tools never count as typing speed.
        var stepStart = client.now()
        var firstTokenAt: ContinuousClock.Instant?
        let voiceOverActive = NSWorkspace.shared.isVoiceOverEnabled
        var announcer = AssistantStreamAnnouncer()
        var completedGeneration: (CompletedGenerationReader, UUID)?
        for await snapshot in snapshots {
            guard !Task.isCancelled, epoch == conversationEpoch else { break }
            guard let projection = snapshot.projection else { continue }
            terminal = projection.terminal
            let approvals = ownerProjectionApprovals(projection, unavailable: snapshot.unavailablePermissions, answered: snapshot.answeredPermissions)
            if approvals != ownerApprovals {
                ownerApprovals = approvals
                // "Always allow" also covers what the same answer asks next.
                for approval in approvals.values where !approval.unavailable && isAlwaysAllowed(approval) {
                    resolveOwnerPermission(opID: approval.opID, allow: true)
                }
            }
            var rows = ownerProjectionMessages(projection, thinking: snapshot.thinking, assistantID: placeholder.id, createdAt: placeholder.createdAt)
            if case .failed(let message) = snapshot.state { rows[0].status = .failed; rows[0].errorMessage = message }
            rows[0].parentID = placeholder.parentID
            for i in rows.indices.dropFirst() { rows[i].parentID = rows[i - 1].id }
            guard let index = messages.firstIndex(where: { $0.id == placeholder.id }) else { break }
            let text = rows.last { $0.role == .assistant }?.content ?? ""
            if !text.isEmpty || snapshot.thinking[projection.parts.count] != nil {
                if firstTokenAt == nil { firstTokenAt = client.now() }
            } else if case .tool = projection.parts.last {
                (stepStart, firstTokenAt) = (client.now(), nil)
            }
            let completed = snapshot.state == .finished && terminal?.outcome == .completed
            if completed, let last = rows.lastIndex(where: { $0.role == .assistant && !$0.content.isEmpty }) {
                rows[last].stats = MessageStats(
                    elapsedSeconds: stepStart.duration(to: client.now()).seconds, charCount: text.count,
                    promptTokens: projection.usage.requests == 1 ? projection.usage.inputTokens : nil,
                    completionTokens: projection.usage.requests == 1 ? projection.usage.outputTokens : nil,
                    timeToFirstTokenSeconds: firstTokenAt.map { stepStart.duration(to: $0).seconds },
                    reasoningEmitted: !rows[last].reasoning.isEmpty
                )
            }
            showOwnerRows(rows, at: index)
            if let asked = projection.started?.messageID, index > 0, messages[index - 1].ownerMessageID != asked { messages[index - 1].ownerMessageID = asked }
            if voiceOverActive {
                let cue = switch terminal?.outcome {
                case nil: announcer.firstTokenCue(fullContent: text) ?? announcer.onDelta(fullContent: text, now: Date())
                case .completed: announcer.onTerminal(.complete, errorMessage: nil)
                case .cancelled: announcer.onTerminal(.cancelled, errorMessage: nil)
                case .error: announcer.onTerminal(.failed, errorMessage: rows.last { $0.role == .assistant }?.errorMessage)
                }
                if let cue { VoiceOverAnnouncer.announce(cue) }
            }
            if snapshot.state == .finished {
                if completed, !Task.isCancelled,
                   let reply = rows.last(where: { $0.role == .assistant && $0.status == .complete && !$0.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) {
                    noteSuccessfulReply(reply.content)
                }
                if completed, let row = rows.last(where: { $0.role == .assistant && $0.status == .complete && !$0.content.isEmpty }),
                   let reader = await session.completedGenerationReader() { completedGeneration = (reader, row.id) }
                break
            }
            if case .failed = snapshot.state { break }
        }
        guard epoch == conversationEpoch else { return nil }
        if Task.isCancelled, let index = messages.firstIndex(where: { $0.id == placeholder.id }) {
            settleStoppedRows(from: index)
        }
        if let (reader, rowID) = completedGeneration {
            Task { [weak self] in
                guard let saved = await reader.read() else { return }
                self?.applyCompletedGeneration(saved, conversationID: conversationID, ownerConversationID: reader.conversationID, rowID: rowID)
            }
        }
        return terminal
    }

    /// A streamed word that only lengthens the newest row must not redraw the
    /// whole transcript, so rows are replaced only when their number changes.
    private func showOwnerRows(_ rows: [ChatMessage], at index: Int) {
        guard messages[index...].map(\.id) == rows.map(\.id) else {
            messages.replaceSubrange(index..., with: rows)
            treeShapeVersion += 1
            return
        }
        for (offset, row) in rows.enumerated() where messages[index + offset] != row {
            updateMessage(at: index + offset, with: row)
        }
    }

    /// An answer can span text, tool and source rows: none may keep running.
    /// Finished tool calls stay, and only the last answer row says it was stopped.
    private func settleStoppedRows(from start: Int) {
        let last = messages[start...].lastIndex { $0.role == .assistant }
        for index in start..<messages.count where index == last || messages[index].status == .streaming {
            var row = messages[index]
            let finished = row.toolCalls?.allSatisfy { call in
                messages[start...].contains { $0.toolCallID == call.id && $0.status != .streaming }
            } ?? false
            if index == last, !finished { Self.finaliseCancellation(message: &row) } else { row.status = .complete; row.errorMessage = nil }
            updateMessage(at: index, with: row)
        }
    }

    /// Optional metadata updates one immutable row, never a live projection/tail.
    func applyCompletedGeneration(_ saved: SavedGenerationMetrics, conversationID: UUID, ownerConversationID: String, rowID: UUID) {
        guard let conversation = conversations.firstIndex(where: { $0.id == conversationID }),
              conversations[conversation].ownerConversationID == ownerConversationID else { return }
        if activeConversationID == conversationID {
            if let row = messages.firstIndex(where: { $0.id == rowID && $0.role == .assistant && $0.status == .complete }) {
                messages[row].generationMetrics = saved.metrics
                persistActive(touching: false)
            } else if let row = branchedAway.firstIndex(where: { $0.id == rowID && $0.role == .assistant && $0.status == .complete }) {
                branchedAway[row].generationMetrics = saved.metrics
                persistActive(touching: false)
            }
        } else {
            if let row = conversations[conversation].messages.firstIndex(where: { $0.id == rowID && $0.role == .assistant && $0.status == .complete }) {
                conversations[conversation].messages[row].generationMetrics = saved.metrics
            } else if let row = conversations[conversation].branches.firstIndex(where: { $0.id == rowID && $0.role == .assistant && $0.status == .complete }) {
                conversations[conversation].branches[row].generationMetrics = saved.metrics
            } else { return }
            saveConversations()
        }
    }

    func _testingForgetOwnerMessageIDs() { for index in messages.indices { messages[index].ownerMessageID = nil } }
    var _testingOwnerSessionCount: Int { ownerSessions.count }

    func _testingOwnerProjection() async -> ChatTurnProjection? {
        await ownerSessions[activeConversationID]?.snapshot().projection
    }

    /// The same instruction layers and sampling the built-in loop sends.
    private func ownerTurnSettings(global: String, conversation: String, memoryContext: String?) -> OwnerChatSession.Settings {
        var settings = OwnerChatSession.Settings()
        settings.tools = ownerTools()
        settings.instructions = Self.normalizedInstruction(Self.effectiveSystemPrompt(
            baseInstruction: nil, dateContext: "", memoryContext: memoryContext,
            global: global, conversation: conversation
        ))
        guard let sampling = sampling?.resolved(toolsEnabled: true) else { return settings }
        settings.thinking = sampling.enableThinking
        settings.temperature = sampling.temperature
        settings.topP = sampling.topP
        // Until someone picks a limit the harness keeps its own, which leaves
        // room for thinking and tool rounds even before the model's profile is read.
        if let limit = self.sampling?.chosenMaxTokens { settings.maxTokens = limit }
        // Left out until the person moves it, so the model's own default applies.
        settings.repetitionPenalty = sampling.repetitionPenaltyIsImplicitDefault ? nil : sampling.repetitionPenalty
        return settings
    }

    /// The tool switches, page approval, search service and connectors in
    /// Settings, under the names the harness uses.
    private func ownerTools() -> OwnerChatSession.Tools {
        let harnessNames = ["web_search": "web_search", "browse": "web_fetch", "weather": "weather", "read_document": "read_attachment"]
        var result = OwnerChatSession.Tools()
        result.disabled = disabledTools.compactMap { harnessNames[$0] }.sorted()
        guard let registry = tools as? CompositeToolRegistry else { return result }
        result.askBeforeFetch = registry.builtin.browseApproval.mode == .ask
        let search = registry.builtin.webSearch
        result.searchProvider = search.provider.rawValue
        result.searchKey = search.apiKey(for: search.provider)
        result.connectors = registry.mcp.definitions.map(\.function.name).sorted()
        result.approvedConnectors = result.connectors.filter(registry.mcp.approval.isGranted)
        return result
    }

    enum StandingApproval { case webPages, connectorTool }

    /// What "Always allow" would cover. Nil when each request needs its own answer.
    func standingApproval(for approval: OwnerApproval) -> StandingApproval? {
        guard let registry = tools as? CompositeToolRegistry else { return nil }
        if approval.tool == "web_fetch" { return .webPages }
        return registry.mcp.definitions.contains { $0.function.name == approval.tool } ? .connectorTool : nil
    }

    private func isAlwaysAllowed(_ approval: OwnerApproval) -> Bool {
        guard let registry = tools as? CompositeToolRegistry else { return false }
        return switch standingApproval(for: approval) {
        case .webPages: registry.builtin.browseApproval.mode == .autoApproveAll
        case .connectorTool: registry.mcp.approval.isGranted(approval.tool)
        case nil: false
        }
    }

    /// Keeps the same setting the Settings window shows, then allows this request.
    func alwaysAllowOwnerTool(_ approval: OwnerApproval) {
        guard let registry = tools as? CompositeToolRegistry else { return }
        switch standingApproval(for: approval) {
        case .webPages: registry.builtin.browseApproval.mode = .autoApproveAll
        case .connectorTool: registry.mcp.approval.grant(approval.tool)
        case nil: return
        }
        for waiting in ownerApprovals.values where !waiting.unavailable && isAlwaysAllowed(waiting) {
            resolveOwnerPermission(opID: waiting.opID, allow: true)
        }
    }

    func resolveOwnerPermission(opID: String, allow: Bool) {
        guard let session = ownerSessions[activeConversationID] else { return }
        let id = activeConversationID
        lastError = nil
        Task {
            do { try await session.resolve(opID: opID, decision: allow ? .allow : .deny) }
            catch {
                if case OwnerChatSession.SessionError.permissionUnavailable = error { return }
                let snapshot = await session.snapshot()
                guard id == activeConversationID, !snapshot.unavailablePermissions.contains(opID) else { return }
                lastError = String(localized: "Couldn't send your answer. Try again.")
            }
        }
    }

    /// Startup and tool rounds can change the live lane after attachment admission.
    /// Keep the server's catalog/launch fallback for missing or legacy profiles.
    internal func imageInputCapabilityForWire(
        alias: String,
        submittedCapability: Bool
    ) -> Bool {
        server?.supportsImageInput(forAlias: alias) ?? submittedCapability
    }

    struct GroundingSource: Equatable, Sendable {
        let title: String
        let url: String
    }

    nonisolated static func groundingSources(from toolResult: String) -> [GroundingSource] {
        let lines = toolResult.split(separator: "\n", omittingEmptySubsequences: false)
        var sources: [GroundingSource] = []
        for index in lines.indices where sources.count < 3 {
            let titleLine = lines[index].trimmingCharacters(in: .whitespaces)
            guard titleLine.range(of: #"^\d+\.\s+"#, options: .regularExpression) != nil,
                  lines.indices.contains(index + 1)
            else { continue }
            let url = lines[index + 1].trimmingCharacters(in: .whitespaces)
            guard url.hasPrefix("https://") || url.hasPrefix("http://") else { continue }
            let title = titleLine.replacingOccurrences(
                of: #"^\d+\.\s+"#,
                with: "",
                options: .regularExpression
            )
            sources.append(GroundingSource(title: title, url: url))
        }
        return sources
    }

    private func appendGroundingSources(
        _ sources: [GroundingSource],
        to index: Int,
        epoch: Int
    ) {
        guard epoch == conversationEpoch,
              !sources.isEmpty,
              var message = currentMessage(index: index),
              message.status == .complete,
              !message.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        else { return }
        let missing = sources.filter { !message.content.contains($0.url) }
        guard !missing.isEmpty else { return }
        let rows = missing.map { source in
            let safeTitle = source.title
                .replacingOccurrences(of: "[", with: "\\[")
                .replacingOccurrences(of: "]", with: "\\]")
            return "- [\(safeTitle)](\(source.url))"
        }
        let sourceText = "\n\nSources:\n" + rows.joined(separator: "\n")
        if message.toolCallArtifactSuppressed,
            let prose = ChatMessage.trailingToolCallArtifactProse(in: message.content),
            let proseRange = message.content.range(of: prose)
        {
            // Keep the artifact at the tail so the existing renderer can
            // recover both the answer and its sources above the caption.
            message.content.insert(contentsOf: sourceText, at: proseRange.upperBound)
        } else {
            message.content += sourceText
        }
        updateMessage(at: index, with: message)
    }

    /// HF repo for the alias the next Send will start, supplied by the
    /// view from the catalog snapshot. Only used to install the
    /// bytes-on-disk progress monitor on a cold pull; a nil value just
    /// means a less informative progress strip, never a failure.
    var startupHFPath: String?

    /// Turn the streaming placeholder into a failure row when the
    /// model could not be brought up at all. Mirrors the shape
    /// ``runToolLoop`` uses for a transport failure so the existing
    /// Retry affordance applies.
    ///
    /// Internal (not `private`) so ``StreamCancelTests`` can pin the
    /// banner-classification contract directly, as it does for
    /// ``finishStartupCancellation``.
    func finishWithStartupFailure(
        placeholderIndex: Int,
        alias: String,
        imageMessageID: UUID? = nil,
        epoch: Int? = nil
    ) {
        if let epoch, epoch != conversationEpoch { return }
        applyImageDeliveryEvent(
            messageID: imageMessageID,
            event: .abandoned,
            epoch: conversationEpoch
        )
        let genericMessage = "Couldn't start \(ModelDisplayName.name(for: alias)). Try again, or pick a different model in the box below."
        let message: String
        if let server,
           let startupFailure = server.startupFailure,
           case .crashed(let failedAlias, _) = server.state,
           failedAlias == alias {
            message = startupFailure.message
        } else {
            message = genericMessage
        }
        if var placeholder = currentMessage(index: placeholderIndex) {
            placeholder.status = .failed
            if placeholder.content.isEmpty { placeholder.content = message }
            updateMessage(at: placeholderIndex, with: placeholder)
        }
        lastError = message
        // Attribute the failure to the alias that actually failed, not to
        // whatever the picker happens to hold later.
        lastFailureAlias = alias
        // Classify the banner as a model-load failure (#590) rather than
        // letting it fall back to chatFailureKind("Couldn't start …") →
        // the generic `.requestFailed` diagnosis, whose Retry action just
        // re-runs the same failing start. `.modelLoadFailed` surfaces the
        // "check the model files or choose another model" copy + an Open
        // Model Management action, which matches the placeholder guidance.
        lastFailureKind = .modelLoadFailed
        isStreaming = false
    }

    /// The user hit Stop while the model was still being brought up — or
    /// in the instant it reached ``.ready``. Unlike
    /// ``finishWithStartupFailure`` this is a *deliberate* cancel, so it
    /// must NOT paint a "Couldn't start" failure row or raise the
    /// ``lastError`` banner: the same "Stop no longer masquerades as a
    /// failure" contract that governs mid-stream cancel applies to the
    /// cold-start path too.
    ///
    /// It resets the streaming state the ``runToolLoop`` ``defer`` would
    /// normally own — without this reset ``isStreaming`` sticks ``true``
    /// and the ``guard !isStreaming`` at the top of ``send`` wedges every
    /// future send in every session — and finalises the (usually empty)
    /// placeholder through the shared ``finaliseCancellation`` contract so
    /// it resolves to ``.complete`` + "Stopped." instead of spinning as
    /// ``.streaming`` forever.
    ///
    /// Internal (not `private`) purely so ``StreamCancelTests`` can pin
    /// the state-transition contract directly, exactly as it pins
    /// ``finaliseCancellation``.
    func finishStartupCancellation(
        placeholderIndex: Int,
        imageMessageID: UUID? = nil,
        epoch: Int? = nil
    ) {
        if let epoch, epoch != conversationEpoch { return }
        applyImageDeliveryEvent(
            messageID: imageMessageID,
            event: .abandoned,
            epoch: conversationEpoch
        )
        if var placeholder = currentMessage(index: placeholderIndex) {
            Self.finaliseCancellation(message: &placeholder)
            updateMessage(at: placeholderIndex, with: placeholder)
        }
        isStreaming = false
    }

    /// Cancel the in-flight stream, finalising whatever the assistant
    /// has produced so far. The placeholder transitions to ``.complete``
    /// with whatever bytes already arrived.
    func stop() {
        // Before the harness has the turn (a model loading, a key on its way)
        // there is only this task to cancel.
        if ownerTurnIsRunning, let session = ownerSessions[activeConversationID] {
            let id = activeConversationID
            ownerStopRequested = true
            Task {
                do { try await session.stop() }
                catch {
                    guard id == activeConversationID else { return }
                    lastError = String(localized: "Couldn't confirm the stop. The answer may still be running.")
                }
            }
            return
        }
        cancelInflightWork()
    }

    /// Stop AND snapshot, synchronously, for the app-termination path.
    ///
    /// ``stop()`` only *requests* cancellation; the streaming task's own
    /// cleanup — ``isStreaming = false`` plus ``persistActive()`` — runs later
    /// on the main actor. During termination the main actor is then blocked
    /// for seconds reaping the server child, so that continuation never gets
    /// to run before ``ConversationStore.flush()``, and the partial final turn
    /// is written nowhere. Snapshot here instead, while we still hold the
    /// actor. The task's own cleanup remains harmless: it re-persists the same
    /// state if it ever gets to run.
    func stopAndPersist() {
        discardOwnerSessions()
        saveDrafts()
        cancelInflightWork()
        guard isStreaming else { return }
        finaliseInterruptedLiveTurn()
        persistActive()
    }

    /// Resolve every live assistant placeholder before a synchronous snapshot.
    /// Pending image deliveries belong to the cancelled request and cannot be
    /// inherited by a later retry.
    private func finaliseInterruptedLiveTurn() {
        guard isStreaming else { return }
        let lastIndex = messages.indices.last
        for index in messages.indices {
            if messages[index].imageDeliveryStatus == .pending {
                messages[index].imageDeliveryStatus = nil
            }
            let isLiveToolShell = index == lastIndex
                && messages[index].role == .assistant
                && messages[index].toolCalls?.isEmpty == false
            if messages[index].role == .assistant
                && (messages[index].status == .streaming || isLiveToolShell)
            {
                Self.finaliseCancellation(message: &messages[index])
            }
        }
        suppressesTurnBoundaryActions = true
        isStreaming = false
        suppressesTurnBoundaryActions = false
    }

    /// Drop a stale chat-level error banner once the server provably
    /// reaches ``.ready`` again. The banner's copy is advice about a
    /// PAST failure ("Couldn't reach the model. Restart it from the
    /// model bar…") — the moment a restart succeeds, that advice has
    /// been followed and the banner is a lie. 2026-07 dogfood: the
    /// banner survived a manual stop → start cycle and kept accusing
    /// a model that was back to Ready. ContentView calls this on the
    /// ``.ready`` transition.
    ///
    /// Guarded on ``isStreaming`` out of caution only: ``send()``
    /// already clears ``lastError`` at turn start, so a live stream
    /// should never coexist with a stale banner.
    func clearStaleErrorBanner() {
        guard !isStreaming else { return }
        lastError = nil
        lastFailureKind = nil
        lastFailureAlias = nil
    }

    /// Pure transformation applied to the assistant placeholder when
    /// the user clicks Stop mid-stream. Lifted out of
    /// ``runOneStream`` so the contract — partial content stays, the
    /// row is marked ``.complete`` (NOT ``.failed`` — failed gets the
    /// red Retry bubble and visually drops the partial reply) with a
    /// short "Stopped." footer — can be pinned by tests without
    /// standing up the full async stream loop.
    ///
    /// Codex audit r1 (ChatViewModel.swift:737): if the model emitted
    /// a ``finish_reason: tool_calls`` chunk JUST before the user hit
    /// Stop, ``message.toolCalls`` was populated by the stream-loop
    /// handler but the tool-loop will never execute them — clearing
    /// the field here prevents a stale ``assistant(tool_calls)`` row
    /// from going out on the next wire body with no matching
    /// ``role: "tool"`` results (which most chat templates 400 on).
    nonisolated static func finaliseCancellation(message: inout ChatMessage) {
        message.status = .complete
        message.errorMessage = ChatMessage.stoppedMarker
        message.toolCalls = nil
    }

    /// True when ``error`` is a cancellation, whichever shape it
    /// arrives in. ``Task.cancel()`` surfaces as Swift's
    /// ``CancellationError`` when it interrupts one of our own
    /// suspension points — but when the task is parked inside
    /// URLSession's async machinery at that moment, URLSession
    /// reports it as ``URLError(.cancelled)`` (NSURLErrorDomain
    /// -999) instead. 2026-07 dogfood: Stop mid-stream took the
    /// generic failure path and painted "Couldn't reach the model.
    /// Restart it…" over a perfectly healthy model, because only
    /// the ``CancellationError`` shape was routed to
    /// ``finaliseCancellation``. Both shapes must land there.
    nonisolated static func isCancellation(_ error: Error) -> Bool {
        if error is CancellationError { return true }
        let ns = error as NSError
        return ns.domain == NSURLErrorDomain && ns.code == NSURLErrorCancelled
    }

    /// v0.4.35: filter "empty-prose assistant" turns out of the wire
    /// body. Lifted out of ``runToolLoop`` so the contract — keep
    /// assistants whose prose is non-empty OR that carry tool_calls,
    /// drop the rest — can be pinned by tests. See the call site for
    /// the full motivation (model-switch silent-failure bug).
    static func filterEmptyAssistantsForWire(_ messages: [ChatMessage]) -> [ChatMessage] {
        var filtered: [ChatMessage] = []
        for msg in messages {
            guard msg.role == .assistant else {
                filtered.append(msg)
                continue
            }
            let proseEmpty = msg.content
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .isEmpty
            let noToolCalls = (msg.toolCalls?.isEmpty ?? true)
            guard proseEmpty && noToolCalls else {
                filtered.append(msg)
                continue
            }

            // If Stop landed before the first token, the transcript contains
            // an unanswered user prompt followed by an empty assistant row
            // captioned "Stopped.". Dropping only the assistant leaves that
            // prompt as the last historical turn, so the next send answers
            // the cancelled request instead of the new one. Remove the pair
            // from the wire history while keeping both rows visible in the UI.
            if msg.errorMessage == ChatMessage.stoppedMarker, filtered.last?.role == .user {
                filtered.removeLast()
            }
        }
        return filtered
    }

    /// Issue #477: strip forward-incompatible ``.unknown``-role messages
    /// out of the outbound wire body. Such rows only arise from decoding a
    /// ``sessions.json`` written by a newer build (a role the OpenAI
    /// schema grew, or a value an older build can't map) — the load path
    /// degrades them to ``.unknown`` so the sidebar isn't wiped, and the
    /// UI renders them as a neutral system note. But serialising
    /// ``{"role":"unknown", ...}`` into the next request would make the
    /// server 400 the send, so they MUST NOT reach the wire. This is
    /// wire-only: the rows stay visible in the transcript.
    static func filterUnknownRolesForWire(_ messages: [ChatMessage]) -> [ChatMessage] {
        messages.filter { $0.role != .unknown }
    }

    /// Issue #308 helper: returns the trimmed prose of the most
    /// recent ``.user`` message strictly before
    /// ``placeholderIndex`` in ``messages``, or ``""`` if no such
    /// message exists. Used by ``runOneStream`` to feed the
    /// calculator-shape detector in
    /// ``ChatMessage.shouldFlagToolNotCalled``.
    ///
    /// Walks backwards because a tool-call loop can have multiple
    /// assistant/tool rows between the user's prompt and the
    /// terminal assistant turn we're about to flag.
    static func lastUserPromptBefore(
        messages: [ChatMessage],
        placeholderIndex: Int
    ) -> String {
        guard placeholderIndex > 0 else { return "" }
        let upper = min(placeholderIndex, messages.count)
        for i in stride(from: upper - 1, through: 0, by: -1) {
            let m = messages[i]
            if m.role == .user {
                return m.content.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        return ""
    }

    /// True when the user message that opened the turn ending at
    /// True when the request for this turn carried at least one file
    /// attachment's extracted text.
    ///
    /// Feeds ``ChatMessage.shouldFlagToolNotCalled``'s
    /// ``promptHadAttachment`` gate: an answer read off a document the
    /// user attached is grounded in the prompt, so the "didn't call a
    /// tool" caution is wrong on it (see that method's Gate 1c).
    ///
    /// Takes the history that actually went on the wire, NOT the
    /// transcript, and scans EVERY user row in it rather than only the
    /// newest. Both choices are corrections of an earlier version of
    /// this helper, which walked back to the nearest user row and
    /// stopped:
    ///
    ///   * **Every row**, because ``ChatMessage/modelContent`` re-sends
    ///     each attachment's extracted text on every follow-up. So
    ///     "what was the invoice total?" two turns after the invoice
    ///     was attached IS answered from a document in front of the
    ///     model, and the earlier helper captioned it as a guess.
    ///   * **The wire history**, because
    ///     ``trimMessagesForContextWindow`` drops the oldest rows on a
    ///     long conversation. A document that was trimmed away is no
    ///     longer grounding anything, and scanning the transcript would
    ///     claim it still is — silencing the caption exactly when the
    ///     evidence is gone, which is the worst moment to silence it.
    nonisolated static func historyCarriesAttachmentGrounding(
        _ messages: [ChatMessage]
    ) -> Bool {
        messages.contains { $0.role == .user && !$0.fileAttachments.isEmpty }
    }

    /// True when the assistant turn ending at ``placeholderIndex`` was
    /// preceded — since the most recent user message — by a tool that
    /// SUCCEEDED (a ``.tool`` result message with status ``.complete``).
    /// Walking back stops at the turn boundary (the user message) so a
    /// tool used in an EARLIER turn never counts.
    ///
    /// Feeds ``ChatMessage.shouldFlagToolNotCalled``'s
    /// ``toolSucceededThisTurn`` gate: a multi-step tool turn (the model
    /// calls e.g. ``calculator``, gets a good result, then writes a
    /// plain-language summary) leaves the final assistant message with no
    /// ``toolCalls`` of its own, so without this the "didn't call a tool"
    /// caption false-positives even though the tool-call chip is right
    /// there on screen.
    ///
    /// Success matters, not merely attempt: a tool that ERRORED (status
    /// ``.failed``, encoded at the ``.tool`` message per ``runToolLoop``'s
    /// result mapping) and left the model to hallucinate a raw answer is
    /// exactly the #308 failure mode, so that turn must still flag. The
    /// gate is DEFINITIVE success — ``.complete`` only, not "anything but
    /// failed": a ``.streaming`` (mid-flight) or ``.unknown`` (malformed /
    /// forward-compat) ``.tool`` row does not prove the tool produced a
    /// real result, and suppressing the warning is the unsafe direction
    /// (it would hide a raw-numeric hallucination). ``runToolLoop`` only
    /// ever writes ``.complete`` or ``.failed`` here, so this is purely
    /// defensive against restored / future envelopes.
    static func turnHadSuccessfulTool(
        messages: [ChatMessage],
        placeholderIndex: Int
    ) -> Bool {
        guard placeholderIndex > 0 else { return false }
        let upper = min(placeholderIndex, messages.count)
        for i in stride(from: upper - 1, through: 0, by: -1) {
            let m = messages[i]
            if m.role == .user { return false }        // turn boundary
            if m.role == .tool && m.status == .complete { return true }
        }
        return false
    }

    /// Keeps the system row and latest complete user/tool turn, then fills the
    /// remaining context newest-first. Oversized tool bodies are shortened in place.
    static func trimMessagesForContextWindow(
        _ messages: [ChatMessage],
        contextWindow: Int?,
        keepFraction: Double = 0.75
    ) -> [ChatMessage] {
        guard let ctx = contextWindow, ctx > 0 else { return messages }
        guard !messages.isEmpty else { return messages }
        let budget = max(1, Int(Double(ctx) * keepFraction))
        // Count wire-only attachment text and tool arguments as well as prose.
        let perRowCost: (ChatMessage) -> Int = { msg in
            let toolArgs = (msg.toolCalls ?? [])
                .map(\.function.arguments)
                .joined()
            let preludeTokens: Int
            if let prelude = msg.wirePrelude,
                !prelude.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                preludeTokens = TokenEstimate.tokens(in: prelude) + TokenEstimate.messageFramingTokens
            } else {
                preludeTokens = 0
            }
            return max(1, TokenEstimate.tokens(in: msg.modelContent)
                + preludeTokens
                + (toolArgs.isEmpty ? 0 : TokenEstimate.tokens(in: toolArgs)))
        }
        let totalTokens = max(1, messages.reduce(0) { $0 + perRowCost($1) })
        if totalTokens <= budget { return messages }

        var system: ChatMessage? = nil
        var body = messages
        if body.first?.role == .system {
            system = body.removeFirst()
        }
        let systemTokens = system.map(perRowCost) ?? 0
        let bodyBudget = max(1, budget - systemTokens)

        guard let currentTurnStart = body.lastIndex(where: { $0.role == .user }) else {
            return system.map { [$0] } ?? []
        }
        var keep = Array(body[currentTurnStart...])
        keep = Self.elidingOldestToolResults(keep, within: bodyBudget, cost: perRowCost)
        var running = keep.reduce(0) { $0 + perRowCost($1) }
        for msg in body[..<currentTurnStart].reversed() {
            let cost = perRowCost(msg)
            if running + cost > bodyBudget { break }
            keep.insert(msg, at: 0)
            running += cost
        }

        while let first = keep.first, first.role != .user {
            keep.removeFirst()
        }
        if let sys = system {
            keep.insert(sys, at: 0)
        }
        return keep
    }

    /// Explicit replacement for evidence removed by context trimming.
    nonisolated static let elidedToolResultBody = """
    [This tool result was dropped from the request because the conversation \
    exceeded the model's context window. Its contents are no longer available. \
    Do not answer from it — call the tool again if you still need it, and say \
    so if the answer depends on evidence you can no longer see.]
    """

    /// Appended when real evidence is shortened rather than removed.
    nonisolated static let truncatedToolResultSuffix = """


    [This tool result was cut off here to fit the model's context window. The \
    text above is the beginning of the result and can be used; everything \
    after the cut is not available in this request. Do not treat the cut as \
    the end of the source — call the tool again for a smaller range (for \
    read_document, a later 'offset') if you need more.]
    """

    nonisolated static let minRetainedToolResultTokens = 512

    /// Shrinks oldest tool bodies first while preserving assistant/tool row pairs.
    /// The newest result is truncated when possible because it drives the next step.
    nonisolated static func elidingOldestToolResults(
        _ tail: [ChatMessage],
        within budget: Int,
        cost: (ChatMessage) -> Int
    ) -> [ChatMessage] {
        var result = tail
        var total = result.reduce(0) { $0 + cost($1) }
        guard total > budget else { return result }

        let newest = result.lastIndex { $0.role == .tool }
        for index in result.indices
        where result[index].role == .tool && index != newest {
            guard total > budget else { break }
            let before = cost(result[index])
            var candidate = result[index]
            candidate.content = elidedToolResultBody
            let after = cost(candidate)
            guard after < before else { continue }
            result[index] = candidate
            total -= before - after
        }

        guard total > budget, let newest else { return result }
        let before = cost(result[newest])
        let allowance = budget - (total - before)
        var candidate = result[newest]
        let bodyCost: (String) -> Int = { body in
            var probe = result[newest]
            probe.content = body
            return cost(probe)
        }
        if allowance >= minRetainedToolResultTokens,
           let shortened = truncatingToolResultBody(
               candidate.content,
               withinTokens: allowance,
               cost: bodyCost
           ) {
            candidate.content = shortened
        } else {
            candidate.content = elidedToolResultBody
        }
        guard cost(candidate) < before else { return result }
        result[newest] = candidate
        return result
    }

    /// Shortens the largest JSON string while preserving cursor fields, or falls
    /// back to a marked plain-text prefix. Returns nil when no useful body fits.
    nonisolated static func truncatingToolResultBody(
        _ body: String,
        withinTokens tokenBudget: Int,
        cost: (String) -> Int
    ) -> String? {
        guard tokenBudget > 0 else { return nil }

        func fit(_ build: (Int) -> String?) -> String? {
            var headTokens = tokenBudget
            for _ in 0..<3 {
                guard headTokens > 0, let candidate = build(headTokens) else { return nil }
                let actual = cost(candidate)
                if actual <= tokenBudget { return candidate }
                headTokens = headTokens * tokenBudget / max(1, actual) - 1
            }
            return nil
        }

        guard let data = body.data(using: .utf8),
              let payload = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let field = payload
                .compactMap({ key, value in (value as? String).map { (key, $0) } })
                .max(by: { $0.1.count < $1.1.count }),
              field.1.count > 512
        else {
            return fit { headTokens in
                let suffixTokens = TokenEstimate.tokens(in: truncatedToolResultSuffix)
                guard headTokens > suffixTokens else { return nil }
                return TokenEstimate.prefix(body, withinTokens: headTokens - suffixTokens)
                    + truncatedToolResultSuffix
            }
        }

        return fit { headTokens in
            var envelope = payload
            envelope[field.0] = ""
            envelope["\(field.0)_truncated"] = true
            envelope["truncation_note"] = truncatedToolResultNote
            guard let envelopeData = try? JSONSerialization.data(
                withJSONObject: envelope, options: [.sortedKeys]
            ), let envelopeString = String(data: envelopeData, encoding: .utf8) else { return nil }
            let headRoom = headTokens - cost(envelopeString)
            guard headRoom > 0 else { return nil }

            let head = TokenEstimate.prefix(field.1, withinTokens: headRoom)
            guard !head.isEmpty else { return nil }
            var truncated = envelope
            truncated[field.0] = head
            // Advance from retained content, not the original full slice —
            // and only when `content` is the field that was truncated.
            // Rewriting the cursor because some other long string (a note)
            // was cut would desynchronize it from the retained text.
            if field.0 == "content", let offset = payload["offset"] as? Int {
                truncated["next_offset"] = offset + head.count
                truncated["has_more"] = true
            }
            guard let data = try? JSONSerialization.data(
                withJSONObject: truncated, options: [.sortedKeys]
            ) else { return nil }
            return String(data: data, encoding: .utf8)
        }
    }

    nonisolated static let truncatedToolResultNote = """
    This result was shortened to fit the model's context window. The text it \
    carries is real and can be used, but it stops early — do not treat its end \
    as the end of the source. Continue from 'next_offset' if you need more.
    """

    /// v0.4.35: classify a terminal stream as a soft failure when it
    /// produced no visible text and no tool calls. Lifted out of
    /// ``runOneStream`` so the contract can be tested independently
    /// of the async URLProtocol stream — the call site reads exactly
    /// the same fields out of the streamed ``current`` snapshot.
    ///
    /// Returns ``nil`` when the terminal is a real completion (any
    /// prose or any tool call present). Returns a non-nil error
    /// message when zero-content + zero-tool-calls — the caller
    /// applies it as ``errorMessage`` and flips ``status`` to
    /// ``.failed``.
    static func zeroContentFailureMessage(
        proseContent: String,
        toolCalls: [ToolCall]?,
        finishReason: String?,
        thinkingEnabled: Bool = false,
        completionTokens: Int? = nil,
        maxTokens: Int? = nil
    ) -> String? {
        // Back-compat shim around the richer ``classifyTerminal``
        // helper. Callers that don't know about ``reasoningContent``
        // (or that only need the hard-failure subset) keep working
        // unchanged. Anything that needs the cycle-2 reasoning
        // fallback path uses ``classifyTerminal`` directly.
        let outcome = classifyTerminal(
            proseContent: proseContent,
            reasoningContent: "",
            toolCalls: toolCalls,
            finishReason: finishReason,
            thinkingEnabled: thinkingEnabled,
            completionTokens: completionTokens,
            maxTokens: maxTokens
        )
        switch outcome {
        case .realCompletion, .reasoningOnlyTruncated:
            return nil
        case .emptyTurnFailure(let copy):
            return copy
        }
    }

    /// Classification of one stream's terminal moment. Cycle-2 fix
    /// for the F-002 / verbose-reasoning UX gap (filed
    /// 2026-06-19) where a reasoning-only assistant turn that hits
    /// ``max_tokens`` mid-think landed as an empty failed bubble
    /// — even though ``reasoning_content`` was populated.
    ///
    /// Three buckets:
    ///   * ``.realCompletion`` — prose OR a tool call landed. No
    ///     action needed.
    ///   * ``.reasoningOnlyTruncated(hint:)`` — prose empty, NO tool
    ///     calls, ``finish_reason == "length"``, AND reasoning is
    ///     populated. Caller leaves the row ``.complete`` and the
    ///     reasoning lane visible (the UI auto-expands the
    ///     disclosure for this state). ``hint`` is an actionable
    ///     soft caption ("hit max_tokens mid-reasoning — raise the
    ///     budget") that renders in the secondary, NOT red, lane.
    ///   * ``.emptyTurnFailure(message:)`` — every other empty
    ///     terminal (stop / nil / length-without-reasoning). Caller
    ///     flips the row to ``.failed`` with the message as the red
    ///     caption, exactly as the pre-cycle-2 code did.
    enum TerminalOutcome: Equatable {
        case realCompletion
        case reasoningOnlyTruncated(hint: String)
        case emptyTurnFailure(message: String)
    }

    static func classifyTerminal(
        proseContent: String,
        reasoningContent: String,
        toolCalls: [ToolCall]?,
        finishReason: String?,
        thinkingEnabled: Bool = false,
        completionTokens: Int? = nil,
        maxTokens: Int? = nil
    ) -> TerminalOutcome {
        let proseEmpty = proseContent
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .isEmpty
        let noToolCalls = (toolCalls?.isEmpty ?? true)
        if !(proseEmpty && noToolCalls) {
            return .realCompletion
        }
        let reasoningEmpty = reasoningContent
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .isEmpty
        let stoppedUnderBudget: Bool
        if let completionTokens, let maxTokens {
            stoppedUnderBudget = completionTokens < maxTokens
        } else {
            stoppedUnderBudget = false
        }
        // Cycle-2 F-002 fallback: the model burned its budget inside
        // the reasoning trace but produced *something* — the user
        // should see the (truncated) trace, not a red empty bubble.
        // Only fires on ``finish_reason == "length"`` because a
        // clean ``"stop"`` with reasoning-only output is much more
        // likely a parser / chat-template bug than a budget hit,
        // and the existing "switching models" copy is the right
        // pointer in that case.
        if finishReason == "length" && !reasoningEmpty {
            if stoppedUnderBudget {
                return .reasoningOnlyTruncated(
                    hint: "The model stopped before writing an answer. Open the Reasoning section to see the partial trace, then try Regenerate."
                )
            }
            return .reasoningOnlyTruncated(
                hint: "Hit the Max Tokens limit with the answer still inside the reasoning trace. Open the Reasoning section to see the partial trace, then raise Max Tokens (Settings → Sampling) or simplify the prompt to get a final answer."
            )
        }
        if finishReason == "length" {
            if stoppedUnderBudget {
                return .emptyTurnFailure(
                    message: "The model stopped before writing an answer. Try Regenerate, or start a new session."
                )
            }
            // #161: hybrid models with thinking ON routinely burn
            // the entire 4 K default ``max_tokens`` budget inside
            // ``<think>...</think>`` on a 4 B / 9 B-class model and
            // emit zero answer tokens. Point the user at the toggle
            // directly when that's the likely cause.
            if thinkingEnabled {
                return .emptyTurnFailure(
                    message: "Hit the Max Tokens limit with the answer still inside the reasoning trace. Turn off Show reasoning (Settings → Sampling), or raise Max Tokens."
                )
            }
            return .emptyTurnFailure(
                message: "Hit the Max Tokens limit before any output. Raise Max Tokens, or try a shorter prompt."
            )
        }
        return .emptyTurnFailure(
            message: "The model returned no text. This sometimes happens right after switching models — try Regenerate, or start a new session."
        )
    }

    /// Rewind the visible path to ``index`` — everything from there on is
    /// moved into ``branchedAway`` rather than discarded.
    ///
    /// This is the single primitive behind Regenerate, Retry, and editing a
    /// prompt. All three used to do `messages = Array(messages.prefix(idx))`,
    /// which destroyed the answer the user was replacing: a regeneration that
    /// came back worse than the original was unrecoverable. Setting the tail
    /// aside instead costs nothing at the call sites — the very next
    /// ``send`` appends under ``messages.last``, so the replacement turn
    /// lands as a SIBLING of the rewound one and both stay reachable through
    /// the switcher.
    private func rewindPath(to index: Int) {
        guard messages.indices.contains(index) else { return }
        branchedAway.append(contentsOf: messages[index...])
        messages = Array(messages.prefix(index))
        treeShapeVersion += 1
    }

    /// Edit a user turn: replace its prose and re-send from that point.
    ///
    /// The pre-edit prompt and every answer under it are kept as a sibling
    /// branch, so the original wording stays one `‹ 1/2 ›` click away.
    ///
    /// The replay stays on the CURRENT conversation id. An earlier build
    /// forked to a fresh id here so the pre-edit transcript survived as a
    /// recoverable branch, but the branch was indistinguishable from a real
    /// chat in the sidebar: every edit and every Retry silently spawned a
    /// duplicate row with the same title, so a few regenerations buried the
    /// history list under near-identical entries. Branching WITHIN the
    /// conversation is what that comment was reaching for — the alternatives
    /// now live inside the one row the user is looking at.
    @discardableResult
    func editUserMessage(
        id: UUID,
        newContent: String,
        alias: String,
        supportsImageInput: Bool? = nil
    ) -> Bool {
        guard !isStreaming else { return false }
        guard let idx = messages.firstIndex(where: { $0.id == id && $0.role == .user }) else { return false }
        let imageAttachments = messages[idx].imageAttachments
        let fileAttachments = messages[idx].fileAttachments
        let trimmed = newContent.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty || !imageAttachments.isEmpty || !fileAttachments.isEmpty else {
            return false
        }
        rewindPath(to: idx)
        send(
            trimmed,
            alias: alias,
            supportsImageInput: supportsImageInput,
            imageAttachments: imageAttachments,
            fileAttachments: fileAttachments
        )
        return true
    }

    /// Re-answer the user turn at ``userIndex``, keeping every answer that
    /// already hangs off it as an alternative.
    ///
    /// Rewinds to just AFTER the prompt — the prompt itself stays on the path
    /// and is reused — so the new answer is appended as its child and lands as
    /// a true sibling of the one being replaced. Rewinding past the prompt and
    /// re-sending its text instead would append a duplicate prompt, and the
    /// two answers would end up in different branches entirely.
    private func regenerateAnswer(
        afterUserAt userIndex: Int,
        alias: String,
        supportsImageInput: Bool? = nil
    ) {
        guard !isStreaming, messages.indices.contains(userIndex) else { return }
        let userMessage = messages[userIndex]
        guard !userMessage.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || !userMessage.imageAttachments.isEmpty
                || !userMessage.fileAttachments.isEmpty else { return }

        // Regenerate and Retry are user-owned turns. Stop any optional work
        // about the answer they are replacing before the path is rewound.
        cancelInflightWork()
        cancelTitleTask(for: activeConversationID)
        rewindPath(to: userIndex + 1)
        beginAssistantTurn(
            alias: alias,
            supportsImageInput: supportsImageInput
                ?? ModelCatalogCache.supportsImageInput(forAlias: alias, binary: server?.binaryPath)
        )
    }

    /// Drop the most recent assistant turn and re-answer the user turn that
    /// preceded it. Powers the per-message Regenerate button under each
    /// assistant bubble. No-op while a stream is in flight.
    ///
    /// The replaced answer is kept as a sibling, not discarded — see
    /// ``rewindPath(to:)``.
    func regenerateLast(alias: String, supportsImageInput: Bool? = nil) {
        guard !isStreaming else { return }
        guard let lastUserIndex = messages.lastIndex(where: { $0.role == .user }) else { return }
        regenerateAnswer(
            afterUserAt: lastUserIndex,
            alias: alias,
            supportsImageInput: supportsImageInput
        )
    }

    /// Retry the turn that produced a specific assistant message. This is
    /// intentionally message-addressed: retrying an older response rewinds
    /// to the user prompt immediately before it instead of regenerating the
    /// latest turn by accident.
    @discardableResult
    func retryAssistantMessage(
        id: UUID,
        alias: String,
        supportsImageInput: Bool? = nil
    ) -> Bool {
        guard !isStreaming else { return false }
        guard let assistantIndex = messages.firstIndex(where: {
            $0.id == id && $0.role == .assistant
        }) else { return false }
        guard let userIndex = messages[..<assistantIndex].lastIndex(where: {
            $0.role == .user
        }) else { return false }

        let userMessage = messages[userIndex]
        guard !userMessage.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                || !userMessage.imageAttachments.isEmpty
                || !userMessage.fileAttachments.isEmpty else {
            return false
        }
        // In place, on the SAME conversation id — see ``editUserMessage``
        // for why the old fork-into-a-separate-chat behaviour was removed.
        // The retried answer and its replacement become siblings.
        regenerateAnswer(
            afterUserAt: userIndex,
            alias: alias,
            supportsImageInput: supportsImageInput
        )
        return true
    }

    // MARK: - Branch navigation

    /// The node whose sibling group represents ``id``'s alternatives.
    ///
    /// A regeneration branches at the turn that ANSWERS a prompt, but a tool
    /// round-trip writes several rows for one logical answer:
    /// `user → assistant(tool_calls) → tool → assistant(final)`. The branch
    /// therefore forks at the dispatch row, while the row the user reads —
    /// and the only one carrying a visible action bar — is the final answer.
    /// Asking for the final answer's own siblings finds none, so the switcher
    /// vanished exactly when a tool was used.
    ///
    /// Walking back to the first node after the owning user turn maps every
    /// row of a logical answer onto the same fork, so the control appears on
    /// the answer the user is looking at and both directions stay reachable.
    private func branchAnchor(for id: UUID, in tree: TreeSnapshot) -> ChatMessage? {
        guard let node = tree.byID[id] else { return nil }
        // A user turn branches on its own account (prompt edits).
        guard node.role != .user else { return node }
        var current = node
        // Same cycle guard as ``MessageTree/activePath``, and needed for the
        // same reason: that walk TRUNCATES a corrupt parent chain rather than
        // rejecting it, so a looping tree still reaches the transcript and
        // every rendered row asks for its branch position. Without the seen
        // set this walk spins on the main actor and the window hangs.
        var seen: Set<UUID> = [node.id]
        while let parentID = current.parentID, let parent = tree.byID[parentID] {
            if parent.role == .user { return current }
            guard seen.insert(parent.id).inserted else { return current }
            current = parent
        }
        return current
    }

    /// The alternatives available at ``id``, in stable order.
    ///
    /// A single-element result means the turn was never regenerated; the UI
    /// hides the switcher in that case rather than rendering a permanent
    /// `‹ 1/1 ›`.
    func siblings(of id: UUID) -> [ChatMessage] {
        let tree = treeSnapshot()
        guard let anchor = branchAnchor(for: id, in: tree) else { return [] }
        return tree.childGroup(of: anchor.parentID)
    }

    /// 1-based position of ``id`` among its alternatives, and how many there
    /// are — exactly what the `‹ 2/3 ›` control renders. ``nil`` when the
    /// turn has no alternatives.
    func branchPosition(of id: UUID) -> (index: Int, count: Int)? {
        let tree = treeSnapshot()
        guard let anchor = branchAnchor(for: id, in: tree) else { return nil }
        let group = tree.childGroup(of: anchor.parentID)
        guard group.count > 1, let offset = group.firstIndex(where: { $0.id == anchor.id }) else {
            return nil
        }
        return (offset + 1, group.count)
    }

    /// Switch the visible transcript to the alternative at ``offset`` within
    /// ``id``'s sibling group.
    ///
    /// Blocked mid-stream: the in-flight turn writes by index into
    /// ``messages``, so swapping the buffer under it would land tokens in the
    /// wrong branch. The UI disables the control for the same reason.
    @discardableResult
    func selectBranch(at offset: Int, forSiblingOf id: UUID) -> Bool {
        guard !isStreaming else { return false }
        let snapshot = treeSnapshot()
        // Resolve to the fork this row belongs to before indexing, so a tool
        // round-trip's final answer selects among the same alternatives its
        // switcher displays.
        guard let anchor = branchAnchor(for: id, in: snapshot) else { return false }
        let group = snapshot.childGroup(of: anchor.parentID)
        guard group.indices.contains(offset) else { return false }
        let target = group[offset]
        guard target.id != anchor.id else { return false }

        // Suggestions and a pending generated title describe the branch the
        // user is leaving. Cancel both before adopting another visible path,
        // otherwise stale work could land after the switch.
        cancelInflightWork()
        cancelTitleTask(for: activeConversationID)
        // From here on the operation MUTATES: leave the snapshot (its node
        // values may be stale — see ``TreeSnapshot``) and work on the live
        // buffers, which always carry the finished content.
        let tree = liveTree()
        // Resolve DOWN from the chosen sibling: it is typically an interior
        // turn with its own continuation, and the transcript has to end at a
        // leaf. Prefer wherever the user last was inside that branch, falling
        // back to its newest tip for one never visited.
        let leaf = MessageTree.deepestLeaf(
            from: target.id,
            in: tree,
            preferring: branchChoices
        )
        // Record the step itself before adopting. ``adoptTree`` only sees the
        // path it resolves, and this edge — the parent choosing THIS sibling —
        // is the one the user just made.
        if let parent = target.parentID {
            branchChoices[parent] = target.id
        }
        adoptTree(tree, activeLeafID: leaf)
        // Persist WITHOUT touching updatedAt: switching branches is
        // navigation, not work, and should not reshuffle the sidebar — the
        // same reasoning as ``selectConversation``'s `touching: false`.
        persistActive(touching: false)
        return true
    }

    /// Move one alternative earlier / later in ``id``'s sibling group.
    /// Bounded, not wrapping: `‹` on the first branch is a no-op so the
    /// control's disabled state matches what it does.
    @discardableResult
    func stepBranch(from id: UUID, by delta: Int) -> Bool {
        let tree = treeSnapshot()
        guard let anchor = branchAnchor(for: id, in: tree) else { return false }
        let group = tree.childGroup(of: anchor.parentID)
        guard let current = group.firstIndex(where: { $0.id == anchor.id }) else { return false }
        let target = current + delta
        guard group.indices.contains(target) else { return false }
        return selectBranch(at: target, forSiblingOf: id)
    }

    /// How many turns ``deleteMessage(id:)`` would remove — the message plus
    /// everything beneath it, across every branch.
    ///
    /// The confirmation dialog needs this: deleting one visible bubble can
    /// take a dozen turns with it, and a user who has branched cannot see
    /// what is hanging off the other branches. Returns 0 for an unknown id.
    func deletionImpact(of id: UUID) -> Int {
        let tree = treeSnapshot()
        guard tree.byID[id] != nil else { return 0 }
        var collected: Set<UUID> = [id]
        var frontier: [UUID] = [id]
        while let current = frontier.popLast() {
            for child in tree.childGroup(of: current) where collected.insert(child.id).inserted {
                frontier.append(child.id)
            }
        }
        return collected.count
    }

    /// Confirmation title naming exactly what a delete would take.
    ///
    /// A bare "Delete message?" understates a deletion that silently removes
    /// a long follow-up thread and any branches hanging off it — and after a
    /// few regenerations some of those turns are not on screen for the user
    /// to count for themselves.
    ///
    /// Lives on the view model rather than the row that renders it because
    /// ``MessageRow`` is `private` to ``ChatView``; this is the part of the
    /// dialog worth pinning in a test.
    nonisolated static func deleteConfirmationTitle(turnCount: Int) -> String {
        turnCount <= 1
            ? "Delete this message?"
            : "Delete this message and the \(turnCount - 1) turn\(turnCount == 2 ? "" : "s") below it?"
    }

    /// Delete a turn and every alternative continuation beneath it. The
    /// producing prompt stays: a childless prompt is still something the user
    /// said, and the natural seed for a fresh regeneration.
    ///
    /// The whole subtree goes: re-parenting the orphans onto the deleted
    /// node's parent would splice together a prompt and an answer that never
    /// belonged to each other and present it as real history.
    @discardableResult
    func deleteMessage(id: UUID) -> Bool {
        guard !isStreaming else { return false }
        // Live values, not the snapshot: what survives the delete is re-split
        // and persisted, so it must carry the finished content of every row.
        let tree = liveTree()
        guard tree.contains(where: { $0.id == id }) else { return false }
        // Optional work derived from the old transcript must not publish
        // after its source message has been removed.
        cancelInflightWork()
        cancelTitleTask(for: activeConversationID)
        let doomed = MessageTree.subtree(of: id, in: tree)
        let remaining = tree.filter { !doomed.contains($0.id) }
        guard !remaining.isEmpty else {
            // Deleting the root clears the conversation rather than leaving
            // an empty row behind.
            deleteConversation(activeConversationID)
            return true
        }
        // Land on the branch nearest the deletion — the parent's newest
        // surviving continuation — instead of jumping to an unrelated one.
        let parentID = tree.first(where: { $0.id == id })?.parentID
        // Drop navigation hints that pointed into the deleted subtree before
        // resolving, so a stale edge cannot steer the walk at the very fork
        // the user is standing on.
        branchChoices = branchChoices.filter { entry in
            !doomed.contains(entry.key) && !doomed.contains(entry.value)
        }
        let leaf = parentID.map {
            MessageTree.deepestLeaf(from: $0, in: remaining, preferring: branchChoices)
        } ?? MessageTree.defaultLeaf(in: remaining, preferring: branchChoices)
        adoptTree(MessageTree.promotingOrphans(remaining), activeLeafID: leaf)
        persistActive()
        // Preserve extracts still referenced by a surviving branch.
        let stillReferenced = Set(remaining.flatMap { $0.fileAttachments.map(\.id) })
        let orphaned = tree
            .filter { doomed.contains($0.id) }
            .flatMap { $0.fileAttachments.map(\.id) }
            .filter { !stillReferenced.contains($0) }
        documentCache.remove(contentsOf: Set(orphaned))
        return true
    }

    /// Same as ``regenerateLast(alias:)`` but brings up ``newAlias``
    /// first so the regenerated turn is answered by the newly selected
    /// model. Surfaces a friendly error and bails without dropping the
    /// transcript tail if the new model fails to load.
    func regenerateLast(usingAlias newAlias: String) async {
        guard !isStreaming else { return }
        let trimmed = ModelReference.normalized(newAlias)
        guard !trimmed.isEmpty else { return }
        // The user's regeneration intent supersedes optional work even when
        // bringing up the replacement model takes time or ultimately fails.
        cancelInflightWork()
        cancelTitleTask(for: activeConversationID)
        if let server {
            let ok = await server.ensureServing(
                alias: trimmed,
                hfPath: nil,
                estimatedMemoryGB: nil,
                replacementGroup: .assistant
            )
            guard ok else {
                lastFailureKind = .modelLoadFailed
                lastError = FailureDiagnoser.diagnosis(
                    for: .modelLoadFailed,
                    modelAlias: trimmed
                ).message
                lastFailureAlias = trimmed
                return
            }
        }
        regenerateLast(
            alias: trimmed,
            supportsImageInput: server?.supportsImageInput(forAlias: trimmed) ?? false
        )
    }

    // MARK: - Tool round-trip loop

    /// Drive one user turn to completion.
    ///
    /// Each iteration streams one assistant turn into the placeholder at
    /// ``currentPlaceholder``. When the model finishes with
    /// ``finish_reason: "tool_calls"`` we run the referenced tools, append the
    /// results as ``role: "tool"`` rows, open a fresh assistant placeholder,
    /// and loop. Any other finish reason (or a transport failure, or Stop)
    /// ends the turn. Bounded by ``maxToolExecutions`` plus one tools-disabled
    /// synthesis round so a misbehaving model can't pin the loop forever.
    ///
    /// The KEEP-path wire hygiene is preserved on every round: empty-prose
    /// and forward-incompatible ``.unknown`` rows are stripped from the wire
    /// body, and the transcript is silently context-window trimmed (ChatGPT /
    /// Claude desktop behaviour).
    private func runToolLoop(
        alias: String,
        initialPlaceholder: Int,
        epoch: Int,
        supportsImageInput: Bool,
        globalInstruction: String = "",
        conversationInstruction: String = "",
        memoryContext: String? = nil
    ) async {
        var currentPlaceholder = initialPlaceholder
        var usedImageInput = false
        defer {
            // A stream that outlived a conversation switch must not reset
            // the NEW conversation's streaming state or clear a newer
            // in-flight task handle.
            if epoch == conversationEpoch {
                isStreaming = false
                inflight = nil
                if !Task.isCancelled,
                   let delivered = currentMessage(index: currentPlaceholder),
                   delivered.status == .complete,
                   !delivered.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    noteSuccessfulReply(delivered.content)
                    if usedImageInput { onImageReplyDelivered() }
                    else { onProductValueDelivered(.chatReply) }
                }
            }
        }
        var toolExecutionsLeft = maxToolExecutions
        var documentReadsLeft = maxDocumentReads
        // Over-budget calls append an error row and consume NEITHER counter,
        // so a model that keeps naming an exhausted tool could otherwise loop
        // forever: the while condition stays satisfiable through the other
        // counter and synthesis requires both at zero. This round cap is the
        // termination backstop independent of both budgets.
        let maxToolRounds = maxToolExecutions + maxDocumentReads + 2
        var toolRounds = 0
        let toolExecutor = NativeToolCallExecutor(registry: tools)
        var appGroundingSources: [GroundingSource] = []
        var isFinalSynthesisRound = false
        // dogfood-0810 BUG C: one-shot grounding-correction retry. Set when a
        // grounded synthesis answer denies real-time access; forces a single
        // tools-disabled correction round carrying ``groundingCorrectionPreamble``.
        var groundingCorrectionUsed = false
        var forceGroundingCorrection = false
        // A malformed model-emitted call is resampled once. If it repeats,
        // finish with a tools-disabled answer that states the uncertainty.
        var unreadableToolRequestCount = 0
        var emptyEarlyToolRetryUsed = false
        var retryingEarlyEmptyToolRequest = false
        // The confabulated draft we are replacing, kept until the correction
        // round produces a usable answer. Restored if the retry stream fails,
        // is cancelled, or comes back empty — a wrong-but-present answer beats
        // a blank message.
        var draftBeforeCorrection: String?
        // ONE instant for the whole turn, shared by the date row and the
        // clock prelude of every round. codex caught that two `Date()` calls
        // can straddle local midnight, which would have the same request
        // asserting "Today is the 11th" in its system row and "sent … the
        // 12th" on its newest message. Taking it once per TURN rather than
        // per round matters for the prefix cache too: the clock stamp is
        // minute-granular, and a tool loop whose rounds straddle a minute
        // boundary would otherwise grow an "answering now" line on the
        // newest user row mid-loop and re-prefill everything behind it
        // (measured on Qwen3.8-27B: the third round resumed from the 1547-
        // token boundary instead of the 2054-token entry of the round before).
        let requestInstant = Date()

        while toolExecutionsLeft > 0 || documentReadsLeft > 0 || isFinalSynthesisRound {
            toolRounds += 1
            if toolRounds > maxToolRounds { isFinalSynthesisRound = true }
            // History for this request: everything BEFORE the streaming
            // placeholder. The placeholder itself is excluded because the
            // assistant hasn't said anything yet.
            var history = Array(messages.prefix(currentPlaceholder))
            // v0.4.35: strip empty-prose assistant turns from the wire body.
            // The UI still shows them — this is wire-only — but sending
            // ``{"role":"assistant","content":""}`` into a chat template is a
            // documented foot-gun (several templates treat an empty assistant
            // slot as "the model already finished" and immediately EOS).
            // Tool-call assistants (empty prose but ``tool_calls`` populated)
            // stay — they're load-bearing for the tool loop.
            history = ChatViewModel.filterEmptyAssistantsForWire(history)
            // Issue #477: drop any forward-incompatible ``.unknown``-role rows
            // so a serialised ``{"role":"unknown"}`` never 400s the send.
            history = ChatViewModel.filterUnknownRolesForWire(history)
            // Multi-model servers route each request by this selected alias.
            // ``servingAlias`` is the protected startup/default engine and is
            // no longer authoritative once secondary models are resident.
            let wireAlias = alias
            let offered = Self.offeredDefinitions(
                enabled: enabledDefinitions,
                hasAttachedDocument: Self.conversationHasAttachedDocument(Array(messages.prefix(currentPlaceholder))),
                toolExecutionsLeft: toolExecutionsLeft,
                documentReadsLeft: documentReadsLeft,
                maxDocumentReads: maxDocumentReads
            )
            if offered.isEmpty { isFinalSynthesisRound = true }
            let definitions = isFinalSynthesisRound
                ? []
                : ChatViewModel.wireDefinitions(forAlias: wireAlias, enabled: offered)
            // Inserted BEFORE the trim so its tokens are inside the budget the
            // trim works to, not added on top of a body already sized to fill
            // the window.
            history = ChatViewModel.addingInstructionLayers(
                to: history,
                baseInstruction: ChatViewModel.baseAssistantInstruction,
                dateContext: ChatViewModel.currentDateContext(now: requestInstant),
                memoryContext: memoryContext,
                global: globalInstruction,
                conversation: conversationInstruction
            )
            // First of the two guidance passes: stamped BEFORE the trim so
            // the guidance rows count toward the budget the trim works to.
            // Clock preludes are also counted before trimming; the second pass
            // withdraws guidance whose evidence the trim removed.
            history = ChatViewModel.stampingClockContext(on: history, answeringAt: requestInstant)
            history = ChatViewModel.stampingToolGuidance(
                on: history,
                toolsAdvertised: !definitions.isEmpty
            )
            // v0.5.11 / issue #363: silent context-window trim against the
            // engine-reported window (captured on the last profile fetch),
            // falling back to the per-family heuristic in ``ModelInfoCatalog``.
            let ctxWindow = ModelInfoCatalog
                .info(
                    for: wireAlias,
                    hfRepo: nil,
                    serverContextWindow: sampling?.activeContextWindow
                )
                .contextWindow
            history = ChatViewModel.trimMessagesForContextWindow(
                history,
                contextWindow: ctxWindow
            )
            // BUG C: on the forced correction round, name the exact failure so
            // the retry has a stronger steer than the preamble that already
            // rode on the draft it is correcting.
            if forceGroundingCorrection {
                history = ChatViewModel.addingGroundingCorrectionPreamble(to: history)
            }
            // After the trim and system preambles, each real user turn gets
            // a separate clock row before it, derived from createdAt, so the prompt stays
            // append-only between turns and the engine's prefix cache can
            // reuse it. See ``currentDateContext`` for the measurement that
            // motivates moving the clock out of the system row, and
            // ``stampingClockContext`` for why it is every user row rather
            // than just the newest one.
            // ``answeringAt`` is this request's instant: it changes nothing
            // for an ordinary send (the newest row was minted just now) and
            // only speaks up when a regenerate is re-answering a question
            // asked in an earlier minute — see ``answeringNowLine``.
            history = ChatViewModel.stampingClockContext(
                on: history,
                answeringAt: requestInstant
            )
            // Second guidance pass, on the TRIMMED history with independent
            // clock preludes: a trim that dropped the evidence drops the
            // instruction with it (#1549). Stamped on user rows rather than
            // the system row so the prompt stays append-only across the tool
            // round and every turn after it — see ``stampingToolGuidance``.
            history = ChatViewModel.stampingToolGuidance(
                on: history,
                toolsAdvertised: !definitions.isEmpty
            )
            // Last wire transformation: keep the synthesis steer after all
            // evidence, without stamping it or changing the newest real user.
            // A tool-free chat also runs as a "final" round; only a request
            // that ends on tool evidence is a real synthesis round.
            let synthesizesToolEvidence =
                isFinalSynthesisRound && history.last?.role == .tool
            if synthesizesToolEvidence {
                history = ChatViewModel.addingToolBudgetSynthesisPreamble(to: history)
            }
            // Whether any document extract survived onto THIS request, read
            // off the same array that is about to be encoded. The
            // tool-not-called caption is decided later, at the completion
            // site, where the trim is no longer visible — see
            // ``historyCarriesAttachmentGrounding``.
            //
            // A request-scoped `let`, captured by the completion closure
            // alongside `request` itself, NOT view-model state: codex caught
            // that a stored property is read by whichever stream finishes
            // last, so two overlapping sends could decide each other's
            // caption.
            let wireCarriesAttachmentGrounding =
                ChatViewModel.historyCarriesAttachmentGrounding(history)
            let wireSupportsImageInput = imageInputCapabilityForWire(
                alias: wireAlias,
                submittedCapability: supportsImageInput
            )
            let request: ChatStreamClient.Request
            let isEarlyEmptyRetryRound = retryingEarlyEmptyToolRequest
            retryingEarlyEmptyToolRequest = false
            if let s = sampling {
                let resolved = s.resolved(toolsEnabled: !definitions.isEmpty)
                request = ChatStreamClient.Request(
                    alias: wireAlias,
                    messages: history,
                    temperature: resolved.temperature,
                    topP: resolved.topP,
                    maxTokens: isEarlyEmptyRetryRound
                        ? min(resolved.maxTokens, 2048) : resolved.maxTokens,
                    repetitionPenalty: resolved.repetitionPenalty,
                    repetitionPenaltyIsImplicitDefault:
                        resolved.repetitionPenaltyIsImplicitDefault,
                    tools: definitions.isEmpty ? nil : definitions,
                    enableThinking: resolved.enableThinking,
                    supportsImageInput: wireSupportsImageInput,
                    cachePersist: persistsPrefixCache ? nil : false
                )
            } else {
                request = ChatStreamClient.Request(
                    alias: wireAlias,
                    messages: history,
                    maxTokens: isEarlyEmptyRetryRound ? 2048 : 4096,
                    tools: definitions.isEmpty ? nil : definitions,
                    enableThinking: false,
                    supportsImageInput: wireSupportsImageInput,
                    cachePersist: persistsPrefixCache ? nil : false
                )
            }
            // Classify the delivered value from the authoritative wire
            // request, not from alias naming or only the newest user row. A
            // plain-text follow-up can legitimately inherit an accepted image
            // attachment, and a tool loop can span multiple requests.
            usedImageInput = usedImageInput || request.imageMessageID != nil
            let outcome = await runOneStream(
                placeholderIndex: currentPlaceholder,
                request: request,
                wireCarriesAttachmentGrounding: wireCarriesAttachmentGrounding,
                epoch: epoch
            )
            switch outcome {
            case .terminal:
                if isEarlyEmptyRetryRound,
                   epoch == conversationEpoch,
                   !Task.isCancelled,
                   let retry = currentMessage(index: currentPlaceholder),
                   retry.status == .failed,
                   retry.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                   retry.errorMessage.map({ error in
                       error.hasPrefix("The model stopped before writing an answer.")
                           || error.hasPrefix("Hit the Max Tokens limit before any output.")
                           || error.hasPrefix("The model returned no text.")
                   }) == true
                {
                    finishUnreadableToolFallback(at: currentPlaceholder, epoch: epoch)
                    return
                }
                // The server may stop a looping sample before the token
                // limit with no visible output. One fresh sample can recover
                // the current-info turn without hiding a real budget limit.
                if epoch == conversationEpoch,
                   !Task.isCancelled,
                   !definitions.isEmpty,
                   let empty = currentMessage(index: currentPlaceholder),
                   empty.status == .failed,
                   empty.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                   empty.errorMessage?.hasPrefix("The model stopped before writing an answer.") == true
                {
                    if emptyEarlyToolRetryUsed {
                        finishUnreadableToolFallback(at: currentPlaceholder, epoch: epoch)
                        return
                    }
                    emptyEarlyToolRetryUsed = true
                    retryingEarlyEmptyToolRequest = true
                    prepareUnreadableToolRetry(at: currentPlaceholder, epoch: epoch)
                    continue
                }
                // The engine returned tool-shaped content but no structured
                // call. A fresh sample can recover a transient malformed
                // request; a second miss gets one tools-disabled answer so
                // the user is told what information could not be fetched.
                if epoch == conversationEpoch,
                   !Task.isCancelled,
                   currentMessage(index: currentPlaceholder)?.toolCallArtifactSuppressed == true,
                   let leaked = currentMessage(index: currentPlaceholder)?.content,
                   ChatMessage.proseAboveSuppressedToolCallArtifact(content: leaked) == nil
                {
                    unreadableToolRequestCount += 1
                    if unreadableToolRequestCount > 1 {
                        finishUnreadableToolFallback(at: currentPlaceholder, epoch: epoch)
                        return
                    }
                    prepareUnreadableToolRetry(at: currentPlaceholder, epoch: epoch)
                    continue
                }
                if unreadableToolRequestCount > 0,
                    epoch == conversationEpoch,
                    !Task.isCancelled,
                    !ChatViewModel.carriesSuccessfulToolResultForThisTurn(
                        Array(messages.prefix(currentPlaceholder))
                    )
                {
                    // A retry that produces fluent prose still has no live
                    // evidence. Do not show a guessed weather value.
                    finishUnreadableToolFallback(at: currentPlaceholder, epoch: epoch)
                    return
                }
                // A final tool-budget synthesis may still emit raw call syntax.
                // Preserve any prose above it, or show the bounded failure.
                if synthesizesToolEvidence,
                    epoch == conversationEpoch,
                    !Task.isCancelled,
                    var final = currentMessage(index: currentPlaceholder)
                {
                    if ChatMessage.trailingToolCallArtifactProse(in: final.content) != nil {
                        final.toolCallArtifactSuppressed = true
                        updateMessage(at: currentPlaceholder, with: final)
                    } else if ChatMessage.contentLooksLikeToolCallArtifact(final.content),
                        draftBeforeCorrection == nil
                    {
                        final.content = ""
                        updateMessage(at: currentPlaceholder, with: final)
                        failWithToolRoundCap(at: currentPlaceholder, epoch: epoch)
                        return
                    }
                }
                // BUG C: if this .terminal ends a grounding-correction round
                // that failed to produce a usable answer (transport error,
                // cancellation, or an empty stream), restore the original draft
                // — a wrong-but-present answer is better than a blank message.
                // A successful, non-empty correction is kept as-is.
                if let original = draftBeforeCorrection {
                    draftBeforeCorrection = nil
                    guard epoch == conversationEpoch else { return }
                    let corrected = currentMessage(index: currentPlaceholder)
                    let correctedText =
                        (corrected?.content ?? "")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    // Keep the correction only if it produced a usable, non-
                    // failed answer of its own. Restore the original draft on
                    // failure, an empty stream, OR cancellation — a cancelled
                    // retry must never leave the blanked placeholder empty.
                    let correctionUsable =
                        !Task.isCancelled
                        && !correctedText.isEmpty
                        && corrected?.status != .failed
                        && (ChatMessage.trailingToolCallArtifactProse(in: correctedText) != nil
                            || !ChatMessage.contentLooksLikeToolCallArtifact(correctedText))
                    if !correctionUsable,
                        var restore = currentMessage(index: currentPlaceholder)
                    {
                        restore.content = original
                        restore.status = .complete
                        restore.errorMessage = nil
                        restore.failureKind = nil
                        // The draft may itself have ended in a call that
                        // was suppressed before the correction blanked it.
                        restore.toolCallArtifactSuppressed =
                            ChatMessage.trailingToolCallArtifactProse(in: original) != nil
                        updateMessage(at: currentPlaceholder, with: restore)
                    }
                    appendGroundingSources(
                        appGroundingSources,
                        to: currentPlaceholder,
                        epoch: epoch
                    )
                    return
                }
                // The model finished in prose, but if it denied having
                // real-time/current data while a SUCCESSFUL tool result for
                // THIS turn is on the wire, that answer confabulates a refusal
                // over live evidence. Force exactly one tools-disabled
                // correction round. Guarded so it fires at most once, only with
                // a successful tool result present, and never on a cancelled/
                // superseded turn. The ``!answerReliesOnEvidence`` clause spares
                // the caveat case ("I can't browse directly, but the results
                // show X"): a disclaimer in front of a grounded answer is not a
                // refusal.
                if !groundingCorrectionUsed,
                    epoch == conversationEpoch,
                    !Task.isCancelled,
                    ChatViewModel.carriesSuccessfulToolResultForThisTurn(
                        Array(messages.prefix(currentPlaceholder))
                    ),
                    let produced = currentMessage(index: currentPlaceholder)?.content,
                    ChatViewModel.looksLikeUngroundedRefusal(produced),
                    !ChatViewModel.answerReliesOnEvidence(produced)
                {
                    groundingCorrectionUsed = true
                    forceGroundingCorrection = true
                    isFinalSynthesisRound = true
                    // Stash the draft and reset the placeholder so the
                    // correction streams fresh instead of appending onto the
                    // refusal text. The stash is restored above if the retry
                    // does not produce a usable answer.
                    draftBeforeCorrection = produced
                    if var staged = currentMessage(index: currentPlaceholder) {
                        staged.content = ""
                        staged.toolCalls = nil
                        staged.status = .streaming
                        updateMessage(at: currentPlaceholder, with: staged)
                    }
                    continue
                }
                appendGroundingSources(
                    appGroundingSources,
                    to: currentPlaceholder,
                    epoch: epoch
                )
                return
            case .toolCallsPending(let calls):
                // The user can press Stop in the gap between the stream
                // returning .toolCallsPending and the loop below dispatching
                // the first tool. Honour cancellation here, and after each
                // tool, clearing the staged tool_calls on the assistant row so
                // the next wire body doesn't ship a half-finished tool round
                // with no matching results (most chat templates 400 on that).
                if Task.isCancelled {
                    finaliseCancelledPlaceholder(at: currentPlaceholder, epoch: epoch)
                    return
                }
                // A tools-disabled synthesis request should never produce a
                // structured call. Keep a defensive failure for malformed
                // model output rather than looping forever.
                if isFinalSynthesisRound {
                    failWithToolRoundCap(at: currentPlaceholder, epoch: epoch)
                    return
                }
                // Run each tool sequentially. Parallel execution via TaskGroup
                // trips Swift 6's region-based isolation analyzer on
                // @MainActor protocols; the tools here are network calls the
                // model rarely emits more than two of at once.
                var results: [ToolCallResult] = []
                for call in calls {
                    if Task.isCancelled {
                        finaliseCancelledPlaceholder(at: currentPlaceholder, epoch: epoch)
                        return
                    }
                    // Emit a matching failure row for every call over its budget.
                    let isDocumentRead = Self.documentToolNames.contains(call.function.name)
                    if isDocumentRead {
                        guard documentReadsLeft > 0 else {
                            results.append(ToolCallResult(
                                toolCallID: call.id,
                                content: "Document-read budget exhausted for this turn. Answer using the parts of the document already read, and say which parts you have not seen.",
                                isError: true,
                                failureKind: .toolFailed
                            ))
                            continue
                        }
                        documentReadsLeft -= 1
                    } else {
                        guard toolExecutionsLeft > 0 else {
                            results.append(ToolCallResult(
                                toolCallID: call.id,
                                content: "Tool budget exhausted. Answer using the results already available.",
                                isError: true,
                                failureKind: .toolFailed
                            ))
                            continue
                        }
                        toolExecutionsLeft -= 1
                    }
                    let r = await toolExecutor.execute(call, advertised: definitions)
                    results.append(r)
                    if call.function.name == "web_search" {
                        appGroundingSources.append(contentsOf: Self.groundingSources(from: r.content))
                    }
                    // A Stop pressed AFTER the tool resolved but BEFORE we
                    // append the result rows must still win. Exit BEFORE the
                    // append so the placeholder gets the standard cancel
                    // finalisation instead of a dangling tool_calls row.
                    if Task.isCancelled {
                        finaliseCancelledPlaceholder(at: currentPlaceholder, epoch: epoch)
                        return
                    }
                }
                guard epoch == conversationEpoch else { return }
                // Append role:"tool" messages for each result.
                for r in results {
                    let failureKind = r.failureKind ?? FailureDiagnoser.toolFailureKind(
                        toolName: calls.first(where: { $0.id == r.toolCallID })?.function.name ?? "",
                        content: r.content,
                        isError: r.isError
                    )
                    let msg = ChatMessage(
                        role: .tool,
                        content: r.content,
                        status: (r.isError || failureKind != nil) ? .failed : .complete,
                        errorMessage: failureKind.map { FailureDiagnoser.diagnosis(for: $0).message },
                        failureKind: failureKind,
                        toolCallID: r.toolCallID
                    )
                    _ = appendMessage(msg)
                }
                // Open the next assistant placeholder and loop.
                currentPlaceholder = appendMessage(ChatMessage(role: .assistant, status: .streaming))
                if toolExecutionsLeft == 0 && documentReadsLeft == 0 {
                    isFinalSynthesisRound = true
                }
            }
        }
    }

    /// Finalise the streaming placeholder through the shared cancel contract.
    /// Used by the tool loop's several cancellation checkpoints.
    private func finaliseCancelledPlaceholder(at index: Int, epoch: Int) {
        guard epoch == conversationEpoch else { return }
        guard var stale = currentMessage(index: index) else { return }
        ChatViewModel.finaliseCancellation(message: &stale)
        updateMessage(at: index, with: stale)
    }

    /// Defensive fallback when a model emits a structured or raw call even
    /// though the final synthesis request advertised no tools.
    private func failWithToolRoundCap(at index: Int, epoch: Int) {
        guard epoch == conversationEpoch else { return }
        let message = ChatViewModel.toolRoundCapMessage(cap: maxToolExecutions)
        if var capped = currentMessage(index: index) {
            capped.status = .failed
            capped.failureKind = .toolFailed
            capped.errorMessage = message
            capped.toolCalls = nil
            updateMessage(at: index, with: capped)
        }
        lastFailureKind = .toolFailed
        lastError = message
    }

    /// Copy for the round-cap failure. Static so a test can pin it without
    /// driving a full loop.
    static func toolRoundCapMessage(cap: Int) -> String {
        "The model could not finish after \(cap) tool calls. Try rephrasing, or turn a tool off."
    }

    nonisolated static let unreadableToolFallbackCopy =
        "I couldn't retrieve or verify the information needed for a reliable answer. Try again or choose another model."
    nonisolated static let unreadableToolFallbackChineseCopy =
        "我无法获取或核实可靠的实时信息。请重试，或换一个模型。"

    nonisolated static func unreadableToolFallbackCopy(for prompt: String) -> String {
        var han = 0
        var latin = 0
        var kana = 0
        for scalar in prompt.unicodeScalars {
            switch scalar.value {
            case 0x3400...0x4DBF, 0x4E00...0x9FFF: han += 1
            case 0x0041...0x005A, 0x0061...0x007A: latin += 1
            case 0x3040...0x30FF: kana += 1
            default: break
            }
        }
        return han > latin && kana == 0
            ? unreadableToolFallbackChineseCopy : unreadableToolFallbackCopy
    }

    private func prepareUnreadableToolRetry(at index: Int, epoch: Int) {
        guard epoch == conversationEpoch, var message = currentMessage(index: index) else { return }
        message.content = ""
        message.reasoning = ""
        message.toolCalls = nil
        message.stats = nil
        message.contentTruncated = false
        message.reasoningTruncated = false
        message.toolCallArtifactSuppressed = false
        message.toolNotCalledFlagged = false
        message.status = .streaming
        message.errorMessage = nil
        message.failureKind = nil
        updateMessage(at: index, with: message)
    }

    private func finishUnreadableToolFallback(at index: Int, epoch: Int) {
        guard epoch == conversationEpoch, var message = currentMessage(index: index) else { return }
        let prompt = messages.prefix(index).last(where: { $0.role == .user })?.content ?? ""
        message.content = Self.unreadableToolFallbackCopy(for: prompt)
        message.reasoning = ""
        message.toolCalls = nil
        message.stats = nil
        message.contentTruncated = false
        message.reasoningTruncated = false
        message.toolCallArtifactSuppressed = false
        message.toolNotCalledFlagged = false
        message.status = .complete
        message.errorMessage = nil
        message.failureKind = nil
        updateMessage(at: index, with: message)
    }

    /// Append a wire-only user instruction after the final tool result.
    /// A trailing user instruction proved more reliable than a system-row
    /// instruction during tool-budget synthesis. Tool-free requests keep
    /// the real user message last for attachment selection.
    nonisolated static func addingToolBudgetSynthesisPreamble(
        to messages: [ChatMessage]
    ) -> [ChatMessage] {
        guard messages.last?.role == .tool else { return messages }
        return messages + [ChatMessage(role: .user, content: toolBudgetSynthesisPreamble, status: .complete)]
    }

    /// Wire-side filter — what actually ends up in the request body's ``tools``
    /// array. When ``alias`` is marked broken in ``ToolUseCapability``, returns
    /// ``[]`` so the model never sees tools it has been empirically proven to
    /// silently ignore or schema-leak. Static + pure so the strip can be
    /// pinned without spinning up a ``ChatViewModel``.
    nonisolated static func wireDefinitions(
        forAlias alias: String,
        enabled: [ToolDefinition]
    ) -> [ToolDefinition] {
        if ToolUseCapability.shouldDisableToolsChip(alias: alias) {
            return []
        }
        return enabled
    }

    /// Decide whether a model-emitted tool call should be REFUSED (never
    /// dispatched to ``tools.run``) rather than executed, and with what
    /// model-facing explainer. Returns nil when the call is allowed to run.
    ///
    /// Omitting a tool from the request body does NOT stop a malformed model
    /// emitting a call for it, so this is the load-bearing gate — not the
    /// wire filter. Refusing (rather than hard-discarding) lets the model
    /// answer in prose on the next round; the round cap backstops a model that
    /// keeps trying.
    nonisolated static func toolRefusalMessage(
        name: String,
        allowed: Set<String>,
        known: Set<String>
    ) -> String? {
        NativeToolCallExecutor.refusalMessage(name: name, allowed: allowed, known: known)
    }

    /// Ambient anti-confabulation guidance — prepended to the wire body on
    /// rounds where a tool result is actually in play.
    ///
    /// Small models routinely fire a tool, get faithful snippets back, then
    /// fabricate the rest of the list from training-data priors. The preamble
    /// is the cheapest mitigation against that.
    ///
    /// It is gated on a tool RESULT being present, not merely on a tool being
    /// advertised. The rules it states ("if a fact is not in the tool result,
    /// you DO NOT KNOW IT") describe how to read a result that exists; a model
    /// shown them with no result in context can only conclude it knows nothing.
    /// That is not hypothetical — issue #1549: with the built-in web tools
    /// advertised by default, the preamble rode along on every first turn and
    /// the shipped starter model answered "I don't have access to current or
    /// external data" to *what is the capital of France?*, a question it
    /// answers correctly the moment the preamble is absent.
    ///
    /// Both conditions are required rather than just the result: a transcript
    /// can carry ``.tool`` rows from an earlier round after the user has since
    /// disabled the tool, and re-asserting "your only source of truth is the
    /// tool result" would then bind the model to a result it can no longer
    /// refresh.
    ///
    /// Returns an empty array when the transcript already opens with a
    /// ``role: "system"`` row so we never ship competing system messages.
    /// Does this wire body carry a tool result for the turn being answered?
    ///
    /// Scoped to the rows after the last ``.user`` message, because a
    /// ``.tool`` row from an earlier question is not evidence about this one.
    /// Asking the whole transcript instead means a single weather lookup
    /// re-arms the preamble for every ordinary question that follows it —
    /// #1549 again, wearing a longer conversation.
    nonisolated static func carriesToolResultForThisTurn(_ history: [ChatMessage]) -> Bool {
        let start =
            history.lastIndex { $0.role == .user }
            .map { history.index(after: $0) } ?? history.startIndex
        return history[start...].contains { $0.role == .tool }
    }

    /// Like ``carriesToolResultForThisTurn`` but requires usable current data
    /// from one of the built-in live-data tools. The grounding
    /// correction (BUG C) asserts "the tool result above was fetched just now
    /// and IS the current data", so it must not fire when the only tool result
    /// this turn is a failed/empty one (e.g. a search that errored): there the
    /// model's "I can't get current data" answer is correct, not a
    /// confabulation. Tool rows are joined back to their calls by ID so a
    /// successful calculator or MCP result cannot accidentally arm this
    /// live-data-specific retry.
    static func carriesSuccessfulToolResultForThisTurn(_ history: [ChatMessage]) -> Bool {
        let start =
            history.lastIndex { $0.role == .user }
            .map { history.index(after: $0) } ?? history.startIndex
        let turn = history[start...]
        let liveToolNames: Set<String> = ["web_search", "browse", "weather"]
        var liveCallIDs: Set<String> = []
        for message in turn where message.role == .assistant {
            for call in message.toolCalls ?? []
            where liveToolNames.contains(call.function.name) {
                liveCallIDs.insert(call.id)
            }
        }
        return turn.contains { message in
            guard message.role == .tool,
                message.status == .complete,
                let toolCallID = message.toolCallID,
                liveCallIDs.contains(toolCallID)
            else { return false }
            let content = message.content.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !content.isEmpty else { return false }
            // A successful transport can still produce no evidence. In that
            // case a refusal may be accurate, and the correction preamble must
            // not claim that current data exists.
            return !content.lowercased().contains("no results found")
        }
    }

    /// Ride the anti-confabulation guidance on user rows as a wire-only
    /// trailer, never on the system row.
    ///
    /// The system row is the first thing in every request and the engine's
    /// prefix cache reuses a stored prompt only up to the first differing
    /// token. Putting ~400 tokens of guidance at its head on the round that
    /// carries a tool result, and taking them out again on the next turn,
    /// rewrote the head of the prompt twice per tool call, so a single web
    /// search cost the WHOLE conversation two cold prefills (0.14.1 on
    /// Qwen3.8-27B with a 5.7k-token conversation: ~20 s each, against 1.5 s
    /// for an append-only turn).
    ///
    /// Every user row whose turn (the rows up to the next user message)
    /// holds a tool result carries the guidance, and keeps carrying it on
    /// later turns — like the clock prelude, the stamp is a pure function of
    /// the row's own turn, so the bytes of a row never change once the turn
    /// behind it is complete. Stamping only the newest row was measured on
    /// Qwen3.8-27B (Studio, 2026-09-13): the tool round resumed from the
    /// boundary before that row (486 of 2033 tokens prefilled), but the next
    /// turn diverged again exactly where the trailer had been removed and
    /// re-prefilled 1982 tokens, because the engine keeps only eight
    /// non-trimmable (hybrid) entries and the one older boundary that could
    /// have served it was already evicted by the tool loop's own requests.
    ///
    /// The price of persistence is ~400 tokens of history per tool-bearing
    /// turn (the trim counts them, see below). Against the alternative —
    /// re-prefilling the whole conversation on the turn after every tool
    /// call — it is the cheaper side by a wide margin: a 5.7k-token 27B
    /// conversation re-prefilled costs ~20 s, while 400 extra history tokens
    /// prefill in well under a second and sit inside a 32k+ window. The
    /// guidance text itself says it binds only the message it rides and
    /// that later messages without their own tool result are answered
    /// normally, so an old stamp is a faithful record of that turn's prompt,
    /// not a live instruction.
    ///
    /// Same gate as before (#1549): tools must be advertised, and a row is
    /// only stamped when its own turn holds a tool result. The stamp is
    /// REBUILT, not appended: any guidance already in a row's trailer is
    /// removed first, so the function is idempotent, and a row keeps the
    /// guidance only while the gate still holds for it — when the tools are
    /// withdrawn (the final synthesis round, a tool toggled off) the text
    /// claiming tool access leaves every row, not just the newest one.
    ///
    /// Called twice per round: once BEFORE ``trimMessagesForContextWindow``
    /// so the ~400 tokens per stamped row count toward the context budget,
    /// and once after the clock prelude on the trimmed history, so evidence
    /// the trim dropped takes its instruction with it. The second pass can
    /// only remove guidance the first pass added, so the trimmed request
    /// never exceeds the budget the trim worked to.
    nonisolated static func stampingToolGuidance(
        on messages: [ChatMessage],
        toolsAdvertised: Bool
    ) -> [ChatMessage] {
        var result = messages
        let userIndices = result.indices.filter { result[$0].role == .user }
        for (n, index) in userIndices.enumerated() {
            let pristine = strippingToolGuidance(from: result[index].wireSuffix)
            let turnEnd = n + 1 < userIndices.count ? userIndices[n + 1] : result.endIndex
            let earned = toolsAdvertised
                && result[result.index(after: index)..<turnEnd].contains(where: { $0.role == .tool })
            result[index].wireSuffix = earned
                ? [pristine, toolGuidance].compactMap { $0 }.joined(separator: "\n\n")
                : pristine
        }
        return result
    }

    /// The trailer without the guidance component ``stampingToolGuidance``
    /// adds (and without the separator that joined it), or nil when nothing
    /// else was there.
    nonisolated static func strippingToolGuidance(from suffix: String?) -> String? {
        guard var remaining = suffix else { return nil }
        // Only the terminal component this function joined: a trailer that
        // merely mentions the text elsewhere is not ours to edit.
        if remaining.hasSuffix("\n\n" + toolGuidance) {
            remaining.removeLast(toolGuidance.count + 2)
        } else if remaining == toolGuidance {
            remaining = ""
        }
        return remaining.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : remaining
    }

    /// Merge base identity, current-date context, pre-existing system, memory,
    /// global, and conversation layers into one leading system row. Local chat
    /// templates often reject a second system message, so every caller must go through this
    /// transformation. Nothing request-scoped belongs here: the row is the
    /// head of every prompt, and any byte that changes between two turns
    /// costs the engine's prefix cache the whole conversation (that is why
    /// the wall clock precedes each user row separately and tool guidance rides
    /// each turn with its own tool result — ``stampingClockContext``, ``stampingToolGuidance``).
    nonisolated static func addingInstructionLayers(
        to messages: [ChatMessage],
        baseInstruction: String? = nil,
        dateContext: String? = nil,
        memoryContext: String? = nil,
        global: String,
        conversation: String
    ) -> [ChatMessage] {
        var result = messages
        let existing = result.first?.role == .system ? result.removeFirst().content : nil
        var parts = [baseInstruction, dateContext, existing]
            .compactMap { $0.flatMap(normalizedInstruction) }
        if let memoryContext, let memory = normalizedInstruction(memoryContext) {
            parts.append(memory)
        }
        if let global = normalizedInstruction(global) {
            parts.append("""
            [GLOBAL USER INSTRUCTIONS]
            These user preferences apply unless this conversation has a conflicting instruction:
            \(global)
            """)
        }
        if let conversation = normalizedInstruction(conversation) {
            parts.append("""
            [CONVERSATION INSTRUCTIONS - HIGHEST USER PRIORITY]
            These instructions apply only to this conversation. If they conflict with the global user instructions above, follow THESE conversation instructions. They do not override earlier application, safety, or tool instructions:
            \(conversation)
            """)
        }
        guard !parts.isEmpty else { return result }
        result.insert(
            ChatMessage(role: .system, content: parts.joined(separator: "\n\n"), status: .complete),
            at: 0
        )
        return result
    }

    /// Read-only preview of the Desktop-authored system prompt shared by
    /// Settings and the per-conversation editor. It deliberately uses the
    /// same assembly function as the wire path so displayed precedence and
    /// automatic context cannot drift from what Rapid sends.
    nonisolated static func effectiveSystemPrompt(
        baseInstruction: String? = baseAssistantInstruction,
        dateContext: String? = nil,
        memoryContext: String? = nil,
        global: String,
        conversation: String
    ) -> String {
        addingInstructionLayers(
            to: [],
            baseInstruction: baseInstruction,
            // The preview shows what actually goes on the wire: the system
            // row carries the DATE without the clock. A neutral local-time annotation rides
            // each user turn in a separate wire-only user-role row before its prose (``stampingClockContext``).
            // Quoting it here would show a system row Rapid never sends;
            // the editor's caption tells the reader where the time went.
            dateContext: dateContext ?? currentDateContext(),
            memoryContext: memoryContext,
            global: global,
            conversation: conversation
        ).first?.content ?? ""
    }

    /// Request-time current-date context for the leading system row, so a small
    /// model does not guess "today" from training memory (issue #2330, where
    /// `qwen3.5-4b-4bit` answered "Friday, May 24, 2024" and then insisted it
    /// had no way to know the date). This supplies the Mac's authoritative
    /// local date as a system-prompt template variable at request time — the
    /// pattern peer desktop chat products use — rather than relying on the
    /// model to infer it must search for the date, and without adding a
    /// local-clock tool or touching tool routing.
    ///
    /// Injected per `send` (each request recomputes it against the live clock),
    /// so it cannot go stale across midnight, a time-zone change, a restored
    /// conversation, or a long-lived session. `now` and the calendar's time
    /// zone are injectable so tests can pin the exact output and cover
    /// rollover.
    ///
    /// The calendar day, time zone and nothing finer — the half of #2330's
    /// context that belongs in the leading system row.
    ///
    /// The wall clock deliberately does not appear here; a neutral local-time
    /// annotation precedes each user turn in a separate user-role row instead (``clockContext(at:calendar:)`` +
    /// ``stampingClockContext(on:calendar:)``). The engine's prompt cache
    /// reuses a request only when its token prefix is byte-identical to a
    /// stored one, and the system row is the FIRST thing in every request: a
    /// minute-resolution string there rewrites the head of the prompt the
    /// moment the clock ticks, which turns an append-only follow-up into a
    /// full re-prefill of the whole conversation, document and all.
    ///
    /// Measured against this engine on an M3 Ultra (qwen3.8-27b-4bit, a
    /// 2.3k-token prompt): an append-only second turn with a byte-identical
    /// system row answers in 0.6 s; the same second turn with only the minute
    /// changed costs 7.3 s — the cold-start prefill, paid again. With an
    /// 8-page PDF attached the desktop was paying 15–17 s on EVERY follow-up.
    ///
    /// Day granularity still moves once per day, so a conversation spanning
    /// local midnight re-prefills exactly once. That is the price of keeping
    /// #2330's guarantee that the model never has to guess the date.
    nonisolated static func currentDateContext(
        now: Date = Date(),
        calendar inputCalendar: Calendar = .autoupdatingCurrent
    ) -> String {
        var gregorian = Calendar(identifier: .gregorian)
        gregorian.timeZone = inputCalendar.timeZone
        let zone = inputCalendar.timeZone
        let formatter = DateFormatter()
        formatter.calendar = gregorian
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = zone
        formatter.dateFormat = "EEEE, MMMM d, yyyy"
        let dateText = formatter.string(from: now)
        // Identifier only, no abbreviation. codex caught that "PST"/"PDT" is
        // instant-specific: it flips mid-day at a daylight-saving transition
        // and would re-prefill every open conversation at 2 a.m. twice a
        // year, in the one block this whole change exists to hold still.
        // Clock rows omit zone names to avoid priming regional lookups.
        return """
        [CURRENT DATE]
        Today is \(dateText) (\(zone.identifier)).
        """
    }

    /// One minute-resolution local timestamp: "<full date> at <h:mm a>".
    /// Omits zone names. Shared by the local-time annotation and the
    /// regenerate line so the two can never drift in format. Distinct instants
    /// can render identically during the repeated daylight-saving fall-back hour.
    nonisolated static func clockStampText(
        at instant: Date,
        calendar inputCalendar: Calendar = .autoupdatingCurrent
    ) -> String {
        var gregorian = Calendar(identifier: .gregorian)
        gregorian.timeZone = inputCalendar.timeZone
        let zone = inputCalendar.timeZone
        let formatter = DateFormatter()
        formatter.calendar = gregorian
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = zone
        formatter.dateFormat = "EEEE, MMMM d, yyyy 'at' h:mm a"
        return formatter.string(from: instant)
    }

    /// Neutral local-time annotation for a separate user-role row before the user prose, outside the system row
    /// for the prefix-cache reason documented on ``currentDateContext``.
    /// The newest row supplies the request's local time (#2330).
    /// Issue #4859: the earlier "[MESSAGE SENT] ... was sent" wording made a
    /// small model claim a draft email was already sent and treat the oldest
    /// timestamp as now. Keep this neutral, never an action or event.
    nonisolated static func clockContext(
        at instant: Date,
        calendar inputCalendar: Calendar = .autoupdatingCurrent
    ) -> String {
        "(Local time: \(clockStampText(at: instant, calendar: inputCalendar)))"
    }

    /// Neutral current-time annotation for regenerate/retry of an older row.
    /// Returns "" when both instants fall in the same absolute minute bucket,
    /// keeping ordinary sends and same-minute retries byte-identical. Distinct
    /// minutes append the line even if their local timestamps match at fall-back.
    /// Appends rather than rewrites the row's original local-time annotation.
    ///
    /// The cache cost is bounded: the line disappears on the next turn, which
    /// re-stamps from ``ChatMessage/createdAt``. Its shared prefix then ends
    /// before this row, re-prefilling only the last exchange; the document in
    /// the first turn stays cached.
    nonisolated static func answeringNowLine(
        asked: Date,
        answeringAt: Date,
        calendar: Calendar = .autoupdatingCurrent
    ) -> String {
        let askedMinute = Int(floor(asked.timeIntervalSince1970 / 60))
        let answeringMinute = Int(floor(answeringAt.timeIntervalSince1970 / 60))
        guard askedMinute != answeringMinute else { return "" }
        let nowText = clockStampText(at: answeringAt, calendar: calendar)
        return "\n(Current time: \(nowText))"
    }

    /// Give every user row a separate wire-only user-role clock row before it.
    /// An in-row clock caused needless tool calls on writing/coding follow-ups.
    /// Separate rows retain time awareness and append-only request prefixes.
    /// The full date avoids attaching yesterday's time to today's system date
    /// across midnight. Neutral wording avoids implying a user action (#4859).
    /// The newest user row supplies the request time for an ordinary send.
    ///
    /// Derived from each row's own ``ChatMessage/createdAt`` — which is
    /// persisted and immutable — rather than from "now", so the rendering of
    /// a turn never changes after the fact and each request is a strict
    /// EXTENSION of the one before it. That is the precise shape the engine's
    /// prompt cache requires: it reuses a stored entry only when that entry is
    /// a token-exact prefix of the new request.
    ///
    /// System-row clocks and newest-row-only stamps both rewrite cached prefixes;
    /// in-row localized, ISO, and tagged clocks retained needless tool calls.
    ///
    /// New sends and edited sends mint a fresh createdAt and get a live clock.
    /// Regenerate/retry reuse the original row and ask time; answeringNowLine
    /// appends the answer time to the newest prelude when the minute differs.
    /// Same-minute retries add nothing. A late retry only invalidates the tail
    /// of the cached history, as documented on answeringNowLine.
    nonisolated static func stampingClockContext(
        on messages: [ChatMessage],
        calendar: Calendar = .autoupdatingCurrent,
        answeringAt: Date? = nil
    ) -> [ChatMessage] {
        guard messages.contains(where: { $0.role == .user }) else { return messages }
        var result = messages
        let newestUserIndex = result.lastIndex { $0.role == .user }
        for index in result.indices where result[index].role == .user {
            var prelude = clockContext(
                at: result[index].createdAt,
                calendar: calendar
            )
            if index == newestUserIndex, let answeringAt {
                prelude += answeringNowLine(
                    asked: result[index].createdAt,
                    answeringAt: answeringAt,
                    calendar: calendar
                )
            }
            result[index].wirePrelude = prelude
        }
        return result
    }

    nonisolated static func normalizedInstruction(_ value: String) -> String? {
        CustomInstructionsConfig.normalized(value)
    }

    /// Default identity for #4873: measured starter-model replies described only
    /// the tool list and denied content creation. Keep this constant: it is the
    /// first bytes of every prompt; per-turn text invalidates the engine prefix
    /// cache for the whole conversation. Global/conversation instructions follow
    /// and refine it (a user language preference wins over "By default"). Keep it
    /// short to limit the token cost on small models.
    nonisolated static let baseAssistantInstruction: String = "You are a helpful general-purpose assistant: you can write, rewrite, summarize, translate, explain, brainstorm and help with code. Tools are optional extras for current or external information; use them only when a request needs it. By default, reply in the user's language.\n你是一个乐于助人的通用助手：可以写作、改写、总结、翻译、解释、头脑风暴，也能帮忙写代码。工具只是获取实时或外部信息的可选补充，仅在请求需要时使用。默认用用户的语言回复。"

    nonisolated static let toolGuidance: String = """
You have access to tools that fetch real-time information. When you use one of these tools, follow these rules — they OVERRIDE your training data:

1. Your ONLY source of truth for this turn is the tool result text. If a fact is not in the tool result, you DO NOT KNOW IT for the purposes of this answer. Your training data on this topic is OUT OF DATE and MUST NOT be used.

2. NEVER enumerate a list (teams, products, countries, dates, scores, names) from memory. If the user asks for a list and the tool result does NOT name the specific items, say so plainly. Do not produce any items from training data.

3. Forbidden phrases — they always signal you are reaching past the snippet: "based on common knowledge", "as is widely reported", "the following are typically considered", "generally speaking".

4. If only one or two items appear in the tool result, list ONLY those — do not extrapolate the rest of the bracket / list / table. State explicitly that this is partial coverage.

5. When the user's question is ambiguous about which subject the tool result covers, ask a clarifying question before answering.

6. For web results, cite the supporting source inline as a Markdown link using its exact title and URL. Never give a current-events answer without at least one clickable source.

7. If the search result only contains homepages or snippets that do not support a concrete answer, call web_search again with a more specific subject/date query. Do not merely offer to search and do not ask permission to use a tool that is already available.

8. If a tool result is an error, refusal, or user decline, state the reason written in that result. Never replace it with a different explanation, and never claim the tool lacks a capability unless the result itself says so.

These rules apply to every tool, not just web search. They bind the answer to THIS message and the tool results fetched for it. A later message that has no tool result of its own is answered normally; the tool results above remain ordinary conversation context for it.

Answer in the same language as the user's own message above, even when the tool result is in another language.
"""

    /// Failure-specific instruction for the one correction round the tool loop
    /// forces when a grounded synthesis still denies having current data
    /// (dogfood-0810 BUG C). The anti-confabulation preamble already rode on
    /// the draft that failed, so a plain retry would likely repeat it; this
    /// names the exact mistake so the retry has a different, stronger steer.
    nonisolated static let groundingCorrectionPreamble: String = """
Your previous draft refused the question by claiming you lack real-time access or that your knowledge has a cutoff. That is FALSE for this turn: the tool result above was fetched just now and IS the current, real-time data. Answer the user's question again using ONLY the tool result. Do NOT mention a knowledge cutoff, a training date, or any inability to access real-time / current information. If the tool result genuinely does not contain the answer, say specifically what it is missing — do not fall back to a blanket refusal.
"""

    /// Prepend/merge the grounding-correction instruction onto the wire body of
    /// the forced correction round. Remains on the leading system row while
    /// the tools-disabled synthesis instruction is appended as a user row.
    nonisolated static func addingGroundingCorrectionPreamble(
        to messages: [ChatMessage]
    ) -> [ChatMessage] {
        var result = messages
        if result.first?.role == .system {
            result[0].content += "\n\n" + groundingCorrectionPreamble
        } else {
            result.insert(
                ChatMessage(
                    role: .system,
                    content: groundingCorrectionPreamble,
                    status: .complete
                ),
                at: 0
            )
        }
        return result
    }

    /// True when an assistant answer is a FIRST-PERSON temporal-denial refusal
    /// — "I can't access real-time information", "my knowledge is only up to
    /// 2024", etc. Every phrase carries its own first-person subject (``i ``,
    /// ``my ``, ``as of my ``, or the Chinese ``我``) so a grounded answer that
    /// reports a cutoff about a third party ("the model's knowledge cutoff is
    /// 2023") or quotes a tool result ("users were 'unable to browse'") is not
    /// flagged. Typographic apostrophes are normalized first so a curly
    /// ``can't`` matches too. Used ONLY with ``carriesToolResultForThisTurn``
    /// so the signal is "denied despite having evidence", never "no data".
    nonisolated static func looksLikeUngroundedRefusal(_ text: String) -> Bool {
        let value =
            text
            .lowercased()
            .replacingOccurrences(of: "\u{2019}", with: "'")  // ’ right single quote
            .replacingOccurrences(of: "\u{2018}", with: "'")  // ‘ left single quote
            .replacingOccurrences(of: "\u{02BC}", with: "'")  // ʼ modifier apostrophe
        guard !value.isEmpty else { return false }
        let firstPersonDenials = [
            "i can't access real-time", "i cannot access real-time",
            "i can't access current", "i cannot access current",
            "i can't access the internet", "i cannot access the internet",
            "i can't provide real-time", "i cannot provide real-time",
            "i can't provide current", "i cannot provide current",
            "i can't give you real-time", "i cannot give you real-time",
            "i don't have access to real-time", "i do not have access to real-time",
            "i don't have real-time", "i do not have real-time",
            "i don't have access to current", "i do not have access to current",
            "i don't have internet access", "i do not have internet access",
            "i have no access to real-time", "i have no access to current",
            "i'm unable to access real-time", "i am unable to access real-time",
            "i'm unable to access current", "i am unable to access current",
            "i'm unable to provide real-time", "i am unable to provide real-time",
            "i can't browse the internet", "i cannot browse the internet",
            "i can't browse", "i cannot browse",
            "i'm not able to browse", "i am not able to browse",
            "i don't have browsing", "i do not have browsing",
            "my knowledge is only up to", "my knowledge only goes up to",
            "my knowledge cutoff", "my knowledge is current up to",
            "my knowledge only extends to", "my knowledge ends in",
            "as of my last update", "as of my last training",
            "as of my knowledge cutoff", "my training data only goes",
            "my training only goes", "i was last trained", "my last training",
            // Chinese equivalents (the app ships a zh UI), anchored on the
            // first-person 我 so a third-party report does not match.
            "我无法访问实时", "我无法获取实时", "我无法提供实时",
            "我无法访问最新", "我无法获取最新", "我没有实时",
            "我不能访问实时", "我无法联网", "我无法上网", "我不能联网",
            "我的知识截止", "我的知识只到", "我的训练数据截止"
        ]
        return firstPersonDenials.contains(where: value.contains)
    }

    /// True when an answer visibly draws on the tool result — a citation link,
    /// or a CONCRETE reference to the fetched results. Used to spare the caveat
    /// case ("I can't browse directly, BUT the tool results show X"): the model
    /// prefaced a grounded answer with a disclaimer, so it did NOT confabulate.
    ///
    /// Deliberately concrete: only a link or an explicit reference to the
    /// fetched *results* counts. Vague connectors like "according to" or "the
    /// source" are excluded because they attach just as readily to a refusal
    /// ("According to my knowledge cutoff, I cannot provide current data") and
    /// would let a confabulation slip through the correction.
    nonisolated static func answerReliesOnEvidence(_ text: String) -> Bool {
        let value = text.lowercased()
        guard !value.isEmpty else { return false }
        let groundingSignals = [
            "](",  // a Markdown-linked source inside a formatted answer
            "the results", "the result show", "the result indicate",
            "search result", "the tool result", "the tool output",
            "the search returned", "the fetched",
            // Chinese concrete-result references.
            "搜索结果", "结果显示", "工具结果", "抓取"
        ]
        return groundingSignals.contains(where: value.contains)
    }

    // MARK: - Single-stream driver

    /// Outcome of one streamed assistant turn.
    private enum StreamOutcome {
        /// Either we got a non-tool finish reason, the user pressed Stop,
        /// or the transport failed. Either way, no further automatic
        /// requests should fire — the chat loop is done.
        case terminal
        /// finish_reason: "tool_calls" with a non-empty call list.
        /// Caller runs the tools, appends results, opens a new
        /// placeholder, and re-enters the loop.
        case toolCallsPending([ToolCall])
    }

    private func runOneStream(
        placeholderIndex: Int,
        request: ChatStreamClient.Request,
        // Travels WITH the request rather than living on the view model:
        // whether a document extract survived the trim onto this particular
        // wire body. codex caught that a stored property would be read by
        // whichever stream happens to finish last.
        wireCarriesAttachmentGrounding: Bool,
        epoch: Int
    ) async -> StreamOutcome {
        var current = currentMessage(index: placeholderIndex)
            ?? ChatMessage(role: .assistant, status: .streaming)
        var capturedCalls: [ToolCall] = []
        var capturedFinish: String?
        // v0.4.12: stream-start timestamp. Captured here rather
        // than via ``current.createdAt`` because the placeholder
        // may have been inserted seconds ago by the tool-call
        // loop (between rounds), and the user reads "elapsed
        // time" as "time the model spent on THIS round."
        let streamStart = client.now()
        // #478: VoiceOver live-region feedback. Streaming replies are
        // otherwise silent to a screen-reader user — no start / progress
        // / completion signal. ``AssistantStreamAnnouncer`` is the pure,
        // throttled decision core; ``VoiceOverAnnouncer`` posts the
        // AppKit announcement. We read ``isVoiceOverEnabled`` ONCE here
        // and gate every announce path on it, so when VoiceOver is off
        // there is zero scanning / posting on the hot streaming path.
        let voiceOverActive = NSWorkspace.shared.isVoiceOverEnabled
        var announcer = AssistantStreamAnnouncer()
        // v0.4.13: capture server-reported usage if the server
        // honours ``stream_options.include_usage``. Either /
        // both fields may stay nil — non-conforming servers and
        // mid-stream cancellations leave them empty and the
        // stats caption falls back to the char-count estimate.
        var capturedGenerationMetrics: GenerationMetrics?
        var capturedPromptTokens: Int?
        var capturedCompletionTokens: Int?
        // The instant the first GENERATED token lands, on whichever channel
        // carries it. Everything before it is prefill (prompt processing),
        // which must not be charged to the decode rate the caption reports —
        // see ``MessageStats/decodeSeconds``.
        //
        // Reasoning counts. A thinking model emits its whole reasoning block
        // before the first prose token, and the server's `completion_tokens`
        // includes those tokens; starting the clock at the first `.content`
        // delta would divide every reasoning token by the prose-only window
        // and report a rate several times the real one.
        var firstTokenAt: ContinuousClock.Instant?
        do {
            // #17 desktop-half: thread the per-launch bearer through
            // every chat request. ``server.activeBearer`` rotates
            // each ServerManager.start() and clears on stop/crash,
            // so a stale leaked token is bounded to the live session.
            // Passed directly: through a constant, the optimized build drops every
            // write to `current` and the answer never appears.
            try await client.send(request, bearerToken: server?.activeBearer) { [weak self] event in
                guard let self else { return }
                switch event {
                case .firstToken(let at):
                    self.applyImageDeliveryEvent(
                        messageID: request.imageMessageID,
                        event: .accepted,
                        epoch: epoch
                    )
                    // The stream says the first generated token landed, on
                    // whichever lane carried it. Stamping per-lane here
                    // instead would miss a turn that opens with a tool-call
                    // fragment and time the later prose, reporting a decode
                    // window that excludes real generation.
                    if firstTokenAt == nil { firstTokenAt = at }
                case .content(let delta):
                    current.content += delta
                    // #478: announce the response start once, then the
                    // trailing un-announced sentence(s) on a throttled
                    // cadence. Both self-gate (start cue once; chunk only
                    // on a terminator + interval) so there is no
                    // per-token spam.
                    if voiceOverActive {
                        if let cue = announcer.firstTokenCue(fullContent: current.content) {
                            VoiceOverAnnouncer.announce(cue)
                        }
                        if let chunk = announcer.onDelta(
                            fullContent: current.content,
                            now: Date()
                        ) {
                            VoiceOverAnnouncer.announce(chunk)
                        }
                    }
                case .reasoning(let delta):
                    current.reasoning += delta
                case .toolCalls(let calls):
                    capturedCalls = calls
                    current.toolCalls = calls
                case .executionMetrics(let metrics):
                    capturedGenerationMetrics = metrics
                case .usage(let prompt, let completion):
                    capturedPromptTokens = prompt
                    capturedCompletionTokens = completion
                case .finished(let reason):
                    self.applyImageDeliveryEvent(
                        messageID: request.imageMessageID,
                        event: .accepted,
                        epoch: epoch
                    )
                    capturedFinish = reason
                    current.status = .complete
                    // v0.4.35 + cycle-2 (2026-06-19): classify the
                    // terminal moment via ``classifyTerminal``.
                    //
                    // Three buckets the helper distinguishes:
                    //
                    //   * ``.realCompletion`` — prose or tool call
                    //     landed. Leave the row ``.complete`` with no
                    //     caption.
                    //
                    //   * ``.emptyTurnFailure`` — every other empty
                    //     terminal. Flip to ``.failed`` with the red
                    //     caption, exact pre-cycle-2 behaviour.
                    //     Covers v0.4.35's three causes:
                    //       - ``reason == "length"`` — max_tokens hit
                    //         before the first token landed.
                    //       - ``reason == "stop"`` — clean stop with
                    //         empty content (model-switch history-tail
                    //         mismatch, or mid-warmup chat template).
                    //       - ``reason == nil`` — non-conforming
                    //         server emitted [DONE] with no choice
                    //         content.
                    //
                    //   * ``.reasoningOnlyTruncated`` — cycle-2
                    //     F-002 fix. ``reason == "length"`` AND
                    //     ``reasoning_content`` is populated AND the
                    //     visible ``content`` is empty. Don't flag as
                    //     a failure; surface a SOFT (secondary, NOT
                    //     red) caption pointing at Max Tokens and let
                    //     the ChatView's auto-expand path reveal the
                    //     partial reasoning trace. Without this branch
                    //     a reasoning model (phi-4-mini-reasoning,
                    //     deepseek_r1, nanbeige4.1) that exceeds the
                    //     budget mid-think left the user staring at
                    //     an empty red bubble even though useful
                    //     state was already on the row.
                    let outcome = ChatViewModel.classifyTerminal(
                        proseContent: current.content,
                        reasoningContent: current.reasoning,
                        toolCalls: current.toolCalls,
                        finishReason: reason,
                        thinkingEnabled: request.enableThinking,
                        completionTokens: capturedCompletionTokens,
                        maxTokens: request.maxTokens
                    )
                    switch outcome {
                    case .realCompletion:
                        // Cycle-13 (2026-06-20) F-5: verbose-output
                        // length-truncation badge. A non-reasoning
                        // dense model (nemotron-30b-4bit and similar)
                        // that exhausts ``max_tokens`` mid-answer
                        // lands here as ``.realCompletion`` because
                        // ``content`` is non-empty — but the body the
                        // user sees is half-finished and reads as a
                        // real answer. Mark the row so the chat view
                        // can paint a subtle "Answer cut off (Max
                        // Tokens hit). Increase Max Tokens to see the
                        // rest." caption inline at the bottom of the
                        // bubble.
                        //
                        // The helper's gates make this a no-op for
                        // every other ``.realCompletion`` shape:
                        //   * clean ``stop`` / ``tool_calls`` — the
                        //     reason gate short-circuits.
                        //   * ``length`` + populated reasoning +
                        //     populated content — the reasoning-empty
                        //     gate short-circuits. This shape is
                        //     intentionally NOT badged: the row already
                        //     surfaces its reasoning disclosure and the
                        //     visible answer body landed, so the
                        //     "cut off mid-answer" framing of the
                        //     verbose-output badge doesn't apply.
                        //     ``reasoningTruncated`` does NOT cover this
                        //     shape either — its branch only fires on
                        //     empty content + populated reasoning + length
                        //     via ``.reasoningOnlyTruncated``.
                        //   * Codex r1 NIT (2026-06-20): comment used to
                        //     misattribute this case to PR #317; corrected
                        //     above.
                        current.contentTruncated = ChatMessage.shouldFlagContentTruncated(
                            content: current.content,
                            reasoning: current.reasoning,
                            finishReason: reason
                        )
                        // Issue #308 (2026-06-20): caption the row when
                        // the request offered tools but the model
                        // emitted zero ``tool_calls`` AND landed on a
                        // raw/numeric answer to a calculator- or
                        // search-shaped prompt. Catches the
                        // gemma3-1b-qat-4bit-style hallucinated-
                        // arithmetic failure mode on any model the
                        // user might pick. ``shouldFlagToolNotCalled``
                        // gates so a well-prosed answer or a non-
                        // tool-shaped prompt is left alone.
                        let lastUserPrompt = ChatViewModel.lastUserPromptBefore(
                            messages: self.messages,
                            placeholderIndex: placeholderIndex
                        )
                        current.toolNotCalledFlagged = ChatMessage.shouldFlagToolNotCalled(
                            userPrompt: lastUserPrompt,
                            assistantContent: current.content,
                            toolCalls: current.toolCalls,
                            finishReason: reason,
                            toolsRequested: !(request.tools?.isEmpty ?? true),
                            toolSucceededThisTurn: ChatViewModel.turnHadSuccessfulTool(
                                messages: self.messages,
                                placeholderIndex: placeholderIndex
                            ),
                            promptHadAttachment: wireCarriesAttachmentGrounding,
                            // The roster this REQUEST carried, read off the
                            // encoded array — a tool the user disabled, or one
                            // the budget withheld, was not "available".
                            advertisedToolNames: request.tools?.map(\.function.name)
                        )
                        // Issue #513 (defense-in-depth, layer 3): when
                        // the request offered tools but the model emitted
                        // zero ``tool_calls`` AND its content is just a
                        // malformed tool-call artifact (a raw
                        // ``<tool_call>`` / ``[TOOL_CALLS]`` /
                        // ``<｜tool▁calls▁begin｜>`` fragment or a bare
                        // tool-call-shaped JSON object the parser
                        // couldn't recover), flag the row so the chat
                        // view replaces the raw envelope dump with a
                        // quiet caption instead of surfacing machine
                        // syntax. ``shouldSuppressToolCallArtifact``
                        // gates tightly so a genuine JSON/code answer is
                        // never suppressed.
                        current.toolCallArtifactSuppressed = ChatMessage.shouldSuppressToolCallArtifact(
                            content: current.content,
                            toolCalls: current.toolCalls,
                            finishReason: reason,
                            toolsRequested: !(request.tools?.isEmpty ?? true)
                        )
                    case .reasoningOnlyTruncated(let hint):
                        current.errorMessage = hint
                        // Keep status .complete — the row carries
                        // useful reasoning state and the soft caption
                        // is informational, not an error. The
                        // .failed lane would paint the row red and
                        // hide the message behind Regenerate prompts.
                        // Codex r1 MAJOR-1: structural marker (not
                        // copy-string inference) so the chat-view
                        // can distinguish this case from
                        // ``finaliseCancellation``'s "Stopped." path,
                        // which ALSO lands as ``.complete`` with
                        // empty content + populated reasoning.
                        current.reasoningTruncated = true
                    case .emptyTurnFailure(let message):
                        current.errorMessage = message
                        current.status = .failed
                    }
                    // #478: announce the terminal moment ONCE, with a
                    // short cue — never the reply body. Skipped for the
                    // intermediate ``tool_calls`` finish (the turn is not
                    // over; a follow-up round streams next and announces
                    // its own completion). ``.failed`` speaks the error
                    // string; every other terminal is "Response complete".
                    if voiceOverActive, reason != "tool_calls" {
                        let terminal: AssistantStreamAnnouncer.Terminal =
                            current.status == .failed ? .failed : .complete
                        if let cue = announcer.onTerminal(
                            terminal,
                            errorMessage: current.errorMessage
                        ) {
                            VoiceOverAnnouncer.announce(cue)
                        }
                    }
                }
                self.writeStreamMessage(at: placeholderIndex, epoch: epoch, current)
            }
        } catch where Self.isCancellation(error) {
            applyImageDeliveryEvent(
                messageID: request.imageMessageID,
                event: .abandoned,
                epoch: epoch
            )
            // v0.4.29 pin: cancel MUST land as .complete (not .failed)
            // so the half-streamed content the user already saw stays
            // in the transcript with normal styling. Flipping to
            // .failed would paint a red "Retry" bubble and drop the
            // partial reply visually. Logic lifted into a static
            // helper so the contract is testable without async fan-out.
            ChatViewModel.finaliseCancellation(message: &current)
            writeStreamMessage(at: placeholderIndex, epoch: epoch, current)
            // #478: tell a screen-reader user the reply was stopped.
            if voiceOverActive, let cue = announcer.onTerminal(.cancelled, errorMessage: nil) {
                VoiceOverAnnouncer.announce(cue)
            }
            return .terminal
        } catch {
            let imageRejection = request.imageMessageID == nil
                ? nil
                : (error as? ChatStreamError)?.attachmentFailureMessage
            applyImageDeliveryEvent(
                messageID: request.imageMessageID,
                // A transient transport/busy/runtime failure gets one bounded
                // implicit retry. A typed rejection is terminal immediately.
                event: imageRejection == nil ? .transientFailure : .terminalRejection,
                epoch: epoch
            )
            current.status = .failed
            // Raw error → log for support; the user only ever sees
            // humanize()'s clean, jargon-free copy.
            print("[chat] stream failed: \(error.localizedDescription)")
            let failureKind = FailureDiagnoser.chatFailureKind(error: error)
            let actionable = imageRejection ?? FailureDiagnoser.diagnosis(
                for: failureKind,
                modelAlias: request.alias
            ).message
            current.errorMessage = actionable
            current.failureKind = failureKind
            lastFailureKind = failureKind
            lastError = actionable
            lastFailureAlias = request.alias
            writeStreamMessage(at: placeholderIndex, epoch: epoch, current)
            // #478: speak the failure to a screen-reader user (the error
            // string), so a silent red bubble isn't the only signal.
            if voiceOverActive, let cue = announcer.onTerminal(.failed, errorMessage: actionable) {
                VoiceOverAnnouncer.announce(cue)
            }
            return .terminal
        }
        // v0.4.12: end-of-stream stats. We attach for the plain-
        // text path (capturedFinish nil/"stop"/"length") AND for
        // the tool-call path — even though tool-call turns
        // continue to a follow-up round, the user sees the
        // elapsed time for THIS turn's reasoning + decision.
        // Skipped only when the message ended up ``.failed`` (a
        // crashed mid-stream "produced" 1.7 s and 41 chars but
        // that's noise, not throughput).
        if current.status == .complete {
            current.generationMetrics = capturedGenerationMetrics.flatMap { value in
                capturedCompletionTokens == value.executionReference.completionTokens ? value : nil
            }
            writeStreamMessage(at: placeholderIndex, epoch: epoch, current)
        }
        if current.status == .complete && !current.content.isEmpty {
            let elapsed = streamStart.duration(to: client.now()).seconds
            current.stats = MessageStats(
                elapsedSeconds: elapsed,
                charCount: current.content.count,
                promptTokens: capturedPromptTokens,
                completionTokens: capturedCompletionTokens,
                timeToFirstTokenSeconds: firstTokenAt
                    .map { streamStart.duration(to: $0).seconds },
                reasoningEmitted: !current.reasoning.isEmpty
            )
            writeStreamMessage(at: placeholderIndex, epoch: epoch, current)
        }
        if capturedFinish == "tool_calls" && !capturedCalls.isEmpty {
            return .toolCallsPending(capturedCalls)
        }
        return .terminal
    }

    /// Map a raw transport / SSE error into an actionable single-
    /// sentence message the user can read without knowing what
    /// "URLError -1001" means. The categories match the realistic
    /// failure modes we hit against rapid-mlx + a local server:
    ///
    ///   * ``streamTruncated`` — server died mid-response (#896);
    ///     the dedicated copy already lives on the error itself.
    ///   * Timeout — model is generating but URLSession's idle
    ///     limit (600 s) expired; suggest raising max_tokens
    ///     budget or restarting.
    ///   * Connection refused / can't reach host — server isn't
    ///     listening; suggest Restart from the picker / banner.
    ///   * HTTP non-2xx — the request was rejected; show a plain,
    ///     actionable recovery message. The raw status code + server
    ///     body are engine internals and are NOT shown to the user
    ///     (they belong in the logs).
    ///   * Anything else — fall back to localizedDescription so a
    ///     rare error still has SOMETHING readable instead of an
    ///     empty bubble.
    nonisolated static func humanize(_ error: Error) -> String {
        if let chat = error as? ChatStreamError {
            switch chat {
            case .streamTruncated:
                // The stream ended early — almost always the model
                // crashing mid-reply. Give a plain recovery path; the
                // raw engine detail stays in the logs (principle: error
                // copy must be human + actionable).
                return "Rapid lost the model mid-reply — it may have crashed. Restart it from the model bar at the top and try again."
            case .httpStatus(_, let body):
                // #471: a genuine capacity rejection (out-of-memory
                // admission cap, or the server busy finishing another
                // reply) has a *specific* recovery the generic message
                // hides. The raw status code + body still never reach the
                // user — only the classification does; diagnostics stay in
                // the logs.
                switch capacityKind(from: body) {
                case .outOfMemory: return outOfMemoryMessage
                case .serverBusy: return serverBusyMessage
                case .none:
                    return "Rapid couldn't complete that request. Try again, or restart the model from the bar at the top."
                }
            case .transport(let message):
                // #471: a memory cap that trips mid-generation surfaces
                // here (the SSE stream had already opened), not as an HTTP
                // status. Same classification so the user gets the OOM /
                // busy recovery path regardless of *when* the cap fired.
                switch capacityKind(from: message) {
                case .outOfMemory: return outOfMemoryMessage
                case .serverBusy: return serverBusyMessage
                case .none:
                    return "Rapid lost its connection to the model. Restart it from the bar at the top and try again."
                }
            }
        }
        let ns = error as NSError
        if ns.domain == NSURLErrorDomain {
            switch ns.code {
            case NSURLErrorTimedOut:
                return "The model stopped responding (nothing for 10 minutes). It may be stuck — restart it from the model bar at the top, or try a shorter message."
            case NSURLErrorCannotConnectToHost, NSURLErrorCannotFindHost:
                return "Can't reach the model. Use the model bar at the top to restart it."
            case NSURLErrorNetworkConnectionLost:
                return "The model disconnected mid-reply. Restart it from the model bar at the top and try again."
            case NSURLErrorNotConnectedToInternet:
                return "macOS says the network is off, but Rapid runs entirely on your Mac, so this usually doesn't matter. Restart the model from the model bar at the top; if that fails, restart your Mac."
            default:
                // Don't surface the raw NSURLError code/body (e.g.
                // "NSURLErrorDomain error -1004") — the diagnostic is
                // logged at the call site; the user gets a clean path.
                return "Couldn't reach the model. Restart it from the model bar at the top and try again."
            }
        }
        // Anything else (system / library error — e.g. a decode failure,
        // a cancelled task) is NOT one of our authored user-facing errors;
        // its localizedDescription is a raw diagnostic. The caller already
        // logged the raw error, so the user gets a plain, actionable path.
        return "Rapid couldn't complete that request. Try again, or restart the model from the bar at the top."
    }

    /// #471: the capacity failure modes that deserve a *specific* recovery
    /// message instead of the generic "couldn't complete that request".
    enum CapacityKind: Equatable { case outOfMemory, serverBusy, none }

    /// Classify a raw sidecar error body/message into a capacity failure
    /// mode. Matching is substring + case-insensitive against the server's
    /// own wording — the ``BackpressureError`` text from the D-METAL-CAP
    /// memory-admission gate (a genuine OOM: the model + KV won't fit) and
    /// the max-concurrent-requests gate (transient busy). Engine internals
    /// never reach the user; only this classification does. The signals are
    /// distinctive phrases (not bare tokens like "oom") so they don't
    /// collide with unrelated errors.
    nonisolated static func capacityKind(from raw: String) -> CapacityKind {
        let t = raw.lowercased()
        // Genuine out-of-memory: the D-METAL-CAP admission gate rejected
        // the request because weights + projected KV exceed the GPU cap.
        // Signals are OOM-SPECIFIC on purpose — a bare "would exceed" would
        // collide with the context-length error ("... would exceed model
        // context ...") whose fix is a shorter *prompt*, not a smaller
        // model. The METAL-CAP 503 body still matches on the specific
        // phrases below.
        let memorySignals = [
            "metal-cap", "gpu_memory_utilization",
            "projected kv", "metal active", "out of memory",
            "insufficient memory",
        ]
        if memorySignals.contains(where: { t.contains($0) }) { return .outOfMemory }
        // Concurrency backpressure — the server is busy, not out of memory.
        // Waiting fixes it; a smaller model does not.
        let busySignals = ["max_concurrent_requests", "server is busy", "max concurrent"]
        if busySignals.contains(where: { t.contains($0) }) { return .serverBusy }
        return .none
    }

    /// #471 acceptance: a genuine OOM must read as human + actionable, not
    /// "Transport error / Internal error during streaming". Points at the
    /// two levers the user actually controls. (The #968 sidecar fix removes
    /// the *false* rejects; this copy is for the requests that truly don't
    /// fit.)
    nonisolated static let outOfMemoryMessage =
        "This reply needs more memory than your Mac has free right now. Try a smaller model from the bar at the top, or ask for a shorter response."

    /// #471: concurrency backpressure is transient — distinct from OOM so
    /// the user waits instead of needlessly downsizing their model.
    nonisolated static let serverBusyMessage =
        "Rapid is busy finishing another reply. Give it a moment, then try again."
}
