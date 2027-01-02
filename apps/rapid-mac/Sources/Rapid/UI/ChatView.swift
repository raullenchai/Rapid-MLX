import AppKit
import MarkdownUI
import SwiftUI
import UniformTypeIdentifiers

/// Sanitizes untrusted transcript text for UI and clipboard surfaces
/// without mutating the stored chat history or wire payload.
///
/// ## Delta-safety contract (#296)
///
/// ``sanitize`` is a pure per-scalar filter — each unicode scalar maps
/// to either itself, ``lineFeed``, or nothing, with no context-sensitive
/// operations (no ``precomposedStringWithCanonicalMapping``, no
/// whitespace-run normalisation, no ZWJ-sequence handling). That makes
/// the function **delta-safe**:
///
///   ``sanitize(a + b) == sanitize(a) + sanitize(b)``
///
/// for every pair of strings. The streaming UI exploits this via
/// ``Memo`` to skip O(buffer) work on every coalescer flush — a 20K-char
/// buffer pays only the delta-sanitise cost, not the full re-sanitise.
enum ChatTextSanitizer {
    private static let lineFeed = UnicodeScalar(0x0A)!

    static func sanitizeForDisplay(_ raw: String) -> String {
        sanitize(raw)
    }

    static func sanitizeForPasteboard(_ raw: String) -> String {
        sanitize(raw)
    }

    /// Delta-aware memoiser for the streaming chat surface (#296).
    ///
    /// The streaming display buffer grows monotonically — each new
    /// coalescer flush appends a small suffix to the previous buffer.
    /// Naive ``sanitizeForDisplay`` ran the whole buffer through the
    /// per-scalar filter on every flush: 62 µs @ 500 chars, 903 µs @
    /// 8K chars, 2.3 ms @ 20K chars. At 60 flushes/sec on a 2K-token
    /// reply that's ~54 ms/sec of pure CPU re-sanitising the same
    /// prefix.
    ///
    /// ``Memo`` caches the last sanitised prefix + its source-byte
    /// count. On the common growing-buffer path we sanitise only the
    /// suffix delta and append.
    ///
    /// ## Caller contract: monotone extension
    ///
    /// The memo is fast because it **trusts** that consecutive calls
    /// see strings that monotonically extend (or shrink to ≤ 0 bytes,
    /// or replace entirely with a new prefix). Verifying the prefix
    /// on every call would require O(buffer) byte compares — exactly
    /// what we're trying to avoid.
    ///
    /// Defence-in-depth: the memo detects shrunken buffers
    /// (``raw.utf8.count < lastRawUtf8Count``) and falls back to a
    /// full re-sanitise. A NEW prefix of the SAME length OR a
    /// LONGER buffer whose first ``lastRawUtf8Count`` bytes differ
    /// from the previous call is **caller error** — the View must
    /// call ``reset()`` on every non-monotonic transition (different
    /// message id, regenerate-from-here, edit-and-resend).
    ///
    /// In the production SwiftUI usage (``MessageRow`` ``@State``),
    /// SwiftUI rebuilds the row on every ``ChatMessage.id`` change,
    /// which gives us a fresh ``Memo`` automatically — so the caller-
    /// error path is unreachable from production code today.
    ///
    /// Thread model: not synchronised. Designed for SwiftUI ``@State``
    /// where the owning view is main-actor-bound; the memo lives
    /// alongside one ``ChatMessage`` and is read+written from the
    /// same actor.
    ///
    /// Correctness rests on the ``sanitize(a + b) == sanitize(a) +
    /// sanitize(b)`` invariant in the type-level docstring above. If
    /// ``sanitize`` is ever changed to use context-sensitive
    /// operations (Unicode normalisation, ZWJ handling, etc.) the
    /// delta-safety claim breaks AND the ``ChatTextSanitizerTests``
    /// memo-equivalence suite below must also be updated.
    @MainActor
    final class Memo {
        /// UTF-8 byte count of the last raw input we sanitised. We
        /// key on byte count (not character count) so the prefix
        /// check is cheap — ``String.utf8.count`` is O(1) under
        /// COW; ``String.count`` is O(n).
        private var lastRawUtf8Count: Int = 0
        /// Cached sanitised output for the prefix of length
        /// ``lastRawUtf8Count`` in UTF-8 bytes of the raw stream.
        private var lastSanitisedPrefix: String = ""

        /// Reset the memo. Call when the streaming source switches
        /// (different message id, regenerate, edit-and-resend) so
        /// the next ``sanitised`` call runs a full pass against the
        /// fresh source. In production SwiftUI usage SwiftUI's
        /// row-rebuild on identity change makes this implicit — the
        /// API is exposed for tests and for any future caller that
        /// pools memos across message identities.
        func reset() {
            lastRawUtf8Count = 0
            lastSanitisedPrefix = ""
        }

        /// Returns ``sanitize(raw)`` using the cached sanitised
        /// prefix when the new raw input monotonically extends the
        /// previous one. **Trusts** that the unchanged prefix bytes
        /// equal what we cached — see the type-level "caller
        /// contract" note. Falls back to a full sanitise when the
        /// new buffer is shorter than the cached prefix.
        func sanitised(_ raw: String) -> String {
            let newCount = raw.utf8.count
            if newCount == lastRawUtf8Count {
                // No change — return cached value, no per-scalar work.
                return lastSanitisedPrefix
            }
            if newCount > lastRawUtf8Count && lastRawUtf8Count > 0 {
                // Hot path: sanitise only the new suffix. We slice
                // the suffix off the raw String via UTF-8 view so
                // we avoid the Array<UInt8> copy the previous draft
                // took. ``String(Substring.UTF8View)`` is failable
                // (sub-UTF-8-boundary slices) — production callers
                // only ever extend at scalar boundaries, but we
                // fall through to the cold path on a nil decode
                // anyway, so the failure mode is a slightly slower
                // sanitise, never wrong output.
                let utf8 = raw.utf8
                let suffixStart = utf8.index(utf8.startIndex, offsetBy: lastRawUtf8Count)
                if let suffix = String(utf8[suffixStart...]) {
                    let sanitisedSuffix = ChatTextSanitizer.sanitize(suffix)
                    let combined = lastSanitisedPrefix + sanitisedSuffix
                    lastRawUtf8Count = newCount
                    lastSanitisedPrefix = combined
                    return combined
                }
                // Fall through to the cold path — the suffix slice
                // straddles a multi-byte UTF-8 scalar boundary.
                // Shouldn't happen during normal streaming (the
                // model emits whole scalars per chunk) but rather
                // be safe than emit U+FFFD replacement noise.
            }
            // Cold path: first call OR raw shrunk OR explicit reset.
            let combined = ChatTextSanitizer.sanitize(raw)
            lastRawUtf8Count = newCount
            lastSanitisedPrefix = combined
            return combined
        }
    }

    fileprivate static func sanitize(_ raw: String) -> String {
        let scalars = raw.unicodeScalars.compactMap(sanitizedScalar)
        return String(String.UnicodeScalarView(scalars))
    }

    private static func sanitizedScalar(_ scalar: UnicodeScalar) -> UnicodeScalar? {
        switch scalar.value {
        case 0x09, 0x0A:
            return scalar
        case 0x0D:
            return lineFeed
        case 0x00...0x08, 0x0B...0x1F, 0x7F...0x9F:
            return nil
        case 0x061C, 0x200E, 0x200F, 0x202A...0x202E, 0x2066...0x2069:
            return nil
        default:
            return scalar
        }
    }
}

@MainActor
private func copySanitizedToPasteboard(_ raw: String) {
    NSPasteboard.general.clearContents()
    NSPasteboard.general.setString(ChatTextSanitizer.sanitizeForPasteboard(raw), forType: .string)
}

/// Transient guidance created by a rejected photo attempt.
///
/// The availability snapshot prevents a message about an old serving lane
/// from surviving a same-alias restart onto a different lane. Alias and
/// conversation changes still dismiss explicitly because they are navigation
/// even when the two contexts happen to expose identical capabilities.
struct PhotoCapabilityNotice: Equatable {
    struct Availability: Equatable {
        let supportsImageInput: Bool
        let unavailableMessage: String?
    }

    static let imageModelAlias = "qwen3.5-4b-4bit"
    static let imageModelHint = String(localized: "This model cannot read images. Switch to Qwen 3.5 4B to add photos (download if needed).")

    /// Matches `vision_min_memory_gb` for this alias in the engine catalog;
    /// below it the engine serves the model text-only.
    static let imageModelMinimumRAMGB: Double = 32

    static var imageModelFitsThisMac: Bool {
        MacHardware.detect().physicalRAMGB >= imageModelMinimumRAMGB
    }

    /// Hints that only say "this model has no vision". Runtime-specific
    /// remedies (speculative decoding, memory, runtime) are never replaced.
    static let textOnlyModelHints: Set<String> = Set(
        [ImageInputAvailability.PhotoHint.legacyModel, .textCheckpoint, .genericTextLane]
            .map { $0.localized(in: .main) }
    )

    mutating func rejectImageInput(
        availability: Availability,
        alias: String,
        imageModelFits: Bool = imageModelFitsThisMac
    ) {
        guard !availability.supportsImageInput else { return }
        let textOnlyModel = availability.unavailableMessage.map(Self.textOnlyModelHints.contains) ?? true
        let hint = alias != Self.imageModelAlias && imageModelFits && textOnlyModel
            ? Self.imageModelHint
            : availability.unavailableMessage
                ?? ImageInputAvailability.PhotoHint.legacyModel.localized(in: .main)
        present(hint, availability: availability)
    }

    var offersImageModelSwitch: Bool { message == Self.imageModelHint }

    private(set) var message: String?
    private var presentedAvailability: Availability?

    mutating func present(_ message: String, availability: Availability) {
        self.message = message
        presentedAvailability = availability
    }

    mutating func reconcile(with availability: Availability) {
        guard let presentedAvailability,
              presentedAvailability != availability else { return }
        dismiss()
    }

    mutating func dismiss() {
        message = nil
        presentedAvailability = nil
    }
}

/// Main chat surface. ChatGPT Desktop's layout: messages scroll the
/// top region, the compose bar is pinned at the bottom. Streaming
/// responses pin the scroll to the trailing edge so the user sees
/// tokens land in real time.
///
/// The minimal menu-bar app keeps a single ephemeral conversation
/// (``ChatViewModel.messages``) — no sidebar, history, presets, tools,
/// or attachments.
struct ChatView: View {
    @Bindable var viewModel: ChatViewModel
    /// Incremental documents for assistant messages created in this view.
    /// A completed row keeps its document so finishing never swaps renderers.
    @State private var streamingMarkdown = StreamingMarkdownStore()
    /// Messages that started on the incremental renderer keep using it after
    /// completion. The set changes once per response, not once per token.
    @State private var incrementalAssistantIDs: Set<UUID> = []
    @State private var artifactPanel = ArtifactPanelModel()
    @Bindable var server: ServerManager
    @Binding var alias: String
    /// Aliases authoritatively owned by a non-chat surface. The set may grow
    /// after this view mounts as media catalogs finish loading, so the picker
    /// uses it both to reject ready-state races and to normalize a stale
    /// selection when classification arrives late.
    var knownNonChatAliases: Set<String> = []
    /// The single readiness value for this window, resolved once by
    /// ``ContentView`` and shared with the Launch page. Both the chat
    /// hero and the composer read their copy off this, so they cannot
    /// describe the same lifecycle differently.
    var readiness: ModelReadiness
    /// First-run setup will start the model itself once its download lands.
    var startsAfterDownload: Bool = false
    /// The progress snapshot ``ContentView`` resolved for the same selected
    /// alias as ``readiness``. Supplies the byte counts and the stable ETA the
    /// composer's load status shows; never consulted outside a working state.
    var loadProgress: ModelReadiness.ProgressSnapshot? = nil
    /// Catalog-backed capability shared with launch and request encoding.
    var supportsImageInput: Bool = false
    /// Runtime-backed explanation shown for every attach path when photos are
    /// unavailable. Kept alongside the Boolean so mouse, keyboard, paste,
    /// drag/drop, and VoiceOver all present the same contract.
    var imageInputUnavailableMessage: String? = nil
    /// Explicit picker gesture signal used by launch auto-start arbitration.
    /// Catalog-driven default selection intentionally does not call this.
    var onUserModelSelection: (String) -> Void = { _ in }
    /// Perform the readiness banner's next-step action (start, download
    /// & start, retry). Owned by ``ContentView`` because starting a model
    /// is a window-level concern, not a chat-surface one.
    var onReadinessAction: (ModelReadiness.Action) -> Void = { _ in }
    /// Opens the existing Launch page with agent setup and the live server key.
    var onOpenAgentSetup: () -> Void = {}
    /// Monotonic counter the parent bumps when something outside this view
    /// wants the composer to take keyboard focus — today, the onboarding
    /// completion transaction dropping the user into their first chat.
    ///
    /// A counter rather than a Bool so a second request is distinguishable
    /// from the first and nothing has to be reset afterwards. Zero is the
    /// "never asked" value; ``ComposeTextEditor`` ignores it, so a plain
    /// mount does not steal focus from whatever the user was doing.
    var composerFocusRequest: Int = 0
    /// Test seam for the composer-adjacent resident unload action. Production
    /// leaves this nil and uses ``ServerManager``'s guarded whole-pool unload.
    var onUnloadResidentModels: (() async -> Void)? = nil
    /// Where attached documents' full text is kept. A temporary chat swaps in
    /// a window-private cache so extracts never reach the shared one.
    var documentCache: DocumentContentCache = .shared
    /// Hidden in temporary chats, which never apply conversation instructions.
    var allowsConversationInstructions = true
    /// Swaps the hero copy for the temporary-chat explanation.
    var isTemporary = false
    /// Conversations whose attachment drafts must survive although this view
    /// is showing another chat (the normal chat while temporary mode is on).
    var retainedDraftOwners: Set<UUID> = []

    /// Backing state for the composer's inline model picker (Ollama-style).
    /// The picker lives in the compose box now, not a top control bar.
    @Environment(DownloadManager.self) private var downloads
    @Environment(QuickstartCoordinator.self) private var quickstart
    @Environment(BrowseApprovalStore.self) private var browseApproval: BrowseApprovalStore?
    @Environment(MCPToolApprovalStore.self) private var mcpApproval: MCPToolApprovalStore?
    @Environment(\.controlActiveState) private var controlActiveState
    /// Present only when cloud answers are switched on.
    @Environment(CloudAccountModel.self) private var cloud: CloudAccountModel?

    private var draft: String { viewModel.composerDraft }
    private var draftBinding: Binding<String> {
        let conversationID = viewModel.activeConversationID
        return Binding(get: { viewModel.composerDraft }, set: {
            // Ignore a final callback from the editor being removed on switch.
            guard viewModel.activeConversationID == conversationID else { return }
            viewModel.composerDraft = $0
        })
    }
    @State private var attachmentDrafts = ChatAttachmentDraftStore()
    /// A rejected photo is a capability explanation, not an attachment
    /// failure. Keep it outside the conversation-keyed attachment draft so it
    /// can use an informational treatment and disappear as soon as the user
    /// continues with text, another conversation, or another model.
    @State private var photoCapabilityNotice = PhotoCapabilityNotice()
    /// Speaking into the draft. The button is absent in a build without the engine.
    @State var voice = VoiceInputSession.live()
    /// Reading a reply aloud.
    @State private var speaker = ReplySpeaker()
    /// Taking turns by voice, on top of the two above.
    @State private var talk = VoiceConversation()
    @State private var isAttachmentDropTarget = false
    @State private var composeFocusToken: Int = 0
    /// Incremented every time the user tries to send while gated. Drives
    /// the banner's brief emphasis so a blocked Return is never silent.
    @State private var blockedSendAttempts: Int = 0
    /// True for the moment after a blocked send while the composer's load
    /// status is showing — the decision-state banner owns its own flash.
    @State private var loadStatusAttention = false
    @State private var showsAttachmentMenu = false
    @State private var showsConversationInstructions = false
    /// Keeps the new composer action visibly busy during the fresh residency
    /// check, before ``ServerManager`` enters its own operating state.
    @State private var isUnloadingResidentModels = false
    @State private var residentUnloadNotice: String?
    /// Refreshed from the active conversation every time the popover opens.
    /// SwiftUI may otherwise reuse the popover's old local `@State` when the
    /// same conversation closes and reopens it.
    @State private var conversationInstructionsDraft = ""

    private let contentMaxWidth: CGFloat = RapidTheme.Layout.contentMaxWidth
    /// A live user gesture must reach the actual trailing edge before
    /// stream following resumes. The AppKit probe then owns following
    /// through every subsequent SwiftUI layout pass.
    private let bottomResumeSlack: CGFloat = 2

    /// Updated directly from the hosting NSScrollView. A SwiftUI geometry
    /// preference arrives after the scroll event, which leaves a window
    /// where the next streamed token can still yank the reader downward.
    @State private var isPinnedToBottom = true
    /// Measured from the live assistant row itself. Whole-document growth is
    /// not a safe proxy in a multi-turn transcript because older Markdown can
    /// finish layout after the next request starts.
    /// Held in a reference that only ``LiveTranscriptDriver`` observes, so a
    /// new line of text does not re-evaluate this whole view.
    @State private var liveAnswer = LiveAnswerMetrics()
    /// Which messages have rows; a long conversation opens on its latest ones.
    @State private var transcriptWindow = TranscriptWindow()
    @State private var transcriptRowMarks = TranscriptRowMarks()
    /// Incremented to ask the probe for an explicit scroll — see
    /// ``TranscriptScrollPositionProbe/scrollToBottomRequest``.
    @State private var scrollToBottomRequest = 0

    private var messages: [ChatMessage] { viewModel.messages }
    private var attachmentDraft: ChatAttachmentDraft {
        get { attachmentDrafts[viewModel.activeConversationID] }
        nonmutating set { attachmentDrafts[viewModel.activeConversationID] = newValue }
    }
    private var photoAvailability: PhotoCapabilityNotice.Availability {
        PhotoCapabilityNotice.Availability(
            supportsImageInput: supportsImageInput,
            unavailableMessage: imageInputUnavailableMessage
        )
    }

    /// Startup failures and app-added grounding sources can change content
    /// after `streamingBody` disappears. Observe only the retained live row so
    /// token updates do not compare every completed message in the transcript.
    private var retainedSettledAssistantBody: ChatViewModel.StreamingBody? {
        guard let id = streamingMarkdown.documentMessageID,
              incrementalAssistantIDs.contains(id),
              let message = messages.first(where: { $0.id == id }),
              message.role == .assistant,
              message.status != .streaming else {
            return nil
        }
        return .init(id: message.id, text: message.content)
    }

    @State private var nextStepHint = ChatNextStepHint.shared

    private var nextStepRow: some View {
        HStack(spacing: RapidTheme.Space.sm) {
            Image(systemName: "terminal")
                .foregroundStyle(.secondary)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text("Use this model in your coding agent").fontWeight(.medium)
                Text("Claude Code, OpenCode and other tools can run on it, on this Mac.")
                    .foregroundStyle(.secondary)
            }
            Spacer()
            Button("Set up") {
                nextStepHint.dismiss()
                onOpenAgentSetup()
            }
            .controlSize(.small)
            .accessibilityIdentifier("Chat.NextStep.OpenLaunch")
            QuietIconButton(symbol: "xmark", label: String(localized: "Dismiss connection hint")) {
                nextStepHint.dismiss()
            }
            .accessibilityIdentifier("Chat.NextStep.Dismiss")
        }
        .font(RapidFont.caption)
        .padding(.horizontal, RapidTheme.Space.md)
        .padding(.vertical, RapidTheme.Space.sm)
        .background(RapidTheme.surfaceRaised)
        .overlay(alignment: .top) { Divider() }
    }

    var body: some View {
        VStack(spacing: 0) {
            if viewModel.isCloudChat { CloudChatHeader() }
            transcript
            if nextStepHint.isVisible { nextStepRow }
            Divider()
            composeBar
        }
        .artifactPanel(
            model: artifactPanel, messages: messages,
            onRepair: viewModel.isStreaming ? nil : { sendSuggestion($0) }
        )
        .background(RapidTheme.surfaceCanvas)
        .onChange(of: viewModel.successfulReplyCount, initial: true) { _, count in
            if count > 0 { nextStepHint.replySucceeded(containsCode: viewModel.lastSuccessfulReplyHasCode) }
        }
        .onChange(of: viewModel.isStreaming) { _, streaming in
            if streaming { nextStepHint.nextTurnStarted() }
        }
        // Drop a stale error banner once the server is provably ready.
        .onChange(of: server.state) { _, newState in
            if case .ready = newState { viewModel.clearStaleErrorBanner() }
        }
        .onChange(of: readiness, initial: true) { _, _ in resolveStartAndSend() }
        // Phase changes only — never a percentage tick. See
        // ``ComposerLoadStatus/announcement(from:to:)``.
        .onChange(of: ComposerLoadStatus.AnnouncementState(
            readiness: readiness, downloadStatus: downloads.job(for: alias)?.status
        )) { old, new in
            if let text = ComposerLoadStatus.announcement(from: old, to: new) {
                VoiceOverAnnouncer.announce(text)
            }
        }
        .onChange(of: viewModel.startAndSendIntent) { _, _ in resolveStartAndSend() }
        .onChange(of: cloud?.account != nil, initial: true) { _, connected in
            if connected { viewModel.answerAfterSignIn() }
        }
        .onChange(of: viewModel.isStreaming) { _, _ in resolveStartAndSend() }
        .onChange(of: downloads.job(for: alias)?.status) { _, _ in resolveStartAndSend() }
        .onChange(of: attachmentDraft.isImportingFiles) { _, _ in resolveStartAndSend() }
        .onDisappear {
            // Normal startup keeps ChatView mounted: idle/starting/ready all map to .chat.
            viewModel.startAndSendIntent.composerDisappeared(
                hasAttachments: attachmentDraft.hasAttachments || attachmentDraft.isImportingFiles
            )
        }
        // Forward an external focus request onto the composer's own token.
        // Routed through the existing token rather than a second mechanism
        // so every focus request in this view — Send, Cmd+L, onboarding
        // completion — reaches the editor by the same path.
        .onChange(of: composerFocusRequest) { _, request in
            guard request != 0 else { return }
            composeFocusToken &+= 1
        }
        .onChange(of: viewModel.conversations.map(\.id)) { _, _ in pruneAttachmentDrafts() }
        .onChange(of: viewModel.activeConversationID) { _, _ in
            // The conversation-keyed editor is replaced, so carry forward
            // focus only from the composer in this window.
            if controlActiveState == .key,
               let editor = NSApp.keyWindow?.firstResponder as? AutosizingTextView,
               editor.accessibilityIdentifier() == AutosizingTextView.composeAccessibilityIdentifier {
                composeFocusToken &+= 1
            }
            pruneAttachmentDrafts()
            photoCapabilityNotice.dismiss()
        }
        .onChange(of: alias) { _, _ in
            viewModel.startAndSendIntent = StartAndSendIntent()
            photoCapabilityNotice.dismiss()
        }
        .onChange(of: photoAvailability) { _, availability in
            photoCapabilityNotice.reconcile(with: availability)
        }
        .onChange(of: draft) { _, _ in photoCapabilityNotice.dismiss() }
        .modifier(VoiceInputLifecycle(
            session: voice, draft: draft, conversationID: viewModel.activeConversationID
        ))
        .modifier(ReplySpeakerLifecycle(
            speaker: speaker,
            isReplyShown: speaker.messageID.map { id in viewModel.messages.contains { $0.id == id } } ?? true,
            isListening: voice.isActive
        ))
        .modifier(VoiceConversationLifecycle(
            conversationID: viewModel.activeConversationID, alias: alias,
            canSend: readiness.sendAllowed, end: endVoiceConversation
        ))
    }

    // MARK: - Transcript

    @ViewBuilder
    private var transcript: some View {
        if messages.isEmpty {
            // v1.0: the empty state is centred in the transcript region
            // instead of living inside the scroll flow behind a 96pt top
            // pad. In the scroll flow it sat high and left the bottom
            // two-thirds of the window blank, which is what made an
            // otherwise-fine screen read as an unfinished poster.
            emptyState
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            ScrollView {
                transcriptRows
                    .onChange(of: retainedSettledAssistantBody) { _, body in
                        guard let body else { return }
                        streamingMarkdown.synchronizeCompleted(
                            id: body.id,
                            text: body.text
                        )
                    }
                    .onChange(of: messages.map(\.id), initial: true) { _, ids in
                        transcriptWindow.anchor(in: messages)
                        let visibleIDs = Set(ids)
                        incrementalAssistantIDs.formIntersection(visibleIDs)
                        if let owner = streamingMarkdown.documentMessageID,
                           !visibleIDs.contains(owner) {
                            streamingMarkdown.reset()
                        }
                    }
                    .background(
                        LiveTranscriptDriver(
                            viewModel: viewModel,
                            streamingMarkdown: streamingMarkdown,
                            liveAnswer: liveAnswer,
                            isPinnedToBottom: $isPinnedToBottom,
                            bottomResumeSlack: bottomResumeSlack,
                            scrollToBottomRequest: scrollToBottomRequest,
                            earlierRows: earlierRows,
                            incrementalAssistantIDs: $incrementalAssistantIDs
                        )
                    )
            }
            // The probe is the single owner of transcript positioning.
            // A new message is deliberate navigation to the conversation
            // tip; streamed frame changes then keep following from there.
            .onAppear { isPinnedToBottom = true }
            .onChange(of: messages.count) { old, new in
                if old < new, messages[old...].contains(where: { $0.role == .user }) {
                    transcriptWindow.trim(in: messages)
                }
                isPinnedToBottom = true
                // Re-pinning is only policy. If the previous long answer
                // deliberately released following, the already-attached
                // AppKit scroll view is still physically above the tip and
                // has no new-attachment event to move it. A new message is an
                // explicit navigation to the tip, so send the same concrete
                // request used by the Jump to latest button.
                scrollToBottomRequest += 1
            }
            // Switching conversations is navigation to a DIFFERENT tip, but it
            // need not change `messages.count` — two conversations can have the
            // same number of turns, and then the count-keyed reset above never
            // fires. Without this, opening B inherits A's paused state and lands
            // at A's old scroll offset instead of B's latest message.
            .onChange(of: viewModel.activeConversationID) { _, _ in
                isPinnedToBottom = true
                incrementalAssistantIDs.removeAll()
                streamingMarkdown.reset()
            }
            .overlay(alignment: .bottom) { jumpToBottomOverlay }
        }
    }

    private var earlierRows: TranscriptScrollPositionProbe.EarlierRows {
        let start = transcriptWindow.startIndex(in: messages)
        return .init(
            firstRowID: messages.indices.contains(start) ? messages[start].id : nil,
            available: start > 0,
            marks: transcriptRowMarks
        ) {
            transcriptWindow.extend(in: messages)
        }
    }

    /// Offered whenever the reader has scrolled away from the tip — the same
    /// basis native-chat uses ("there is somewhere below to go"), rather than
    /// gating on streaming, so "get me back" is never a state the reader has
    /// to infer.
    @ViewBuilder
    private var jumpToBottomOverlay: some View {
        if !isPinnedToBottom {
            JumpToBottomButton(isStreaming: viewModel.isStreaming) {
                // The probe owns positioning, so ask it — re-pinning alone
                // only restores following, and following has nothing to react
                // to once an answer has finished arriving.
                isPinnedToBottom = true
                scrollToBottomRequest += 1
            }
            .padding(.bottom, RapidTheme.Space.md)
            .transition(.opacity.combined(with: .scale(scale: 0.9)))
        }
    }

    /// The message rows. Factored out so the snapshot harness can render
    /// the transcript in a fixed frame (``ImageRenderer`` collapses
    /// ``ScrollView`` content to zero height).
    @ViewBuilder
    var transcriptRows: some View {
        // Tool results are rendered INSIDE the assistant row that dispatched
        // them (as an expandable chip), never as standalone transcript rows —
        // a raw JSON blob in the scroll reads as debug output.
        let toolResults = ChatView.toolResultsByCallID(messages)
        // `VStack`, not `LazyVStack`.
        //
        // Lazy row building is what made the transcript's own height a
        // moving target: a row scrolled out of view is released and reports an
        // *estimate*, so the same transcript measured 3 439 pt from the top
        // and 5 174 pt from the bottom. Every "scroll to the end" then aimed
        // at a length that changed the moment it got there, which is why
        // jumping back from the top landed mid-document or in space that had
        // not been built.
        //
        // ChatGPT keeps laziness AND correctness by pairing an
        // `NSCollectionView` with a persistent per-item height cache
        // (`ChatCollectionViewLayout.itemPlacements`), so a recycled row still
        // reports its real height. Reproducing that is a transcript rewrite;
        // building every row is the same guarantee for a fraction of the work.
        // ``TranscriptWindow`` bounds that work: only recent messages have
        // rows at first, and earlier ones join as the reader scrolls up. Every
        // row that exists is still laid out for real. Settled rows are not recompiled on streamed
        // deltas — `ForEach` re-instantiates only the row whose identity
        // changed, and their markdown views read no per-delta state. The live
        // assistant receives a presentation snapshot whose growing prose is
        // blanked while streaming, so a token update does not rebuild row
        // chrome. Its Markdown child reads the incremental store directly.
        VStack(alignment: .leading, spacing: RapidTheme.Space.lg) {
            ForEach(messages[transcriptWindow.startIndex(in: messages)...]) { message in
                if message.role != .tool {
                    let usesIncrementalMarkdown = message.role == .assistant
                        && (
                            message.status == .streaming
                                || (
                                    incrementalAssistantIDs.contains(message.id)
                                        && streamingMarkdown.hasDocument(for: message.id)
                                )
                        )
                    MessageRow(
                        message: ChatView.transcriptPresentationMessage(message),
                        isStreaming: viewModel.isStreaming,
                        isReadingFiles: viewModel.isReadingFiles,
                        toolResults: toolResults,
                        ownerApprovals: viewModel.ownerApprovals,
                        onOwnerApproval: { viewModel.resolveOwnerPermission(opID: $0, allow: $1) },
                        standingApproval: viewModel.standingApproval,
                        onAlwaysAllow: viewModel.alwaysAllowOwnerTool,
                        onFolderSource: { try await viewModel.folderSourcePreview($0) },
                        assistantHasContent: message.role == .assistant
                            ? !message.content.isEmpty
                            : nil,
                        streamingMarkdown: usesIncrementalMarkdown
                            ? streamingMarkdown
                            : nil,
                        liveReasoning: message.status == .streaming
                            ? { viewModel.liveReasoning(for: message.id) }
                            : nil,
                        onEdit: { newContent in
                            // Edit and Retry re-enter ``send`` inside the view
                            // model, so they answer to the same readiness gate
                            // the composer does. Without this, a message action
                            // could kick off a turn the Send button is refusing
                            // to allow one row below.
                            guard acknowledgeIfNotReady() else { return false }
                            photoCapabilityNotice.dismiss()
                            return viewModel.editUserMessage(
                                id: message.id,
                                newContent: newContent,
                                alias: alias,
                                supportsImageInput: supportsImageInput
                            )
                        },
                        onRetry: {
                            guard acknowledgeIfNotReady() else { return false }
                            photoCapabilityNotice.dismiss()
                            return viewModel.retryAssistantMessage(
                                id: message.id,
                                alias: alias,
                                supportsImageInput: supportsImageInput
                            )
                        },
                        // Retry re-enters ``send``, so it answers to the same
                        // lifecycle gate — and must LOOK like it does. It used
                        // to render at full weight in every state and then do
                        // nothing at all when the model wasn't running: the
                        // gate fired, the banner flashed 400pt away at the
                        // bottom of the window, and the button the user
                        // actually pressed gave no feedback whatsoever. It now
                        // dims and carries the Send tooltip's sentence, which
                        // is the pattern ``sendOrStopButton`` already uses.
                        retryEnabled: turnsAllowed,
                        retryTooltip: viewModel.isCloudChat ? String(localized: "Retry response") : readiness.sendTooltip,
                        isCloudAnswer: viewModel.isCloudChat,
                        // Switching branches replays no turn, so unlike Edit
                        // and Retry it deliberately does NOT go through
                        // ``acknowledgeIfNotReady`` — reading an answer the
                        // model already produced must keep working with the
                        // model stopped.
                        branchPosition: viewModel.branchPosition(of: message.id),
                        onSelectBranch: { delta in
                            _ = viewModel.stepBranch(from: message.id, by: delta)
                        },
                        isBeingRead: speaker.messageID == message.id,
                        onReadAloud: {
                            // Or the microphone would write the reply into the draft.
                            if voice.phase != .finishing { voice.finish() }
                            speaker.toggle(message.id, text: $0)
                        },
                        // Deleting removes content the model already produced,
                        // so like the branch switcher it stays available with
                        // the model stopped.
                        deletionImpact: viewModel.deletionImpact(of: message.id),
                        onDelete: {
                            _ = viewModel.deleteMessage(id: message.id)
                        }
                    )
                    .frame(maxWidth: contentMaxWidth, alignment: .leading)
                    .frame(maxWidth: .infinity, alignment: .center)
                    .background(alignment: .top) {
                        TranscriptRowMark(marks: transcriptRowMarks).frame(height: 1)
                    }
                    .background {
                        if message.role == .assistant,
                           message.status == .streaming {
                            GeometryReader { proxy in
                                Color.clear.preference(
                                    key: StreamingAnswerHeightKey.self,
                                    value: proxy.size.height
                                )
                            }
                        }
                    }
                    .id(message.id)
                }
            }
            // A sibling of the ForEach, not a row inside it: that is what
            // makes "under the last answer" true without MessageRow needing
            // any notion of which row is last. The anchor check is what makes
            // it the last *assistant* answer — a new user turn appends a row,
            // the anchor stops matching, and the rail goes.
            if let anchor = viewModel.followUpAnchorID, anchor == messages.last?.id {
                FollowUpSuggestionRail(
                    state: viewModel.followUp,
                    isEnabled: readiness.sendAllowed,
                    disabledTooltip: readiness.sendTooltip,
                    onSelect: sendSuggestion
                )
                .frame(maxWidth: contentMaxWidth, alignment: .leading)
                .frame(maxWidth: .infinity, alignment: .center)
            }
            Color.clear
                .frame(height: 1)
        }
        .padding(.horizontal, RapidTheme.Space.xl)
        .padding(.vertical, RapidTheme.Space.xl)
        .onPreferenceChange(StreamingAnswerHeightKey.self) { height in
            liveAnswer.height = height
        }
    }

    /// Index every ``role: .tool`` row by the ``toolCallID`` it answers, so an
    /// assistant row can pair each of its ``toolCalls`` with its result.
    static func toolResultsByCallID(_ messages: [ChatMessage]) -> [String: ChatMessage] {
        var out: [String: ChatMessage] = [:]
        for m in messages where m.role == .tool {
            if let id = m.toolCallID { out[id] = m }
        }
        return out
    }

    /// Keep transport deltas out of `MessageRow` while preserving all stable
    /// metadata and the row's identity. The authoritative content continues
    /// growing in the view model and is fed to `StreamingMarkdownStore`; the
    /// completed snapshot enters this row exactly once when status settles.
    static func transcriptPresentationMessage(_ message: ChatMessage) -> ChatMessage {
        guard message.role == .assistant, message.status == .streaming else {
            return message
        }
        var presentation = message
        presentation.content = ""
        return presentation
    }

    /// What the composer's own status slot shows: download, load, or a
    /// failed start. Nil for every decision state (those keep the readiness
    /// notice above the card) and for ready.
    ///
    /// Streaming is deliberately absent. A reply arriving is work, but it
    /// is work the user can already see landing token by token, and it
    /// does not block the surface.
    /// Whether a turn can start now. The cloud does not wait for this Mac.
    private var turnsAllowed: Bool { viewModel.isCloudChat || readiness.sendAllowed }

    /// Listed in the model menu, never chosen by itself.
    private var offersCloud: Bool {
        cloud?.isOff == false && !isTemporary && !viewModel.isCloudChat && viewModel.folderChatScope == nil
            && !attachmentDraft.hasAttachments && !viewModel.isStreaming
    }

    private var loadStatus: ComposerLoadStatus? {
        guard !viewModel.isCloudChat else { return nil }
        return ComposerLoadStatus.resolve(readiness: readiness, progress: loadProgress,
                                   downloadStatus: downloads.job(for: alias)?.status)
    }

    private var composerEdgeEmphasised: Bool {
        isAttachmentDropTarget || (loadStatusAttention && loadStatus != nil)
    }

    private var emptyState: some View {
        // Optically centred, not geometrically. The composer is a fixed
        // object pinned to the bottom of the window, so a block centred
        // on the transcript's true midpoint reads as sitting low —
        // drifting toward the composer rather than balancing against it.
        // Lifting the block by 2.8% of the region's height puts it where
        // the eye expects the centre to be. The lift is proportional
        // rather than a fixed offset so it stays correct from the 560pt
        // window floor to a full-screen 1440.
        GeometryReader { proxy in
            VStack(spacing: 0) {
                Spacer(minLength: RapidTheme.Space.lg)
                heroBlock
                Spacer(minLength: RapidTheme.Space.xl)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(.bottom, proxy.size.height * 0.056)
        }
    }

    private var heroBlock: some View {
        VStack(spacing: RapidTheme.Space.lg) {
            EmptyState(
                title: isTemporary
                    ? String(localized: "Temporary chat")
                    : String(localized: "Ask anything"),
                message: isTemporary
                    ? String(localized: "This chat won't appear in your history. Memory and instructions are off.")
                    : emptyStateSubtitle,
                hint: downloadHint,
                // No disc. The plate was framing an illustration that already
                // has its own silhouette, and — being amber-tinted — it was
                // spending a second amber moment on a surface whose whole
                // budget is one (that one is the send disc).
                //
                // 116 is deliberately ≥ 64: ``CheetahLogo`` switches to the
                // 440×390 master above that threshold, so the artwork is
                // downsampled from a large source (crisp at @2x) rather than
                // upscaled from the 56×50 crop. ``scaledToFit`` inside the
                // square frame preserves the asset's own aspect ratio, which
                // is why the mark renders ~116×103 rather than square.
                markDiameter: 116,
                marksOnBackplate: false,
                // The chat surface at rest has nothing else in it. A 20pt
                // line alone in 1440pt of canvas reads as a caption that lost
                // its picture; at 34/40 the greeting is the object it should
                // be.
                titleEmphasis: .display,
                mark: { CheetahLogo(size: 116) }
            )
        }
    }

    /// The line under "Ask anything", and the quieter hint below it.
    ///
    /// Both come straight off ``ModelReadiness`` rather than being
    /// re-derived here. That is the whole point of the type: the hero
    /// and the composer are two renderings of one state, so they can no
    /// longer say different things about the same moment. The two
    /// strings the approved empty state already shipped ("Choose a model
    /// to start", "Chatting with <alias>") are preserved verbatim by
    /// ``ModelReadiness/emptyStateSubtitle``.
    ///
    /// One exception, decided by the same ``ComposerLoadStatus`` the card
    /// renders: while the composer is showing a download, a load or a
    /// failed start, the hero steps back to a neutral line. The progress,
    /// bytes, error and recovery live in the composer; printing them a
    /// second time above it made the two surfaces compete. Decision states
    /// (choose / download / start) keep their hero copy.
    private var emptyStateSubtitle: String {
        if viewModel.isCloudChat { return String(localized: "Answers come from the cloud, not from this Mac.") }
        return loadStatus?.phase == .stopped ? String(localized: "Private AI, right on your Mac.") : Self.heroCopy(for: readiness).subtitle
    }

    private var downloadHint: String? { viewModel.isCloudChat || loadStatus?.phase == .stopped ? nil : Self.heroCopy(for: readiness).hint }

    static func heroCopy(for readiness: ModelReadiness) -> (subtitle: String, hint: String?) {
        if ComposerLoadStatus.resolve(readiness: readiness, progress: nil) != nil {
            return (String(localized: "Private AI, right on your Mac."), nil)
        }
        return (readiness.emptyStateSubtitle, readiness.emptyStateHint)
    }

    // MARK: - Compose bar

    private var ownerDeletionNotice: some View {
        let deletion = viewModel.ownerDeletions
        let count = deletion.intents.count
        let message = (deletion.notice ?? String(localized: "Removed from history. Server deletion is pending."))
            + (count > 1 ? "\n" + String.localizedStringWithFormat(String(localized: "%lld deletions pending."), count) : "")
        return VStack(alignment: .leading, spacing: RapidTheme.Space.xs) {
            InlineNotice(message: message, tone: .info,
                         actionTitle: deletion.persistenceUnavailable ? nil : String(localized: "Retry"), actionIdentifier: "Chat.OwnerDeletion.Retry",
                         action: { Task { await deletion.retry() } })
            if deletion.intents.contains(where: { $0.storeUUID == nil && $0.conversationID != nil }) {
                Button(String(localized: "Review connected server")) { Task { await deletion.inspectLegacy() } }
                    .buttonStyle(.link)
                    .accessibilityIdentifier("Chat.OwnerDeletion.Review")
            }
        }
        .disabled(deletion.busy)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("Chat.OwnerDeletion.Pending")
        .confirmationDialog(String(localized: "Delete from this chat server?"), isPresented: Binding(
            get: { deletion.confirmation != nil }, set: { if !$0 { deletion.confirmation = nil } }
        ), titleVisibility: .visible) {
            if let confirmation = deletion.confirmation {
                Button(String(localized: "Delete from server"), role: .destructive) { Task { await deletion.confirmLegacy(confirmation) } }
                    .accessibilityIdentifier("Chat.OwnerDeletion.Confirm")
            }
            Button(String(localized: "Cancel"), role: .cancel) { deletion.confirmation = nil }
                .accessibilityIdentifier("Chat.OwnerDeletion.Cancel")
        } message: {
            if let confirmation = deletion.confirmation {
                Text(confirmation.title + "\n" + String(localized: "Connected server storage:") + " " + confirmation.storeUUID.uuidString)
            }
        }
    }

    private var composeBar: some View {
        let loadStatus = loadStatus
        let downloadJob = downloads.job(for: alias)
        return VStack(spacing: RapidTheme.Space.sm) {
            if !viewModel.ownerDeletions.intents.isEmpty || viewModel.ownerDeletions.persistenceUnavailable {
                ownerDeletionNotice.frame(maxWidth: contentMaxWidth).frame(maxWidth: .infinity)
            }
            if voice.notice != nil {
                VoiceInputNotice(session: voice).frame(maxWidth: contentMaxWidth).frame(maxWidth: .infinity)
            }
            // Exactly one notice slot. While the model is not ready the
            // readiness banner owns it — it already folds the failure
            // message in, so rendering the raw error underneath would be
            // the same fact twice. Once the model is ready the slot
            // reverts to turn-level errors (a 500 from a healthy server),
            // which readiness has no opinion about.
            if viewModel.cloudMessageIsUnanswered {
                CloudNoticeCard(
                    model: viewModel.cloudModelName,
                    problem: viewModel.cloudProblem, creditWhenStopped: viewModel.cloudCreditWhenStopped, account: cloud,
                    onRetry: { viewModel.answerCloudMessageAgain() },
                    onUseThisMac: { viewModel.continueOnThisMac() }
                )
                .frame(maxWidth: contentMaxWidth)
                .frame(maxWidth: .infinity)
            } else if !viewModel.isCloudChat && !readiness.isReady && loadStatus == nil {
                // Stands down while the composer's own status slot is
                // showing a download, a load or a failed start: that slot
                // renders the same ``ModelReadiness``, so keeping the
                // banner too would print one fact twice. A failure's
                // recovery action moves into the slot with it, under the
                // same `Readiness.Action` identifier.
                ReadinessBanner(
                    readiness: readiness,
                    attentionToken: blockedSendAttempts,
                    onAction: onReadinessAction
                )
                .frame(maxWidth: contentMaxWidth)
                .frame(maxWidth: .infinity)
            } else if loadStatus?.isFailure != true,
                      let error = viewModel.lastError,
                      ModelReadiness.turnErrorApplies(
                          failureAlias: viewModel.lastFailureAlias,
                          selectedAlias: alias
                      ) {
                // Only the CURRENT model's turn error (or an unattributed
                // one) belongs here. Without the alias gate, switching to a
                // healthy model and letting it reach ``ready`` would render
                // the previous model's error under the fresh composer until
                // the next send cleared it — a model-scoped error leaking
                // across a model switch (#1505 follow-up).
                InlineNotice(message: error, tone: .error)
                    .frame(maxWidth: contentMaxWidth)
                    .frame(maxWidth: .infinity)
            } else if let attachmentNotice = attachmentDraft.notice {
                InlineNotice(message: attachmentNotice, tone: .error)
                    .frame(maxWidth: contentMaxWidth)
                    .frame(maxWidth: .infinity)
            } else if let message = photoCapabilityNotice.message {
                InlineNotice(
                    message: message, tone: .info,
                    actionTitle: photoCapabilityNotice.offersImageModelSwitch
                        ? String(localized: "Switch to Qwen 3.5 4B") : nil,
                    actionIdentifier: "ChatView.Attachments.SwitchToVision",
                    action: {
                        photoCapabilityNotice.dismiss()
                        alias = PhotoCapabilityNotice.imageModelAlias
                        onUserModelSelection(PhotoCapabilityNotice.imageModelAlias)
                    }
                )
                    .frame(maxWidth: contentMaxWidth)
                    .frame(maxWidth: .infinity)
            }
            // One input, not a pill containing a second pill.
            //
            // v1.0 proportions: radius 22 → 12 (the single input
            // radius), padding 14/12 → 10/8, inner spacing 10 → 6, and
            // the field/controls stack now sits on ``surfaceRaised``
            // with a hairline instead of a heavy grey ``composePill``
            // fill. The old treatment made a two-line composer ~110pt
            // tall and read as a card that happened to contain a text
            // area; this reads as a text field with controls in it.
            VStack(spacing: RapidTheme.Space.sm - 2) {
                // Download / load / failed start, in the card the user is
                // about to type into. A sibling ABOVE the field, never in
                // its place: the field keeps its structural identity in
                // every state, so a draft, the caret and focus all survive
                // the moment the slot closes.
                if let loadStatus {
                    ComposerLoadStatusView(
                        status: loadStatus,
                        downloadActionTitle: ComposerLoadStatus.ownsDownload(
                            readiness: readiness, status: downloads.job(for: alias)?.status
                        ) ? (loadStatus.phase == .stopped
                             ? String(localized: "Resume download") : String(localized: "Stop download")) : nil,
                        downloadActionEnabled: loadStatus.phase != .stopped || downloads.canRetryDownload(alias: alias),
                        onDownloadAction: {
                            // A late click must not stop a new attempt or
                            // restart a task that completed since this render.
                            guard let job = downloadJob,
                                  downloads.job(for: job.alias)?.instanceID == job.instanceID else { return }
                            if loadStatus.phase == .downloading, job.status == .running {
                                downloads.cancelDownload(alias: job.alias)
                            } else if loadStatus.phase == .stopped, job.status == .cancelled {
                                downloads.retryDownload(alias: job.alias)
                            }
                        },
                        onAction: onReadinessAction,
                        onExportDiagnostics: {
                            DiagnosticsBundle.exportViaSavePanel(server: server)
                        }
                    )
                    .padding(.top, RapidTheme.Space.xs)
                    .padding(.horizontal, RapidTheme.Space.xs)
                    .transition(.opacity)
                }
                if queuedSendIsVisible { queuedSendRow }
                if let title = viewModel.folderChatTitle {
                    VStack(alignment: .leading, spacing: 4) {
                        HStack {
                            Label(title, systemImage: "folder").lineLimit(1)
                            Button { viewModel.removeFolderChatScope() } label: { Image(systemName: "xmark.circle.fill") }
                                .buttonStyle(.plain).disabled(viewModel.isStreaming)
                                .accessibilityLabel(String(localized: "Remove folder from this chat"))
                                .accessibilityIdentifier("Chat.RemoveFolderScope")
                        }
                        Text(String(localized: "Uses indexed passages only. Tools are off. Retrieved passages are saved with this chat."))
                            .font(.rapid(.caption)).foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8).background(RapidTheme.hairline.opacity(0.3), in: RoundedRectangle(cornerRadius: 8))
                    .accessibilityElement(children: .contain)
                    .accessibilityIdentifier("Chat.FolderScope")
                }
                if attachmentDraft.hasAttachments {
                    attachmentStrip
                }
                // The field stays live in every state — a user may draft
                // while the model downloads, and that draft survives the
                // transition to ready untouched. Only the send ACTION is
                // gated; the placeholder names the blocking step so the
                // reason is visible before a single character is typed.
                ComposeField(
                    text: draftBinding,
                    conversationIdentity: viewModel.activeConversationID,
                    focusToken: composeFocusToken,
                    isStreaming: viewModel.isStreaming || voice.isActive || talk.isOn,
                    placeholder: voice.phase == .listening
                        ? String(localized: "Speak now…") : loadStatus?.phase == .stopped
                        ? String(localized: "Resume the download to chat…")
                        : viewModel.isCloudChat
                        ? String(localized: "Message \(viewModel.cloudModelName)…") : readiness.composerPlaceholder,
                    onSubmit: send,
                    onCancel: {
                        endVoiceConversation()
                        if voice.isActive { voice.finish() } else { viewModel.stop() }
                    },
                    onPasteAttachments: pasteAttachmentsFromClipboard,
                    onDropAttachments: addAttachmentURLs,
                    onComposingBegan: { voice.cancel() },
                    onRecallLastUser: {
                        messages.last(where: { $0.role == .user })?.content
                    }
                )
                composerControls
            }
            .padding(.horizontal, RapidTheme.Space.md - 2)
            .padding(.vertical, RapidTheme.Space.sm)
            .background(
                RoundedRectangle(cornerRadius: RapidTheme.Radius.input, style: .continuous)
                    .fill(RapidTheme.surfaceRaised)
            )
            .overlay(
                RoundedRectangle(cornerRadius: RapidTheme.Radius.input, style: .continuous)
                    .strokeBorder(
                        composerEdgeEmphasised ? RapidTheme.brandPrimary : RapidTheme.hairlineStrong,
                        lineWidth: isAttachmentDropTarget ? 2 : (composerEdgeEmphasised ? 1.5 : 1)
                    )
            )
            // The rail rides the card's top edge, clipped to its corners.
            // An overlay, so it occupies no layout and its arrival or
            // departure cannot move the field.
            .overlay(alignment: .top) {
                if let loadStatus, loadStatus.progress != .none {
                    ComposerProgressRail(progress: loadStatus.progress, label: loadStatus.title)
                        .frame(maxHeight: .infinity, alignment: .top)
                        .clipShape(
                            RoundedRectangle(cornerRadius: RapidTheme.Radius.input, style: .continuous)
                        )
                        .transition(.opacity)
                }
            }
            .rapidAnimation(RapidMotion.standard, value: loadStatus?.phase)
            .rapidAnimation(RapidMotion.quick, value: loadStatusAttention)
            .task(id: blockedSendAttempts) {
                // A blocked Return while the slot is open briefly lights the
                // card's edge. Token 0 is the initial value; only a real bump
                // flashes. Under Reduce Motion the change snaps rather than
                // fades, but still happens — it answers a keypress.
                guard blockedSendAttempts > 0, self.loadStatus != nil else { return }
                loadStatusAttention = true
                try? await Task.sleep(nanoseconds: 1_400_000_000)
                guard !Task.isCancelled else { return }
                loadStatusAttention = false
            }
            .dropDestination(for: URL.self) { urls, _ in
                addAttachmentURLs(urls)
            } isTargeted: { targeted in
                isAttachmentDropTarget = targeted
            }
            .frame(maxWidth: contentMaxWidth)
            .frame(maxWidth: .infinity)
        }
        .padding(.horizontal, RapidTheme.Space.xl)
        .padding(.top, RapidTheme.Space.md)
        .padding(.bottom, RapidTheme.Space.lg)
    }

    /// Bottom row of the compose box: the inline model picker on the
    /// right, then the send/stop button — Ollama's `model ▾  ⬆` cluster.
    @ViewBuilder
    private var composerControls: some View {
        if viewModel.isCloudChat {
            HStack(spacing: RapidTheme.Space.sm) {
                Spacer(minLength: 0)
                CloudModelMenu(
                    models: viewModel.cloudModels, selectedID: viewModel.cloudModelID,
                    name: viewModel.cloudModelName, onSelect: viewModel.changeCloudModel
                ) { viewModel.continueOnThisMac() }
                sendOrStopButton.fixedSize()
            }
        } else {
            localComposerControls
        }
    }

    private var localComposerControls: some View {
        HStack(spacing: RapidTheme.Space.sm) {
            Button {
                showsAttachmentMenu.toggle()
            } label: {
                Image(systemName: "plus")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Color.primary)
                    .frame(width: 28, height: 28)
                    .background(Circle().fill(Color.primary.opacity(0.06)))
            }
            .buttonStyle(.plain)
            .disabled(
                viewModel.isStreaming || attachmentDraft.isImportingFiles || viewModel.folderChatScope != nil
            )
            .help("Add photos or files")
            .accessibilityLabel("Add attachments")
            .accessibilityIdentifier("ChatView.AddAttachments")
            .popover(isPresented: $showsAttachmentMenu, arrowEdge: .bottom) {
                VStack(alignment: .leading, spacing: RapidTheme.Space.xs) {
                    Button {
                        showsAttachmentMenu = false
                        chooseFiles()
                    } label: {
                        HStack(spacing: RapidTheme.Space.sm) {
                            Image(systemName: "doc")
                                .font(.system(size: 13))
                                .frame(width: 16, alignment: .center)
                            Text("Upload file")
                        }
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .buttonStyle(.plain)
                    .padding(.horizontal, RapidTheme.Space.sm)
                    .padding(.vertical, RapidTheme.Space.xs)
                    .contentShape(Rectangle())
                    .accessibilityIdentifier("ChatView.Attachments.UploadFile")

                    Button {
                        showsAttachmentMenu = false
                        choosePhotos()
                    } label: {
                        HStack(spacing: RapidTheme.Space.sm) {
                            Image(systemName: "photo")
                                .font(.system(size: 13))
                                .frame(width: 16, alignment: .center)
                            Text("Upload photo")
                        }
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .buttonStyle(.plain)
                    .padding(.horizontal, RapidTheme.Space.sm)
                    .padding(.vertical, RapidTheme.Space.xs)
                    .contentShape(Rectangle())
                    .disabled(!supportsImageInput)
                    .help(
                        supportsImageInput
                            ? String(localized: "Upload photo")
                            : imageInputUnavailableMessage
                                ?? String(localized: "Current model doesn't support photos")
                    )
                    .accessibilityHint(
                        supportsImageInput ? "" : imageInputUnavailableMessage ?? ""
                    )
                    .accessibilityIdentifier("ChatView.Attachments.UploadPhoto")
                }
                .padding(RapidTheme.Space.sm)
                .frame(width: 190)
            }
            if allowsConversationInstructions {
                Button {
                    conversationInstructionsDraft = viewModel.conversationInstructions
                    showsConversationInstructions = true
                } label: {
                    Image(systemName: "text.bubble")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(
                            CustomInstructionsConfig.normalized(
                                viewModel.conversationInstructions
                            ) == nil
                                ? Color.secondary
                                : RapidTheme.brandPrimary
                        )
                        .frame(width: 28, height: 28)
                        .background(Circle().fill(Color.primary.opacity(0.06)))
                }
                .buttonStyle(.plain)
                .disabled(viewModel.isStreaming)
                .help("Conversation system prompt")
                .accessibilityLabel("Conversation system prompt")
                .accessibilityIdentifier("ChatView.ConversationInstructions")
                .popover(isPresented: $showsConversationInstructions, arrowEdge: .bottom) {
                    ConversationInstructionsPopover(
                        draft: $conversationInstructionsDraft,
                        global: viewModel.customInstructions.global,
                        onSave: { value in
                            viewModel.setConversationInstructions(value)
                            showsConversationInstructions = false
                        },
                        onCancel: { showsConversationInstructions = false }
                    )
                    .id(viewModel.activeConversationID)
                }
            }
            // Lowest priority: free width goes to the model chip first, so a
            // long alias uses the room that exists before it truncates, and
            // the spacer only takes what is left over.
            Spacer(minLength: 0)
                .layoutPriority(-1)
            if let speculativeAvailability {
                MetricChip(
                    label: speculativeAvailability.label(),
                    level: speculativeAvailability.state == .ready ? .ok : .warning
                )
                .fixedSize()
                .help(speculativeAvailability.help())
                .accessibilityLabel(speculativeAvailability.label())
                .accessibilityHint(speculativeAvailability.help())
                .accessibilityIdentifier("ChatView.SpeculativeDecodingStatus")
            }
            // The one flexible control in the row: it truncates so that
            // every fixed control beside it — attach, instructions, unload,
            // Send — stays inside the card at the narrowest window.
            ModelPickerBar(
                server: server,
                downloads: downloads,
                alias: $alias,
                knownNonChatAliases: knownNonChatAliases,
                quickstart: quickstart,
                composerStyle: true,
                onUserSelection: onUserModelSelection,
                cloudModels: offersCloud ? viewModel.cloudModels : [],
                onCloudSelection: { viewModel.continueInCloud(model: $0) }
            )
            // Require the live residency snapshot, not merely a ready process:
            // legacy engines and the brief pre-refresh window can expose a
            // serving alias without confirming anything this control can free.
            // A standby primary (native idle unload) stays routable but holds
            // no memory, so there is nothing for this control to free.
            if server.residency.contains(alias),
               SidebarView.hasResidentWorkloads(server.residency) {
                composerResidentUnloadButton(snapshot: server.residency)
                    .fixedSize()
            }
            if voice.isAvailable {
                if !talk.isOn {
                    VoiceInputButton(session: voice, start: { startVoiceInput() }, send: { send() })
                        .fixedSize()
                }
                if talk.isOn || !voice.isActive {
                    VoiceConversationButton(
                        conversation: talk,
                        level: voice.level,
                        // Words typed before would be sent with the first
                        // spoken ones, before the user pressed Send.
                        hasDraft: !draft.isEmpty,
                        start: startVoiceConversation,
                        end: endVoiceConversation
                    )
                    .disabled(!talk.isOn && (!readiness.sendAllowed || viewModel.isStreaming || !draft.isEmpty))
                    .fixedSize()
                }
            }
            sendOrStopButton
                .fixedSize()
        }
    }

    private func startVoiceInput(pause: (limit: Duration, action: () -> Void)? = nil) {
        composeFocusToken &+= 1
        let conversationID = viewModel.activeConversationID
        voice.start(
            read: { viewModel.activeConversationID == conversationID ? viewModel.composerDraft : nil },
            write: { viewModel.composerDraft = $0 },
            pause: pause
        )
    }

    private func startVoiceConversation() {
        speaker.stop()
        let conversationID = viewModel.activeConversationID
        talk.start(.init(
            listen: { startVoiceInput(pause: (VoiceConversation.pause, { send() })) },
            isListening: { voice.isActive },
            stopListening: { voice.cancel() },
            lastSent: { viewModel.messages.last { $0.role == .user }?.id },
            isReplying: { viewModel.isStreaming },
            isAsking: {
                browseApproval?.pendingRequest != nil || mcpApproval?.pendingRequest != nil
                    || viewModel.ownerApprovals.values.contains { !$0.unavailable }
            },
            announceQuestion: {
                // Read as the user's message: under the reply's own ID the
                // reply would count as already being read.
                guard let asked = viewModel.messages.last(where: { $0.role == .user }) else { return }
                speaker.toggle(asked.id, text: String(localized: "I have a question for you on the screen."))
            },
            read: {
                // Sources may follow the answer as rows of their own.
                let latest = viewModel.messages.last { $0.role == .assistant || $0.role == .user }
                guard viewModel.activeConversationID == conversationID, let reply = latest,
                      reply.role == .assistant, reply.status == .complete else { return false }
                speaker.toggle(reply.id, text: SelectTextSheet.selectableText(for: reply.content))
                return true
            },
            isReading: { speaker.messageID != nil },
            isTakenOver: { viewModel.activeConversationID != conversationID || !viewModel.composerDraft.isEmpty }
        ))
    }

    /// Goes quiet at once and sends nothing more. What was said so far stays
    /// in the draft, and a reply that is still being written goes on.
    private func endVoiceConversation() {
        guard talk.isOn else { return }
        talk.stop()
        voice.cancel()
        speaker.stop()
    }

    /// A discoverable release valve beside the model it affects. The engine's
    /// primary is pinned, so the action still unloads the whole resident pool;
    /// when more than one workload is present the visible copy says so rather
    /// than pretending this is a per-model eviction.
    private func composerResidentUnloadButton(
        snapshot: ModelResidencySnapshot
    ) -> some View {
        let modelCount = SidebarView.residentWorkloadCount(snapshot)
        let hasActiveRequests = SidebarView.hasActiveResidentRequests(snapshot)
        let disabled = SidebarView.residentUnloadDisabled(
            isOperating: server.isOperating || isUnloadingResidentModels,
            hasActiveModelWork: viewModel.isStreaming,
            hasActiveRequests: hasActiveRequests,
            hasResidentLoadInFlight: !server.residentLoadsInFlight.isEmpty
        )
        let accessibleLabel = SidebarView.residentUnloadLabel(
            modelCount: modelCount,
            memoryUsedBytes: snapshot.memoryUsedBytes
        )

        return Button {
            Task {
                guard !isUnloadingResidentModels else { return }
                isUnloadingResidentModels = true
                defer { isUnloadingResidentModels = false }
                if let onUnloadResidentModels {
                    await onUnloadResidentModels()
                } else {
                    residentUnloadNotice = SidebarView.residentUnloadMessage(
                        for: await server.unloadResidentModelsIfIdle()
                    )
                }
            }
        } label: {
            HStack(spacing: 5) {
                if server.isOperating || isUnloadingResidentModels {
                    ProgressView()
                        .controlSize(.mini)
                } else {
                    Image(systemName: "eject.fill")
                        .font(.system(size: 10, weight: .semibold))
                }
                Text(Self.composerResidentUnloadTitle(modelCount: modelCount))
                    .font(.rapid(size: 11, weight: .semibold))
                    .lineLimit(1)
                    // The composer still has flexible space at its 440pt
                    // detail-width floor. Spend that before abbreviating the
                    // action back into the undiscoverable glyph we replaced.
                    .fixedSize(horizontal: true, vertical: false)
            }
            .foregroundStyle(disabled ? Color.secondary : RapidTheme.brandAmber)
            .padding(.horizontal, 9)
            .frame(height: RapidTheme.ControlHeight.small)
            .background(
                RoundedRectangle(cornerRadius: RapidTheme.Radius.row, style: .continuous)
                    .fill(RapidTheme.brandAmber.opacity(disabled ? 0.04 : 0.12))
            )
            .overlay {
                RoundedRectangle(cornerRadius: RapidTheme.Radius.row, style: .continuous)
                    .strokeBorder(
                        RapidTheme.brandAmber.opacity(disabled ? 0.12 : 0.42),
                        lineWidth: 1
                    )
            }
            .contentShape(
                RoundedRectangle(cornerRadius: RapidTheme.Radius.row, style: .continuous)
            )
        }
        .buttonStyle(.pressable)
        .disabled(disabled)
        .help(
            SidebarView.residentUnloadHelp(
                isOperating: server.isOperating || isUnloadingResidentModels,
                hasActiveResponse: viewModel.isStreaming || hasActiveRequests,
                enabledLabel: accessibleLabel
            )
        )
        .accessibilityLabel(accessibleLabel)
        .accessibilityIdentifier("ChatView.Residency.Unload")
        .alert(
            "Models are still loaded",
            isPresented: Binding(
                get: { residentUnloadNotice != nil },
                set: { if !$0 { residentUnloadNotice = nil } }
            )
        ) {
            Button("OK") {
                residentUnloadNotice = nil
            }
            .accessibilityIdentifier("ChatView.Residency.UnloadNotice.OK")
        } message: {
            Text(residentUnloadNotice ?? "")
        }
    }

    nonisolated static func composerResidentUnloadTitle(modelCount: Int) -> String {
        modelCount > 1 ? String(localized: "Unload all") : String(localized: "Unload")
    }

    /// Resolve status from the engine's live policy and the exact tool list the
    /// request builder will put on the wire. This intentionally shares
    /// ``wireDefinitions`` with ``runToolLoop`` so a catalog-level tool quirk
    /// cannot make the badge and the request disagree.
    private var speculativeAvailability: SpeculativeDecodingAvailability? {
        let profile = server.activeModelProfile
        guard profile?.id.caseInsensitiveCompare(alias) == .orderedSame else {
            return nil
        }
        let sendsTools = !ChatViewModel.wireDefinitions(
            forAlias: alias,
            enabled: viewModel.enabledDefinitions
        ).isEmpty
        return SpeculativeDecodingAvailability.resolve(
            profile: profile,
            sendsTools: sendsTools
        )
    }

    /// Send / stop. v1.0 gives the send action the amber hierarchy:
    /// when there is something to send it is the brightest thing in the
    /// composer, and when there isn't it recedes to a neutral outline
    /// rather than a filled-but-dead grey disc. Stop stays neutral-solid
    /// — it is a correction, not the primary path.
    @ViewBuilder
    private var sendOrStopButton: some View {
        if viewModel.isStreaming {
            Button(action: {
                endVoiceConversation()
                viewModel.stop()
            }) {
                Image(systemName: "stop.fill")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundStyle(RapidTheme.sendButtonIcon)
                    .frame(width: 28, height: 28)
                    .background(Circle().fill(RapidTheme.sendButton))
            }
            .buttonStyle(.plain)
            .help("Stop generating")
            .accessibilityLabel("Stop generating")
            .accessibilityIdentifier("ChatView.SendOrStopButton")
        } else {
            Button(action: send) {
                Image(systemName: "arrow.up")
                    .font(.system(size: 12, weight: .bold))
                    .foregroundStyle(
                        sendEnabled ? RapidTheme.onBrandPrimary : Color.secondary
                    )
                    .frame(width: 28, height: 28)
                    .background(
                        Circle().fill(
                            sendEnabled ? RapidTheme.brandPrimary : Color.clear
                        )
                    )
                    .overlay(
                        Circle().strokeBorder(
                            sendEnabled ? .clear : RapidTheme.hairlineStrong,
                            lineWidth: 1
                        )
                    )
            }
            .buttonStyle(.plain)
            .disabled(!sendEnabled)
            .help(viewModel.isCloudChat ? String(localized: "Send message") : readiness.composerSendTooltip(hasDraft: hasDraft))
            .accessibilityLabel(viewModel.isCloudChat || readiness.startAndSendAlias == nil
                ? String(localized: "Send message") : String(localized: "Start & Send"))
            .accessibilityIdentifier("ChatView.SendOrStopButton")
            // The tooltip alone is mouse-only. VoiceOver users get the
            // same sentence as the control's hint, so "why is this
            // dimmed" is answerable without a pointer.
            .accessibilityHint(viewModel.isCloudChat ? "" : readiness.composerSendHint(hasDraft: hasDraft))
        }
    }

    /// The composer may start a downloaded model; Retry/Edit/chips retain
    /// the ready-only gate. Pending intent disables both button and Return.
    private var sendEnabled: Bool {
        if viewModel.isCloudChat { return hasDraft }
        return hasDraft && (readiness.sendAllowed || readiness.startAndSendAlias != nil || queuedSendWait != nil)
            && viewModel.startAndSendIntent.pending == nil && !attachmentDraft.isImportingFiles
            && (attachmentDraft.images.isEmpty || supportsImageInput)
    }

    private var hasDraft: Bool {
        !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || attachmentDraft.hasAttachments
    }

    // MARK: - Actions

    /// At launch a load can be reported before the picker names its model;
    /// there is nothing to queue a message against until the two agree.
    private var queuedSendWait: StartAndSendIntent.Wait? {
        readiness.alias == alias ? readiness.queuedSendWait : nil
    }

    private var queuedSendIsVisible: Bool {
        guard let pending = viewModel.startAndSendIntent.pending else { return false }
        return pending.wait != .start && pending.conversationID == viewModel.activeConversationID
    }

    /// Says what the accepted Send is waiting for, and takes it back.
    private var queuedSendRow: some View {
        HStack(spacing: RapidTheme.Space.sm) {
            Label(String(localized: "Your message sends when the model is ready."), systemImage: "clock")
                .font(RapidFont.secondary)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button(String(localized: "Don't send yet")) {
                viewModel.startAndSendIntent = StartAndSendIntent()
            }
            .buttonStyle(RapidSecondaryButtonStyle(height: RapidTheme.ControlHeight.small))
            .fixedSize()
            .accessibilityIdentifier("Composer.CancelQueuedSend")
        }
        .padding(.horizontal, RapidTheme.Space.xs)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("Composer.QueuedSend")
    }

    /// Nothing from this Mac's files goes into a cloud conversation.
    private func refusesCloudAttachment() -> Bool {
        guard viewModel.isCloudChat else { return false }
        attachmentDraft.notice = String(localized: "Cloud conversations are text only for now.")
        return true
    }

    private func resolveStartAndSend() {
        let resolution = viewModel.startAndSendIntent.resolve(
            readiness: readiness, conversationID: viewModel.activeConversationID,
            selectedAlias: alias, isStreaming: viewModel.isStreaming,
            isImportingFiles: attachmentDraft.isImportingFiles,
            downloadStatus: downloads.job(for: alias)?.status,
            startsAfterDownload: startsAfterDownload
        )
        switch resolution {
        // Normal send rejects unsupported images with the existing notice and keeps the draft.
        case .send: send()
        case .start: onReadinessAction(.start(alias: alias))
        case .wait, .cancel: break
        }
    }

    private func send() {
        // Sending mid-sentence waits for the last words, then sends them too.
        if voice.isActive {
            voice.finish { send() }
            return
        }
        if viewModel.isCloudChat {
            viewModel.submitComposerDraft(
                hasAttachments: false, canSubmit: { !viewModel.isStreaming },
                submit: { text in
                    composeFocusToken &+= 1
                    viewModel.send(text, alias: "", supportsImageInput: false)
                }
            )
            return
        }
        guard viewModel.startAndSendIntent.pending == nil else { return }
        if let target = readiness.startAndSendAlias {
            guard sendEnabled, !viewModel.isStreaming else { return }
            viewModel.startAndSendIntent.begin(
                conversationID: viewModel.activeConversationID, alias: target
            )
            onReadinessAction(.start(alias: target))
            return
        }
        if let wait = queuedSendWait {
            guard sendEnabled, !viewModel.isStreaming else { return }
            viewModel.startAndSendIntent.begin(
                conversationID: viewModel.activeConversationID, alias: alias, wait: wait
            )
            VoiceOverAnnouncer.announce(String(localized: "Your message sends when the model is ready."))
            return
        }
        viewModel.submitComposerDraft(
            hasAttachments: attachmentDraft.hasAttachments,
            canSubmit: {
                guard !viewModel.isStreaming else { return false }
                guard !attachmentDraft.isImportingFiles else { return false }
                guard attachmentDraft.images.isEmpty || supportsImageInput else {
                    rejectImageInputForCurrentModel()
                    return false
                }
                // Return reaches here even when the Send button is disabled —
                // AppKit routes the key through ``ComposeTextEditor`` regardless
                // of SwiftUI's button state. Previously that landed on a silent
                // no-op: the keystroke did nothing and nothing said why.
                //
                // Two guarantees here. The draft is NOT cleared (it is still
                // exactly what the user typed, ready to send the moment the
                // model is up), and the attempt is acknowledged — the banner
                // flashes and VoiceOver speaks the same sentence the Send
                // tooltip carries.
                guard acknowledgeIfNotReady() else { return false }
                photoCapabilityNotice.dismiss()
                return true
            },
            submit: { text in
                let submission = attachmentDraft.takeSubmission()
                composeFocusToken &+= 1
                viewModel.send(
                    text,
                    alias: alias,
                    supportsImageInput: supportsImageInput,
                    imageAttachments: submission.images,
                    fileAttachments: submission.files
                )
            }
        )
    }

    /// Send a suggestion chip's question.
    ///
    /// A sibling of ``send()`` rather than a generalisation of it. The chip
    /// sends its own text and leaves the composer alone — quietly consuming a
    /// staged image or a half-typed draft would make one tap do two things,
    /// and the reader did not ask for the second.
    ///
    /// Routed through ``acknowledgeIfNotReady()`` because that is the rule for
    /// this surface: ``ChatViewModel/send(_:alias:supportsImageInput:imageAttachments:fileAttachments:)``
    /// carries no readiness gate of its own, so anything that re-enters it
    /// from the view has to answer to the gate here — the same reason
    /// ``MessageRow``'s Edit and Retry callbacks do.
    private func sendSuggestion(_ text: String) {
        guard !viewModel.isStreaming, !attachmentDraft.isImportingFiles else { return }
        guard acknowledgeIfNotReady() else { return }
        photoCapabilityNotice.dismiss()
        composeFocusToken &+= 1
        viewModel.send(text, alias: alias, supportsImageInput: supportsImageInput)
    }

    private var attachmentStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: RapidTheme.Space.sm) {
                ForEach(attachmentDraft.images) { attachment in
                    ZStack(alignment: .topTrailing) {
                        if let image = NSImage(data: attachment.data) {
                            Image(nsImage: image)
                                .resizable()
                                .scaledToFill()
                                .frame(width: 64, height: 64)
                                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                        }
                        Button {
                            attachmentDraft.removeImage(id: attachment.id)
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .symbolRenderingMode(.palette)
                                .foregroundStyle(.white, .black.opacity(0.7))
                        }
                        .buttonStyle(.plain)
                        .offset(x: 5, y: -5)
                        .accessibilityLabel(String(localized: "Remove \(attachment.filename)"))
                        .accessibilityIdentifier(
                            "ChatView.Attachment.Remove.\(attachment.filename)"
                        )
                    }
                }
                ForEach(attachmentDraft.files) { attachment in
                    HStack(spacing: RapidTheme.Space.sm) {
                        Image(systemName: attachment.kind.systemImage)
                            .font(.system(size: 20))
                            .foregroundStyle(RapidTheme.brandPrimary)
                            .frame(width: 28)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(attachment.filename)
                                .font(.rapid(.caption).weight(.medium))
                                .lineLimit(1)
                            Text(attachment.detailText)
                                .font(.rapid(.caption2))
                                .foregroundStyle(.secondary)
                                .lineLimit(1)
                        }
                        Button {
                            attachmentDraft.removeFile(id: attachment.id)
                            // Removing the chip is the user deleting the
                            // document: stop any background extraction still
                            // running for it, and delete the plaintext extract
                            // rather than leaving it in Application Support.
                            documentCache.remove(attachment.id)
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(String(localized: "Remove \(attachment.filename)"))
                        .accessibilityIdentifier(
                            "ChatView.Attachment.Remove.\(attachment.filename)"
                        )
                    }
                    .padding(.horizontal, RapidTheme.Space.sm)
                    .frame(width: 220, height: 54, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: RapidTheme.Radius.input, style: .continuous)
                            .fill(Color.primary.opacity(0.05))
                    )
                }
            }
            .padding(.top, 5)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func choosePhotos() {
        photoCapabilityNotice.dismiss()
        let panel = NSOpenPanel()
        // ImageIO normalizes native still-image formats at the shared draft
        // boundary; the picker must expose the same contract as paste/drop.
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        guard panel.runModal() == .OK else { return }
        _ = addAttachmentURLs(panel.urls)
    }

    private func chooseFiles() {
        photoCapabilityNotice.dismiss()
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.pdf, .commaSeparatedText, .plainText, UTType(filenameExtension: "docx")].compactMap { $0 }
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        guard panel.runModal() == .OK else { return }
        _ = addAttachmentURLs(panel.urls)
    }

    @discardableResult
    private func addAttachmentURLs(_ urls: [URL]) -> Bool {
        guard !refusesCloudAttachment() else { return false }
        guard !attachmentDraft.isImportingFiles else { return false }
        photoCapabilityNotice.dismiss()
        // Filter before splitting, so images and documents get the same
        // answer to "is this already here". Re-attaching is not merely
        // redundant for a document: the per-message character budget is split
        // evenly across attachments (``fittedForMessage``), so the same PDF
        // added four times sends a quarter of it four times over instead of
        // the whole thing once, and says so only with a "partial" chip.
        let (urls, duplicates) = attachmentDraft.filteringAlreadyAttached(urls)
        guard !urls.isEmpty else {
            attachmentDraft.notice = duplicates == 1
                ? String(localized: "That file is already attached.")
                : String(localized: "Those files are already attached.")
            return false
        }
        var imageURLs: [URL] = []
        var fileURLs: [URL] = []
        var unsupported = false
        var accepted = false
        for url in urls {
            let type = UTType(filenameExtension: url.pathExtension)
            if ChatFileAttachment.recognizesDocument(at: url) {
                fileURLs.append(url)
            } else if type?.conforms(to: .image) == true {
                imageURLs.append(url)
            } else {
                unsupported = true
            }
        }

        if !imageURLs.isEmpty {
            if supportsImageInput {
                accepted = addImageURLs(imageURLs) || accepted
            } else {
                rejectImageInputForCurrentModel()
            }
        }
        if !fileURLs.isEmpty {
            accepted = addFileURLs(fileURLs) || accepted
        }
        if unsupported {
            attachmentDraft.notice = String(localized: "Choose PDF, CSV, TXT, DOCX, PNG, JPEG, or GIF files. Save other documents as PDF or TXT first.")
        }
        return accepted
    }

    /// ImageIO decoding and transcoding can be meaningful work for a 20–48 MP
    /// phone capture, so keep it off the main actor. The conversation-keyed
    /// generation contract mirrors document imports: a late result cannot land
    /// in whichever conversation happens to be visible by then.
    ///
    /// The picker/drop counts against a per-message image budget (count and
    /// combined bytes), gated here before any decode work, exactly like
    /// ``addFileURLs(_:)`` gates documents.
    @discardableResult
    private func addImageURLs(_ urls: [URL]) -> Bool {
        let existing = attachmentDraft.images
        let selection = ChatImageAttachment.importCandidates(
            urls,
            existingCount: existing.count,
            existingBytes: existing.reduce(0) { $0 + $1.encodedDataURLByteCount }
        )
        guard !selection.accepted.isEmpty else {
            attachmentDraft.notice = ChatImageAttachment.budgetNotice(
                rejectedCount: selection.rejectedCount,
                limit: selection.limit
            )
            return false
        }
        guard let importRequest = attachmentDrafts.beginImageImport(
            conversationID: viewModel.activeConversationID
        ) else { return false }
        Task { @MainActor in
            let outcome = await Task.detached(priority: .userInitiated) {
                Self.loadImageAttachments(selection.accepted)
            }.value
            // Merge distinct reasons instead of replacing one with the other: a
            // batch can drop candidates at the pre-read budget gate AND contain
            // an invalid / oversize-20 MB file discovered at decode time. The
            // notice keeps both, and names how many and why.
            var notice = outcome.rejection
            if selection.rejectedCount > 0 {
                let budget = ChatImageAttachment.budgetNotice(
                    rejectedCount: selection.rejectedCount,
                    limit: selection.limit
                )
                notice = notice.map { "\(budget) \($0)" } ?? budget
            }
            attachmentDrafts.finishImageImport(
                request: importRequest,
                outcome.accepted,
                notice: notice
            )
        }
        return true
    }

    @discardableResult
    private func addFileURLs(_ urls: [URL]) -> Bool {
        let selection = ChatFileAttachment.importCandidates(
            urls,
            existingCount: attachmentDraft.files.count
        )
        guard !selection.accepted.isEmpty else {
            attachmentDraft.notice = String(localized: "Attach up to \(ChatFileAttachment.maxAttachmentsPerMessage) PDF, CSV, TXT, or DOCX files per message.")
            return false
        }
        guard let importRequest = attachmentDrafts.beginFileImport(
            conversationID: viewModel.activeConversationID
        ) else { return false }
        Task { @MainActor in
            let cache = documentCache
            let outcome = await Task.detached(priority: .userInitiated) {
                Self.loadFileAttachments(selection.accepted, cache: cache)
            }.value

            let notice = selection.rejectedCount > 0
                ? String(localized: "Attach up to \(ChatFileAttachment.maxAttachmentsPerMessage) PDF, CSV, TXT, or DOCX files per message.")
                : outcome.1
            let adopted = attachmentDrafts.finishFileImport(
                request: importRequest,
                outcome.0,
                notice: notice
            )
            // The import registered each document's full text in the shared
            // cache the moment it parsed, which is BEFORE any draft agreed to
            // take ownership of it. When the draft is gone — its conversation
            // was deleted, or a never-sent draft was replaced by a new
            // conversation — nothing on screen references these documents, so
            // no chip and no ``deleteConversation`` can ever clean them up.
            // Delete them here; ``remove`` also cancels the background OCR,
            // which for a large scan is minutes of Vision work nobody awaits.
            if !adopted {
                documentCache.remove(
                    contentsOf: outcome.0.map(\.attachment.id)
                )
            }
        }
        return true
    }

    private func pruneAttachmentDrafts() {
        // A dropped draft takes its documents with it. The import registered
        // their full text in the shared cache before any draft owned it, so
        // once the chip is unreachable — the conversation was deleted, or a
        // never-sent draft was replaced by New Chat — this is the only
        // remaining opportunity to delete that plaintext. ``remove`` also
        // cancels any extraction still running for them.
        let discarded = attachmentDrafts.retainDrafts(
            for: Set(viewModel.conversations.map(\.id))
                .union([viewModel.activeConversationID])
                .union(retainedDraftOwners)
        )
        documentCache.remove(contentsOf: discarded)
    }

    /// Parse candidates without losing which source produced each attachment.
    /// Failed candidates may appear anywhere in the batch, so pairing a
    /// filtered attachments array with the original URL array by index would
    /// associate every success after a failure with the wrong path.
    nonisolated static func loadFileAttachments(
        _ urls: [URL],
        cache: DocumentContentCache = .shared
    ) -> (
        accepted: [(attachment: ChatFileAttachment, sourceURL: URL)],
        rejection: String?
    ) {
        var accepted: [(attachment: ChatFileAttachment, sourceURL: URL)] = []
        var rejection: String?
        for url in urls {
            let accessed = url.startAccessingSecurityScopedResource()
            defer {
                if accessed { url.stopAccessingSecurityScopedResource() }
            }
            do {
                accepted.append((
                    attachment: try ChatFileAttachment(contentsOf: url, cache: cache),
                    sourceURL: url
                ))
            } catch {
                rejection = error.localizedDescription
            }
        }
        return (accepted, rejection)
    }

    nonisolated static func loadImageAttachments(
        _ urls: [URL]
    ) -> (
        accepted: [(attachment: ChatImageAttachment, sourceURL: URL)],
        rejection: String?
    ) {
        var accepted: [(attachment: ChatImageAttachment, sourceURL: URL)] = []
        var rejection: String?
        for url in urls {
            let accessed = url.startAccessingSecurityScopedResource()
            defer {
                if accessed { url.stopAccessingSecurityScopedResource() }
            }
            do {
                accepted.append((try ChatImageAttachment(contentsOf: url), url))
            } catch {
                rejection = error.localizedDescription
            }
        }
        return (accepted, rejection)
    }

    private func pasteAttachmentsFromClipboard() -> Bool {
        let pasteboard = NSPasteboard.general
        let pastedImage = NSImage(pasteboard: pasteboard)
        guard let image = pastedImage else { return false }
        guard !refusesCloudAttachment() else { return true }
        if let tiff = image.tiffRepresentation,
           let rep = NSBitmapImageRep(data: tiff),
           let png = rep.representation(using: .png, properties: [:]) {
            guard supportsImageInput else {
                rejectImageInputForCurrentModel()
                return true
            }
            do {
                let pasted = try ChatImageAttachment(
                    filename: "Pasted image.png", mimeType: "image/png", data: png
                )
                // The draft's own budget gate rejects a paste that would exceed
                // the per-message image count or combined-byte budget.
                if attachmentDraft.appendImage(pasted) {
                    attachmentDraft.notice = nil
                } else {
                    attachmentDraft.notice = ChatImageAttachment.budgetNotice()
                }
            } catch { attachmentDraft.notice = error.localizedDescription }
        }
        return true
    }

    private func rejectImageInputForCurrentModel() {
        // The newest attempt owns the single notice slot. Leaving an older
        // attachment error in place would make VoiceOver announce one fact
        // while sighted users keep seeing another.
        attachmentDraft.notice = nil
        photoCapabilityNotice.rejectImageInput(availability: photoAvailability, alias: alias)
        if let message = photoCapabilityNotice.message {
            VoiceOverAnnouncer.announce(message)
        }
    }

    /// The shared lifecycle gate for every path that would start a turn:
    /// Send, and the per-message Edit / Retry actions in the transcript.
    ///
    /// All of them ultimately call ``ChatViewModel/send(_:alias:)``, so
    /// all of them need the same answer to "is there a live model?".
    /// Returns `true` when the caller may proceed; when it returns
    /// `false` the attempt has already been acknowledged — the banner
    /// flashes and VoiceOver speaks the same sentence the Send tooltip
    /// carries, so a blocked action is never silent.
    ///
    /// Nothing is mutated on the blocked path. The draft still holds
    /// exactly what the user typed, and an edit-in-progress keeps its
    /// text, ready to go through the moment the model is up.
    @discardableResult
    private func acknowledgeIfNotReady() -> Bool {
        guard turnsAllowed else {
            blockedSendAttempts &+= 1
            VoiceOverAnnouncer.announce(readiness.sendTooltip)
            return false
        }
        return true
    }
}

/// The thinking text. A view of its own so that, while it is expanded and
/// growing, only this text is rebuilt.
private struct ReasoningText: View {
    let settled: String
    let live: (() -> String?)?

    var body: some View {
        Text(live?() ?? settled)
    }
}

/// Height of the answer being written, measured from its row.
@MainActor
@Observable
final class LiveAnswerMetrics {
    var height: CGFloat = 0
}

/// Everything in the transcript that has to run for each streamed token or
/// display frame: feeding the Markdown store, following the scroll position and
/// pacing the presentation.
///
/// It draws nothing. It exists so that these per-token reads belong to a leaf:
/// when ``ChatView`` read them itself, every token rebuilt all message rows,
/// the composer and the model picker.
private struct LiveTranscriptDriver: View {
    let viewModel: ChatViewModel
    let streamingMarkdown: StreamingMarkdownStore
    let liveAnswer: LiveAnswerMetrics
    @Binding var isPinnedToBottom: Bool
    let bottomResumeSlack: CGFloat
    let scrollToBottomRequest: Int
    let earlierRows: TranscriptScrollPositionProbe.EarlierRows
    @Binding var incrementalAssistantIDs: Set<UUID>

    var body: some View {
        let live = viewModel.streamingBody
        TranscriptScrollPositionProbe(
            isPinnedToBottom: $isPinnedToBottom,
            bottomResumeSlack: bottomResumeSlack,
            isStreaming: viewModel.isStreaming,
            streamingMessageID: live?.id,
            streamingContentLength: live?.text.utf8.count ?? 0,
            streamingAnswerHeight: liveAnswer.height,
            scrollToBottomRequest: scrollToBottomRequest,
            earlierRows: earlierRows
        )
        .background(PresentationClock(streamingMarkdown: streamingMarkdown))
        .onChange(of: live, initial: true) { previous, body in
            // The one place the raw accumulated string enters the
            // presentation buffer. The live row does not receive
            // this growing value; display frames release deltas to
            // its incremental Markdown document instead.
            if let body {
                if let previous, previous.id != body.id {
                    finish(previous)
                }
                if streamingMarkdown.documentMessageID != body.id {
                    incrementalAssistantIDs = [body.id]
                } else if !incrementalAssistantIDs.contains(body.id) {
                    incrementalAssistantIDs.insert(body.id)
                }
                streamingMarkdown.enqueue(id: body.id, text: body.text)
            } else if let previous {
                finish(previous)
            } else {
                streamingMarkdown.finish()
            }
        }
    }

    private func finish(_ body: ChatViewModel.StreamingBody) {
        streamingMarkdown.finish(
            id: body.id,
            finalText: viewModel.messages.first(where: { $0.id == body.id })?.content ?? body.text
        )
    }

    /// Reads the presentation buffer, which changes on every display frame.
    private struct PresentationClock: View {
        let streamingMarkdown: StreamingMarkdownStore

        var body: some View {
            StreamingPresentationDisplayLink(
                isActive: streamingMarkdown.isPresentationActive
            ) { duration in
                streamingMarkdown.advancePresentationFrame(duration: duration)
            }
        }
    }
}

/// One transcript row — a user prompt bubble, an assistant answer
/// (markdown + optional reasoning disclosure + stats/error captions),
/// or a neutral system note.
private struct MessageRow: View {
    let message: ChatMessage
    let isStreaming: Bool
    var isReadingFiles = false
    /// Tool-result rows keyed by the ``ToolCall.id`` they answer. Used to
    /// pair each dispatched call with its outcome inside this row.
    var toolResults: [String: ChatMessage] = [:]
    var ownerApprovals: [String: ChatViewModel.OwnerApproval] = [:]
    var onOwnerApproval: (String, Bool) -> Void = { _, _ in }
    var standingApproval: (ChatViewModel.OwnerApproval) -> ChatViewModel.StandingApproval? = { _ in nil }
    var onAlwaysAllow: (ChatViewModel.OwnerApproval) -> Void = { _ in }
    var onFolderSource: (ChatWireSource) async throws -> FolderSourcePreview = { _ in throw ChatTurnClientError.invalidResponse }
    @State private var sourcePresented = false
    @State private var sourcePreview: FolderSourcePreview?
    @State private var sourceError: String?

    /// The authoritative body is deliberately not part of `message` while it
    /// streams. This one-bit projection changes only when content first lands.
    var assistantHasContent: Bool? = nil
    /// Present for assistant rows that originated from a live stream. Keeping
    /// it after completion preserves the same incremental Markdown renderer.
    var streamingMarkdown: StreamingMarkdownStore? = nil
    /// Reads the thinking text while it is still being written.
    /// `message.reasoning` is only as fresh as the row's last rebuild.
    var liveReasoning: (() -> String?)? = nil
    var onEdit: (String) -> Bool = { _ in false }
    var onRetry: () -> Bool = { false }
    /// Whether Retry can actually start a turn right now. Mirrors the
    /// composer's Send gate so a dead button is never shown at full
    /// weight — see the call site in ``ChatView.transcriptRows``.
    var retryEnabled: Bool = true
    /// The one sentence explaining a disabled Retry. Same string the
    /// Send button uses, so both channels say the same thing.
    var retryTooltip: String = String(localized: "Retry response")
    var isCloudAnswer = false
    /// This turn's position among its alternatives, 1-based, or ``nil`` when
    /// it has none. Drives the `‹ 2/3 ›` switcher — absent means the control
    /// is not rendered at all, so a transcript that was never regenerated
    /// looks exactly as it did before branching shipped.
    var branchPosition: (index: Int, count: Int)? = nil
    /// Step to the previous / next alternative. The argument is the signed
    /// offset, so one callback covers both arrows.
    var onSelectBranch: (Int) -> Void = { _ in }
    /// Whether this reply is being read aloud, and how to start or stop that.
    var isBeingRead = false
    var onReadAloud: (String) -> Void = { _ in }
    /// How many turns deleting this message would remove, including
    /// everything on branches the user cannot currently see. ``nil`` disables
    /// the delete affordance entirely (the dev-snapshot harness and previews
    /// pass no handler).
    var deletionImpact: Int? = nil
    /// Delete this message and its whole subtree. Called only after the
    /// confirmation below is accepted.
    var onDelete: () -> Void = {}

    @State private var reasoningExpanded: Bool = false
    @State private var isEditing: Bool = false
    @State private var editDraft: String = ""
    @State private var copiedRecently: Bool = false
    @State private var selectTextPresented: Bool = false
    @State private var deleteConfirmationPresented: Bool = false
    @FocusState private var editFieldFocused: Bool

    var body: some View {
        Group {
            switch message.role {
            case .user:
                userBubble
            case .assistant:
                assistantBlock
            default:
                systemNote
            }
        }
        .sheet(isPresented: $selectTextPresented) {
            SelectTextSheet(text: SelectTextSheet.selectableText(for: selectableText))
        }
        .sheet(isPresented: $sourcePresented) {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text(message.ownerSource?.title ?? String(localized: "Saved passage")).font(.headline)
                    Spacer()
                    Button(String(localized: "Done")) { sourcePresented = false }
                        .buttonStyle(.rapidSecondary)
                        .keyboardShortcut(.cancelAction)
                        .accessibilityIdentifier("chat.sourcePreview.done")
                }
                Text(String(localized: "Saved with this answer. The original file may have changed."))
                    .font(.rapid(.caption)).foregroundStyle(.secondary)
                if let sourcePreview {
                    ScrollView { Text(sourcePreview.text).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
                    if sourcePreview.truncated { Text(String(localized: "Preview shortened.")).font(.rapid(.caption)) }
                } else if let sourceError { Text(sourceError).textSelection(.enabled) }
                else { ProgressView() }
            }
            .padding(20).frame(minWidth: 480, idealWidth: 640, minHeight: 280, idealHeight: 440)
            .background(RapidTheme.surfaceCanvas)
            .accessibilityIdentifier("Chat.SavedSourcePreview")
            .task {
                guard let source = message.ownerSource else { return }
                do { sourcePreview = try await onFolderSource(source) }
                catch { sourceError = String(localized: "Could not open this saved passage. Try again.") }
            }
        }
    }

    // MARK: User

    private var userBubble: some View {
        VStack(alignment: .trailing, spacing: RapidTheme.Space.xs) {
            HStack {
                Spacer(minLength: 40)
                if isEditing {
                    userEditor
                } else {
                    VStack(alignment: .leading, spacing: RapidTheme.Space.sm) {
                        if !message.fileAttachments.isEmpty {
                            VStack(alignment: .leading, spacing: RapidTheme.Space.xs) {
                                ForEach(message.fileAttachments) { attachment in
                                    HStack(spacing: RapidTheme.Space.sm) {
                                        Image(systemName: attachment.kind.systemImage)
                                            .font(.system(size: 13))
                                            .foregroundStyle(RapidTheme.userBubbleText.opacity(0.8))
                                            .frame(width: 20)
                                        VStack(alignment: .leading, spacing: 1) {
                                            Text(attachment.filename)
                                                .font(.rapid(.caption).weight(.medium))
                                                .lineLimit(1)
                                            Text(attachment.detailText)
                                                .font(.rapid(.caption2))
                                                .foregroundStyle(RapidTheme.userBubbleText.opacity(0.7))
                                                .lineLimit(1)
                                        }
                                    }
                                    .accessibilityElement(children: .combine)
                                    .accessibilityLabel(
                                        String(localized: "\(attachment.kind.displayName) file, \(attachment.filename), \(attachment.detailText)")
                                    )
                                }
                            }
                        }
                        if !message.imageAttachments.isEmpty {
                            LazyVGrid(
                                columns: [GridItem(.adaptive(minimum: 120, maximum: 220))],
                                spacing: RapidTheme.Space.sm
                            ) {
                                ForEach(message.imageAttachments) { attachment in
                                    if let image = NSImage(data: attachment.data) {
                                        Image(nsImage: image)
                                            .resizable()
                                            .scaledToFit()
                                            .frame(maxHeight: 240)
                                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                                            .accessibilityLabel(attachment.filename)
                                    }
                                }
                            }
                        }
                        if !message.content.isEmpty {
                            Text(message.content)
                                .textSelection(.enabled)
                                .foregroundStyle(RapidTheme.userBubbleText)
                        }
                    }
                        .padding(.horizontal, 14)
                        .padding(.vertical, 10)
                        .background(
                            RoundedRectangle(cornerRadius: RapidTheme.Radius.bubble, style: .continuous)
                                .fill(RapidTheme.userBubble)
                        )
                }
            }
            userActions
        }
        .frame(maxWidth: .infinity, alignment: .trailing)
    }

    /// Editor for a sent user message.
    ///
    /// The focus request lives HERE, on the editor, rather than on the
    /// enclosing bubble: a `.task(id: isEditing)` on the bubble runs in the
    /// same update that flips ``isEditing``, i.e. before this ``TextEditor``
    /// is in the responder chain, and a focus request made then is silently
    /// dropped — the editor opened unfocused and everything the user typed
    /// went to the chat composer instead (the same defect the sidebar's
    /// inline rename had). Attaching `.task` to the editor means it cannot run
    /// before the editor exists, and the yield defers the write to the next
    /// scheduling point so it lands after the update that installs the backing
    /// text view. (A yield is a scheduler hop, not a guaranteed runloop turn;
    /// it is empirically sufficient here and preferable to guessing at a
    /// sleep — same wording as ``SidebarView.renameField(_:)``.)
    private var userEditor: some View {
        TextEditor(text: $editDraft)
            .font(.rapid(.body))
            .foregroundStyle(RapidTheme.userBubbleText)
            .scrollContentBackground(.hidden)
            .focused($editFieldFocused)
            .accessibilityIdentifier(actionIdentifier("EditField"))
            .task {
                await Task.yield()
                guard !Task.isCancelled else { return }
                editFieldFocused = true
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .frame(minWidth: 240, idealWidth: 420, maxWidth: 560, minHeight: 72, maxHeight: 160)
            .background(
                RoundedRectangle(cornerRadius: RapidTheme.Radius.bubble, style: .continuous)
                    .fill(RapidTheme.userBubble)
            )
            .overlay(
                RoundedRectangle(cornerRadius: RapidTheme.Radius.bubble, style: .continuous)
                    .stroke(RapidTheme.utilityActionHover.opacity(0.7), lineWidth: 1)
            )
    }

    /// Accessibility identifier for one of this row's action buttons.
    ///
    /// Two things it deliberately is NOT: the SF Symbol name (which is what
    /// these buttons leaked before — `doc.on.doc`, `pencil`,
    /// `arrow.clockwise`, all of which change the moment the glyph does),
    /// and the button's spoken label (localizable copy). The action half is
    /// a fixed English key; the message id makes it addressable in a
    /// transcript where every row offers the same actions.
    private func actionIdentifier(_ action: String) -> String {
        "ChatView.Message.\(action).\(message.id.uuidString)"
    }

    @ViewBuilder
    private var userActions: some View {
        HStack(spacing: 2) {
            if isEditing {
                QuietIconButton(
                    symbol: "xmark",
                    label: String(localized: "Cancel editing"),
                    size: RapidTheme.ControlHeight.mini
                ) {
                    cancelEditing()
                }
                .accessibilityIdentifier(actionIdentifier("CancelEdit"))
                QuietIconButton(
                    symbol: "checkmark",
                    label: String(localized: "Save edited message"),
                    size: RapidTheme.ControlHeight.mini
                ) {
                    saveEditing()
                }
                .disabled(
                    isStreaming
                        || (
                            editDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                && message.imageAttachments.isEmpty
                                && message.fileAttachments.isEmpty
                        )
                )
                .accessibilityIdentifier(actionIdentifier("SaveEdit"))
            } else {
                // Editing a prompt branches too, so the same switcher applies
                // here — it is what makes the pre-edit wording reachable.
                branchSwitcher
                copyButton(text: message.content, label: String(localized: "Copy message"))
                selectTextButton(text: message.content)
                QuietIconButton(
                    symbol: "pencil",
                    label: String(localized: "Edit message"),
                    size: RapidTheme.ControlHeight.mini
                ) {
                    editDraft = message.content
                    isEditing = true
                }
                .disabled(isStreaming)
                .accessibilityIdentifier(actionIdentifier("Edit"))
                deleteButton
            }
        }
    }

    private func cancelEditing() {
        editFieldFocused = false
        editDraft = message.content
        isEditing = false
    }

    private func saveEditing() {
        guard onEdit(editDraft) else { return }
        editFieldFocused = false
        isEditing = false
    }

    @ViewBuilder
    private func copyButton(text: String, label: String) -> some View {
        QuietIconButton(
            symbol: copiedRecently ? "checkmark" : "doc.on.doc",
            label: label,
            tint: copiedRecently ? RapidTheme.utilityActionSuccess : nil,
            size: RapidTheme.ControlHeight.mini
        ) {
            copySanitizedToPasteboard(text)
            copiedRecently = true
        }
        .disabled(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        .accessibilityIdentifier(actionIdentifier("Copy"))
        .task(id: copiedRecently) {
            guard copiedRecently else { return }
            try? await Task.sleep(nanoseconds: 1_200_000_000)
            guard !Task.isCancelled else { return }
            copiedRecently = false
        }
    }

    @ViewBuilder
    private func selectTextButton(text: String) -> some View {
        QuietIconButton(
            symbol: "text.cursor",
            label: String(localized: "Select text"),
            size: RapidTheme.ControlHeight.mini
        ) {
            selectTextPresented = true
        }
        .disabled(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        .accessibilityIdentifier(actionIdentifier("SelectText"))
    }

    // MARK: Assistant

    private var assistantBlock: some View {
        VStack(alignment: .leading, spacing: 8) {
            if !message.reasoning.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                reasoningDisclosure
            }
            if message.toolCallArtifactSuppressed {
                // The model tried to call a tool and the parser couldn't read
                // the request. Show the quiet explainer instead of dumping the
                // raw envelope syntax at the user.
                //
                // When the turn ANSWERED and then trailed off into an
                // envelope, the answer is kept and only the tail is replaced:
                // dropping 5 kB of real prose to show a one-line caption
                // would be a worse outcome than the raw syntax was.
                if let prose = ChatMessage.proseAboveSuppressedToolCallArtifact(
                    content: message.content
                ) {
                    TextKitMarkdownView(content: prose)
                }
                Text(ChatMessage.toolCallArtifactSuppressedCaptionCopy)
                    .font(.rapid(.footnote))
                    .foregroundStyle(.secondary)
            } else if hasAssistantContent {
                if let streamingMarkdown {
                    // The same child remains mounted when status changes from
                    // streaming to complete. Its final mutable tail is
                    // committed in place; actions and stats appear below it
                    // without replacing or remeasuring the Markdown renderer.
                    StreamingTextKitMarkdownView(
                        store: streamingMarkdown,
                        messageID: message.id
                    )
                } else {
                    TextKitMarkdownView(content: message.content)
                }
            } else if let caption = toolDispatchCaption {
                Text(caption)
                    .font(.rapid(.footnote))
                    .foregroundStyle(.secondary)
            } else if showTypingIndicator {
                typingIndicator
            }
            if let calls = message.toolCalls, !calls.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(calls) { call in
                        ToolCallChip(call: call, result: toolResults[call.id], approval: ownerApprovals[call.id], onApproval: onOwnerApproval,
                                     standing: ownerApprovals[call.id].flatMap(standingApproval), onAlwaysAllow: onAlwaysAllow)
                    }
                }
            }
            if message.toolNotCalledFlagged {
                Text(ChatMessage.toolNotCalledCaptionCopy)
                    .font(.rapid(.footnote))
                    .foregroundStyle(.secondary)
                    .accessibilityLabel(ChatMessage.toolNotCalledCaptionAccessibilityLabel)
            }
            if message.status == .failed {
                failureCaption
            } else if let hint = softCaption {
                Text(hint)
                    .font(.rapid(.footnote))
                    .foregroundStyle(.secondary)
            }
            if message.contentTruncated {
                Text(isCloudAnswer
                    ? String(localized: "The answer reached its length limit. Ask it to continue.")
                    : ChatMessage.lengthTruncationBadgeCopy)
                    .font(.rapid(.footnote))
                    .foregroundStyle(.secondary)
            }
            if isCloudAnswer {
                Label(String(localized: "Cloud"), systemImage: "cloud")
                    .font(.rapid(.caption))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("Chat.Cloud.AnswerMark")
            } else if let stats = statsCaption {
                Text(stats)
                    .font(.rapid(.caption))
                    .foregroundStyle(.tertiary)
            }
            if let metrics = message.generationMetrics {
                DisclosureGroup(String(localized: "Generation details")) {
                    Text(metrics.detailText).font(.rapid(.caption)).textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .accessibilityIdentifier("Chat.GenerationDetails")
                .font(.rapid(.caption)).foregroundStyle(.secondary)
            }
            if showsAssistantActions {
                assistantActions
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var hasAssistantContent: Bool {
        assistantHasContent ?? !message.content.isEmpty
    }

    /// "Calling web_search…" filler for the window between a tool_calls
    /// envelope landing with no preamble prose and the result coming back.
    /// Clears itself once every dispatched call has a result — the chips then
    /// tell the whole story.
    private var toolDispatchCaption: String? {
        ChatMessage.toolDispatchPlaceholderCaption(
            content: message.content,
            reasoning: message.reasoning,
            toolCalls: message.toolCalls,
            settledToolCallIDs: Set(toolResults.keys)
        )
    }

    /// Remove this turn and everything under it.
    ///
    /// Hidden unless a handler was supplied. Confirmed first, and the dialog
    /// states the real cost: deleting one visible bubble takes its whole
    /// subtree, which after a few regenerations includes answers sitting on
    /// branches the user cannot currently see.
    @ViewBuilder
    private var deleteButton: some View {
        if let impact = deletionImpact, impact > 0 {
            QuietIconButton(
                symbol: "trash",
                label: String(localized: "Delete message"),
                help: String(localized: "Delete message"),
                size: RapidTheme.ControlHeight.mini
            ) {
                deleteConfirmationPresented = true
            }
            .disabled(isStreaming)
            .accessibilityIdentifier(actionIdentifier("Delete"))
            // ``confirmationDialog`` over ``alert`` so the cancel-role button
            // is Return-bound — same choice, and the same empirically-verified
            // AXIdentifier survival through AppKit's re-hosting, as the
            // delete-conversation dialog in ``SidebarView``.
            .confirmationDialog(
                ChatViewModel.deleteConfirmationTitle(turnCount: impact),
                isPresented: $deleteConfirmationPresented,
                titleVisibility: .visible
            ) {
                Button("Delete", role: .destructive) {
                    onDelete()
                    deleteConfirmationPresented = false
                }
                .accessibilityIdentifier(actionIdentifier("DeleteConfirm"))
                Button("Keep", role: .cancel) {
                    deleteConfirmationPresented = false
                }
                .accessibilityIdentifier(actionIdentifier("DeleteKeep"))
            } message: {
                Text("This can't be undone.")
            }
        }
    }

    private var assistantActions: some View {
        HStack(spacing: 2) {
            branchSwitcher
            copyButton(text: assistantCopyText, label: String(localized: "Copy response"))
            selectTextButton(text: assistantCopyText)
            readAloudButton
            QuietIconButton(
                symbol: "arrow.clockwise",
                label: String(localized: "Retry response"),
                help: retryEnabled ? String(localized: "Retry response") : retryTooltip,
                size: RapidTheme.ControlHeight.mini
            ) {
                _ = onRetry()
            }
            .disabled(isStreaming || !retryEnabled)
            .accessibilityHint(retryEnabled ? "" : retryTooltip)
            .accessibilityIdentifier(actionIdentifier("Retry"))
            deleteButton
        }
    }

    private var readAloudButton: some View {
        QuietIconButton(
            symbol: isBeingRead ? "stop.fill" : "speaker.wave.2",
            label: isBeingRead ? String(localized: "Stop reading") : String(localized: "Read aloud"),
            size: RapidTheme.ControlHeight.mini
        ) {
            onReadAloud(assistantCopyText)
        }
        .disabled(assistantCopyText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        .accessibilityIdentifier(actionIdentifier("ReadAloud"))
    }

    /// `‹ 2/3 ›` — steps between the alternative answers at this point in the
    /// conversation.
    ///
    /// Rendered ONLY when this turn actually has alternatives. A permanent
    /// `‹ 1/1 ›` on every row would be noise on the overwhelmingly common
    /// path, and its arrows would be dead: the affordance appearing is itself
    /// the signal that a regeneration is recoverable.
    ///
    /// Arrows are bounded, not wrapping, and each is disabled at its end of
    /// the group so the control never looks live while doing nothing.
    @ViewBuilder
    private var branchSwitcher: some View {
        // Suppressed on a tool-dispatch row. Every row of one logical answer
        // now resolves to the same fork, so without this the control would
        // render twice for a tool round-trip — once on the "Calling
        // web_search…" row and again on the answer that follows it. The answer
        // is the one the user reads, so the dispatch row yields.
        //
        // Keyed on the dispatch SHAPE, not on ``showsAssistantActions``: that
        // property lets a dispatch row through as soon as it carries prose of
        // its own ("Let me look that up…" + tool_calls), which is exactly the
        // case where both `n/m` controls appeared.
        if let branch = branchPosition, !isToolDispatchRow {
            // "Response" on an assistant row, "Version" on a user one — the
            // alternatives under a prompt are rewordings of what the user
            // said, not answers.
            // Whole phrases per role, not a spliced noun: a translator
            // cannot inflect a fragment.
            let isUserRow = message.role == .user
            let previousLabel = isUserRow
                ? String(localized: "Previous version")
                : String(localized: "Previous response")
            let nextLabel = isUserRow
                ? String(localized: "Next version")
                : String(localized: "Next response")
            let positionLabel = isUserRow
                ? String(localized: "Version \(branch.index) of \(branch.count)")
                : String(localized: "Response \(branch.index) of \(branch.count)")
            HStack(spacing: 1) {
                QuietIconButton(
                    symbol: "chevron.left",
                    label: previousLabel,
                    help: previousLabel,
                    size: RapidTheme.ControlHeight.mini
                ) {
                    onSelectBranch(-1)
                }
                // Disabled mid-stream for the same reason the view model
                // refuses the switch: the in-flight turn writes by index into
                // the visible transcript, so swapping it underneath would
                // land tokens in the branch the user just left.
                .disabled(isStreaming || branch.index <= 1)
                .accessibilityIdentifier(actionIdentifier("PreviousBranch"))

                Text("\(branch.index)/\(branch.count)")
                    .font(.rapid(.caption2))
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
                    // One label for the pair: VoiceOver reads "Response 2 of
                    // 3" instead of spelling out a bare fraction between two
                    // unexplained chevrons.
                    .accessibilityLabel(positionLabel)
                    .accessibilityIdentifier(actionIdentifier("BranchPosition"))

                QuietIconButton(
                    symbol: "chevron.right",
                    label: nextLabel,
                    help: nextLabel,
                    size: RapidTheme.ControlHeight.mini
                ) {
                    onSelectBranch(1)
                }
                .disabled(isStreaming || branch.index >= branch.count)
                .accessibilityIdentifier(actionIdentifier("NextBranch"))
            }
        }
    }

    /// Whether this assistant row is a finished ANSWER the user can copy
    /// or regenerate — as opposed to a mid-turn tool dispatch.
    ///
    /// A tool round-trip writes two assistant rows into the transcript:
    /// the one that requested the tool (prose empty, ``toolCalls``
    /// populated, and the chips rendered under it), then the one that
    /// reads the results and actually answers. Rendering the action row
    /// under BOTH put a stray copy/retry pair between the weather chip
    /// and the sentence it produced — pointing at nothing the user
    /// thinks of as a response, since the visible answer is the row
    /// below. Copy would have yielded the empty string, and Retry would
    /// have rewound the same user turn the second row's Retry already
    /// covers.
    ///
    /// Keyed on the tool-dispatch shape rather than "is the last row" so
    /// it holds for every round of a multi-round turn, and for a row
    /// still streaming its follow-up prose.
    /// Whether this row is an assistant turn that DISPATCHED tools, as
    /// opposed to a prompt, a tool result, or an answer.
    ///
    /// Deliberately independent of whether the row also carries prose: a
    /// model is free to narrate before it calls ("Let me check the
    /// weather…"), and that row is still mid-turn plumbing rather than the
    /// answer the branch switcher belongs on.
    private var isToolDispatchRow: Bool {
        guard message.role == .assistant else { return false }
        guard let calls = message.toolCalls else { return false }
        return !calls.isEmpty
    }

    private var showsAssistantActions: Bool {
        // Not until the answer is finished. Copy and Select Text would hand
        // back a half-written response, and Retry was already dead here (it
        // carries `.disabled(isStreaming …)`) — a row of controls that either
        // lie about what they will give you or visibly do nothing is worse
        // than no row at all. ChatGPT gates the same way: its
        // `MessageRowInlineActionsPart` carries both a `streaming` flag and a
        // `streamingAppearanceDelay`.
        //
        // Keyed on THIS message's `status`, not the view model's
        // `isStreaming`: the latter is true for the whole transcript while the
        // last answer arrives, so it would also strip the actions from every
        // earlier, settled message.
        guard message.status != .streaming else { return false }
        guard let calls = message.toolCalls, !calls.isEmpty else { return true }
        return !message.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var assistantCopyText: String {
        message.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? message.reasoning
            : message.content
    }


    private var selectableText: String {
        message.role == .assistant ? assistantCopyText : message.content
    }

    private var reasoningDisclosure: some View {
        DisclosureGroup(isExpanded: $reasoningExpanded) {
            ReasoningText(settled: message.reasoning, live: liveReasoning)
                .font(.rapid(.callout))
                .foregroundStyle(.secondary)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        } label: {
            HStack(spacing: RapidTheme.Space.xs) {
                Label(message.reasoningTruncated ? String(localized: "Thinking trace (cut off)") : reasoningTitle,
                      systemImage: "brain")
                if reasoningInProgress {
                    ProgressView()
                        .controlSize(.mini)
                        .accessibilityHidden(true)
                }
            }
                .font(.rapid(.caption).weight(.medium))
                .foregroundStyle(.secondary)
                .accessibilityElement(children: .combine)
                .accessibilityLabel(reasoningAccessibilityLabel)
        }
        .accessibilityIdentifier(actionIdentifier("ReasoningDisclosure"))
        .onAppear {
            // Auto-expand a truncated reasoning-only turn so the user
            // sees the partial trace instead of an empty bubble.
            if message.reasoningTruncated { reasoningExpanded = true }
        }
    }

    /// A reasoning trace can begin well before answer tokens arrive. Keeping
    /// its disclosure label static during that interval made a healthy stream
    /// look frozen. Key this to the ROW's status (not the view model's global
    /// streaming flag) so completed history never keeps animating while a
    /// later turn is running.
    private var reasoningInProgress: Bool {
        message.status == .streaming && !message.reasoningTruncated
    }

    private var reasoningTitle: String {
        reasoningInProgress ? String(localized: "Reasoning…") : String(localized: "Reasoning")
    }

    private var reasoningAccessibilityLabel: String {
        if message.reasoningTruncated { return String(localized: "Thinking trace, cut off") }
        return reasoningInProgress ? String(localized: "Reasoning in progress") : String(localized: "Reasoning")
    }

    private var showTypingIndicator: Bool {
        message.status == .streaming
            && message.reasoning.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var typingIndicator: some View {
        HStack(spacing: 6) {
            ProgressView().controlSize(.small)
            if isReadingFiles {
                Text("Reading the file…")
                    .font(.rapid(.footnote))
                    .foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 2)
    }

    private var failureCaption: some View {
        Text(message.errorMessage ?? String(localized: "The model couldn't complete that request."))
            .font(.rapid(.footnote))
            .foregroundStyle(failureCaptionTint)
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// A cooperative ``.notice`` — a model swap that superseded the request —
    /// is not a fault, so it must not wear the red error lane. Tint it
    /// secondary, the same way the tool-failure chip does for a notice; genuine
    /// failures stay on ``statusError``.
    private var failureCaptionTint: Color {
        if message.failureKind?.severity == .notice { return .secondary }
        return RapidTheme.statusError
    }

    /// A ``.complete`` row can still carry a soft, non-error caption —
    /// the "Stopped." footer or the reasoning-only-truncated hint.
    private var softCaption: String? {
        guard message.status == .complete, let msg = message.errorMessage else { return nil }
        return msg == ChatMessage.stoppedMarker ? String(localized: "Stopped.") : msg
    }

    /// "131 tok/s · 0.7 s to first token · 2.4 s".
    ///
    /// The rate covers generation only; time-to-first-token is named
    /// separately rather than being silently blended into it, so a slow
    /// prefill reads as a slow prefill instead of a slow model.
    private var statsCaption: String? {
        guard message.status == .complete, let stats = message.stats else { return nil }
        var parts: [String] = []
        if let reported = stats.reportedTokensPerSecond {
            parts.append("\(AssistantStatsFormatter.formatTPS(reported)) tok/s")
        } else if let estimated = stats.estimatedTokensPerSecond {
            parts.append("~\(AssistantStatsFormatter.formatTPS(estimated)) tok/s")
        }
        // ``validTimeToFirstToken``, not the raw field — the same value the
        // rate arithmetic accepted. A TTFT at or past the end of the turn
        // is rejected there, and rendering it here anyway would print
        // "1.2 s to first token · 1.0 s".
        if let ttft = stats.validTimeToFirstToken {
            parts.append(String(localized: "\(AssistantStatsFormatter.formatElapsed(ttft)) to first token"))
        }
        parts.append(AssistantStatsFormatter.formatElapsed(stats.elapsedSeconds))
        return parts.joined(separator: " · ")
    }

    // MARK: System

    private var systemNote: some View {
        Group {
            if let source = message.ownerSource, let url = source.url.flatMap(URL.init(string:)) {
                Link(destination: url) {
                    Label("[\(source.sourceID)] \(source.title)", systemImage: "link")
                        .lineLimit(2).multilineTextAlignment(.leading)
                }
                .help(url.absoluteString)
                .accessibilityIdentifier("Chat.WebSource.\(source.sourceID)")
            } else if let source = message.ownerSource {
                Button {
                    sourcePreview = nil; sourceError = nil; sourcePresented = true
                } label: {
                    Label("[\(source.sourceID.split(separator: ":").last.map(String.init) ?? "?")] \(source.title)", systemImage: "doc.text.magnifyingglass")
                        .lineLimit(2).multilineTextAlignment(.leading)
                }
                .buttonStyle(.plain)
                .help(String(localized: "Open the passage saved with this answer"))
                .accessibilityIdentifier("Chat.SavedSource.\(source.sourceID)")
            } else { Text(message.content) }
        }
        .font(.rapid(.footnote))
        .foregroundStyle(.secondary)
        .frame(maxWidth: .infinity, alignment: message.ownerSource == nil ? .center : .leading)
    }
}

/// Measures an approval preview at its collapsed and full heights.
private struct OwnerPreviewHeightKey: PreferenceKey {
    static let defaultValue: [String: CGFloat] = [:]
    static func reduce(value: inout [String: CGFloat], nextValue: () -> [String: CGFloat]) { value.merge(nextValue(), uniquingKeysWith: { _, new in new }) }
}

/// One dispatched tool call, with its arguments and (once it lands) its
/// result behind a disclosure. Expanded while the tool is still running so
/// the user sees what is happening; auto-collapses on success so a long
/// transcript stays skimmable. Clarifications also collapse; other failures
/// stay expanded because the error detail is the useful part.
private struct ToolCallChip: View {
    let call: ToolCall
    let result: ChatMessage?
    var approval: ChatViewModel.OwnerApproval? = nil
    var onApproval: (String, Bool) -> Void = { _, _ in }
    var standing: ChatViewModel.StandingApproval? = nil
    var onAlwaysAllow: (ChatViewModel.OwnerApproval) -> Void = { _ in }

    /// Deep-link channel into Settings. Optional so the chip still renders in
    /// any host that hasn't injected the router (previews, snapshot harness) —
    /// the non-optional form traps at lookup time. Absence also suppresses the
    /// inline button entirely; see ``FailureDiagnosis.inlineToolCardAction``.
    @Environment(SettingsRouter.self) private var settingsRouter: SettingsRouter?
    /// ``openWindow(id: "settings")``, NOT ``@Environment(\.openSettings)``.
    /// This app has no SwiftUI ``Settings`` scene — it declares a real
    /// ``Window("Settings", id: "settings")`` so the tray item can reach it
    /// (see ``RapidApp``), and ``OpenSettingsAction`` against a missing
    /// ``Settings`` scene is a silent no-op. ⌘, and the tray's "Settings…"
    /// item both go through ``openWindow`` for the same reason.
    @Environment(\.openWindow) private var openWindow

    /// Manual override. Tracks the user's last toggle so a click always wins
    /// over the auto-collapse-on-success rule; without it, expanding a
    /// completed chip would be silently re-collapsed on the next body pass.
    @State private var userToggled: Bool = false
    @State private var manualExpanded: Bool = false
    @State private var fullApprovalPreview = false
    @State private var previewHeights: [String: CGFloat] = [:]

    private var expanded: Bool {
        if userToggled { return manualExpanded }
        return FailureDiagnosis.toolCardStartsExpanded(
            resultStatus: result?.status,
            diagnosis: failureDiagnosis
        )
    }

    /// Pretty-printed if the model emitted real JSON, sanitised raw string if
    /// not — smaller models occasionally drop unparseable junk in here.
    private var prettyArguments: String {
        let raw = call.function.arguments
        guard !raw.isEmpty else { return String(localized: "(no arguments)") }
        guard let data = raw.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data),
              let pretty = try? JSONSerialization.data(
                withJSONObject: obj,
                options: [.prettyPrinted, .sortedKeys]
              ),
              let str = String(data: pretty, encoding: .utf8) else {
            return ChatTextSanitizer.sanitizeForDisplay(raw)
        }
        return ChatTextSanitizer.sanitizeForDisplay(str)
    }

    /// Stable diagnosis for a failed result. ``nil`` while the tool is still
    /// running or when it succeeded.
    ///
    /// A tool the USER declined lands here too — it produced nothing, so it is
    /// still ``.failed`` for every purpose that asks "did this tool deliver a
    /// result?" (notably ``ChatViewModel.turnHadSuccessfulTool``). What the
    /// diagnosis's ``FailureDiagnosis/severity`` changes is only how the chip
    /// PAINTS it, and whether it offers a button — see ``inlineAction``.
    private var failureDiagnosis: FailureDiagnosis? {
        guard let result, result.status == .failed else { return nil }
        return result.toolFailureDiagnosis(toolName: call.function.name)
    }

    /// A failed result renders its stable diagnosis, never the raw tool
    /// payload — that stays in the model's context, not on screen.
    private var resultBody: String? {
        guard let result else { return nil }
        if let failureDiagnosis { return failureDiagnosis.message }
        return ChatTextSanitizer.sanitizeForDisplay(result.content)
    }

    /// The one recovery action the chip offers inline, or nil for no button.
    /// Policy lives in ``FailureDiagnosis`` so it can be pinned by a test —
    /// this view is private and a SwiftUI body isn't reachable from the suite.
    private var inlineAction: FailureDiagnosis.Action? {
        FailureDiagnosis.inlineToolCardAction(
            for: failureDiagnosis,
            canRouteToSettings: settingsRouter != nil
        )
    }

    private func perform(_ action: FailureDiagnosis.Action) {
        switch action {
        case .openWebSearchSettings:
            // Order matters: the router field must be set BEFORE the window
            // opens. ``SettingsView`` consumes it from ``.onAppear`` (first
            // open of the session) and ``.onChange`` (already-open window
            // being re-focused); setting it after the open would race the
            // ``.onAppear`` read and land the user on the last-used tab.
            // ``route`` owns that ordering and the tab choice; the same call
            // ``QuickstartView`` uses for its deep-links.
            settingsRouter?.route(action) { openWindow(id: "settings") }
        case .retry, .restart, .openModelManagement, .switchDownloadSource:
            break
        }
    }

    private var statusIcon: String {
        guard result != nil else { return "ellipsis.circle" }
        guard let failureDiagnosis else { return "checkmark.circle.fill" }
        if failureDiagnosis.kind == .needsClarification { return "questionmark.circle" }
        if failureDiagnosis.severity == .notice { return "hand.raised" }
        if failureDiagnosis.kind == .browsePageTooLarge { return "exclamationmark.triangle.fill" }
        return "exclamationmark.octagon.fill"
    }

    private var statusColor: Color {
        guard result != nil else { return .secondary }
        guard let failureDiagnosis else { return .green }
        if failureDiagnosis.severity == .notice { return .secondary }
        if failureDiagnosis.kind == .browsePageTooLarge { return .orange }
        return RapidTheme.statusError
    }

    /// Red is reserved for something that actually went wrong. A decline reads
    /// in the same quiet secondary tone the transcript uses for its other
    /// "this ended early, and that's fine" footers (e.g. "Stopped.").
    private var resultBodyColor: Color {
        guard let failureDiagnosis else { return .secondary }
        if failureDiagnosis.severity == .notice { return .secondary }
        if failureDiagnosis.kind == .browsePageTooLarge { return .orange }
        return RapidTheme.statusError
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                userToggled = true
                manualExpanded = !expanded
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: "wrench.and.screwdriver.fill")
                        .font(.system(size: 11))
                        .foregroundStyle(RapidTheme.brand)
                    Text(ChatTextSanitizer.sanitizeForDisplay(call.function.name))
                        .font(.rapid(size: 12, weight: .medium, design: .monospaced))
                    Spacer(minLength: 0)
                    Image(systemName: statusIcon)
                        .font(.system(size: 11))
                        .foregroundStyle(statusColor)
                    Image(systemName: expanded ? "chevron.up" : "chevron.down")
                        .font(.system(size: 10))
                        .foregroundStyle(.tertiary)
                }
                .padding(.vertical, 6)
                .padding(.horizontal, 10)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(String(localized: "Tool call \(call.function.name)"))
            .accessibilityIdentifier("ToolCallChip.Toggle.\(call.id)")

            if let approval {
                VStack(alignment: .leading, spacing: 6) {
                    Text(ChatTextSanitizer.sanitizeForDisplay(approval.title))
                        .font(.rapid(size: 12, weight: .medium))
                    Text(ChatTextSanitizer.sanitizeForDisplay(approval.summary))
                        .font(.rapid(size: 11))
                        .accessibilityIdentifier("OwnerApproval.Summary.\(approval.opID)")
                    if !approval.preview.isEmpty {
                        let preview = ChatTextSanitizer.sanitizeForDisplay(approval.preview)
                        Text(preview)
                            .font(.rapid(size: 11, design: .monospaced))
                            .lineLimit(fullApprovalPreview ? nil : 12)
                            .truncationMode(.tail)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background {
                                VStack(spacing: 0) {
                                    Text(preview).lineLimit(12).fixedSize(horizontal: false, vertical: true)
                                        .background(GeometryReader { Color.clear.preference(key: OwnerPreviewHeightKey.self, value: ["limited": $0.size.height]) })
                                    Text(preview).fixedSize(horizontal: false, vertical: true)
                                        .background(GeometryReader { Color.clear.preference(key: OwnerPreviewHeightKey.self, value: ["full": $0.size.height]) })
                                }
                                .font(.rapid(size: 11, design: .monospaced))
                                .fixedSize(horizontal: false, vertical: true)
                                .hidden()
                                .accessibilityHidden(true)
                            }
                            .onPreferenceChange(OwnerPreviewHeightKey.self) { previewHeights = $0 }
                        if (previewHeights["full"] ?? 0) > (previewHeights["limited"] ?? 0) + 0.5 {
                            Button(fullApprovalPreview ? String(localized: "Show less") : String(localized: "Show full preview")) { fullApprovalPreview.toggle() }
                                .accessibilityIdentifier("OwnerApproval.Expand.\(approval.opID)")
                        }
                    }
                }
                .padding(.horizontal, 10)
                .padding(.bottom, 8)
                HStack(spacing: 8) {
                    if approval.unavailable {
                        Text("Approval expired").font(.rapid(size: 11)).foregroundStyle(.secondary)
                    }
                    Button("Allow") { onApproval(approval.opID, true) }
                        .accessibilityLabel(String(localized: "Allow \(call.function.name)"))
                        .accessibilityIdentifier("OwnerApproval.Allow.\(approval.opID)")
                    if standing != nil {
                        Button("Always allow") { onAlwaysAllow(approval) }
                            .accessibilityIdentifier("OwnerApproval.AlwaysAllow.\(approval.opID)")
                    }
                    Button("Deny") { onApproval(approval.opID, false) }
                        .accessibilityLabel(String(localized: "Deny \(call.function.name)"))
                        .accessibilityIdentifier("OwnerApproval.Deny.\(approval.opID)")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(approval.unavailable)
                .padding(.horizontal, 10)
                .padding(.bottom, 8)
                if let standing, !approval.unavailable {
                    Group {
                        switch standing {
                        case .webPages: Text("Always allow applies to all future public web pages. You can turn it off in Settings → Tools.")
                        case .connectorTool: Text("Always allow applies to this tool only. You can review and revoke it in Settings → Experimental.")
                        }
                    }
                    .font(.rapid(size: 11))
                    .foregroundStyle(.secondary)
                    .padding(.horizontal, 10)
                    .padding(.bottom, 8)
                }
            }
            if expanded {
                VStack(alignment: .leading, spacing: 6) {
                    Divider()
                    // Captioned, because an expanded failure chip shows the
                    // model's own arguments — sometimes invented keys the app
                    // has never heard of. Unlabelled monospaced JSON under a
                    // red error reads as Rapid's output and sends the user
                    // hunting for a setting to fix (0.14.1 mini dogfood).
                    Text("Requested by the model")
                        .font(.rapid(size: 10, weight: .medium))
                        .foregroundStyle(.tertiary)
                        .textCase(.uppercase)
                    Text(prettyArguments)
                        .font(.rapid(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    if let body = resultBody {
                        Divider()
                        Text(body)
                            .font(.rapid(size: 11, design: .monospaced))
                            .foregroundStyle(resultBodyColor)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    if let action = inlineAction {
                        Button {
                            perform(action)
                        } label: {
                            Label(action.title, systemImage: action.systemImage)
                        }
                        .buttonStyle(.link)
                        .font(.rapid(size: 11))
                        .accessibilityIdentifier("ToolCallChip.\(action.rawValue)")
                    }
                }
                .padding(.horizontal, 10)
                .padding(.bottom, 8)
            }
        }
        .background(
            RoundedRectangle(cornerRadius: RapidTheme.Radius.input, style: .continuous)
                .fill(RapidTheme.surfaceRaised)
        )
        .overlay(
            RoundedRectangle(cornerRadius: RapidTheme.Radius.input, style: .continuous)
                .strokeBorder(RapidTheme.hairline, lineWidth: 1)
        )
    }
}

/// The chat/image compose text editor: an autosizing NSTextView with a
/// placeholder, ⏎-to-submit and Esc-to-cancel. Shared by ChatView and
/// ImagesView so both tabs get an identical input field.
struct ComposeField: View {
    @Binding var text: String
    /// Resets conversation state in place, preserving the accessibility element.
    var conversationIdentity: AnyHashable? = nil
    /// Counter the parent bumps when it wants the editor to grab
    /// keyboard focus. See ``ChatView.composeFocusToken``.
    var focusToken: Int
    /// True while the chat view's ViewModel is mid-stream. Forwarded
    /// to ``ComposeTextEditor`` so its ``cancelOperation:`` handler
    /// (Esc) can stop the stream instead of being swallowed.
    var isStreaming: Bool
    /// Greyed text shown when the editor is empty. Defaults to
    /// "Send a message…" (the v0.4 copy); ChatView swaps in
    /// "Model is loading…" while the not-ready gate is active so a
    /// user who clicks into the empty editor sees the WHY before
    /// they type a single character (cycle-13 P3).
    var placeholder: String = String(localized: "Send a message…")
    var onSubmit: () -> Void
    /// Called when the user presses Esc while a stream is in flight.
    /// No-op (returns control to AppKit's default Esc handling)
    /// when nothing is streaming.
    var onCancel: () -> Void
    var onPasteAttachments: () -> Bool = { false }
    var onDropAttachments: (([URL]) -> Bool)?
    /// An input method started pre-edit text, which ``text`` does not show yet.
    var onComposingBegan: () -> Void = {}
    /// Resolves the text of the last user message in the active
    /// session, or ``nil`` when there's nothing to recall. Bound to
    /// the Up-arrow-in-empty-compose recall affordance (Claude /
    /// Raycast convention). Default ``{ nil }`` so existing call
    /// sites that don't wire it stay quiet.
    var onRecallLastUser: () -> String? = { nil }
    /// Accessibility identity forwarded to the underlying ``NSTextView``.
    /// Defaults to the chat compose field; the Images tab overrides it so the
    /// two surfaces are distinguishable to VoiceOver and to automation.
    var axIdentifier: String = AutosizingTextView.composeAccessibilityIdentifier
    var axLabel: String = AutosizingTextView.composeAccessibilityLabel
    var axRoleDescription: String = AutosizingTextView.composeAccessibilityRoleDescription

    /// One text line + the editor's vertical inset. Floor for the
    /// field so a single line never collapses below a tappable row.
    private let minHeight: CGFloat = 22
    /// Growth ceiling. Past this the editor scrolls internally instead
    /// of pushing the whole window around.
    private let maxHeight: CGFloat = 120

    /// Measured content height reported by the NSTextView, clamped to
    /// ``[minHeight, maxHeight]``. This is THE height of the field —
    /// no reliance on intrinsic sizing (which previously let the
    /// NSTextView balloon to a giant centred textarea).
    @State private var contentHeight: CGFloat = 22

    /// True while an input method is showing pre-edit text. ``text`` is
    /// empty for that whole phase, so this is what keeps the placeholder
    /// from rendering underneath a half-typed pinyin / kana run.
    @State private var isComposing = false

    var body: some View {
        // v0.5 (Phase 5b): explicit height. The editor measures its own
        // text and reports it; we clamp and apply it via `.frame(height:)`.
        // Top-aligned (NSTextView default), so the caret/placeholder sit
        // at the top-left and the field hugs one line by default.
        ZStack(alignment: .topLeading) {
            // ``ComposeTextEditor`` reports the NSTextView's measured
            // content height on every edit; we clamp it into
            // ``[minHeight, maxHeight]`` and apply it below. Beyond the
            // cap the editor scrolls internally (it is hosted in an
            // NSScrollView) rather than pushing the window around.
            ComposeTextEditor(
                text: $text,
                conversationIdentity: conversationIdentity,
                focusToken: focusToken,
                isStreaming: isStreaming,
                onSubmit: onSubmit,
                onCancel: onCancel,
                onPasteAttachments: onPasteAttachments,
                onDropAttachments: onDropAttachments,
                onRecallLastUser: onRecallLastUser,
                axIdentifier: axIdentifier,
                axLabel: axLabel,
                axRoleDescription: axRoleDescription,
                onComposingChange: {
                    isComposing = $0
                    if $0 { onComposingBegan() }
                },
                onMeasuredHeight: { measured in
                    let clamped = min(max(measured, minHeight), maxHeight)
                    if abs(clamped - contentHeight) > 0.5 {
                        contentHeight = clamped
                    }
                }
            )
            if text.isEmpty, !isComposing {
                Text(placeholder)
                    // Overlays the 15pt NSTextView — must match its
                    // size or the placeholder visibly shrinks the
                    // moment the first character lands.
                    .scaledSystemFont(15)
                    .foregroundStyle(.tertiary)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .allowsHitTesting(false)
            }
        }
        .frame(height: contentHeight)
    }
}

/// ``NSTextView`` subclass that measures its own laid-out content and
/// reports the height back to SwiftUI. The stock ``NSTextView`` returns
/// ``noIntrinsicMetric`` for both axes, so a SwiftUI parent has no way
/// to size the field to its text; ``ComposeField`` therefore drives the
/// height explicitly from ``onMeasuredHeight``. ``didChangeText`` and
/// width changes both re-measure, so wrapping caused by resizing the
/// window grows the field just like typing does.
final class AutosizingTextView: NSTextView {
    static func makeForComposer() -> AutosizingTextView {
        let view = AutosizingTextView()
        view.registerForDraggedTypes([.fileURL])
        return view
    }

    /// Called with the measured content height whenever the text or the
    /// view's width changes. The receiver owns the clamping; this only
    /// reports what the layout manager actually used.
    var onMeasuredHeight: ((CGFloat) -> Void)?

    /// Called when input-method pre-edit text (marked text) appears or
    /// clears.
    ///
    /// AppKit does NOT post a text-did-change notification while an IME
    /// is composing, so ``text`` stays empty through the whole pinyin /
    /// kana / jamo phase. ``ComposeField`` keyed its placeholder off
    /// that binding alone, so "Send a message…" kept rendering
    /// underneath the candidate text the user was typing. Marked text is
    /// the only signal that the field is non-empty here.
    var onComposingChange: ((Bool) -> Void)?
    /// Gives the chat composer first refusal on file/image pasteboard items.
    /// AppKit routes Command-V through ``paste(_:)`` directly; it does not
    /// reliably consult the text-view delegate's ``doCommandBy`` hook.
    var onPasteAttachments: (() -> Bool)?
    /// File URLs dropped directly over NSTextView otherwise fall through to
    /// AppKit's text insertion and become literal paths in the draft.
    var onDropAttachments: (([URL]) -> Bool)?
    private var lastReportedCompositionState = false

    private func reportCompositionState() {
        let isComposing = hasMarkedText()
        guard isComposing != lastReportedCompositionState else { return }
        lastReportedCompositionState = isComposing
        onComposingChange?(isComposing)
    }

    override func setMarkedText(
        _ string: Any,
        selectedRange: NSRange,
        replacementRange: NSRange
    ) {
        super.setMarkedText(
            string,
            selectedRange: selectedRange,
            replacementRange: replacementRange
        )
        reportCompositionState()
        // Pre-edit text occupies real lines — a long pinyin run wraps
        // and must grow the field like committed text does.
        remeasure()
    }

    override func unmarkText() {
        super.unmarkText()
        reportCompositionState()
        remeasure()
    }

    override func paste(_ sender: Any?) {
        if consumeFilePaste(from: .general) || onPasteAttachments?() == true { return }
        super.paste(sender)
    }

    // AppKit also uses this entry point for Paste and Match Style / plain text.
    // Accept an explicit pasteboard so tests never have to replace the clipboard.
    override func readSelection(from pasteboard: NSPasteboard, type: NSPasteboard.PasteboardType) -> Bool {
        if consumeFilePaste(from: pasteboard) { return true }
        return super.readSelection(from: pasteboard, type: type)
    }

    @discardableResult
    func consumeFilePaste(from pasteboard: NSPasteboard) -> Bool {
        let urls = Self.fileURLs(from: pasteboard)
        guard !urls.isEmpty else { return false }
        _ = onDropAttachments?(urls)
        return true
    }

    override func draggingEntered(_ sender: any NSDraggingInfo) -> NSDragOperation {
        if Self.containsFileURLs(sender.draggingPasteboard) { return .copy }
        return super.draggingEntered(sender)
    }

    override func draggingUpdated(_ sender: any NSDraggingInfo) -> NSDragOperation {
        if Self.containsFileURLs(sender.draggingPasteboard) { return .copy }
        return super.draggingUpdated(sender)
    }

    override func prepareForDragOperation(_ sender: any NSDraggingInfo) -> Bool {
        if Self.containsFileURLs(sender.draggingPasteboard) { return true }
        return super.prepareForDragOperation(sender)
    }

    override func performDragOperation(_ sender: any NSDraggingInfo) -> Bool {
        if consumeFileDrop(from: sender.draggingPasteboard) {
            recordUITestFileDrop("performed")
            return true
        }
        return super.performDragOperation(sender)
    }

    /// Test-only destination signal for distinguishing an XCUI gesture that
    /// never reached the compose field from a product drop that was observed
    /// but failed to render. Production launches do not set this path.
    private func recordUITestFileDrop(_ phase: String) {
        guard let path = ProcessInfo.processInfo.environment["RAPID_XCUI_DROP_EVENT_FILE"] else {
            return
        }
        do {
            try phase.write(toFile: path, atomically: true, encoding: .utf8)
        } catch {
            // This environment variable exists only in the native UI-test
            // process. Losing its completion signal must fail closed: treating
            // a consumed drop as a transport miss could attach the file twice.
            fatalError("could not record completed UI-test file drop: \(error)")
        }
    }

    /// Returns true when a file drop was consumed, regardless of whether the
    /// attachment importer accepted its type. Unsupported files must still be
    /// swallowed here so AppKit cannot insert their paths as fallback text.
    @discardableResult
    func consumeFileDrop(from pasteboard: NSPasteboard) -> Bool {
        let urls = Self.fileURLs(from: pasteboard)
        guard !urls.isEmpty, let onDropAttachments else { return false }
        _ = onDropAttachments(urls)
        return true
    }

    private static func containsFileURLs(_ pasteboard: NSPasteboard) -> Bool {
        !fileURLs(from: pasteboard).isEmpty
    }

    private static func fileURLs(from pasteboard: NSPasteboard) -> [URL] {
        pasteboard.readObjects(
            forClasses: [NSURL.self],
            options: [.urlReadingFileURLsOnly: true]
        ) as? [URL] ?? []
    }

    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        // A plain-text NSTextView can reject an image-only pasteboard before
        // AppKit dispatches paste(_:). Give the composer first refusal on the
        // native Command-V event so screenshot/Preview image copies still
        // reach the attachment importer. Shift-Command-V remains AppKit's
        // alternate paste behavior.
        if Self.isStandardPasteKeyEquivalent(event),
           consumeFilePaste(from: .general) || onPasteAttachments?() == true {
            return true
        }
        return super.performKeyEquivalent(with: event)
    }

    static func isStandardPasteKeyEquivalent(_ event: NSEvent) -> Bool {
        guard event.type == .keyDown,
              event.charactersIgnoringModifiers?.lowercased() == "v" else {
            return false
        }
        let relevant = event.modifierFlags.intersection([
            .command, .control, .option, .shift,
        ])
        return relevant == .command
    }

    /// Height of the laid-out text plus the editor's vertical insets.
    var measuredHeight: CGFloat {
        guard let lm = layoutManager, let tc = textContainer else { return 28 }
        lm.ensureLayout(for: tc)
        return ceil(lm.usedRect(for: tc).height) + textContainerInset.height * 2
    }

    override var intrinsicContentSize: NSSize {
        NSSize(width: NSView.noIntrinsicMetric, height: measuredHeight)
    }

    override func didChangeText() {
        super.didChangeText()
        remeasure()
    }

    override func setFrameSize(_ newSize: NSSize) {
        let widthChanged = abs(newSize.width - frame.width) > 0.5
        super.setFrameSize(newSize)
        // Re-wrap on a width change means a different line count, so the
        // height the parent is holding is now stale.
        if widthChanged { remeasure() }
    }

    /// Re-measures and republishes the content height. Call after any
    /// programmatic edit — assigning ``string`` directly does not route
    /// through ``didChangeText``.
    func remeasure() {
        invalidateIntrinsicContentSize()
        guard let onMeasuredHeight else { return }
        let height = measuredHeight
        // Both callers can run inside a layout or view-update pass;
        // publishing SwiftUI state from there would mutate the view graph
        // mid-update. Hop to the next runloop turn so the write lands in
        // a clean cycle.
        DispatchQueue.main.async { onMeasuredHeight(height) }
    }

    /// Bug 3-A residual P2: AppleScript / cliclick / VoiceOver target
    /// NSTextView by ``accessibilityIdentifier``, but NSTextView ships
    /// without one. Setting these here (rather than inline in
    /// ``ComposeTextEditor.makeNSView``) lets an isolated unit test
    /// guard against a future refactor accidentally dropping them and
    /// breaking external tooling that depends on the IDs.
    static let composeAccessibilityLabel = String(localized: "Message compose field")
    static let composeAccessibilityIdentifier = "rapid.chat.compose"
    static let composeAccessibilityRoleDescription = String(localized: "Chat message input")

    /// The Images tab reuses ``ComposeField``, so before these existed its
    /// editor announced itself as the CHAT compose field: one identifier on
    /// two different surfaces. The semantic ``Images.Prompt`` identifier sits
    /// on the SwiftUI wrapper, which resolves to the placeholder static text
    /// and the scroll area — not to the NSTextView — so anything driving the
    /// prompt by identifier (VoiceOver, cliclick, the GUI golden flows) either
    /// hit the wrong element or had to pretend the Images tab was chat.
    static let imagePromptAccessibilityLabel = String(localized: "Image prompt field")
    static let imagePromptAccessibilityIdentifier = "rapid.images.compose"
    static let imagePromptAccessibilityRoleDescription = String(localized: "Image prompt input")

    static func applyComposeAccessibility(
        _ tv: NSTextView,
        identifier: String = composeAccessibilityIdentifier,
        label: String = composeAccessibilityLabel,
        roleDescription: String = composeAccessibilityRoleDescription
    ) {
        tv.setAccessibilityLabel(label)
        tv.setAccessibilityIdentifier(identifier)
        tv.setAccessibilityRoleDescription(roleDescription)
    }
}

/// ``NSTextView`` wrapped just enough to intercept ``insertNewline:``
/// and turn plain Return into ``onSubmit``. ``Shift+Return`` falls
/// through to a real newline insertion; ``Cmd+Return`` (which AppKit
/// routes to ``insertLineBreak:``) is also treated as submit so users
/// coming from Slack / Linear keep their muscle memory.
///
/// Smart-substitutions are explicitly off — chat with an LLM is
/// code-heavy enough that auto-quoting / dash substitution corrupts
/// snippets the user pastes.
struct ComposeTextEditor: NSViewRepresentable {
    @Binding var text: String
    /// Resets conversation state in place, preserving the accessibility element.
    var conversationIdentity: AnyHashable? = nil
    var focusToken: Int
    var isStreaming: Bool
    var onSubmit: () -> Void
    var onCancel: () -> Void
    var onPasteAttachments: () -> Bool
    var onDropAttachments: (([URL]) -> Bool)?
    var onRecallLastUser: () -> String?
    /// Accessibility identity of the underlying ``NSTextView``. Defaults to
    /// the chat compose field so every existing call site — and the external
    /// tooling pinned to ``rapid.chat.compose`` — is unchanged.
    ///
    /// Declared BEFORE ``onMeasuredHeight`` on purpose: the memberwise
    /// initialiser takes arguments in declaration order, and the call site
    /// passes these ahead of the trailing height closure.
    var axIdentifier: String = AutosizingTextView.composeAccessibilityIdentifier
    var axLabel: String = AutosizingTextView.composeAccessibilityLabel
    var axRoleDescription: String = AutosizingTextView.composeAccessibilityRoleDescription
    /// Reports whether an input method is currently showing pre-edit
    /// text, so the placeholder can yield to it. Defaults to a no-op:
    /// call sites that don't draw a placeholder don't need to care.
    var onComposingChange: (Bool) -> Void = { _ in }
    /// Reports the editor's laid-out content height so ``ComposeField``
    /// can size the field to the draft.
    var onMeasuredHeight: (CGFloat) -> Void

    /// Keep this decision pure so the IME regression stays testable without
    /// constructing SwiftUI's private representable context. Marked text is
    /// owned by AppKit until the input method commits it; the binding must not
    /// overwrite that temporary editor value.
    static func shouldApplyBindingText(
        viewHasMarkedText: Bool,
        editorText: String,
        bindingText: String
    ) -> Bool {
        !viewHasMarkedText && editorText != bindingText
    }

    static func conversationIdentityChanged(previous: AnyHashable?, current: AnyHashable?) -> Bool {
        previous != current
    }

    /// Keep the NSView alive: replacing it during a search-result AXPress makes
    /// accessibility report failure even though the conversation selection ran.
    func applyConversationIdentity(to view: AutosizingTextView, coordinator: Coordinator) {
        guard Self.conversationIdentityChanged(
            previous: coordinator.lastConversationIdentity, current: conversationIdentity
        ) else { return }
        // Run before rebinding the coordinator: AppKit callbacks still reach the
        // old draft binding, whose stale-conversation guard ignores them.
        // Discarding marked text can register another undo action in AppKit.
        // UndoManager counts nested disable/enable calls, so this balanced
        // pair leaves an owner's own disabled state intact.
        let undo = view.undoManager
        undo?.disableUndoRegistration()
        defer { undo?.enableUndoRegistration() }
        view.inputContext?.discardMarkedText()
        view.unmarkText()
        undo?.removeAllActions(withTarget: view)
        if let storage = view.textStorage {
            undo?.removeAllActions(withTarget: storage)
        }
        view.string = text
        // Match a freshly created editor: caret at the end of the restored draft.
        view.setSelectedRange(NSRange(location: (text as NSString).length, length: 0))
        view.remeasure()
        coordinator.lastConversationIdentity = conversationIdentity
    }

    /// 15pt base (matches the transcript body) through the Settings text size.
    static var editorFont: NSFont {
        .systemFont(ofSize: UIFontSettings.shared.pointSize(15))
    }

    func makeNSView(context: Context) -> NSScrollView {
        let tv = AutosizingTextView.makeForComposer()
        tv.delegate = context.coordinator
        tv.isRichText = false
        tv.allowsUndo = true
        tv.drawsBackground = false
        tv.backgroundColor = .clear
        tv.textContainerInset = NSSize(width: 4, height: 6)
        tv.isAutomaticQuoteSubstitutionEnabled = false
        tv.isAutomaticDashSubstitutionEnabled = false
        tv.isAutomaticTextReplacementEnabled = false
        tv.isAutomaticSpellingCorrectionEnabled = false
        tv.isAutomaticLinkDetectionEnabled = false
        tv.isAutomaticTextCompletionEnabled = false
        // 15 to match the transcript's body size (2026-07 typography
        // sweep) — was NSFont.systemFontSize (13). NSTextView ignores
        // Dynamic Type either way (documented in DynamicTypeClamp);
        // this only aligns the default-size look with the chat.
        tv.font = Self.editorFont
        // Width tracks the view (so wrapping matches the visible width),
        // height is unbounded so ``usedRect`` reflects every line. This
        // is what lets us measure the true content height below.
        tv.isVerticallyResizable = true
        tv.isHorizontallyResizable = false
        tv.autoresizingMask = [.width]
        tv.textContainer?.widthTracksTextView = true
        tv.textContainer?.heightTracksTextView = false
        tv.textContainer?.containerSize = NSSize(
            width: 0, height: CGFloat.greatestFiniteMagnitude
        )
        tv.onMeasuredHeight = onMeasuredHeight
        tv.onComposingChange = onComposingChange
        tv.onPasteAttachments = onPasteAttachments
        tv.onDropAttachments = onDropAttachments
        // Bug 3-A residual P2: NSTextView already advertises role
        // ``.textArea`` by default, but with no label / identifier
        // AppleScript and cliclick can't tell which text area is the
        // chat compose vs the system-prompt editor or search bar.
        AutosizingTextView.applyComposeAccessibility(
            tv,
            identifier: axIdentifier,
            label: axLabel,
            roleDescription: axRoleDescription
        )

        // Hosting the editor in a scroll view is what makes the height
        // cap usable: past ``ComposeField.maxHeight`` the draft scrolls
        // inside the field (and the caret stays visible) instead of
        // being clipped out of reach.
        let scroll = NSScrollView()
        scroll.documentView = tv
        scroll.hasVerticalScroller = false
        scroll.hasHorizontalScroller = false
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.autohidesScrollers = true
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let view = scroll.documentView as? AutosizingTextView else { return }
        applyConversationIdentity(to: view, coordinator: context.coordinator)
        // Never write over an in-flight IME composition. While marked
        // text is up, ``view.string`` holds the pre-edit run and ``text``
        // is still empty (AppKit posts no text-did-change until the user
        // commits), so this branch would look like a stale draft and
        // assigning ``text`` would erase the pinyin mid-word. Any
        // unrelated SwiftUI update landing on this view — including the
        // placeholder's own state change — is enough to trigger it.
        if Self.shouldApplyBindingText(
            viewHasMarkedText: view.hasMarkedText(),
            editorText: view.string,
            bindingText: text
        ) {
            view.string = text
            // A programmatic assignment does not fire ``didChangeText``,
            // so the parent would keep the height of the previous draft
            // (e.g. after Send clears it, or after Up-arrow recall).
            view.remeasure()
        }
        // Settings "Text size": NSTextView does not observe it, so re-apply.
        // Skipped during IME composition, which a font swap would disturb.
        let font = Self.editorFont
        if view.font != font, !view.hasMarkedText() {
            view.font = font
            view.remeasure()
        }
        view.onMeasuredHeight = onMeasuredHeight
        view.onComposingChange = onComposingChange
        view.onPasteAttachments = onPasteAttachments
        view.onDropAttachments = onDropAttachments
        context.coordinator.text = $text
        context.coordinator.onSubmit = onSubmit
        context.coordinator.onCancel = onCancel
        context.coordinator.onPasteAttachments = onPasteAttachments
        context.coordinator.isStreaming = isStreaming
        context.coordinator.onRecallLastUser = onRecallLastUser
        // Cmd+L (or any other external focus request) bumps the
        // token; we compare-and-store so a single bump triggers
        // exactly one ``makeFirstResponder`` call.
        if focusToken != context.coordinator.lastFocusToken {
            context.coordinator.lastFocusToken = focusToken
            if focusToken != 0 {
                DispatchQueue.main.async {
                    view.window?.makeFirstResponder(view)
                }
            }
        }
    }

    func makeCoordinator() -> Coordinator {
        let coordinator = Coordinator(
            text: $text,
            onSubmit: onSubmit,
            onCancel: onCancel,
            onPasteAttachments: onPasteAttachments,
            isStreaming: isStreaming,
            onRecallLastUser: onRecallLastUser
        )
        // A replacement editor must not replay an earlier Send/Cmd+L request
        // over another field. Conversation changes request focus explicitly.
        coordinator.lastFocusToken = focusToken
        coordinator.lastConversationIdentity = conversationIdentity
        return coordinator
    }

    @MainActor
    final class Coordinator: NSObject, NSTextViewDelegate {
        var text: Binding<String>
        var onSubmit: () -> Void
        var onCancel: () -> Void
        var onPasteAttachments: () -> Bool
        var isStreaming: Bool
        /// Resolves text of the last user message for Up-arrow recall;
        /// nil = nothing to recall, fall through to AppKit default.
        var onRecallLastUser: () -> String?
        /// Last focus token applied. ``updateNSView`` compares and
        /// only calls ``makeFirstResponder`` when this lags behind.
        var lastFocusToken: Int = 0
        var lastConversationIdentity: AnyHashable?

        init(
            text: Binding<String>,
            onSubmit: @escaping () -> Void,
            onCancel: @escaping () -> Void,
            onPasteAttachments: @escaping () -> Bool,
            isStreaming: Bool,
            onRecallLastUser: @escaping () -> String?
        ) {
            self.text = text
            self.onSubmit = onSubmit
            self.onCancel = onCancel
            self.onPasteAttachments = onPasteAttachments
            self.isStreaming = isStreaming
            self.onRecallLastUser = onRecallLastUser
        }

        func textDidChange(_ notification: Notification) {
            guard let tv = notification.object as? NSTextView else { return }
            text.wrappedValue = tv.string
        }

        func textView(_ textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
            if commandSelector == #selector(NSText.paste(_:)), onPasteAttachments() {
                return true
            }
            if commandSelector == #selector(NSResponder.insertNewline(_:)) {
                // Shift held → real newline. Otherwise → submit. Probing
                // ``NSApp.currentEvent`` is the documented way to read
                // modifier flags from inside ``doCommandBy``; the
                // selector itself doesn't carry them.
                let event = NSApp.currentEvent
                let shiftPressed = event?.modifierFlags.contains(.shift) ?? false
                if shiftPressed {
                    textView.insertText("\n", replacementRange: textView.selectedRange())
                    return true
                }
                onSubmit()
                return true
            }
            if commandSelector == #selector(NSResponder.insertLineBreak(_:)) {
                // Cmd+Return — also submit. The SwiftUI ``.keyboardShortcut``
                // on the send button is a belt-and-suspenders fallback for
                // when the editor isn't first responder.
                onSubmit()
                return true
            }
            if commandSelector == #selector(NSResponder.cancelOperation(_:)) {
                // Esc. Two roles: during a stream it stops generation
                // (same as clicking the Stop button — the muscle
                // memory most chat surfaces have settled on). When
                // nothing is streaming we hand the event back so the
                // surrounding window's default Esc handling (close a
                // popover, dismiss a sheet) still works.
                if isStreaming {
                    onCancel()
                    return true
                }
                return false
            }
            if commandSelector == #selector(NSResponder.moveUp(_:)) {
                // ⬆ in an empty compose = recall the last user
                // message into the editor for editing / resending.
                // Claude and Raycast both ship this; the rule is
                // "only when the field is empty" so multi-line
                // editing's natural caret-up-a-line behaviour stays
                // intact. Whitespace-only counts as empty — a stray
                // space-then-Up shouldn't lock the user out of the
                // affordance.
                let trimmed = textView.string.trimmingCharacters(in: .whitespacesAndNewlines)
                guard trimmed.isEmpty,
                      let recalled = onRecallLastUser(),
                      !recalled.isEmpty
                else { return false }
                textView.string = recalled
                text.wrappedValue = recalled
                // Direct ``string`` assignment skips ``didChangeText``, so
                // the recalled draft would render at the old (one-line)
                // height until the next keystroke.
                (textView as? AutosizingTextView)?.remeasure()
                // Park the caret at the END so the user can
                // immediately append or hit ⌘A → retype. Anchoring
                // at start would force a ⌘→ before the first edit.
                let end = (recalled as NSString).length
                textView.setSelectedRange(NSRange(location: end, length: 0))
                return true
            }
            return false
        }
    }
}

/// Theme that styles MarkdownUI to feel like ChatGPT Desktop's
/// assistant transcript. Calibrated against the model's typical
/// long-form output: a paragraph or two of prose, an H3 section
/// header, a numbered list of bolded items, occasional inline code.
///
/// The big wins over Apple's ``AttributedString(markdown:)``:
///   * Headings get real font-size jumps and top/bottom margins
///     instead of rendering as plain body text.
///   * Lists use a hanging indent so wrapped lines align under the
///     first character of the item, not under the bullet/number.
///   * Code blocks get a distinct background, padding, and a
///     monospaced font.
///   * Paragraph spacing is honoured — multi-paragraph answers no
///     longer collapse into a wall of text.
extension MarkdownUI.Theme {
    // MarkdownUI.Theme isn't Sendable, and SwiftUI evaluates view
    // bodies on the main actor, so isolate the literal to MainActor
    // rather than tripping Swift 6's "main-actor-isolated default in
    // a nonisolated context" diagnostic on a plain ``static let``.
    //
    // #546: the transcript body already honours Dynamic Type — the
    // ``Markdown`` view wraps this theme's root ``FontSize`` in its own
    // ``@ScaledMetric(relativeTo: .body)`` (`Markdown.swift`
    // `ScaledFontSizeModifier`) and every other size here is `.em(...)`
    // relative to that root, so the whole answer scales off MarkdownUI's
    // single built-in pass. The root therefore stays a FIXED 13pt: a
    // second `@ScaledMetric` at the call site would double-scale it
    // (~13 × scale²). Display math is scaled separately in ``MathView``.
    @MainActor
    static let rapidChat: MarkdownUI.Theme = MarkdownUI.Theme()
        .text {
            // 15pt on a Claude-Desktop-calibrated reading rhythm.
            // History, because this number has flip-flopped: v0.3
            // shipped 15, v0.4 reverted to 13 ("2pt too large vs the
            // system baseline"), and 2026-07 dogfood reversed that
            // again — explicit user feedback that 13 was hard to read
            // across the whole app, with Claude Desktop (~15-16px
            // body) as the named reference. If this ever feels big,
            // the fallback is 14 — do NOT "fix" it back to 13, and
            // move the streaming Text + MathView base in lockstep
            // (three literals, one size; see the streaming branch).
            FontSize(15)
            // v1.0.1: system sans, not New York.
            //
            // The serif was an editorial device — "serif for the
            // model's voice, sans for the chrome" — and it read as a
            // different application embedded inside this one. A
            // desktop tool should feel like one product; the
            // separation between model content and app chrome is
            // carried by the 720pt measure, the paragraph rhythm
            // below, and weight — not by a typeface switch.
            ForegroundColor(.primary)
        }
        .code {
            FontFamilyVariant(.monospaced)
            FontSize(.em(0.92))
            BackgroundColor(.secondary.opacity(0.15))
        }
        .strong { FontWeight(.semibold) }
        // Steel blue, spelled semantically: a markdown link is exactly
        // the sanctioned use of the secondary brand colour. Same value
        // as the legacy ``brand`` alias it replaces.
        .link { ForegroundColor(RapidTheme.linkLabel) }
        // v1.0.1: restrained heading scale. With the serif gone the
        // old 1.45/1.25/1.1 ramp read as oversized — a serif carries
        // a large size gracefully, a sans at 21.75pt inside a 15pt
        // answer just looks like a heading pasted in from a document.
        // 1.27/1.13/1.0-with-weight keeps three distinguishable
        // levels while staying inside the answer's own rhythm.
        .heading1 { config in
            config.label
                .relativePadding(.top, length: .em(0.35))
                .relativePadding(.bottom, length: .em(0.1))
                .markdownTextStyle {
                    FontWeight(.semibold)
                    FontSize(.em(1.27))
                }
        }
        .heading2 { config in
            config.label
                .relativePadding(.top, length: .em(0.3))
                .relativePadding(.bottom, length: .em(0.1))
                .markdownTextStyle {
                    FontWeight(.semibold)
                    FontSize(.em(1.13))
                }
        }
        .heading3 { config in
            config.label
                .relativePadding(.top, length: .em(0.25))
                .relativePadding(.bottom, length: .em(0.1))
                .markdownTextStyle {
                    FontWeight(.semibold)
                    FontSize(.em(1.0))
                }
        }
        .paragraph { config in
            // 2026-07 recalibration, replacing the v0.5.9
            // ChatGPT-matched 0.15em/9pt: the reference is now
            // Claude Desktop's ~1.5-1.6 leading, per the same
            // dogfood feedback that raised the base size.
            // Natural leading ~1.2 + 0.35em ≈ 1.55 effective, and
            // the 12pt bottom margin restores real paragraph
            // rhythm at the bigger size.
            config.label
                .relativeLineSpacing(.em(0.35))
                .markdownMargin(top: 0, bottom: 12)
        }
        .listItem { config in
            // v0.5.9: tighten list-item gutter from 0.15 → 0.05
            // em. ChatGPT renders consecutive bullets nearly
            // touching with the leading doing the visual work;
            // 0.15 em on 13 pt base was a perceptible gap that
            // made numbered lists feel sparse.
            config.label
                .markdownMargin(top: .em(0.05), bottom: .em(0.05))
        }
        .codeBlock { config in
            CodeBlockWithCopy(config: config)
                .markdownMargin(top: 8, bottom: 8)
        }
        .blockquote { config in
            HStack(spacing: 0) {
                Rectangle()
                    .fill(Color.secondary.opacity(0.5))
                    .frame(width: 3)
                config.label
                    .padding(.leading, 10)
                    .markdownTextStyle { ForegroundColor(.secondary) }
            }
            .markdownMargin(top: 8, bottom: 8)
        }
        .table { config in
            let accessibilityTable = MarkdownTableAccessibility.parse(
                config.content.renderMarkdown()
            )
            config.label
                // ``fixedSize`` vertically: without it a cell whose text
                // wraps gets its height clipped to one line, because the
                // table lays rows out before the wrapped measurement lands.
                .fixedSize(horizontal: false, vertical: true)
                .markdownTableBorderStyle(.init(color: .secondary.opacity(0.4)))
                .markdownMargin(top: 8, bottom: 8)
                .accessibilityRepresentation {
                    if let accessibilityTable {
                        AccessibleMarkdownTable(model: accessibilityTable)
                    }
                }
        }
        // 2026-08: the theme set a table BORDER but never a cell style, so
        // MarkdownUI fell back to ``Theme.tableCell``'s default — the bare
        // label, zero padding. Rendered output put the border hard against
        // the glyphs and ran adjacent cells together ("列1列2" with no gap),
        // which reads as a layout bug rather than a table. Padding is the
        // whole fix; the header weight and fill are what make the first row
        // scan as a header once the columns are actually separated.
        //
        // Values follow the surrounding rhythm rather than MarkdownUI's
        // GitHub theme: 13pt horizontal there is calibrated for a 16px web
        // body, and at our 15pt root inside a 720pt message column it
        // pushes three-column tables into horizontal overflow. 10/5 keeps
        // the columns distinct without spending the measure.
        .tableCell { config in
            config.label
                .markdownTextStyle {
                    if config.row == 0 { FontWeight(.semibold) }
                }
                // The default block text style cannot override an inline
                // code run: ``Theme.code`` is applied afterwards. Replace
                // that specific style inside table cells so inline code
                // keeps its face and size without painting a grey pill that
                // fights the row fill below.
                .markdownTextStyle(\.code) {
                    FontFamilyVariant(.monospaced)
                    FontSize(.em(0.92))
                    BackgroundColor(nil)
                }
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .relativeLineSpacing(.em(0.2))
                // ``frame`` BEFORE ``background``, and it is not
                // optional. A cell's label is only as wide as its text,
                // while the column is as wide as its widest cell, so
                // filling the label paints a header stripe that stops
                // partway across every column it doesn't own — which
                // reads as phantom empty columns in the header row
                // rather than as a fill. Stretching first makes the
                // fill cover the cell it is supposed to describe.
                .frame(maxWidth: .infinity, alignment: .leading)
                // Header fill only. Alternating row stripes were tried and
                // dropped: against the transcript's warm parchment they
                // read as selection highlights on the model's own answer.
                .background(
                    config.row == 0
                        ? Color.secondary.opacity(0.08)
                        : Color.clear
                )
        }
}
/// Carries the live assistant row's post-layout height to the AppKit scroll
/// coordinator, which uses it for the one-viewport follow threshold.
private struct StreamingAnswerHeightKey: PreferenceKey {
    static let defaultValue: CGFloat = 0

    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

/// Carries the code block's scrollable content span up to
/// ``CodeBlockWithCopy``. Measured inside the scroll view, so the
/// value tracks the scroll offset as well as the content width.
private struct CodeBlockContentSpanKey: PreferenceKey {
    static let defaultValue = CodeBlockOverflow.ContentSpan.unmeasured

    static func reduce(
        value: inout CodeBlockOverflow.ContentSpan,
        nextValue: () -> CodeBlockOverflow.ContentSpan
    ) {
        let next = nextValue()
        if next.isMeasured { value = next }
    }
}

/// Code block with a hover-revealed Copy button. ChatGPT Desktop
/// hangs the copy affordance off the top-right; we mirror that and
/// fade in on hover so the button doesn't distract during reading.
/// The button briefly flips to a checkmark on click so the user
/// knows the clipboard load actually happened.
///
/// Wide code scrolls horizontally rather than wrapping — a wrapped
/// line mangles the indentation that Python and YAML carry meaning
/// in. That scroll used to be undiscoverable: `showsIndicators:
/// false` installs no scroller at all, so a line running past the
/// 720pt message column read as truncated and users assumed the tail
/// of the answer was gone (2026-08 dogfood). The indicator is on and
/// the edges dissolve wherever content is hidden — see
/// ``CodeBlockOverflow`` for the geometry and the measurement that
/// established the text was never actually clipped.
private struct CodeBlockWithCopy: View {
    let config: CodeBlockConfiguration

    @State private var hovering: Bool = false
    @State private var copiedRecently: Bool = false
    @State private var contentSpan = CodeBlockOverflow.ContentSpan.unmeasured
    @State private var syntaxHighlightMemo = SyntaxHighlighter.Memo()
    @ScaledMetric(relativeTo: .body)
    private var highlightedCodeLineSpacing: CGFloat = 15 * 0.92 * 0.2

    /// Highlighted when we have a grammar for the fence's language,
    /// otherwise MarkdownUI's own label.
    ///
    /// The two branches are NOT interchangeable. ``config.label`` carries
    /// MarkdownUI's inline styling and reacts to ``markdownTextStyle``;
    /// the highlighted branch is a plain ``Text`` over an
    /// ``AttributedString``, so it has to set the monospaced face and the
    /// 0.92em size itself. Both end up at the same measurements — keep
    /// them in lockstep if either moves, or a highlighted block will
    /// render a different size from an unhighlighted one in the same
    /// reply.
    ///
    /// ``.textSelection`` is not applied here: the assistant block
    /// already enables it for the whole message, and re-applying it to
    /// the inner ``Text`` makes the horizontal scroll gesture fight
    /// text-drag selection.
    @ViewBuilder
    private var codeBody: some View {
        if SyntaxHighlighter.supports(language: config.language) {
            Text(syntaxHighlightMemo.highlight(config.content, language: config.language))
                .scaledSystemFont(15 * 0.92, design: .monospaced)
                .lineSpacing(highlightedCodeLineSpacing)
                .fixedSize(horizontal: true, vertical: false)
                .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            config.label
                .relativeLineSpacing(.em(0.2))
                .markdownTextStyle {
                    FontFamilyVariant(.monospaced)
                    FontSize(.em(0.92))
                }
        }
    }

    var body: some View {
        ZStack(alignment: .topTrailing) {
            ScrollView(.horizontal, showsIndicators: true) {
                codeBody
                    .padding(10)
                    .background(contentSpanReader)
            }
            // Order matters twice here. ``mask`` before ``background``
            // fades only the code, leaving the block's fill solid —
            // the alternative, painting a gradient of the fill colour
            // over the text, has to guess the composited colour and
            // gets it wrong in one appearance or the other. And the
            // mask sits OUTSIDE the scroll view so it stays anchored
            // to the viewport instead of scrolling away with the
            // text. Rendering-only: the AppKit scroll view underneath
            // is untouched, so the gesture still works inside the
            // faded strip.
            .mask(fadeMask)
            .background(Color.secondary.opacity(0.12))
            .clipShape(RoundedRectangle(cornerRadius: 6))
            // ``$contentSpan`` rather than ``self``: the action is
            // ``@Sendable`` and ``CodeBlockConfiguration`` is not.
            .onPreferenceChange(CodeBlockContentSpanKey.self) { [$contentSpan] span in
                $contentSpan.wrappedValue = span
            }

            copyButton
                .padding(.top, 6)
                .padding(.trailing, 6)
                .opacity(hovering || copiedRecently ? 1.0 : 0.0)
                .rapidAnimation(RapidMotion.quick, value: hovering)
        }
        .onHover { h in hovering = h }
    }

    /// Publishes the content's horizontal span. Lives in a
    /// ``background`` so it inherits the content's frame exactly and
    /// contributes nothing to layout.
    private var contentSpanReader: some View {
        GeometryReader { proxy in
            let frame = proxy.frame(in: .global)
            Color.clear.preference(
                key: CodeBlockContentSpanKey.self,
                value: CodeBlockOverflow.ContentSpan(minX: frame.minX, maxX: frame.maxX)
            )
        }
    }

    /// Opaque through the middle, transparent at whichever edge is
    /// hiding content. Falls back to a flat opaque fill before the
    /// first measurement lands and whenever the block fits, so a short
    /// code block keeps crisp edges.
    private var fadeMask: some View {
        GeometryReader { proxy in
            let frame = proxy.frame(in: .global)
            let fade = CodeBlockOverflow.fade(
                content: contentSpan,
                viewportMinX: frame.minX,
                viewportMaxX: frame.maxX
            )
            if fade.isEmpty || frame.width <= 0 {
                Color.black
            } else {
                LinearGradient(
                    stops: [
                        .init(color: .black.opacity(fade.leading > 0 ? 0 : 1), location: 0),
                        .init(color: .black, location: fade.leading / frame.width),
                        .init(color: .black, location: 1 - fade.trailing / frame.width),
                        .init(color: .black.opacity(fade.trailing > 0 ? 0 : 1), location: 1)
                    ],
                    startPoint: .leading,
                    endPoint: .trailing
                )
            }
        }
    }

    private var copyButton: some View {
        Button {
            copySanitizedToPasteboard(config.content)
            copiedRecently = true
        } label: {
            HStack(spacing: 4) {
                Image(systemName: copiedRecently ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 11, weight: .medium))
                Text(copiedRecently ? String(localized: "Copied") : String(localized: "Copy"))
                    .font(.rapid(.caption2).weight(.medium))
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(Color(nsColor: .controlBackgroundColor).opacity(0.9))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .stroke(Color.secondary.opacity(0.25), lineWidth: 0.5)
            )
            .foregroundStyle(copiedRecently ? Color.green : .secondary)
        }
        .buttonStyle(.plain)
        .help("Copy code")
        .accessibilityIdentifier(
            "ChatView.CodeBlock.Copy.\(config.content.utf8.count)"
        )
        .task(id: copiedRecently) {
            guard copiedRecently else { return }
            // 1.2 s feels like ChatGPT Desktop's flash; long enough
            // to register, short enough not to linger.
            try? await Task.sleep(nanoseconds: 1_200_000_000)
            guard !Task.isCancelled else { return }
            copiedRecently = false
        }
    }
}
/// Free-standing formatters for the v0.4.12 assistant stats
/// caption. Lifted out of ``MessageRow`` (which is ``private``) so
/// the format-and-display contract is testable without standing up
/// a SwiftUI host. Pure value transforms — no dependency on
/// SwiftUI types, no @MainActor needed.
enum AssistantStatsFormatter {
    /// Format the TPS number — sub-10 gets one decimal so a slow
    /// 4-bit 27B doesn't render as "9 tok/s"; ≥10 rounds to int
    /// because nobody cares about the tenths at 80 tok/s.
    static func formatTPS(_ tps: Double) -> String {
        if tps < 10 { return String(format: "%.1f", tps) }
        return "\(Int(tps.rounded()))"
    }

    /// Elapsed formatter — milliseconds for sub-second turns so the
    /// hot-cache case is legible; "X.Xs" for the common second
    /// range; "Xm Ys" past 60 s so a tool-call round that ran
    /// search → summarise → answer doesn't read as "94.7s".
    static func formatElapsed(_ seconds: Double) -> String {
        if seconds < 1.0 {
            return "\(Int((seconds * 1000).rounded())) ms"
        }
        if seconds < 60.0 {
            return String(format: "%.1f s", seconds)
        }
        let mins = Int(seconds) / 60
        let secs = Int(seconds) % 60
        return "\(mins)m \(secs)s"
    }

    /// VoiceOver-friendly composite for the caption. Screen readers
    /// would otherwise stumble over the tilde + middle-dot
    /// separator; this resolves to a plain English sentence.
    static func accessibilityCaption(for stats: MessageStats) -> String {
        var parts: [String] = []
        if let tps = stats.reportedTokensPerSecond {
            parts.append(String(localized: "\(formatTPS(tps)) tokens per second"))
        } else if let est = stats.estimatedTokensPerSecond {
            parts.append(String(localized: "approximately \(formatTPS(est)) tokens per second"))
        }
        if let ttft = stats.validTimeToFirstToken {
            parts.append(String(localized: "\(formatElapsed(ttft)) to the first token"))
        }
        if stats.elapsedSeconds > 0 {
            parts.append(String(localized: "took \(formatElapsed(stats.elapsedSeconds))"))
        }
        return parts.joined(separator: ", ")
    }
}
