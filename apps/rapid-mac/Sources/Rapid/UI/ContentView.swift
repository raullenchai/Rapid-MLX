import SwiftUI

actor StartupModelLinkMaintenanceCoordinator {
    private var inFlight: (generation: UInt, id: UUID, task: Task<Bool, Never>)?
    private var completedGeneration: UInt?

    func run(generation: UInt, _ operation: @escaping @Sendable () -> Void) async {
        if let completedGeneration, completedGeneration >= generation { return }
        if let current = inFlight {
            let succeeded = await current.task.value
            if inFlight?.id == current.id {
                if succeeded { completedGeneration = max(completedGeneration ?? 0, current.generation) }
                inFlight = nil
            }
            if succeeded, !Task.isCancelled,
               (completedGeneration ?? 0) < generation {
                await run(generation: generation, operation)
            }
            return
        }
        let id = UUID()
        let task = Task {
            await withCheckedContinuation { continuation in
                if !DiscoveryBlockingIO.shared.submit({
                    operation()
                    continuation.resume(returning: true)
                }) {
                    continuation.resume(returning: false)
                }
            }
        }
        inFlight = (generation, id, task)
        let succeeded = await task.value
        if inFlight?.id == id {
            if succeeded { completedGeneration = max(completedGeneration ?? 0, generation) }
            inFlight = nil
        }
    }
}

/// Main window content. Minimal menu-bar app: a model picker at the
/// top, the chat transcript in the middle, a status footer at the
/// bottom. The chat surface is gated on ``ServerState`` — before the
/// server is ready the picker's Start button owns the flow, and a
/// brand-new user with no model on disk sees the Quickstart card.
struct ContentView: View {
    static func communityBenchmarkPreferredAliases(
        selectedChatAlias: String, servingAlias: String?, lastServedAlias: String?
    ) -> [String] {
        var aliases: [String] = []
        for alias in [selectedChatAlias, servingAlias, lastServedAlias].compactMap({ $0 }) where !alias.isEmpty {
            if !aliases.contains(alias) { aliases.append(alias) }
        }
        return aliases
    }

    private static let startupModelLinkMaintenance =
        StartupModelLinkMaintenanceCoordinator()
    enum RestoredChatAlias: Equatable {
        case pendingCatalog
        /// The bounded catalog retry also failed. The persisted key remains
        /// untouched for a future launch, but this session must not stay
        /// blocked behind an alias it could not classify.
        case unresolved
        case resolved(String?)
    }

    /// Outer nil means catalog classification is still pending. Outer some
    /// carries the value onboarding should evaluate; `.unresolved` therefore
    /// deliberately behaves like no persisted chat model for this session.
    static func quickstartChatAlias(for state: RestoredChatAlias) -> String?? {
        switch state {
        case .pendingCatalog:
            nil
        case .unresolved:
            .some(nil)
        case .resolved(let alias):
            .some(alias)
        }
    }

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// #459: hard window-width floor. The original 640pt target preserved
    /// half-screen tiling on built-in MacBook displays; 720pt is the smallest
    /// width at which the current onboarding and workspace remain usable.
    /// Enforced on the shell below, not just declared. It was a bare
    /// constant read only by a test for a while, which meant the number and
    /// the window could disagree without anything noticing — and they did:
    /// the rail's 176pt minimum plus the 440pt detail floor let the window
    /// go to ~616.
    static let minWindowWidth: CGFloat = 720
    static let minWindowHeight: CGFloat = 560

    /// Heights the shell's fixed rows keep for themselves. Named rather than
    /// inlined because they are the rows that DON'T yield — the detail pane
    /// absorbs what is left — so it should be obvious where the shell's
    /// vertical commitments are and how few of them there are.

    /// Floor for the drawer's SCROLLING part — the log itself.
    static let logDrawerScrollMinHeight: CGFloat = 100
    /// The drawer's own header: title, close button, and the rule under it
    /// (11pt text on 5pt padding either side, plus a 1pt divider).
    static let logDrawerHeaderHeight: CGFloat = 26
    /// What the drawer commits in the shell. Header + log, not just log: the
    /// two used to be the same number because the drawer was nothing BUT the
    /// scroll view, and adding the header inside the same frame quietly took
    /// its 26pt out of the viewport instead of out of the shell.
    static let logDrawerMinHeight: CGFloat =
        logDrawerScrollMinHeight + logDrawerHeaderHeight
    static let statusFooterMinHeight: CGFloat = 30

    /// Defaults key backing the log drawer's visibility. Shared with the View
    /// menu command in ``RapidApp`` so both toggles drive one flag.
    static let showLogsKey = "Rapid.showLogs"
    /// Version-scoped dismissal for the lightweight update discovery card.
    /// A dismissed release stays quiet, while the next release is eligible
    /// without requiring the user to reset a global preference.
    static let dismissedUpdateVersionKey = "Rapid.dismissedUpdateVersion"

    // There is deliberately no detail-pane height floor here. The detail is a
    // scrolling surface with no natural vertical minimum; the only vertical
    // floor in the shell is ``minWindowHeight``, applied once at the root.
    // See the note beside the detail's `.frame(minWidth: 440)`.

    @Environment(ServerManager.self) private var server
    @Environment(CUAServerManager.self) private var cuaServer
    @Environment(DownloadManager.self) private var downloads
    @Environment(ShareComputeManager.self) private var shareCompute
    @Environment(ChatViewModel.self) private var chat
    @Environment(TemporaryChatController.self) private var temporaryChat
    @Environment(ImageGenViewModel.self) private var imageGen
    @Environment(AudioViewModel.self) private var audio
    @State private var artifactLibrary = ArtifactLibrary()
    @Environment(VideoGenViewModel.self) private var video
    @Environment(DictationController.self) private var dictation
    @Environment(UpdateChecker.self) private var updater
    @Environment(QuickstartCoordinator.self) private var quickstart
    @Environment(BrowseApprovalStore.self) private var browseApproval
    @Environment(MCPCatalog.self) private var mcpCatalog
    @Environment(MCPToolApprovalStore.self) private var mcpApproval
    @Environment(TelemetryLifecycleCoordinator.self) private var telemetryLifecycle
    @Environment(PromptScheduler.self) private var githubStarPrompt
    @Environment(SparkleUpdateController.self) private var sparkleUpdater
    @Environment(CommandPaletteRequestCoordinator.self) private var commandPaletteRequest
    @Environment(\.openWindow) private var openWindow

    @State private var alias: String = ""
    /// Monotonic signal from picker row taps. Catalog initialization also
    /// writes ``alias``, so the value alone cannot distinguish automation
    /// from a real user override while launch probing is suspended.
    @State private var userSelectionRevision: UInt = 0
    /// Which detail surface the sidebar shows (chat vs the Launch page).
    @State private var localSearch = LocalSearchViewModel()

    /// Starts on Chat unless a GUI harness asked for another surface — see
    /// ``SidebarSection/harnessRequested(environment:)``, which is inert
    /// outside golden mode.
    @State private var section: SidebarSection = SidebarSection.harnessRequested() ?? .chat
    /// Measured width of the whole shell, used for the one responsive
    /// decision the chrome makes: whether the rail is collapsed. Zero until
    /// the first layout pass, which is why ``usesCompactRail`` treats zero as
    /// "not yet known" rather than "narrow".
    @State private var shellWidth: CGFloat = 0
    @AppStorage(LocalSearchFeatureConfig.enabledKey)
    private var localSearchEnabled = LocalSearchFeatureConfig.defaultEnabled
    @AppStorage(VideoFeatureConfig.enabledKey)
    private var videoGenerationEnabled = VideoFeatureConfig.defaultEnabled
    @AppStorage(ComputerUseFeatureConfig.enabledKey)
    private var computerUseChosen = ComputerUseFeatureConfig.defaultEnabled
    private var computerUseEnabled: Bool { ComputerUseFeatureConfig.isOffered && computerUseChosen }
    @AppStorage(ShareComputeFeatureConfig.enabledKey)
    private var shareComputeEnabled = ShareComputeFeatureConfig.defaultEnabled
    /// Window-level conversation search, opened from the toolbar.
    @State private var showConversationSearch = false
    // Was @SceneStorage. Moved to @AppStorage so the View menu command in
    // RapidApp can drive the same flag — a scene-scoped value is not reachable
    // from the app's `.commands` block — and so the flag lands somewhere a
    // stuck user can actually clear (`defaults write com.rapidmlx.rapid
    // Rapid.showLogs -bool false`). Scene storage lives in opaque state
    // restoration data. With a single main window the persistence scope is
    // the same in practice.
    @AppStorage(ContentView.showLogsKey) private var showLogs: Bool = false
    @AppStorage(ContentView.dismissedUpdateVersionKey) private var dismissedUpdateVersion = ""
    /// Session-only hand-off guard. Pressing Update transfers UI ownership to
    /// Sparkle's standard panel; keeping our card visible beside it would look
    /// like two independent updaters. Unlike dismissal, this is intentionally
    /// not persisted: if Sparkle is cancelled, a relaunch may offer it again.
    @State private var updateHandedOffVersion: String?
    @State private var showCommandPalette = false
    /// Per-session "browse all models" dismissal of the Quickstart card.
    @State private var quickstartDismissedThisSession: Bool = false
    /// Explicit recovery route from the no-model empty state into the
    /// existing RAM-aware chooser. This is presentation intent only; the
    /// Quickstart coordinator remains the sole owner of selection/download
    /// lifecycle state.
    @State private var modelChoiceRecoveryRequested: Bool = false
    /// Monotonic composer-focus request forwarded to ``ChatView``. Bumped
    /// by the onboarding completion transaction so the user lands in their
    /// first chat with the caret already in the message field.
    @State private var composerFocusRequest: Int = 0
    @Environment(SettingsRouter.self) private var settingsRouter
    /// #223: launch-time auto-start "needs download" state — the empty
    /// state names the pending pull when non-nil.
    @State private var autoStartPendingDownload: LaunchPendingDownload?
    /// Catalog snapshot, owned here rather than in ``ChatView`` so the
    /// chat surface and the Launch page resolve readiness from the SAME
    /// inputs. Two views calling the same pure function on different
    /// catalogs would reintroduce exactly the drift ``ModelReadiness``
    /// exists to remove. Empty until the first refresh lands.
    @State private var catalogEntries: [ModelEntry] = []
    /// Tray "Switch model" request that arrived before the catalog loaded.
    @State private var pendingTrayModelSwitch: String?
    /// False until the first catalog refresh completes. Distinguishes
    /// "this alias is not downloaded" from "we don't know yet", which
    /// are different sentences and different next steps.
    @State private var catalogLoaded: Bool = false
    @State private var catalogDiscoveryFailure: CachedModelDiscoveryFailure?
    @State private var catalogRefreshID = UUID()
    /// Cache generation represented by ``catalogEntries``.
    @State private var catalogGeneration: UInt = 0
    /// FU-1: persisted opt-out for the launch-time auto-start path.
    @AppStorage(AutoStartPreference.storageKey) private var autoStartOnLaunch: Bool = AutoStartPreference.defaultValue
    @State private var campaign: Campaign? = Campaign.previewFromEnvironment(ProcessInfo.processInfo.environment)
    /// The rc2 key predates lane ownership. A non-empty value cannot decide
    /// onboarding until catalog metadata proves it is a chat model; keeping an
    /// explicit pending state prevents the launch gate and Quickstart surface
    /// from interpreting the same legacy audio alias differently.
    @State private var restoredChatAlias: RestoredChatAlias =
        ServerManager.lastServedAlias() == nil ? .resolved(nil) : .pendingCatalog
    /// A legacy chat key needs catalog metadata before it can be trusted. If
    /// the shared launch probe fails empty, permit one immediate authoritative
    /// retry without turning session restoration into a polling loop.
    @State private var catalogRestoreRetryAttempted = false

    /// Phase-one presentation policy. Discovery is intentionally quiet while
    /// onboarding or a window-level command surface owns attention. The
    /// release remains eligible and appears as soon as that surface closes.
    /// Dismissal is version-scoped; Sparkle hand-off is session-scoped.
    static func shouldPresentUpdateCard(
        releaseVersion: String?,
        dismissedVersion: String,
        handedOffVersion: String?,
        onboardingVisible: Bool,
        blockingOverlayVisible: Bool,
        hasAction: Bool,
        /// Set only by a visual-review capture; see
        /// ``suppressesReviewChrome(environment:)``. Defaulted so every
        /// existing caller and test keeps its current meaning.
        suppressedForReview: Bool = false
    ) -> Bool {
        guard let releaseVersion, hasAction, !suppressedForReview else { return false }
        return !onboardingVisible
            && !blockingOverlayVisible
            && dismissedVersion != releaseVersion
            && handedOffVersion != releaseVersion
    }

    /// Record the visual ownership transfer only after Sparkle accepts the
    /// foreground check. Its KVO state can change after SwiftUI renders an
    /// enabled button but before the action executes.
    @discardableResult
    static func handOffUpdate(
        version: String,
        start: () -> Bool,
        onAccepted: (String) -> Void
    ) -> Bool {
        guard start() else { return false }
        onAccepted(version)
        return true
    }

    /// Whether the rail is collapsed to Paper's icon rail.
    ///
    /// Zero means "not measured yet" — the shell starts on the full column
    /// and collapses on the first layout pass if it has to, rather than
    /// flashing a collapsed rail on every launch.
    private var usesCompactRail: Bool {
        shellWidth > 0 && shellWidth <= SidebarView.compactBreakpoint
    }

    /// Whether this process is a visual-review capture and should not paint
    /// opportunistic chrome over the surface under review.
    ///
    /// Two keys, both required, matching the existing
    /// ``RAPID_GUI_UPDATE_BUSY_FIXTURE`` / dictation fixtures: a normal
    /// launch — and a dev launch, and a golden-flow launch that has not asked
    /// for this — never reads it, so update discovery keeps working exactly
    /// as it ships. It suppresses PRESENTATION only; the checker still runs,
    /// still records what it found, and the menu path to it is untouched.
    ///
    /// This exists because the review screenshots were not usable artifacts:
    /// the update card is a bottom-trailing overlay, and in every capture it
    /// sat on top of the workbench's lower-right corner — the reward panel on
    /// My Contribution, the contribution band on Pool.
    static func suppressesReviewChrome(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        environment["RAPID_GUI_GOLDEN_MODE"] == "1"
            && environment["RAPID_GUI_SUPPRESS_REVIEW_CHROME"] == "1"
    }

    private var presentedUpdateRelease: UpdateChecker.Release? {
        guard let release = updater.availableUpdate else { return nil }
        let releaseURL = Self.missingOverlayDownloadURL(for: release)
        guard Self.shouldPresentUpdateCard(
            releaseVersion: release.version,
            dismissedVersion: dismissedUpdateVersion,
            handedOffVersion: updateHandedOffVersion,
            onboardingVisible: quickstartVisible,
            blockingOverlayVisible: showConversationSearch || showCommandPalette,
            hasAction: sparkleUpdater.isEnabled || releaseURL != nil,
            suppressedForReview: Self.suppressesReviewChrome()
        ) else { return nil }
        return release
    }

    var body: some View {
        // Capture the identity owned by this alert render. A delayed dismiss
        // callback must not cancel a newer warning that has reached the queue
        // head in the meantime (#1463).
        let displayedMemoryWarning = server.pendingMemoryWarning
        let displayedModelSwitch = server.pendingModelSwitch
        // Ollama-style layout: a left sidebar (New Chat / Launch / — later —
        // history) + a detail pane. No top model-control bar; the model
        // picker lives inline in the compose box (see ChatView) and the
        // model comes up on first send (implicit lifecycle). Search belongs
        // to the sidebar column beside macOS's native collapse control.
        Group {
            if quickstartVisible {
                // Setup owns the window (Paper 05.1.A). See ``onboardingShell``.
                onboardingShell
            } else {
                productionShell
            }
        }
        // `.windowResizability(.contentMinSize)` derives the window's floor
        // from this, so the shell states it once here rather than leaving it
        // to whatever the rail and the detail happen to add up to.
        .frame(minWidth: Self.minWindowWidth, minHeight: Self.minWindowHeight)
        .background {
            // Bridge the SwiftUI scene to the AppKit behaviours that need the
            // concrete main NSWindow: close interception, frame autosave, and
            // recovery from a display-layout change. This was documented as
            // the installation point but had never been mounted (#1590).
            WindowAccessor { window in
                AppDelegate.shared.attachMainWindow(window)
            }
            .frame(width: 0, height: 0)
        }
        .overlay {
            if showConversationSearch {
                conversationSearchOverlay
            } else if showCommandPalette {
                commandPaletteOverlay
            }
        }
        .animation(
            reduceMotion ? nil : .easeOut(duration: 0.15),
            value: presentedUpdateRelease?.version
        )
        .onChange(of: commandPaletteRequest.requestID) { _, requestID in
            showCommandPaletteFromRequest(requestID)
        }
        .onAppear {
            showCommandPaletteFromRequest(commandPaletteRequest.requestID)
        }
        .onAppear {
            if let requested = SidebarSectionRequest.consume() { section = requested }
        }
        .onReceive(NotificationCenter.default.publisher(for: SidebarSectionRequest.didRequest)) { _ in
            // Posted by the tray's "Connect a coding agent…" row.
            if let requested = SidebarSectionRequest.consume() { section = requested }
        }
        .onAppear { handleTrayModelSwitch() }
        .onReceive(NotificationCenter.default.publisher(for: ModelSwitchRequest.didRequest)) { _ in
            handleTrayModelSwitch()
        }
        .lifecycleModifiers(
            of: self,
            displayedMemoryWarning: displayedMemoryWarning,
            displayedModelSwitch: displayedModelSwitch
        )
        .sessionModifiers(of: self)
    }

    /// Middle section of the shell's modifier chain (lifecycle observers,
    /// the memory alert, and the model-switch dialog).
    ///
    /// Split for the same reason as ``applySessionModifiers(to:)`` — one
    /// chain of this size exceeds the type-checker's budget. Order is
    /// unchanged.
    @ViewBuilder
    fileprivate func applyLifecycleModifiers(
        to content: some View,
        displayedMemoryWarning: ModelSizing.MemoryWarning?,
        displayedModelSwitch: ServerManager.PendingModelSwitch?
    ) -> some View {
        content
        .onChange(of: readiness) { _, new in
            for chat in openChats { chat.startAndSendIntent.modelBecame(new) }
        }
        .onChange(of: queuedDownloads) { _, new in
            for (chat, download) in zip(openChats, new) {
                chat.startAndSendIntent.downloadBecame(download?.status)
            }
        }
        .onChange(of: server.state) { oldState, newState in
            // A chat-model replacement can keep the process or respawn it.
            // Dictation owns the same reconciliation entry point for both so
            // an enabled STT lane is resident before its hotkey reads Ready.
            dictation.serverStateDidChange(newState)
            if case .ready = oldState, case .stopped = newState {
                // A running model can mask an old inventory (for example one
                // captured before the models folder changed). After an unload
                // or stop, re-discover using the same override-aware path as
                // launch before offering Send. Startup transitions must not
                // reset the catalog the launch-time selection is waiting on.
                downloads.markCacheChanged()
            }
            // #223: clear the download-prompt CTA the moment the server
            // moves out of ``.idle``.
            if case .idle = newState {} else { autoStartPendingDownload = nil }
            // A stale "couldn't reach the model" banner is actioned once
            // the server reaches ``.ready`` again.
            if case .ready = newState {
                chat.clearStaleErrorBanner()
                temporaryChat.session?.chat.clearStaleErrorBanner()
                if server.downloadProgress.hasObservedGrowth {
                    downloads.markCacheChanged()
                }
                // Issue #1716: the child has just published which MCP servers
                // it connected to. Read it once here rather than polling —
                // the state only changes on a spawn or an explicit reload,
                // and both funnel through a point that refreshes.
                Task { await mcpCatalog.refresh() }
            } else {
                // Any non-ready state means no child is answering. Drop the
                // tool list: keeping it would let the chat loop advertise —
                // and try to execute — tools with no process behind them.
                mcpCatalog.clear()
            }
        }
        .onChange(of: experimentalDestinationState, initial: true) { _, state in
            // Removing an experimental destination while it is active must
            // never leave an unreachable detail pane on screen. Keep the
            // gates in one observation node so the already-large shell body
            // remains tractable for Swift's type checker. `initial: true`
            // also sanitises the selection on first appearance, so an app
            // launched with a now-disabled experimental tab still selected
            // (e.g. a persisted or deep-linked section) lands on Chat.
            section = Self.sectionAfterLocalSearchGateChange(current: section, enabled: state.localSearchEnabled)
            if !state.localSearchEnabled { localSearch.disappear() }
            section = Self.sectionAfterVideoGateChange(
                current: section,
                enabled: state.videoEnabled
            )
            section = Self.sectionAfterComputerUseGateChange(
                current: section,
                enabled: state.computerUseEnabled
            )
            section = Self.sectionAfterShareComputeGateChange(
                current: section,
                enabled: state.shareComputeEnabled
            )
            if !state.shareComputeEnabled { shareCompute.leave() }
        }
        .onChange(of: server.state) { _, newState in
            // Sync the picker breadcrumb when the server lands in
            // ``.ready(<alias>)`` against a different alias than shown.
            if case .ready(let serving) = newState,
               !serving.isEmpty,
               serving != alias,
               ContentView.shouldSyncChatAlias(
                   serving: serving,
                   catalogEntries: catalogEntries,
                   knownMediaAliases: knownNonChatAliases,
                   section: section
               ) {
                alias = serving
            }
            // Retire pending-Ready provenance the moment the app serves some
            // OTHER model. The record names the alias it is about precisely
            // so it can be falsified like this: once the user has moved on,
            // offering to confirm the old flow on the next launch would be
            // confirming something that is no longer true.
            if case .ready(let serving) = newState,
               quickstart.hasPendingReady,
               serving != quickstart.selection.alias {
                quickstart.clearPendingReady()
            }
        }
        .alert(
            displayedMemoryWarning?.title ?? "",
            isPresented: Binding(
                // #1503: when the Quickstart sheet is up it renders its OWN
                // in-sheet copy of this decision (this alert is anchored on
                // the parent, behind the full-window sheet, and cannot
                // present over it). Suppress here so we don't double-present
                // on macOS builds where an alert DOES stack above a sheet —
                // gated on the exact predicate QuickstartView presents on.
                get: {
                    server.pendingMemoryWarning != nil && !memoryWarningHandledByQuickstart
                },
                // SwiftUI writes `false` here AFTER a button action runs.
                // Both buttons already resolved the decision and cleared
                // `pendingMemoryWarning`, so an unconditional cancel would
                // immediately undo a "Load anyway" the user just picked.
                // Only treat this as a dismissal when nothing resolved it
                // (Esc, click-outside).
                set: {
                    if !$0, let warning = displayedMemoryWarning {
                        server.cancelPendingMemoryLoad(warning)
                    }
                }
            ),
            presenting: displayedMemoryWarning
        ) { warning in
            Button("Cancel", role: .cancel) {
                if let running = runningAlias { alias = running }
                server.cancelPendingMemoryLoad(warning)
            }
            .accessibilityIdentifier("MemoryWarning.Cancel")
            Button(warning.confirmTitle, role: .destructive) {
                server.confirmPendingMemoryLoad(warning)
            }
            .accessibilityIdentifier("MemoryWarning.Confirm")
        } message: { warning in
            Text(warning.message)
        }
        .confirmationDialog(
            displayedModelSwitch?.risk.title ?? "",
            isPresented: Binding(
                get: { server.pendingModelSwitch != nil },
                set: {
                    if !$0, let request = displayedModelSwitch {
                        if alias == request.risk.targetAlias {
                            alias = request.risk.currentAlias
                        }
                        server.cancelPendingModelSwitch(request)
                    }
                }
            ),
            titleVisibility: .visible,
            presenting: displayedModelSwitch
        ) { request in
            Button("Switch", role: .destructive) {
                server.confirmPendingModelSwitch(request)
            }
            .accessibilityIdentifier("ModelSwitchGuard.Confirm")
            Button("Cancel", role: .cancel) {
                if alias == request.risk.targetAlias {
                    alias = request.risk.currentAlias
                }
                server.cancelPendingModelSwitch(request)
            }
            .accessibilityIdentifier("ModelSwitchGuard.Cancel")
        } message: { request in
            Text("Switching to \(ModelDisplayName.name(for: request.risk.targetAlias)) may interrupt those responses.")
        }
    }

    /// Second half of the shell's modifier chain.
    ///
    /// Split out purely so the type-checker solves two moderate expressions
    /// instead of one that exceeds its budget: `body` had grown past the
    /// solver's limit and failed to compile with
    /// "unable to type-check this expression in reasonable time".
    /// Order is preserved exactly — these modifiers still apply after the
    /// ones that remain in `body`.
    @ViewBuilder
    fileprivate func applySessionModifiers(to content: some View) -> some View {
        content
        .onChange(of: settingsRouter.quickstartReturnGeneration) { _, _ in
            quickstartDismissedThisSession = false
        }
        // Per-fetch approval for the ``browse`` tool. Skipped entirely when
        // the user has turned on auto-approve in Settings (resolved before a
        // request is ever published), so it only appears on a real prompt.
        .modifier(BrowseApprovalDialog(store: browseApproval))
        .modifier(BackgroundSetupDriver(
            coordinator: quickstart, downloads: downloads, server: server, selectedAlias: alias,
            catalogEntry: catalogEntries.first { $0.alias == alias }, catalogGeneration: catalogGeneration
        ))
        // Issue #1716: per-tool consent for MCP connector tools. Same shape as
        // the browse sheet above — an MCP server is an arbitrary local process,
        // so "may the model run this" is a decision that belongs on screen.
        .modifier(MCPToolApprovalDialog(store: mcpApproval))
        .modifier(TemporaryChatExitDialog(controller: temporaryChat))
        .onAppear {
            githubStarPrompt.startMonitoringUserActivity()
            githubStarPrompt.updatePresentationContext(starPromptPresentationContext)
        }
        .onDisappear { githubStarPrompt.stopMonitoringUserActivity() }
        .onChange(of: starPromptPresentationContext) { _, context in
            githubStarPrompt.updatePresentationContext(context)
        }
        .task { await restorePersistedSession() }
        // Keyed exactly as the picker's own catalog task: re-fetch when
        // the engine binary appears and whenever the set of models on
        // disk changes anywhere in the app. Routed through the shared
        // ``ModelCatalogCache`` so owning a second reader here costs no
        // extra subprocess.
        .task(id: ModelPickerBar.PickerCatalogKey(
            binaryPath: server.binaryPath,
            cacheGeneration: downloads.cacheGeneration,
            refreshEnabled: true
        )) {
            await refreshCatalogSnapshot()
        }
        // Resolve resident audio names even when the Audio tab has not been opened.
        .task(id: "\(server.binaryPath?.path ?? "")|\(downloads.cacheGeneration)|\(!server.residency.audioLanes.isEmpty)") {
            if !server.residency.audioLanes.isEmpty {
                await audio.refreshCatalog()
            }
        }
        // The selected chat alias may be a secondary resident model rather
        // than the process-owning `servingAlias`. Fetch its exact live profile
        // whenever that selection becomes resident so photo admission follows
        // the lane that will actually receive the request.
        .task(id: SelectedModelProfileKey(
            alias: alias,
            isResident: server.isModelResident(alias),
            port: server.activePort,
            bearer: server.activeBearer
        )) {
            let requestedAlias = alias
            server.clearActiveModelProfile()
            await refreshSelectedModelProfile(for: requestedAlias)
        }
        .task {
            while !Task.isCancelled {
                await server.refreshResidency()
                try? await Task.sleep(for: .seconds(5))
                guard !Task.isCancelled else { return }
                // Reuse the existing local residency cadence as recovery for
                // a transient profile timeout/non-2xx. A pending speculative
                // runtime is also intentionally refreshed: the BatchGenerator
                // is lazy, so its install gate may finish only when the first
                // request starts. Active/unavailable are terminal for this
                // generator; a replacement clears the whole profile via the
                // existing bearer/session lifecycle.
                let profile = server.activeModelProfile
                let mismatched: Bool
                let speculativePending: Bool
                if let profile {
                    mismatched = profile.id.caseInsensitiveCompare(alias) != .orderedSame
                    speculativePending = profile.needsLiveProfileRefresh
                } else {
                    mismatched = true
                    speculativePending = false
                }
                if mismatched || speculativePending {
                    await refreshSelectedModelProfile(for: alias)
                }
            }
        }
    }

    private func refreshSelectedModelProfile(for requestedAlias: String) async {
        guard server.isModelResident(requestedAlias) else { return }
        let requestedPort = server.activePort
        let requestedBearer = server.activeBearer
        let profile = await ServerProfileFetcher.fetch(
            baseURL: ChatStreamClient.loopbackURL(port: requestedPort),
            alias: requestedAlias,
            bearer: requestedBearer
        )
        guard !Task.isCancelled,
              alias == requestedAlias,
              server.activePort == requestedPort,
              server.activeBearer == requestedBearer,
              server.isModelResident(requestedAlias),
              let profile else { return }
        server.applyActiveModelProfile(profile, forAlias: requestedAlias)
    }

    /// First-run setup, filling the window (Paper 05.1.A).
    ///
    /// ## Why this is not a sheet
    ///
    /// It was one, and that was the defect. `.sheet` on macOS is a
    /// document-modal panel: AppKit sizes it to its content's ideal width,
    /// insets it, rounds its corners and leaves the parent window visible
    /// around and behind it. So onboarding rendered as a centred card floating
    /// over a dimmed chat surface — the exact composition 05.1.A rules out
    /// ("no dimmed application, no modal card floating over a live app, no
    /// composer, no production sidebar and no status strip behind it"). Worse,
    /// the sheet settled at its 620pt minimum, which is below the 820pt
    /// breakpoint, so the rail collapsed to its compact strip on a 1440pt
    /// display and the full-height rail was effectively unreachable.
    ///
    /// Replacing the shell instead of covering it makes the geometry correct
    /// by construction: this view IS the window's content, so it fills
    /// everything below the native title bar, has no corner radius of its own,
    /// and there is nothing behind it to show through. The title bar and its
    /// traffic lights are untouched — "full window" here means the app's
    /// content area, never macOS fullscreen.
    ///
    /// Nothing about the state machine moves with it. ``quickstartVisible`` is
    /// the same predicate that gated the sheet, and every alert, dialog and
    /// task modifier stays attached to the root above this branch, so approval
    /// dialogs and launch auto-start behave exactly as before.
    @ViewBuilder
    private var onboardingShell: some View {
        quickstartSurface
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(RapidTheme.surfaceCanvas)
            // The last resort for a dismissal request that did not come from a
            // visible control. Every Step 2 micro-stage, the hero and both
            // warning screens carry a `.cancelAction` control, and AppKit
            // resolves Escape against those first — so this only ever fires on
            // the screens that have none (downloading, Ready, a failure), where
            // it reproduces exactly what the sheet's own dismissal used to do.
            .onExitCommand {
                if quickstart.retreatWithinStep2() { return }
                quickstartDismissedThisSession = true
                quickstart.skipForNow()
            }
    }

    /// The ordinary application shell: sidebar, detail pane, download
    /// strip, log drawer and status footer.
    ///
    /// Swapped out wholesale while setup is owed, rather than dimmed
    /// behind it — see ``onboardingShell``.
    @ViewBuilder
    private var productionShell: some View {
        VStack(spacing: 0) {
            // #1588: this recovery path existed since the app was introduced
            // but was never mounted, so a failed Finder replacement was
            // detected and then silently discarded.
            FailedReplaceBanner()
            // Suppresses itself while the banner above is showing — see the
            // note in `WhatsNewBanner.body`. They are NOT mutually exclusive
            // by construction any more: the upgrade notice is sticky until the
            // user acknowledges it.
            WhatsNewBanner()
            if let campaign,
               !UserDefaults.standard.bool(forKey: campaign.dismissalKey) {
                CampaignBanner(
                    campaign: campaign,
                    actionState: campaignActionState(for: campaign),
                    onAction: performCampaignAction,
                    onDismiss: { dismissCampaign(campaign) }
                )
            }
            NavigationSplitView {
                SidebarView(
                    isCompact: usesCompactRail,
                    selection: $section,
                    localSearchEnabled: localSearchEnabled,
                    onFocusLocalSearch: { localSearch.focusRequest += 1 },
                    videoGenerationEnabled: videoGenerationEnabled,
                    computerUseEnabled: computerUseEnabled,
                    shareComputeEnabled: shareComputeEnabled,
                    shareComputeActive: shareCompute.state.isActive,
                    cuaViewModel: cuaServer.viewModel,
                    chat: chat,
                onNewChat: {
                    temporaryChat.leave {
                        chat.newConversation()
                        section = .chat
                    }
                },
                onSearchChats: {
                    openConversationSearch()
                },
                onSelectConversation: { id in
                    temporaryChat.leave {
                        chat.selectConversation(id)
                        section = .chat
                    }
                },
                server: server,
                catalogEntries: catalogEntries,
                audioCatalogEntries: audio.audioModels,
                hasActiveModelWork: hasActiveModelWork
            )
            // v1.0: the rail paints an explicit warm surface rather than
            // inheriting the system sidebar material. The material is a
            // cool translucent grey that fought the warm canvas beside
            // it — the two planes read as belonging to different apps.
            .background(RapidTheme.surfaceSidebar)
            // Pinned to a single value in the compact state: the collapsed
            // rail is a fixed 64pt object, and leaving a min/ideal/max range
            // there would let the divider be dragged into a width the icon
            // rail has no layout for.
            .navigationSplitViewColumnWidth(
                min: usesCompactRail ? SidebarView.compactWidth : SidebarView.columnMinWidth,
                ideal: usesCompactRail ? SidebarView.compactWidth : SidebarView.columnIdealWidth,
                max: usesCompactRail ? SidebarView.compactWidth : SidebarView.columnMaxWidth
            )
            } detail: {
                detailArea
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                // Detail floor dropped 520 → 440 alongside the narrower
                // rail, back when the window floor was 640 and the old pair
                // (190 sidebar + 520 detail) over-committed it by 70pt —
                // which is what forced horizontal clipping instead of
                // graceful compression. The floor is 720 now, so this has
                // 80pt of slack; it stays at 440 because it is the detail's
                // own minimum, not a number derived from the window.
                //
                // WIDTH ONLY, deliberately. There used to be a matching
                // `minHeight` here — first `Self.minWindowHeight`, then a
                // smaller "budgeted" number — and both were wrong for the same
                // reason: the detail is a scrolling surface with no natural
                // vertical minimum, so any figure it claims is one it will not
                // give back. Claiming 560 meant the detail alone committed
                // every point the window could shrink to, and the log drawer
                // and status footer stacked under it had to come out of
                // nothing; the footer, being last, was what disappeared.
                //
                // The vertical floor belongs to the window and is stated once,
                // at the root of this view. A row that must keep its height
                // (the drawer, the footer) declares one; the detail absorbs
                // whatever is left and compresses when the others need room.
                // That is the whole invariant, and it needs no arithmetic
                // between the three.
                .frame(minWidth: 440)
                    .background(RapidTheme.surfaceCanvas)
            }
            // Drives the responsive rail. Measured on the split view itself,
            // which is the shell's full width — the rail collapsing does not
            // change this number, so there is no feedback loop between the
            // measurement and the decision it feeds.
            .background {
                GeometryReader { proxy in
                    Color.clear
                        .onAppear { shellWidth = proxy.size.width }
                        .onChange(of: proxy.size.width) { _, width in
                            shellWidth = width
                        }
                }
                .accessibilityHidden(true)
            }
            // Background pulls are process-wide, not chat-only.  Keep their
            // progress visible whichever sidebar destination is selected.
            DownloadStrip(
                downloads: downloads,
                composerOwnedAlias: section == .chat && !quickstartVisible
                    && ContentView.mainAreaBranch(for: server.state) == .chat
                    && ComposerLoadStatus.ownsDownload(readiness: readiness, status: downloads.job(for: alias)?.status)
                    ? alias : nil,
                isResident: { alias in
                    if server.residency.contains(alias) { return true }
                    if case .ready(let readyAlias) = server.state { return readyAlias == alias }
                    return false
                },
                lane: { alias in
                    guard let entry = catalogEntries.first(where: { $0.alias == alias }) else { return nil }
                    return ModelSelectionPurpose.allCases.first(where: { $0.accepts(entry) })
                },
                isStarting: { alias in
                    let startingAlias: String?
                    if case .starting(let alias) = server.state { startingAlias = alias }
                    else { startingAlias = nil }
                    return Self.isStartingDownload(
                        alias: alias, serverStartingAlias: startingAlias,
                        quickstartVisible: quickstartVisible, quickstartAlias: quickstart.selection.alias,
                        quickstartPhase: quickstart.phase
                    )
                }
            )
            if showLogs {
                LogDrawer(server: server, onClose: hideLogs)
                    // Floor and ideal are both header-inclusive so the LOG
                    // keeps the 100/150 it had before the header existed. The
                    // 220 ceiling is left alone on purpose: it bounds what the
                    // drawer may take from the shell, not what it promises to
                    // show, and raising it would take space the detail keeps.
                    .frame(
                        minHeight: Self.logDrawerMinHeight,
                        idealHeight: 150 + Self.logDrawerHeaderHeight,
                        maxHeight: 220
                    )
                    .accessibilityIdentifier("ContentView.LogDrawer")
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }
            // Compact update strip occupies its own row above the footer,
            // keeping model readiness and composer actions unobstructed.
            if let release = presentedUpdateRelease {
                UpdateDiscoveryCard(
                    release: release,
                    sparkleEnabled: sparkleUpdater.isEnabled,
                    sparkleCanCheck: sparkleUpdater.canCheckForUpdates,
                    releaseURL: Self.missingOverlayDownloadURL(for: release),
                    onUpdate: {
                        Task { await updater.check() }
                        Self.handOffUpdate(
                            version: release.version,
                            start: sparkleUpdater.checkForUpdates
                        ) { updateHandedOffVersion = $0 }
                    },
                    onDismiss: {
                        dismissedUpdateVersion = release.version
                    }
                )
            }
            statusFooter
        }
        .overlay(alignment: .bottomTrailing) {
            // Same suppression gate as the update card: the star prompt is a
            // bottom-trailing overlay that can land on the surface under
            // review.
            if githubStarPrompt.newsletterPresented, !Self.suppressesReviewChrome() {
                NewsletterPromptCard()
                    .padding(.trailing, 16)
                    .padding(.bottom, 40)
                    .zIndex(20)
            } else if githubStarPrompt.isPresented, !Self.suppressesReviewChrome() {
                GitHubStarPromptCard()
                    .padding(.trailing, 16)
                    .padding(.bottom, 40)
                    .zIndex(20)
            }
        }
        .task {
            // Keep the former disclosure timing: default-on policy begins only
            // after Quickstart gives way to the ordinary product shell. There
            // is no launch banner or acknowledgement step.
            await telemetryLifecycle.start()
        }
    }

    /// The chat on screen: the unsaved one while temporary mode is on.
    private var activeChat: ChatViewModel { temporaryChat.session?.chat ?? chat }

    private var hasActiveModelWork: Bool {
        let dictationIsBusy: Bool = switch dictation.phase {
        case .preparingModel, .starting, .recording, .transcribing: true
        case .off, .idle: false
        }

        return chat.isStreaming
            || (temporaryChat.session?.chat.isStreaming ?? false)
            || imageGen.isGenerating
            || audio.isBusy
            || video.hasLiveActiveJobs
            || video.isSubmitting
            || video.isPreparing
            || dictationIsBusy
    }

    private var starPromptPresentationContext: PromptScheduler.PresentationContext {
        let campaignIsVisible = campaign.map {
            !UserDefaults.standard.bool(forKey: $0.dismissalKey)
        } ?? false

        return .init(
            isBusy: hasActiveModelWork,
            hasBlockingSurface: quickstartVisible
                || campaignIsVisible
                || showConversationSearch
                || server.pendingMemoryWarning != nil
                || server.pendingModelSwitch != nil
                || browseApproval.pendingRequest != nil
                || mcpApproval.pendingRequest != nil
                || showCommandPalette
        )
    }

    private var commandPaletteOverlay: some View {
        GeometryReader { proxy in
            ZStack {
                Color.black.opacity(0.28)
                    .ignoresSafeArea()
                    .contentShape(Rectangle())
                    .onTapGesture { showCommandPalette = false }
                    .accessibilityHidden(true)

                CommandPaletteView(
                    onRun: runCommandPaletteAction,
                    onDismiss: { showCommandPalette = false }
                )
                .frame(
                    width: min(620, max(480, proxy.size.width - 64)),
                    height: min(460, max(340, proxy.size.height - 80))
                )
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .accessibilityIdentifier("ContentView.CommandPalette")
    }

    private func runCommandPaletteAction(_ command: CommandPalette.Command) {
        showCommandPalette = false
        switch command {
        case .newChat:
            temporaryChat.leave {
                chat.newConversation()
                section = .chat
            }
        case .toggleTemporaryChat:
            section = .chat
            temporaryChat.toggle()
        case .searchChats:
            openConversationSearch()
        case .images:
            section = .images
        case .audio:
            section = .audio
        case .launch:
            section = .launch
        case .settings:
            openWindow(id: "settings")
        case .modelManagement:
            settingsRouter.route(to: .modelManagement) {
                openWindow(id: "settings")
            }
        case .connectors:
            settingsRouter.route(to: .experimentalFeatures) {
                openWindow(id: "settings")
            }
        case .serverLogs:
            showLogs.toggle()
        case .exportDiagnostics:
            DiagnosticsBundle.exportViaSavePanel(server: server)
        case .checkUpdates:
            Task { await updater.check() }
            if sparkleUpdater.isEnabled {
                if sparkleUpdater.canCheckForUpdates {
                    sparkleUpdater.checkForUpdates()
                } else {
                    settingsRouter.route(to: .app) {
                        openWindow(id: "settings")
                    }
                }
            } else {
                settingsRouter.route(to: .app) {
                    openWindow(id: "settings")
                }
            }
        }
    }

    private func openConversationSearch() {
        showCommandPalette = false
        showConversationSearch = true
    }

    private func showCommandPaletteFromRequest(_ requestID: UInt) {
        guard commandPaletteRequest.consume(requestID) else { return }
        showConversationSearch = false
        showCommandPalette = true
    }

    private var conversationSearchOverlay: some View {
        GeometryReader { proxy in
            ZStack {
                Color.black.opacity(0.28)
                    .ignoresSafeArea()
                    .contentShape(Rectangle())
                    .onTapGesture { showConversationSearch = false }
                    .accessibilityHidden(true)

                ConversationSearchView(
                    conversations: chat.conversations,
                    now: Date(),
                    onNewChat: {
                        showConversationSearch = false
                        temporaryChat.leave {
                            chat.newConversation()
                            section = .chat
                        }
                    },
                    onSelectConversation: { id in
                        showConversationSearch = false
                        temporaryChat.leave {
                            chat.selectConversation(id)
                            section = .chat
                        }
                    },
                    onDismiss: { showConversationSearch = false }
                )
                .frame(
                    width: min(680, max(480, proxy.size.width - 64)),
                    height: min(560, max(400, proxy.size.height - 80))
                )
                .padding(RapidTheme.Space.xl)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .transition(.opacity)
        .zIndex(10)
    }

    // MARK: - Readiness (the one shared lifecycle value)

    private func performCampaignAction(_ action: Campaign.Action) {
        switch action {
        case .pullModel(let model):
            _ = downloads.startDownload(alias: model.alias, hfPath: model.hfRepo)
        }
    }

    private func campaignActionState(for campaign: Campaign) -> Campaign.ActionState {
        switch campaign.action {
        case .pullModel(let model):
            let alias = model.alias
            let downloadState: Campaign.DownloadState? = switch downloads.job(for: alias)?.status {
            case .running: .running
            case .completed:
                downloads.job(for: alias)?.completedCacheGeneration.map {
                    .completed(cacheGeneration: $0)
                } ?? .retryable
            case .failed, .cancelled: .retryable
            case nil: nil
            }
            return Campaign.actionState(
                download: downloadState,
                isCached: catalogEntries.first(where: { $0.alias == alias })?.cached == true,
                catalogLoaded: catalogLoaded,
                catalogGeneration: catalogGeneration,
                currentGeneration: downloads.cacheGeneration
            )
        }
    }

    private func dismissCampaign(_ dismissed: Campaign) {
        UserDefaults.standard.set(true, forKey: dismissed.dismissalKey)
        campaign = nil
    }

    /// The window's single readiness value.
    ///
    /// Resolved once per render and handed to both the chat surface and
    /// the Launch page, so "what state is the model in" has exactly one
    /// answer at any instant. See ``ModelReadiness`` for the precedence
    /// rules and the copy contract.
    private var readiness: ModelReadiness {
        // Ownership outlives an error snapshot until the process group is
        // reaped. Do not offer a local Start that the server must reject.
        if !shareCompute.canEditProviderKey { return .sharingCompute }
        return ModelReadiness.resolve(
            serverState: server.readinessState(for: alias),
            alias: alias,
            cacheState: cacheState(for: alias),
            sizeText: sizeText(for: alias),
            progress: progressSnapshot,
            failure: readinessFailure,
            startupFailure: server.startupFailure,
            downloadInFlight: downloads.isDownloading(alias)
        )
    }

    /// The failure to present on the initiating surface, if any.
    ///
    /// A resident-load rejection published by ``ServerManager`` (#1838) is the
    /// freshest, most specific signal about whether the selected model can
    /// load — the engine's own rejection reason, not flattened to a generic
    /// "couldn't start". It wins over a turn-level ``chat`` failure so a
    /// banner-initiated load that the engine rejects shows its reason here on
    /// the chat surface, not only in the log pane. When no load was rejected,
    /// fall back to the chat failure exactly as before.
    private var readinessFailure: ModelReadiness.Failure? {
        if let load = server.residentLoadFailure(for: alias) {
            return ModelReadiness.Failure(message: load.message, alias: load.alias)
        }
        return activeChat.lastError.map {
            ModelReadiness.Failure(
                message: $0,
                kind: activeChat.lastFailureKind,
                // The alias the failure is ABOUT — not the one
                // currently selected. Passing `alias` here is what
                // let a failure follow the user onto whatever model
                // they picked next.
                alias: activeChat.lastFailureAlias
            )
        }
    }

    /// Progress is only read while the selected model is being downloaded
    /// or while the server is actually starting.
    ///
    /// This is an observation-scope decision, not a cosmetic one.
    /// ``DownloadProgress`` republishes every 500 ms, and reading it in
    /// this view's body registers ``ContentView`` — and therefore the
    /// whole split view — as an observer. Gating each source keeps that
    /// half-second churn confined to the window where the banner genuinely
    /// needs it. The sidecar job must win: download-only pulls leave the
    /// server idle, and are the source of truth also shown in DownloadStrip.
    private var progressSnapshot: ModelReadiness.ProgressSnapshot? {
        if let job = downloads.job(for: alias), case .running = job.status {
            return Self.progressSnapshot(from: job.progress)
        }
        guard case .starting = server.state else { return nil }
        return Self.progressSnapshot(from: server.downloadProgress)
    }

    static func progressSnapshot(from progress: DownloadProgress) -> ModelReadiness.ProgressSnapshot {
        ModelReadiness.ProgressSnapshot(
            activity: progress.startupActivity,
            subtitle: progress.progressSubtitle,
            fraction: progress.progressFraction,
            bytesDownloaded: progress.hasDiskObservation ? progress.bytesDownloaded : nil,
            totalBytes: progress.totalBytes,
            etaText: progress.etaText
        )
    }

    /// What we know about this alias' weights — see the ``resolve`` docs
    /// for why neither unknown state resolves to "download".
    private func cacheState(for alias: String) -> ModelReadiness.CacheState {
        Self.readinessCacheState(
            for: alias, entries: catalogEntries,
            loaded: catalogLoaded && catalogGeneration == downloads.cacheGeneration,
            pendingDownloadAlias: autoStartPendingDownload?.alias(at: downloads.cacheGeneration)
        )
    }

    static func readinessCacheState(
        for alias: String, entries: [ModelEntry], loaded: Bool,
        pendingDownloadAlias: String? = nil
    ) -> ModelReadiness.CacheState {
        guard !alias.isEmpty else { return .catalogPending }
        if pendingDownloadAlias == alias { return .notOnDisk }
        // A previous generation is not evidence that weights are missing.
        guard loaded, !entries.isEmpty else { return .catalogPending }
        guard let entry = entries.first(where: { $0.alias == alias }) else {
            return .notInCatalog
        }
        return entry.cached ? .onDisk : .notOnDisk
    }

    /// Human download size for the readiness copy. Shares
    /// ``QuickstartView``'s formatter so onboarding and the composer
    /// quote the same number in the same units for the same model.
    private func sizeText(for alias: String) -> String? {
        guard !alias.isEmpty else { return nil }
        // The launch-time auto-start decision already formatted one for
        // the alias it picked; prefer it so the two paths can't disagree
        // by a rounding step.
        if let pending = autoStartPendingDownload,
           pending.alias == alias,
           let text = pending.sizeText {
            return text
        }
        let text = QuickstartView.sizeText(for: alias)
        return text.isEmpty ? nil : text
    }

    private func refreshCatalogSnapshot() async {
        guard let binary = server.binaryPath else { return }
        let refreshID = UUID()
        catalogRefreshID = refreshID
        let generation = downloads.cacheGeneration
        let discovery = await CachedModelDiscovery.discover(
            cacheURL: BundledModel.userHFCacheURL(
                environment: ProcessInfo.processInfo.environment,
                preferredOverride: CachedModelDiscovery.requestedOverrideURL()
            )
        ) {
            // Keep healthy-path ordering: installed Quickstart weights must
            // have their cache links before the inventory is captured.
            await Self.ensureStartupModelLinks(generation: generation)
            let result = await ModelCatalogCache.shared.discoveryResult(binary: binary, generation: generation)
            if let failure = result.failure { throw failure }
            return result.entries
        }
        var loaded = discovery.entries
        var failure = discovery.failure
        guard !Task.isCancelled, catalogRefreshID == refreshID,
              generation == downloads.cacheGeneration else { return }
        if loaded.isEmpty,
           case .pendingCatalog = restoredChatAlias,
           !catalogRestoreRetryAttempted {
            catalogRestoreRetryAttempted = true
            await ModelCatalogCache.shared.invalidate()
            let retried = await ModelCatalogCache.shared.discoveryResult(
                binary: binary,
                generation: generation
            )
            loaded = retried.entries
            failure = retried.failure
            guard !Task.isCancelled, catalogRefreshID == refreshID,
                  generation == downloads.cacheGeneration else { return }
        }
        catalogDiscoveryFailure = failure
        catalogEntries = loaded
        // The tray lists downloaded models even if the chat picker never loads
        // (e.g. first launch that ends on the Launch page). A failed read
        // keeps the last good list instead of hiding the submenu.
        if failure == nil || !loaded.isEmpty {
            TrayModelSource.publish(catalog: loaded)
        }
        catalogGeneration = generation
        catalogLoaded = true
        // Resolve a deferred tray switch on the first load either way, so a
        // failed discovery cannot leave it to fire on a much later refresh.
        if let target = pendingTrayModelSwitch {
            pendingTrayModelSwitch = nil
            if catalogDiscoveryFailure == nil { applyTrayModelSwitch(target) }
        }
        if case .pendingCatalog = restoredChatAlias,
           catalogDiscoveryFailure == nil,
           !loaded.isEmpty || catalogRestoreRetryAttempted {
            await restorePersistedSession(
                catalog: loaded,
                emptyCatalogIsAuthoritative: loaded.isEmpty
            )
        }
    }

    /// Perform the readiness banner's next-step action.
    ///
    /// Lives here rather than in ``ChatView`` because starting a model is
    /// a window-level concern — the Launch page raises the same actions.
    /// Start routes through ``ServerManager.ensureServing`` so the action also
    /// replaces a different resident model (for example after using Images).
    /// ``ensureServing`` delegates its cold-start leg to ``start``, preserving
    /// the launch flags and live free-memory guard (#1435).
    private func performReadinessAction(_ action: ModelReadiness.Action) {
        switch action {
        case .chooseModel:
            // Re-enter the existing RAM-aware chooser. Model Management is a
            // cache inspector and cannot actually select or start a chat
            // model, so routing there would leave the no-model state intact.
            // Recovery from Chat must finish in Chat, whatever was picked on
            // the welcome screen before.
            OnboardingIntent.chat.save()
            quickstart.returnToChooser()
            quickstartDismissedThisSession = false
            modelChoiceRecoveryRequested = true
        case .download(let target):
            downloadModel(target)
        case .start(let target):
            startModel(target)
        case .retry(let target):
            // Clear the failure first, or the banner would stay in its
            // failed state until the next server transition lands and
            // the user would read "Couldn't start X" while X is starting.
            activeChat.clearStaleErrorBanner()
            startModel(target)
        case .restart(let target):
            activeChat.clearStaleErrorBanner()
            restartModel(target)
        case .openStartupLog:
            showLogs = true
        case .openModelManagement:
            settingsRouter.route(.openModelManagement) {
                openWindow(id: "settings")
            }
        }
    }

    private struct QueuedDownload: Equatable {
        let message: UUID
        let status: DownloadManager.Job.Status?
    }

    /// The saved chat waits behind a temporary one and keeps its message.
    private var openChats: [ChatViewModel] { [chat] + (temporaryChat.session.map { [$0.chat] } ?? []) }

    /// The download each queued message waits on, watched here because its
    /// chat may be off screen when it ends.
    private var queuedDownloads: [QueuedDownload?] {
        openChats.map { chat in
            guard let pending = chat.startAndSendIntent.pending, pending.wait == .download else { return nil }
            return QueuedDownload(message: pending.id, status: downloads.job(for: pending.alias)?.status)
        }
    }

    private func startModel(_ target: String) {
        let intentChat = activeChat
        let intentID = intentChat.startAndSendIntent.pending.flatMap { $0.alias == target ? $0.id : nil }
        Task {
            let served = await serveReadinessModel(target)
            // ensureServing waits for its own memory decision and confirmed launch.
            // Completion while still needsStart therefore means declined/not started;
            // pendingMemoryWarning alone is unsafe (it disappears during confirmation).
            if let intentID { intentChat.startAndSendIntent.finishStartAttempt(intentID, served: served) }
        }
    }

    private func serveReadinessModel(_ target: String) async -> Bool {
        let catalogEntry = catalogEntries.first(where: { $0.alias == target })
        let hfPath = catalogEntry?.hfRepo
        let catalogEntryHint = catalogEntry.map {
            ServerManager.CatalogEntryHint(
                entry: $0,
                generation: catalogGeneration
            )
        }
        // ``ensureServing`` via the shared helper, NOT ``server.start``: start is
        // cold-start only and no-ops while a different model (e.g. an Images
        // checkpoint) is resident, silently dropping the switch (#1739).
        return await server.ensureServing(
            alias: target,
            hfPath: hfPath,
            estimatedMemoryGB: nil,
            replacementGroup: .assistant,
            catalogEntryHint: catalogEntryHint
        )
    }

    /// Fetch the weights WITHOUT loading them. The ``download`` action only
    /// promises a download; the model becomes ``needsStart`` when the bytes
    /// land and the user starts it explicitly. Same download-only path the
    /// picker's "Download in background" uses.
    private func downloadModel(_ target: String) {
        let entry = catalogEntries.first(where: { $0.alias == target })
        _ = downloads.startDownload(alias: target, hfPath: entry?.hfRepo, totalBytes: entry?.displayedModelSize?.byteCount)
    }

    /// Tray "Switch model": behave exactly like picking the row in the Chat
    /// picker (``selectChatModel`` swaps the resident assistant). Dropped while
    /// onboarding is showing or when the model is no longer downloaded.
    private func handleTrayModelSwitch() {
        guard let target = ModelSwitchRequest.consume() else { return }
        // A window reopened from the tray may not have its catalog yet; apply
        // once it loads instead of reading "not downloaded" and dropping it.
        guard catalogLoaded else { pendingTrayModelSwitch = target; return }
        applyTrayModelSwitch(target)
    }

    private func applyTrayModelSwitch(_ target: String) {
        guard !quickstartVisible,
              catalogEntries.contains(where: { $0.alias == target && $0.cached })
        else { return }
        section = .chat
        alias = target
        selectChatModel(target)
    }

    private func selectChatModel(_ target: String) {
        userSelectionRevision &+= 1
        // Selecting an on-disk model is an activation request: load it and
        // release the previous assistant immediately. An uncached selection
        // still waits for the explicit Download & start action, so browsing
        // the catalog never starts a multi-GB network transfer by itself.
        let entry = catalogEntries.first(where: { $0.alias == target })
        guard Self.activatesChatModelOnSelection(
            isResident: server.isModelResident(target),
            isCached: entry?.cached == true
        ) else { return }
        let hfPath = entry?.hfRepo
        let catalogEntryHint = entry.map {
            ServerManager.CatalogEntryHint(
                entry: $0,
                generation: catalogGeneration
            )
        }
        Task {
            _ = await server.ensureServing(
                alias: target,
                hfPath: hfPath,
                estimatedMemoryGB: nil,
                replacementGroup: .assistant,
                catalogEntryHint: catalogEntryHint
            )
        }
    }

    static func activatesChatModelOnSelection(
        isResident: Bool,
        isCached: Bool
    ) -> Bool {
        isResident || isCached
    }

    private func restartModel(_ target: String) {
        let catalogEntry = catalogEntries.first(where: { $0.alias == target })
        let hfPath = catalogEntry?.hfRepo
        let catalogEntryHint = catalogEntry.map {
            ServerManager.CatalogEntryHint(
                entry: $0,
                generation: catalogGeneration
            )
        }
        Task {
            await server.stop()
            _ = await server.ensureServing(
                alias: target,
                hfPath: hfPath,
                estimatedMemoryGB: nil,
                replacementGroup: .assistant,
                catalogEntryHint: catalogEntryHint
            )
        }
    }

    // MARK: - Detail routing

    /// The detail pane: the chat surface, or the Launch page, per the
    /// sidebar selection.
    @ViewBuilder
    private var detailArea: some View {
        switch section {
        case .chat:
            mainArea
        case .artifacts:
            ArtifactLibraryView(
                library: artifactLibrary,
                conversations: chat.conversations,
                onOpenConversation: { id in
                    chat.selectConversation(id)
                    section = .chat
                }
            )
        case .search:
            if localSearchEnabled {
                LocalSearchView(server: server, model: localSearch, onStartModel: {
                    await serveReadinessModel(alias.isEmpty ? (ServerManager.lastServedAlias() ?? QuickstartCoordinator.defaultChoice.alias) : alias)
                }, onOpenSettings: {
                    settingsRouter.requestedCategory = .app
                    openWindow(id: "settings")
                }, onAskFolder: { folder in
                    temporaryChat.leave {
                        chat.startFolderChat(folderID: folder.id, title: LocalSearchPath.folderTitle(folder.path))
                        section = .chat
                    }
                }, folderChatAvailable: chat.folderChatAvailable, onFolderChatSettings: {
                    settingsRouter.requestedCategory = .experimentalFeatures
                    openWindow(id: "settings")
                })
            } else {
                mainArea
            }
        case .images:
            ImagesView(viewModel: imageGen, server: server)
        case .audio:
            AudioView(viewModel: audio, server: server)
        case .video:
            if videoGenerationEnabled {
                VideoView(viewModel: video, server: server)
            } else {
                mainArea
            }
        case .computerUse:
            if computerUseEnabled {
                ComputerUseView(
                    cuaServer: cuaServer,
                    cuaViewModel: cuaServer.viewModel
                )
                .id(cuaServer.sessionID)
            } else {
                mainArea
            }
        case .launch:
            LaunchView(
                server: server,
                downloads: downloads,
                alias: $alias,
                knownNonChatAliases: knownNonChatAliases,
                readiness: readiness,
                onReadinessAction: performReadinessAction
            )
        case .benchmark:
            CommunityBenchmarkView(
                catalog: catalogEntries,
                preferredAliases: Self.communityBenchmarkPreferredAliases(
                    selectedChatAlias: alias, servingAlias: server.servingAlias,
                    lastServedAlias: ServerManager.lastServedAlias()
                ),
                binary: server.binaryPath,
                prepareServer: {
                    try await server.prepareForCommunityBenchmark()
                },
                releaseServer: { reservation in
                    server.finishCommunityBenchmark(
                        reservation,
                        restoringWith: { restoredAlias in
                            let entry = catalogEntries.first {
                                $0.alias == restoredAlias
                            }
                            let hint = entry.map {
                                ServerManager.CatalogEntryHint(
                                    entry: $0,
                                    generation: catalogGeneration
                                )
                            }
                            return await server.ensureServing(
                                alias: restoredAlias,
                                hfPath: entry?.hfRepo,
                                estimatedMemoryGB: nil,
                                replacementGroup: .assistant,
                                catalogEntryHint: hint
                            )
                        }
                    )
                },
                retainServerDuringDeferredReap: {
                    server.retainCommunityBenchmarkDuringDeferredReap($0)
                },
                // The public atomic feed identifies models by Hugging Face
                // repo id; the rest of the app speaks product aliases, so
                // the catalogue does the translation. Captured by value:
                // the adapter is Sendable and must not reach back into
                // view state from a background request.
                directory: CommunityBenchmarkAPIDirectory(
                    aliasForRepoID: { [entries = catalogEntries] repoID in
                        entries.first { $0.hfRepo == repoID }?.alias ?? repoID
                    }
                )
            )
        case .shareCompute:
            if shareComputeEnabled {
                ShareComputeView(
                    manager: shareCompute,
                    downloads: downloads,
                    catalog: catalogEntries,
                    catalogLoaded: catalogLoaded
                )
            } else {
                mainArea
            }
        }
    }

    // MARK: - Main area

    @ViewBuilder
    private var mainArea: some View {
        switch ContentView.mainAreaBranch(for: server.state) {
        case .chat:
            let imageAvailability = imageInputAvailability(for: alias)
            ChatView(
                viewModel: activeChat,
                server: server,
                alias: $alias,
                knownNonChatAliases: knownNonChatAliases,
                readiness: readiness,
                startsAfterDownload: quickstart.backgroundSetup?.startsModel(alias) == true,
                loadProgress: readiness.isWorking ? progressSnapshot : nil,
                supportsImageInput: imageAvailability.isAvailable,
                imageInputUnavailableMessage: imageAvailability.unavailableMessage,
                onUserModelSelection: selectChatModel,
                onReadinessAction: performReadinessAction,
                onOpenAgentSetup: { section = .launch },
                composerFocusRequest: composerFocusRequest,
                documentCache: temporaryChat.session?.documentCache ?? .shared,
                allowsConversationInstructions: !temporaryChat.isActive,
                isTemporary: temporaryChat.isActive,
                retainedDraftOwners: temporaryChat.isActive
                    ? Set(chat.conversations.map(\.id)).union([chat.activeConversationID])
                    : []
            )
            .overlay(alignment: .topTrailing) {
                TemporaryChatToggleOverlay(chat: chat, controller: temporaryChat)
            }
        case .missing:
            missingOverlay
        }
    }

    private func imageInputAvailability(for alias: String) -> ImageInputAvailability {
        let entry = catalogEntries.first {
            $0.alias.caseInsensitiveCompare(alias) == .orderedSame
        }
        let catalogSupportsImageInput = Self.catalogImageInputCapability(
            forAlias: alias,
            isBuiltinProfile: entry?.isBuiltinProfile,
            isTextOnly: entry?.isTextOnly
        )
        return server.imageInputAvailability(
            forAlias: alias,
            catalogSupportsImageInput: catalogSupportsImageInput
        )
    }

    /// Preserve "not loaded yet" across the view/server boundary. During a
    /// relaunch the selected model and its process can be ready before the
    /// asynchronous catalog snapshot reaches this view. Turning a missing row
    /// into `false` here makes Retry silently strip a persisted image even
    /// though `ServerManager` has a binary-bound catalog mirror and the actual
    /// launched lane available to answer the question. A known row remains
    /// authoritative; an unknown row lets that existing resolver decide and
    /// still fails closed when its own evidence is unavailable.
    nonisolated static func catalogImageInputCapability(
        forAlias alias: String,
        isBuiltinProfile: Bool?,
        isTextOnly: Bool?
    ) -> Bool? {
        guard let isBuiltinProfile, let isTextOnly else { return nil }
        return ModelBrandStyle.supportsImageInput(
            forAlias: alias,
            isBuiltinProfile: isBuiltinProfile,
            isTextOnly: isTextOnly
        )
    }

    // MARK: - Quickstart presentation

    /// The setup surface itself. Sized by its container now that the
    /// container is the window rather than a sheet.
    @ViewBuilder
    private var quickstartSurface: some View {
        QuickstartView(
            coordinator: quickstart,
            downloads: downloads,
            server: server,
            cachedModels: catalogEntries,
            catalogLoaded: catalogLoaded,
            catalogGeneration: catalogGeneration,
            discoveryFailure: catalogDiscoveryFailure,
            onRetryDiscovery: {
                Task {
                    await ModelCatalogCache.shared.invalidate()
                    await refreshCatalogSnapshot()
                }
            },
            onSkip: {
                // Skip hands the visible starter to the composer even when
                // discovery failed or the picker's own refresh is pending.
                // This selects a download target; it does not certify a cache
                // hit or resolve a persisted session from failed discovery.
                if ModelDisplayName.isUnresolved(alias) {
                    alias = quickstart.selection.alias
                }
                modelChoiceRecoveryRequested = false
                quickstartDismissedThisSession = true
                // Skip keeps its existing meaning — no completion flag — but
                // it does retire a pending Ready confirmation, so walking
                // away is not re-asked on the next launch.
                quickstart.skipForNow()
            },
            onStartInBackground: {
                // Counts as the user's own pick, so a session restore that is
                // still pending cannot replace it.
                userSelectionRevision &+= 1
                alias = quickstart.selection.alias
                modelChoiceRecoveryRequested = false
                quickstartDismissedThisSession = true
                section = Self.handoffSection(for: OnboardingIntent.consume())
                VoiceOverAnnouncer.announce(String(localized: "Opening your first chat. You can type now."))
                composerFocusRequest &+= 1
            },
            onStartInCloud: { chat.startCloudConversation() },
            // No `onBrowseAll` any more. It existed to lower this sheet while a
            // Settings window took over the catalogue; Browse all models is now
            // a micro-stage inside Step 2, so there is nothing to lower and
            // nothing for the parent to know about (Paper 05.2.J · S1).
            onCompleted: {
                modelChoiceRecoveryRequested = false
                finishOnboardingHandoff()
            }
        )
    }

    /// The parent's half of the Start chatting transaction, run once, only
    /// after the coordinator confirms it performed the completion.
    ///
    /// Order matters here. The surface is already gone by this point (the
    /// coordinator moved to ``.dismissed``, so ``quickstartVisible`` is
    /// false and the ordinary shell is back — same window, same size, no
    /// second window and nothing to fade). What is left is: land on Chat,
    /// SAY that setup finished, and only then move the caret. The
    /// announcement is posted before the focus request because a VoiceOver
    /// user who hears the field described first never learns that the thing
    /// they just activated actually worked.
    private func finishOnboardingHandoff() {
        let intent = OnboardingIntent.consume()
        section = Self.handoffSection(for: intent)
        if intent == .agents {
            // Agent setup lives on Launch; there is no composer to focus.
            VoiceOverAnnouncer.announce("Setup complete. Opening agent setup.")
            return
        }
        VoiceOverAnnouncer.announce("Setup complete. Opening your first chat.")
        composerFocusRequest &+= 1
    }

    /// True when the Quickstart card should render in place of the chat
    /// surface — a user who hasn't completed onboarding, hasn't ever had
    /// this app serve a model, and whose server hasn't engaged a
    /// different alias. Eligibility keys on app-owned state only (see
    /// ``QuickstartCoordinator.isEligible``), never the shared HF cache.
    private var quickstartVisible: Bool {
        // Quickstart is a Chat onboarding surface. Server/model transitions
        // inside Audio or Images must never interrupt those workflows with a
        // global onboarding sheet.
        guard ContentView.quickstartCanPresent(in: section) else { return false }
        guard !quickstartDismissedThisSession else { return false }
        if modelChoiceRecoveryRequested { return true }
        if ContentView.serverEngagedWithDifferentAlias(
            state: server.state,
            quickstartAlias: quickstart.selection.alias
        ) {
            return false
        }
        guard let chatAlias = Self.quickstartChatAlias(for: restoredChatAlias) else {
            return false
        }
        if QuickstartCoordinator.isEligible(
            done: quickstart.done,
            legacyDone: quickstart.legacyDone,
            lastServedAlias: chatAlias,
            serverState: server.state
        ) {
            return true
        }
        // A flow that reached Ready and was never confirmed is still owed a
        // confirmation, and ``isEligible`` cannot say so: it reads
        // ``lastServedAlias``, which that flow has by definition already
        // written. Without this clause the relaunch case is unreachable —
        // the user would be dropped straight into the app having never been
        // asked, which is the automatic hand-off under another name.
        if quickstart.hasPendingReady, !quickstart.done {
            return true
        }
        // Keep the card up while the user is mid-flow (download / start /
        // waiting to confirm Ready).
        return ContentView.quickstartRetainsSurface(phase: quickstart.phase)
    }

    static func isStartingDownload(
        alias: String, serverStartingAlias: String?, quickstartVisible: Bool,
        quickstartAlias: String, quickstartPhase: QuickstartCoordinator.Phase
    ) -> Bool {
        serverStartingAlias == alias || (quickstartVisible && quickstartAlias == alias
            && (quickstartPhase == .downloading || quickstartPhase == .starting))
    }

    /// Does onboarding still own the window in this phase?
    ///
    /// Pure so the one rule that decides whether setup is on screen can be
    /// pinned exhaustively. ``.ready`` is the load-bearing case: readiness
    /// used to release the surface, and the whole point of Onboarding V3 is
    /// that it no longer does — the screen stays until the user confirms.
    /// Only the two terminal states let the shell back through.
    static func quickstartRetainsSurface(phase: QuickstartCoordinator.Phase) -> Bool {
        switch phase {
        case .downloading, .skippingDownload, .starting, .failed, .lowDiskWarning, .ready:
            return true
        case .idle, .dismissed:
            return false
        }
    }

    /// Where the onboarding handoff lands for the intent chosen on the
    /// welcome screen.
    static func handoffSection(for intent: OnboardingIntent) -> SidebarSection {
        intent == .agents ? .launch : .chat
    }

    static func quickstartCanPresent(in section: SidebarSection) -> Bool {
        section == .chat
    }

    /// A process-wide server transition must not overwrite the Chat model
    /// selection when Audio, Images, or Video starts its own resident model.
    /// Unknown aliases remain eligible because custom text model ids are not
    /// necessarily present in the catalog snapshot.
    static func shouldSyncChatAlias(
        serving: String,
        catalogEntries: [ModelEntry],
        knownMediaAliases: Set<String> = [],
        section: SidebarSection
    ) -> Bool {
        guard section == .chat else { return false }
        if let entry = catalogEntries.first(where: {
            $0.alias.caseInsensitiveCompare(serving) == .orderedSame
        }) {
            return ModelSelectionPurpose.chat.accepts(entry)
        }
        return !knownMediaAliases.contains(where: {
            $0.caseInsensitiveCompare(serving) == .orderedSame
        })
    }

    /// Route recovery for the experimental gate. Pure so Settings/sidebar
    /// behavior can be pinned without standing up the full app environment.
    static func sectionAfterLocalSearchGateChange(
        current: SidebarSection,
        enabled: Bool
    ) -> SidebarSection {
        !enabled && current == .search ? .chat : current
    }

    static func sectionAfterVideoGateChange(
        current: SidebarSection,
        enabled: Bool
    ) -> SidebarSection {
        !enabled && current == .video ? .chat : current
    }

    static func sectionAfterComputerUseGateChange(
        current: SidebarSection,
        enabled: Bool
    ) -> SidebarSection {
        !enabled && current == .computerUse ? .chat : current
    }

    static func sectionAfterShareComputeGateChange(
        current: SidebarSection,
        enabled: Bool
    ) -> SidebarSection {
        !enabled && current == .shareCompute ? .chat : current
    }

    private struct ExperimentalDestinationState: Equatable {
        let localSearchEnabled: Bool
        let videoEnabled: Bool
        let computerUseEnabled: Bool
        let shareComputeEnabled: Bool
    }

    private var experimentalDestinationState: ExperimentalDestinationState {
        ExperimentalDestinationState(
            localSearchEnabled: localSearchEnabled,
            videoEnabled: videoGenerationEnabled,
            computerUseEnabled: computerUseEnabled,
            shareComputeEnabled: shareComputeEnabled
        )
    }

    /// The chat catalog intentionally omits every media row, so aliases from
    /// independently loaded media catalogs close that negative-information
    /// gap. Dictation publishes its own catalog-proven aliases because it can
    /// start before ``AudioView`` ever mounts, which is the timing that used
    /// to let `qwen3-asr` masquerade as an unknown custom chat model. Raw
    /// persisted selections are not included: stale preferences are not
    /// authoritative capability evidence.
    private var knownNonChatAliases: Set<String> {
        Set(
            audio.audioModels.map(\.alias)
                + imageGen.imageModels.map(\.alias)
                + video.videoModels.map(\.alias)
                + Array(dictation.knownAudioAliases)
        )
    }

    /// True when the Quickstart sheet is up AND owns the pending
    /// memory-warning decision (#1503) — it renders its own in-sheet copy,
    /// so this parent-anchored (and sheet-covered) alert must stand down to
    /// avoid a double presentation. Keyed on the exact predicate
    /// ``QuickstartView`` presents on, so the two surfaces can never
    /// disagree about who owns the decision.
    private var memoryWarningHandledByQuickstart: Bool {
        quickstartVisible
            && QuickstartView.memoryWarningToPresent(
                phase: quickstart.phase,
                pending: server.pendingMemoryWarning,
                selectionAlias: quickstart.selection.alias
            ) != nil
    }

    /// Alias the server is actively serving, or ``nil`` if no live state.
    private var runningAlias: String? {
        switch server.state {
        case .ready(let a), .starting(let a):
            return a
        case .idle, .stopped, .missing, .crashed:
            return nil
        }
    }

    // MARK: - Missing-sidecar overlay

    /// The missing-engine recovery (Paper 05.1 state 20).
    ///
    /// Direction D's outcome composition — tinted glyph, kicker, display
    /// headline, one amber primary and a bordered Quit — rather than the
    /// previous centred card. The red tone is deliberate and is the one place
    /// setup uses it: this is not a recoverable step of setup, it is setup
    /// being unable to run at all.
    ///
    /// **Deliberate Paper deviation.** Paper draws this state inside the
    /// full-window setup shell with the rail inert. Upstream renders it in the
    /// detail pane with the live sidebar beside it, and moving it would change
    /// which surface owns the window — a presentation-ownership change, not a
    /// visual one, and out of scope for this PR. The composition matches; the
    /// containing plane does not.
    @ViewBuilder
    private var missingOverlay: some View {
        VStack(alignment: .leading, spacing: 0) {
            Spacer(minLength: 24)

            OnboardingOutcomeBlock(
                glyph: "exclamationmark.octagon",
                tone: .error,
                kicker: String(localized: "SETUP COULDN'T RUN"),
                title: String(localized: "The engine is unavailable"),
                message: String(localized: "The bundled engine is missing or could not be verified. Install the full Rapid-MLX Desktop app, then reopen it.")
            ) {
                VStack(alignment: .leading, spacing: RapidTheme.Space.lg) {
                    // Same two branches, same actions, same ordering as
                    // before — only the button tiers change. The recovery
                    // action (download the update, or recheck) is the amber
                    // primary; Quit steps down, since making "give up" the
                    // most prominent control on a recoverable failure was the
                    // wrong emphasis.
                    if let release = updater.availableUpdate,
                       let downloadURL = ContentView.missingOverlayDownloadURL(for: release) {
                        OnboardingActionLane {
                            Button(String(localized: "Download update \(release.version)")) {
                                NSWorkspace.shared.open(downloadURL)
                            }
                            .buttonStyle(.onboardingPrimary)
                            .accessibilityIdentifier("MissingRuntime.DownloadUpdate")
                            Button("Recheck") { recheckEngine() }
                                .buttonStyle(.onboardingOutline)
                                .accessibilityIdentifier("MissingRuntime.Recheck")
                            Button("Quit Rapid-MLX") { NSApp.terminate(nil) }
                                .buttonStyle(.onboardingQuiet)
                                .accessibilityIdentifier("MissingRuntime.Quit")
                        }
                    } else {
                        OnboardingActionLane {
                            Link("Download full app", destination: URL(string: "https://github.com/raullenchai/Rapid-MLX/releases/latest")!)
                                .buttonStyle(.onboardingPrimary)
                                .accessibilityIdentifier("MissingRuntime.DownloadFullApp")
                            Button("Recheck") { recheckEngine() }
                                .buttonStyle(.onboardingPrimary)
                                .accessibilityIdentifier("MissingRuntime.Recheck")
                            Button("Quit Rapid-MLX") { NSApp.terminate(nil) }
                                .buttonStyle(.onboardingOutline)
                                .accessibilityIdentifier("MissingRuntime.Quit")
                        }
                    }

                    // Recheck's result, once there is one. Without this the
                    // control is genuinely working — a full ``ServerLocator``
                    // re-resolution — and yet reads as dead, because a still-
                    // missing engine leaves every visible thing unchanged.
                    if let status = ServerManager.recheckStatusMessage(for: server.lastBinaryRecheck) {
                        Text(status)
                            .scaledSystemFont(13)
                            .foregroundStyle(RapidTheme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("MissingRuntime.RecheckStatus")
                    }

                    Text("Rapid-MLX runs AI models on your Mac. Your chats stay on this computer — no messages are sent to the cloud.")
                        .scaledSystemFont(13)
                        .foregroundStyle(RapidTheme.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: 600, alignment: .leading)
                }
            }

            Spacer(minLength: 24).layoutPriority(-1)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(.top, OnboardingD.canvasTop)
        .padding(.bottom, OnboardingD.canvasBottom)
        .padding(.leading, OnboardingD.canvasLeading)
        .padding(.trailing, OnboardingD.canvasTrailing)
        .background(RapidTheme.surfaceCanvas)
    }

    /// The missing-engine screen's Recheck.
    ///
    /// The re-resolution itself is real and always was; what this adds is
    /// saying so. The announcement matters more here than almost anywhere
    /// else in the app — the sighted feedback is a single line of text that
    /// may render identically to the last one, and a VoiceOver user pressing
    /// a button that reports nothing has no way to tell it apart from a
    /// button that does nothing.
    private func recheckEngine() {
        server.refreshBinary(userInitiated: true)
        if let status = ServerManager.recheckStatusMessage(for: server.lastBinaryRecheck) {
            VoiceOverAnnouncer.announce(status)
        }
    }

    // MARK: - Status footer

    /// The footer's right-hand readouts, widest arrangement first.
    ///
    /// ``ViewThatFits`` picks the first that does not overflow, so this is an
    /// ordering of what to give up rather than a set of width breakpoints —
    /// no magic numbers to re-tune when a chip's text changes length.
    ///
    /// What may be dropped follows the rule ``settingsContentIsCompact``
    /// already states for Settings: shed readouts, never controls. The gear,
    /// the log toggle and ``DesktopVersionPill`` are buttons — the version
    /// pill routes to Settings → App — so all three survive every width and
    /// sit outside this group. Everything inside is a number you read.
    ///
    /// The ambient system probes go first: CPU, GPU and memory describe the
    /// Mac, not this app's work. Throughput goes next. ``ServerStatusPill``
    /// is last because "is a model running" is the one piece of state the
    /// rest of the footer is meaningless without — and even it is redundant
    /// in the narrowest case, where ``ReadinessBanner`` is saying the same
    /// thing in a full sentence directly above.
    @ViewBuilder
    private var footerReadouts: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                ServerStatusPill(state: server.state)
                TokensPerSecondPill(messages: { activeChat.messages })
                CPUPill()
                GPUPill()
                MemoryPill()
            }
            HStack(spacing: 8) {
                ServerStatusPill(state: server.state)
                TokensPerSecondPill(messages: { activeChat.messages })
            }
            ServerStatusPill(state: server.state)
            EmptyView()
        }
    }

    private func setLogs(_ visible: Bool) {
        withAnimation(RapidMotion.resolve(RapidMotion.standard, reduceMotion: reduceMotion)) {
            showLogs = visible
        }
    }

    private func hideLogs() { setLogs(false) }

    private var statusFooter: some View {
        HStack(spacing: 8) {
            SettingsGearButton()
            Button {
                setLogs(!showLogs)
            } label: {
                Image(systemName: "terminal")
                    .font(.system(size: 13))
                    .foregroundStyle(showLogs ? RapidTheme.brand : Color.secondary)
            }
            .buttonStyle(.borderless)
            .help(showLogs ? String(localized: "Hide logs") : String(localized: "Show logs"))
            .accessibilityLabel(showLogs ? String(localized: "Hide logs") : String(localized: "Show logs"))
            .accessibilityIdentifier("ContentView.ToggleLogs")
            Spacer(minLength: 8)
            footerReadouts
            DesktopVersionPill(updater: updater)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 7)
        .frame(minHeight: Self.statusFooterMinHeight)
        .background(.bar)
    }

    // MARK: - Launch auto-start (Flow A/B)

    /// Restore lane-owned state in dependency order. Start resolving chat
    /// first, while arming Dictation's persisted global shortcut immediately;
    /// audio model preparation remains deferred until the chat launch settles.
    /// This keeps a slow primary health check from disabling the shortcut
    /// without letting an audio fallback win ownership of the shared process.
    private func restorePersistedSession(
        catalog suppliedCatalog: [ModelEntry]? = nil,
        emptyCatalogIsAuthoritative: Bool = false
    ) async {
        let resolutionWasPending: Bool = {
            if case .pendingCatalog = restoredChatAlias { return true }
            return false
        }()
        // Cache repair can cross a user-selected or symlinked removable
        // volume. Keep its ordering before catalog discovery, but never run
        // that potentially blocking filesystem work on MainActor: the main
        // window and model-free Computer Use must remain usable while macOS
        // resolves volume access.
        let maintenanceGeneration = downloads.cacheGeneration
        await Self.ensureStartupModelLinks(generation: maintenanceGeneration)
        guard !Task.isCancelled,
              maintenanceGeneration == downloads.cacheGeneration else { return }
        let sessionCatalog: [ModelEntry]
        let sessionGeneration = suppliedCatalog == nil ? downloads.cacheGeneration : catalogGeneration
        if let suppliedCatalog {
            sessionCatalog = suppliedCatalog
        } else if let binary = server.binaryPath {
            sessionCatalog = await ModelCatalogCache.shared.freshEntries(
                binary: binary,
                generation: sessionGeneration
            )
        } else {
            sessionCatalog = []
        }
        let launchPlan = SessionModelRestore.launchPlan(
            legacyLastAlias: ServerManager.lastServedAlias(),
            dictationAlias: nil,
            speechAlias: nil,
            catalog: sessionCatalog,
            autoStartEnabled: autoStartOnLaunch,
            emptyCatalogIsAuthoritative: emptyCatalogIsAuthoritative
        )
        // Another reader may have resolved the same shared load while this
        // task was suspended. A stale empty result cannot re-establish the
        // audio barrier after the winning restore has already paired it.
        if resolutionWasPending {
            guard case .pendingCatalog = restoredChatAlias else { return }
        }
        if launchPlan.chatAliasResolved {
            restoredChatAlias = emptyCatalogIsAuthoritative
                ? .unresolved
                : .resolved(launchPlan.models.chatAlias)
        }

        async let chatRestore = runLaunchAutoStart(
            catalogEntries: ModelSelectionPurpose.chat.entries(in: sessionCatalog),
            generation: sessionGeneration,
            launchPlan: launchPlan
        )
        await dictation.bootstrap(deferModelPreparation: true)
        let chatRestoreOutcome = await chatRestore
        // A failed catalog probe cannot classify the legacy key. Keep the
        // audio barrier established; `refreshCatalogSnapshot` re-enters this
        // same function when its independent probe produces real rows.
        guard launchPlan.chatAliasResolved else { return }
        if Task.isCancelled {
            // The catalog task is keyed on cache generation. Hand ownership
            // back to its replacement and pair the already-established audio
            // barrier without starting audio from this cancelled task.
            if resolutionWasPending {
                restoredChatAlias = .pendingCatalog
            }
            await dictation.finishDeferredBootstrap(
                waitingForPrimaryLaunch: chatRestoreOutcome == .primaryLaunchPending
            )
            return
        }
        await dictation.finishDeferredBootstrap(
            waitingForPrimaryLaunch: chatRestoreOutcome == .primaryLaunchPending
        )
    }

    private static func ensureStartupModelLinks(generation: UInt) async {
        try? await DiscoveryDeadline.runAsync {
            await startupModelLinkMaintenance.run(generation: generation) {
                _ = BundledModel.installBundledSnapshotSymlink()
                _ = QuickstartModel.installAllSnapshotSymlinks()
            }
        }
    }

    /// The model launch wanted to start but did not find on disk. That is only
    /// known for the inventory launch read: once a download lands, the same
    /// marker would keep saying "isn't downloaded yet" about weights that are
    /// there, and a message queued behind the download would never be sent.
    struct LaunchPendingDownload: Equatable {
        let alias: String
        let sizeText: String?
        let generation: UInt

        func alias(at generation: UInt) -> String? {
            self.generation == generation ? alias : nil
        }
    }

    private enum LaunchAutoStartOutcome {
        case noPrimaryLaunch
        case primaryLaunchPending
    }

    private func runLaunchAutoStart(
        catalogEntries: [ModelEntry],
        generation: UInt,
        launchPlan: SessionModelRestore.LaunchPlan
    ) async -> LaunchAutoStartOutcome {
        guard launchPlan.shouldAutoStart else {
            autoStartPendingDownload = nil
            return .noPrimaryLaunch
        }
        guard case .idle = server.state else { return .noPrimaryLaunch }

        let aliasAtEntry = alias
        let userSelectionRevisionAtEntry = userSelectionRevision
        let cachedAliases = Set(catalogEntries.filter { $0.cached }.map(\.alias))
        // #1706: the full catalog membership snapshot (cached AND
        // uncached entries the sidecar can serve), used to validate the
        // stored last-served alias before we resume it. `nil` would ask
        // ``decide`` to skip the membership check; we always pass a
        // concrete set when the binary is reachable so a stored alias
        // the engine can't serve (renamed/dropped/wrong-modality) falls
        // through to the picker instead of a failed serve.
        let catalogAliases: Set<String>? = server.binaryPath == nil
            ? nil
            : Set(catalogEntries.map(\.alias))
        guard case .idle = server.state else {
            autoStartPendingDownload = nil
            return .noPrimaryLaunch
        }
        if Self.launchSelectionWasReplaced(
            aliasAtEntry: aliasAtEntry,
            currentAlias: alias,
            userSelectionChanged: userSelectionRevision != userSelectionRevisionAtEntry
        ) {
            autoStartPendingDownload = nil
            return .noPrimaryLaunch
        }
        let hardware = MacHardware.detect()
        // A candidate is only "too big" for auto-start if ModelSizing says so
        // AND it isn't this Mac's curated recommendation. The recommendation's
        // measured footprint is trusted over ModelSizing's estimate (which
        // over-states low-bit / MoE models — e.g. bonsai-27b-2bit reads as
        // ~14.8 GB but really fits 16 GB), so a cached tier pick must not be
        // rejected here. Mirrors the switch gate above and
        // CacheAwareDefault.bucketedFits.
        let rejectsAlias: (String) -> Bool = { candidate in
            !ModelSizing.isAvailable(
                alias: candidate,
                on: hardware,
                catalogEntry: catalogEntries.first { $0.alias == candidate }
            )
        }
        let decision = AutoStartDecision.decide(
            lastServedAlias: launchPlan.models.chatAlias,
            bundledFallbackAlias: BundledModel.firstLaunchAlias(lastServedAlias: nil),
            binaryReachable: server.binaryPath != nil,
            cachedAliases: cachedAliases,
            serverState: server.state,
            catalogAliases: catalogAliases,
            rejectsAlias: rejectsAlias,
            userOptedIn: autoStartOnLaunch,
            // The SAME predicate the Quickstart sheet presents on (via
            // ``QuickstartCoordinator.isEligible``), minus the server-state
            // gate that this path is about to move. Asking it here rather
            // than re-deriving "is this a new user" is the whole fix: the
            // two paths cannot disagree if there is only one answer.
            onboardingPending: QuickstartCoordinator.onboardingOwed(
                done: quickstart.done,
                legacyDone: quickstart.legacyDone,
                lastServedAlias: launchPlan.models.chatAlias
            ),
            // Skip a retired starter only while the rescue is still on
            // offer. Once the user has completed or dismissed Quickstart,
            // `isEligible` stops showing the card — and an unconditional
            // predicate here would then leave them with neither their
            // configured auto-start nor any rescue UI, launching into an
            // idle server for no reason they can see. Respecting `done`
            // keeps the skip and the card appearing and disappearing
            // together.
            isRetiredStarter: { alias in
                !quickstart.done && QuickstartCoordinator.retiredStarters.contains(alias)
            }
        )
        switch decision {
        case .start(let resume):
            alias = resume
            autoStartPendingDownload = nil
            // Launch-time resume: if live memory makes this model unsafe right
            // now, ``start`` defers silently instead of opening with a memory
            // modal the user never asked for (issue: annoying warning on every
            // app open). The user's own Start/first-message routes through
            // ``start`` without this flag and still gets the warning.
            let catalogEntry = catalogEntries.first {
                $0.alias.caseInsensitiveCompare(resume) == .orderedSame
            }
            let catalogEntryHint = catalogEntry.map {
                ServerManager.CatalogEntryHint(
                    entry: $0,
                    generation: catalogGeneration
                )
            }
            await server.start(
                alias: resume,
                isLaunchAutoStart: true,
                catalogEntryHint: catalogEntryHint
            )
            // A successful start has already reached ready and a terminal
            // failure no longer owns the audio lane. Only an intentionally
            // deferred or still-starting primary keeps launch ownership.
            switch server.state {
            case .idle, .starting:
                return .primaryLaunchPending
            case .ready, .crashed, .stopped, .missing:
                return .noPrimaryLaunch
            }
        case .promptDownload(let pending):
            let footprint = ModelSizing.estimate(alias: pending)
            let sizeText: String? = catalogEntries.first { $0.alias == pending }?.displayedModelSize?.displayText
                ?? (footprint.paramsBillions == nil
                    ? nil
                    : "~" + DownloadProgress.formatBytes(DownloadProgress.bytes(fromDouble: footprint.weightsGB * Double(1 << 30))))
            autoStartPendingDownload = LaunchPendingDownload(
                alias: pending, sizeText: sizeText, generation: generation
            )
            alias = pending
            return .noPrimaryLaunch
        case .skip:
            autoStartPendingDownload = nil
            return .noPrimaryLaunch
        }
    }

    /// Catalog loading may populate an initially-empty picker while the
    /// launch probe awaits subprocesses. That is initialization, not a user
    /// override. Once launch entered with a concrete selection, however, a
    /// different non-empty alias means the user took control and auto-start
    /// must stand down.
    nonisolated static func launchSelectionWasReplaced(
        aliasAtEntry: String,
        currentAlias: String,
        userSelectionChanged: Bool = false
    ) -> Bool {
        userSelectionChanged
            || (!aliasAtEntry.isEmpty && !currentAlias.isEmpty && currentAlias != aliasAtEntry)
    }

    // MARK: - Pure helpers (testable seams)

    static func missingOverlayDownloadURL(
        for availableUpdate: UpdateChecker.Release?
    ) -> URL? {
        guard let release = availableUpdate,
              let url = URL(string: release.htmlURL),
              url.scheme?.lowercased() == "https",
              url.user == nil,
              url.password == nil,
              let host = url.host?.lowercased(),
              updateReleaseHostAllowlist.contains(host) else {
            return nil
        }
        return url
    }

    static func serverEngagedWithDifferentAlias(
        state: ServerState,
        quickstartAlias: String
    ) -> Bool {
        switch state {
        case .ready(let a), .starting(let a), .crashed(let a, _):
            return a != quickstartAlias
        case .idle, .stopped, .missing:
            return false
        }
    }

    /// Which surface the detail pane shows.
    ///
    /// The branch used to carry a ``serverReady`` payload that
    /// ``ChatView`` accepted and never read — readiness was decided
    /// three other ways inside the view. ``ModelReadiness`` now owns
    /// that question in one place, so the branch is back to the single
    /// thing it actually decides: chat surface, or install overlay.
    enum MainAreaBranch: Equatable {
        case chat
        case missing
    }

    static func mainAreaBranch(for state: ServerState) -> MainAreaBranch {
        switch state {
        case .missing:
            return .missing
        case .ready, .starting, .idle, .stopped, .crashed:
            return .chat
        }
    }
}

/// Identity of the exact live server session whose selected-model profile is
/// shown by the composer. A fresh sidecar rotates its bearer even when it
/// reuses the same alias and port, so capability state must be fetched again.
struct SelectedModelProfileKey: Equatable {
    let alias: String
    let isResident: Bool
    let port: Int
    let bearer: String?
}

/// Approval dialog for the ``browse`` tool: present while a request is
/// pending, deny on external dismiss (Esc / click-outside) so a suspended
/// tool can never hang waiting on a sheet the user has closed. "Always allow"
/// enables the persisted public-web auto-approval mode that can be turned off
/// again in Settings → Tools.
private struct BrowseApprovalDialog: ViewModifier {
    let store: BrowseApprovalStore

    func body(content: Content) -> some View {
        content.sheet(isPresented: Binding(
            get: { store.pendingRequest != nil },
            set: { if !$0 && store.pendingRequest != nil { store.answer(.deny) } }
        )) {
            if let req = store.pendingRequest {
                BrowseApprovalSheet(request: req, store: store)
            }
        }
    }
}

/// URL approval sheet for ``browse``. The complete URL is shown display-safe
/// (so a model can't hide the real destination behind bidi / zero-width
/// scalars past the one-line preview) and the host is called out so the user
/// judges *where* the request goes. It is only a read-only GET whose body
/// returns to the model — but the model picks the URL, so approving the exact
/// destination is what stops silent exfiltration to an attacker-controlled
/// host.
private struct BrowseApprovalSheet: View {
    let request: BrowseApprovalStore.PendingApproval
    let store: BrowseApprovalStore

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Group {
                if request.redirectedFrom == nil {
                    Text("Fetch this web page?")
                } else {
                    Text("Allow the redirected page too?")
                }
            }
            .font(.rapid(.headline))
            Group {
                if let fromHost = request.redirectedFrom {
                    Text("\(BrowseApprovalStore.displaySafe(fromHost)) redirected to:")
                } else {
                    Text("The model wants to fetch content from:")
                }
            }
            .font(.rapid(.callout))
            .foregroundStyle(.secondary)

            Text(BrowseApprovalStore.displaySafe(request.host))
                .font(.rapid(.body, design: .monospaced).weight(.semibold))
                .textSelection(.enabled)

            ScrollView {
                Text(BrowseApprovalStore.displaySafe(request.fullURL))
                    .font(.rapid(.callout, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
            }
            .frame(minHeight: 44, maxHeight: 140)
            .background(Color(nsColor: .textBackgroundColor))
            .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
            .clipShape(RoundedRectangle(cornerRadius: 6))

            Text("The page's text is sent back to the model. Only http/https public addresses are allowed — private and local addresses are blocked.")
                .font(.rapid(.caption))
                .foregroundStyle(.secondary)

            Text("Always allow applies to all future public web pages. You can turn it off in Settings → Tools.")
                .font(.rapid(.caption))
                .foregroundStyle(.secondary)

            HStack {
                Spacer()
                Button("Don't allow") { store.answer(.deny) }
                    .keyboardShortcut(.cancelAction)
                    .accessibilityIdentifier("ToolApproval.Browse.Deny")
                Button("Always allow") { store.alwaysAllow() }
                    .accessibilityIdentifier("ToolApproval.Browse.AlwaysAllow")
                Button("Allow once") { store.answer(.allowOnce) }
                    .keyboardShortcut(.defaultAction)
                    .accessibilityIdentifier("ToolApproval.Browse.Allow")
            }
        }
        .padding(20)
        .frame(width: 460)
        // Deliberately NOT `.accessibilityIdentifier("…Sheet")` on this stack.
        // An accessibility modifier on a container that is not its own
        // accessibility element is applied to the elements it contains, so a
        // wrapper identifier can be stamped onto the descendants and make the
        // name ambiguous — including over the three buttons a flow actually
        // needs to press. "The approval is up" is better asserted by waiting
        // for `ToolApproval.Browse.Allow`, which is the control the user acts
        // on rather than a wrapper around it.
    }
}

/// Approval dialog for an MCP connector tool (issue #1716). Mirrors
/// ``BrowseApprovalDialog``: present while a request is pending, deny on
/// external dismiss so a suspended tool call can never hang on a sheet the
/// user has closed.
private struct MCPToolApprovalDialog: ViewModifier {
    let store: MCPToolApprovalStore

    func body(content: Content) -> some View {
        content.sheet(isPresented: Binding(
            get: { store.pendingRequest != nil },
            set: { if !$0 && store.pendingRequest != nil { store.answer(.deny) } }
        )) {
            if let req = store.pendingRequest {
                MCPToolApprovalSheet(request: req, store: store)
            }
        }
    }
}

/// Consent sheet for one connector tool call.
///
/// Shows the server, the tool, and the arguments the MODEL chose — all three
/// matter. A tool name alone ("run `read_file`?") is not a question anyone can
/// answer: which server's `read_file`, and reading what? The arguments are
/// rendered display-safe for the same reason the browse sheet renders its URL
/// that way — a model can hide the real target behind bidi or zero-width
/// scalars, and the user has to see what the engine will actually receive.
///
/// "Always allow" is scoped to THIS tool. That is the difference from the
/// browse sheet, whose equivalent flips one global mode: a blanket grant
/// across an open-ended, user-installed tool set is not something to hand out
/// as a side effect of approving one call.
private struct MCPToolApprovalSheet: View {
    let request: MCPToolApprovalStore.PendingApproval
    let store: MCPToolApprovalStore

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Run \(request.shortName)?")
                .font(.rapid(.headline))
            Text("The model wants to run a tool from the “\(request.serverName)” connector.")
                .font(.rapid(.callout))
                .foregroundStyle(.secondary)

            // `toolName` is the raw server-supplied name (kept raw on the
            // request for dispatch and grant keys); scrub it for display so a
            // bidi/zero-width scalar can't spoof which tool this dialog approves.
            Text(BrowseApprovalStore.displaySafe(request.toolName))
                .font(.rapid(.body, design: .monospaced).weight(.semibold))
                .textSelection(.enabled)

            if !request.argumentsPreview.isEmpty {
                Text("With:")
                    .font(.rapid(.caption))
                    .foregroundStyle(.secondary)
                ScrollView {
                    Text(request.argumentsPreview)
                        .font(.rapid(.callout, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                }
                .frame(minHeight: 44, maxHeight: 140)
                .background(Color(nsColor: .textBackgroundColor))
                .overlay(RoundedRectangle(cornerRadius: 6).stroke(.quaternary))
                .clipShape(RoundedRectangle(cornerRadius: 6))
            }

            Text("Connectors are programs running on this Mac. Only allow tools from servers you set up yourself.")
                .font(.rapid(.caption))
                .foregroundStyle(.secondary)

            Text("Always allow applies to this tool only. You can review and revoke it in Settings → Experimental.")
                .font(.rapid(.caption))
                .foregroundStyle(.secondary)

            HStack {
                Spacer()
                Button("Don't allow") { store.answer(.deny) }
                    .keyboardShortcut(.cancelAction)
                    .accessibilityIdentifier("ToolApproval.MCP.Deny")
                Button("Always allow") { store.answer(.alwaysAllowTool) }
                    .accessibilityIdentifier("ToolApproval.MCP.AlwaysAllow")
                Button("Allow once") { store.answer(.allowOnce) }
                    .keyboardShortcut(.defaultAction)
                    .accessibilityIdentifier("ToolApproval.MCP.Allow")
            }
        }
        .padding(20)
        .frame(width: 460)
        // No wrapper identifier — see the note on ``BrowseApprovalSheet``.
    }
}

/// v0.4.37: ChatGPT-Desktop-style gear-icon Settings button. Lives
/// in the bottom-left corner of ``statusFooter`` so the affordance
/// is exactly where users trained by ChatGPT / Claude / VS Code
/// expect to find it. Tooltip mentions the Cmd+, hotkey so power
/// users keep their muscle memory; the click itself just opens the
/// Settings scene (no deep-link override — lands on the user's last
/// selected tab).
struct SettingsGearButton: View {
    /// ``openWindow(id: "settings")``, NOT ``@Environment(\.openSettings)``:
    /// this app declares a real ``Window("Settings", id: "settings")`` and no
    /// SwiftUI ``Settings`` scene, so `OpenSettingsAction` targets a scene that
    /// does not exist and silently does nothing. See ``SettingsRouter``.
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button {
            // No router assignment: this affordance is "just open Settings",
            // so it deliberately lands on the user's last selected tab.
            openWindow(id: "settings")
        } label: {
            Image(systemName: "gearshape")
                .font(.system(size: 14))
        }
        .buttonStyle(.borderless)
        .help("Settings — ⌘,")
        .accessibilityLabel("Settings")
        .accessibilityIdentifier("ContentView.Settings")
    }
}

/// Always-visible desktop version chip in the bottom status bar.
///
/// Replaces the v0.4-era ``CLIStatusPill`` — since v0.6.6 bundled the
/// rapid-mlx engine as a sidecar, the CLI version is engine trivia
/// the user can't act on. What they CAN act on is the desktop app's
/// own version: this pill names it and surfaces the "an update is
/// available" signal in-place.
///
/// Three states, derived purely from ``UpdateChecker``:
///
///   * ``upToDate`` — green dot, "Rapid Desktop X.Y.Z · up to date".
///     ``UpdateChecker`` resolved a release whose version is exactly
///     equal to the installed version.
///   * ``updateAvailable`` — amber dot, "Rapid Desktop X.Y.Z · update
///     A.B.C available". ``availableUpdate`` is non-nil.
///   * ``unknown`` — no dot, "Rapid Desktop X.Y.Z". First check still
///     in flight, the worker briefly failed, OR the installed build
///     is strictly newer than the manifest (dev / pre-release / stale
///     manifest). We never paint red: a transient blip masquerading
///     as "broken" is worse than a calm name-only chip, and a dev
///     build ahead of the manifest is not a fault either.
///
/// Clicks deep-link to Settings → App, which is the canonical home
/// for "update Rapid-MLX Desktop". GitHub is deliberately NOT a
/// click target: the source repo is private, so a github.com nav
/// would 404 for end users.
struct DesktopVersionPill: View {
    @Bindable var updater: UpdateChecker
    /// ``openWindow(id: "settings")``, NOT ``@Environment(\.openSettings)`` —
    /// see ``SettingsGearButton`` above and ``SettingsRouter``.
    @Environment(\.openWindow) private var openWindow
    @Environment(SettingsRouter.self) private var router

    enum PillState: Equatable {
        case upToDate(version: String)
        case updateAvailable(current: String, latest: String)
        case unknown(version: String)
    }

    /// Pure derivation from ``UpdateChecker`` state to the pill
    /// state. Lifted out so the truth-table can be pinned by tests
    /// without standing up a real SwiftUI environment.
    ///
    /// "Up to date" is reserved for the case where the manifest
    /// returned a release whose version is **exactly equal** to the
    /// installed version. Two adjacent cases used to collapse into
    /// ``.upToDate`` and produced the v0.7.4 bug:
    ///
    ///   1. Dev / pre-release build whose ``currentVersion`` is
    ///      strictly NEWER than ``latest`` (e.g. unsigned local build
    ///      at 0.7.4 while ``dl.rapidmlx.com/latest.json`` still
    ///      advertises 0.6.14 because the publish script hasn't run
    ///      for the cut tag yet).
    ///   2. Stale R2 manifest after a release where the static JSON
    ///      regeneration is still propagating through CF edge.
    ///
    /// Both should read ``.unknown`` — "Rapid Desktop X · checking
    /// for updates" without a green checkmark — rather than the
    /// reassuring "up to date" that lies to the user. The previous
    /// gate (``if latest != nil``) treated those cases as proof of
    /// currency because ``availableUpdate`` is nil whenever
    /// ``currentVersion >= latest``.
    static func resolve(
        currentVersion: String,
        availableUpdate: UpdateChecker.Release?,
        latest: UpdateChecker.Release?
    ) -> PillState {
        if let upgrade = availableUpdate {
            return .updateAvailable(current: currentVersion, latest: upgrade.version)
        }
        if let latest = latest,
           !UpdateChecker.isNewer(currentVersion, than: latest.version) {
            // Manifest released ≥ our installed version AND no
            // ``availableUpdate`` means they are equal — we are
            // truly current. (If ``latest`` were strictly newer the
            // ``availableUpdate`` branch above would have fired.)
            return .upToDate(version: currentVersion)
        }
        // Either no check has landed yet, OR our installed version
        // is strictly newer than the manifest (dev / pre-release /
        // stale manifest). Show the version calmly and skip the
        // misleading "up to date" verdict.
        return .unknown(version: currentVersion)
    }

    private var state: PillState {
        DesktopVersionPill.resolve(
            currentVersion: updater.currentVersion,
            availableUpdate: updater.availableUpdate,
            latest: updater.latest
        )
    }

    var body: some View {
        Button {
            // ``route(to:open:)`` rather than an assignment followed by an
            // open: ``SettingsView`` reads the router from ``.onAppear``, so
            // the category has to land first, and the closure form makes that
            // order impossible to invert here.
            router.route(to: .app) { openWindow(id: "settings") }
        } label: {
            HStack(spacing: 5) {
                if let tint = dotTint {
                    Circle()
                        .fill(tint)
                        .frame(width: 7, height: 7)
                }
                label
            }
            .scaledSystemFont(11)
            // One line, always. Without this the label wraps under
            // compression — in a narrow window it became a five-line green
            // block — and, worse, a view that wraps reports that it fits at
            // any width, so the footer's ``ViewThatFits`` could never tell
            // that the row had run out of room.
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(
                Capsule().fill(capsuleTint.opacity(0.12))
            )
            .overlay(
                Capsule().strokeBorder(capsuleTint.opacity(0.30), lineWidth: 0.5)
            )
        }
        .buttonStyle(.plain)
        .help(tooltip)
        .accessibilityIdentifier("Footer.DesktopVersionPill")
    }

    @ViewBuilder
    private var label: some View {
        switch state {
        case .upToDate(let version):
            Text("Rapid-MLX \(version) · up to date")
        case .updateAvailable(let current, let latest):
            Text("Rapid-MLX \(current) · update \(latest) available")
                .fontWeight(.medium)
        case .unknown(let version):
            Text("Rapid-MLX \(version)")
        }
    }

    /// Green / amber / nil. ``nil`` means "no dot at all" — the
    /// unknown state deliberately omits the dot rather than painting
    /// it grey so a flaky network blip doesn't look like a fault.
    private var dotTint: Color? {
        switch state {
        case .upToDate:         return RapidTheme.green
        case .updateAvailable:  return RapidTheme.amber
        case .unknown:          return nil
        }
    }

    /// Capsule fill / border tint. Mirrors ``dotTint`` for the two
    /// active states; falls back to ``.secondary`` for unknown so
    /// the capsule still reads as a real affordance.
    private var capsuleTint: Color {
        dotTint ?? .secondary
    }

    private var tooltip: String {
        switch state {
        case .upToDate(let version):
            return String(localized: "Rapid-MLX \(version) is the latest release. Click to open Settings → App.")
        case .updateAvailable(let current, let latest):
            return String(localized: "Rapid-MLX \(latest) is available (you're on \(current)). Click to install.")
        case .unknown(let version):
            return String(localized: "Rapid-MLX \(version). Click to open Settings → App.")
        }
    }
}

/// Bottom log drawer. Reuses the same ring buffer the v0.2 ContentView
/// rendered as a hard-coded panel; here it's collapsible so the chat
/// surface owns the full window in the common case.
///
/// v0.4.28: pins the scroll position to the bottom marker on every
/// append so the freshly-arrived log line is what the user sees when
/// they open the drawer mid-session. Previously the ScrollView anchored
/// to the top of the suffix-80 window — opening the drawer during a
/// long download showed the oldest visible line first, forcing a
/// manual scroll to see the in-flight progress.
private struct LogDrawer: View {
    @Bindable var server: ServerManager

    /// Dismiss the drawer from inside it.
    ///
    /// The drawer had no close control of its own: the only way out was the
    /// terminal toggle in ``statusFooter``, which sits BELOW the drawer in the
    /// same VStack. When the column over-committed, the footer was the row
    /// that got clipped — so the control that closes the drawer was the one
    /// the drawer pushed off screen, with no menu item or shortcut to escape
    /// through either. The over-commit is fixed separately and properly; this
    /// exists so the drawer is dismissible on its own terms no matter how the
    /// layout is squeezed by a later change.
    var onClose: () -> Void

    /// Stable id for the invisible bottom marker we scroll to on every
    /// log append. Lives outside the ``ForEach`` so adding rows can't
    /// invalidate it.
    private static let bottomAnchor = "Rapid.LogDrawer.bottom"

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            logScroll
        }
        // Seal the bottom edge the way ``DownloadStrip`` seals its own. The
        // log surface is `.textBackgroundColor` and the footer under it is
        // `.bar`; in light mode those are near enough that without a rule the
        // two read as one surface, and the footer's icons look like they are
        // floating on the bottom of the log panel against the window's corner
        // radius rather than sitting in a strip of their own. An overlay, not
        // a VStack row, so the rule costs the scroll area no height.
        .overlay(Divider(), alignment: .bottom)
    }

    private var header: some View {
        HStack(spacing: 8) {
            Text("Server log")
                .scaledSystemFont(11, weight: .medium)
                .foregroundStyle(.secondary)
            Spacer(minLength: 8)
            Button(action: onClose) {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
            }
            .buttonStyle(.borderless)
            .help("Hide logs")
            .accessibilityLabel("Hide logs")
            .accessibilityIdentifier("LogDrawer.Close")
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(.bar)
    }

    private var logScroll: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 1) {
                    if server.logLines.isEmpty {
                        Text("(no output yet)")
                            .scaledSystemFont(11, design: .monospaced)
                            .foregroundStyle(.tertiary)
                    } else {
                        ForEach(Array(server.logLines.suffix(80).enumerated()), id: \.offset) { _, line in
                            Text(line)
                                .scaledSystemFont(11, design: .monospaced)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                    // Invisible sentinel so ``ScrollViewReader`` has a
                    // stable anchor at the bottom of the content, even
                    // when the row count is < the drawer height (in
                    // which case scrolling to a row id would be a no-op).
                    Color.clear
                        .frame(height: 1)
                        .id(Self.bottomAnchor)
                }
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .background(Color(nsColor: .textBackgroundColor))
            .onAppear {
                proxy.scrollTo(Self.bottomAnchor, anchor: .bottom)
            }
            .onChange(of: server.logLines.count) { _, _ in
                proxy.scrollTo(Self.bottomAnchor, anchor: .bottom)
            }
        }
    }
}

/// Applies the second half of ``ContentView``'s modifier chain.
///
/// Exists only to split one over-budget type-check into two. See
/// ``ContentView/applySessionModifiers(to:)``.
private extension View {
    @ViewBuilder
    func sessionModifiers(of owner: ContentView) -> some View {
        owner.applySessionModifiers(to: self)
    }
}

private extension View {
    @ViewBuilder
    func lifecycleModifiers(
        of owner: ContentView,
        displayedMemoryWarning: ModelSizing.MemoryWarning?,
        displayedModelSwitch: ServerManager.PendingModelSwitch?
    ) -> some View {
        owner.applyLifecycleModifiers(
            to: self,
            displayedMemoryWarning: displayedMemoryWarning,
            displayedModelSwitch: displayedModelSwitch
        )
    }
}
