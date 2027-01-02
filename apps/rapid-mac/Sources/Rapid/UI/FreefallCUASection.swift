import SwiftUI

/// Skydive-style Voice & Vision Computer Use workspace powered by Freefall (MIT).
///
/// Follows Rapid 1.3's Cloud-first onboarding (sign up with $0.05 free starter
/// credit for fast, accurate vision control on GPT-6 Luna / Claude Haiku 5.5)
/// with 1-click switching to Local Private MLX VLM models on this Mac.
struct FreefallCUASection: View {
    @Bindable var session: FreefallCUASession
    @Environment(DownloadManager.self) private var downloads: DownloadManager?
    @State private var promptDraft: String = ""
    @FocusState private var composerFocused: Bool

    private var catalogRefreshKey: String {
        "\(session.server.binaryPath?.path ?? "")|\(downloads?.cacheGeneration ?? 0)"
    }

    var body: some View {
        VStack(spacing: 0) {
            topHeaderBar
            Divider()

            ScrollViewReader { proxy in
                ScrollView {
                    VStack(spacing: RapidTheme.Space.md) {
                        if let problem = session.activeCloudNoticeProblem {
                            CloudNoticeCard(
                                model: session.activeCloudModel.displayName,
                                problem: problem,
                                creditWhenStopped: session.cloudAccount?.account?.credit.availableUSD,
                                account: session.cloudAccount,
                                useThisMacLabel: String(localized: "Use this Mac instead"),
                                onRetry: {
                                    Task { await session.startSession(enableVoice: false) }
                                },
                                onUseThisMac: {
                                    session.switchToLocalPrivate()
                                }
                            )
                        }

                        if !session.permissions.canSeeAndAct {
                            permissionsCard
                        }

                        if let note = session.activeModeNote {
                            infoBanner(note, systemImage: "hand.raised")
                        }

                        if let hint = session.localSmallModelHint {
                            infoBanner(hint, systemImage: "lock.shield")
                        }

                        if let error = session.lastError {
                            errorBanner(error)
                        }

                        heroVoiceOrb

                        if !session.timeline.isEmpty {
                            timelineCard
                                .id("timeline-bottom")
                        }
                    }
                    .padding(.horizontal, RapidTheme.Space.xl)
                    .padding(.vertical, RapidTheme.Space.lg)
                    .frame(maxWidth: 720)
                    .frame(maxWidth: .infinity)
                }
                .onChange(of: session.timeline.count) { _, _ in
                    withAnimation(.easeOut(duration: 0.2)) {
                        proxy.scrollTo("timeline-bottom", anchor: .bottom)
                    }
                }
            }

            Divider()
            composerBar
        }
        .background(RapidTheme.surfaceCanvas)
        .accessibilityIdentifier("ComputerUse.Panel")
        .task(id: catalogRefreshKey) {
            await session.refreshReadiness(cacheGeneration: downloads?.cacheGeneration ?? 0)
        }
    }

    // MARK: - Top Bar

    private var topHeaderBar: some View {
        HStack(spacing: RapidTheme.Space.md) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Computer Use")
                    .font(.rapid(.headline))
                Text(privacySummary)
                    .font(RapidFont.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }

            Spacer(minLength: RapidTheme.Space.sm)

            modeMenu
            brainMenu
            safetyPopoverMenu
        }
        .padding(.horizontal, RapidTheme.Space.xl)
        .padding(.vertical, RapidTheme.Space.md)
    }

    private var privacySummary: String {
        switch session.brainMode {
        case .cloud:
            if let credit = session.cloudCreditSummary {
                return String(localized: "Rapid Cloud · \(credit) credit · Asks before paying, sending, or deleting")
            }
            return String(localized: "Rapid Cloud · Screen frames sent to QuickSilver Pro")
        case .local:
            return String(localized: "Private on this Mac · Screen frames & voice stay 100% local")
        }
    }

    private static let inlineCloudModelLimit = 4
    private static let inlineLocalModelLimit = 8

    private var brainMenu: some View {
        Menu {
            if session.isCloudEnabledInApp {
                let cloudAll = session.availableCloudModels
                Section(String(localized: "Rapid Cloud (Recommended)")) {
                    ForEach(Array(cloudAll.prefix(Self.inlineCloudModelLimit)), id: \.id) { model in
                        cloudModelButton(model)
                    }
                    if cloudAll.count > Self.inlineCloudModelLimit {
                        Menu(String(localized: "More cloud models")) {
                            ForEach(Array(cloudAll.dropFirst(Self.inlineCloudModelLimit)), id: \.id) { model in
                                cloudModelButton(model)
                            }
                        }
                        .accessibilityIdentifier("ComputerUse.Brain.MoreCloud")
                    }
                }
                Divider()
            }

            Section(String(localized: "This Mac (100% Private)")) {
                if session.localModels.isEmpty {
                    if session.isRefreshingLocalModels {
                        Button(String(localized: "Checking cached local models…")) {}
                            .disabled(true)
                            .accessibilityIdentifier("ComputerUse.Brain.Local.Loading")
                    } else if let failure = session.localDiscoveryFailure {
                        Button(failure.message) {
                            Task {
                                await session.refreshLocalModels(
                                    cacheGeneration: downloads?.cacheGeneration ?? 0,
                                    force: true
                                )
                            }
                        }
                        .accessibilityIdentifier("ComputerUse.Brain.Local.RetryDiscovery")
                    } else {
                        Button(String(localized: "Use local model (download in Models)")) {
                            session.brainMode = .local
                        }
                        .accessibilityIdentifier("ComputerUse.Brain.Local.Empty")
                    }
                } else {
                    ForEach(Array(session.localModels.prefix(Self.inlineLocalModelLimit)), id: \.alias) { entry in
                        localModelButton(entry)
                    }
                    if session.localModels.count > Self.inlineLocalModelLimit {
                        Menu(String(localized: "More local models")) {
                            ForEach(Array(session.localModels.dropFirst(Self.inlineLocalModelLimit)), id: \.alias) { entry in
                                localModelButton(entry)
                            }
                        }
                        .accessibilityIdentifier("ComputerUse.Brain.MoreLocal")
                    }
                }
            }
        } label: {
            HStack(spacing: 6) {
                Image(systemName: session.brainMode == .cloud ? "cloud.fill" : "desktopcomputer")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(session.brainMode == .cloud ? RapidTheme.brandAmber : .secondary)
                    .accessibilityHidden(true)
                Text(session.activeBrainDisplayName)
                    .font(RapidFont.secondary)
                    .foregroundStyle(session.brainMode == .cloud ? RapidTheme.brandAmber : .primary)
                    .lineLimit(1)
                Image(systemName: "chevron.down")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
            }
            .padding(.horizontal, 10)
            .frame(height: 28)
            .background(RapidTheme.surfaceRaised, in: Capsule())
            .overlay(Capsule().strokeBorder(RapidTheme.hairlineStrong, lineWidth: 1))
            .contentShape(Capsule())
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityIdentifier("ComputerUse.BrainPicker")
    }

    private func cloudModelButton(_ model: CloudModel) -> some View {
        Button {
            session.selectedCloudModelID = model.id
            session.brainMode = .cloud
        } label: {
            HStack {
                Text(model.displayName)
                if session.brainMode == .cloud && session.activeCloudModel.id == model.id {
                    Image(systemName: "checkmark")
                }
            }
        }
        .accessibilityIdentifier("ComputerUse.Brain.Cloud.\(model.id)")
    }

    private func localModelButton(_ entry: ModelEntry) -> some View {
        Button {
            session.selectedLocalModelAlias = entry.alias
            session.brainMode = .local
        } label: {
            HStack {
                if session.recommendedLocalVisionAlias == entry.alias {
                    Text("\(entry.alias) · \(String(localized: "Best for this Mac"))")
                } else {
                    Text(entry.alias)
                }
                if session.brainMode == .local && session.resolvedLocalAlias == entry.alias {
                    Image(systemName: "checkmark")
                }
            }
        }
        .accessibilityIdentifier("ComputerUse.Brain.Local.\(entry.alias)")
    }

    private var modeMenu: some View {
        Menu {
            ForEach(FreefallControlMode.allCases, id: \.self) { mode in
                Button {
                    session.controlMode = mode
                } label: {
                    HStack {
                        VStack(alignment: .leading) {
                            Text(mode.title)
                            Text(mode.subtitle)
                        }
                        if session.controlMode == mode {
                            Image(systemName: "checkmark")
                        }
                    }
                }
                .accessibilityIdentifier("ComputerUse.Mode.\(mode.rawValue)")
            }
        } label: {
            HStack(spacing: 5) {
                Image(systemName: modeSymbol(session.controlMode))
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                Text(session.controlMode.title)
                    .font(RapidFont.secondary)
                    .foregroundStyle(.primary)
                Image(systemName: "chevron.down")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
            }
            .padding(.horizontal, 10)
            .frame(height: 28)
            .background(RapidTheme.surfaceRaised, in: Capsule())
            .overlay(Capsule().strokeBorder(RapidTheme.hairlineStrong, lineWidth: 1))
            .contentShape(Capsule())
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityIdentifier("ComputerUse.ModePicker")
    }

    private var safetyPopoverMenu: some View {
        Menu {
            Toggle(
                String(localized: "Ask before paying, sending, deleting, or passwords"),
                isOn: $session.confirmationsEnabled
            )
            .accessibilityIdentifier("ComputerUse.Safety.ConfirmationsToggle")
            Toggle(
                String(localized: "Speak replies aloud"),
                isOn: $session.speakReplies
            )
            .accessibilityIdentifier("ComputerUse.Safety.SpeakRepliesToggle")
            if session.cachedNeuralTTSAlias != nil {
                Toggle(
                    String(localized: "Natural neural voice (Qwen3-TTS)"),
                    isOn: $session.preferNeuralVoice
                )
                .accessibilityIdentifier("ComputerUse.Safety.NeuralVoiceToggle")
            }
            Divider()
            if !session.permissions.inputMonitoring {
                Button(String(localized: "Enable Input Monitoring (full Drive takeover)")) {
                    session.requestInputMonitoring()
                    session.openInputMonitoringSettings()
                }
                .accessibilityIdentifier("ComputerUse.Safety.EnableInputMonitoring")
            }
            Button(String(localized: "Refresh permissions")) {
                Task {
                    await session.refreshReadiness(
                        cacheGeneration: downloads?.cacheGeneration ?? 0,
                        forceLocalRefresh: session.localDiscoveryFailure != nil
                    )
                }
            }
            .accessibilityIdentifier("ComputerUse.Safety.RefreshPermissions")
            if !session.timeline.isEmpty {
                Divider()
                Button(String(localized: "Clear session history")) {
                    session.clearTimeline()
                }
                .accessibilityIdentifier("ComputerUse.Safety.ClearHistory")
            }
        } label: {
            Image(systemName: session.confirmationsEnabled ? "checkmark.shield.fill" : "shield")
                .font(.system(size: 13, weight: .semibold))
                .foregroundStyle(session.confirmationsEnabled ? Color.green : .secondary)
                .frame(width: 28, height: 28)
                .background(RapidTheme.surfaceRaised, in: Circle())
                .overlay(Circle().strokeBorder(RapidTheme.hairlineStrong, lineWidth: 1))
                .contentShape(Circle())
        }
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .help(String(localized: "Safety & voice options"))
        .accessibilityIdentifier("ComputerUse.SafetyMenu")
    }

    private func modeSymbol(_ mode: FreefallControlMode) -> String {
        switch mode {
        case .drive: "cursorarrow.click.2"
        case .background: "square.stack.3d.down.right"
        case .guide: "hand.point.up.left"
        }
    }

    // MARK: - Permissions Card

    private var permissionsCard: some View {
        VStack(alignment: .leading, spacing: RapidTheme.Space.sm) {
            HStack {
                Label(
                    String(localized: "Allow Rapid-MLX Desktop to see and control your Mac"),
                    systemImage: "lock.open.display"
                )
                .font(RapidFont.bodyEmphasis)
                Spacer()
                Button(String(localized: "Refresh")) {
                    Task {
                        await session.refreshReadiness(
                            cacheGeneration: downloads?.cacheGeneration ?? 0,
                            forceLocalRefresh: session.localDiscoveryFailure != nil
                        )
                    }
                }
                .buttonStyle(.rapidSecondaryCompact)
                .accessibilityIdentifier("ComputerUse.Permissions.Refresh")
            }

            HStack(spacing: RapidTheme.Space.sm) {
                if !session.permissions.screenRecording {
                    permissionButton(
                        title: String(localized: "Allow Screen Recording"),
                        id: "ComputerUse.Permissions.ScreenRecording"
                    ) {
                        session.requestScreenRecording()
                        session.openScreenRecordingSettings()
                    }
                }
                if !session.permissions.accessibility {
                    permissionButton(
                        title: String(localized: "Allow Accessibility"),
                        id: "ComputerUse.Permissions.Accessibility"
                    ) {
                        session.requestAccessibility()
                        session.openAccessibilitySettings()
                    }
                }
                if session.controlMode == .drive && !session.permissions.inputMonitoring {
                    permissionButton(
                        title: String(localized: "Allow Input Monitoring"),
                        id: "ComputerUse.Permissions.InputMonitoring"
                    ) {
                        session.requestInputMonitoring()
                        session.openInputMonitoringSettings()
                    }
                }
            }
        }
        .padding(RapidTheme.Space.md)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RapidTheme.surfaceRaised, in: RoundedRectangle(cornerRadius: RapidTheme.Radius.card))
        .overlay(
            RoundedRectangle(cornerRadius: RapidTheme.Radius.card)
                .strokeBorder(Color.orange.opacity(0.35))
        )
        .accessibilityIdentifier("ComputerUse.PermissionsCard")
    }

    private func permissionButton(title: String, id: String, action: @escaping () -> Void) -> some View {
        Button(title, action: action)
            .buttonStyle(RapidSecondaryButtonStyle(height: RapidTheme.ControlHeight.small))
            .accessibilityIdentifier(id)
    }

    // MARK: - Skydive Voice Orb

    private var heroVoiceOrb: some View {
        VStack(spacing: RapidTheme.Space.md) {
            Button {
                Task { await session.toggleVoiceSession() }
            } label: {
                ZStack {
                    Circle()
                        .fill(orbTint.opacity(session.isActive ? 0.22 : 0.12))
                        .frame(width: 132, height: 132)
                    Circle()
                        .fill(
                            LinearGradient(
                                colors: orbGradientColors,
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                        .frame(width: 96, height: 96)
                        .shadow(color: orbTint.opacity(0.32), radius: 14, y: 6)
                    Image(systemName: orbSymbol)
                        .font(.system(size: 34, weight: .semibold))
                        .foregroundStyle(.white)
                }
            }
            .buttonStyle(.plain)
            .disabled(session.needsCloudOnboarding || !session.permissions.canSeeAndAct)
            .opacity((session.needsCloudOnboarding || !session.permissions.canSeeAndAct) ? 0.55 : 1)
            .accessibilityIdentifier("ComputerUse.VoiceOrb")

            VStack(spacing: 4) {
                Text(heroHeadline)
                    .font(.system(size: 20, weight: .semibold))
                Text(heroSubtitle)
                    .font(RapidFont.secondary)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 460)
            }

            if session.isActive {
                HStack(spacing: RapidTheme.Space.sm) {
                    Button(session.phase == .paused ? String(localized: "Resume") : String(localized: "Pause")) {
                        session.togglePause()
                    }
                    .buttonStyle(RapidSecondaryButtonStyle(height: RapidTheme.ControlHeight.small))
                    .accessibilityIdentifier("ComputerUse.PauseButton")

                    Button(String(localized: "Stop")) {
                        session.stopSession()
                    }
                    .buttonStyle(RapidSecondaryButtonStyle(height: RapidTheme.ControlHeight.small))
                    .accessibilityIdentifier("ComputerUse.StopButton")
                }
            }
        }
        .padding(.vertical, RapidTheme.Space.md)
    }

    private var heroHeadline: String {
        switch session.phase {
        case .idle: String(localized: "Tap to control your Mac with voice")
        case .starting: String(localized: "Starting vision control…")
        case .listening: String(localized: "Listening — say what you need")
        case .thinking: String(localized: "Looking at your screen…")
        case .working: String(localized: "Acting on your Mac…")
        case .confirming: String(localized: "Waiting for your confirmation")
        case .paused: String(localized: "Paused")
        case .failed: String(localized: "Computer Use stopped")
        }
    }

    private var heroSubtitle: String {
        if !session.statusLine.isEmpty {
            return session.statusLine
        }
        return String(localized: "Rapid sees your screen, clicks, drags, and types across apps — and always asks before paying, sending, or deleting. Press Esc twice to stop anytime.")
    }

    private var orbSymbol: String {
        switch session.phase {
        case .idle, .failed: "mic.fill"
        case .starting, .thinking, .working: "sparkles"
        case .listening: "waveform"
        case .confirming: "checkmark.shield.fill"
        case .paused: "pause.fill"
        }
    }

    private var orbTint: Color {
        switch session.phase {
        case .idle: Color.blue
        case .starting, .thinking, .working: Color.indigo
        case .listening: Color.teal
        case .confirming, .paused: Color.orange
        case .failed: Color.red
        }
    }

    private var orbGradientColors: [Color] {
        switch session.phase {
        case .idle: [Color(red: 0.16, green: 0.62, blue: 0.98), Color(red: 0.12, green: 0.44, blue: 0.92)]
        case .starting, .thinking, .working: [Color.blue, Color.indigo]
        case .listening: [Color.cyan, Color.teal]
        case .confirming, .paused: [Color.orange, Color.yellow]
        case .failed: [Color.red, Color.orange]
        }
    }

    // MARK: - Banners & Live Timeline

    private func infoBanner(_ message: String, systemImage: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: systemImage)
                .foregroundStyle(.secondary)
                .padding(.top, 1)
            Text(message)
                .font(RapidFont.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, RapidTheme.Space.md)
        .padding(.vertical, RapidTheme.Space.sm)
        .background(RapidTheme.surfaceRaised, in: RoundedRectangle(cornerRadius: RapidTheme.Radius.input))
    }

    private func errorBanner(_ message: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
                .padding(.top, 1)
            Text(message)
                .font(RapidFont.secondary)
                .foregroundStyle(.red)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(RapidTheme.Space.md)
        .background(Color.red.opacity(0.08), in: RoundedRectangle(cornerRadius: RapidTheme.Radius.input))
        .overlay(
            RoundedRectangle(cornerRadius: RapidTheme.Radius.input)
                .strokeBorder(Color.red.opacity(0.25))
        )
        .accessibilityIdentifier("ComputerUse.ErrorBanner")
    }

    private var timelineCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            ForEach(session.timeline) { item in
                HStack(alignment: .top, spacing: 10) {
                    Image(systemName: timelineIcon(for: item.kind))
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(timelineColor(for: item.kind))
                        .frame(width: 18, alignment: .center)
                        .padding(.top, 2)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(item.text)
                            .font(item.kind == .user ? RapidFont.bodyEmphasis : RapidFont.secondary)
                            .foregroundStyle(item.kind == .error ? .red : .primary)
                            .textSelection(.enabled)
                        if let detail = item.detail, !detail.isEmpty {
                            Text(detail)
                                .font(RapidFont.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                    Spacer(minLength: 0)
                }
            }
        }
        .padding(RapidTheme.Space.md)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RapidTheme.surfaceRaised, in: RoundedRectangle(cornerRadius: RapidTheme.Radius.card))
        .overlay(
            RoundedRectangle(cornerRadius: RapidTheme.Radius.card)
                .strokeBorder(RapidTheme.hairlineStrong)
        )
        .accessibilityIdentifier("ComputerUse.Timeline")
    }

    private func timelineIcon(for kind: FreefallTimelineItem.Kind) -> String {
        switch kind {
        case .user: "waveform"
        case .action: "cursorarrow.click"
        case .reply: "bubble.left.fill"
        case .confirmation: "checkmark.shield.fill"
        case .notice: "info.circle"
        case .error: "exclamationmark.triangle.fill"
        }
    }

    private func timelineColor(for kind: FreefallTimelineItem.Kind) -> Color {
        switch kind {
        case .user: .primary
        case .action: .blue
        case .reply: .teal
        case .confirmation: .orange
        case .notice: .secondary
        case .error: .red
        }
    }

    // MARK: - Bottom Composer

    private var composerBar: some View {
        HStack(spacing: RapidTheme.Space.sm) {
            TextField(
                String(localized: "Or type what to do on your Mac…"),
                text: $promptDraft
            )
            .textFieldStyle(.plain)
            .focused($composerFocused)
            .onSubmit { sendDraft() }
            .accessibilityIdentifier("ComputerUse.PromptField")

            Button(action: sendDraft) {
                Image(systemName: "arrow.up")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(width: 28, height: 28)
                    .background(
                        Circle().fill(canSendDraft ? RapidTheme.brandAmber : Color.secondary.opacity(0.35))
                    )
            }
            .buttonStyle(.plain)
            .disabled(!canSendDraft)
            .accessibilityIdentifier("ComputerUse.SendButton")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
        .background(RapidTheme.surfaceRaised, in: Capsule())
        .overlay(Capsule().strokeBorder(RapidTheme.hairlineStrong))
        .padding(.horizontal, RapidTheme.Space.xl)
        .padding(.vertical, RapidTheme.Space.md)
        .frame(maxWidth: 720)
        .frame(maxWidth: .infinity)
    }

    private var canSendDraft: Bool {
        !promptDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !session.needsCloudOnboarding
            && session.permissions.canSeeAndAct
    }

    private func sendDraft() {
        guard canSendDraft else { return }
        let text = promptDraft
        promptDraft = ""
        Task { await session.submitTextPrompt(text) }
    }
}
