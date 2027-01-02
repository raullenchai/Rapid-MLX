import AppKit
import ApplicationServices
import AVFoundation
import Combine
import CoreGraphics
import Foundation
import FreefallClient
import FreefallCore
import Observation

/// Brain selection for Skydive-style Computer Use: Cloud-first (Rapid Cloud 1.3
/// with $0.05 free starter credit) or Local Private (100% on-device MLX VLM).
enum FreefallBrainMode: String, CaseIterable, Equatable, Sendable {
    case cloud
    case local

    var title: String {
        switch self {
        case .cloud: String(localized: "Rapid Cloud")
        case .local: String(localized: "This Mac (Private)")
        }
    }
}

/// Operating mode exposed in the Skydive UI (maps 1:1 to Freefall `InputMode`).
enum FreefallControlMode: String, CaseIterable, Equatable, Sendable {
    case drive
    case background
    case guide

    var title: String {
        switch self {
        case .drive: String(localized: "Drive")
        case .background: String(localized: "Background")
        case .guide: String(localized: "Guide")
        }
    }

    var subtitle: String {
        switch self {
        case .drive: String(localized: "Full visual click, drag & type")
        case .background: String(localized: "Acts without moving your pointer")
        case .guide: String(localized: "Points & draws on screen, never clicks")
        }
    }

    var freefallMode: InputMode {
        switch self {
        case .drive: .drive
        case .background: .background
        case .guide: .guide
        }
    }
}

/// Live permission readiness for `Rapid-MLX Desktop.app` (single TCC identity).
struct FreefallPermissions: Equatable, Sendable {
    let screenRecording: Bool
    let accessibility: Bool
    let inputMonitoring: Bool
    let microphone: Bool

    var canSeeAndAct: Bool { screenRecording && accessibility }
    var canUseFullDrive: Bool { screenRecording && accessibility && inputMonitoring }

    static func current() -> FreefallPermissions {
        let mic = AVCaptureDevice.authorizationStatus(for: .audio) == .authorized
        return FreefallPermissions(
            screenRecording: CGPreflightScreenCaptureAccess(),
            accessibility: AXIsProcessTrusted(),
            inputMonitoring: CGPreflightListenEventAccess(),
            microphone: mic
        )
    }
}

/// One step / message rendered in the Computer Use live timeline.
struct FreefallTimelineItem: Identifiable, Equatable, Sendable {
    enum Kind: String, Equatable, Sendable {
        case user
        case action
        case reply
        case confirmation
        case notice
        case error
    }

    let id = UUID()
    let kind: Kind
    let text: String
    let detail: String?
    let timestamp: Date

    init(kind: Kind, text: String, detail: String? = nil, timestamp: Date = Date()) {
        self.kind = kind
        self.text = text
        self.detail = detail
        self.timestamp = timestamp
    }
}

/// Unified `@MainActor @Observable` session controller combining:
/// - **Freefall (MIT)** visual Brain + `ClientSession` (ScreenCaptureKit, pixel
///   clicking, drag & drop, AX+OCR fusion, hardware takeover, and non-bypassable
///   Confirm pill before paying, sending, deleting, or entering passwords)
/// - **Rapid 1.3 Cloud** (`gpt-6-luna` / `claude-haiku-5-5`, $0.05 starter credit)
///   and **Local MLX VLM** (`Qwen3.5-4B/9B/27B/35B`) brain switching
/// - **Rapid Native Skydive Voice** (`LiveVoiceSession` + `TinyASR` + `ReplySpeaker`
///   + fixed-frame non-drifting `LiveCUAHUD` hidden from ScreenCaptureKit)
@MainActor
@Observable
final class FreefallCUASession {
    enum SessionPhase: Equatable, Sendable {
        case idle
        case starting
        case listening
        case thinking
        case working
        case confirming
        case paused
        case failed
    }

    private enum DefaultsKey {
        static let brainMode = "rapid.freefall.brainMode"
        static let cloudModelID = "rapid.freefall.cloudModelID"
        static let localModelAlias = "rapid.freefall.localModelAlias"
        static let controlMode = "rapid.freefall.controlMode"
        static let confirmations = "rapid.freefall.confirmations"
        static let speakReplies = "rapid.freefall.speakReplies"
        static let preferNeuralVoice = "rapid.freefall.preferNeuralVoice"
    }

    private final class NeuralRouteBox {
        var resolve: (@MainActor () -> NeuralTTSRoute?)?
    }

    // MARK: - Observable UI state

    var brainMode: FreefallBrainMode {
        didSet {
            defaults.set(brainMode.rawValue, forKey: DefaultsKey.brainMode)
            if brainMode != oldValue, isActive {
                Task { await restartSessionForSettingsChange() }
            }
        }
    }

    var selectedCloudModelID: String {
        didSet {
            defaults.set(selectedCloudModelID, forKey: DefaultsKey.cloudModelID)
            if selectedCloudModelID != oldValue, brainMode == .cloud, isActive {
                Task { await restartSessionForSettingsChange() }
            }
        }
    }

    var selectedLocalModelAlias: String {
        didSet {
            defaults.set(selectedLocalModelAlias, forKey: DefaultsKey.localModelAlias)
            if selectedLocalModelAlias != oldValue, brainMode == .local, isActive {
                Task { await restartSessionForSettingsChange() }
            }
        }
    }

    var controlMode: FreefallControlMode {
        didSet {
            defaults.set(controlMode.rawValue, forKey: DefaultsKey.controlMode)
            if controlMode != oldValue, isActive {
                Task { await restartSessionForSettingsChange() }
            }
        }
    }

    var confirmationsEnabled: Bool {
        didSet {
            defaults.set(confirmationsEnabled, forKey: DefaultsKey.confirmations)
            if confirmationsEnabled != oldValue, isActive {
                Task { await restartSessionForSettingsChange() }
            }
        }
    }

    var speakReplies: Bool {
        didSet {
            defaults.set(speakReplies, forKey: DefaultsKey.speakReplies)
            if !speakReplies {
                voice.stopSpeaking()
            }
        }
    }

    var preferNeuralVoice: Bool {
        didSet {
            defaults.set(preferNeuralVoice, forKey: DefaultsKey.preferNeuralVoice)
        }
    }

    private(set) var phase: SessionPhase = .idle
    private(set) var statusLine: String = ""
    private(set) var activeModeNote: String? = nil
    private(set) var lastError: String? = nil
    private(set) var cloudProblem: CloudChatError? = nil
    private(set) var permissions: FreefallPermissions = FreefallPermissions.current()
    private(set) var timeline: [FreefallTimelineItem] = []
    private(set) var localModels: [ModelEntry] = []
    private(set) var isRefreshingLocalModels: Bool = false
    private(set) var localDiscoveryFailure: CachedModelDiscoveryFailure? = nil
    private(set) var cachedNeuralTTSAlias: String? = nil
    private(set) var activeAppSummary: String = ""
    private(set) var pendingConfirmationDetail: String? = nil
    @ObservationIgnored let physicalRAMGB: Double
    @ObservationIgnored private var lastCacheGeneration: UInt = 0

    // MARK: - Owned subsystems

    @ObservationIgnored let server: ServerManager
    @ObservationIgnored let cloudAccount: CloudAccountModel?
    @ObservationIgnored let brainManager: FreefallBrainManager
    @ObservationIgnored let voice: LiveVoiceSession
    @ObservationIgnored private let hud = LiveCUAHUD()
    @ObservationIgnored private let defaults: UserDefaults

    @ObservationIgnored private var overlayController: OverlayController?
    @ObservationIgnored private var clientSession: ClientSession?
    @ObservationIgnored private var confirmCancellable: AnyCancellable?
    @ObservationIgnored private var pendingPrompts: [String] = []
    @ObservationIgnored private var isConnectedToBrain = false
    @ObservationIgnored private var didHideMainWindow = false
    @ObservationIgnored private var lastSpokenText: String = ""
    @ObservationIgnored private var didDeliverReplyForCurrentTask = false

    init(
        server: ServerManager,
        cloudAccount: CloudAccountModel?,
        brainManager: FreefallBrainManager = FreefallBrainManager(),
        voice: LiveVoiceSession? = nil,
        physicalRAMGB: Double = MacHardware.detect().physicalRAMGB,
        defaults: UserDefaults = .standard
    ) {
        self.server = server
        self.cloudAccount = cloudAccount
        self.brainManager = brainManager
        self.physicalRAMGB = physicalRAMGB
        self.defaults = defaults

        let routeBox = NeuralRouteBox()
        if let voice {
            self.voice = voice
        } else {
            let hybridSpeaker = ReplySpeaker {
                HybridVoiceSpeechEngine(routeProvider: { routeBox.resolve?() })
            }
            self.voice = LiveVoiceSession.live(speaker: hybridSpeaker)
        }

        let cloudAvailable = cloudAccount != nil && cloudAccount?.isOff == false
        if let saved = defaults.string(forKey: DefaultsKey.brainMode),
           let parsed = FreefallBrainMode(rawValue: saved) {
            self.brainMode = (parsed == .cloud && !cloudAvailable) ? .local : parsed
        } else {
            // 1.3 Cloud-first default when Cloud is enabled; local otherwise.
            self.brainMode = cloudAvailable ? .cloud : .local
        }

        self.selectedCloudModelID = defaults.string(forKey: DefaultsKey.cloudModelID)
            ?? CloudModel.standardID
        self.selectedLocalModelAlias = defaults.string(forKey: DefaultsKey.localModelAlias)
            ?? defaults.string(forKey: SessionModelRestore.chatAliasStorageKey)
            ?? ""
        if let savedMode = defaults.string(forKey: DefaultsKey.controlMode),
           let parsedMode = FreefallControlMode(rawValue: savedMode) {
            self.controlMode = parsedMode
        } else {
            self.controlMode = .drive
        }
        if defaults.object(forKey: DefaultsKey.confirmations) != nil {
            self.confirmationsEnabled = defaults.bool(forKey: DefaultsKey.confirmations)
        } else {
            self.confirmationsEnabled = true
        }
        if defaults.object(forKey: DefaultsKey.speakReplies) != nil {
            self.speakReplies = defaults.bool(forKey: DefaultsKey.speakReplies)
        } else {
            self.speakReplies = true
        }
        if defaults.object(forKey: DefaultsKey.preferNeuralVoice) != nil {
            self.preferNeuralVoice = defaults.bool(forKey: DefaultsKey.preferNeuralVoice)
        } else {
            self.preferNeuralVoice = true
        }

        routeBox.resolve = { [weak self] in
            self?.activeNeuralTTSRoute()
        }
        wireVoiceCallbacks()
    }

    // MARK: - Derived UI helpers

    var isActive: Bool {
        switch phase {
        case .starting, .listening, .thinking, .working, .confirming, .paused:
            return true
        case .idle, .failed:
            return false
        }
    }

    var isCloudEnabledInApp: Bool {
        guard let cloudAccount else { return false }
        return !cloudAccount.isOff
    }

    var availableCloudModels: [CloudModel] {
        let accountModels = cloudAccount?.account?.models ?? []
        return accountModels.isEmpty ? CloudModel.builtIn : accountModels
    }

    var activeCloudModel: CloudModel {
        availableCloudModels.first(where: { $0.id == selectedCloudModelID })
            ?? availableCloudModels.first(where: \.isDefault)
            ?? availableCloudModels[0]
    }

    var isCloudSignedIn: Bool {
        cloudAccount?.account != nil
    }

    var needsCloudOnboarding: Bool {
        brainMode == .cloud && isCloudEnabledInApp && !isCloudSignedIn
    }

    /// Active Cloud notice routed directly into Rapid 1.3's canonical
    /// ``CloudNoticeCard`` so sign-in, browser waiting, Keychain/account
    /// problems, and credit notices share one exact implementation with Chat.
    var activeCloudNoticeProblem: CloudChatError? {
        guard brainMode == .cloud, isCloudEnabledInApp else { return nil }
        if let cloudProblem { return cloudProblem }
        if let accountProblem = cloudAccount?.problem {
            let mapped = CloudChatError(accountProblem)
            if mapped != .signIn || !isCloudSignedIn {
                return mapped
            }
        }
        if !isCloudSignedIn { return .signIn }
        return nil
    }

    var cloudCreditSummary: String? {
        guard let credit = cloudAccount?.account?.credit else { return nil }
        return CloudSettingsPanel.amount(credit.availableUSD)
    }

    /// Empirically verified local MLX vision models ranked for this Mac's RAM tier
    /// (benchmarked at max_edge=1024 on Studio: Gemma-4-26B ~611 ms 5/5,
    /// Qwen3.5-35B-A3B ~670 ms 5/5, Qwen3.5-9B-8bit ~1075 ms 5/5, Qwen3.5-4B-8bit ~650 ms 5/5).
    static func localGoldenVisionAliases(forPhysicalRAMGB ramGB: Double) -> [String] {
        if ramGB >= 32 {
            return [
                "gemma-4-26b-4bit",
                "qwen3.5-35b-4bit",
                "qwen3.5-35b-6bit",
                "qwen3.5-35b-8bit",
                "qwen3.5-27b-4bit",
                "qwen3.5-9b-8bit",
                "qwen3.5-9b-4bit",
                "gemma-4-12b-4bit",
            ]
        }
        if ramGB >= 24 {
            return [
                "gemma-4-26b-4bit",
                "qwen3.5-9b-8bit",
                "qwen3.5-9b-6bit",
                "qwen3.5-9b-4bit",
                "gemma-4-12b-4bit",
                "qwen3.5-4b-8bit",
            ]
        }
        if ramGB >= 18 {
            return [
                "qwen3.5-9b-8bit",
                "qwen3.5-9b-6bit",
                "qwen3.5-9b-4bit",
                "gemma-4-12b-4bit",
                "qwen3.5-4b-8bit",
                "qwen3.5-4b-4bit",
            ]
        }
        return [
            "qwen3.5-4b-8bit",
            "qwen3.5-4b-4bit",
            "gemma-4-e4b-4bit",
            "qwen3-vl-4b-4bit",
            "lfm3-vl-2b-4bit",
        ]
    }

    /// Best cached local vision model for this Mac's RAM tier, if one is downloaded.
    var recommendedLocalVisionAlias: String? {
        let golden = Self.localGoldenVisionAliases(forPhysicalRAMGB: physicalRAMGB)
        for alias in golden where localModels.contains(where: { $0.alias == alias }) {
            return alias
        }
        return localModels.first(where: { Self.isVisionCapableLocal($0, binary: server.binaryPath) })?.alias
    }

    /// Preferred capture long-edge pixels: 1024 px for local MLX VLMs cuts vision
    /// prefill ~30% with equal or higher click accuracy; Cloud keeps full 1280 px.
    static func preferredCaptureMaxEdge(for mode: FreefallBrainMode) -> Int {
        switch mode {
        case .local: return 1024
        case .cloud: return 1280
        }
    }

    /// Best resolved local chat/VLM model alias, avoiding frame-0 "No local model" flash.
    var resolvedLocalAlias: String? {
        let explicit = selectedLocalModelAlias.trimmingCharacters(in: .whitespacesAndNewlines)
        if !explicit.isEmpty, localModels.isEmpty || localModels.contains(where: { $0.alias == explicit }) {
            return explicit
        }
        if case .ready(let loaded) = server.state, !loaded.isEmpty {
            return loaded
        }
        if case .starting(let loading) = server.state, !loading.isEmpty {
            return loading
        }
        if let golden = recommendedLocalVisionAlias {
            return golden
        }
        if let first = localModels.first {
            return first.alias
        }
        if let persisted = defaults.string(forKey: SessionModelRestore.chatAliasStorageKey), !persisted.isEmpty {
            return persisted
        }
        return nil
    }

    var activeBrainDisplayName: String {
        switch brainMode {
        case .cloud:
            return activeCloudModel.displayName
        case .local:
            return resolvedLocalAlias ?? String(localized: "No local model")
        }
    }

    var isSelectedLocalVisionCapable: Bool {
        guard let alias = resolvedLocalAlias else { return false }
        if let entry = localModels.first(where: { $0.alias == alias }) {
            return Self.isVisionCapableLocal(entry, binary: server.binaryPath)
        }
        return ModelCatalogCache.supportsImageInput(forAlias: alias, binary: server.binaryPath)
            || alias.localizedCaseInsensitiveContains("qwen3.5")
            || alias.localizedCaseInsensitiveContains("-vl")
    }

    /// Subtle advisory when user picks a compact <=4B local model in private mode.
    var localSmallModelHint: String? {
        guard brainMode == .local, let alias = resolvedLocalAlias else { return nil }
        let repo = localModels.first(where: { $0.alias == alias })?.hfRepo ?? ""
        // Match parameter-size tokens (e.g. "-4b", "-3b", "-0.8b") without matching
        // quantization suffixes like "-4bit" on a 27B/35B model.
        let pattern = #"(?:^|[-_:/])(?:0\.8|1\.2|1\.7|2|3|4)b(?![a-z0-9])"#
        if alias.lowercased().range(of: pattern, options: .regularExpression) != nil
            || repo.lowercased().range(of: pattern, options: .regularExpression) != nil {
            return String(localized: "Compact local model selected — private on this Mac, but slower on complex multi-step apps. Use Rapid Cloud or a 9B–35B model for best accuracy.")
        }
        return nil
    }

    static func isVisionCapableLocal(_ entry: ModelEntry, binary: URL?) -> Bool {
        if ModelCatalogCache.supportsImageInput(forAlias: entry.alias, binary: binary) {
            return true
        }
        let combined = "\(entry.alias) \(entry.hfRepo ?? "")".lowercased()
        return combined.contains("qwen3.5")
            || combined.contains("qwen3.6")
            || combined.contains("-vl")
            || combined.contains("gemma-4")
    }

    private static func parameterBillionsRank(for entry: ModelEntry) -> Double {
        let combined = "\(entry.alias) \(entry.hfRepo ?? "")".lowercased()
        let pattern = #"(?:^|[-_:/])(\d+(?:\.\d+)?)b(?![a-z0-9])"#
        guard let regex = try? NSRegularExpression(pattern: pattern),
              let match = regex.firstMatch(in: combined, range: NSRange(combined.startIndex..., in: combined)),
              let numRange = Range(match.range(at: 1), in: combined),
              let value = Double(combined[numRange]) else {
            return 0
        }
        return value
    }

    // MARK: - Refresh & Permissions

    func refreshReadiness(cacheGeneration: UInt = 0, forceLocalRefresh: Bool = false) async {
        permissions = FreefallPermissions.current()
        lastCacheGeneration = cacheGeneration
        if !forceLocalRefresh, localModels.isEmpty,
           let seeded = ModelCatalogCache.seed(generation: cacheGeneration) {
            applyLocalCatalogEntries(seeded)
        }
        // Run Cloud account check and local catalog/TTS discovery concurrently
        // so network latency never delays local model or Qwen3-TTS discovery.
        async let cloudTask: Void = refreshCloudAccount()
        async let localTask: Void = refreshLocalModels(
            cacheGeneration: cacheGeneration,
            force: forceLocalRefresh
        )
        _ = await (cloudTask, localTask)
    }

    private func refreshCloudAccount() async {
        if let cloudAccount, !cloudAccount.isOff {
            await cloudAccount.refresh()
        }
    }

    func refreshLocalModels(cacheGeneration: UInt? = nil, force: Bool = false) async {
        let generation = cacheGeneration ?? lastCacheGeneration
        lastCacheGeneration = generation
        if !force, localModels.isEmpty,
           let seeded = ModelCatalogCache.seed(generation: generation) {
            applyLocalCatalogEntries(seeded)
        }
        guard let binary = server.binaryPath else { return }
        isRefreshingLocalModels = true
        defer { isRefreshingLocalModels = false }

        if force {
            await ModelCatalogCache.shared.invalidate()
        }

        // Kick off cached Qwen3-TTS discovery concurrently with the shared
        // ModelCatalogCache read (same cacheGeneration as ContentView/ModelPickerBar,
        // so chat/VLM discovery joins the existing in-flight or cached snapshot
        // without canceling it or spawning a duplicate subprocess).
        let requestedOverride = CachedModelDiscovery.requestedOverrideURL()
        let audioTask = Task {
            await CachedModelDiscovery.discoverCatalog(requestedOverride: requestedOverride) { override in
                await ModelCatalog.audioEntries(binary: binary, hubCacheOverride: override)
            }
        }

        let result = await ModelCatalogCache.shared.discoveryResult(
            binary: binary,
            generation: generation
        )
        localDiscoveryFailure = result.failure
        if result.failure == nil {
            applyLocalCatalogEntries(result.entries)
        }

        let audioDiscovery = await audioTask.value
        if audioDiscovery.failure == nil {
            applyAudioCatalogEntries(audioDiscovery.entries)
        }
    }

    func applyLocalCatalogEntries(_ entries: [ModelEntry]) {
        let loadedAlias: String? = switch server.state {
        case .ready(let alias), .starting(let alias): alias
        default: nil
        }
        let downloaded = entries.filter { entry in
            ModelSelectionPurpose.chat.accepts(entry)
                && (entry.cached || entry.alias == loadedAlias)
        }
        let goldenOrder = Self.localGoldenVisionAliases(forPhysicalRAMGB: physicalRAMGB)
        // Prioritize: currently loaded model first, then RAM-tier benchmarked
        // golden vision picks, then remaining cached VLMs by descending size.
        localModels = downloaded.sorted { lhs, rhs in
            let lLoaded = lhs.alias == loadedAlias
            let rLoaded = rhs.alias == loadedAlias
            if lLoaded != rLoaded { return lLoaded }
            let lGolden = goldenOrder.firstIndex(of: lhs.alias) ?? Int.max
            let rGolden = goldenOrder.firstIndex(of: rhs.alias) ?? Int.max
            if lGolden != rGolden { return lGolden < rGolden }
            let lVis = Self.isVisionCapableLocal(lhs, binary: server.binaryPath)
            let rVis = Self.isVisionCapableLocal(rhs, binary: server.binaryPath)
            if lVis != rVis { return lVis }
            let lSize = Self.parameterBillionsRank(for: lhs)
            let rSize = Self.parameterBillionsRank(for: rhs)
            if lSize != rSize { return lSize > rSize }
            return lhs.alias.localizedStandardCompare(rhs.alias) == .orderedAscending
        }
        if selectedLocalModelAlias.isEmpty
            || (!localModels.isEmpty && !localModels.contains(where: { $0.alias == selectedLocalModelAlias })),
           let resolved = resolvedLocalAlias {
            selectedLocalModelAlias = resolved
        }
    }

    func applyAudioCatalogEntries(_ audioEntries: [ModelEntry]) {
        // Discover cached local neural TTS (Qwen3-TTS) for co-loaded natural speech
        // without ever triggering a surprise download.
        let preferredTTS = ["qwen3-tts-4bit", "qwen3-tts-6bit", "qwen3-tts"]
        cachedNeuralTTSAlias = preferredTTS.first { alias in
            audioEntries.contains { $0.alias == alias && $0.cached }
        }
    }

    func requestScreenRecording() {
        _ = MacAutomationPermissions.request(.screenRecording)
        permissions = FreefallPermissions.current()
    }

    func openScreenRecordingSettings() {
        MacAutomationPermissions.openSystemPrivacyPane(for: .screenRecording)
    }

    func requestAccessibility() {
        _ = MacAutomationPermissions.request(.accessibility)
        permissions = FreefallPermissions.current()
    }

    func openAccessibilitySettings() {
        MacAutomationPermissions.openSystemPrivacyPane(for: .accessibility)
    }

    func requestInputMonitoring() {
        _ = CGRequestListenEventAccess()
        permissions = FreefallPermissions.current()
    }

    func openInputMonitoringSettings() {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent") {
            NSWorkspace.shared.open(url)
        }
    }

    // MARK: - Brain mode actions

    func switchToLocalPrivate() {
        cloudProblem = nil
        lastError = nil
        brainMode = .local
        Task { await refreshLocalModels() }
    }

    // MARK: - Lifecycle

    func toggleVoiceSession() async {
        if isActive {
            stopSession()
        } else {
            await startSession(enableVoice: true)
        }
    }

    func submitTextPrompt(_ rawText: String) async {
        let trimmed = rawText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        lastError = nil
        cloudProblem = nil

        appendTimeline(.user, trimmed)

        if isActive, isConnectedToBrain, let session = clientSession {
            didDeliverReplyForCurrentTask = false
            overlayController?.drawing.store.clear(byUser: false)
            phase = .thinking
            statusLine = trimmed
            syncHUD()
            session.sendText(trimmed)
            return
        }

        pendingPrompts.append(trimmed)
        if !isActive {
            await startSession(enableVoice: false)
        }
    }

    func startSession(enableVoice: Bool) async {
        lastError = nil
        cloudProblem = nil
        activeModeNote = nil
        permissions = FreefallPermissions.current()

        guard permissions.canSeeAndAct else {
            phase = .idle
            lastError = String(localized: "Grant Screen Recording and Accessibility so Rapid can see your screen and act.")
            return
        }

        phase = .starting
        statusLine = String(localized: "Connecting brain…")

        let target: FreefallBrainTarget
        do {
            target = try await resolveBrainTarget()
        } catch let cloudError as CloudChatError {
            cloudProblem = cloudError
            phase = .idle
            statusLine = ""
            pendingPrompts.removeAll()
            return
        } catch {
            lastError = error.localizedDescription
            phase = .failed
            statusLine = ""
            pendingPrompts.removeAll()
            return
        }

        let endpoint: FreefallBrainManager.Endpoint
        do {
            endpoint = try await brainManager.ensureRunning(for: target)
        } catch {
            lastError = error.localizedDescription
            phase = .failed
            statusLine = ""
            pendingPrompts.removeAll()
            return
        }

        let effectiveMode: InputMode
        if controlMode == .drive && !permissions.inputMonitoring {
            effectiveMode = .background
            activeModeNote = String(localized: "Running in Background mode — grant Input Monitoring in System Settings for full Drive cursor & mouse takeover.")
        } else {
            effectiveMode = controlMode.freefallMode
        }

        var config = SessionConfig()
        config.brainURL = endpoint.url
        config.ownerToken = endpoint.ownerToken
        config.mode = effectiveMode
        config.driveConsent = (effectiveMode == .drive)
        config.confirmations = confirmationsEnabled
        config.captureMode = .screen
        config.capture.maxEdge = Self.preferredCaptureMaxEdge(for: brainMode)
        config.capture.jpegQuality = 0.72
        config.captureEnabled = true
        config.sendsMicrophone = false  // Rapid's native TinyASR owns voice capture
        config.speakLive = false
        config.inputTap = (effectiveMode == .drive)
        config.flyToTargets = true

        let overlay = OverlayController()
        overlay.show()
        self.overlayController = overlay
        observeConfirmations(overlay.model)

        let session = ClientSession(config: config, overlay: overlay)
        wireFreefallCallbacks(session)
        self.clientSession = session
        self.isConnectedToBrain = false

        stepMainWindowAside()
        showHUD()
        session.start()

        if enableVoice {
            _ = await voice.start()
            syncHUD()
        }
    }

    func togglePause() {
        guard let session = clientSession else { return }
        if phase == .paused {
            session.resumeInput()
            phase = .listening
            statusLine = String(localized: "Listening — speak or type your next instruction")
        } else {
            voice.stopSpeaking()
            session.userStop()
            phase = .paused
            statusLine = String(localized: "Paused")
        }
        syncHUD()
    }

    func toggleMute() {
        voice.toggleMute()
        syncHUD()
    }

    func showMainWindow() {
        restoreMainWindow()
    }

    func stopSession() {
        pendingPrompts.removeAll()
        isConnectedToBrain = false
        pendingConfirmationDetail = nil
        confirmCancellable?.cancel()
        confirmCancellable = nil
        voice.stop()
        clientSession?.close()
        clientSession = nil
        overlayController?.hide()
        overlayController = nil
        hud.hide()
        restoreMainWindow()
        phase = .idle
        statusLine = ""
        activeAppSummary = ""
    }

    func shutdownForTermination() {
        stopSession()
        brainManager.stopSync()
    }

    func clearTimeline() {
        timeline.removeAll()
    }

    // MARK: - Brain resolution (Cloud 1.3 vs Local MLX)

    private func resolveBrainTarget() async throws -> FreefallBrainTarget {
        if ProcessInfo.processInfo.environment["RAPID_FREEFALL_DEMO_MODE"] == "1" {
            return .demo
        }

        switch brainMode {
        case .cloud:
            guard let cloudAccount, !cloudAccount.isOff else {
                throw CloudChatError.turnedOff
            }
            guard cloudAccount.account != nil else {
                throw CloudChatError.signIn
            }
            do {
                let cred = try await cloudAccount.inferenceCredential(renewing: false)
                return .rapidCloud(
                    modelID: activeCloudModel.id,
                    baseURL: cred.baseURL,
                    apiKey: cred.apiKey,
                    reasoningEffort: activeCloudModel.requestDefaults.reasoningEffort
                )
            } catch let err as CloudAccountError {
                throw CloudChatError(err)
            }

        case .local:
            guard let alias = resolvedLocalAlias, !alias.isEmpty else {
                throw FreefallBrainError.failedToStart(
                    String(localized: "Download or load a local model first, or switch to Rapid Cloud.")
                )
            }
            try await ensureLocalModelLoaded(alias: alias)
            let port = server.activePort
            let bearer = server.activeBearer ?? ""
            let repo = localModels.first(where: { $0.alias == alias })?.hfRepo
            let space = FreefallBrainTarget.inferredCoordinateSpace(alias: alias, hfRepo: repo)
            return .localMLX(modelAlias: alias, port: port, bearer: bearer, coordinateSpace: space)
        }
    }

    private func ensureLocalModelLoaded(alias: String) async throws {
        let alreadyReady: Bool
        if case .ready(let current) = server.state, current == alias {
            alreadyReady = true
        } else {
            alreadyReady = false
        }

        if !alreadyReady {
            let entry = localModels.first(where: { $0.alias == alias })
            statusLine = String(localized: "Loading \(alias) on this Mac…")
            let loaded = await server.ensureServing(
                alias: alias,
                hfPath: entry?.hfRepo,
                estimatedMemoryGB: nil,
                replacementGroup: .assistant
            )
            let isReadyNow: Bool = if case .ready(let current) = server.state, current == alias {
                true
            } else {
                false
            }
            if !(loaded || server.isModelResident(alias) || isReadyNow) {
                if let failure = server.residentLoadFailure(for: alias)?.message, !failure.isEmpty {
                    throw FreefallBrainError.failedToStart(failure)
                }
                switch server.state {
                case .crashed(_, let msg):
                    throw FreefallBrainError.failedToStart(msg)
                case .missing:
                    throw FreefallBrainError.runtimeMissing
                default:
                    throw FreefallBrainError.failedToStart(
                        String(localized: "Could not load \(alias) on this Mac. Check the Models tab or switch to Rapid Cloud.")
                    )
                }
            }
        }

        // Guard against text-only server lanes (for example MTP speculative
        // decoding defaults like qwen3.6-35b-4bit which drop the vision tower)
        // once the live server profile has reported its actual serving lane.
        if let profile = server.activeModelProfile,
           ModelReference.matches(profile.id, alias),
           !server.supportsImageInput(
               forAlias: alias,
               catalogSupportsImageInput: isSelectedLocalVisionCapable
           ) {
            throw FreefallBrainError.failedToStart(
                String(localized: "\(alias) is currently running without vision (text-only / MTP mode). Pick a vision-ready local model such as gemma-4-26b-4bit, qwen3.5-35b-4bit, or qwen3.5-9b-8bit, or disable Speculative Decoding in Model Performance settings.")
            )
        }
    }

    /// Returns a co-loaded neural TTS route when Qwen3-TTS is cached on disk,
    /// the local Rapid server has an active audio lane, and the Mac has >= 18 GB
    /// unified memory so co-loading never pressures memory-constrained Macs.
    func activeNeuralTTSRoute() -> NeuralTTSRoute? {
        guard speakReplies,
              preferNeuralVoice,
              physicalRAMGB >= 18,
              let ttsAlias = cachedNeuralTTSAlias,
              server.voiceCoLoadsOnPrimary else {
            return nil
        }
        return NeuralTTSRoute(
            modelAlias: ttsAlias,
            port: server.activePort,
            bearer: server.activeBearer
        )
    }

    private func restartSessionForSettingsChange() async {
        let wasVoiceActive = voice.isActive
        stopSession()
        await startSession(enableVoice: wasVoiceActive)
    }

    // MARK: - Freefall ClientSession event wiring

    private func wireFreefallCallbacks(_ session: ClientSession) {
        session.events.connected = { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isConnectedToBrain = true
                self.phase = .listening
                self.statusLine = String(localized: "Ready — speak or type what to do")
                self.syncHUD()
                if !self.pendingPrompts.isEmpty {
                    let queued = self.pendingPrompts
                    self.pendingPrompts.removeAll()
                    for prompt in queued {
                        self.didDeliverReplyForCurrentTask = false
                        self.overlayController?.drawing.store.clear(byUser: false)
                        self.phase = .thinking
                        self.statusLine = prompt
                        self.syncHUD()
                        self.clientSession?.sendText(prompt)
                    }
                }
            }
        }

        session.events.disconnected = { [weak self] reason in
            Task { @MainActor [weak self] in
                guard let self, self.isActive else { return }
                self.isConnectedToBrain = false
                if !reason.isEmpty {
                    self.lastError = reason
                    self.appendTimeline(.error, reason)
                }
                self.stopSession()
                if !reason.isEmpty {
                    self.phase = .failed
                }
            }
        }

        session.events.label = { [weak self] update in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let detail = update.detail?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                if !detail.isEmpty, self.overlayController?.model.confirm == nil {
                    self.statusLine = detail
                }
                if self.overlayController?.model.confirm != nil {
                    self.phase = .confirming
                    self.syncHUD()
                    return
                }
                switch update.known {
                case .idle, .listening:
                    self.pendingConfirmationDetail = nil
                    self.phase = .listening
                case .thinking:
                    self.phase = .thinking
                case .working:
                    self.phase = .working
                case .waiting:
                    self.phase = .confirming
                case .paused:
                    self.phase = .paused
                }
                self.syncHUD()
            }
        }

        session.events.commandDone = { [weak self] command, outcome in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let raw = command.line.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !raw.isEmpty else { return }
                let verb = raw.split(separator: " ", maxSplits: 1).first?.lowercased() ?? ""
                if verb == "answer" {
                    let text = Self.extractQuotedPayload(from: raw)
                    if !text.isEmpty {
                        self.didDeliverReplyForCurrentTask = true
                        self.appendTimeline(.reply, text)
                        self.statusLine = text
                        if text != self.lastSpokenText {
                            self.speakIfEnabled(text)
                        }
                        self.syncHUD()
                    }
                    return
                }
                if verb == "done" {
                    let text = Self.extractQuotedPayload(from: raw)
                    if !text.isEmpty, !self.didDeliverReplyForCurrentTask {
                        self.didDeliverReplyForCurrentTask = true
                        self.appendTimeline(.reply, text)
                        self.statusLine = text
                        self.speakIfEnabled(text)
                        self.syncHUD()
                    }
                    return
                }
                if verb == "move" {
                    self.statusLine = String(localized: "Moving pointer")
                    self.syncHUD()
                    return
                }
                if verb == "note" {
                    return
                }
                let label = Self.friendlyActionLabel(for: raw)
                let detail = outcome.ok ? nil : Self.friendlyActionError(outcome.error)
                // Avoid spamming consecutive internal stale_target retries in the timeline.
                if !outcome.ok, outcome.error == "stale_target" {
                    self.statusLine = label
                    self.syncHUD()
                    return
                }
                self.appendTimeline(.action, label, detail: detail)
                self.statusLine = label
                self.syncHUD()
            }
        }

        session.events.say = { [weak self] text in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let clean = text.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !clean.isEmpty else { return }
                self.didDeliverReplyForCurrentTask = true
                self.appendTimeline(.reply, clean)
                self.statusLine = clean
                self.speakIfEnabled(clean)
                self.syncHUD()
            }
        }

        session.events.task = { [weak self] taskUpdate in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if taskUpdate.state == "done" {
                    if !self.didDeliverReplyForCurrentTask,
                       let summary = taskUpdate.notes?.last?.trimmingCharacters(in: .whitespacesAndNewlines),
                       !summary.isEmpty,
                       summary != self.lastSpokenText {
                        self.didDeliverReplyForCurrentTask = true
                        self.appendTimeline(.reply, summary)
                        self.statusLine = summary
                        self.speakIfEnabled(summary)
                    }
                    self.phase = .listening
                    self.syncHUD()
                } else if taskUpdate.state == "stopped" || taskUpdate.state == "interrupted" {
                    self.phase = .paused
                    self.syncHUD()
                }
            }
        }

        session.events.safety = { [weak self] event, finished in
            Task { @MainActor [weak self] in
                guard let self else { return }
                // When the overlay is active, `observeConfirmations` drives
                // confirmation UI/timeline from `BuddyModel.$confirm` directly
                // so we never log duplicate shield rows for one confirmation.
                if self.overlayController != nil {
                    if finished, event.outcome == "block",
                       let reason = event.reason?.trimmingCharacters(in: .whitespacesAndNewlines),
                       !reason.isEmpty {
                        self.appendTimeline(.notice, reason)
                        self.syncHUD()
                    }
                    return
                }
                if finished {
                    self.pendingConfirmationDetail = nil
                    if self.phase == .confirming {
                        self.phase = .working
                    }
                    if event.outcome == "confirm" || event.outcome == "ask" {
                        let reason = (event.reason ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                        let message = reason.isEmpty ? String(localized: "Sensitive action requires confirmation") : reason
                        self.pendingConfirmationDetail = message
                        self.phase = .confirming
                        self.statusLine = message
                        self.appendTimeline(.confirmation, message)
                    }
                } else if let reason = event.reason?.trimmingCharacters(in: .whitespacesAndNewlines), !reason.isEmpty {
                    self.statusLine = reason
                }
                self.syncHUD()
            }
        }

        session.events.error = { [weak self] event in
            Task { @MainActor [weak self] in
                guard let self else { return }
                let raw = event.message.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !raw.isEmpty else { return }
                let formatted = Self.friendlySessionError(raw)
                if formatted.isNoticeOnly {
                    self.appendTimeline(.notice, formatted.message)
                } else {
                    self.lastError = formatted.message
                    self.appendTimeline(.error, formatted.message)
                }
                self.statusLine = self.isActive
                    ? String(localized: "Ready for your next instruction")
                    : formatted.message
                self.syncHUD()
            }
        }
    }

    private func observeConfirmations(_ model: BuddyModel) {
        confirmCancellable?.cancel()
        confirmCancellable = model.$confirm
            .receive(on: DispatchQueue.main)
            .sink { [weak self] confirm in
                guard let self, self.isActive else { return }
                if let confirm {
                    let message = Self.friendlyConfirmationSummary(confirm.summary)
                    if self.pendingConfirmationDetail != message {
                        self.appendTimeline(.confirmation, message)
                        self.playCue("Pop", volume: 0.28)
                    }
                    self.pendingConfirmationDetail = message
                    self.phase = .confirming
                    self.statusLine = message
                    self.syncHUD()
                } else if self.pendingConfirmationDetail != nil {
                    self.pendingConfirmationDetail = nil
                    if self.phase == .confirming {
                        self.phase = (self.overlayController?.model.state == .working) ? .working : .listening
                    }
                    self.syncHUD()
                }
            }
    }

    // MARK: - Native Skydive Voice Barge-In wiring

    private func wireVoiceCallbacks() {
        voice.onSpeechOnsetBargeIn = { [weak self] in
            guard let self else { return }
            self.voice.stopSpeaking()
            if self.phase == .thinking || self.phase == .working {
                self.clientSession?.userStop()
                self.phase = .listening
                self.statusLine = String(localized: "Interrupted — listening…")
            }
            self.syncHUD()
        }

        voice.onFastCommand = { [weak self] command in
            guard let self else { return }
            self.voice.stopSpeaking()
            switch command {
            case .pause:
                self.clientSession?.userStop()
                self.phase = .paused
                self.statusLine = String(localized: "Paused by voice")
            case .interrupt:
                self.clientSession?.userStop()
                self.phase = .listening
                self.statusLine = String(localized: "Waiting for your instruction…")
            }
            self.syncHUD()
        }

        voice.onPartialTranscriptChanged = { [weak self] in
            self?.syncHUD()
        }

        voice.onFinalUtterance = { [weak self] transcript in
            guard let self else { return }
            let trimmed = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return }
            self.playCue("Tink", volume: 0.20)
            Task { @MainActor in
                await self.submitTextPrompt(trimmed)
            }
        }
    }

    private func playCue(_ soundName: String, volume: Float) {
        guard speakReplies else { return }
        guard let sound = NSSound(named: NSSound.Name(soundName)) else { return }
        sound.volume = volume
        sound.play()
    }

    private func speakIfEnabled(_ text: String) {
        guard speakReplies else { return }
        lastSpokenText = text
        voice.speakAssistant(text)
    }

    // MARK: - HUD & Main Window management

    private func showHUD() {
        hud.show(
            state: currentHUDState(),
            actions: LiveCUAHUD.Actions(
                onTogglePause: { [weak self] in self?.togglePause() },
                onToggleMute: { [weak self] in self?.toggleMute() },
                onShowWindow: { [weak self] in self?.showMainWindow() },
                onStop: { [weak self] in self?.stopSession() }
            )
        )
    }

    private func syncHUD() {
        guard isActive else { return }
        hud.update(currentHUDState())
    }

    private func currentHUDState() -> LiveCUAHUD.State {
        let hudPhase: LiveCUAHUD.Phase
        switch phase {
        case .idle: hudPhase = .stopped
        case .starting, .thinking: hudPhase = .thinking
        case .listening: hudPhase = .ready
        case .working: hudPhase = .working
        case .confirming: hudPhase = .confirming
        case .paused: hudPhase = .paused
        case .failed: hudPhase = .failed
        }
        return LiveCUAHUD.State(
            phase: hudPhase,
            targetSummary: activeBrainDisplayName,
            statusLine: statusLine,
            partialTranscript: voice.partialTranscript,
            voicePhase: voice.phase,
            voiceLevel: voice.level,
            isMuted: voice.isMuted,
            isAssistantSpeaking: voice.isAssistantSpeaking,
            pauseReason: pendingConfirmationDetail
        )
    }

    private func stepMainWindowAside() {
        guard let app = NSApp else { return }
        let mainWindows = app.windows.filter { !($0 is NSPanel) && $0.isVisible }
        guard !mainWindows.isEmpty else { return }
        for window in mainWindows {
            window.orderOut(nil)
        }
        didHideMainWindow = true
    }

    private func restoreMainWindow() {
        guard didHideMainWindow else { return }
        didHideMainWindow = false
        NSApp?.activate(ignoringOtherApps: true)
        AppDelegate.openMainWindow?()
        if let app = NSApp {
            for window in app.windows where !(window is NSPanel) {
                window.makeKeyAndOrderFront(nil)
            }
        }
    }

    private func appendTimeline(_ kind: FreefallTimelineItem.Kind, _ text: String, detail: String? = nil) {
        timeline.append(FreefallTimelineItem(kind: kind, text: text, detail: detail))
        if timeline.count > 120 {
            timeline.removeFirst(timeline.count - 120)
        }
    }

    /// Translates low-level Freefall command wire lines (e.g. `open "Calculator"`,
    /// `click 412 520`, `drag ...`) into concise Skydive timeline entries.
    static func friendlyActionLabel(for rawLine: String) -> String {
        let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        let parts = trimmed.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: true)
        guard let verbSub = parts.first else { return trimmed }
        let verb = verbSub.lowercased()
        let rest = parts.count > 1 ? String(parts[1]).trimmingCharacters(in: .whitespacesAndNewlines) : ""
        let unquoted = rest.trimmingCharacters(in: CharacterSet(charactersIn: "\""))

        switch verb {
        case "open":
            return unquoted.isEmpty ? String(localized: "Open app") : String(localized: "Open \(unquoted)")
        case "click", "double", "right", "press":
            if verb == "double" { return String(localized: "Double-click on screen") }
            if verb == "right" { return String(localized: "Right-click on screen") }
            return String(localized: "Click on screen")
        case "drag":
            return String(localized: "Drag on screen")
        case "scroll":
            let dir = rest.split(separator: " ").first?.lowercased() ?? ""
            if dir == "up" { return String(localized: "Scroll up") }
            if dir == "down" { return String(localized: "Scroll down") }
            return String(localized: "Scroll page")
        case "type":
            if let qStart = rest.firstIndex(of: "\""), let qEnd = rest.lastIndex(of: "\""), qEnd > qStart {
                let typed = String(rest[rest.index(after: qStart)..<qEnd])
                let preview = typed.count > 32 ? "\(typed.prefix(32))…" : typed
                return String(localized: "Type “\(preview)”")
            }
            return String(localized: "Type text")
        case "key", "hotkey":
            return rest.isEmpty ? String(localized: "Press key") : String(localized: "Press \(rest)")
        case "focus":
            return String(localized: "Focus control")
        case "wait":
            return String(localized: "Wait for screen")
        case "box", "circle", "ellipse", "arrow", "highlight", "label", "point":
            return String(localized: "Highlight on screen")
        default:
            return trimmed
        }
    }

    static func extractQuotedPayload(from rawLine: String) -> String {
        guard let qStart = rawLine.firstIndex(of: "\""),
              let qEnd = rawLine.lastIndex(of: "\""),
              qEnd > qStart else {
            return ""
        }
        return String(rawLine[rawLine.index(after: qStart)..<qEnd])
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func friendlyActionError(_ rawError: String?) -> String? {
        guard let raw = rawError?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
            return String(localized: "Action did not complete")
        }
        if raw.hasPrefix("input_not_focused:") {
            return String(localized: "Target is not a text field — retrying visually")
        }
        return raw.count > 120 ? "\(raw.prefix(120))…" : raw
    }

    static func friendlySessionError(_ rawMessage: String) -> (message: String, isNoticeOnly: Bool) {
        let lower = rawMessage.lowercased()
        if lower.contains("needed your confirmation") && lower.contains("not confirmed") {
            return (
                String(localized: "Paused — sensitive action was not confirmed, so nothing was sent."),
                true
            )
        }
        if lower.contains("stopped after") && lower.contains("turns without finishing") {
            return (
                String(localized: "Paused after reaching the step limit — try a more specific instruction."),
                true
            )
        }
        if lower.contains("unresolved_outcome") {
            return (
                String(localized: "Paused while waiting for the screen to finish updating — try again."),
                true
            )
        }
        let cleaned = rawMessage.hasPrefix("Task stopped: ")
            ? String(rawMessage.dropFirst("Task stopped: ".count))
            : rawMessage
        return (cleaned.count > 160 ? "\(cleaned.prefix(160))…" : cleaned, false)
    }

    /// Formats Freefall's raw confirmation summaries (e.g.
    /// `press #39 (button "Pay $99.00 Now") (always asks: payment: button "Pay $99.00 Now")`)
    /// into clean user-facing confirmation lines.
    static func friendlyConfirmationSummary(_ rawSummary: String) -> String {
        let trimmed = rawSummary.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return String(localized: "Sensitive action requires confirmation")
        }
        if let range = trimmed.range(of: "(always asks:", options: .caseInsensitive) {
            var reason = String(trimmed[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            if reason.hasSuffix(")") {
                reason.removeLast()
            }
            reason = reason.trimmingCharacters(in: .whitespacesAndNewlines)
            if !reason.isEmpty {
                let capitalized = reason.prefix(1).uppercased() + reason.dropFirst()
                return String(localized: "Confirm required: \(capitalized)")
            }
        }
        return trimmed
    }
}
