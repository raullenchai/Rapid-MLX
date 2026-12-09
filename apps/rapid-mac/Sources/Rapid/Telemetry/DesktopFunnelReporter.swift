import Darwin
import Foundation

/// Sends identifier-free, aggregate milestones for the Desktop first-run
/// funnel. The wire body is deliberately limited to app version + a closed
/// milestone enum, with an optional closed failure cause, reply-time bucket,
/// and download source;
/// no telemetry identity is read or created.
actor DesktopFunnelReporter {
    struct FlowToken: Hashable, Sendable {
        let id: UUID
    }

    enum Milestone: String, CaseIterable, Sendable {
        case onboardingShown = "onboarding_shown"
        case modelDownloadStarted = "model_download_started"
        case modelDownloadCompleted = "model_download_completed"
        case modelDownloadFailed = "model_download_failed"
        case engineReady = "engine_ready"
        case engineStartFailed = "engine_start_failed"
        case firstChatReply = "first_chat_reply"
        case setupResumed = "setup_resumed"
        case modelChoiceShown = "model_choice_shown"
        case catalogLoadFailed = "catalog_load_failed"
        case downloadReviewShown = "download_review_shown"
        case onboardingSkipped = "onboarding_skipped"
        case intentChat = "intent_chat"
        case intentAgents = "intent_agents"
    }

    nonisolated enum DownloadFailureCause: String, CaseIterable, Sendable, Equatable {
        case network, diskFull = "disk_full", sourceUnavailable = "source_unavailable"
        case notFound = "not_found", integrity, other
    }

    nonisolated enum DownloadSourceTag: String, CaseIterable, Sendable, Equatable {
        case huggingface, mirror

        init(_ source: DownloadManager.DownloadSource) {
            switch source {
            case .mirror: self = .mirror
            case .huggingFace: self = .huggingface
            }
        }
    }

    nonisolated enum EngineStartFailureCause: String, CaseIterable, Sendable, Equatable {
        case outOfMemory = "out_of_memory", modelLoadFailed = "model_load_failed"
        case engineNotRunning = "engine_not_running", other
    }

    nonisolated enum FailureDetail: Sendable, Equatable {
        case download(DownloadFailureCause, source: DownloadSourceTag?)
        case engine(EngineStartFailureCause)
    }

    nonisolated enum FirstReplyBucket: String, CaseIterable, Sendable {
        case lt3m = "lt_3m", threeToTenMinutes = "3_10m"
        case tenToSixtyMinutes = "10_60m", oneToTwentyFourHours = "1_24h"
        case gt24h = "gt_24h"
    }

    typealias MarkerDate = @Sendable (URL) -> Date?
    typealias Now = @Sendable () -> Date
    typealias Enabled = @Sendable () -> Bool
    typealias Send = @Sendable (URLRequest) async -> Void
    typealias ClaimMarker = @Sendable (URL) -> Bool

    static let shared = DesktopFunnelReporter()
    nonisolated static let endpoint = URL(string: "https://rapidmlx.com/api/desktop-funnel")!
    nonisolated static let productionBundleIdentifier = "com.rapidmlx.rapid"
    nonisolated static let releaseBuildInfoKey = "RapidDesktopFunnelReleaseBuild"
    nonisolated static let maxBodyBytes = 256
    nonisolated static let cohortMarkerName = "desktop_funnel_cohort"

    private static let session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpCookieAcceptPolicy = .never
        configuration.httpShouldSetCookies = false
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.timeoutIntervalForRequest = 3
        configuration.timeoutIntervalForResource = 3
        return URLSession(
            configuration: configuration,
            delegate: NoRedirectDelegate(),
            delegateQueue: nil
        )
    }()

    private let isEnabled: Enabled
    private let send: Send
    private let markerDirectory: URL
    private let version: String
    private let markerDate: MarkerDate
    private let now: Now
    private let claimMarkerOverride: ClaimMarker?
    private nonisolated static let processState = DesktopFunnelProcessState()
    private nonisolated static let engineAttemptGate = DesktopFunnelEngineAttemptGate()

    init(
        isEnabled: @escaping Enabled = { DesktopFunnelReporter.productionEnabled() },
        send: @escaping Send = DesktopFunnelReporter.sendRequest,
        markerDirectory: URL = TelemetryIdentity.sharedTelemetryDirectory(),
        version: String = TelemetryClient.currentVersion(),
        claimMarker: ClaimMarker? = nil,
        markerDate: @escaping MarkerDate = DesktopFunnelReporter.enrollmentDate,
        now: @escaping Now = { Date() }
    ) {
        self.isEnabled = isEnabled
        self.send = send
        self.markerDirectory = markerDirectory
        self.version = version
        self.markerDate = markerDate
        self.now = now
        self.claimMarkerOverride = claimMarker
    }

    /// The UI-facing entry point. Creating the task is immediate; eligibility,
    /// disk access, JSON encoding, and networking all happen away from the main
    /// actor and can never delay a view or lifecycle transition.
    nonisolated static func enqueue(
        _ milestone: Milestone,
        detail: FailureDetail? = nil,
        flowToken: FlowToken? = nil
    ) {
        Task.detached(priority: .utility) {
            await shared.report(milestone, detail: detail, flowToken: flowToken)
        }
    }

    /// The Settings switch calls this synchronously before it schedules the
    /// shared consent-file write. Once a user has declined in this process we
    /// stay fail-closed until relaunch, even if persistence fails or they flip
    /// the control back while an earlier write is still queued.
    nonisolated static func latchProcessOptOut() {
        processState.latchOptOut()
    }

    nonisolated static func resetProcessStateForTesting() {
        processState.reset()
    }

    /// Enrols one genuine first-run flow in this process. A remounted view can
    /// recover the same token. Later processes must use the separate resume
    /// path, whose caller also checks unfinished setup and reset exclusion.
    nonisolated static func beginFirstRunFlow(
        isFirstRun: Bool,
        markerDirectory directory: URL = TelemetryIdentity.sharedTelemetryDirectory()
    ) -> FlowToken? {
        guard isFirstRun else { return nil }
        let cohort = directory.appendingPathComponent(cohortMarkerName, isDirectory: false)
        return processState.enrollFlow(cohortPath: cohort.path) {
            claimMarker(at: cohort, in: directory)
        }
    }

    /// Restores a process capability only for an already enrolled install.
    /// This path never creates or rewrites the cohort marker.
    nonisolated static func resumeFirstRunFlow(
        isSetupUnfinished: Bool,
        markerDirectory: URL = TelemetryIdentity.sharedTelemetryDirectory()
    ) -> FlowToken? {
        guard isSetupUnfinished else { return nil }
        let cohort = markerDirectory.appendingPathComponent(cohortMarkerName, isDirectory: false)
        return processState.enrollFlow(cohortPath: cohort.path) {
            FileManager.default.fileExists(atPath: cohort.path)
        }
    }

    /// Arms exactly the first engine start initiated by the active first-run
    /// flow. Re-onboarding has no flow token and therefore cannot arm it.
    @discardableResult
    nonisolated static func armOnboardingEngineAttempt(
        alias: String,
        flowToken: FlowToken?
    ) -> UUID? {
        guard let flowToken, processState.contains(flowToken) else { return nil }
        return engineAttemptGate.arm(alias: alias, flowToken: flowToken)
    }

    nonisolated static func disarmOnboardingEngineAttempt(_ token: UUID) {
        engineAttemptGate.disarm(token: token)
    }

    nonisolated static func retainOnboardingEngineAttempt(_ token: UUID) {
        engineAttemptGate.retain(token: token)
    }

    nonisolated static func releaseOnboardingEngineAttempt(_ token: UUID) {
        engineAttemptGate.release(token: token)
    }

    /// ServerManager routes every lifecycle terminal through this seam. Only a
    /// terminal matching the currently armed onboarding start is consumed and
    /// emitted; later manual starts, restarts, and model switches are inert.
    nonisolated static func enqueueEngineOutcomeIfArmed(
        _ milestone: Milestone,
        alias: String,
        engineCause: EngineStartFailureCause? = nil
    ) {
        guard let flowToken = engineAttemptGate.consume(
            milestone: milestone,
            alias: alias
        ) else { return }
        enqueue(milestone, detail: milestone == .engineStartFailed ? engineCause.map { .engine($0) } : nil, flowToken: flowToken)
    }

    /// Enrols only a genuinely new install. The empty cohort marker is local
    /// state, written before and independently of consent or network delivery,
    /// so later milestones cannot accidentally include upgrading installs.
    nonisolated static func enqueueOnboardingShown(flowToken: FlowToken) {
        Task.detached(priority: .utility) {
            await shared.report(.onboardingShown, flowToken: flowToken)
        }
    }

    func beginFirstRunFlow(isFirstRun: Bool) -> FlowToken? {
        guard isFirstRun else { return nil }
        let cohort = cohortMarkerURL
        return Self.processState.enrollFlow(cohortPath: cohort.path) {
            claimMarker(at: cohort)
        }
    }

    func report(_ milestone: Milestone, detail: FailureDetail? = nil, flowToken: FlowToken? = nil) async {
        guard FileManager.default.fileExists(atPath: cohortMarkerURL.path) else { return }
        if milestone != .firstChatReply {
            guard let flowToken,
                  Self.processState.matches(
                      flowToken,
                      cohortPath: cohortMarkerURL.path
                  ) else { return }
        }
        let marker = markerURL(for: milestone)
        guard !FileManager.default.fileExists(atPath: marker.path) else { return }
        // The first eligible occurrence is the measurement boundary, even
        // when a privacy or environment gate blocks transport at that moment.
        // Claim before evaluating those gates so a later opt-in cannot turn a
        // later occurrence into a misleading "first" milestone.
        guard claimMarker(at: marker) else { return }
        let bucket = milestone == .firstChatReply
            ? Self.firstReplyBucket(enrolledAt: markerDate(cohortMarkerURL), now: now())
            : nil
        guard let request = Self.request(
            version: version, milestone: milestone, detail: detail, firstReplyBucket: bucket
        ) else { return }
        // Read the synchronous latch last: evaluating the other gates may race
        // with (or itself observe) a Settings opt-out, which must still stop
        // transport after the milestone has been consumed.
        guard isEnabled(), Self.processState.allowsSending else { return }
        await send(request)
    }

    nonisolated static func request(
        version: String,
        milestone: Milestone,
        detail: FailureDetail? = nil,
        firstReplyBucket: FirstReplyBucket? = nil
    ) -> URLRequest? {
        struct Payload: Encodable {
            let v: String
            let m: String
            let k: String?
            let s: String?
        }

        let cause: String?
        let source: String?
        switch milestone {
        case .modelDownloadFailed:
            if case let .download(value, tag) = detail {
                cause = value.rawValue
                source = tag?.rawValue
            } else {
                cause = "other"
                source = nil
            }
        case .engineStartFailed:
            if case let .engine(value) = detail { cause = value.rawValue } else { cause = "other" }
            source = nil
        case .firstChatReply:
            cause = firstReplyBucket?.rawValue
            source = nil
        default:
            cause = nil
            source = nil
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let body = try? encoder.encode(Payload(v: version, m: milestone.rawValue, k: cause, s: source)),
              body.count <= maxBodyBytes else {
            return nil
        }
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.timeoutInterval = 3
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Rapid-Desktop/\(version)", forHTTPHeaderField: "User-Agent")
        request.httpBody = body
        return request
    }

    /// Only this closed bucket leaves the device; the marker's date stays local.
    nonisolated static func firstReplyBucket(enrolledAt: Date?, now: Date) -> FirstReplyBucket? {
        guard let enrolledAt else { return nil }
        let elapsed = now.timeIntervalSince(enrolledAt)
        guard elapsed.isFinite else { return nil }
        switch elapsed {
        case ..<180: return .lt3m
        case ..<600: return .threeToTenMinutes
        case ..<3_600: return .tenToSixtyMinutes
        case ..<86_400: return .oneToTwentyFourHours
        default: return .gt24h
        }
    }

    nonisolated static func enrollmentDate(at marker: URL) -> Date? {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: marker.path) else {
            return nil
        }
        return (attributes[.creationDate] as? Date) ?? (attributes[.modificationDate] as? Date)
    }

    /// Pure gate used by the production resolver and exhaustive unit tests.
    /// `telemetryDeclined == false` includes both undecided and opted-in users.
    nonisolated static func gatesAllowSending(
        telemetryDeclined: Bool,
        updateChecksEnabled: Bool,
        environment: [String: String],
        bundleIdentifier: String?,
        releaseBuild: Bool
    ) -> Bool {
        guard !telemetryDeclined,
              updateChecksEnabled,
              !TelemetryConfig.killSwitchActive(environment: environment),
              !isTestOrHarness(environment: environment),
              bundleIdentifier == productionBundleIdentifier,
              releaseBuild else {
            return false
        }
        return true
    }

    nonisolated static func isTestOrHarness(environment: [String: String]) -> Bool {
        let exactKeys = [
            "XCTestConfigurationFilePath",
            "XCTestBundlePath",
            "XCInjectBundle",
            "XCInjectBundleInto",
        ]
        if exactKeys.contains(where: { !(environment[$0] ?? "").isEmpty }) {
            return true
        }
        let prefixes = ["RAPID_GUI_", "RAPID_DEV_", "RAPID_XCUI_", "RAPID_SIMULATED_"]
        return environment.contains { key, value in
            !value.isEmpty && prefixes.contains(where: key.hasPrefix)
        }
    }

    nonisolated private static func productionEnabled() -> Bool {
        let environment = ProcessInfo.processInfo.environment
        let markerDirectory = TelemetryIdentity.sharedTelemetryDirectory(environment: environment)
        return processState.allowsSending && gatesAllowSending(
            telemetryDeclined: TelemetryConsent.hasExplicitlyDeclined(
                telemetryDirectory: markerDirectory
            ),
            updateChecksEnabled: UpdateChecker.updateChecksEnabled(
                environment: environment
            ),
            environment: environment,
            bundleIdentifier: Bundle.main.bundleIdentifier,
            releaseBuild: Bundle.main.object(
                forInfoDictionaryKey: releaseBuildInfoKey
            ) as? Bool == true
        )
    }

    nonisolated private static func sendRequest(_ request: URLRequest) async {
        do {
            _ = try await session.data(for: request)
        } catch {
            return
        }
    }

    private func markerURL(for milestone: Milestone) -> URL {
        markerDirectory.appendingPathComponent(
            "desktop_funnel_\(milestone.rawValue)",
            isDirectory: false
        )
    }

    private var cohortMarkerURL: URL {
        markerDirectory.appendingPathComponent(Self.cohortMarkerName, isDirectory: false)
    }

    private func claimMarker(at url: URL) -> Bool {
        if let claimMarkerOverride { return claimMarkerOverride(url) }
        return Self.claimMarker(at: url, in: markerDirectory)
    }

    nonisolated private static func claimMarker(at url: URL, in directory: URL) -> Bool {
        do {
            try FileManager.default.createDirectory(
                at: directory,
                withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700]
            )
        } catch {
            return false
        }

        let descriptor = url.path.withCString {
            open($0, O_WRONLY | O_CREAT | O_EXCL, mode_t(0o600))
        }
        guard descriptor >= 0 else { return false }
        close(descriptor)
        return true
    }
}

/// Small lock-protected process state shared by every reporter instance.
final class DesktopFunnelProcessState: @unchecked Sendable {
    private let lock = NSLock()
    private var optedOut = false
    private var flowsByCohortPath: [String: DesktopFunnelReporter.FlowToken] = [:]

    var allowsSending: Bool { lock.withLock { !optedOut } }

    func latchOptOut() {
        lock.withLock { optedOut = true }
    }

    func enrollFlow(
        cohortPath: String,
        claim: () -> Bool
    ) -> DesktopFunnelReporter.FlowToken? {
        lock.withLock {
            if let existing = flowsByCohortPath[cohortPath] { return existing }
            guard claim() else { return nil }
            let token = DesktopFunnelReporter.FlowToken(id: UUID())
            flowsByCohortPath[cohortPath] = token
            return token
        }
    }

    func contains(_ token: DesktopFunnelReporter.FlowToken) -> Bool {
        lock.withLock { flowsByCohortPath.values.contains(token) }
    }

    func matches(_ token: DesktopFunnelReporter.FlowToken, cohortPath: String) -> Bool {
        lock.withLock { flowsByCohortPath[cohortPath] == token }
    }

    func reset() {
        lock.withLock {
            optedOut = false
            flowsByCohortPath.removeAll()
        }
    }
}

/// Causal gate for the one engine lifecycle attributable to onboarding.
final class DesktopFunnelEngineAttemptGate: @unchecked Sendable {
    private struct Attempt {
        let token: UUID
        let alias: String
        let flowToken: DesktopFunnelReporter.FlowToken
        var retained = false
    }

    private let lock = NSLock()
    private var attempt: Attempt?

    @discardableResult
    func arm(alias: String, flowToken: DesktopFunnelReporter.FlowToken) -> UUID {
        let token = UUID()
        lock.withLock {
            attempt = Attempt(
                token: token,
                alias: Self.normalized(alias),
                flowToken: flowToken
            )
        }
        return token
    }

    func disarm(token: UUID) {
        lock.withLock {
            if attempt?.token == token, attempt?.retained == false { attempt = nil }
        }
    }

    func retain(token: UUID) {
        lock.withLock {
            if attempt?.token == token { attempt?.retained = true }
        }
    }

    func release(token: UUID) {
        lock.withLock {
            if attempt?.token == token { attempt = nil }
        }
    }

    func consume(
        milestone: DesktopFunnelReporter.Milestone,
        alias: String
    ) -> DesktopFunnelReporter.FlowToken? {
        guard milestone == .engineReady || milestone == .engineStartFailed else { return nil }
        return lock.withLock {
            guard let current = attempt,
                  current.alias == Self.normalized(alias) else { return nil }
            attempt = nil
            return current.flowToken
        }
    }

    private static func normalized(_ alias: String) -> String {
        alias.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }
}
