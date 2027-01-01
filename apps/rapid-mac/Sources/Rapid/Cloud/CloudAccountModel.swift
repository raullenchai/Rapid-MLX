import AppKit
import Foundation
import Observation

/// The account calls the app makes, so tests can answer them.
protocol CloudAccountServing: Sendable {
    func account() async throws -> CloudAccount
    func credential() async throws -> CloudCredential
    func disconnect() async throws
}

extension CloudAccountClient: CloudAccountServing {}

/// Whether this Mac is connected to a cloud account, and how it gets there.
///
/// Nothing here runs until the person asks for the cloud: a Mac that never
/// started a sign-in has no key, and without a key no request is made.
@MainActor
@Observable
final class CloudAccountModel {
    enum State: Equatable {
        case signedOut
        /// The browser is open and the app is waiting for the connection.
        case waiting
        case signedIn(CloudAccount)
    }

    private(set) var state: State = .signedOut
    /// The last thing that went wrong, until the next successful call.
    private(set) var problem: CloudAccountError?

    /// The person's own switch. Off offers nothing and contacts nobody, but
    /// keeps the sign-in, so turning it back on needs no browser.
    var isOff: Bool {
        didSet {
            defaults.set(isOff, forKey: Self.offKey)
            guard isOff else { return }
            cancelSignIn()
            // A message still waiting for its key must not go out after this.
            identity += 1
            credential = nil
        }
    }
    static let offKey = "Rapid.cloudChatTurnedOff"

    private let defaults: UserDefaults
    private let store: CloudDeviceKeyStore
    private let deviceName: @MainActor () -> String
    private let makeClient: (CloudDeviceKey) -> any CloudAccountServing
    private let openPage: @MainActor (URL) -> Void
    private let pause: @Sendable (TimeInterval) async throws -> Void

    private var client: (publicKey: String, serving: any CloudAccountServing)?
    private var credential: CloudCredential?
    private var polling: Task<Void, Never>?
    /// Raised whenever this Mac's identity changes, so a late answer for the
    /// previous one is dropped and its conversation never reaches the next.
    private(set) var identity = 0

    /// Where credit is added. The service names the page; before the account was
    /// read, or after it could not be, its public one still answers the button.
    static func topUpPage(for account: CloudAccount?) -> URL {
        account?.links.topUp ?? URL(string: "https://quicksilverpro.io/dashboard/#credits?buy=1&from=rapid-mlx-desktop")!
    }

    static let pollInterval: TimeInterval = 3
    static let pollLimit = 200 // ten minutes

    init(
        store: CloudDeviceKeyStore = CloudDeviceKeyStore(),
        deviceName: @escaping @MainActor () -> String = { Host.current().localizedName ?? "Mac" },
        makeClient: @escaping (CloudDeviceKey) -> any CloudAccountServing = { CloudAccountClient(key: $0) },
        openPage: @escaping @MainActor (URL) -> Void = { NSWorkspace.shared.open($0) },
        pause: @escaping @Sendable (TimeInterval) async throws -> Void = {
            try await Task.sleep(for: .seconds($0))
        },
        defaults: UserDefaults = .standard
    ) {
        self.defaults = defaults
        isOff = defaults.bool(forKey: Self.offKey)
        self.store = store
        self.deviceName = deviceName
        self.makeClient = makeClient
        self.openPage = openPage
        self.pause = pause
    }

    var account: CloudAccount? {
        if case .signedIn(let account) = state { return account }
        return nil
    }

    // MARK: - Sign-in

    /// Opens the browser and waits for the person to connect this Mac.
    func signIn(signUp: Bool = false) {
        guard !isOff else { return }
        do {
            let key = try store.existingOrNew()
            problem = nil
            openPage(CloudAccountClient.connectURL(deviceName: deviceName(), key: key, signUp: signUp))
            if account == nil { state = .waiting }
            startPolling()
        } catch {
            note(error)
        }
    }

    func cancelSignIn() {
        polling?.cancel()
        polling = nil
        guard state == .waiting else { return }
        identity += 1
        state = .signedOut
    }

    private func startPolling() {
        polling?.cancel()
        polling = Task { [weak self, pause] in
            for _ in 0..<Self.pollLimit {
                var delay = Self.pollInterval
                guard let self, !Task.isCancelled else { return }
                await self.refresh()
                guard self.state == .waiting, !Task.isCancelled else { return }
                switch self.problem {
                case .tryAgain(let after): delay = max(delay, after)
                case .notAvailableYet, .accountUnavailable, .clockIsOff, .unexpected:
                    // Waiting longer cannot change these answers.
                    self.state = .signedOut
                    return
                case .notConnected, .revoked, .offline, nil: break
                }
                do { try await pause(delay) } catch { return }
            }
            guard let self, !Task.isCancelled, self.state == .waiting else { return }
            self.state = .signedOut
        }
    }

    /// Ask the service who this Mac belongs to. Called at launch, when the
    /// window becomes active again, and while waiting for the browser.
    func refresh() async {
        guard !isOff else { return }
        let started = identity
        do {
            guard let client = try currentClient() else { return }
            let account = try await client.account()
            guard started == identity, !Task.isCancelled else { return }
            problem = nil
            state = .signedIn(account)
        } catch {
            guard started == identity, !(error is CancellationError) else { return }
            note(error)
        }
    }

    /// Forgets this Mac's key even when the service cannot be reached: the
    /// person asked to be signed out here.
    func signOut() async {
        cancelSignIn()
        let client = try? currentClient()
        forget()
        try? await client?.disconnect()
    }

    // MARK: - Inference key

    /// The key for cloud answers. `renewing` asks again after the inference
    /// service refused the one we have. `expected` is the identity the
    /// conversation was sent under: another account must never pay for it.
    func inferenceCredential(
        renewing: Bool = false, for expected: Int? = nil
    ) async throws -> CloudCredential {
        guard !isOff else { throw CloudAccountError.notAvailableYet }
        guard expected == nil || expected == identity else { throw CloudAccountError.notConnected }
        if !renewing, let credential { return credential }
        credential = nil
        let started = identity
        do {
            guard let client = try currentClient() else { throw CloudAccountError.notConnected }
            let fresh = try await client.credential()
            guard started == identity else { throw CloudAccountError.notConnected }
            credential = fresh
            return fresh
        } catch {
            if started == identity, !(error is CancellationError) { note(error) }
            throw error
        }
    }

    // MARK: -

    private func currentClient() throws -> (any CloudAccountServing)? {
        guard let key = try store.existing() else { return nil }
        if let client, client.publicKey == key.publicKey { return client.serving }
        let serving = makeClient(key)
        client = (key.publicKey, serving)
        return serving
    }

    private func note(_ error: any Error) {
        let known = error as? CloudAccountError
        problem = known ?? .unexpected(code: "keychain")
        switch known {
        case .revoked:
            // This key can never be connected again.
            forget()
        case .notConnected:
            credential = nil
            if account != nil { state = .signedOut }
        default:
            // Being offline or rate limited does not sign anyone out.
            break
        }
    }

    private func forget() {
        identity += 1
        polling?.cancel()
        polling = nil
        store.remove()
        client = nil
        credential = nil
        state = .signedOut
    }
}
