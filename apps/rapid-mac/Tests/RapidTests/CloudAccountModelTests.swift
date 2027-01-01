import Foundation
import Testing
@testable import Rapid

@Suite("Cloud account state")
@MainActor
struct CloudAccountModelTests {
    /// Answers from a script; the last answer repeats.
    final class Service: CloudAccountServing, @unchecked Sendable {
        private let lock = NSLock()
        private var accounts: [Result<CloudAccount, CloudAccountError>]
        private var credentials: [Result<CloudCredential, CloudAccountError>]
        private var calls: [String] = []
        var log: [String] { lock.withLock { calls } }

        init(
            _ accounts: [Result<CloudAccount, CloudAccountError>],
            credentials: [Result<CloudCredential, CloudAccountError>] = [.failure(.offline)]
        ) {
            self.accounts = accounts
            self.credentials = credentials
        }

        func account() async throws -> CloudAccount {
            try lock.withLock {
                calls.append("me")
                return accounts.count > 1 ? accounts.removeFirst() : accounts[0]
            }.get()
        }

        func credential() async throws -> CloudCredential {
            try lock.withLock {
                calls.append("credential")
                return credentials.count > 1 ? credentials.removeFirst() : credentials[0]
            }.get()
        }

        func disconnect() async throws { lock.withLock { calls.append("disconnect") } }
    }

    @MainActor
    final class Browser { var pages: [URL] = [] }

    actor Clock {
        private(set) var waits: [TimeInterval] = []
        func add(_ wait: TimeInterval) { waits.append(wait) }
    }

    static func account(
        credit: String = "0.050000", trialReason: String = "null", hasPaid: Bool = false
    ) throws -> CloudAccount {
        try JSONDecoder().decode(CloudAccount.self, from: Data("""
        {"email":"a@example.com","device":{"id":"d","name":"Mac"},
         "credit":{"available_usd":"\(credit)","has_paid":\(hasPaid),"trial_withheld_reason":\(trialReason)},
         "models":[{"id":"gpt-6-luna","default":true,
           "request_defaults":{"reasoning_effort":"none","max_tokens":4096}}],
         "links":{"top_up":"https://quicksilverpro.io/t","manage":"https://quicksilverpro.io/m"}}
        """.utf8))
    }

    static func key(_ value: String) -> CloudCredential {
        CloudCredential(apiKey: value, baseURL: URL(string: "https://api.example/v1")!)
    }

    private let store = CloudDeviceKeyStore(keychain: InMemoryKeychain())
    private let browser = Browser()
    private let clock = Clock()

    private func model(_ service: Service) -> CloudAccountModel {
        CloudAccountModel(
            store: store, deviceName: { "Mac" }, makeClient: { _ in service },
            openPage: { [browser] in browser.pages.append($0) },
            pause: { [clock] in
                await clock.add($0)
                await Task.yield()
            }
        )
    }

    private func settle(_ model: CloudAccountModel) async {
        for _ in 0..<10_000 where model.state == .waiting { await Task.yield() }
    }

    @Test("A Mac that never signed in makes no key and no request")
    func untouched() async throws {
        let service = Service([.failure(.notConnected)])
        let model = model(service)
        await model.refresh()
        #expect(model.state == .signedOut)
        #expect(model.problem == nil)
        #expect(service.log.isEmpty)
        #expect(try store.existing() == nil)
        await #expect(throws: CloudAccountError.notConnected) { try await model.inferenceCredential() }
        #expect(service.log.isEmpty)
    }

    @Test("Signing in opens the browser once and waits until the Mac is connected")
    func signIn() async throws {
        let account = try Self.account()
        let service = Service([
            .failure(.notConnected), .failure(.offline), .failure(.tryAgain(after: 9)), .success(account),
        ])
        let model = model(service)
        model.signIn(signUp: true)
        #expect(model.state == .waiting)
        await settle(model)
        #expect(model.account == account)
        #expect(model.problem == nil)
        #expect(browser.pages.count == 1)
        #expect(browser.pages.first?.query()?.hasSuffix("&signup=true") == true)
        #expect(await clock.waits == [3, 3, 9])
    }

    @Test("Waiting stops after ten minutes, or at once when it cannot help", arguments: [
        (CloudAccountError.notConnected, 200), (.notAvailableYet, 1), (.accountUnavailable(message: "x"), 1),
        (.clockIsOff, 1), (.unexpected(code: "invalid_signature"), 1), (.revoked, 1),
    ])
    func givesUp(error: CloudAccountError, calls: Int) async {
        let service = Service([.failure(error)])
        let model = model(service)
        model.signIn()
        await settle(model)
        #expect(model.state == .signedOut)
        #expect(model.problem == error)
        #expect(service.log.count == calls)
    }

    @Test("Cancelling a sign-in stops asking")
    func cancel() async {
        let service = Service([.failure(.notConnected)])
        let model = model(service)
        model.signIn()
        model.cancelSignIn()
        for _ in 0..<50 { await Task.yield() }
        #expect(model.state == .signedOut)
        #expect(service.log.count <= 1)
    }

    @Test("Being offline does not sign anyone out; losing the connection does")
    func losingAccess() async throws {
        let service = Service([
            .success(try Self.account()), .failure(.offline), .failure(.notConnected),
        ])
        _ = try store.existingOrNew()
        let model = model(service)
        await model.refresh()
        await model.refresh()
        #expect(model.account != nil)
        #expect(model.problem == .offline)
        await model.refresh()
        #expect(model.state == .signedOut)
        #expect(try store.existing() != nil)
    }

    @Test("A revoked key is dropped, so the next sign-in uses a new one")
    func revoked() async throws {
        let old = try store.existingOrNew().publicKey
        let model = model(Service([.failure(.revoked)]))
        await model.refresh()
        #expect(model.state == .signedOut)
        #expect(model.problem == .revoked)
        #expect(try store.existing() == nil)
        model.signIn()
        #expect(try store.existing()?.publicKey != old)
        model.cancelSignIn()
    }

    @Test("Signing out forgets the key on this Mac")
    func signOut() async throws {
        _ = try store.existingOrNew()
        let service = Service([.success(try Self.account())], credentials: [.success(Self.key("one"))])
        let model = model(service)
        await model.refresh()
        _ = try await model.inferenceCredential()
        await model.signOut()
        #expect(model.state == .signedOut)
        #expect(service.log == ["me", "credential", "disconnect"])
        #expect(try store.existing() == nil)
        await #expect(throws: CloudAccountError.notConnected) { try await model.inferenceCredential() }
    }

    @Test("The inference key is fetched once and again only when refused")
    func credential() async throws {
        _ = try store.existingOrNew()
        let service = Service(
            [.success(try Self.account())],
            credentials: [.success(Self.key("one")), .success(Self.key("two")), .failure(.revoked)]
        )
        let model = model(service)
        #expect(try await model.inferenceCredential().apiKey == "one")
        #expect(try await model.inferenceCredential().apiKey == "one")
        #expect(try await model.inferenceCredential(renewing: true).apiKey == "two")
        await #expect(throws: CloudAccountError.revoked) { try await model.inferenceCredential(renewing: true) }
        #expect(model.problem == .revoked)
        #expect(try store.existing() == nil)
    }

    @Test("A conversation sent under one account never gets the next account's key")
    func identityChange() async throws {
        _ = try store.existingOrNew()
        let model = model(Service([.success(try Self.account())], credentials: [.success(Self.key("one"))]))
        let sentUnder = model.identity
        #expect(try await model.inferenceCredential(for: sentUnder).apiKey == "one")
        await model.signOut()
        _ = try store.existingOrNew() // someone else signs in
        await #expect(throws: CloudAccountError.notConnected) {
            try await model.inferenceCredential(renewing: true, for: sentUnder)
        }
        #expect(try await model.inferenceCredential(for: model.identity).apiKey == "one")
    }

    @Test("The account says why there is no trial credit")
    func trialReason() throws {
        #expect(try Self.account().credit.trialWithheldReason == nil)
        #expect(try Self.account(trialReason: #""ip_limit""#).credit.trialWithheldReason == "ip_limit")
    }
}
