import CryptoKit
import Foundation
import Testing
@testable import Rapid

/// The account service's published contract, answered by a local stub.
@Suite("Cloud account client", .serialized)
struct CloudAccountClientTests {
    private struct Vector {
        let path: String, body: String, timestamp: Int, nonce: String, digest: String, signature: String
    }

    /// Shared with the service's own tests. Seed 00..1f, never a real device.
    private static let testKey = CloudDeviceKey(stored: Data(0..<32).base64EncodedString())!
    private static let testPublicKey = "A6EHv_POEL4dcN0Y50vAmWfk1jCbpQ1fHdyGZBJVMbg"
    private static let vectors = [
        Vector(
            path: "/v1/device/me", body: "{}", timestamp: 1_798_740_000, nonce: "AAECAwQFBgcICQoLDA0ODw",
            digest: "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            signature: "ahMqdNWIGiOSTt8NG4Jqzv0w6xqmEbK14E_QUb941xL54dleKCDjjxu6XJdU0uPWUuOckwi01y930bvz4k1oAA"
        ),
        Vector(
            path: "/v1/device/credential", body: "{}", timestamp: 1_798_740_001, nonce: "EBESExQVFhcYGRobHB0eHw",
            digest: "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            signature: "px1Ao0sWPjx72hbdM8nhZJiVJ7z2sArL8F_D4ANyehvGSmnNGBWRcBvp6Wo71aogs2JyHw91A_3nqCgMlrmBBg"
        ),
        Vector(
            path: "/v1/device/disconnect", body: "", timestamp: 1_798_740_002, nonce: "ICEiIyQlJicoKSorLC0uLw",
            digest: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            signature: "9ACUXUmQnB141tZX-HDYTQTHE6NwqZKY8qceAW3M1bZ0L_NT7bWkHluCjOWOVkSJmKzdkA_XV235sSQJiR_1DA"
        ),
    ]

    private static let account = """
    {"connected":true,"email":"a@example.com","device":{"id":"dev_1","name":"Mac"},
     "credit":{"available_usd":"0.050000","trial_granted":true,"trial_withheld_reason":null,"has_paid":false},
     "models":[{"id":"other","display_name":"Other","default":false,"request_defaults":{}},
       {"id":"gpt-6-luna","display_name":"Luna","default":true,
        "request_defaults":{"reasoning_effort":"none","max_tokens":2048,"model":"x","messages":[],"stream":false}}],
     "links":{"top_up":"https://quicksilverpro.io/t?from=rapid-mlx-desktop","manage":"https://quicksilverpro.io/m"}}
    """

    private func client(
        _ replies: [CloudStub.Reply], now: TimeInterval = 1_798_740_000
    ) -> CloudAccountClient {
        CloudStub.start(replies)
        return CloudAccountClient(
            key: Self.testKey,
            session: CloudAccountClient.makeSession(protocolClasses: [CloudStub.self]),
            now: { Date(timeIntervalSince1970: now) }
        )
    }

    private func failure(_ status: Int, _ code: String, extra: String = "") -> CloudStub.Reply {
        .init(status: status, body: #"{"error":{"code":"\#(code)","message":"why"\#(extra)}}"#)
    }

    private static func verifies(_ signature: String, _ text: String) throws -> Bool {
        let key = try Curve25519.Signing.PublicKey(rawRepresentation: decode(testPublicKey))
        return key.isValidSignature(decode(signature), for: Data(text.utf8))
    }

    private static func decode(_ text: String) -> Data {
        let plain = text.replacingOccurrences(of: "-", with: "+").replacingOccurrences(of: "_", with: "/")
        return Data(base64Encoded: plain + String(repeating: "=", count: (4 - plain.count % 4) % 4))!
    }

    // MARK: - Signing

    /// CryptoKit adds randomness to Ed25519 signatures, so ours differ from
    /// the published bytes on every call. Both must verify over the same text.
    @Test("The signed text matches the shared test vectors")
    func vectors() throws {
        #expect(Self.testKey.publicKey == Self.testPublicKey)
        for vector in Self.vectors {
            let text = CloudDeviceKey.signedText(
                method: "POST", path: vector.path, body: Data(vector.body.utf8),
                timestamp: vector.timestamp, nonce: vector.nonce
            )
            #expect(text == """
            qsp-device-v1
            POST
            \(vector.path)
            \(vector.timestamp)
            \(vector.nonce)
            \(vector.digest)
            """)
            #expect(try Self.verifies(vector.signature, text))
            let headers = try Self.testKey.headers(
                method: "POST", path: vector.path, body: Data(vector.body.utf8),
                timestamp: vector.timestamp, nonce: vector.nonce
            )
            #expect(headers["X-QSP-Device-Key"] == Self.testPublicKey)
            #expect(try Self.verifies(#require(headers["X-QSP-Signature"]), text))
        }
    }

    @Test("The request on the wire is the one that was signed")
    func wire() async throws {
        let client = client([.init(status: 200, body: Self.account)])
        _ = try await client.account()
        let sent = try #require(CloudStub.sent.first)
        #expect(sent.url?.absoluteString == "https://pay.quicksilverpro.io/v1/device/me")
        #expect(sent.httpMethod == "POST")
        #expect(CloudStub.bodies == [Data("{}".utf8)])
        let nonce = try #require(sent.value(forHTTPHeaderField: "X-QSP-Nonce"))
        #expect(nonce.count == 22)
        let text = CloudDeviceKey.signedText(
            method: "POST", path: "/v1/device/me", body: Data("{}".utf8),
            timestamp: 1_798_740_000, nonce: nonce
        )
        #expect(try Self.verifies(#require(sent.value(forHTTPHeaderField: "X-QSP-Signature")), text))
        #expect(sent.value(forHTTPHeaderField: "X-QSP-Timestamp") == "1798740000")
    }

    // MARK: - Replies

    @Test("An account keeps only the request settings the app allows")
    func account() async throws {
        let account = try await client([.init(status: 200, body: Self.account)]).account()
        #expect(account.email == "a@example.com")
        #expect(account.credit.availableUSD == Decimal(string: "0.05"))
        #expect(!account.credit.hasPaid)
        #expect(account.links.topUp.absoluteString == "https://quicksilverpro.io/t?from=rapid-mlx-desktop")
        let model = try #require(account.models.first(where: \.isDefault))
        #expect(model.id == "gpt-6-luna")
        #expect(model.requestDefaults == .init(reasoningEffort: "none", maxTokens: 2048))
        #expect(account.models[0].requestDefaults == .init(reasoningEffort: nil, maxTokens: 16384))
    }

    @Test("Bad request settings are ignored, not fatal", arguments: [
        #"{"reasoning_effort":"lots","max_tokens":-1}"#, #"{"reasoning_effort":3,"max_tokens":"9"}"#, "null",
    ])
    func badDefaults(raw: String) throws {
        let json = #"{"id":"m","request_defaults":\#(raw)}"#
        let model = try JSONDecoder().decode(CloudModel.self, from: Data(json.utf8))
        #expect(model.requestDefaults == .init(reasoningEffort: nil, maxTokens: 16384))
        #expect(model.displayName == "m")
    }

    static let foreignPages = [
        "file:///etc/hosts", "http://quicksilverpro.io/m", "https://elsewhere.example/m",
        "https://quicksilverpro.io.elsewhere.example/m", "https://notquicksilverpro.io/m",
        "https://quicksilverpro.io@elsewhere.example/m", "https://user@quicksilverpro.io/m",
        "https://quicksilverpro.io:8443/m",
    ]

    @Test("Links that are not the service's own pages are refused", arguments: foreignPages)
    func links(page: String) async {
        let body = Self.account.replacingOccurrences(of: "https://quicksilverpro.io/m", with: page)
        let client = client([.init(status: 200, body: body)])
        await #expect(throws: CloudAccountError.unexpected(code: "bad_reply")) { try await client.account() }
    }

    @Test("A credential is returned for the service's https address only, and never prints itself")
    func credential() async throws {
        let good = #"{"api_key":"sk-secret","base_url":"https://api.quicksilverpro.io/v1","expires_at":"x"}"#
        let credential = try await client([.init(status: 200, body: good)]).credential()
        #expect(credential.apiKey == "sk-secret")
        #expect(!"\(credential) \(String(reflecting: credential))".contains("sk-secret"))

        for address in Self.foreignPages {
            let bad = good.replacingOccurrences(of: "https://api.quicksilverpro.io/v1", with: address)
            let client = client([.init(status: 200, body: bad)])
            await #expect(throws: CloudAccountError.unexpected(code: "bad_credential")) {
                try await client.credential()
            }
        }
    }

    @Test("Every service answer maps to one thing the app can do", arguments: [
        (401, "device_not_connected", CloudAccountError.notConnected),
        (401, "device_revoked", .revoked),
        (401, "invalid_signature", .unexpected(code: "invalid_signature")),
        (403, "account_unavailable", .accountUnavailable(message: "why")),
        (503, "desktop_connect_disabled", .notAvailableYet),
        (429, "rate_limited", .tryAgain(after: 7)),
        (503, "unavailable", .tryAgain(after: 7)),
        (401, "clock_skew", .clockIsOff),
    ])
    func failures(status: Int, code: String, expected: CloudAccountError) async {
        var reply = failure(status, code)
        reply.headers = ["Retry-After": "7"]
        let client = client([reply])
        await #expect(throws: expected) { try await client.account() }
        #expect(CloudStub.sent.count == 1)
    }

    @Test("A proxy error without our body is worth another try; a 404 is not")
    func proxyErrors() async {
        let down = client([.init(status: 502, body: "<html>")])
        await #expect(throws: CloudAccountError.tryAgain(after: 5)) { try await down.account() }
        let missing = client([.init(status: 404, body: "")])
        await #expect(throws: CloudAccountError.unexpected(code: "http_404")) { try await missing.account() }
        let offline = client([])
        await #expect(throws: CloudAccountError.offline) { try await offline.account() }
    }

    @Test("Redirects are not followed")
    func redirect() async {
        var reply = CloudStub.Reply(status: 307, body: "")
        reply.headers = ["Location": "https://elsewhere.example/v1/device/me"]
        let client = client([reply, .init(status: 200, body: Self.account)])
        await #expect(throws: CloudAccountError.unexpected(code: "http_307")) { try await client.account() }
        #expect(CloudStub.sent.count == 1)
    }

    // MARK: - Retries

    @Test("A wrong clock is corrected once and stays corrected")
    func clock() async throws {
        let client = client([
            failure(401, "clock_skew", extra: #","server_time":1798743600"#),
            .init(status: 200, body: Self.account), .init(status: 200, body: Self.account),
        ])
        _ = try await client.account()
        _ = try await client.account()
        #expect(CloudStub.sent.map { $0.value(forHTTPHeaderField: "X-QSP-Timestamp") }
            == ["1798740000", "1798743600", "1798743600"])
    }

    @Test("A retry is signed again and happens only once")
    func nonce() async {
        let client = client([failure(401, "nonce_reused"), failure(401, "nonce_reused")])
        await #expect(throws: CloudAccountError.unexpected(code: "nonce_reused")) { try await client.account() }
        let nonces = CloudStub.sent.compactMap { $0.value(forHTTPHeaderField: "X-QSP-Nonce") }
        #expect(nonces.count == 2)
        #expect(Set(nonces).count == 2)
    }

    @Test("Disconnect calls its own endpoint")
    func disconnect() async throws {
        try await client([.init(status: 200, body: #"{"ok":true}"#)]).disconnect()
        #expect(CloudStub.sent.first?.url?.path == "/v1/device/disconnect")
    }

    // MARK: - Sign-in page

    @Test("The connect page gets a clean device name and the public key")
    func connectURL() throws {
        func items(_ name: String, signUp: Bool = false) throws -> [URLQueryItem] {
            let url = CloudAccountClient.connectURL(deviceName: name, key: Self.testKey, signUp: signUp)
            #expect(url.absoluteString.hasPrefix("https://quicksilverpro.io/connect?name="))
            #expect(!url.absoluteString.contains("+"))
            return try #require(URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems)
        }
        #expect(try items("A&B + 我的 Mac\u{7}\n", signUp: true) == [
            URLQueryItem(name: "name", value: "A&B + 我的 Mac"),
            URLQueryItem(name: "key", value: Self.testPublicKey),
            URLQueryItem(name: "signup", value: "true"),
        ])
        #expect(try items(" \n").first?.value == "Mac")
        #expect(try items(String(repeating: "e\u{301}", count: 80)).first?.value?.unicodeScalars.count == 64)
        #expect(try items("Mac").count == 2)
    }

    // MARK: - Key storage

    @Test("The key is made once, kept, and replaced only on request")
    func keyStore() throws {
        let store = CloudDeviceKeyStore(keychain: InMemoryKeychain())
        #expect(try store.existing() == nil)
        let first = try store.existingOrNew().publicKey
        #expect(first.count == 43)
        #expect(try store.existingOrNew().publicKey == first)
        let second = try store.replace().publicKey
        #expect(second != first)
        #expect(try store.existing()?.publicKey == second)
    }

    @Test("First sign-ins at the same moment share one key")
    func concurrentCreation() async throws {
        let store = CloudDeviceKeyStore(keychain: InMemoryKeychain())
        let keys = try await withThrowingTaskGroup(of: String.self) { group in
            for _ in 0..<20 { group.addTask { try store.existingOrNew().publicKey } }
            return try await group.reduce(into: Set<String>()) { $0.insert($1) }
        }
        #expect(keys == [try #require(try store.existing()).publicKey])
    }

    @Test("A locked Keychain never costs the saved key")
    func lockedKeychain() {
        let store = CloudDeviceKeyStore(keychain: LockedKeychain())
        #expect(throws: CloudDeviceKeyStore.Failure.keychainUnavailable) { try store.existingOrNew() }
        #expect(throws: CloudDeviceKeyStore.Failure.keychainUnavailable) { try store.replace() }
    }
}

private struct LockedKeychain: KeychainStoring {
    func read(account: String) -> String? { nil }
    func readWithoutUserInteraction(account: String) -> KeychainReadResult { .unavailable }
    func write(account: String, secret: String) -> Bool { false }
    func delete(account: String) -> Bool { false }
}

private final class CloudStub: URLProtocol, @unchecked Sendable {
    struct Reply: Sendable {
        var status: Int
        var body: String
        var headers: [String: String] = [:]
    }

    nonisolated(unsafe) static var replies: [Reply] = []
    nonisolated(unsafe) static var sent: [URLRequest] = []
    nonisolated(unsafe) static var bodies: [Data] = []

    static func start(_ next: [Reply]) {
        replies = next
        sent = []
        bodies = []
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        Self.sent.append(request)
        Self.bodies.append(Self.body(of: request))
        guard !Self.replies.isEmpty else {
            client?.urlProtocol(self, didFailWithError: URLError(.notConnectedToInternet))
            return
        }
        let reply = Self.replies.removeFirst()
        let response = HTTPURLResponse(
            url: request.url!, statusCode: reply.status, httpVersion: "HTTP/1.1", headerFields: reply.headers
        )!
        if let location = reply.headers["Location"].flatMap(URL.init) {
            client?.urlProtocol(self, wasRedirectedTo: URLRequest(url: location), redirectResponse: response)
        }
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(reply.body.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    private static func body(of request: URLRequest) -> Data {
        guard let stream = request.httpBodyStream else { return request.httpBody ?? Data() }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 1024)
        while case let count = stream.read(&buffer, maxLength: buffer.count), count > 0 {
            data.append(buffer, count: count)
        }
        return data
    }
}
