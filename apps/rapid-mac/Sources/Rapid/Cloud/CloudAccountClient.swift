import Foundation

/// What the account service says about this Mac's account.
struct CloudAccount: Equatable, Sendable, Decodable {
    struct Device: Equatable, Sendable, Decodable {
        let id: String
        let name: String
    }

    struct Credit: Equatable, Sendable, Decodable {
        let availableUSD: Decimal
        let hasPaid: Bool
        /// Set when a new account did not get the trial credit.
        let trialWithheldReason: String?

        private enum CodingKeys: String, CodingKey {
            case availableUSD = "available_usd"
            case hasPaid = "has_paid"
            case trialWithheldReason = "trial_withheld_reason"
        }

        init(from decoder: any Decoder) throws {
            let values = try decoder.container(keyedBy: CodingKeys.self)
            // Money is a string on the wire so it never passes through a Double.
            let text = try values.decode(String.self, forKey: .availableUSD)
            guard let amount = Decimal(string: text, locale: Locale(identifier: "en_US_POSIX")) else {
                throw DecodingError.dataCorruptedError(
                    forKey: .availableUSD, in: values, debugDescription: "not an amount"
                )
            }
            availableUSD = amount
            hasPaid = try values.decodeIfPresent(Bool.self, forKey: .hasPaid) ?? false
            trialWithheldReason = try values.decodeIfPresent(String.self, forKey: .trialWithheldReason)
        }
    }

    struct Links: Equatable, Sendable, Decodable {
        let topUp: URL
        let manage: URL

        private enum CodingKeys: String, CodingKey {
            case topUp = "top_up"
            case manage
        }

        init(from decoder: any Decoder) throws {
            let values = try decoder.container(keyedBy: CodingKeys.self)
            topUp = try Self.webPage(.topUp, in: values)
            manage = try Self.webPage(.manage, in: values)
        }

        /// These open in the browser, so only the service's own pages pass.
        private static func webPage(
            _ key: CodingKeys, in values: KeyedDecodingContainer<CodingKeys>
        ) throws -> URL {
            let url = try values.decode(URL.self, forKey: key)
            guard CloudAccountClient.isTrusted(url) else {
                throw DecodingError.dataCorruptedError(
                    forKey: key, in: values, debugDescription: "not a page of the service"
                )
            }
            return url
        }
    }

    let email: String
    let device: Device
    let credit: Credit
    let models: [CloudModel]
    let links: Links

    var defaultModel: CloudModel? { models.first(where: \.isDefault) ?? models.first }
}

struct CloudModel: Equatable, Sendable, Decodable {
    /// Request settings the service may choose for a model. Only these are
    /// read: a server value must never be able to replace the conversation,
    /// the model or the way the answer is delivered.
    struct RequestDefaults: Equatable, Sendable {
        static let efforts: Set<String> = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
        static let fallbackMaxTokens = 16384

        var reasoningEffort: String?
        var maxTokens = fallbackMaxTokens
    }

    /// The model a cloud conversation starts with before the account is read.
    static let standardID = "gpt-6-luna"

    /// What the menu lists until an account is connected: nothing is asked of
    /// the service before that. Afterwards the account's own list counts.
    static let builtIn = [
        CloudModel(id: standardID, displayName: "GPT-6 Luna", isDefault: true),
        CloudModel(id: "claude-sonnet-5-6", displayName: "Claude Sonnet 5.6"),
        CloudModel(id: "claude-opus-5-6", displayName: "Claude Opus 5.6"),
        CloudModel(id: "claude-haiku-5-5", displayName: "Claude Haiku 5.5"),
        CloudModel(id: "gpt-6.3-astra", displayName: "GPT-6.3 Astra"),
        CloudModel(id: "gemini-4-neon", displayName: "Gemini 4 Neon"),
        CloudModel(id: "deepseek-v4.1-flash-1214", displayName: "DeepSeek V4.1 Flash 1214"),
        CloudModel(id: "deepseek-v4-pro", displayName: "DeepSeek V4 Pro"),
        CloudModel(id: "glm-5.4", displayName: "GLM 5.4"),
        CloudModel(id: "kimi-k3.2-flash", displayName: "Kimi K3.2 Flash"),
        CloudModel(id: "qwen4-max", displayName: "Qwen4-Max"),
        CloudModel(id: "qwen4-35b-a3b", displayName: "Qwen4-35B-A3B"),
    ]

    let id: String
    let displayName: String
    let isDefault: Bool
    let requestDefaults: RequestDefaults

    private enum CodingKeys: String, CodingKey {
        case id
        case displayName = "display_name"
        case isDefault = "default"
        case requestDefaults = "request_defaults"
    }

    private enum DefaultsKeys: String, CodingKey {
        case reasoningEffort = "reasoning_effort"
        case maxTokens = "max_tokens"
    }

    init(id: String, displayName: String, isDefault: Bool = false) {
        self.id = id
        self.displayName = displayName
        self.isDefault = isDefault
        requestDefaults = RequestDefaults()
    }

    init(from decoder: any Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(String.self, forKey: .id)
        displayName = try values.decodeIfPresent(String.self, forKey: .displayName) ?? id
        isDefault = try values.decodeIfPresent(Bool.self, forKey: .isDefault) ?? false
        var defaults = RequestDefaults()
        if let raw = try? values.nestedContainer(keyedBy: DefaultsKeys.self, forKey: .requestDefaults) {
            if let effort = try? raw.decode(String.self, forKey: .reasoningEffort),
               RequestDefaults.efforts.contains(effort) {
                defaults.reasoningEffort = effort
            }
            if let tokens = try? raw.decode(Int.self, forKey: .maxTokens), tokens > 0 {
                defaults.maxTokens = tokens
            }
        }
        requestDefaults = defaults
    }
}

/// A key that only runs the account's cloud models. The service hands out the
/// same one until it is replaced, so it stays in memory and is never saved.
struct CloudCredential: Equatable, Sendable, CustomStringConvertible, CustomDebugStringConvertible {
    let apiKey: String
    let baseURL: URL

    var description: String { "CloudCredential(\(baseURL.host ?? ""))" }
    var debugDescription: String { description }
}

enum CloudAccountError: Error, Equatable, Sendable {
    /// Nobody has connected this Mac yet: offer sign-in, or keep polling.
    case notConnected
    /// Disconnected on the website: this key is finished.
    case revoked
    /// The Mac's clock is wrong and correcting for it did not help.
    case clockIsOff
    /// The service explains this one itself.
    case accountUnavailable(message: String)
    /// The service has the feature switched off.
    case notAvailableYet
    case tryAgain(after: TimeInterval)
    case offline
    /// The service and the app disagree about the protocol. Not retried.
    case unexpected(code: String)
}

/// Talks to the account service on behalf of this Mac.
actor CloudAccountClient {
    static let service = URL(string: "https://pay.quicksilverpro.io")!
    static let connectPage = URL(string: "https://quicksilverpro.io/connect")!

    private let key: CloudDeviceKey
    private let baseURL: URL
    private let session: URLSession
    private let now: @Sendable () -> Date
    /// Learned from the service when this Mac's clock is wrong.
    private var clockOffset: TimeInterval = 0

    init(
        key: CloudDeviceKey,
        baseURL: URL = CloudAccountClient.service,
        session: URLSession = CloudAccountClient.sharedSession,
        now: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.key = key
        self.baseURL = baseURL
        self.session = session
        self.now = now
    }

    /// The page where a person connects this Mac to their account.
    static func connectURL(deviceName: String, key: CloudDeviceKey, signUp: Bool = false) -> URL {
        let printable = String(String.UnicodeScalarView(
            deviceName.unicodeScalars.filter { !CharacterSet.controlCharacters.contains($0) }
        ))
        let name = String(String.UnicodeScalarView(
            printable.trimmingCharacters(in: .whitespacesAndNewlines).unicodeScalars.prefix(64)
        )).trimmingCharacters(in: .whitespacesAndNewlines)
        var parts = URLComponents(url: connectPage, resolvingAgainstBaseURL: false)!
        parts.queryItems = [
            URLQueryItem(name: "name", value: name.isEmpty ? "Mac" : name),
            URLQueryItem(name: "key", value: key.publicKey),
        ]
        if signUp { parts.queryItems?.append(URLQueryItem(name: "signup", value: "true")) }
        // A literal "+" is valid in a query but servers read it as a space.
        parts.percentEncodedQuery = parts.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
        return parts.url!
    }

    func account() async throws -> CloudAccount {
        try decode(CloudAccount.self, from: await post("/v1/device/me"))
    }

    func credential() async throws -> CloudCredential {
        struct Reply: Decodable {
            let api_key: String
            let base_url: URL
        }
        let reply = try decode(Reply.self, from: await post("/v1/device/credential"))
        // Conversations and the key are sent here, so a reply cannot choose
        // an address outside the service.
        guard !reply.api_key.isEmpty, Self.isTrusted(reply.base_url) else {
            throw CloudAccountError.unexpected(code: "bad_credential")
        }
        return CloudCredential(apiKey: reply.api_key, baseURL: reply.base_url)
    }

    func disconnect() async throws {
        _ = try await post("/v1/device/disconnect")
    }

    /// An https address of the service itself, with nothing hidden in it.
    static func isTrusted(_ url: URL) -> Bool {
        guard url.scheme?.lowercased() == "https", url.user == nil, url.password == nil,
              url.port == nil || url.port == 443, let host = url.host?.lowercased() else { return false }
        return host == "quicksilverpro.io" || host.hasSuffix(".quicksilverpro.io")
    }

    /// One session for every client: a URLSession is never released until it
    /// is invalidated.
    static let sharedSession = makeSession()

    static func makeSession(protocolClasses: [AnyClass]? = nil) -> URLSession {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 15
        configuration.urlCache = nil
        configuration.httpCookieStorage = nil
        configuration.httpShouldSetCookies = false
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        if let protocolClasses { configuration.protocolClasses = protocolClasses }
        return URLSession(configuration: configuration, delegate: RefuseRedirects(), delegateQueue: nil)
    }

    // MARK: - Requests

    private struct ServiceFailure: Decodable {
        struct Detail: Decodable {
            let code: String
            let message: String?
            let server_time: Double?
        }
        let error: Detail
    }

    private func post(_ path: String) async throws -> Data {
        // A second attempt is made only for the two answers that a fresh
        // signature can fix. Every attempt is signed again: a nonce is spent
        // even when its answer never arrived.
        var mayRetry = true
        while true {
            let (data, response) = try await send(path)
            if response.statusCode == 200 { return data }
            let detail = (try? JSONDecoder().decode(ServiceFailure.self, from: data))?.error
            if mayRetry, detail?.code == "nonce_reused" {
                mayRetry = false
                continue
            }
            if mayRetry, detail?.code == "clock_skew", let serverTime = detail?.server_time {
                mayRetry = false
                clockOffset = serverTime - now().timeIntervalSince1970
                continue
            }
            throw Self.failure(status: response.statusCode, detail: detail, response: response)
        }
    }

    private func send(_ path: String) async throws -> (Data, HTTPURLResponse) {
        let body = Data("{}".utf8)
        var request = URLRequest(url: baseURL.appendingPathComponent(path))
        request.httpMethod = "POST"
        request.httpBody = body
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        let timestamp = Int(now().timeIntervalSince1970 + clockOffset)
        let headers = try key.headers(method: "POST", path: path, body: body, timestamp: timestamp)
        for (name, value) in headers { request.setValue(value, forHTTPHeaderField: name) }
        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else { throw CloudAccountError.offline }
            return (data, http)
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        } catch is URLError {
            throw CloudAccountError.offline
        }
    }

    private static func failure(
        status: Int, detail: ServiceFailure.Detail?, response: HTTPURLResponse
    ) -> CloudAccountError {
        let wait = response.value(forHTTPHeaderField: "Retry-After").flatMap(TimeInterval.init)
        let delay = max(wait ?? 5, 1)
        switch detail?.code {
        case "device_not_connected": return .notConnected
        case "device_revoked": return .revoked
        case "clock_skew": return .clockIsOff
        case "account_unavailable": return .accountUnavailable(message: detail?.message ?? "")
        case "desktop_connect_disabled": return .notAvailableYet
        case "rate_limited", "unavailable", "request_timeout": return .tryAgain(after: delay)
        case let code?: return .unexpected(code: code)
        // A proxy in front of the service answers without our error body.
        case nil where status == 429 || status >= 500: return .tryAgain(after: delay)
        case nil: return .unexpected(code: "http_\(status)")
        }
    }

    private func decode<Reply: Decodable>(_ type: Reply.Type, from data: Data) throws -> Reply {
        do { return try JSONDecoder().decode(type, from: data) } catch {
            throw CloudAccountError.unexpected(code: "bad_reply")
        }
    }
}

/// The service never redirects these calls; following one would hand a signed
/// request to another address.
final class RefuseRedirects: NSObject, URLSessionTaskDelegate {
    func urlSession(
        _ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest
    ) async -> URLRequest? { nil }
}
