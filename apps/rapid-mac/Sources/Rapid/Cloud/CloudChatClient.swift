import Foundation

/// Why a cloud answer did not arrive, in terms of what the person can do.
enum CloudChatError: Error, Equatable, Sendable {
    case signIn
    /// The person turned the cloud off in Settings.
    case turnedOff
    case outOfCredit
    /// The free credit does not cover this model; added credit does.
    case needsAddedCredit
    /// Too many requests, or the model is at capacity.
    case busy
    /// The model is no longer offered: read the account again.
    case modelUnavailable
    /// Offline or a passing service problem. The message is kept.
    case temporary
    case notAvailableYet
    case failed(code: String)
}

/// Answers one cloud conversation, so tests can stand in for the service.
@MainActor
protocol CloudAnswering {
    func send(
        _ turns: [CloudChatClient.Turn], tools: CloudChatClient.Tools, model: CloudModel,
        onEvent: @escaping @MainActor (ChatStreamClient.Event) -> Void
    ) async throws
}

/// Sends one cloud conversation and streams the answer.
///
/// The request holds the conversation, the model, the tools it may ask this
/// Mac to run and the settings the service chose, and nothing else.
@MainActor
struct CloudChatClient: CloudAnswering {
    struct Turn: Encodable, Equatable, Sendable {
        let role: String
        var content: String?
        var toolCalls: [ToolCall]?
        var toolCallID: String?

        private enum CodingKeys: String, CodingKey {
            case role, content
            case toolCalls = "tool_calls"
            case toolCallID = "tool_call_id"
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(role, forKey: .role)
            // Present even when null: some providers refuse a row without it.
            try container.encode(content, forKey: .content)
            try container.encodeIfPresent(toolCalls, forKey: .toolCalls)
            try container.encodeIfPresent(toolCallID, forKey: .toolCallID)
        }
    }

    /// The tools stay in the request once no more calls are allowed: providers
    /// refuse earlier calls without the definitions they belong to.
    struct Tools: Equatable, Sendable {
        var definitions: [ToolDefinition] = []
        var mayCall = true
    }

    let account: CloudAccountModel
    var session: URLSession = CloudChatClient.sharedSession

    static let sharedSession: URLSession = {
        let configuration = CloudAccountClient.makeSession().configuration
        configuration.timeoutIntervalForRequest = 180
        return URLSession(configuration: configuration, delegate: RefuseRedirects(), delegateQueue: nil)
    }()

    private struct Body: Encodable {
        struct StreamOptions: Encodable { let include_usage = true }
        let model: String
        let messages: [Turn]
        let stream = true
        let stream_options = StreamOptions()
        let max_tokens: Int
        let reasoning_effort: String?
        let tools: [ToolDefinition]?
        let tool_choice: String?
    }

    func send(
        _ turns: [Turn], tools: Tools, model: CloudModel,
        onEvent: @escaping @MainActor (ChatStreamClient.Event) -> Void
    ) async throws {
        let identity = account.identity
        let credential = try await credential(renewing: false, for: identity)
        do {
            try await attempt(turns, tools: tools, model: model, credential: credential, onEvent: onEvent)
        } catch let refused as CloudChatError where refused == .signIn {
            // The key ran out, was replaced, or is older than the model. One new one, then its answer
            // stands. A refusal comes before any text, so nothing is repeated.
            let renewed = try await self.credential(renewing: true, for: identity)
            try await attempt(turns, tools: tools, model: model, credential: renewed, onEvent: onEvent)
        }
    }

    private func attempt(
        _ turns: [Turn], tools: Tools, model: CloudModel, credential: CloudCredential,
        onEvent: @escaping @MainActor (ChatStreamClient.Event) -> Void
    ) async throws {
        var request = URLRequest(url: credential.baseURL.appendingPathComponent("chat/completions"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        request.setValue("Bearer \(credential.apiKey)", forHTTPHeaderField: "Authorization")
        request.httpBody = try JSONEncoder().encode(Body(
            model: model.id, messages: turns, max_tokens: model.requestDefaults.maxTokens,
            reasoning_effort: model.requestDefaults.reasoningEffort,
            tools: tools.definitions.isEmpty ? nil : tools.definitions,
            tool_choice: tools.definitions.isEmpty || tools.mayCall ? nil : "none"
        ))
        do {
            try await ChatStreamClient(session: session).stream(
                request, retriesLostConnection: false, onEvent: onEvent
            )
        } catch let error as ChatStreamError {
            throw Self.reason(for: error)
        } catch let error as URLError where error.code != .cancelled {
            throw CloudChatError.temporary
        }
    }

    private func credential(renewing: Bool, for identity: Int) async throws -> CloudCredential {
        do {
            return try await account.inferenceCredential(renewing: renewing, for: identity)
        } catch let error as CloudAccountError {
            throw Self.reason(for: error)
        }
    }

    static func reason(for error: CloudAccountError) -> CloudChatError {
        switch error {
        case .notConnected, .revoked: .signIn
        case .notAvailableYet: .notAvailableYet
        case .offline, .tryAgain: .temporary
        case .clockIsOff: .failed(code: "clock_skew")
        case .accountUnavailable: .failed(code: "account_unavailable")
        case .unexpected(let code): .failed(code: code)
        }
    }

    static func reason(for error: ChatStreamError) -> CloudChatError {
        let status: Int
        let body: String
        switch error {
        case .httpStatus(let code, let text): (status, body) = (code, text)
        case .transport(let text): (status, body) = (0, text)
        case .streamTruncated: return .temporary
        }
        let code = (try? JSONDecoder().decode(Wire.ErrorEnvelope.self, from: Data(body.utf8)))?.error.code
        switch (status, code) {
        // Refused in the middle of an answer: asking again would repeat it.
        case (0, "invalid_api_key"): return .temporary
        case (402, _), (_, "insufficient_quota"): return .outOfCredit
        case (_, "model_not_unlocked"): return .needsAddedCredit
        // A key older than the model: a renewed one can use it.
        case (401, _), (_, "invalid_api_key"), (_, "model_not_allowed_for_key"): return .signIn
        case (429, _), (_, "rate_limit_exceeded"), (_, "model_at_capacity"): return .busy
        case (_, "model_not_found"): return .modelUnavailable
        case (500..., _), (0, _): return .temporary
        default: return .failed(code: code ?? "http_\(status)")
        }
    }
}
