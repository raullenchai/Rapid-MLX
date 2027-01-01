import Foundation
import Testing
@testable import Rapid

@Suite("Cloud chat client", .serialized)
@MainActor
struct CloudChatClientTests {
    private static let answer = """
    data: {"choices":[{"delta":{"content":"Hel"}}]}

    data: {"choices":[{"delta":{"content":"lo"}}]}

    data: {"choices":[{"delta":{},"finish_reason":"length"}]}

    data: [DONE]


    """

    private func send(
        _ replies: [(Int, String)],
        credentials: [Result<CloudCredential, CloudAccountError>] = [
            .success(CloudAccountModelTests.key("one")), .success(CloudAccountModelTests.key("two")),
        ],
        turns: [CloudChatClient.Turn] = [.init(role: "user", content: "Hi")],
        tools: CloudChatClient.Tools = .init()
    ) async throws -> (text: String, finish: String?) {
        InferenceStub.start(replies)
        let store = CloudDeviceKeyStore(keychain: InMemoryKeychain())
        _ = try store.existingOrNew()
        let account = try CloudAccountModelTests.account()
        let service = CloudAccountModelTests.Service([.success(account)], credentials: credentials)
        let client = CloudChatClient(
            account: CloudAccountModel(store: store, makeClient: { _ in service }),
            session: CloudAccountClient.makeSession(protocolClasses: [InferenceStub.self])
        )
        var text = ""
        var finish: String?
        try await client.send(
            turns, tools: tools, model: #require(account.models.first)
        ) { event in
            if case .content(let delta) = event { text += delta }
            if case .finished(let reason) = event { finish = reason }
        }
        return (text, finish)
    }

    private func error(_ code: String) -> String { #"{"error":{"message":"m","type":"t","code":"\#(code)"}}"# }

    @Test("The request carries the conversation and the service's settings, nothing else")
    func request() async throws {
        let result = try await send([(200, Self.answer)])
        #expect(result.text == "Hello")
        #expect(result.finish == "length")
        let sent = try #require(InferenceStub.sent.first)
        #expect(sent.request.url?.absoluteString == "https://api.example/v1/chat/completions")
        #expect(sent.request.value(forHTTPHeaderField: "Authorization") == "Bearer one")
        let body = try #require(JSONSerialization.jsonObject(with: sent.body) as? NSDictionary)
        #expect(body == [
            "model": "gpt-6-luna", "stream": true, "stream_options": ["include_usage": true],
            "messages": [["role": "user", "content": "Hi"]],
            "max_tokens": 4096, "reasoning_effort": "none",
        ] as NSDictionary)
    }

    @Test("Tools travel in the service's format, and stay when no more calls are allowed", arguments: [true, false])
    func tools(mayCall: Bool) async throws {
        let definition = ToolDefinition(name: "weather", description: "d", parameters: .object(["type": .string("object")]))
        _ = try await send(
            [(200, Self.answer)],
            turns: [
                .init(role: "user", content: "Rain?"),
                .init(role: "assistant", content: nil, toolCalls: [ToolCall(id: "c1", name: "weather", arguments: "{}")]),
                .init(role: "tool", content: "Dry", toolCallID: "c1"),
            ],
            tools: .init(definitions: [definition], mayCall: mayCall)
        )
        let sent = try #require(InferenceStub.sent.first)
        let body = try #require(JSONSerialization.jsonObject(with: sent.body) as? NSDictionary)
        #expect(body["messages"] as? NSArray == [
            ["role": "user", "content": "Rain?"],
            ["role": "assistant", "content": NSNull(), "tool_calls": [
                ["id": "c1", "type": "function", "function": ["name": "weather", "arguments": "{}"]],
            ]],
            ["role": "tool", "content": "Dry", "tool_call_id": "c1"],
        ] as NSArray)
        #expect(body["tools"] as? NSArray == [["type": "function", "function": [
            "name": "weather", "description": "d", "parameters": ["type": "object"],
        ]]] as NSArray)
        #expect(body["tool_choice"] as? String == (mayCall ? nil : "none"))
    }

    @Test("A refused key is replaced once", arguments: [(401, "invalid_api_key"), (403, "model_not_allowed_for_key")])
    func renewal(status: Int, code: String) async throws {
        let result = try await send([(status, error(code)), (200, Self.answer)])
        #expect(result.text == "Hello")
        #expect(InferenceStub.sent.map { $0.request.value(forHTTPHeaderField: "Authorization") }
            == ["Bearer one", "Bearer two"])
        await #expect(throws: CloudChatError.signIn) {
            try await send([(401, error("invalid_api_key")), (401, error("invalid_api_key")), (200, Self.answer)])
        }
        #expect(InferenceStub.sent.count == 2)
    }

    @Test("Each refusal maps to what the person can do", arguments: [
        (402, "insufficient_quota", CloudChatError.outOfCredit),
        (403, "model_not_unlocked", .needsAddedCredit),
        (429, "rate_limit_exceeded", .busy), (429, "model_at_capacity", .busy),
        (400, "model_not_found", .modelUnavailable), (503, "upstream_error", .temporary),
        (400, "unsupported_parameter", .failed(code: "unsupported_parameter")),
    ])
    func refusals(status: Int, code: String, expected: CloudChatError) async {
        await #expect(throws: expected) { try await send([(status, error(code))]) }
        #expect(InferenceStub.sent.count == 1)
    }

    @Test("An answer that breaks off is never asked again", arguments: ["invalid_api_key", "upstream_error"])
    func brokenAnswer(code: String) async {
        let start = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n"
        await #expect(throws: CloudChatError.temporary) {
            try await send([(200, start + "data: \(error(code))\n\n"), (200, Self.answer)])
        }
        #expect(InferenceStub.sent.count == 1)
        await #expect(throws: CloudChatError.temporary) { try await send([(200, start)]) }
    }

    @Test("A lost connection is reported, not sent again")
    func lostConnection() async {
        await #expect(throws: CloudChatError.temporary) { try await send([(0, ""), (200, Self.answer)]) }
        #expect(InferenceStub.sent.count == 1)
    }

    @Test("Account problems reach the conversation in the same terms", arguments: [
        (CloudAccountError.revoked, CloudChatError.signIn), (.notConnected, .signIn),
        (.notAvailableYet, .notAvailableYet), (.offline, .temporary), (.tryAgain(after: 5), .temporary),
        (.clockIsOff, .failed(code: "clock_skew")), (.unexpected(code: "x"), .failed(code: "x")),
        (.accountUnavailable(message: "m"), .failed(code: "account_unavailable")),
    ])
    func accountProblems(problem: CloudAccountError, expected: CloudChatError) async {
        await #expect(throws: expected) { try await send([], credentials: [.failure(problem)]) }
        #expect(InferenceStub.sent.isEmpty)
    }
}

private final class InferenceStub: URLProtocol, @unchecked Sendable {
    nonisolated(unsafe) static var replies: [(Int, String)] = []
    nonisolated(unsafe) static var sent: [(request: URLRequest, body: Data)] = []

    static func start(_ next: [(Int, String)]) {
        replies = next
        sent = []
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    override func startLoading() {
        var body = request.httpBody ?? Data()
        if let stream = request.httpBodyStream {
            stream.open()
            defer { stream.close() }
            var buffer = [UInt8](repeating: 0, count: 4096)
            while case let count = stream.read(&buffer, maxLength: buffer.count), count > 0 {
                body.append(buffer, count: count)
            }
        }
        Self.sent.append((request, body))
        let (status, text) = Self.replies.isEmpty ? (500, "") : Self.replies.removeFirst()
        guard status != 0 else {
            client?.urlProtocol(self, didFailWithError: URLError(.networkConnectionLost))
            return
        }
        let response = HTTPURLResponse(
            url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: nil
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(text.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }
}
