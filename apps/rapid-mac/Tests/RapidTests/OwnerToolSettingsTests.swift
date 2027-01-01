import Foundation
import Testing
@testable import Rapid

/// The tool switches, page approval, search service and connectors in Settings
/// must mean the same thing whichever engine answers.
@Suite("Tool settings in owner chats", .serialized) @MainActor
struct OwnerToolSettingsTests {
    private struct Parts {
        let model: ChatViewModel
        let registry: CompositeToolRegistry
        let client: FakeChatTurnClient
    }

    private final class ConnectorStub: URLProtocol {
        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func stopLoading() {}
        override func startLoading() {
            let tools = request.url?.path.hasSuffix("/tools") == true
            let body = tools
                ? #"{"tools":[{"name":"fs__read","description":"","server":"fs","parameters":{"type":"object"}},{"name":"fs__write","description":"","server":"fs","parameters":{"type":"object"}}],"count":2}"#
                : #"{"servers":[{"name":"fs","state":"connected","transport":"stdio","tools_count":2,"error":null}],"error":null,"configured":true}"#
            client?.urlProtocol(self, didReceive: HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: nil, headerFields: nil)!, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(body.utf8))
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    static func registry(connectors: Bool = true) async throws -> (tools: CompositeToolRegistry, defaults: UserDefaults) {
        let defaults = UserDefaults(suiteName: UUID().uuidString)!
        defaults.set(connectors, forKey: MCPConfigStore.enabledKey)
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [ConnectorStub.self]
        let catalog = MCPCatalog(session: URLSession(configuration: configuration), endpoint: { (host: "127.0.0.1", port: 9, bearer: "secret") })
        await catalog.refresh()
        return (CompositeToolRegistry(
            builtin: BuiltinToolRegistry(
                browseApproval: BrowseApprovalStore(defaults: defaults),
                webSearch: WebSearchConfig(defaults: defaults, keychain: ShareComputeTestKeychain())
            ),
            mcp: MCPToolRegistry(catalog: catalog, approval: MCPToolApprovalStore(defaults: defaults), defaults: defaults)
        ), defaults)
    }

    private func make(connectors: Bool = true) async throws -> Parts {
        let (registry, defaults) = try await Self.registry(connectors: connectors)
        let routing = ChatViewModelOwnerRoutingTests()
        let backend = routing.config(); backend.chatBackend = .ownerV1
        let client = try await routing.fake()
        let model = ChatViewModel(chatBackendConfig: backend, ownerClientFactory: { client }, tools: registry, toolDefaults: defaults, persistsConversations: false)
        return Parts(model: model, registry: registry, client: client)
    }

    private func sent(_ parts: Parts) async throws -> ChatTurnRequest {
        parts.model.send("hello", alias: "model")
        await parts.model._testingWaitForCurrentTurn()
        let requests = await parts.client.calls.compactMap { if case .submit(let request, _) = $0 { request } else { nil } }
        return try #require(requests.last)
    }

    @Test func settingsReachTheHarness() async throws {
        let parts = try await make()
        parts.model.setToolEnabled("browse", false)
        parts.registry.mcp.setToolEnabled("fs__write", false)
        parts.registry.mcp.approval.grant("fs__read")
        parts.registry.builtin.webSearch.provider = .tavily
        _ = parts.registry.builtin.webSearch.setAPIKey("search-key", for: .tavily)

        let request = try await sent(parts)
        #expect(request.disabledTools == ["web_fetch"])
        #expect(request.askBeforeFetch == true)
        #expect(request.connectorTools == ["fs__read"])
        #expect(request.approvedConnectorTools == ["fs__read"])
        #expect(request.webSearchProvider == "tavily")
        #expect(request.webSearchAPIKey == "search-key")
        #expect(try JSONDecoder().decode(ChatTurnRequest.self, from: JSONEncoder().encode(request)) == request)
    }

    @Test func connectorsStayOffWithTheirMasterSwitch() async throws {
        let parts = try await make(connectors: false)
        parts.registry.builtin.browseApproval.mode = .autoApproveAll
        parts.registry.builtin.webSearch.provider = .duckduckgo
        let request = try await sent(parts)
        #expect(request.connectorTools == nil)
        #expect(request.askBeforeFetch == nil)
        #expect(request.webSearchProvider == nil)
    }

    @Test func olderOwnerNeverIgnoresToolSettings() async throws {
        let parts = try await make()
        await parts.client.withoutTurnTools()
        parts.model.send("hello", alias: "model")
        await parts.model._testingWaitForCurrentTurn()
        #expect(await parts.client.calls.isEmpty)
        #expect(parts.model.messages.last?.errorMessage?.contains("older copy") == true)
    }

    private func send(_ parts: Parts, asking tool: String) async throws {
        let events = OwnerChatSessionTests()
        await parts.client.setFrames([
            events.frame(#"{"type":"tool.started","call_id":"op","name":"\#(tool)","args":{"op_id":"op"}}"#, 1),
            events.frame(#"{"type":"permission.request","op_id":"op","revision":1,"tool":"\#(tool)","summary":"example.com","preview":"https://example.com/","risk":"web","reason":"r","options":["once","deny"],"expires_at":4000000000}"#, 2),
        ])
        await parts.client.setReceipt(.object(["id": .string("op"), "state": .string("intent"), "revision": .integer(1), "expires_at": .integer(4_000_000_000)]))
        parts.model.send("hello", alias: "model")
    }

    private func ask(_ parts: Parts, tool: String) async throws -> ChatViewModel.OwnerApproval {
        try await send(parts, asking: tool)
        for _ in 0..<200 where parts.model.ownerApprovals["op"] == nil { try await Task.sleep(for: .milliseconds(10)) }
        return try #require(parts.model.ownerApprovals["op"])
    }

    private func answers(_ parts: Parts) async throws -> [ChatPermissionResponse] {
        for _ in 0..<200 {
            let found = await parts.client.calls.compactMap { if case .respond(let response) = $0 { response } else { nil } }
            if !found.isEmpty { return found }
            try await Task.sleep(for: .milliseconds(10))
        }
        return []
    }

    @Test(arguments: ["web_fetch", "fs__write"])
    func alwaysAllowIsRememberedAndAnswersThisRequest(tool: String) async throws {
        let parts = try await make()
        let approval = try await ask(parts, tool: tool)
        #expect(parts.model.standingApproval(for: approval) == (tool == "web_fetch" ? .webPages : .connectorTool))
        parts.model.alwaysAllowOwnerTool(approval)
        #expect(try await answers(parts).map(\.decision) == [.allow])
        #expect(parts.registry.builtin.browseApproval.mode == (tool == "web_fetch" ? .autoApproveAll : .ask))
        #expect(parts.registry.mcp.approval.grantedTools == (tool == "web_fetch" ? [] : ["fs__write"]))
        parts.model.stop()
    }

    /// A helper keeps its own steps to itself, so only its question arrives here.
    @Test func questionsFromAHelperCanBeAnswered() async throws {
        let parts = try await make()
        let events = OwnerChatSessionTests()
        func question(_ id: String, _ seq: Int) -> Data {
            events.frame(#"{"type":"permission.request","op_id":"\#(id)","revision":1,"tool":"web_fetch","summary":"example.com","preview":"https://example.com/\#(id)","risk":"web","reason":"r","options":["once","deny"],"expires_at":4000000000,"subagent_id":"sa"}"#, seq)
        }
        await parts.client.setFrames([
            events.frame(#"{"type":"tool.started","call_id":"task","name":"delegate_task","args":{"task":"Read"}}"#, 1),
            events.frame(#"{"type":"subagent.started","id":"sa","call_id":"task","title":"Read","status":"queued"}"#, 2),
            question("op", 3), question("two", 4),
        ])
        await parts.client.setReceipt(.object(["id": .string("op"), "state": .string("intent"), "revision": .integer(1), "expires_at": .integer(4_000_000_000)]))
        parts.model.send("hello", alias: "model")
        for _ in 0..<200 where parts.model.ownerApprovals["task"] == nil { try await Task.sleep(for: .milliseconds(10)) }
        #expect(parts.model.ownerApprovals["task"]?.opID == "op")
        parts.model.resolveOwnerPermission(opID: "op", allow: true)
        for _ in 0..<200 where parts.model.ownerApprovals["task"]?.opID != "two" { try await Task.sleep(for: .milliseconds(10)) }
        #expect(parts.model.ownerApprovals["task"]?.opID == "two")
        #expect(parts.model.ownerApprovals["task"]?.unavailable == false)
        parts.model.stop()
    }

    @Test func whatIsAlwaysAllowedIsNotAskedAgain() async throws {
        let parts = try await make()
        parts.registry.builtin.browseApproval.mode = .autoApproveAll
        try await send(parts, asking: "web_fetch")
        #expect(try await answers(parts).map(\.decision) == [.allow])
        parts.model.stop()
    }

    @Test func otherActionsAlwaysNeedTheirOwnAnswer() async throws {
        let parts = try await make()
        parts.registry.builtin.browseApproval.mode = .autoApproveAll
        parts.registry.mcp.approval.mode = .autoApproveAll
        let approval = try await ask(parts, tool: "terminal")
        #expect(parts.model.standingApproval(for: approval) == nil)
        parts.model.alwaysAllowOwnerTool(approval)
        try await Task.sleep(for: .milliseconds(100))
        #expect(await !parts.client.calls.contains { if case .respond = $0 { true } else { false } })
        parts.model.stop()
    }
}
