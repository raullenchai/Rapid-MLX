import Foundation

/// Whether cloud answers exist in this build at all. On unless the key is set
/// to false, which removes them entirely: nothing is created, offered or
/// contacted. People turn them off in Settings → Cloud instead.
enum CloudFeature {
    static let enabledKey = "Rapid.experimental.cloudChatEnabled"

    @MainActor
    static func makeAccount(defaults: UserDefaults = .standard) -> CloudAccountModel? {
        if let fixture = CloudFixture.current { return fixture.account }
        return defaults.object(forKey: enabledKey) as? Bool ?? true ? CloudAccountModel() : nil
    }

    /// Nil in every normal launch: the real harness answers.
    @MainActor
    static func makeHarness() -> (@Sendable () async throws -> any ChatTurnClient)? {
        guard CloudFixture.current != nil else { return nil }
        return { CloudFixture.Harness() }
    }
}

/// Stands in for the service in the unattended GUI flows, where no browser or
/// account exists. Needs both variables, so it is inert in every normal launch.
@MainActor
final class CloudFixture: CloudAccountServing {
    static let current: CloudFixture? = {
        let environment = ProcessInfo.processInfo.environment
        guard environment["RAPID_GUI_GOLDEN_MODE"] == "1",
              environment["RAPID_GUI_CLOUD_FIXTURE"] == "1" else { return nil }
        return CloudFixture()
    }()

    private var connected = false
    private(set) lazy var account = CloudAccountModel(
        store: CloudDeviceKeyStore(keychain: InMemoryKeychain()),
        makeClient: { _ in self },
        openPage: { _ in self.connected = true }
    )

    func account() async throws -> CloudAccount {
        guard connected else { throw CloudAccountError.notConnected }
        return try JSONDecoder().decode(CloudAccount.self, from: Data(#"""
        {"email":"golden@example.com","device":{"id":"d","name":"Mac"},
         "credit":{"available_usd":"0.05","has_paid":false},
         "models":[{"id":"gpt-6-luna","display_name":"GPT-6 Luna","default":true},
                   {"id":"claude-haiku-5-5","display_name":"Claude Haiku 5.5"}],
         "links":{"top_up":"https://quicksilverpro.io/t","manage":"https://quicksilverpro.io/m"}}
        """#.utf8))
    }

    func credential() async throws -> CloudCredential {
        CloudCredential(apiKey: "fixture", baseURL: URL(string: "https://quicksilverpro.io/v1")!)
    }
    func disconnect() async throws { connected = false }

    /// Answers as the harness would, without a service to ask.
    struct Harness: ChatTurnClient {
        func supportsCloud() async throws -> Bool { true }
        func supportsTurnTools() async throws -> Bool { true }
        func supportsFromMessage() async throws -> Bool { true }
        func createConversation(workspace: String?) async throws -> ChatWireJSON { try await conversation(id: "fixture") }
        func conversation(id: String) async throws -> ChatWireJSON {
            .object(["id": .string(id), "branch_id": .string("b"), "branches": .array([
                .object(["id": .string("b"), "revision": .integer(0)]),
            ])])
        }
        func submit(_ request: ChatTurnRequest, after: Int, onEvent: @escaping ChatTurnEventHandler) async throws {
            // "credit" in the newest message plays an account that has run out.
            let refused = request.text.contains("credit")
            var events: [[String: Any]] = [[
                "type": "turn.started", "message_id": "q-" + request.turnID, "branch_id": "b",
                "model": request.model, "thinking": false,
            ]]
            if !refused { events.append(["type": "text.delta", "part_id": "p", "text": "Cloud answer to: \(request.text)"]) }
            events.append(refused
                ? ["type": "turn.terminal", "outcome": "error", "error_code": "cloud_out_of_credit"]
                : ["type": "turn.terminal", "outcome": "completed", "final_message_id": "a-" + request.turnID])
            for (index, event) in events.enumerated() {
                let data = try JSONSerialization.data(withJSONObject: [
                    "turn_id": request.turnID, "seq": index + 1, "event": event,
                ])
                try await onEvent(JSONDecoder().decode(ChatWireEnvelope.self, from: data))
            }
        }
        func stream(turnID: String, after: Int, onEvent: @escaping ChatTurnEventHandler) async throws { throw ChatTurnClientError.invalidResponse }
        func turn(turnID: String) async throws -> ChatWireJSON { throw ChatTurnClientError.invalidResponse }
        func cancel(turnID: String) async throws -> ChatWireJSON { .object([:]) }
        func uploadAttachment(conversationID: String, name: String, data: Data) async throws -> String { throw ChatTurnClientError.invalidResponse }
        func respond(_ response: ChatPermissionResponse) async throws -> ChatWireJSON { throw ChatTurnClientError.invalidResponse }
        func operation(opID: String) async throws -> ChatWireJSON { throw ChatTurnClientError.invalidResponse }
        func context(_ request: ChatTurnRequest) async throws -> ChatWireContextEvent { throw ChatTurnClientError.invalidResponse }
        func compact(_ request: ChatTurnRequest, instructions: String) async throws -> ChatCompactResponse { throw ChatTurnClientError.invalidResponse }
        func undo(conversationID: String, operationID: String) async throws -> ChatWireJSON { throw ChatTurnClientError.invalidResponse }
    }
}
