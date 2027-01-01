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

    @MainActor
    static func makeAnswers() -> (any CloudAnswering)? { CloudFixture.current }
}

/// Stands in for the service in the unattended GUI flows, where no browser or
/// account exists. Needs both variables, so it is inert in every normal launch.
@MainActor
final class CloudFixture: CloudAnswering, CloudAccountServing {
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

    func credential() async throws -> CloudCredential { throw CloudAccountError.offline }
    func disconnect() async throws { connected = false }

    func send(
        _ turns: [CloudChatClient.Turn], tools: CloudChatClient.Tools, model: CloudModel,
        onEvent: @escaping @MainActor (ChatStreamClient.Event) -> Void
    ) async throws {
        // "credit" in the newest message plays an account that has run out.
        if turns.last?.content?.contains("credit") == true { throw CloudChatError.outOfCredit }
        onEvent(.content("Cloud answer to: \(turns.last?.content ?? "")"))
        onEvent(.finished(reason: "stop"))
    }
}
