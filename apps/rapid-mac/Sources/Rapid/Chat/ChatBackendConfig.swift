import Foundation
import Observation

enum ChatBackend: String, CaseIterable, Codable, Sendable {
    /// The loop inside the app. Kept as the way back from `ownerV1`.
    case legacy
    /// The agent harness in its own process, which every chat uses by default.
    case ownerV1
}

/// Which engine answers chats about local models. Cloud and folder chats
/// exist only in the harness, and a chat it has answered stays with it.
@MainActor
@Observable
final class ChatBackendConfig {
    /// Not the key of the former opt-in: "off" there meant that somebody had
    /// not joined an experiment, never that they chose the previous engine.
    nonisolated static let storageKey = "Rapid.chatBackend"
    private let defaults: UserDefaults?

    var chatBackend: ChatBackend {
        didSet { defaults?.set(chatBackend.rawValue, forKey: Self.storageKey) }
    }

    var usesPreviousEngine: Bool {
        get { chatBackend == .legacy }
        set { chatBackend = newValue ? .legacy : .ownerV1 }
    }

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        chatBackend = defaults.string(forKey: Self.storageKey)
            .flatMap(ChatBackend.init(rawValue:)) ?? .ownerV1
    }

    /// A value that never reads or writes preferences, for surfaces that must
    /// stay on one backend whatever the user's setting is.
    init(pinnedTo backend: ChatBackend) {
        self.defaults = nil
        chatBackend = backend
    }
}
