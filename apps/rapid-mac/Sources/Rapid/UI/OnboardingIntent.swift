import Foundation

/// What the user said they want Rapid-MLX Desktop for on the welcome screen.
///
/// "Chat" lands the finished setup on Chat; "agents" (power my coding agents
/// and apps) lands it on the Launch section, where those tools are wired to
/// the local server. Both run the same model-choice and download steps — the
/// intent only decides where the Start chatting handoff goes.
///
/// Persistence lives in UserDefaults under ``rapid.onboarding.intent``.
/// Stored as the raw string so a future case can be added without breaking
/// previously-installed builds; anything unreadable falls back to ``.chat``.
enum OnboardingIntent: String, Equatable, CaseIterable {
    case chat
    case agents

    /// UserDefaults key. Namespaced like ``rapid.window.hideDockChoice``.
    static let defaultsKey = "rapid.onboarding.intent"

    /// The persisted intent (``.chat`` if unset or unrecognised).
    static func load(defaults: UserDefaults = .standard) -> OnboardingIntent {
        OnboardingIntent(rawValue: defaults.string(forKey: defaultsKey) ?? "") ?? .chat
    }

    /// Read the intent once and clear it, so a later re-entry into the
    /// chooser (e.g. the no-model recovery from Chat) is not routed by a
    /// choice made on a welcome screen long ago.
    static func consume(defaults: UserDefaults = .standard) -> OnboardingIntent {
        defer { defaults.removeObject(forKey: defaultsKey) }
        return load(defaults: defaults)
    }

    func save(defaults: UserDefaults = .standard) {
        defaults.set(rawValue, forKey: Self.defaultsKey)
    }
}

extension OnboardingIntent {
    /// The identifier-free first-run counter for this welcome-screen choice.
    var funnelMilestone: DesktopFunnelReporter.Milestone {
        switch self {
        case .chat: return .intentChat
        case .agents: return .intentAgents
        }
    }
}

/// Onboarding copy that names where setup lands. The chat strings are the
/// original wording; only the agent path says "coding agent setup".
extension OnboardingIntent {
    var downloadLeavingFact: String {
        switch self {
        case .chat:
            return String(localized: "Keep this window open. Setup finishes on its own and opens chat as soon as the files land.")
        case .agents:
            return String(localized: "Keep this window open. Setup finishes on its own and opens coding agent setup as soon as the files land.")
        }
    }

    var readyButtonTitle: String {
        switch self {
        case .chat: return String(localized: "Start chatting")
        case .agents: return String(localized: "Set up coding agents")
        }
    }

    func readyAccessibilityLabel(displayName: String) -> String {
        switch self {
        case .chat: return String(localized: "Start chatting with \(displayName)")
        case .agents: return String(localized: "Set up coding agents with \(displayName)")
        }
    }
}
