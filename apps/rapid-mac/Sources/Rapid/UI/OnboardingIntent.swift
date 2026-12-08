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

    func save(defaults: UserDefaults = .standard) {
        defaults.set(rawValue, forKey: Self.defaultsKey)
    }
}
