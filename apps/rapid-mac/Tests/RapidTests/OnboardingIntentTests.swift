import Foundation
import Testing
@testable import Rapid

/// First-launch intent choice: "chat" vs "power my coding agents/apps".
/// The store decides nothing visual; the handoff target is a pure function
/// so both routes can be pinned without a SwiftUI host.
@MainActor
@Suite("OnboardingIntent — first-launch intent choice")
struct OnboardingIntentTests {
    private func freshDefaults() -> UserDefaults {
        let name = "rapid-tests.onboardingintent.\(UUID().uuidString)"
        let suite = UserDefaults(suiteName: name)!
        suite.removePersistentDomain(forName: name)
        return suite
    }

    @Test("Defaults to chat when nothing is stored")
    func defaultsToChat() {
        #expect(OnboardingIntent.load(defaults: freshDefaults()) == .chat)
    }

    @Test("Unrecognised stored values fall back to chat")
    func unknownFallsBackToChat() {
        let d = freshDefaults()
        d.set("something-new", forKey: OnboardingIntent.defaultsKey)
        #expect(OnboardingIntent.load(defaults: d) == .chat)
    }

    @Test("Each intent persists and reloads")
    func persists() {
        for intent in OnboardingIntent.allCases {
            let d = freshDefaults()
            intent.save(defaults: d)
            #expect(OnboardingIntent.load(defaults: d) == intent)
        }
    }

    @Test("Handoff lands on Launch for agents and Chat otherwise")
    func handoffSection() {
        #expect(ContentView.handoffSection(for: .agents) == .launch)
        #expect(ContentView.handoffSection(for: .chat) == .chat)
    }

    @Test("consume reads the intent once, then falls back to chat")
    func consumeClearsTheIntent() {
        let d = freshDefaults()
        OnboardingIntent.agents.save(defaults: d)
        #expect(OnboardingIntent.consume(defaults: d) == .agents)
        #expect(OnboardingIntent.load(defaults: d) == .chat)
    }
}

@Suite("OnboardingIntent — onboarding copy follows the saved intent")
struct OnboardingIntentCopyTests {
    @Test("Chat path keeps the original wording")
    func chatCopy() {
        let i = OnboardingIntent.chat
        #expect(i.downloadLeavingFact.hasSuffix("opens chat as soon as the files land."))
        #expect(i.readyButtonTitle == "Start chatting")
        #expect(i.readyAccessibilityLabel(displayName: "Qwen") == "Start chatting with Qwen")
    }

    @Test("Agent path promises coding agent setup, not chat")
    func agentCopy() {
        let i = OnboardingIntent.agents
        #expect(i.downloadLeavingFact == "Keep this window open. Setup finishes on its own and opens coding agent setup as soon as the files land.")
        #expect(i.readyButtonTitle == "Set up coding agents")
        #expect(i.readyAccessibilityLabel(displayName: "Qwen") == "Set up coding agents with Qwen")
    }
}
