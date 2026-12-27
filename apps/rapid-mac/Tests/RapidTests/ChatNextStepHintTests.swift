import Foundation
import Testing
@testable import Rapid

@MainActor
struct ChatNextStepHintTests {
    private func withDefaults(_ body: (UserDefaults) -> Void) {
        let name = "ChatNextStepHintTests.\(UUID())"
        let defaults = UserDefaults(suiteName: name)!
        defer { defaults.removePersistentDomain(forName: name) }
        body(defaults)
    }

    @Test("A qualifying reply claims the only showing, including across relaunch")
    func shownOnce() {
        withDefaults { defaults in
            let hint = ChatNextStepHint(defaults: defaults, codingAgentInstalled: { false })
            #expect(!hint.isVisible)
            hint.replySucceeded(containsCode: true)
            #expect(hint.isVisible)
            let relaunched = ChatNextStepHint(defaults: defaults, codingAgentInstalled: { true })
            relaunched.replySucceeded(containsCode: true)
            #expect(!relaunched.isVisible)
            hint.dismiss()
            hint.replySucceeded(containsCode: true)
            #expect(!hint.isVisible)
        }
    }

    @Test("Everyday replies never show it and do not spend the showing")
    func everydayRepliesWait() {
        withDefaults { defaults in
            let hint = ChatNextStepHint(defaults: defaults, codingAgentInstalled: { false })
            hint.replySucceeded(containsCode: false)
            hint.nextTurnStarted()
            #expect(!hint.isVisible)
            hint.replySucceeded(containsCode: true)
            #expect(hint.isVisible)
        }
    }

    @Test("An installed coding agent qualifies any reply")
    func installedAgentQualifies() {
        withDefaults { defaults in
            let hint = ChatNextStepHint(defaults: defaults, codingAgentInstalled: { true })
            hint.replySucceeded(containsCode: false)
            #expect(hint.isVisible)
        }
    }

    @Test("The next message clears it for good")
    func nextTurnClears() {
        withDefaults { defaults in
            let hint = ChatNextStepHint(defaults: defaults, codingAgentInstalled: { true })
            hint.replySucceeded(containsCode: true)
            hint.nextTurnStarted()
            #expect(!hint.isVisible)
            hint.replySucceeded(containsCode: true)
            #expect(!hint.isVisible)
        }
    }

    @Test("Opening Launch before or after a reply permanently suppresses the hint", arguments: [false, true])
    func launchSuppresses(afterReply: Bool) {
        withDefaults { defaults in
            let hint = ChatNextStepHint(defaults: defaults, codingAgentInstalled: { true })
            if afterReply { hint.replySucceeded(containsCode: true) }
            hint.dismiss()
            #expect(!hint.isVisible)
            hint.replySucceeded(containsCode: true)
            #expect(!hint.isVisible)
        }
    }

    @Test("Only fenced blocks in a programming language count as code", arguments: [
        ("Try:\n\n```python\nprint(1)\n```\n", true),
        ("~~~swift\nlet a = 1\n~~~", true),
        ("1. Run this:\n\n   ```bash\n   ls\n   ```\n", true),
        ("A poem:\n\n```\nroses are red\n```", false),
        ("```text\nDear Sam\n```", false),
        ("```Markdown\n# Title\n```", false),
        ("Use `ls` to list files.", false),
        ("Pasta, then lemon.", false),
    ])
    func recognisesCode(reply: String, expected: Bool) {
        #expect(ChatNextStepHint.containsCode(reply) == expected)
    }

    @Test("Finds agents in system and home install locations only")
    func findsAgents() {
        func finds(_ path: String?) -> Bool {
            ChatNextStepHint.findsCodingAgent(home: "/Users/me", isExecutable: { $0 == path })
        }
        #expect(finds("/opt/homebrew/bin/codex"))
        #expect(finds("/usr/local/bin/claude"))
        #expect(finds("/Users/me/.local/bin/claude"))
        #expect(finds("/Users/me/.opencode/bin/opencode"))
        #expect(!finds("/opt/homebrew/bin/git"))
        #expect(!finds(nil))
    }
}
