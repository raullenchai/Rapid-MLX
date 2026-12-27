import Foundation
import Observation

/// One line above the composer pointing people who code at the Agent page.
///
/// Shown once per install, after the first reply that qualifies: the reply
/// contains code, or a coding agent is already installed on this Mac. Replies
/// that do not qualify leave the one showing unspent.
@MainActor
@Observable
final class ChatNextStepHint {
    static let shared = ChatNextStepHint()
    private static let consumedKey = "chatConnectionNextStepConsumed"
    private let defaults: UserDefaults
    private let codingAgentInstalled: () -> Bool
    private(set) var isVisible = false

    init(
        defaults: UserDefaults = .standard,
        codingAgentInstalled: @escaping () -> Bool = { ChatNextStepHint.findsCodingAgent() }
    ) {
        self.defaults = defaults
        self.codingAgentInstalled = codingAgentInstalled
    }

    func replySucceeded(containsCode: Bool) {
        guard !defaults.bool(forKey: Self.consumedKey),
              containsCode || codingAgentInstalled() else { return }
        defaults.set(true, forKey: Self.consumedKey)
        isVisible = true
    }

    /// The user kept chatting: get out of the way. Does not spend the showing
    /// when the hint was never visible.
    func nextTurnStarted() {
        isVisible = false
    }

    /// Opening Launch by any route also consumes the hint, even before chat.
    func dismiss() {
        defaults.set(true, forKey: Self.consumedKey)
        isVisible = false
    }

    /// A fenced block in a named language. Models also fence poems, recipes
    /// and letters, with no language or a plain-text one; those are not code.
    nonisolated static func containsCode(_ reply: String) -> Bool {
        guard reply.contains("```") || reply.contains("~~~") else { return false }
        return MarkdownCompiler().compile(reply).items.contains { item in
            guard case .code(let block) = item,
                  let language = block.language?.lowercased(), !language.isEmpty else { return false }
            return !["text", "txt", "plain", "plaintext", "markdown", "md"].contains(language)
        }
    }

    /// Looks for the executables only, in the places their installers use. The
    /// answer stays in this process: it is never stored or sent.
    nonisolated static func findsCodingAgent(
        home: String = NSHomeDirectory(),
        systemDirectories: [String] = ["/opt/homebrew/bin", "/usr/local/bin"],
        isExecutable: (String) -> Bool = { FileManager.default.isExecutableFile(atPath: $0) }
    ) -> Bool {
        let directories = systemDirectories + [
            ".local/bin", ".claude/local", ".opencode/bin", ".npm-global/bin", ".bun/bin",
        ].map { "\(home)/\($0)" }
        let names = ["claude", "codex", "opencode", "aider", "goose", "crush", "qwen", "hermes", "pi"]
        return directories.contains { directory in
            names.contains { isExecutable("\(directory)/\($0)") }
        }
    }
}
