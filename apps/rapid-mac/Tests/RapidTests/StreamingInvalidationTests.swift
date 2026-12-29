import Foundation
import Observation
import Testing
@testable import Rapid

/// A streamed token must reach the live row without invalidating every view
/// that lists messages.
@MainActor
@Suite("Streaming invalidation", .serialized)
struct StreamingInvalidationTests {
    private func streaming(_ content: String, reasoning: String = "") -> ChatMessage {
        ChatMessage(
            id: Self.id, role: .assistant, content: content,
            reasoning: reasoning, status: .streaming, createdAt: Self.date
        )
    }

    private static let id = UUID()
    private static let date = Date(timeIntervalSince1970: 1)

    @Test("Longer answer or thinking text is a text-only change")
    func textGrowth() {
        #expect(ChatViewModel.onlyLiveTextGrew(from: streaming("a"), to: streaming("ab")))
        #expect(ChatViewModel.onlyLiveTextGrew(
            from: streaming("", reasoning: "a"), to: streaming("", reasoning: "ab")
        ))
    }

    @Test("Anything that changes the row's shape is announced")
    func shapeChanges() {
        let old = streaming("a")
        // First visible character replaces the typing indicator.
        #expect(!ChatViewModel.onlyLiveTextGrew(from: streaming(""), to: old))
        #expect(!ChatViewModel.onlyLiveTextGrew(
            from: streaming("", reasoning: "\n"), to: streaming("", reasoning: "\na")
        ))
        var settled = streaming("ab")
        settled.status = .complete
        #expect(!ChatViewModel.onlyLiveTextGrew(from: old, to: settled))
        #expect(!ChatViewModel.onlyLiveTextGrew(from: settled, to: old))
        var truncated = streaming("ab")
        truncated.contentTruncated = true
        #expect(!ChatViewModel.onlyLiveTextGrew(from: old, to: truncated))
    }

    @MainActor
    private final class Counter {
        private(set) var count = 0
        private var active = true

        func observe(_ read: @escaping @MainActor () -> Void) {
            withObservationTracking(read) { [weak self] in
                Task { @MainActor in
                    guard let self, self.active else { return }
                    self.count += 1
                    self.observe(read)
                }
            }
        }

        func stop() { active = false }
    }

    @Test("Tokens notify the live text, not the message list")
    func tokensDoNotNotifyMessageList() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rapid-invalidation-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer {
            ConversationStore.flush()
            try? FileManager.default.removeItem(at: root)
        }
        let fake = GoldenChatFake()
        fake.interChunkDelay = 0.02
        fake.contentRepeat = 20_000
        let surface = GoldenChatSurface.mountWithSidebar(
            fake: fake, conversationStoreURL: root.appendingPathComponent("conversations.json")
        )
        let chat = surface.chat
        chat.send("stream this answer", alias: GoldenChatSurface.alias)

        func wait(_ condition: () -> Bool) async throws -> Bool {
            for _ in 0..<500 {
                if condition() { return true }
                try await Task.sleep(for: .milliseconds(10))
            }
            return false
        }
        try #require(try await wait { chat.streamingBody?.text.isEmpty == false })

        let list = Counter()
        let live = Counter()
        list.observe { _ = chat.messages.count }
        live.observe { _ = chat.streamingBody }
        let start = try #require(chat.streamingBody?.text.count)
        try #require(try await wait { live.count >= 5 })

        // The list is silent, yet reading it returns the newest text.
        #expect(list.count == 0)
        #expect(try #require(chat.messages.last?.content.count) > start)

        chat.stop()
        #expect(try await wait { list.count > 0 })
        #expect(chat.streamingBody == nil)
        list.stop()
        live.stop()
    }
}
