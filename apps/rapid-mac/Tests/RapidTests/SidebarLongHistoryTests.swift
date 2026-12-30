import SwiftUI
import Testing
@testable import Rapid

@MainActor
@Suite("Sidebar with a long history", .serialized)
struct SidebarLongHistoryTests {
    @Test("Only chats near the visible part have rows, and scrolling reaches the oldest")
    func rowsAreBuiltOnDemand() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("rapid-long-history-\(UUID().uuidString)")
        defer {
            ConversationStore.flush()
            ConversationFolderStore.flush()
            try? FileManager.default.removeItem(at: root)
        }
        let store = root.appendingPathComponent("conversations.json")
        let now = Date()
        let conversations = (0..<400).map { index in
            let date = now.addingTimeInterval(TimeInterval(-index * 3_600))
            return ChatConversation(
                id: UUID(), title: "Chat \(index)",
                messages: [ChatMessage(role: .user, content: "Chat \(index)")],
                createdAt: date, updatedAt: date
            )
        }
        ConversationStore.save(conversations, to: store)
        ConversationStore.flush()
        let stage = GoldenStage(
            SidebarView(
                selection: .constant(.chat),
                chat: ChatViewModel(conversationStoreURL: store),
                onNewChat: {},
                onSelectConversation: { _ in }
            ),
            size: CGSize(width: 260, height: 700)
        )
        let rows = Set(conversations.map { "Sidebar.Conversation.\($0.id.uuidString)" })
        let newest = "Sidebar.Conversation.\(conversations[0].id.uuidString)"
        let oldest = "Sidebar.Conversation.\(conversations[399].id.uuidString)"

        try await stage.waitForIdentifier(newest)
        #expect(rows.intersection(stage.identifiers()).count < 100)

        // The length is an estimate until the rows near the end exist.
        for _ in 0..<50 where !stage.identifiers().contains(oldest) {
            try stage.setScrollFraction(1)
            try await Task.sleep(for: .milliseconds(20))
        }
        #expect(stage.identifiers().contains(oldest))
        #expect(rows.intersection(stage.identifiers()).count < 200)
    }
}
