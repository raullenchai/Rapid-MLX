import Foundation
import Observation
import Testing
@testable import Rapid

@MainActor
@Suite("Memory store")
struct MemoryStoreTests {
    private func tempURL() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("rapid-memory-test-\(UUID().uuidString).json")
    }

    private func freshDefaults() -> (UserDefaults, String) {
        let name = "rapid-memory-test-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: name)!
        defaults.removePersistentDomain(forName: name)
        return (defaults, name)
    }

    @Test("Memory panel observes enabling, entry changes, and disabling without relaunch")
    func panelObservation() async {
        let (defaults, domain) = freshDefaults()
        let url = tempURL()
        defer {
            defaults.removePersistentDomain(forName: domain)
            try? FileManager.default.removeItem(at: url)
        }
        let store = MemoryStore(fileURL: url, defaults: defaults)
        #expect(!store.isEnabled)

        // Match the panel's conditional read: while disabled, entries are
        // not observed, so enabling must itself invalidate the view.
        await confirmation("Enabling invalidates the hidden memory section") { changed in
            withObservationTracking {
                #expect(!(store.isEnabled && !store.entries.isEmpty))
            } onChange: {
                changed()
            }
            store.isEnabled = true
        }
        #expect(defaults.bool(forKey: "rapid.memory.enabled"))
        #expect(MemoryStore(fileURL: url, defaults: defaults).isEnabled)

        await confirmation("Extraction invalidates the enabled empty section") { changed in
            withObservationTracking {
                #expect(!(store.isEnabled && !store.entries.isEmpty))
            } onChange: {
                changed()
            }
            store.upsert(content: "Favorite color is teal", conversationID: UUID())
        }
        #expect(store.isEnabled && store.entries.count == 1)

        await confirmation("Editing invalidates the visible memory row") { changed in
            withObservationTracking {
                #expect(store.entries.first?.content == "Favorite color is teal")
            } onChange: {
                changed()
            }
            store.update(id: store.entries[0].id, content: "Favorite color is blue")
        }
        #expect(store.entries.first?.content == "Favorite color is blue")

        await confirmation("Disabling invalidates the visible memory section") { changed in
            withObservationTracking {
                #expect(store.isEnabled && !store.entries.isEmpty)
            } onChange: {
                changed()
            }
            store.isEnabled = false
        }
        #expect(!defaults.bool(forKey: "rapid.memory.enabled"))
        #expect(!MemoryStore(fileURL: url, defaults: defaults).isEnabled)

        await confirmation("Re-enabling reveals existing memories") { changed in
            withObservationTracking {
                #expect(!(store.isEnabled && !store.entries.isEmpty))
            } onChange: {
                changed()
            }
            store.isEnabled = true
        }
        #expect(store.isEnabled && store.entries.count == 1)

        await confirmation("Deleting invalidates the saved memory section") { changed in
            withObservationTracking {
                #expect(store.isEnabled && !store.entries.isEmpty)
            } onChange: {
                changed()
            }
            store.remove(id: store.entries[0].id)
        }
        #expect(store.entries.isEmpty)
    }

    @Test("Empty store formats to nil")
    func emptyFormattedNil() {
        let (defaults, domain) = freshDefaults()
        defer { defaults.removePersistentDomain(forName: domain) }
        let store = MemoryStore(fileURL: tempURL(), defaults: defaults)
        #expect(store.formattedForPrompt() == nil)
    }

    @Test("Disabled store formats to nil even with entries")
    func disabledFormattedNil() {
        let (defaults, domain) = freshDefaults()
        defer { defaults.removePersistentDomain(forName: domain) }
        defaults.set(false, forKey: "rapid.memory.enabled")
        let url = tempURL()
        let store = MemoryStore(fileURL: url, defaults: defaults)
        store.upsert(content: "Prefers TypeScript", conversationID: UUID())
        #expect(store.formattedForPrompt() == nil)
    }

    @Test("Upsert adds entry and formats for prompt")
    func upsertAndFormat() {
        let (defaults, domain) = freshDefaults()
        defer { defaults.removePersistentDomain(forName: domain) }
        defaults.set(true, forKey: "rapid.memory.enabled")
        let store = MemoryStore(fileURL: tempURL(), defaults: defaults)
        store.upsert(content: "Prefers TypeScript over JavaScript", conversationID: UUID())

        let formatted = store.formattedForPrompt()
        #expect(formatted != nil)
        #expect(formatted!.contains("Prefers TypeScript"))
        #expect(formatted!.contains("<memory_context>"))
    }

    @Test("Upsert deduplicates semantically identical content")
    func dedup() {
        let (defaults, domain) = freshDefaults()
        defer { defaults.removePersistentDomain(forName: domain) }
        let store = MemoryStore(fileURL: tempURL(), defaults: defaults)
        store.upsert(content: "Uses pnpm", conversationID: UUID())
        store.upsert(content: "Uses pnpm", conversationID: UUID())
        #expect(store.entries.count == 1)
        #expect(store.entries[0].evidenceCount == 2)
    }

    @Test("Remove deletes a single entry")
    func removeSingle() {
        let (defaults, domain) = freshDefaults()
        defer { defaults.removePersistentDomain(forName: domain) }
        let store = MemoryStore(fileURL: tempURL(), defaults: defaults)
        let entry = store.upsert(content: "Test fact", conversationID: UUID())
        store.remove(id: entry.id)
        #expect(store.entries.isEmpty)
    }

    @Test("Update modifies content")
    func updateContent() {
        let (defaults, domain) = freshDefaults()
        defer { defaults.removePersistentDomain(forName: domain) }
        let store = MemoryStore(fileURL: tempURL(), defaults: defaults)
        let entry = store.upsert(content: "Old content", conversationID: UUID())
        store.update(id: entry.id, content: "New content")
        #expect(store.entries.first?.content == "New content")
    }

    @Test("Persistence round-trips through disk")
    func persistence() {
        let (defaults, domain) = freshDefaults()
        defer { defaults.removePersistentDomain(forName: domain) }
        defaults.set(true, forKey: "rapid.memory.enabled")
        let url = tempURL()
        let store = MemoryStore(fileURL: url, defaults: defaults)
        store.upsert(content: "Durable fact", conversationID: UUID())

        let reloaded = MemoryStore(fileURL: url, defaults: defaults)
        #expect(reloaded.entries.count == 1)
        #expect(reloaded.entries[0].content == "Durable fact")
    }

    @Test("Prune caps at maximum entries")
    func prune() {
        let (defaults, domain) = freshDefaults()
        defer { defaults.removePersistentDomain(forName: domain) }
        let store = MemoryStore(fileURL: tempURL(), defaults: defaults)
        for index in 0..<MemoryStore.maximumEntries + 10 {
            let unique = String(format: "entry-%03d", index)
            store.upsert(content: unique, conversationID: UUID())
        }
        #expect(store.entries.count == MemoryStore.maximumEntries)
    }

    @Test("Formatted output respects character budget")
    func characterBudget() {
        let (defaults, domain) = freshDefaults()
        defer { defaults.removePersistentDomain(forName: domain) }
        defaults.set(true, forKey: "rapid.memory.enabled")
        let store = MemoryStore(fileURL: tempURL(), defaults: defaults)
        for index in 0..<200 {
            store.upsert(content: String(repeating: "x", count: 100) + " \(index)", conversationID: UUID())
        }
        let formatted = store.formattedForPrompt()
        #expect(formatted != nil)
        #expect(formatted!.count <= MemoryStore.maximumInjectedCharacters + 50)
    }
}

@Suite("Memory extractor")
struct MemoryExtractorTests {
    @Test("buildTranscript includes only user messages")
    func transcriptFiltering() {
        let messages: [(role: String, content: String)] = [
            ("system", "You are helpful."),
            ("user", "Hello"),
            ("tool", "tool result data"),
            ("assistant", "Hi there!")
        ]
        let transcript = MemoryExtractor.buildTranscript(from: messages)
        #expect(transcript.contains("user: Hello"))
        #expect(!transcript.contains("Hi there!"))
        #expect(!transcript.contains("system"))
        #expect(!transcript.contains("tool"))
    }

    @Test("buildTranscript excludes assistant refusals after attachment failures")
    func transcriptExcludesAssistantRefusal() {
        let refusal = "I cannot read PDF documents..."
        let messages: [(role: String, content: String)] = [
            ("user", "Please summarize the attached PDF."),
            ("assistant", refusal),
            ("user", "I prefer concise summaries.")
        ]
        let transcript = MemoryExtractor.buildTranscript(from: messages)
        #expect(!transcript.contains(refusal))
        #expect(transcript.contains("user: I prefer concise summaries."))
        let prompt = MemoryExtractor.reviewPrompt(transcript: transcript)
        #expect(prompt.contains("Never derive memories from attachment or tool failures or troubleshooting."))
    }

    @Test("buildTranscript limits the window to the latest 16 user messages")
    func transcriptUserWindow() {
        let messages: [(role: String, content: String)] = (0..<20).flatMap { index in
            [("user", "Preference \(index)."), ("assistant", "Reply \(index).")]
        }
        let transcript = MemoryExtractor.buildTranscript(from: messages)
        let expected = (4..<20).map { "user: Preference \($0)." }.joined(separator: "\n")
        #expect(transcript == expected)
        #expect(MemoryExtractor.buildTranscript(from: [("assistant", "Hello")]).isEmpty)
    }

    @Test("buildTranscript truncates long messages")
    func transcriptTruncation() {
        let longContent = String(repeating: "a", count: MemoryExtractor.maximumMessageCharacters + 500)
        let messages: [(role: String, content: String)] = [
            ("user", longContent)
        ]
        let transcript = MemoryExtractor.buildTranscript(from: messages)
        #expect(transcript.count < MemoryExtractor.maximumMessageCharacters + 20)
        #expect(transcript.hasSuffix("…"))
    }

    @Test("parseOperations handles well-formed JSON array")
    func parseValid() {
        let content = """
        Here is my analysis:
        [{"action": "add", "content": "Prefers Swift"}, {"action": "remove", "content": "Old pref"}]
        """
        let operations = MemoryExtractor.parseOperations(from: content)
        #expect(operations.count == 2)
        #expect(operations[0] == .add("Prefers Swift"))
        #expect(operations[1] == .remove("Old pref"))
    }

    @Test("parseOperations returns empty on malformed output")
    func parseMalformed() {
        #expect(MemoryExtractor.parseOperations(from: "no JSON here").isEmpty)
        #expect(MemoryExtractor.parseOperations(from: "[broken").isEmpty)
        #expect(MemoryExtractor.parseOperations(from: "").isEmpty)
    }

    @Test("parseOperations tolerates markdown fences")
    func parseFenced() {
        let content = """
        ```json
        [{"action": "add", "content": "Test"}]
        ```
        """
        let operations = MemoryExtractor.parseOperations(from: content)
        #expect(operations.count == 1)
        #expect(operations[0] == .add("Test"))
    }

    @Test("parseOperations ignores unknown actions")
    func parseUnknownAction() {
        let content = "[{\"action\": \"merge\", \"content\": \"test\"}]" 
        #expect(MemoryExtractor.parseOperations(from: content).isEmpty)
    }

    @Test("reviewPrompt includes transcript and rules")
    func reviewPromptShape() {
        let prompt = MemoryExtractor.reviewPrompt(transcript: "user: Hello")
        #expect(prompt.contains("user: Hello"))
        #expect(prompt.contains("Return ONLY a JSON array"))
        #expect(prompt.contains("Do NOT save one-off"))
        #expect(prompt.contains("Memories are facts about the user only."))
        #expect(prompt.contains("Never save claims about the assistant's or model's abilities, limits, refusals or supported file types, even if the user repeats them."))
        #expect(prompt.contains("Never derive memories from attachment or tool failures or troubleshooting."))
    }
}

extension MemoryExtractorTests {
    @Test("parseOperations treats bare fact as implicit add")
    func parseBareFact() {
        let content = "[{\"fact\": \"User switched from pnpm to bun.\"}]"
        let operations = MemoryExtractor.parseOperations(from: content)
        #expect(operations.count == 1)
        #expect(operations[0] == .add("User switched from pnpm to bun."))
    }

    @Test("parseOperations treats bare memory as implicit add")
    func parseBareMemory() {
        let content = "[{\"memory\": \"Uses Neovim.\"}]"
        let operations = MemoryExtractor.parseOperations(from: content)
        #expect(operations.count == 1)
        #expect(operations[0] == .add("Uses Neovim."))
    }
}
