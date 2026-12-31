import Foundation
import Testing
@testable import Rapid

@MainActor
@Suite("Reading a reply aloud")
struct ReplySpeakerTests {
    private final class FakeEngine: ReplySpeaker.Engine {
        var spoken: [[ReplySpeechText.Passage]] = []
        var stops = 0
        var finish: (@MainActor () -> Void)?
        func speak(_ passages: [ReplySpeechText.Passage], onFinish: @escaping @MainActor () -> Void) {
            spoken.append(passages)
            finish = onFinish
        }
        func stop() { stops += 1 }
    }

    private func texts(_ reply: String) -> [String] { ReplySpeechText.passages(from: reply).map(\.text) }

    @Test("Only what makes sense to hear is read")
    func speechText() {
        #expect(texts(#"""
        ## Plan ✨

        Use **bold** and `run()` now, see [the guide](https://example.com/a/b?c=1).

        ```python
        print("not read")
        ```

        1. First
           - Nested
        2. https://www.example.org/x/y

        | Name | Size |
        | --- | --- |
        | Qwen | 9B |

        ---

        Energy $\frac{a}{b}$ with $n = 3$ items.
        """#) == [
            "Plan", "Use bold and run() now, see the guide.", "First", "Nested", "example.org",
            "Name, Size", "Qwen, 9B", "Energy with n = 3 items.",
        ])
        #expect(texts("```\ncode\n```").isEmpty)
    }

    @Test("Each part is read in its own language")
    func languages() {
        let passages = ReplySpeechText.passages(from: """
        Here is the Chinese translation of the sentence you sent me:

        今天的天气很好，我们下午一起去公园散步吧。
        """)
        #expect(passages.map(\.language) == ["en", "zh-Hans"])
        // A name on its own line follows the rest of the reply.
        let mixed = ReplySpeechText.passages(from: "推荐你先试试下面这个模型，它的速度很快。\n\nQwen 3.5")
        #expect(mixed.map(\.language) == ["zh-Hans", "zh-Hans"])
        // A quoted phrase gets a voice that can say it.
        let quoted = ReplySpeechText.passages(from: "In Chinese, people say 早上好 when they meet before noon.")
        #expect(quoted.map(\.text) == ["In Chinese, people say", "早上好", "when they meet before noon."])
        #expect(quoted.map(\.language) == ["en", "zh-Hans", "en"])
    }

    @Test("The same button stops, another reply takes over, and the end resets it")
    func toggling() {
        let engine = FakeEngine()
        let speaker = ReplySpeaker { engine }
        let first = UUID(), second = UUID()

        speaker.toggle(first, text: "One")
        #expect(speaker.messageID == first)
        speaker.toggle(first, text: "One")
        #expect(speaker.messageID == nil)
        #expect(engine.stops == 1)

        speaker.toggle(first, text: "One")
        let staleFinish = engine.finish
        speaker.toggle(second, text: "Two")
        staleFinish?()
        #expect(speaker.messageID == second)
        engine.finish?()
        #expect(speaker.messageID == nil)
        #expect(engine.spoken.map { $0.map(\.text) } == [["One"], ["One"], ["Two"]])
    }

    @Test("A reply that is only code says so instead of staying silent")
    func nothingToRead() {
        let engine = FakeEngine()
        let speaker = ReplySpeaker { engine }
        speaker.toggle(UUID(), text: "```\ncode\n```")
        #expect(engine.spoken.first?.count == 1)
    }
}
