import Testing
@testable import Rapid

@MainActor
@Suite("Voice conversation")
struct VoiceConversationTests {
    @Test("It listens, waits, reads and listens again, until nothing is said")
    func turns() {
        let talk = VoiceConversation()
        var listens = 0, reads = 0
        talk.start { listens += 1 }
        talk.start { listens += 100 }
        #expect(talk.phase == .listening && listens == 1)
        talk.listeningEnded(sent: true)
        #expect(talk.phase == .waiting)
        talk.turnEnded { reads += 1 }
        #expect(talk.phase == .speaking && reads == 1)
        talk.readingEnded()
        #expect(talk.phase == .listening && listens == 2)
        talk.listeningEnded(sent: false)
        #expect(!talk.isOn)
    }

    @Test("A failed turn ends it, and nothing restarts it after the user does")
    func ending() {
        let talk = VoiceConversation()
        var listens = 0
        talk.start { listens += 1 }
        talk.listeningEnded(sent: true)
        talk.turnEnded(read: nil)
        #expect(!talk.isOn)

        talk.start { listens += 1 }
        talk.listeningEnded(sent: true)
        talk.stop()
        talk.turnEnded { Issue.record("read after the end") }
        talk.readingEnded()
        #expect(!talk.isOn && listens == 2)
    }

    @Test("Ordinary dictation, chatting and reading aloud never start one")
    func untouched() {
        let talk = VoiceConversation()
        talk.listeningEnded(sent: true)
        talk.turnEnded { Issue.record("read without a conversation") }
        talk.readingEnded()
        #expect(!talk.isOn)
    }
}
