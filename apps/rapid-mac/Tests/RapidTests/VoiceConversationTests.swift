import Foundation
import Testing
@testable import Rapid

@MainActor
@Suite("Voice conversation")
struct VoiceConversationTests {
    /// A chat window whose microphone, model and voice the test moves by hand.
    @MainActor
    private final class Window {
        let talk = VoiceConversation()
        var listens = 0, reads = 0, announcements = 0
        var listening = false, replying = false, reading = false, hasReply = true, takenOver = false, asking = false
        var microphoneWorks = true
        var lastSent: UUID?

        func start() {
            talk.start(.init(
                listen: { self.listens += 1; self.listening = self.microphoneWorks },
                isListening: { self.listening },
                stopListening: { self.listening = false },
                lastSent: { self.lastSent },
                isReplying: { self.replying },
                isAsking: { self.asking },
                announceQuestion: { self.announcements += 1 },
                read: {
                    guard self.hasReply else { return false }
                    self.reads += 1
                    self.reading = true
                    return true
                },
                isReading: { self.reading },
                isTakenOver: { self.takenOver }
            ))
        }

        func say() { listening = false; lastSent = UUID(); replying = true }

        func until(_ condition: () -> Bool) async throws {
            for _ in 0..<500 where !condition() { try await Task.sleep(for: .milliseconds(10)) }
            try #require(condition())
        }

        /// Up to the point where the first reply is being read.
        func reachReading() async throws {
            start()
            try await until { listens == 1 }
            say()
            try await until { talk.phase == .waiting }
            replying = false
            try await until { talk.phase == .speaking }
        }
    }

    @Test("It listens, waits, reads and listens again, until nothing is said")
    func turns() async throws {
        let window = Window()
        try await window.reachReading()
        #expect(window.reads == 1 && !window.listening)
        window.reading = false
        try await window.until { window.listens == 2 }
        // A turn shorter than one look at it still counts.
        window.say()
        window.replying = false
        try await window.until { window.reads == 2 }
        window.reading = false
        try await window.until { window.listens == 3 }
        window.listening = false
        try await window.until { !window.talk.isOn }
        #expect(window.reads == 2)
    }

    @Test("A microphone that fails at once, or a failed reply, ends it")
    func failures() async throws {
        let silent = Window()
        silent.microphoneWorks = false
        silent.start()
        try await silent.until { !silent.talk.isOn }

        let failed = Window()
        failed.hasReply = false
        failed.start()
        try await failed.until { failed.listens == 1 }
        failed.say()
        failed.replying = false
        try await failed.until { !failed.talk.isOn }
        #expect(failed.reads == 0)
    }

    @Test("Retrying an older reply while it listens closes the microphone")
    func retryWhileListening() async throws {
        let window = Window()
        window.start()
        try await window.until { window.listens == 1 }
        window.replying = true
        try await window.until { !window.talk.isOn }
        #expect(!window.listening && window.reads == 0)
    }

    @Test("Something typed during the reply is left alone, not sent with the next words")
    func typedDuringReply() async throws {
        let window = Window()
        try await window.reachReading()
        window.takenOver = true
        window.reading = false
        try await window.until { !window.talk.isOn }
        #expect(window.listens == 1)
    }

    @Test("A question on screen is announced once each time, and the reply is still read")
    func questionOnScreen() async throws {
        let window = Window()
        window.start()
        try await window.until { window.listens == 1 }
        window.say()
        try await window.until { window.talk.phase == .waiting }
        for count in 1...2 {
            window.asking = true
            try await window.until { window.announcements == count }
            try await Task.sleep(for: .milliseconds(150))
            #expect(window.announcements == count && window.reads == 0 && !window.listening)
            window.asking = false
            try await Task.sleep(for: .milliseconds(150))
        }
        window.replying = false
        try await window.until { window.talk.phase == .speaking }
        #expect(window.reads == 1 && window.announcements == 2)
        window.talk.stop()
    }

    @Test("Nothing goes on after the user ends it, and it can start again")
    func ending() async throws {
        let window = Window()
        try await window.reachReading()
        window.talk.stop()
        window.reading = false
        try await Task.sleep(for: .milliseconds(150))
        #expect(!window.talk.isOn && window.listens == 1)
        window.start()
        try await window.until { window.listens == 2 }
        #expect(window.talk.phase == .listening)
        window.talk.stop()
    }
}
