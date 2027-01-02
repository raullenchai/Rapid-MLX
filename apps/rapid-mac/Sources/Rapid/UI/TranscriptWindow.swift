import Foundation

/// The part of a conversation that currently has rows.
///
/// Every row in the transcript is laid out for real, because estimated heights
/// make "scroll to the end" miss. That cost grows with the number of rows, so
/// a long conversation opens on its most recent messages only and earlier ones
/// are added as the reader scrolls towards them. Rows are never taken away
/// while someone may be reading them.
struct TranscriptWindow: Equatable {
    /// Rows built when a conversation opens.
    static let openingRows = 12
    /// Rows added each time the reader gets close to the top.
    static let pageRows = 6
    /// Above this many rows, sending a new message starts a fresh window.
    static let trimAboveRows = 40

    /// The earliest message with a row. An identity rather than an offset, so
    /// that a new message at the end cannot push a row out at the top.
    private(set) var firstMessageID: UUID?

    /// Index of the earliest message that gets a row. An unknown anchor, which
    /// is what opening another conversation looks like, means "the most
    /// recent messages".
    func startIndex(in messages: [ChatMessage]) -> Int {
        if let firstMessageID,
           let index = messages.firstIndex(where: { $0.id == firstMessageID }) {
            return index
        }
        return Self.index(in: messages, rows: Self.openingRows, before: messages.endIndex)
    }

    /// Hold on to the current start, so it survives messages being appended.
    mutating func anchor(in messages: [ChatMessage]) {
        let start = startIndex(in: messages)
        firstMessageID = messages.indices.contains(start) ? messages[start].id : nil
    }

    /// Add one page of earlier rows.
    mutating func extend(in messages: [ChatMessage]) {
        let start = startIndex(in: messages)
        guard start > 0 else { return }
        firstMessageID = messages[
            Self.index(in: messages, rows: Self.pageRows, before: start)
        ].id
    }

    /// Go back to the most recent messages if the window has become large.
    mutating func trim(in messages: [ChatMessage]) {
        let rows = messages[startIndex(in: messages)...].count { $0.role != .tool }
        guard rows > Self.trimAboveRows else { return }
        firstMessageID = nil
        anchor(in: messages)
    }

    /// Go back to the most recent messages after the reader sent one.
    ///
    /// `count` is how many messages there were before the change, as the view
    /// was told. It can be larger than `messages`: changes that happen while a
    /// file window is open are reported after it closes, and by then another,
    /// shorter conversation may be showing.
    mutating func trim(in messages: [ChatMessage], ifSentAfter count: Int) {
        guard messages.dropFirst(count).contains(where: { $0.role == .user }) else { return }
        trim(in: messages)
    }

    /// Steps back from `end` over `rows` messages that draw a row. Tool results
    /// are shown inside the answer that asked for them, so they do not count.
    private static func index(in messages: [ChatMessage], rows: Int, before end: Int) -> Int {
        var remaining = rows
        var index = end
        while index > 0, remaining > 0 {
            index -= 1
            if messages[index].role != .tool { remaining -= 1 }
        }
        return index
    }
}
