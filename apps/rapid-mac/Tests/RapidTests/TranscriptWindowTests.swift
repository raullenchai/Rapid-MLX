import AppKit
import SwiftUI
import Testing
@testable import Rapid

@Suite("Transcript window")
@MainActor
struct TranscriptWindowTests {
    private func chat(_ turns: Int) -> [ChatMessage] {
        (0..<turns).flatMap { turn in [
            ChatMessage(role: .user, content: "Question \(turn)"),
            ChatMessage(role: .assistant, content: "Answer \(turn)"),
        ] }
    }

    @Test("A short chat has all its rows, a long one its latest")
    func openingRows() {
        let window = TranscriptWindow()
        #expect(window.startIndex(in: []) == 0)
        #expect(window.startIndex(in: chat(3)) == 0)
        #expect(window.startIndex(in: chat(100)) == 200 - TranscriptWindow.openingRows)
    }

    @Test("Tool results do not use up rows")
    func toolResults() {
        var messages = chat(20)
        messages += (0..<30).map {
            ChatMessage(role: .tool, content: "{}", toolCallID: "call-\($0)")
        }
        let shown = messages[TranscriptWindow().startIndex(in: messages)...]
        #expect(shown.count { $0.role != .tool } == TranscriptWindow.openingRows)
    }

    @Test("New messages do not push out the first row")
    func appending() {
        var messages = chat(100)
        var window = TranscriptWindow()
        window.anchor(in: messages)
        let start = window.startIndex(in: messages)
        messages += chat(5)
        window.anchor(in: messages)
        #expect(window.startIndex(in: messages) == start)
    }

    @Test("Paging reaches the first message and stops there")
    func paging() {
        let messages = chat(20)
        var window = TranscriptWindow()
        var start = window.startIndex(in: messages)
        while start > 0 {
            window.extend(in: messages)
            let next = window.startIndex(in: messages)
            #expect(next < start)
            start = next
        }
        window.extend(in: messages)
        #expect(window.startIndex(in: messages) == 0)
    }

    @Test("Another conversation, or a removed first row, starts afresh")
    func unknownAnchor() {
        var messages = chat(100)
        var window = TranscriptWindow()
        window.anchor(in: messages)
        window.extend(in: messages)
        #expect(window.startIndex(in: chat(50)) == 100 - TranscriptWindow.openingRows)
        messages.remove(at: window.startIndex(in: messages))
        #expect(window.startIndex(in: messages) == messages.count - TranscriptWindow.openingRows)
    }

    @Test("Only a large window is trimmed")
    func trimming() {
        let messages = chat(100)
        var window = TranscriptWindow()
        window.anchor(in: messages)
        window.extend(in: messages)
        let start = window.startIndex(in: messages)
        window.trim(in: messages)
        #expect(window.startIndex(in: messages) == start)
        while window.startIndex(in: messages) > 0 { window.extend(in: messages) }
        window.trim(in: messages)
        #expect(window.startIndex(in: messages) == 200 - TranscriptWindow.openingRows)
    }

    @Test("A change reported late, after a shorter chat was opened, is harmless")
    func trimmingAfterALateReport() {
        let messages = chat(100)
        var window = TranscriptWindow()
        while window.startIndex(in: messages) > 0 { window.extend(in: messages) }
        // Reported as 201 messages becoming 202, when 200 are showing.
        window.trim(in: messages, ifSentAfter: 201)
        window.trim(in: [], ifSentAfter: 201)
        window.trim(in: messages, ifSentAfter: 200)
        #expect(window.startIndex(in: messages) == 0)
        // An answer arrived: the reader's place is kept.
        window.trim(in: messages, ifSentAfter: 199)
        #expect(window.startIndex(in: messages) == 0)
        // The reader sent a message.
        window.trim(in: messages, ifSentAfter: 198)
        #expect(window.startIndex(in: messages) == 200 - TranscriptWindow.openingRows)
    }
}

/// Runs the real probe inside a real SwiftUI scroll view, because what matters
/// is where a row ends up in the window once both have done their layout.
@Suite("Transcript window scrolling", .serialized)
@MainActor
struct TranscriptWindowScrollTests {
    @MainActor @Observable
    final class Model {
        var first: Int
        var last = 60
        var pinned = true
        var streaming = false
        /// Height of the row being written, at the very end.
        var tail: CGFloat = 0
        /// Rows reach their final height a little after they appear.
        var settlesLate = false
        let marks = TranscriptRowMarks()
        let ids = (0..<200).map { _ in UUID() }
        var loads = 0
        init(first: Int) { self.first = first }
    }

    private struct Marker: NSViewRepresentable {
        let index: Int
        func makeNSView(context: Context) -> NSView {
            let view = NSView()
            view.identifier = NSUserInterfaceItemIdentifier("row-\(index)")
            return view
        }
        func updateNSView(_ nsView: NSView, context: Context) {}
    }

    private struct Row: View {
        let index: Int
        let settlesLate: Bool
        @State private var extra: CGFloat = 0
        var body: some View {
            Marker(index: index)
                .frame(height: CGFloat(60 + index % 7 * 25) + extra)
                .task {
                    guard settlesLate else { return }
                    for _ in 0..<3 {
                        try? await Task.sleep(for: .milliseconds(25))
                        extra += 17
                    }
                }
        }
    }

    private struct Transcript: View {
        @Bindable var model: Model
        var body: some View {
            ScrollView {
                VStack(spacing: 8) {
                    ForEach(model.first..<model.last, id: \.self) { index in
                        Row(index: index, settlesLate: model.settlesLate)
                            .background(alignment: .top) {
                                TranscriptRowMark(marks: model.marks)
                                    .frame(height: 1)
                            }
                    }
                    Color.clear.frame(height: model.tail)
                }
                .frame(maxWidth: .infinity)
                .background(TranscriptScrollPositionProbe(
                    isPinnedToBottom: $model.pinned,
                    bottomResumeSlack: 24,
                    isStreaming: model.streaming,
                    earlierRows: .init(
                        firstRowID: model.ids[model.first], available: model.first > 0,
                        marks: model.marks
                    ) {
                        model.loads += 1
                        model.first = max(0, model.first - 6)
                    }
                ))
            }
        }
    }

    private struct Fixture {
        let model: Model
        let window: NSWindow
        let scrollView: NSScrollView

        @MainActor
        func y(ofRow index: Int) -> CGFloat? {
            func find(_ view: NSView) -> NSView? {
                if view.identifier?.rawValue == "row-\(index)" { return view }
                return view.subviews.lazy.compactMap(find).first
            }
            return find(scrollView).map { $0.convert($0.bounds, to: nil).maxY }
        }
    }

    private func mount(first: Int) async throws -> Fixture {
        let model = Model(first: first)
        let host = NSHostingView(rootView: Transcript(model: model))
        let window = NSWindow(
            contentRect: NSRect(x: -3_000, y: -3_000, width: 500, height: 500),
            styleMask: [.borderless], backing: .buffered, defer: false
        )
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.orderFrontRegardless()
        host.layoutSubtreeIfNeeded()
        func find(_ view: NSView) -> NSScrollView? {
            (view as? NSScrollView) ?? view.subviews.lazy.compactMap(find).first
        }
        let fixture = Fixture(
            model: model, window: window, scrollView: try #require(find(host))
        )
        try await Task.sleep(for: .milliseconds(300))
        return fixture
    }

    private func scroll(_ fixture: Fixture, to y: CGFloat) {
        fixture.scrollView.contentView.scroll(to: NSPoint(x: 0, y: y))
        fixture.scrollView.reflectScrolledClipView(fixture.scrollView.contentView)
    }

    @Test("Scrolling towards the top adds rows without moving the text")
    func keepsReadingPosition() async throws {
        let fixture = try await mount(first: 40)
        defer { fixture.window.close() }
        let model = fixture.model
        #expect(model.first == 40, "a filled viewport needs no more rows")
        #expect(model.pinned)

        scroll(fixture, to: 300)
        let row = 43
        let before = try #require(fixture.y(ofRow: row))
        // Every turn of the run loop is a chance to show a misplaced frame.
        for _ in 0..<60 {
            try await Task.sleep(for: .milliseconds(5))
            fixture.window.contentView?.layoutSubtreeIfNeeded()
            #expect(abs(try #require(fixture.y(ofRow: row)) - before) < 1)
        }
        #expect(model.first < 40)
        #expect(!model.pinned)
    }

    @Test("Text stays put while an answer grows below and new rows settle above")
    func keepsReadingPositionWhileStreaming() async throws {
        let fixture = try await mount(first: 40)
        defer { fixture.window.close() }
        let model = fixture.model
        model.settlesLate = true
        model.streaming = true
        scroll(fixture, to: 300)
        model.pinned = false
        let before = try #require(fixture.y(ofRow: 43))
        for _ in 0..<80 {
            model.tail += 9
            try await Task.sleep(for: .milliseconds(5))
            fixture.window.contentView?.layoutSubtreeIfNeeded()
            #expect(abs(try #require(fixture.y(ofRow: 43)) - before) < 1)
        }
        #expect(model.first < 40)
    }

    @Test("The reader can get to the very first row")
    func reachesTop() async throws {
        let fixture = try await mount(first: 40)
        defer { fixture.window.close() }
        for _ in 0..<40 where fixture.model.first > 0 {
            scroll(fixture, to: 0)
            try await Task.sleep(for: .milliseconds(30))
        }
        #expect(fixture.model.first == 0)
        let loads = fixture.model.loads
        scroll(fixture, to: 0)
        try await Task.sleep(for: .milliseconds(50))
        #expect(fixture.model.loads == loads)
    }

    @Test("Rows that do not fill the viewport bring in more, still at the bottom")
    func fillsViewport() async throws {
        let fixture = try await mount(first: 58)
        defer { fixture.window.close() }
        #expect(fixture.model.first < 58)
        #expect(fixture.model.pinned)
        let clip = fixture.scrollView.contentView.bounds
        let document = try #require(fixture.scrollView.documentView)
        #expect(abs(document.bounds.maxY - clip.maxY) < 1)
    }

    @Test("Trimming rows while at the bottom leaves the last row in place")
    func trimsInPlace() async throws {
        let fixture = try await mount(first: 0)
        defer { fixture.window.close() }
        let before = try #require(fixture.y(ofRow: 59))
        fixture.model.first = 45
        for _ in 0..<20 {
            try await Task.sleep(for: .milliseconds(5))
            fixture.window.contentView?.layoutSubtreeIfNeeded()
            #expect(abs(try #require(fixture.y(ofRow: 59)) - before) < 1)
        }
        #expect(fixture.model.pinned)
    }
}
