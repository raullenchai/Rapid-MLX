import Foundation
import Testing
@testable import Rapid

@Suite("Web pages listed under a harness answer")
struct OwnerWebSourceTests {
    private func source(_ id: Int, url: String?) throws -> ChatWireSource {
        var fields: [String: String] = ["type": "source", "source_id": "\(id)", "call_id": "c", "title": "Page \(id)"]
        fields["url"] = url
        return try JSONDecoder().decode(ChatWireSource.self, from: JSONSerialization.data(withJSONObject: fields))
    }

    @Test("Cited pages are listed, or the first three when none is", arguments: [
        ("It rained [2].", ["2"]),
        ("It rained [1][4], then stopped [ 2, 5 ].", ["1", "2", "4", "5"]),
        ("昨天下雨【3】。", ["3"]),
        ("It rained.", ["1", "2", "3"]),
        ("See [the report](https://example.com/1) for more.", ["2", "3", "4"]),
        ("Out of range [9].", ["1", "2", "3"]),
    ])
    func picksSources(answer: String, expected: [String]) throws {
        let sources = try (1...5).map { try source($0, url: "https://example.com/\($0)") }
        #expect(ownerCitedSources(sources, in: answer).map(\.sourceID) == expected)
    }

    @Test("Only web addresses become links", arguments: [nil, "file:///etc/hosts", "javascript:alert(1)", "https://", "not a url"])
    func refusesOtherAddresses(url: String?) throws {
        #expect(try ownerCitedSources([source(1, url: url)], in: "See [1].").isEmpty)
    }

    @Test("They appear once the answer is finished, and keep their address")
    func appearWithTheFinishedAnswer() throws {
        let events = OwnerChatSessionTests()
        var decoder = ChatSSEDecoder()
        var reducer = ChatTurnReducer(turnID: "turn-1")
        func rows() -> [ChatMessage] {
            ownerProjectionMessages(reducer.projection, assistantID: UUID(), createdAt: Date()).filter { $0.ownerSource != nil }
        }
        let frames = [
            events.frame(#"{"type":"source","source_id":"1","call_id":"c","title":"Weather today","url":"https://example.com/w"}"#, 1),
            events.frame(#"{"type":"text.delta","part_id":"p","text":"Sunny [1]."}"#, 2),
        ]
        for frame in frames { for event in try decoder.append(frame) { _ = try reducer.apply(event) } }
        #expect(rows().isEmpty)
        for event in try decoder.append(events.frame(#"{"type":"turn.terminal","outcome":"completed"}"#, 3)) { _ = try reducer.apply(event) }
        #expect(rows().map(\.content) == ["[1] Weather today: https://example.com/w"])
        #expect(rows().first?.wireVisibility == .transcriptOnly)
    }
}
