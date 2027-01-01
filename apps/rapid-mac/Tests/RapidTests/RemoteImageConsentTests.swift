import Foundation
import Testing
@testable import Rapid

@Suite("Pictures in an answer")
@MainActor
struct RemoteImageConsentTests {
    @Test("An address that reaches another computer waits for a click", arguments: [
        "https://example.com/a.png",
        "HTTP://example.com/a.png?q=private",
        "ftp://example.com/a.png",
        "file://server/share/a.png",
        "//example.com/a.png",
    ])
    func remoteWaits(address: String) throws {
        let url = try #require(URL(string: address))
        let consent = RemoteImageConsent()
        #expect(!consent.mayLoad(url))
        consent.allow(url)
        #expect(consent.mayLoad(url))
    }

    @Test("Data in the answer and files on this Mac load by themselves", arguments: [
        "data:image/png;base64,iVBORw0KGgo=",
        "file:///tmp/a.png",
        "file://localhost/tmp/a.png",
    ])
    func localLoads(address: String) throws {
        #expect(RemoteImageConsent().mayLoad(try #require(URL(string: address))))
    }

    @Test("Loading one picture does not allow another from the same place")
    func consentIsPerAddress() throws {
        let consent = RemoteImageConsent()
        consent.allow(try #require(URL(string: "https://example.com/a.png")))
        #expect(!consent.mayLoad(try #require(URL(string: "https://example.com/a.png?q=private"))))
    }
}
