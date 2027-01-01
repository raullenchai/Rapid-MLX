import Foundation
import Testing
@testable import Rapid

/// Display sanitising of assistant text that carries bidi control characters.
@Suite("ChatView assistant-content bidi sanitisation")
struct ChatViewAssistantContentBidiTests {

    // MARK: - Behavioural pins (cycle-10 F-10-4 payload)

    /// The exact payload cycle-10 F-10-4 documented: a hostile
    /// assistant ``content`` containing ``"Click ‮gpj.eraclip.com"``
    /// (where ``‮`` is U+202E RIGHT-TO-LEFT OVERRIDE). Without the
    /// sanitiser SwiftUI's text layout would render the URL portion
    /// mirrored. After sanitisation the override is stripped and the
    /// rendered string is the literal byte order.
    @Test("Cycle-10 F-10-4 payload: assistant content with U+202E URL spoof is neutralised")
    func cycle10F104PayloadNeutralised() {
        // U+202E between "Click " and "gpj.eraclip.com" — would
        // render as "Click moc.pilcare.jpg" without sanitisation.
        let echoed = "Click \u{202E}gpj.eraclip.com"
        let cleaned = ChatTextSanitizer.sanitizeForDisplay(echoed)
        #expect(cleaned == "Click gpj.eraclip.com")
        #expect(!cleaned.unicodeScalars.contains { $0.value == 0x202E })
    }

    /// Tool-result variant of the same payload: a malicious tool
    /// emits a result body containing ``U+202E`` followed by a
    /// spoofed filename. The ``ToolCallChip`` result body Text(...)
    /// call must neutralise it.
    @Test("Cycle-10 F-10-4 tool-result variant: U+202E in r.content is neutralised")
    func cycle10F104ToolResultVariantNeutralised() {
        let toolResult = "Saved as report\u{202E}fdp.exe"
        let cleaned = ChatTextSanitizer.sanitizeForDisplay(toolResult)
        #expect(cleaned == "Saved as reportfdp.exe")
        #expect(!cleaned.unicodeScalars.contains { $0.value == 0x202E })
    }

    /// Streaming delta variant: a chunk that splits the payload
    /// mid-stream — e.g. coalescer flush #1 ends with ``"Click "`` and
    /// flush #2 begins with ``"\u{202E}gpj.eraclip.com"``. The memo
    /// path must produce the same final sanitised string as a single
    /// full-buffer ``sanitizeForDisplay`` call. This pins the
    /// streaming hot path's delta-safety invariant (the ``Memo``
    /// docstring depends on ``sanitize(a + b) == sanitize(a) +
    /// sanitize(b)``).
    @MainActor
    @Test("Streaming delta variant: chunked U+202E payload sanitises identically to one-shot")
    func cycle10F104StreamingDeltaInvariant() {
        let memo = ChatTextSanitizer.Memo()
        let chunk1 = "Click "
        let chunk2 = "\u{202E}gpj.eraclip.com"
        let combined = chunk1 + chunk2

        // Simulate the streaming buffer growing: first flush, then
        // the second flush appends the rest.
        let afterChunk1 = memo.sanitised(chunk1)
        let afterChunk2 = memo.sanitised(combined)

        let oneShot = ChatTextSanitizer.sanitizeForDisplay(combined)
        #expect(afterChunk2 == oneShot)
        #expect(afterChunk2 == "Click gpj.eraclip.com")
        // Intermediate flush also produced a sanitised value (no
        // partial leak).
        #expect(!afterChunk1.unicodeScalars.contains { $0.value == 0x202E })
    }

    /// Cross-codepoint sweep: the cycle-10 finding called out
    /// ``U+202E`` specifically, but the same render path needs to
    /// neutralise every bidi-affecting codepoint in the sanitiser's
    /// strip list. This re-asserts the contract at the render-site
    /// level — ``ChatTextSanitizerTests`` already pins the function;
    /// here we pin that an attacker switching to a sibling
    /// codepoint (``U+202D`` LRO, ``U+2066`` LRI, etc.) gets the
    /// same neutralisation.
    @Test("Every bidi-affecting codepoint round-tripped via the sanitizer is stripped")
    func allBidiCodepointsNeutralisedAtRenderSite() {
        let bidiCodepoints: [UInt32] = [
            0x061C,                                  // ARABIC LETTER MARK
            0x200E, 0x200F,                          // LRM / RLM
            0x202A, 0x202B, 0x202C, 0x202D, 0x202E,  // LRE / RLE / PDF / LRO / RLO
            0x2066, 0x2067, 0x2068, 0x2069,          // LRI / RLI / FSI / PDI
        ]
        for cp in bidiCodepoints {
            let scalar = UnicodeScalar(cp)!
            let payload = "prefix\(scalar)suffix"
            let cleaned = ChatTextSanitizer.sanitizeForDisplay(payload)
            // Codex PR-#329 round 4 MAJOR: loop-body assertions ->
            // ``Issue.record`` so swift-testing 0.99 cannot drop
            // a per-codepoint failure silently.
            if cleaned != "prefixsuffix" {
                Issue.record(
                    "Codepoint U+\(String(cp, radix: 16, uppercase: true)) leaked through render-site sanitiser. Got: '\(cleaned)'"
                )
            }
            if cleaned.unicodeScalars.contains(where: { $0.value == cp }) {
                Issue.record(
                    "Codepoint U+\(String(cp, radix: 16, uppercase: true)) survived render-site sanitiser."
                )
            }
        }
    }
}
