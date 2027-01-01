import Foundation
import Testing
@testable import Rapid

/// Display sanitising of text that mixes bidi control characters with real RTL text.
@Suite("Quick-Ask bidi sanitisation")
struct QuickAskBidiSanitizationTests {

    /// Behavioural belt-and-braces: prove that the sanitiser
    /// applied at the render call site actually strips the exact
    /// filename-spoof payload from the bug report. The raw string
    /// is ``something\u{202E}gpj.ssfsf`` — with U+202E RIGHT-TO-
    /// LEFT OVERRIDE between ``something`` and ``gpj.ssfsf`` the
    /// SwiftUI renderer would lay out the right-hand side mirrored
    /// (``somethingfsfss.jpg``). After sanitisation the override is
    /// stripped and the visible string is ``somethinggpj.ssfsf`` —
    /// the literal byte order the user actually pasted.
    @Test("Sanitiser strips the filename-spoof payload from bug_report.md")
    func filenameSpoofPayloadStripped() {
        // U+202E RIGHT-TO-LEFT OVERRIDE between "something" and
        // "gpj.ssfsf" — would render as "somethingfsfss.jpg" on a
        // SwiftUI Text without sanitisation.
        let spoofed = "something\u{202E}gpj.ssfsf"
        let cleaned = ChatTextSanitizer.sanitizeForDisplay(spoofed)
        #expect(cleaned == "somethinggpj.ssfsf")
        #expect(!cleaned.unicodeScalars.contains { $0.value == 0x202E })
    }

    /// Pin the user RTL-preservation contract: legitimate Arabic
    /// strong characters (no bidi controls) flow through untouched.
    /// The sanitiser is bidi-control-only — it must not regress to
    /// a too-aggressive allow-list that mangles user-typed Arabic /
    /// Hebrew prompts. ``ChatTextSanitizerTests`` covers this for
    /// the sanitiser API; this test pins the contract at the Quick-
    /// Ask render call site by re-asserting against the same input
    /// shape a user would actually paste into the chord launcher.
    @Test("Legitimate Arabic prompt survives Quick-Ask sanitisation untouched")
    func legitimateArabicSurvives() {
        let prompts: [String] = [
            "مرحبا بالعالم",               // "Hello, world" in Arabic
            "كيف حالك؟",                    // "How are you?" in Arabic
            "שלום עולם",                   // Hebrew "Hello, world"
            "Mixed: hello مرحبا 你好",     // mixed LTR + RTL + CJK
            "Empty:",
        ]
        for prompt in prompts {
            #expect(
                ChatTextSanitizer.sanitizeForDisplay(prompt) == prompt,
                "Legitimate text was mangled: \(prompt)"
            )
        }
    }

    /// Mixed payload: bidi override AND legitimate Arabic in the
    /// same string. Strip the control, keep the strong characters.
    /// This is the realistic prompt-injection shape (attacker tries
    /// to hide bidi marks inside an otherwise harmless RTL reply).
    @Test("Mixed bidi-control + legitimate RTL: strip control, keep RTL")
    func mixedBidiAndRTL() {
        let mixed = "مرحبا\u{202E}.exe بالعالم"
        let cleaned = ChatTextSanitizer.sanitizeForDisplay(mixed)
        #expect(cleaned == "مرحبا.exe بالعالم")
    }
}
