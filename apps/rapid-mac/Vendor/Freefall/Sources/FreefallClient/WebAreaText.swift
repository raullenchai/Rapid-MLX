import ApplicationServices
import Foundation

/// The text of Mail's compose body, which its AXValue does not hold: Mail
/// reports "" there while the body shows what was typed (a probe on a test
/// Mac: AXValue empty, no AXNumberOfCharacters, the typed text in the area's
/// text-marker range and in an AXStaticText under it). Every line typed into
/// the body failed with typed_text_not_seen (cases mail-004, mail-005).
///
/// Read only for the check after typing: never logged, never reported, never
/// sent to the brain. Only for the compose body (`MailComposeBody`), which
/// holds no password field; a web area in any other app is not read this way,
/// as the text of a whole page could take in one.
enum WebAreaText {
    /// Elements read at most while gathering static texts.
    static let searchLimit = 300

    /// Through WebKit's text markers, else the static texts under the area;
    /// nil when neither reads.
    static func read(_ area: AXNode) -> String? {
        markerText(area.element) ?? staticText(area, role: { $0.role }, value: { $0.value }, children: { $0.children })
    }

    /// The string of the area's whole text-marker range.
    static func markerText(_ area: AXUIElement) -> String? {
        var range: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(area, "AXTextMarkerRangeForUIElement" as CFString, area, &range) == .success,
              let range
        else { return nil }
        var out: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(area, "AXStringForTextMarkerRange" as CFString, range, &out) == .success
        else { return nil }
        if let s = out as? String { return s }
        return (out as? NSAttributedString)?.string
    }

    /// The values of the AXStaticText elements under `root`, in document
    /// order (depth first, at most `limit` elements), joined; nil when it
    /// has none.
    static func staticText<N>(_ root: N, role: (N) -> String, value: (N) -> String?, children: (N) -> [N],
                              limit: Int = searchLimit) -> String?
    {
        var stack = [root]
        var seen = 0
        var parts: [String] = []
        while let n = stack.popLast(), seen < limit {
            seen += 1
            if role(n) == "AXStaticText" {
                if let v = value(n) { parts.append(v) }
                continue
            }
            stack += children(n).reversed()
        }
        return parts.isEmpty ? nil : parts.joined()
    }
}
