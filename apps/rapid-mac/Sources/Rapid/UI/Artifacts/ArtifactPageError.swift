import Foundation

/// What went wrong inside a page the preview ran.
struct ArtifactPageError: Equatable, Sendable {
    /// The browser's own wording, on one line.
    let text: String
    /// Line in the page's source, when the browser knows it.
    let line: Int?
    /// A script or style sheet from the internet was blocked, which is the
    /// likely cause.
    let blockedResource: Bool

    private struct Report: Decodable {
        let text: String?
        let line: Int
        let blocked: Bool
    }

    /// Nil while the page has thrown nothing. A page that lost a library but
    /// still runs has degraded gracefully, so that alone is not an error.
    init?(report: Any?) {
        guard let json = report as? String,
              let report = try? JSONDecoder().decode(Report.self, from: Data(json.utf8)),
              let raw = report.text
        else { return nil }
        let text = raw.split(whereSeparator: { $0.isWhitespace || $0.isNewline }).joined(separator: " ")
        guard !text.isEmpty else { return nil }
        self.text = String(text.prefix(200))
        line = report.line > 0 ? report.line : nil
        blockedResource = report.blocked
    }

    var summary: String {
        guard let line else { return text }
        return String(localized: "\(text) (line \(line))")
    }

    /// The message that asks the model for a corrected page. The reader sees
    /// it in the chat like anything else they send.
    func repairPrompt(title: String) -> String {
        var parts = [String(localized: "I ran “\(title)” and it failed with this error: \(summary).")]
        if blockedResource {
            parts.append(String(localized:
                "The page also loads a file from the internet, which isn't available here."))
        }
        parts.append(String(localized:
            "Fix it and reply with the complete corrected page as one HTML file that loads nothing from the internet."))
        return parts.joined(separator: " ")
    }
}
