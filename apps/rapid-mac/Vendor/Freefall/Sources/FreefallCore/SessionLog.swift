import Foundation
import os

/// A log line that knows which of its parts may be read in the system log.
/// Text written in the source is public. An interpolated value is private
/// unless the call says `public:`, so a new log call leaks nothing by default.
/// Never mark public anything that can carry typed, screen or task text, a
/// file or app name, a URL or the clipboard.
public struct LogLine: ExpressibleByStringInterpolation, Equatable, Sendable {
    struct Part: Equatable, Sendable {
        var text: String
        var isPrivate: Bool
    }

    var parts: [Part]

    public init(stringLiteral value: String) { parts = [Part(text: value, isPrivate: false)] }
    public init(stringInterpolation: StringInterpolation) { parts = stringInterpolation.parts }

    /// The whole line, for stdout, tests and the private half of the system log.
    public var text: String { parts.map(\.text).joined() }
    /// The line with every private value left out.
    public var publicText: String { parts.map { $0.isPrivate ? "…" : $0.text }.joined() }
    public var hasPrivate: Bool { parts.contains(where: \.isPrivate) }

    public struct StringInterpolation: StringInterpolationProtocol {
        var parts: [Part] = []

        public init(literalCapacity: Int, interpolationCount: Int) {}
        public mutating func appendLiteral(_ literal: String) { parts.append(Part(text: literal, isPrivate: false)) }
        public mutating func appendInterpolation<T>(_ value: T) {
            parts.append(Part(text: String(describing: value), isPrivate: true))
        }
        /// Only for values the app itself makes: numbers, its own enums,
        /// fixed strings, system error domains.
        public mutating func appendInterpolation<T>(public value: T) {
            parts.append(Part(text: String(describing: value), isPrivate: false))
        }
        /// A line built elsewhere keeps what is private in it.
        public mutating func appendInterpolation(_ line: LogLine) { parts += line.parts }
        /// An id from the wire: public only when it looks like one (`c_000000000012`).
        public mutating func appendInterpolation(id: String) {
            parts.append(Part(text: id, isPrivate: !LogLine.looksLikeID(id)))
        }
        public mutating func appendInterpolation(ids: [String]) {
            appendLiteral("[")
            for (i, id) in ids.enumerated() {
                if i > 0 { appendLiteral(", ") }
                appendInterpolation(id: id)
            }
            appendLiteral("]")
        }
    }

    static func looksLikeID(_ s: String) -> Bool {
        s.wholeMatch(of: #/[a-z]{0,8}[_-]?[0-9]{1,20}/#) != nil
    }
}

/// The app's session lines in the unified log. `NSLog` stored each one as
/// `<private>`, so no text filter found them (macOS 26.6).
///
///     /usr/bin/log show --info --predicate 'subsystem == "ai.freefall.app"'
public enum SessionLog {
    public static let subsystem = "ai.freefall.app"
    private static let logger = Logger(subsystem: subsystem, category: "session")

    /// What is written: `shown` is readable by anyone who reads the system
    /// log; `hidden` (the whole line, only when something was left out) is
    /// logged `.private`. Both have the brain URL's secrets and key shapes removed.
    public static func fields(_ line: LogLine, url: URL?) -> (shown: String, hidden: String?) {
        func scrub(_ s: String) -> String {
            url.map { BrainLaunch.scrub(s, url: $0) } ?? BrainLaunch.redact(s, secrets: [])
        }
        return (scrub(line.publicText), line.hasPrivate ? scrub(line.text) : nil)
    }

    public static func write(_ line: LogLine, url: URL? = nil) {
        let (shown, hidden) = fields(line, url: url)
        if let hidden {
            logger.notice("Freefall: \(shown, privacy: .public) | \(hidden, privacy: .private)")
        } else {
            logger.notice("Freefall: \(shown, privacy: .public)")
        }
    }
}
