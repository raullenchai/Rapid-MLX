import Foundation

/// Draw lines (docs/draw.md), mirror of `freefall/draw.py`: shapes, ink
/// and the answer card on the overlay. They never act.
///
///     box X Y W H ["label"] | box #N          circle X Y R | circle #N
///     ellipse X Y W H | ellipse #N            line X1 Y1 X2 Y2
///     arrow X1 Y1 X2 Y2 ["label"] | arrow #N  stroke X1 Y1 X2 Y2 ...
///     step K X Y ["label"] | step K #N        label X Y "text" | label #N "text"
///     card X Y "text" | card #N "text"        text X Y "text"
///     pen X Y DX DY ...    marker X Y DX DY ...
///     erase @id | erase X Y W H               clear
///     answer "markdown" | answer #N "..." | answer X Y "..."
///
/// Options: @id, color=NAME|#RRGGBB[AA] (or a bare colour name), keep,
/// icon=NAME, width=N, speed=N|slow|normal|fast, straight.
public enum DrawShape: String, Sendable, CaseIterable {
    case box, highlight, circle, ellipse, line, arrow, stroke, step, label, card, text, pen, marker, erase, answer

    /// Shapes that also take `#N` (an element of the turn's table).
    public var takesElement: Bool {
        switch self {
        case .box, .highlight, .circle, .ellipse, .arrow, .step, .label, .card, .answer: return true
        default: return false
        }
    }
    var takesLabel: Bool { [.box, .highlight, .circle, .ellipse, .arrow, .step].contains(self) }
    var needsText: Bool { [.label, .card, .text, .answer].contains(self) }
    var takesWidth: Bool { [.line, .arrow, .stroke, .pen, .marker, .box, .highlight, .circle, .ellipse].contains(self) }
    var takesIcon: Bool { [.label, .card, .step, .answer].contains(self) }
    var paced: Bool { [.stroke, .pen, .marker].contains(self) }
    /// Ink drawn at a pace, with the companion moving along it.
    public var isInk: Bool { self == .pen || self == .marker }
}

public struct DrawSpec: Equatable, Sendable {
    public var shape: DrawShape
    /// Frame pixels as written: box/ellipse/erase X Y W H, circle X Y R,
    /// line/arrow X1 Y1 X2 Y2, stroke X1 Y1 ..., pen/marker X Y DX DY ...,
    /// step/label/card/text/answer X Y. Empty with `element` or for `answer "..."`.
    public var nums: [Int] = []
    public var element: Int?
    /// K of `step K ...`.
    public var step: Int?
    /// The label, or the text of label, card, text and answer.
    public var text: String?
    public var id: String?
    public var color: String?
    public var keep = false
    public var icon: String?
    public var width: Int?
    public var speed: Int?
    public var straight = false

    public init(shape: DrawShape, nums: [Int] = [], element: Int? = nil, step: Int? = nil, text: String? = nil,
                id: String? = nil, color: String? = nil, keep: Bool = false, icon: String? = nil, width: Int? = nil,
                speed: Int? = nil, straight: Bool = false) {
        self.shape = shape
        self.nums = nums
        self.element = element
        self.step = step
        self.text = text
        self.id = id
        self.color = color
        self.keep = keep
        self.icon = icon
        self.width = width
        self.speed = speed
        self.straight = straight
    }
}

public enum DrawLimits {
    public static let maxLabel = 120, maxText = 120, maxCard = 600, maxAnswer = 4000
    public static let maxStrokePoints = 48, maxInkMoves = 64, maxStep = 99, maxWidth = 24
    public static let minSpeed = 50, maxSpeed = 4000
    public static let speedPresets = ["slow": 300, "normal": 700, "fast": 1600]
    /// Drawings on screen at once (the oldest one not kept goes first) and kept ones.
    public static let maxOnScreen = 24, maxKept = 8
    /// Seconds a drawing stays before it fades (unless kept).
    public static let life = 6.0
    public static let colors = ["red", "orange", "yellow", "green", "mint", "teal", "cyan", "blue", "indigo", "purple",
                                "pink", "brown", "gray", "white", "black"]
}

public enum DrawParser {
    public static let verbs: Set<String> = Set(DrawShape.allCases.map(\.rawValue)).union(["clear"])
    public static let aliases: [String: String] = [
        "rect": "box", "rectangle": "box", "oval": "ellipse", "polyline": "stroke", "highlighter": "marker",
        "badge": "step", "eraser": "erase", "callout": "card",
    ]

    enum Failure: Error { case bad(String) }

    /// Split on spaces and commas outside quotes (mirror of `draw.tokens`).
    static func tokens(_ rest: String) -> [String]? {
        let s = Array(rest)
        var out: [String] = []
        var i = 0
        while true {
            while i < s.count, s[i] == " " || s[i] == "\t" || s[i] == "," || s[i] == "\n" { i += 1 }
            if i >= s.count { return out }
            if s[i] == "\"" || s[i] == "'" {
                let q = s[i]
                var j = i + 1
                var closed = false
                while j < s.count {
                    if s[j] == "\\" { j += 2; continue }
                    if s[j] == q { closed = true; break }
                    j += 1
                }
                guard closed, j < s.count else { return nil }
                out.append(String(s[i...j]))
                i = j + 1
            } else {
                var j = i
                while j < s.count, !" \t\n,\"'".contains(s[j]) { j += 1 }
                out.append(String(s[i..<j]))
                i = j
            }
        }
    }

    static func quoted(_ t: String) -> Bool {
        t.count >= 2 && (t.first == "\"" || t.first == "'") && t.last == t.first
    }

    static func number(_ t: String) -> Int? {
        guard CommandParser.isNumber(t), let d = Double(t), d >= Double(Int32.min), d <= Double(Int32.max) else { return nil }
        return Int(d.rounded(.toNearestOrEven))
    }

    static func elementRef(_ t: String) -> Int? {
        guard t.range(of: #"^#\d{1,6}$"#, options: .regularExpression) != nil else { return nil }
        return Int(t.dropFirst())
    }

    static func printable(_ s: String, allowNewlines: Bool = false) -> Bool {
        !s.unicodeScalars.contains {
            CharacterSet.controlCharacters.contains($0) && !(allowNewlines && ($0 == "\n" || $0 == "\t"))
        }
    }

    static func text(_ raw: String, _ shape: DrawShape) throws -> String {
        let t = CommandParser.unquote(raw)
        if shape == .card || shape == .answer {
            let limit = shape == .card ? DrawLimits.maxCard : DrawLimits.maxAnswer
            let s = t.trimmingCharacters(in: .whitespacesAndNewlines)
            if s.isEmpty { throw Failure.bad("\(shape.rawValue) needs text") }
            if s.count > limit { throw Failure.bad("\(shape.rawValue) text longer than \(limit) chars") }
            if !printable(s, allowNewlines: true) { throw Failure.bad("\(shape.rawValue) text has control characters") }
            let plain = stripLinks(s)
            if asksForSecret(plain) { throw Failure.bad(secretRefusal(shape)) }
            return plain
        }
        let s = t.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        let limit = shape == .text ? DrawLimits.maxText : DrawLimits.maxLabel
        if shape.needsText && s.isEmpty { throw Failure.bad("\(shape.rawValue) needs text") }
        if s.count > limit || !printable(s) {
            throw Failure.bad("\(shape.rawValue) text must be 1-\(limit) printable chars on one line")
        }
        if asksForSecret(s) { throw Failure.bad(secretRefusal(shape)) }
        return s
    }

    static func secretRefusal(_ shape: DrawShape) -> String {
        "\(shape.rawValue) text asks for a password or code: Freefall never asks for one on screen"
    }

    /// Icons a drawing may not wear (they would pass a mark off as the system's).
    public static let refusedIcons: Set<String> = ["apple.logo", "applelogo"]
    /// Lowest alpha in `#RRGGBBAA` (mirror of `draw.MIN_ALPHA`).
    public static let minAlpha = 0x40

    /// Text that asks the user for a credential (mirror of `draw._ASKS_SECRET`).
    public static func asksForSecret(_ s: String) -> Bool {
        let pattern = #"\b(?:enter|type|give|send|share|tell|provide|paste|input|write|re-?enter|confirm|submit|say|read out|"#
            + #"what(?:'s| is))\b[^.\n]{0,30}?\b(?:password|passcode|passphrase|pin|"#
            + #"(?:verification|security|one[- ]time|2fa|login|sms|authentication) code)s?\b"#
        return s.range(of: pattern, options: [.regularExpression, .caseInsensitive]) != nil
    }

    /// `[text](url)` becomes `text` and `<scheme:...>` its plain address
    /// (mirror of `draw.strip_links`): nothing on the overlay is a live link.
    public static func stripLinks(_ s: String) -> String {
        var out = s.replacingOccurrences(of: #"\[([^\]\n]*)\]\(([^)\n]*)\)"#, with: "$1", options: .regularExpression)
        out = out.replacingOccurrences(of: #"<([a-zA-Z][a-zA-Z0-9+.-]*:[^>\s]*)>"#, with: "$1", options: .regularExpression)
        return out
    }

    static func options(_ spec: inout DrawSpec, _ opts: ArraySlice<String>) throws {
        let verb = spec.shape.rawValue
        for o in opts {
            let parts = o.split(separator: "=", maxSplits: 1).map(String.init)
            let key = parts[0].lowercased(), eq = o.contains("="), value = parts.count > 1 ? parts[1] : ""
            if o.hasPrefix("@") || (key == "id" && eq) {
                let name = o.hasPrefix("@") ? String(o.dropFirst()) : value
                guard name.range(of: #"^[A-Za-z0-9_-]{1,24}$"#, options: .regularExpression) != nil else {
                    throw Failure.bad("bad id '\(o)': 1-24 letters, digits, - or _")
                }
                spec.id = name
            } else if key == "keep" && !eq {
                spec.keep = true
            } else if key == "straight" && !eq && spec.shape == .arrow {
                spec.straight = true
            } else if ((key == "color" || key == "colour") && eq) || (!eq && DrawLimits.colors.contains(key)) {
                let c = eq ? value : key
                if DrawLimits.colors.contains(c.lowercased()) {
                    spec.color = c.lowercased()
                } else if c.range(of: #"^#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$"#, options: .regularExpression) != nil {
                    if c.count == 9, let a = Int(c.suffix(2), radix: 16), a < minAlpha {
                        throw Failure.bad("color '\(c)' is nearly invisible: alpha at least \(String(format: "%02x", minAlpha))")
                    }
                    spec.color = c.lowercased()
                } else {
                    throw Failure.bad("unknown color '\(c)': use a name (red, orange, yellow, green, mint, teal...) or #RRGGBB")
                }
            } else if key == "icon" && eq && spec.shape.takesIcon {
                guard value.range(of: #"^[a-z0-9.]{1,48}$"#, options: .regularExpression) != nil else {
                    throw Failure.bad("bad icon '\(value)': an SF Symbol name like star.fill")
                }
                if refusedIcons.contains(value) {
                    throw Failure.bad("icon '\(value)' is not allowed: a drawing never wears the system's marks")
                }
                spec.icon = value
            } else if key == "width" && eq && spec.shape.takesWidth {
                guard let w = number(value), (1...DrawLimits.maxWidth).contains(w) else {
                    throw Failure.bad("width must be 1-\(DrawLimits.maxWidth)")
                }
                spec.width = w
            } else if key == "speed" && eq && spec.shape.paced {
                guard let s = DrawLimits.speedPresets[value.lowercased()] ?? number(value),
                      (DrawLimits.minSpeed...DrawLimits.maxSpeed).contains(s) else {
                    throw Failure.bad("speed must be slow, normal, fast or \(DrawLimits.minSpeed)-\(DrawLimits.maxSpeed)")
                }
                spec.speed = s
            } else {
                throw Failure.bad("unknown \(verb) option '\(o)'")
            }
        }
    }

    static let needs: [DrawShape: String] = [
        .box: "box needs X Y W H or #N", .highlight: "highlight needs X Y W H", .ellipse: "ellipse needs X Y W H or #N",
        .circle: "circle needs X Y R", .line: "line needs X1 Y1 X2 Y2", .arrow: "arrow needs X1 Y1 X2 Y2",
        .label: "label needs X Y \"text\" or #N \"text\"", .card: "card needs X Y \"text\" or #N \"text\"",
        .text: "text needs X Y \"text\"", .stroke: "stroke needs 2-48 points: X1 Y1 X2 Y2 ...",
        .pen: "pen needs X Y then moves DX DY", .marker: "marker needs X Y then moves DX DY",
        .step: "step needs K X Y or K #N", .erase: "erase needs @id or X Y W H",
        .answer: "answer needs \"text\" (answer \"...\", answer #N \"...\", answer X Y \"...\")",
    ]
    static let counts: [DrawShape: Int] = [.box: 4, .highlight: 4, .ellipse: 4, .circle: 3, .line: 4, .arrow: 4,
                                           .label: 2, .card: 2, .text: 2]

    /// One draw line (`verb` already lowercased and de-aliased). nil = prose
    /// ("Label the field"). `inBounds`: the point is inside the screenshot.
    public static func parse(verb: String, verbWord: String, rest: String, width: Int?, height: Int?,
                             inBounds: (Int, Int) -> Bool) -> ParsedLine.Result? {
        let proseOK = verbWord.first?.isUppercase == true
        func bad(_ r: String) -> ParsedLine.Result? { proseOK ? nil : .rejected(r) }
        if verb == "clear" { return rest.isEmpty ? .command(.clearInk) : nil }
        guard let shape = DrawShape(rawValue: verb) else { return nil }
        guard var toks = tokens(rest) else { return bad("unterminated quoted string") }
        if shape == .answer, let f = toks.first, f.hasPrefix(":") {
            toks[0] = String(f.dropFirst())
            if toks[0].isEmpty { toks.removeFirst() }
        }
        let first = toks.first ?? ""
        var starts = !first.isEmpty && (number(first) != nil || elementRef(first) != nil || quoted(first)
                                         || (shape == .erase && first.hasPrefix("@")))
        if shape == .answer, !toks.isEmpty, !starts, !proseOK {
            // `answer The menu is at the top` (lowercase verb): the rest is the text.
            var body = rest.trimmingCharacters(in: .whitespaces)
            if body.hasPrefix(":") { body = String(body.dropFirst()).trimmingCharacters(in: .whitespaces) }
            toks = ["\"" + body.replacingOccurrences(of: "\"", with: "\\\"") + "\""]
            starts = true
        }
        guard starts else { return nil }
        var spec = DrawSpec(shape: shape)
        var i = 0
        var nums: [Int] = []
        do {
            if shape == .step {
                guard let k = number(first) else { throw Failure.bad(needs[.step]!) }
                guard (1...DrawLimits.maxStep).contains(k) else { throw Failure.bad("step number must be 1-\(DrawLimits.maxStep)") }
                spec.step = k
                i = 1
            }
            if i < toks.count, let n = elementRef(toks[i]) {
                guard shape.takesElement else { throw Failure.bad("\(verb) takes coordinates, not #N") }
                guard (1...CommandParser.maxElementID).contains(n) else { throw Failure.bad("no element #\(n) in the table") }
                spec.element = n
                i += 1
            } else {
                while i < toks.count, let v = number(toks[i]) { nums.append(v); i += 1 }
            }
            if i < toks.count, quoted(toks[i]) {
                let t = try text(toks[i], shape)
                guard shape.takesLabel || shape.needsText else { throw Failure.bad("\(verb) takes no text") }
                spec.text = t
                i += 1
            }
            try options(&spec, toks[i...])
            if shape.needsText && spec.text == nil { throw Failure.bad(needs[shape]!) }
            if spec.element == nil {
                try geometry(&spec, nums, width: width, height: height, inBounds: inBounds)
            }
        } catch Failure.bad(let r) {
            return bad(r)
        } catch {
            return bad("bad \(verb) line")
        }
        if spec.text == "" { spec.text = nil }
        return .command(.draw(spec))
    }

    static func geometry(_ spec: inout DrawSpec, _ nums: [Int], width w: Int?, height h: Int?,
                         inBounds: (Int, Int) -> Bool) throws {
        let shape = spec.shape, verb = shape.rawValue, n = nums.count
        if let c = counts[shape] {
            guard n == c else { throw Failure.bad(needs[shape]!) }
        } else {
            switch shape {
            case .step:
                guard n == 2 else { throw Failure.bad(needs[.step]!) }
            case .stroke:
                guard n % 2 == 0, (4...2 * DrawLimits.maxStrokePoints).contains(n) else { throw Failure.bad(needs[.stroke]!) }
            case .pen, .marker:
                guard n % 2 == 0, (4...2 + 2 * DrawLimits.maxInkMoves).contains(n) else {
                    throw Failure.bad("\(verb) needs X Y then 1-\(DrawLimits.maxInkMoves) moves DX DY")
                }
            case .erase:
                if n == 0 && spec.id != nil && spec.color == nil && !spec.keep && spec.icon == nil {
                } else if n != 4 || spec.id != nil || spec.color != nil || spec.keep {
                    throw Failure.bad(needs[.erase]!)
                }
            case .answer:
                guard n == 0 || n == 2 else { throw Failure.bad(needs[.answer]!) }
            default: break
            }
        }
        switch shape {
        case .box, .highlight, .ellipse, .erase where n == 4:
            let (x, y, bw, bh) = (nums[0], nums[1], nums[2], nums[3])
            if !inBounds(x, y) { throw Failure.bad("\(verb) corner \(x),\(y) outside screenshot") }
            if bw <= 0 || bh <= 0 { throw Failure.bad("\(verb) needs positive W H") }
            if let w, let h, x + bw > w || y + bh > h { throw Failure.bad("\(verb) \(x),\(y) \(bw)x\(bh) runs outside screenshot") }
        case .circle:
            if !inBounds(nums[0], nums[1]) { throw Failure.bad("circle centre \(nums[0]),\(nums[1]) outside screenshot") }
            if nums[2] <= 0 { throw Failure.bad("circle needs a positive R") }
            if let w, let h, nums[2] > max(w, h) { throw Failure.bad("circle R larger than the screenshot") }
        case .line, .arrow:
            if !(inBounds(nums[0], nums[1]) && inBounds(nums[2], nums[3])) { throw Failure.bad("\(verb) point outside screenshot") }
            if nums[0] == nums[2] && nums[1] == nums[3] { throw Failure.bad("\(verb) needs two different points") }
        case .stroke:
            for j in stride(from: 0, to: n, by: 2) where !inBounds(nums[j], nums[j + 1]) {
                throw Failure.bad("stroke point outside screenshot")
            }
        case .pen, .marker:
            var cx = nums[0], cy = nums[1]
            if !inBounds(cx, cy) { throw Failure.bad("\(verb) start \(cx),\(cy) outside screenshot") }
            for j in stride(from: 2, to: n, by: 2) {
                cx += nums[j]
                cy += nums[j + 1]
                if !inBounds(cx, cy) { throw Failure.bad("\(verb) runs outside screenshot at \(cx),\(cy)") }
            }
        default:
            if n == 2, !inBounds(nums[0], nums[1]) { throw Failure.bad("\(verb) \(nums[0]),\(nums[1]) outside screenshot") }
        }
        spec.nums = nums
    }
}
