import Foundation

/// Line-command grammar, mirror of `freefall/commands.py`.
///
///     move X Y            click X Y [left|right|middle] [xN]     double X Y
///     drag X1 Y1 X2 Y2    scroll X Y DX DY                        type "text"
///     press KEY[+KEY]     hold KEY | release KEY                  wait MS
///     hold mouse [left|right|middle] | release mouse
///     inspect X Y W H     say "short spoken reply"                done "summary"
///     task add "..." | task activate ID | task done ID | note "..."
///     press #N | click #N    type #N "text"    focus #N   (element N of the
///                                                         ax.elements table)
///     open "Safari" | open "Downloads"   (open an app or a folder, see OpenTarget)
///     point X Y ["label"] | point #N ["label"]           (show, never act)
///     circle X Y R    arrow X1 Y1 X2 Y2    highlight X Y W H    clear
///     box, ellipse, line, stroke, step, label, card, text, pen, marker,
///     erase, answer                                       (drawings and the
///                                                          answer card, see
///                                                          Draw.swift; `ink `
///                                                          prefix accepted)
///
/// Lenient like the Python parser: bullets, numbering, backticks, commas,
/// `click(10, 20)` and smart quotes are accepted; prose returns nil.
public enum MouseButton: String, Codable, Sendable { case left, right, middle }

public enum Command: Equatable, Sendable {
    case move(x: Int, y: Int)
    case click(x: Int, y: Int, button: MouseButton, count: Int)
    case double(x: Int, y: Int)
    case drag(x1: Int, y1: Int, x2: Int, y2: Int)
    case scroll(x: Int, y: Int, dx: Int, dy: Int)
    case type(text: String)
    case press(keys: [String])
    case hold(key: String)
    case release(key: String)  // "all" releases everything
    case holdMouse(button: MouseButton)
    case releaseMouse
    case wait(ms: Int)
    /// Semantic wait: wait until visible non-secure text appears or disappears
    /// on screen (bounded timeout, max 5000 ms). Never acts; Guide-safe.
    case waitFor(text: String, ms: Int)
    case waitGone(text: String, ms: Int)
    case inspect(x: Int, y: Int, w: Int, h: Int)
    case say(text: String)
    case done(text: String)
    case note(text: String)
    case taskAdd(text: String)
    case taskActivate(id: Int)
    case taskDone(id: Int)
    /// Act on element `n` of the table named in the wire command (no coordinates).
    case pressElement(n: Int)
    case typeElement(n: Int, text: String)
    case focusElement(n: Int)
    /// Open (or bring forward) an app, or open a folder, by name. No OS events,
    /// but it acts: refused in Guide.
    case open(target: String)
    case menu([String])
    /// Copy that part of the screenshot to the clipboard as a picture. The
    /// brain cuts it from the frame and sends it with the command; the client
    /// only writes the clipboard. No OS events, but it acts: refused in Guide.
    case copyRegion(x: Int, y: Int, w: Int, h: Int)
    /// Guide: fly the pointer overlay to a place and show a label. Never acts.
    case pointAt(x: Int, y: Int, label: String)
    case pointElement(n: Int, label: String)
    /// A drawing, ink or the answer card on the overlay (Draw.swift). Never acts.
    case draw(DrawSpec)
    case clearInk

    /// The element id for element commands.
    public var element: Int? {
        switch self {
        case .pressElement(let n), .typeElement(let n, _), .focusElement(let n), .pointElement(let n, _): return n
        case .draw(let d): return d.element
        default: return nil
        }
    }

    /// What Guide mode lets through: speech, notes, waits, a look, points and
    /// ink. Everything else would post input or change the app and is refused
    /// there. A case added later is refused until it is listed here.
    public var isGuideSafe: Bool {
        switch self {
        case .say, .done, .note, .taskAdd, .taskActivate, .taskDone, .wait, .waitFor, .waitGone, .inspect,
             .pointAt, .pointElement, .draw, .clearInk:
            return true
        default:
            return false
        }
    }

    /// Point and ink lines: drawn on the overlay, nothing else.
    public var isShow: Bool {
        switch self {
        case .pointAt, .pointElement, .draw, .clearInk: return true
        default: return false
        }
    }

    public var verb: String {
        switch self {
        case .move: return "move"
        case .click: return "click"
        case .double: return "double"
        case .drag: return "drag"
        case .scroll: return "scroll"
        case .type: return "type"
        case .press: return "press"
        case .hold, .holdMouse: return "hold"
        case .release, .releaseMouse: return "release"
        case .wait: return "wait"
        case .waitFor: return "wait_for"
        case .waitGone: return "wait_gone"
        case .inspect: return "inspect"
        case .say: return "say"
        case .done: return "done"
        case .note: return "note"
        case .taskAdd, .taskActivate, .taskDone: return "task"
        case .pressElement: return "press"
        case .typeElement: return "type"
        case .focusElement: return "focus"
        case .open: return "open"
        case .menu: return "menu"
        case .copyRegion: return "copy"
        case .pointAt, .pointElement: return "point"
        case .draw(let d): return d.shape.rawValue
        case .clearInk: return "clear"
        }
    }

    /// Commands that change the outside world.
    public var isMutating: Bool { ["click", "double", "drag", "type", "press", "hold", "scroll", "focus", "open", "menu", "copy"].contains(verb) }

    /// The screenshot point a pointer command acts on (first point for drag).
    public var point: (x: Int, y: Int)? {
        switch self {
        case .move(let x, let y), .click(let x, let y, _, _), .double(let x, let y), .scroll(let x, let y, _, _):
            return (x, y)
        case .drag(let x1, let y1, _, _): return (x1, y1)
        case .inspect(let x, let y, let w, let h): return (x + w / 2, y + h / 2)
        case .pointAt(let x, let y, _): return (x, y)
        default: return nil
        }
    }
}

public struct ParsedLine: Equatable, Sendable {
    public var raw: String
    public var index: Int
    public var result: Result
    public enum Result: Equatable, Sendable {
        case command(Command)
        case rejected(String)
    }
    public var command: Command? { if case .command(let c) = result { return c }; return nil }
}

public enum CommandParser {
    public static let maxWaitMs = 10_000
    public static let maxSemanticWaitMs = 5_000
    public static let maxWaitTextChars = 120
    public static let maxTypeChars = 2_000
    static let inkVerbs: Set<String> = DrawParser.verbs
    static let verbs: Set<String> = Set([
        "move", "click", "double", "drag", "scroll", "type", "press", "hold", "release",
        "wait", "wait_for", "wait_gone", "inspect", "say", "done", "task", "note", "focus", "open", "menu", "point", "ink", "copy",
    ]).union(inkVerbs)
    public static let maxElementID = 100_000
    public static let maxOpenChars = 200
    public static let maxLabelChars = 120
    static let verbAliases: [String: String] = [
        "doubleclick": "double", "double_click": "double", "dblclick": "double",
        "rightclick": "click", "right_click": "click", "mouse_move": "move", "hover": "move",
        "key": "press", "hotkey": "press", "keypress": "press", "sleep": "wait",
        "finish": "done", "write": "type",
    ].merging(DrawParser.aliases) { a, _ in a }
    static let stringVerbs: Set<String> = ["type", "say", "done", "note", "open", "menu"]

    static func unquote(_ text: String) -> String {
        let s = text.trimmingCharacters(in: .whitespaces)
        guard s.count >= 2, let f = s.first, f == s.last, f == "\"" || f == "'" else { return s }
        let inner = Array(s.dropFirst().dropLast())
        var out = ""
        var i = 0
        while i < inner.count {
            let ch = inner[i]
            if ch == "\\", i + 1 < inner.count {
                let n = inner[i + 1]
                switch n {
                case "n": out.append("\n")
                case "t": out.append("\t")
                case "\"", "'", "\\": out.append(n)
                default: out.append("\\"); out.append(n)
                }
                i += 2
                continue
            }
            out.append(ch)
            i += 1
        }
        return out
    }

    static func clean(_ line: String) -> String {
        var s = line
        for (a, b) in [("“", "\""), ("”", "\""), ("„", "\""), ("‘", "'"), ("’", "'")] {
            s = s.replacingOccurrences(of: a, with: b)
        }
        s = s.trimmingCharacters(in: .whitespaces)
        // strip one prefix: bullets, "1." / "1)", or backticks
        if let r = s.range(of: #"^(?:[-*•>]+\s*|\d+[.)]\s+|`+)"#, options: .regularExpression) {
            s.removeSubrange(r)
        }
        while s.hasSuffix("`") { s.removeLast() }
        s = s.trimmingCharacters(in: .whitespaces)
        // click(10, 20) -> click 10, 20
        if let r = s.range(of: #"^([A-Za-z_]+)\((.*)\)\s*;?$"#, options: .regularExpression), r == s.startIndex..<s.endIndex,
            let open = s.firstIndex(of: "("), let close = s.lastIndex(of: ")")
        {
            s = String(s[..<open]) + " " + String(s[s.index(after: open)..<close])
        }
        return s
    }

    static func isNumber(_ t: String) -> Bool {
        t.range(of: #"^-?\d+(?:\.\d+)?$"#, options: .regularExpression) != nil
    }

    static func nums(_ tokens: [String], _ n: Int) -> [Int]? {
        guard tokens.count >= n else { return nil }
        var out: [Int] = []
        for t in tokens.prefix(n) {
            guard isNumber(t), let d = Double(t),
                  d >= Double(Int32.min), d <= Double(Int32.max) else { return nil }
            out.append(Int(d.rounded(.toNearestOrEven)))
        }
        return out
    }

    /// Parse one line. nil for blank lines, comments and prose.
    public static func parse(_ line: String, width: Int? = nil, height: Int? = nil, index: Int = 0) -> ParsedLine? {
        let s = clean(line)
        if s.isEmpty || s.hasPrefix("#") || s.hasPrefix("//") { return nil }
        guard let vr = s.range(of: #"^[A-Za-z_]+"#, options: .regularExpression) else { return nil }
        let verbWord = String(s[vr])
        var rest = String(s[vr.upperBound...]).trimmingCharacters(in: .whitespaces)
        // \b after verb: next char must not be a word char
        if let next = s[vr.upperBound...].first, next.isNumber { return nil }
        let verbRaw = verbWord.lowercased()
        var verb = verbAliases[verbRaw] ?? verbRaw
        guard verbs.contains(verb) else { return nil }

        func ok(_ c: Command) -> ParsedLine { ParsedLine(raw: s, index: index, result: .command(c)) }
        func bad(_ r: String) -> ParsedLine { ParsedLine(raw: s, index: index, result: .rejected(r)) }
        func inBounds(_ x: Int, _ y: Int) -> Bool {
            guard let w = width, let h = height else { return x >= 0 && y >= 0 }
            return x >= 0 && x < w && y >= 0 && y < h
        }

        if verb == "ink" {
            let sub = rest.range(of: #"^[A-Za-z_]+"#, options: .regularExpression)
            let subVerb = sub.map { DrawParser.aliases[rest[$0].lowercased()] ?? rest[$0].lowercased() } ?? ""
            guard let sr = sub, inkVerbs.contains(subVerb),
                  rest[sr.upperBound...].first.map({ !$0.isNumber && !$0.isLetter }) ?? true
            else {
                return verbWord.first?.isUppercase == true ? nil : bad("ink needs a shape: box, circle, arrow, line, pen, clear...")
            }
            verb = subVerb
            rest = String(rest[sr.upperBound...]).trimmingCharacters(in: .whitespaces)
        }

        if verb == "focus" || (["press", "click", "type", "point"].contains(verb) && rest.hasPrefix("#")) {
            return element(verb: verb, verbRaw: verbRaw, verbWord: verbWord, rest: rest, ok: ok, bad: bad)
        }

        if verb == "point" {
            // `point X Y "label"`. The brain's pointer lane (`point "..."`)
            // never reaches the client.
            guard let m = rest.range(of: #"^-?\d+(?:\.\d+)?[\s,]+-?\d+(?:\.\d+)?"#, options: .regularExpression) else {
                return verbWord.first?.isUppercase == true ? nil : bad("point needs X Y or #N")
            }
            let parts = rest[m].split(whereSeparator: { $0 == " " || $0 == "," || $0 == "\t" }).map(String.init)
            guard let xy = nums(parts, 2) else { return bad("point needs X Y") }
            if !inBounds(xy[0], xy[1]) { return bad("point \(xy[0]),\(xy[1]) outside screenshot") }
            guard let label = label(String(rest[m.upperBound...])) else {
                return bad("point X Y takes an optional quoted label: point X Y \"label\"")
            }
            return ok(.pointAt(x: xy[0], y: xy[1], label: label))
        }

        if inkVerbs.contains(verb) {
            let word = verbRaw == "ink" ? "ink" : verbWord
            return DrawParser.parse(verb: verb, verbWord: word, rest: rest, width: width, height: height, inBounds: inBounds)
                .map { ParsedLine(raw: s, index: index, result: $0) }
        }

        if stringVerbs.contains(verb) {
            var r = rest
            let quoted = r.count >= 2 && (r.first == "\"" || r.first == "'") && r.last == r.first
            if !quoted, verbWord.first?.isUppercase == true { return nil }
            if r.hasPrefix(":") { r = String(r.dropFirst()).trimmingCharacters(in: .whitespaces) }
            let text = unquote(r)
            switch verb {
            case "type":
                if text.isEmpty { return bad("type needs text") }
                if text.count > maxTypeChars { return bad("type text longer than \(maxTypeChars) chars") }
                return ok(.type(text: text))
            case "menu":
                let parts = text.components(separatedBy: ">").map { $0.trimmingCharacters(in: .whitespaces) }
                guard quoted, text.unicodeScalars.count <= 200, (2...3).contains(parts.count),
                      parts.allSatisfy({ !$0.isEmpty }), text.rangeOfCharacter(from: .controlCharacters) == nil else {
                    return bad("menu needs a quoted path of 2 or 3 titles (up to 200 printable chars)")
                }
                return ok(.menu(parts))
            case "open":
                let printable = !text.unicodeScalars.contains { CharacterSet.controlCharacters.contains($0) }
                guard !text.trimmingCharacters(in: .whitespaces).isEmpty, text.count <= maxOpenChars, printable else {
                    return bad("open needs an app or folder name (1-\(maxOpenChars) printable chars)")
                }
                return ok(.open(target: text))
            case "say": return ok(.say(text: text))
            case "done": return ok(.done(text: text))
            default: return ok(.note(text: text))
            }
        }

        let tokens = rest.split(whereSeparator: { $0 == " " || $0 == "," || $0 == "\t" }).map(String.init)
        let firstIsNum = tokens.first.map { $0.range(of: #"^-?\d"#, options: .regularExpression) != nil } ?? false

        switch verb {
        case "move", "double":
            guard let xy = nums(tokens, 2) else { return firstIsNum ? bad("\(verb) needs X Y") : nil }
            if !inBounds(xy[0], xy[1]) { return bad("point \(xy[0]),\(xy[1]) outside screenshot") }
            return ok(verb == "move" ? .move(x: xy[0], y: xy[1]) : .double(x: xy[0], y: xy[1]))
        case "click":
            guard let xy = nums(tokens, 2) else { return firstIsNum ? bad("click needs X Y") : nil }
            if !inBounds(xy[0], xy[1]) { return bad("point \(xy[0]),\(xy[1]) outside screenshot") }
            var button: MouseButton = (verbRaw == "rightclick" || verbRaw == "right_click") ? .right : .left
            var count = 1
            for t in tokens.dropFirst(2) {
                let tl = t.lowercased()
                if let b = MouseButton(rawValue: tl) {
                    button = b
                } else if tl.range(of: #"^x\d+$"#, options: .regularExpression) != nil, let n = Int(tl.dropFirst()) {
                    count = n
                } else {
                    return bad("unknown click option '\(t)'")
                }
            }
            if !(1...3).contains(count) { return bad("click count must be 1-3") }
            return ok(.click(x: xy[0], y: xy[1], button: button, count: count))
        case "drag":
            guard let v = nums(tokens, 4) else { return bad("drag needs X1 Y1 X2 Y2") }
            if !(inBounds(v[0], v[1]) && inBounds(v[2], v[3])) { return bad("drag point outside screenshot") }
            return ok(.drag(x1: v[0], y1: v[1], x2: v[2], y2: v[3]))
        case "scroll":
            guard let v = nums(tokens, 4) else { return bad("scroll needs X Y DX DY") }
            if !inBounds(v[0], v[1]) { return bad("scroll point outside screenshot") }
            return ok(.scroll(x: v[0], y: v[1], dx: v[2], dy: v[3]))
        case "inspect":
            guard let v = nums(tokens, 4) else { return bad("inspect needs X Y W H") }
            if v[2] <= 0 || v[3] <= 0 { return bad("inspect needs positive W H") }
            return ok(.inspect(x: v[0], y: v[1], w: v[2], h: v[3]))
        case "copy":
            guard let v = nums(tokens, 4) else { return bad("copy needs X Y W H") }
            if v[2] < 8 || v[3] < 8 { return bad("copy needs W and H of at least 8") }
            if !inBounds(v[0], v[1]) { return bad("copy region starts outside screenshot") }
            return ok(.copyRegion(x: v[0], y: v[1], w: v[2], h: v[3]))
        case "press":
            guard let first = tokens.first else { return bad("press needs KEY[+KEY]") }
            let combo = rest.contains("+") ? Keys.parseCombo(rest.replacingOccurrences(of: " ", with: "")) : Keys.parseCombo(first)
            guard let keys = combo else { return bad("unknown key in '\(rest)'") }
            return ok(.press(keys: keys))
        case "hold", "release":
            guard let first = tokens.first else { return bad("\(verb) needs KEY") }
            if first.lowercased() == "mouse" {
                if verb == "release" { return ok(.releaseMouse) }
                let b = tokens.count > 1 ? tokens[1].lowercased() : "left"
                guard let button = MouseButton(rawValue: b) else { return bad("unknown mouse button '\(tokens[1])'") }
                return ok(.holdMouse(button: button))
            }
            if verb == "release", first.lowercased() == "all" { return ok(.release(key: "all")) }
            guard let key = Keys.normalize(first) else { return bad("unknown key '\(first)'") }
            return ok(verb == "hold" ? .hold(key: key) : .release(key: key))
        case "wait":
            guard let v = nums(tokens, 1) else { return bad("wait needs MS") }
            if !(0...maxWaitMs).contains(v[0]) { return bad("wait must be 0-\(maxWaitMs) ms") }
            return ok(.wait(ms: v[0]))
        case "wait_for", "wait_gone":
            return semanticWait(verb: verb, verbWord: verbWord, rest: rest, ok: ok, bad: bad)
        case "task":
            let parts = rest.split(separator: " ", maxSplits: 1).map(String.init)
            let sub = parts.first?.lowercased() ?? ""
            let tail = parts.count > 1 ? parts[1] : ""
            switch sub {
            case "add":
                let text = unquote(tail)
                if text.isEmpty { return bad("task add needs text") }
                return ok(.taskAdd(text: text))
            case "activate", "done":
                let tid = tail.trimmingCharacters(in: .whitespaces).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                guard let id = Int(tid), id >= 0 else { return bad("task \(sub) needs a numeric ID") }
                return ok(sub == "activate" ? .taskActivate(id: id) : .taskDone(id: id))
            default:
                return bad("task needs add|activate|done")
            }
        default:
            return nil
        }
    }
}

extension CommandParser {
    /// `wait_for "text" [MS]` / `wait_gone "text" [MS]` (bounded to 0...maxSemanticWaitMs).
    static func semanticWait(verb: String, verbWord: String, rest: String,
                             ok: (Command) -> ParsedLine, bad: (String) -> ParsedLine) -> ParsedLine? {
        let trimmed = rest.trimmingCharacters(in: .whitespaces)
        guard let q = trimmed.first, q == "\"" || q == "'" else {
            return verbWord.first?.isUppercase == true ? nil : bad("\(verb) needs quoted text: \(verb) \"text\" [MS]")
        }
        var i = trimmed.index(after: trimmed.startIndex)
        var close: String.Index?
        while i < trimmed.endIndex {
            let ch = trimmed[i]
            if ch == "\\" {
                let next = trimmed.index(after: i)
                i = next < trimmed.endIndex ? trimmed.index(after: next) : trimmed.endIndex
                continue
            }
            if ch == q {
                close = i
                break
            }
            i = trimmed.index(after: i)
        }
        guard let end = close else { return bad("unterminated quoted string") }
        let quotedPart = String(trimmed[...end])
        let text = unquote(quotedPart).trimmingCharacters(in: .whitespacesAndNewlines)
        let printable = !text.unicodeScalars.contains { CharacterSet.controlCharacters.contains($0) }
        guard !text.isEmpty, text.count <= maxWaitTextChars, printable else {
            return bad("\(verb) needs 1-\(maxWaitTextChars) printable chars")
        }
        let tail = String(trimmed[trimmed.index(after: end)...]).trimmingCharacters(in: .whitespaces)
        var ms = maxSemanticWaitMs
        if !tail.isEmpty {
            let tailTokens = tail.split(whereSeparator: { $0 == " " || $0 == "," || $0 == "\t" }).map(String.init)
            guard tailTokens.count == 1, let v = nums(tailTokens, 1) else {
                return bad("\(verb) takes quoted text and optional MS (0-\(maxSemanticWaitMs))")
            }
            guard (0...maxSemanticWaitMs).contains(v[0]) else {
                return bad("\(verb) timeout must be 0-\(maxSemanticWaitMs) ms")
            }
            ms = v[0]
        }
        return ok(verb == "wait_for" ? .waitFor(text: text, ms: ms) : .waitGone(text: text, ms: ms))
    }

    /// An optional quoted label after a point (mirror of `_label`): "" when
    /// absent, nil when the tail is not one short quoted string.
    static func label(_ raw: String) -> String? {
        var tail = raw.trimmingCharacters(in: .whitespaces)
        if tail.hasPrefix(":") { tail = String(tail.dropFirst()).trimmingCharacters(in: .whitespaces) }
        if tail.isEmpty { return "" }
        guard tail.count >= 2, let f = tail.first, f == "\"" || f == "'", tail.last == f else { return nil }
        let text = unquote(tail).split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        guard text.count <= maxLabelChars, !text.unicodeScalars.contains(where: { CharacterSet.controlCharacters.contains($0) })
        else { return nil }
        return text
    }

    /// `press #N`, `click #N`, `type #N "text"`, `focus #N`, `point #N` (mirror of `_element_line`).
    static func element(verb: String, verbRaw: String, verbWord: String, rest: String,
                        ok: (Command) -> ParsedLine, bad: (String) -> ParsedLine) -> ParsedLine? {
        guard let m = rest.range(of: #"^#(\d{1,6})\b"#, options: .regularExpression),
              let n = Int(rest[rest.index(after: m.lowerBound)..<m.upperBound])
        else {
            return verbWord.first?.isUppercase == true ? nil : bad("\(verb) needs #N (an element id from the table)")
        }
        guard (1...maxElementID).contains(n) else { return bad("no element #\(n) in the table") }
        var tail = String(rest[m.upperBound...]).trimmingCharacters(in: .whitespaces)
        switch verb {
        case "point":
            guard let l = label(tail) else { return bad("point #N takes an optional quoted label: point #N \"label\"") }
            return ok(.pointElement(n: n, label: l))
        case "press", "click":
            if verbRaw == "rightclick" || verbRaw == "right_click" || !tail.isEmpty {
                return bad("press #N takes no options; use coordinates for right or multiple clicks")
            }
            return ok(.pressElement(n: n))
        case "focus":
            return tail.isEmpty ? ok(.focusElement(n: n)) : bad("focus #N takes no options")
        default:
            if tail.hasPrefix(":") { tail = String(tail.dropFirst()).trimmingCharacters(in: .whitespaces) }
            let quoted = tail.count >= 2 && (tail.first == "\"" || tail.first == "'") && tail.last == tail.first
            guard quoted else { return bad("type #N needs quoted text: type #N \"text\"") }
            let text = unquote(tail)
            if text.isEmpty { return bad("type needs text") }
            if text.count > maxTypeChars { return bad("type text longer than \(maxTypeChars) chars") }
            return ok(.typeElement(n: n, text: text))
        }
    }
}

/// Feed streamed text; get complete, validated lines back immediately.
public struct LineParser {
    public var width: Int?
    public var height: Int?
    public private(set) var buffer = ""
    public private(set) var count = 0
    public private(set) var prose: [String] = []
    var inFence = false

    public init(width: Int? = nil, height: Int? = nil) {
        self.width = width
        self.height = height
    }

    public mutating func feed(_ chunk: String) -> [ParsedLine] {
        buffer += chunk
        var out: [ParsedLine] = []
        while let nl = buffer.firstIndex(of: "\n") {
            let line = String(buffer[..<nl])
            buffer = String(buffer[buffer.index(after: nl)...])
            out += handle(line)
        }
        return out
    }

    public mutating func flush() -> [ParsedLine] {
        let line = buffer
        buffer = ""
        return line.trimmingCharacters(in: .whitespaces).isEmpty ? [] : handle(line)
    }

    mutating func handle(_ rawLine: String) -> [ParsedLine] {
        var line = rawLine
        let stripped = line.trimmingCharacters(in: .whitespaces)
        if stripped.hasPrefix("```") {
            inFence.toggle()
            let rest = String(stripped.drop(while: { $0 == "`" })).trimmingCharacters(in: .whitespaces)
            let isTag = rest.range(of: #"^[A-Za-z0-9_-]+$"#, options: .regularExpression) != nil
            if rest.isEmpty || (isTag && !CommandParser.verbs.contains(rest.lowercased())) { return [] }
            line = rest
        }
        guard let p = CommandParser.parse(line, width: width, height: height, index: count) else {
            if !stripped.isEmpty { prose.append(stripped) }
            return []
        }
        count += 1
        return [p]
    }
}
