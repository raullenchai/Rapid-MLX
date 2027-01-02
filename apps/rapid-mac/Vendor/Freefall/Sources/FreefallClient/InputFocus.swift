import AppKit
import ApplicationServices
import Foundation
import FreefallCore

// MARK: - Drive mode: verify keyboard focus before 'type'
//
// In Drive mode typed text is posted as key events, so it lands in whatever
// has keyboard focus. Before this check a 'type' after a click that missed or
// was ignored (YouTube's search box while Brave's address bar still had
// focus) typed into the wrong field, and the line still reported success.
//
// Before a plain 'type', the executor now reads the focused element of the
// app that gets the keys and types only into an editable text input: the one
// under the point of the click just before, when there was one. When focus is
// not there yet it polls briefly, clicks that point once more (the same path
// and window checks as the first click), but only when the app's hit test says
// an editable text input is there, and polls again; otherwise nothing is
// clicked again, nothing is typed and the line fails with 'input_not_focused'. After typing into a
// readable field it checks the text is in the field's value, else it reports
// 'typed_text_not_seen' instead of success, and the brain stops the task. An
// app that does not answer Accessibility is never typed into blind: the line
// fails with 'input_not_focused' and nothing is typed.

/// The focused element as drive mode reads it. A testable seam over AXNode.
struct FocusedInput {
    var role: String
    var subrole: String
    /// A text input: text field, text area, search field or combo box, or
    /// editable web content (Chromium and WebKit report AXEditableAncestor).
    var editable: Bool
    var isSecure: Bool
    /// Quartz global points; nil when the app does not report one.
    var frame: CGRect?
    /// Title, label, placeholder or id (untrusted app text).
    var name: String
    var readValue: () -> String?
    /// The selected text, read before typing (nil: none or unreadable).
    var readSelectedText: () -> String? = { nil }
    /// Mail's compose body only: the text it shows, which its AXValue does
    /// not hold (WebAreaText). nil for every other input. Never logged.
    var readWebText: (() -> String?)?
    /// False when the input sits in a standard window behind its app's
    /// focused window (`AXSearch.inWindowBehind`): the app names it focused
    /// after AX focus, but keys go to the window in front. True when unknown.
    var inFrontWindow: () -> Bool

    init(role: String, subrole: String = "", editable: Bool, isSecure: Bool = false, frame: CGRect? = nil,
         name: String = "", readValue: @escaping () -> String? = { nil }, readWebText: (() -> String?)? = nil,
         inFrontWindow: @escaping () -> Bool = { true })
    {
        self.role = role
        self.subrole = subrole
        self.editable = editable
        self.isSecure = isSecure
        self.frame = frame
        self.name = name
        self.readValue = readValue
        self.readWebText = readWebText
        self.inFrontWindow = inFrontWindow
    }

    init(_ node: AXNode) {
        role = node.role
        subrole = node.subrole
        isSecure = node.isSecure
        // A web area takes typing only when it is Mail's compose body (an
        // empty one has no children, a value that can be set, and sits in a
        // window with the To or Subject field). A settable web area in any
        // other app is no text input.
        let composeBody = MailComposeBody.webAreaTakesTyping(node)
        editable = node.isText || node.attr("AXEditableAncestor") != nil || composeBody
        frame = node.frame
        name = [node.title, node.label, node.string("AXPlaceholderValue") ?? "", node.identifier]
            .first(where: { !$0.isEmpty }) ?? ""
        readValue = { node.value }
        readSelectedText = { node.string(kAXSelectedTextAttribute) }
        readWebText = composeBody && !isSecure ? { WebAreaText.read(node) } : nil
        inFrontWindow = { !AXSearch.inWindowBehind(node, app: AXNode.application(pid: node.pid)) }
    }

    /// The point is on the field, or within 'slack' points of it (a click on
    /// its padding or its search icon focuses it too).
    func holds(_ p: CGPoint, slack: CGFloat = Executor.focusPointSlack) -> Bool {
        guard let f = frame, f.width > 0, f.height > 0 else { return true }  // no frame: cannot tell, do not refuse
        return f.insetBy(dx: -slack, dy: -slack).contains(p)
    }

    /// textfield "Search", for errors; never the field's value.
    var describe: String {
        let r = (role.hasPrefix("AX") ? String(role.dropFirst(2)) : role).lowercased()
        let shown = String(name.prefix(60))
        if shown.isEmpty { return r.isEmpty ? "an unnamed element" : r }
        return "\(r.isEmpty ? "element" : r) \"\(shown)\""
    }

    /// For 'observed': role and name, never the value.
    var report: [String: String] {
        var d = ["focus_role": role, "focus_editable": editable && !isSecure ? "true" : "false"]
        if !subrole.isEmpty { d["focus_subrole"] = subrole }
        if !name.isEmpty { d["focus_name"] = String(name.prefix(80)) }
        if isSecure { d["focus_secure"] = "true" }
        return d
    }
}

/// What reading keyboard focus gave.
enum FocusRead {
    /// The app does not answer Accessibility (or Freefall is not trusted).
    case unreadable
    /// The app answered: nothing has keyboard focus.
    case nothing
    case element(FocusedInput)
}

/// The outcome of the check before typing.
enum FocusCheck {
    case verified(FocusedInput)
    /// Accessibility cannot say: nothing is typed (input_not_focused).
    case unverifiable
    /// Nothing is typed; the reason, for the brain.
    case failed(String)
}

/// The left click just before, whose point typed text should land under.
struct PendingClick {
    let command: Command
    let mapping: Mapping
    let at: CGPoint
    let time: Double
}

extension Executor {
    /// Nothing was typed: no text input had keyboard focus.
    static let inputNotFocused = "input_not_focused"
    /// Keys went out, but the field does not show the text.
    static let typedTextNotSeen = "typed_text_not_seen"
    /// Why an unverifiable focus refuses the line.
    static let focusUnreadable = "this app does not tell Accessibility which field has keyboard focus"
    /// A click this close to a text field's frame still counts as on it.
    static let focusPointSlack: CGFloat = 24
    /// A click older than this (seconds) does not say where text should go.
    static let pendingClickTTL: Double = 15

    /// The focused element of an app, through Accessibility.
    /// Falls back to PID-verified `systemWide.focusedUIElement` when the
    /// application element transiently returns no value or an error.
    /// Preserves `isSecure` intact and fails closed when genuinely absent.
    static func readAXFocus(_ pid: pid_t) -> FocusRead {
        guard AXIsProcessTrusted() else { return .unreadable }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.5)
        var v: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute as CFString, &v)
        if err == .success, let v, CFGetTypeID(v) == AXUIElementGetTypeID() {
            return .element(FocusedInput(AXNode(v as! AXUIElement)))
        }
        let own = ProcessInfo.processInfo.processIdentifier
        if let sys = AXFocusReader.systemWideFocused(timeout: 0.5), sys.pid == pid, sys.pid != own {
            return .element(FocusedInput(sys.node))
        }
        switch err {
        case .success, .noValue, .attributeUnsupported:
            return .nothing
        default:
            return .unreadable
        }
    }

    /// Wait up to `usec` microseconds, waking early if `axWatcher` observes a
    /// focus/window AX notification on the target process.
    func waitFocusSlice(_ usec: useconds_t, since seq: UInt64, pid: pid_t?) {
        if let watcher = axWatcher, let pid, watcher.watchedPID == pid {
            _ = watcher.waitForFocusChange(since: seq, timeout: Double(usec) / 1_000_000.0)
            return
        }
        focusSleep(usec)
    }

    /// The element of an app at a Quartz global point, through Accessibility.
    static func readAXElement(_ pid: pid_t, at p: CGPoint) -> FocusRead {
        guard AXIsProcessTrusted() else { return .unreadable }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.5)
        var out: AXUIElement?
        switch AXUIElementCopyElementAtPosition(app, Float(p.x), Float(p.y), &out) {
        case .success:
            guard let out else { return .nothing }
            return .element(FocusedInput(AXNode(out)))
        case .noValue:
            return .nothing
        default:
            return .unreadable
        }
    }

    /// Text worth checking focus for: something printable, not only Return or Tab.
    static func typesText(_ text: String) -> Bool {
        text.unicodeScalars.contains { !CharacterSet.controlCharacters.contains($0) }
    }

    /// Text whose arrival the field's value can show: no line break or other
    /// control character (Return may submit and clear the field, Tab moves
    /// focus), and short enough to read back.
    static func checksLanding(_ text: String) -> Bool {
        text.count <= 500 && typesText(text) && !text.unicodeScalars.contains { CharacterSet.controlCharacters.contains($0) }
    }

    /// Text with line breaks, the only control characters in it: Return goes
    /// out between its lines. `checksLanding` skips it, as Return may submit
    /// and clear the field; `linesLanded` checks it without counting a
    /// cleared field against it.
    static func checksLines(_ text: String) -> Bool {
        text.count <= 500 && typesText(text) && text.contains("\n")
            && text.unicodeScalars.allSatisfy { $0 == "\n" || !CharacterSet.controlCharacters.contains($0) }
    }

    /// After typing text with line breaks: false only when the field's value
    /// changed and kept what it had, yet a line of the text is not in it
    /// (Notes took the line breaks of "\nbutter\n" and dropped the letters,
    /// and the line still reported success, case real-236). A value that got
    /// shorter (Return sent the message and emptied the box) or never changed
    /// says nothing: nil, as for a value that cannot be read, so a line that
    /// may have sent is never reported as not landed.
    func linesLanded(_ text: String, before: String?, in field: FocusedInput, bundle: String? = nil) -> Bool? {
        guard let before, !field.isSecure, typeLandWait > 0, !Self.valueHidesText(field, bundle: bundle) else { return nil }
        let lines = text.split(separator: "\n").map { Self.normalizeAXText(String($0)) }.filter { !$0.isEmpty }
        guard !lines.isEmpty else { return nil }
        let normBefore = Self.normalizeAXText(before)
        func landed(_ after: String) -> Bool {
            Set(lines).allSatisfy { line in
                let wanted = lines.filter { $0 == line }.count
                return Self.occurrenceCount(of: line, in: after) >= Self.occurrenceCount(of: line, in: normBefore) + wanted
            }
        }
        let polls = max(1, Int((typeLandWait * 1000 / 30).rounded()))
        var changed = false
        for i in 0..<polls {
            if let raw = field.readValue() {
                let after = Self.normalizeAXText(raw)
                if after.count < normBefore.count { return nil }  // emptied or replaced: cannot tell
                if landed(after) { return true }
                if after != normBefore { changed = true }
            }
            if i < polls - 1 { focusSleep(30_000) }
        }
        return changed ? false : nil
    }

    /// Poll the focus of the app that gets the keys until it is an editable
    /// input (under 'point' when given), for at most 'focusSettle' seconds.
    func waitForInputFocus(pid: () -> pid_t?, near point: CGPoint?) -> FocusCheck {
        let polls = max(1, Int((focusSettle * 1000 / 30).rounded()))
        var last: FocusRead = .nothing
        for i in 0..<polls {
            let seq = axWatcher?.currentSequence ?? 0
            let currentPID = pid()
            if let p = currentPID {
                last = readFocus(p)
                switch last {
                case .unreadable:
                    return .unverifiable
                case .element(let f) where f.editable && (point.map { f.holds($0) } ?? true) && f.inFrontWindow():
                    return .verified(f)
                default:
                    break
                }
            }
            if i < polls - 1 { waitFocusSlice(30_000, since: seq, pid: currentPID) }
        }
        switch last {
        case .element(let f) where f.editable && !f.inFrontWindow():
            // Mail took AX focus on the body of a draft behind another draft;
            // the keys would reach the draft in front (case mail-005).
            return .failed("keyboard focus is in \(f.describe) in a window behind the one in front")
        case .element(let f) where f.editable:
            return .failed("keyboard focus is in \(f.describe), not the text field at the point clicked")
        case .element(let f):
            return .failed("keyboard focus is on \(f.describe), which is not a text field")
        default:
            return .failed("nothing has keyboard focus")
        }
    }

    /// The check before a drive-mode 'type': verify; else click the field
    /// again once (the same command, so the same window checks) and verify
    /// again. The second click goes out only when the app says an editable
    /// text input is at the point: a click that landed on Send, Pay or a
    /// toggle is never repeated (found in review).
    func verifyInputFocus(pid: () -> pid_t?, click: PendingClick?) -> FocusCheck {
        let first = waitForInputFocus(pid: pid, near: click?.at)
        guard case .failed(let why) = first, let click else { return first }
        guard let p = pid() else { return .failed("\(why); nothing was clicked again") }
        switch readElementAt(p, click.at) {
        case .element(let hit) where hit.editable:
            break
        case .element(let hit):
            return .failed("\(why); the point clicked is \(hit.describe), not a text field, so it was not clicked again")
        default:
            return .failed("\(why); Accessibility does not say what is at the point clicked, so it was not clicked again")
        }
        let again = execute(click.command, mapping: click.mapping)
        lastClickForFocus = nil
        guard again.ok else {
            return .failed("\(why); clicking the field again failed (\(again.error ?? "unknown error"))")
        }
        let second = waitForInputFocus(pid: pid, near: click.at)
        if case .failed(let still) = second { return .failed("\(still), even after clicking it again") }
        return second
    }

    /// A field whose value does not hold its text: VS Code's editor outside
    /// screen reader mode names itself "The editor is not accessible at this
    /// time. To enable screen reader optimized mode, ...", and its value
    /// never shows what was typed (case editor-006: the line went in and
    /// failed with typed_text_not_seen). Its landing is unknown, not "not seen".
    /// Only in VS Code itself (`bundle`, the app the keys went to): a web page
    /// or another app could name a field the same way to skip the check.
    static let vsCodeBundleID = "com.microsoft.VSCode"

    static func valueHidesText(_ field: FocusedInput, bundle: String?) -> Bool {
        guard bundle?.caseInsensitiveCompare(vsCodeBundleID) == .orderedSame else { return false }
        let name = field.name.lowercased()
        return name.contains("not accessible at this time") || name.contains("screen reader optimized mode")
    }

    /// The same text typed over a selection that held exactly it (Cmd+A,
    /// then the field's own text again: multi-005, real-237): the value
    /// cannot change, so it counts when the value still holds the text.
    /// An empty or different selection, or a value without the text, does
    /// not count (lost keys in an append still fail).
    static func retypedSelection(_ text: String, selected: String?, after: String) -> Bool {
        guard let selected else { return false }
        let typed = normalizeAXText(text)
        guard !typed.isEmpty, normalizeAXText(selected) == typed else { return false }
        return normalizeAXText(after).contains(typed)
    }

    /// After typing: poll the field's value until it shows the text. nil
    /// when the value cannot be read (nothing to check). Mail's compose body
    /// is read through its text instead (`webBefore`: that text before typing).
    /// A body whose text could not be read before typing is not landed: a
    /// signature or a quoted reply may already hold the line, and without the
    /// before read that would pass as the typed text.
    func textLanded(_ text: String, before: String?, webBefore: String? = nil, in field: FocusedInput,
                    bundle: String? = nil, selected: String? = nil) -> Bool?
    {
        if let readWeb = field.readWebText, !field.isSecure, typeLandWait > 0 {
            guard let webBefore else { return false }
            return webTextLanded(text, before: webBefore, read: readWeb)
        }
        guard let before, !field.isSecure, typeLandWait > 0, !Self.valueHidesText(field, bundle: bundle) else { return nil }  // 0 turns the check off
        let polls = max(1, Int((typeLandWait * 1000 / 30).rounded()))
        var readable = false
        for i in 0..<polls {
            if let after = field.readValue() {
                readable = true
                // No count check: typing often replaces a selection (Cmd+L selects
                // the whole address), so "youtube.com" over "https://www.youtube.com/"
                // holds the text once, as before. A changed value that shows it counts.
                if Self.didAXInsert(text, before: before, after: after, requireCountIncrease: false) { return true }
                if Self.retypedSelection(text, selected: selected, after: after) { return true }
            }
            if i < polls - 1 { focusSleep(30_000) }
        }
        return readable ? false : nil
    }

    /// Mail's compose body: its AXValue stays "" whatever it shows, so its
    /// text is polled instead. Landed only when that text shows the typed
    /// text once more than before; read but without it, or never readable,
    /// is not landed (typed_text_not_seen), never unknown.
    func webTextLanded(_ text: String, before: String, read: () -> String?) -> Bool {
        let polls = max(1, Int((typeLandWait * 1000 / 30).rounded()))
        for i in 0..<polls {
            if let after = read(), Self.didAXInsert(text, before: before, after: after, requireCountIncrease: true) { return true }
            if i < polls - 1 { focusSleep(30_000) }
        }
        return false
    }

    /// After a drive-mode click: the editable input it focused, when one
    /// shows up within 'clickFocusWait' seconds. Goes to the brain's safety
    /// gate, which otherwise cannot tell a search field from a Send button.
    /// 'at': the click's point; nil after a key press (Cmd+L, Tab), where
    /// the focused input is reported wherever it is.
    /// The field with keyboard focus before a key, for `focusAfterPress`:
    /// in the process the keys are bound to (`pid`), else the app in front.
    func focusBeforePress(pid bound: pid_t?) -> FocusedInput? {
        guard let pid = bound ?? frontmostPID(), case .element(let f) = readFocus(pid) else { return nil }
        return f
    }

    /// After a key that may move focus (Cmd+L, Tab): where it went, only once
    /// it is another field than before the key. Right after Tab the app can
    /// still report the field the Tab left, which must never pass as the
    /// field the next keys go to (found in review). `focus_changed` tells
    /// the brain the client saw focus move.
    func focusAfterPress(before: FocusedInput?) -> [String: String] {
        let polls = max(1, Int((clickFocusWait * 1000 / 30).rounded()))
        for i in 0..<polls {
            let seq = axWatcher?.currentSequence ?? 0
            guard let pid = frontmostPID() else { return [:] }
            switch readFocus(pid) {
            case .unreadable:
                return [:]
            case .element(let f) where f.editable && !f.isSecure && !(before.map { Self.sameField($0, f) } ?? false):
                var r = f.report
                r["focus_changed"] = "true"
                return r
            default:
                break
            }
            if i < polls - 1 { waitFocusSlice(30_000, since: seq, pid: pid) }
        }
        return [:]
    }

    /// The same element as far as Accessibility tells: role, subrole, name
    /// and frame.
    static func sameField(_ a: FocusedInput, _ b: FocusedInput) -> Bool {
        a.role == b.role && a.subrole == b.subrole && a.name == b.name && a.frame == b.frame
    }

    func focusAfterClick(at p: CGPoint?) -> [String: String] {
        let polls = max(1, Int((clickFocusWait * 1000 / 30).rounded()))
        for i in 0..<polls {
            let seq = axWatcher?.currentSequence ?? 0
            guard let pid = frontmostPID() else { return [:] }
            switch readFocus(pid) {
            case .unreadable:
                return [:]
            case .element(let f) where f.editable && !f.isSecure && (p.map { f.holds($0) } ?? true):
                return f.report
            default:
                break
            }
            if i < polls - 1 { waitFocusSlice(30_000, since: seq, pid: pid) }
        }
        return [:]
    }
}
