import Foundation

/// Return, Enter and Space press whatever has keyboard focus. The brain's
/// safety gate decides on the focus the client last reported (`ax_focus`), so
/// a sheet, dialog or window that opens after that report was read would take
/// the key the gate allowed for something else. Right before posting one of
/// these keys the client re-reads the focused element's container (the sheet,
/// dialog, menu, popover or window around it) and refuses the line with
/// `stale_target` unless it is the container of every focus read the gate
/// could have used: the last read before the frame the line was written on,
/// and every read since. The brain then looks again.
public struct FocusGuard<Container: Equatable> {
    public struct Read {
        public var t: Double
        public var container: Container?
    }

    public private(set) var reads: [Read] = []
    public let capacity: Int

    public init(capacity: Int = 64) { self.capacity = capacity }

    /// A focus read the client applied at `t` (session clock).
    public mutating func record(_ container: Container?, at t: Double) {
        reads.append(Read(t: t, container: container))
        if reads.count > capacity { reads.removeFirst(reads.count - capacity) }
    }

    /// The reads the gate could have decided on for a line planned no earlier
    /// than `since`: every read after it and the last two before it. A read
    /// reaches the brain only with the next state report, so the last read
    /// before the frame may not have been sent yet when the gate decided.
    public func candidates(since: Double) -> ArraySlice<Read> {
        guard let i = reads.lastIndex(where: { $0.t <= since }) else { return reads[...] }
        return reads[max(reads.startIndex, i - 1)...]
    }

    /// The last read at or before `t` (a frame's time): where focus was, as
    /// far as the client knew, on the screen a line was written on.
    public func lastRead(atOrBefore t: Double) -> Read? {
        reads.last(where: { $0.t <= t })
    }

    /// Whether a key may go to `fresh`, the container focus sits in right
    /// now. No read yet: the gate had no focus to go on (Return asks), so
    /// nothing here to compare with.
    ///
    /// `opener`: when focus is now in the open menu of the app's focused
    /// pop-up button, the button's own container (its window or sheet). A
    /// read there was of the button before its menu opened: the keys go to
    /// the menu the button opened, not to a new sheet or dialog, and Return
    /// picks the highlighted item (real-119: click the Theme select, press
    /// down, press return was refused while the gate had judged the menu's
    /// "Dark" item).
    public func allows(_ fresh: Container?, since: Double, opener: Container? = nil) -> Bool {
        candidates(since: since).allSatisfy { $0.container == fresh || (opener != nil && $0.container == opener) }
    }

    /// For a line the gate judged on an on-demand focus read taken at `t`
    /// (`expect_focus`): the read itself and every read after it must be in
    /// `fresh`. Reads before it are not what the gate decided on (real-237:
    /// a read from before Calendar's Quick Event popover opened refused the
    /// Return the gate had judged in the popover). No read at or after `t`:
    /// refused.
    public func allows(_ fresh: Container?, readsFrom t: Double, opener: Container? = nil) -> Bool {
        let used = reads.filter { $0.t >= t }
        return !used.isEmpty && used.allSatisfy { $0.container == fresh || (opener != nil && $0.container == opener) }
    }

    /// Lines this check covers, as the gate's `presses_focus`: `press` of a
    /// chord with Return (Enter) or Space in it, or Control+M or Control+J
    /// (Return in a terminal), `hold` of Return or Space, and typed text
    /// with a space or a line break in it.
    public static func guards(_ command: Command) -> Bool {
        switch command {
        case .press(let keys): return guards(keys)
        case .hold(let key): return guards([key])
        case .type(let text): return text.unicodeScalars.contains { $0 == " " || focusLineBreaks.contains($0) }
        default: return false
        }
    }

    public static func guards(_ keys: [String]) -> Bool {
        let n = Set(keys.compactMap(Keys.normalize))
        return n.contains("return") || n.contains("space") || (n.contains("control") && (n.contains("m") || n.contains("j")))
    }

    /// Where key events typed for `field` would land, given the app's
    /// focused element. Containers come from `container` (the walk below),
    /// else the element's window.
    public enum FieldFocus: Equatable, Sendable {
        /// In the field's own sheet, dialog or window, in a menu or popover of
        /// that window (an autocomplete list), or unknown: type.
        case inField
        /// In another ordinary window of the app: bring the field's window
        /// forward (a click at the field) and look again.
        case otherWindow
        /// In a sheet, dialog, alert, or a menu or popover of another window:
        /// the keys would press what is there. Type nothing.
        case blocked
    }

    public static func fieldFocus<N>(focused: N?, field: N, container: (N) -> N?, window: (N) -> N?,
                                     role: (N) -> String, subrole: (N) -> String, same: (N, N) -> Bool) -> FieldFocus {
        guard let f = focused else { return .inField }
        guard let fc = container(f) ?? window(f), let tc = container(field) ?? window(field) else { return .inField }
        if same(fc, tc) { return .inField }
        let r = role(fc), sr = subrole(fc)
        switch ElementContext.layer(role: r, subrole: sr) {
        case "menu", "popover":
            if let fw = window(f), let tw = window(field), same(fw, tw) { return .inField }
            return .blocked
        case nil:
            return r == "AXWindow" ? .otherWindow : .blocked
        default:
            return .blocked
        }
    }

    /// The field sits in a window behind the app's focused window. Mail took
    /// AX focus on the body of a draft behind another draft, and then named
    /// that body its focused element (so `fieldFocus` said inField), while
    /// keys went to the draft in front (case mail-005). True only when both
    /// windows are read, both are standard windows, and they differ: a
    /// sheet, dialog, panel or anything unread is not judged here.
    public static func inWindowBehind<N>(fieldWindow: N?, focusedWindow: N?, role: (N) -> String, subrole: (N) -> String,
                                         same: (N, N) -> Bool) -> Bool {
        guard let fw = fieldWindow, let kw = focusedWindow else { return false }
        guard [fw, kw].allSatisfy({ role($0) == "AXWindow" && subrole($0) == "AXStandardWindow" }) else { return false }
        return !same(fw, kw)
    }

    /// The container around a focused element: the element itself or its
    /// nearest ancestor that is a layer (menu, popover, sheet, dialog) or a
    /// window. A sheet or alert window can itself hold focus (only buttons,
    /// Full Keyboard Access off). `nil` when the walk reaches the
    /// application or `limit` without one.
    public static func container<N>(of focused: N, parent: (N) -> N?, role: (N) -> String, subrole: (N) -> String,
                                    limit: Int = 64) -> N? {
        var p: N? = focused
        for _ in 0...limit {
            guard let n = p else { return nil }
            let r = role(n)
            if r == "AXApplication" { return nil }
            if r == "AXWindow" || ElementContext.layer(role: r, subrole: subrole(n)) != nil { return n }
            p = parent(n)
        }
        return nil
    }
}

/// The gate's LINE_BREAKS: each presses the focused element when typed.
/// File level: a generic type cannot hold a static stored property.
private let focusLineBreaks: Set<Unicode.Scalar> = [
    "\n", "\r", "\u{03}", "\u{0B}", "\u{0C}", "\u{1C}", "\u{1D}", "\u{1E}", "\u{85}", "\u{2028}", "\u{2029}",
]
