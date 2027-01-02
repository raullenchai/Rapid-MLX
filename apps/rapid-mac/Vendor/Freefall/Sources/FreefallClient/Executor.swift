import AppKit
import ApplicationServices
import Foundation
import FreefallCore

/// What happened when one command ran.
public struct ExecOutcome: Sendable {
    public var ok: Bool
    public var error: String?
    /// How it was done: "ax-press", "ax-focus", "ax-insert", "ax-value", "ax-confirm", "ax-select",
    /// "pid-events", "ax-scroll", "hid-events", "dry-run", "virtual", "noop".
    public var via: String
    /// Session-clock time when the OS event (or AX call) was issued.
    public var postedAt: Double?
    /// AX read-back and other facts for `computer.command.results.observed`.
    public var observed: [String: String]
    /// The OS events this command maps to (always filled, also in dry-run).
    public var planned: [OSEvent]
    /// Global point the companion should fly to, if any.
    public var cursor: CGPoint?
    /// For the user only (client log, pill), never sent to the brain: may
    /// name other apps, e.g. "Blocked by Slack".
    public var localNote: LogLine?
    /// `point #N`: the element's frame now (global points), for the overlay.
    /// Local only, never sent.
    public var area: CGRect?

    public init(ok: Bool, error: String? = nil, via: String, postedAt: Double? = nil, observed: [String: String] = [:],
                planned: [OSEvent] = [], cursor: CGPoint? = nil)
    {
        self.ok = ok
        self.error = error
        self.via = via
        self.postedAt = postedAt
        self.observed = observed
        self.planned = planned
        self.cursor = cursor
    }

    public var observedJSON: JSONValue {
        var o: [String: JSONValue] = ["via": .string(via)]
        for (k, v) in observed { o[k] = .string(v) }
        return .object(o)
    }
}

/// Runs parsed commands in one of three modes.
///
/// * dry-run: plans OS events, posts nothing.
/// * background: AX first (press, focus, insert text, confirm), else
///   `CGEventPostToPid` to the target app; the real pointer never moves.
/// * drive: real `CGEventPost` to the HID stream (moves the pointer).
///
/// Tracks held keys and buttons and releases them on stop, NACK or crash.
/// Every posted event carries `Freefall.eventTag`.
public final class Executor {
    public var mode: InputMode
    /// App name or bundle id to aim background input at; nil = the app under the point.
    public var targetApp: String?
    public let poster: EventPoster
    public let clock: SessionClock
    public private(set) var held = HeldState()
    /// Where the last posted pointer event went, and where the held mouse
    /// button went down (global points). A stop lets go there, not over
    /// whatever the pointer was dragged onto.
    var lastPoint: CGPoint?
    public private(set) var pressedAt: CGPoint?
    /// Our own pid, never targeted.
    let ownPID = ProcessInfo.processInfo.processIdentifier
    /// Where the last pid-targeted command went (keyboard follows the last click).
    public internal(set) var lastPID: pid_t?
    /// Background mode tries AX before events. Off = always CGEventPostToPid.
    public var preferAX = true
    /// OS events actually posted (not planned), for proofs and tests.
    public private(set) var postedCount = 0
    /// Element focused by the last background click, used by `type`.
    var lastFocused: AXNode?
    /// Only the next command can use a verified background Cmd+A.
    private(set) var selectedAll: SelectedAll?
    /// Drive mode with a target app refuses clicks that would land on another
    /// app's window. Sessions set this from the capture mode: on in Private
    /// mode, off when the whole screen is shared (the agent may act on any window).
    public var restrictClicksToTarget = true
    /// Drive mode with a target app: every on-screen window that can take the
    /// click now, front to back, marked when the target owns it; nil when the
    /// target is not running. Replaceable in tests.
    public lazy var windowStack: () -> [StackedWindow]? = { [unowned self] in
        guard let name = self.targetApp, let pid = Apps.find(name)?.processIdentifier else { return nil }
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return []
        }
        let own = OwnWindows.snapshot()
        var dock: (pid: pid_t, displays: [CGRect], bar: [CGRect]?)?
        if let dockPID = DockProcess.pid() {
            let displays = Displays.all().map { d in CGRect(x: d.x, y: d.y, width: d.widthPt, height: d.heightPt) }
            dock = (dockPID, displays, DockProcess.bar(pid: dockPID).flatMap { DockProcess.band($0, displays: displays) })
        }
        return Self.clickStack(info, target: pid, own: self.ownPID, ownClickThrough: own.clickThrough, ownTakingClicks: own.takingClicks,
                               pointer: self.pointerLocation(), dock: dock)
    }

    /// The windows a HID click can land on, front to back, from
    /// CGWindowListCopyWindowInfo rows (already front to back, all layers):
    /// floating panels, banners, the Dock, menus and popovers count like any
    /// window, so another app's on top of the target blocks the point. Rows
    /// with alpha 0 are dropped, and so is the mouse pointer: macOS 27 lists
    /// it as a pointer-sized Window Server window, which would block every
    /// click where the pointer already is. A row counts as the pointer only
    /// when it is at the cursor level, owned by the real WindowServer process
    /// (`windowServer`, by pid: any app may name its process "Window
    /// Server"), at most `pointerMaxSide` on each side, and contains
    /// `pointer` (Quartz global points); with no pointer or no WindowServer
    /// pid, no row is dropped as the pointer. Freefall's own windows are dropped only when
    /// they ignore mouse events (`ownClickThrough`, by window number), and
    /// the parts of those that still take clicks (`ownTakingClicks`, Quartz
    /// global points) go on top as blocking.
    ///
    /// The Dock keeps a window at the Dock level that covers a whole display
    /// (macOS 26 and 27, public #2693): a real click goes through it, so it
    /// would refuse every click. That row of the real Dock process (`dock`,
    /// by pid) is replaced by the Dock's visible bar (`bar`, from
    /// Accessibility), which still blocks. When the bar could not be read
    /// (nil), the row stays and blocks, as before.
    static func clickStack(_ info: [[String: Any]], target pid: pid_t, own: pid_t,
                           ownClickThrough: Set<Int>, ownTakingClicks: [CGRect],
                           pointer: (x: Double, y: Double)? = nil,
                           windowServer: pid_t? = WindowServerProcess.pid,
                           dock: (pid: pid_t, displays: [CGRect], bar: [CGRect]?)? = nil) -> [StackedWindow] {
        var out = ownTakingClicks.map {
            StackedWindow(x: Double($0.minX), y: Double($0.minY), w: Double($0.width), h: Double($0.height), isTarget: false, owner: "Freefall")
        }
        for w in info {
            guard let b = w[kCGWindowBounds as String] as? [String: CGFloat] else { continue }
            if let a = (w[kCGWindowAlpha as String] as? NSNumber)?.doubleValue, a <= 0 { continue }
            let owner = (w[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value
            if let dock, let bar = dock.bar, owner == dock.pid,
               (w[kCGWindowLayer as String] as? NSNumber)?.int32Value == CGWindowLevelForKey(.dockWindow),
               let x = b["X"], let y = b["Y"], let bw = b["Width"], let bh = b["Height"],
               dock.displays.contains(where: { Self.covers(CGRect(x: x, y: y, width: bw, height: bh), $0) }) {
                out += bar.map {
                    StackedWindow(x: Double($0.minX), y: Double($0.minY), w: Double($0.width), h: Double($0.height), isTarget: false,
                                  owner: w[kCGWindowOwnerName as String] as? String)
                }
                continue
            }
            if let pointer, let windowServer, owner == windowServer,
               (w[kCGWindowLayer as String] as? NSNumber)?.int32Value == CGWindowLevelForKey(.cursorWindow),
               let x = b["X"], let y = b["Y"], let bw = b["Width"], let bh = b["Height"],
               bw <= pointerMaxSide, bh <= pointerMaxSide,
               CGRect(x: x, y: y, width: bw, height: bh).insetBy(dx: -0.5, dy: -0.5)
                   .contains(CGPoint(x: pointer.x, y: pointer.y)) { continue }
            if owner == own, let n = (w[kCGWindowNumber as String] as? NSNumber)?.intValue, ownClickThrough.contains(n) { continue }
            out.append(StackedWindow(x: Double(b["X"] ?? 0), y: Double(b["Y"] ?? 0), w: Double(b["Width"] ?? 0), h: Double(b["Height"] ?? 0),
                                     isTarget: owner == pid && owner != own, owner: w[kCGWindowOwnerName as String] as? String))
        }
        return out
    }
    /// Drive: why these HID events would reach Freefall's own windows, or nil.
    /// A press, drag, scroll or release at a point where Freefall's window is
    /// the frontmost one there (its click-through overlay does not count, its
    /// pill does), or a key while Freefall is the app in front (unless keys go
    /// to a pid). Releasing held keys is never refused.
    func ownWindowRefusal(_ planned: [OSEvent], keysToPID: Bool) -> String? {
        for e in planned {
            switch e.kind {
            case .mouseDown, .mouseDrag, .scroll:
                // No point: it lands where the real pointer is (`hold mouse`).
                let at = e.x.flatMap { x in e.y.map { CGPoint(x: x, y: $0) } }
                    ?? { let p = pointerLocation(); return CGPoint(x: p.x, y: p.y) }()
                if let why = ownPointRefusal(at) { return why }
            case .mouseUp:
                // A release without a point (`release mouse`) always goes through.
                if let x = e.x, let y = e.y, let why = ownPointRefusal(CGPoint(x: x, y: y)) { return why }
            case .keyDown, .unicode:
                if !keysToPID, frontmostPID() == ownPID { return Self.ownWindowKeys }
                if !keysToPID, commandBoxHasKeyboard() { return Self.ownBoxKeys }
            default:
                break
            }
        }
        return nil
    }
    static let ownWindowPoint = "a Freefall window is at that point; nothing was posted"
    static let ownPillPoint = "the Freefall pill is at that point and could not move clear of it; nothing was posted"

    /// Why a press at `p` would reach Freefall's own window, or nil. Only the
    /// companion pill moves (real-402: it sat over a Reminders time
    /// suggestion after flying to the target, and the press was refused
    /// three times): once per command it flies to the screen corner farthest
    /// from the target app's window (`moveOwnPill`) and stays there until the
    /// command ends, and the point is checked again against every Freefall
    /// window for up to `pillMoveWait`. The press goes out only if nothing of
    /// Freefall's is there. The command box, the draw layer, a confirmation
    /// pill and any other window never move: the press is refused as before.
    func ownPointRefusal(_ p: CGPoint) -> String? {
        guard ownWindowAt(p) else { return nil }
        if !ownPillAt(p), ownOverlayOnlyAt(p) {
            // The companion overlay is a full-screen panel that lets clicks
            // through except while the real pointer is over the pill; then the
            // whole panel takes them, and a press anywhere else met "a Freefall
            // window" (real-402 on set g C: the pill had flown next to the
            // pointer, and `press #31` beside it was refused). Outside the pill
            // the overlay is not in the way once the pill yields: yield, wait
            // for the point to clear, and check it again. Any other Freefall
            // window there then (the command box, a confirmation, the draw
            // layer) is refused as before.
            yieldOverlay()
            let deadline = Date().addingTimeInterval(pillMoveWait)
            while Date() < deadline {
                usleep(10_000)
                if !ownWindowAt(p) { return nil }
            }
            return ownWindowAt(p) ? ownWindowRefused(at: p) : nil
        }
        guard ownPillAt(p) else { return ownWindowRefused(at: p) }
        if pillMoved { return Self.ownPillPoint }
        pillMoved = true
        guard moveOwnPill(p) else { return Self.ownPillPoint }
        let deadline = Date().addingTimeInterval(pillMoveWait)
        while Date() < deadline {
            usleep(10_000)
            if !ownWindowAt(p) { return nil }
        }
        if !ownWindowAt(p) { return nil }
        return ownPillAt(p) ? Self.ownPillPoint : ownWindowRefused(at: p)
    }

    /// The refusal for a Freefall window at `p` that does not move, naming
    /// which one it is (T8 mail-005: nine refusals and no way to tell), and
    /// the same for the client log (`onOwnWindowRefusal`).
    func ownWindowRefused(at p: CGPoint) -> String {
        let kind = ownWindowKindAt(p)
        onOwnWindowRefusal(kind ?? "window")
        return Self.ownWindowPointNaming(kind)
    }

    /// "a Freefall window (command box) is at that point; ...", or the plain
    /// text when the kind is not known.
    static func ownWindowPointNaming(_ kind: String?) -> String {
        guard let kind, !kind.isEmpty else { return ownWindowPoint }
        return "a Freefall window (\(kind)) is at that point; nothing was posted"
    }

    /// What Freefall window is at a global point: the kind of a click-taking
    /// part there (the pill, a confirmation pill, an answer card), else of
    /// the window on top there (the command box, the overlay, the draw
    /// layer; "window" for one not named), or nil. Replaceable in tests.
    public lazy var ownWindowKindAt: (CGPoint) -> String? = { [unowned self] p in
        if let kind = OwnWindows.takingClicksKind(at: p) { return kind }
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]],
              let n = Self.topOwnWindow(info, at: p, own: self.ownPID, ownClickThrough: OwnWindows.snapshot().clickThrough)
        else { return nil }
        return OwnWindows.kind(of: n) ?? "window"
    }

    /// The number of Freefall's window on top at `p` (Quartz global points),
    /// or nil when another app's window is on top there or none is. Rows
    /// with alpha 0, the pointer and Freefall's click-through windows are
    /// skipped, as in `topOwner`.
    static func topOwnWindow(_ info: [[String: Any]], at p: CGPoint, own: pid_t, ownClickThrough: Set<Int>) -> Int? {
        for w in info {
            guard let b = w[kCGWindowBounds as String] as? [String: CGFloat],
                  let x = b["X"], let y = b["Y"], let bw = b["Width"], let bh = b["Height"],
                  CGRect(x: x, y: y, width: bw, height: bh).contains(p) else { continue }
            if let a = (w[kCGWindowAlpha as String] as? NSNumber)?.doubleValue, a <= 0 { continue }
            if (w[kCGWindowLayer as String] as? NSNumber)?.int32Value == CGWindowLevelForKey(.cursorWindow) { continue }
            let owner = (w[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value
            let n = (w[kCGWindowNumber as String] as? NSNumber)?.intValue
            if owner == own, let n, ownClickThrough.contains(n) { continue }
            return owner == own ? n : nil
        }
        return nil
    }

    /// The only Freefall window on top at `p` is the companion overlay (the
    /// full-screen panel, kind "overlay"), outside the pill's click rect: it
    /// takes the click only because the pointer is over the pill. Replaceable
    /// in tests.
    public lazy var ownOverlayOnlyAt: (CGPoint) -> Bool = { [unowned self] p in
        if OwnWindows.takingClicksKind(at: p) != nil { return false }
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]],
              let n = Self.topOwnWindow(info, at: p, own: self.ownPID, ownClickThrough: OwnWindows.snapshot().clickThrough)
        else { return false }
        return OwnWindows.kind(of: n) == "overlay"
    }
    /// Lets the overlay pass clicks for a moment (`OwnWindows.yieldPill`): the
    /// overlay turns click-through on its next step. Replaceable in tests.
    public var yieldOverlay: () -> Void = { OwnWindows.yieldPill() }

    /// Told the kind of each Freefall window a press was refused at, for the
    /// client log. Set by ClientSession.
    public var onOwnWindowRefusal: (String) -> Void = { _ in }

    /// The companion pill takes clicks at a global point (the overlay's
    /// click rect, `OwnWindows.setTakingClicks`). Replaceable in tests.
    public lazy var ownPillAt: (CGPoint) -> Bool = { p in OwnWindows.snapshot().takingClicks.contains { $0.contains(p) } }
    /// Sends the companion pill to the screen corner farthest from the target
    /// app's window, clear of the press at the given point; false when it
    /// may not move (no overlay, the companion off, a confirmation showing).
    /// Set by ClientSession; replaceable in tests.
    public var moveOwnPill: (CGPoint) -> Bool = { _ in false }
    /// How long a press waits for the moved pill to leave its point.
    var pillMoveWait: Double = 1.0
    /// The pill already moved for this command (reset when a command
    /// starts; element lines that click and type count once).
    var pillMoved = false
    var commandDepth = 0

    /// Where the pill goes: the corner of `display`, `inset` points in,
    /// farthest from the centre of the target app's `window`.
    static func farthestCorner(display d: CGRect, from window: CGRect, inset: CGFloat = 90) -> CGPoint {
        let r = d.insetBy(dx: min(inset, d.width / 4), dy: min(inset, d.height / 4))
        let c = CGPoint(x: window.midX, y: window.midY)
        let corners = [CGPoint(x: r.minX, y: r.minY), CGPoint(x: r.maxX, y: r.minY),
                       CGPoint(x: r.minX, y: r.maxY), CGPoint(x: r.maxX, y: r.maxY)]
        func far(_ p: CGPoint) -> CGFloat { hypot(p.x - c.x, p.y - c.y) }
        return corners.max { far($0) < far($1) } ?? CGPoint(x: r.minX, y: r.minY)
    }

    /// The companion may move: it is shown and no confirmation is up (a
    /// confirmation's Approve and Cancel never move under the user).
    static func pillMayMove(companionVisible: Bool, confirmPending: Bool) -> Bool { companionVisible && !confirmPending }

    /// The target app's window at a press point (Quartz global points): its
    /// frontmost normal window there, else its frontmost normal window, else
    /// the point itself.
    static func targetWindow(at p: CGPoint, pid: pid_t?) -> CGRect {
        let fallback = CGRect(origin: p, size: .zero)
        guard let pid, let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] else { return fallback }
        let frames: [CGRect] = info.compactMap { w in
            guard (w[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value == pid,
                  (w[kCGWindowLayer as String] as? NSNumber)?.intValue == 0,
                  let b = w[kCGWindowBounds as String] as? [String: CGFloat] else { return nil }
            return CGRect(x: b["X"] ?? 0, y: b["Y"] ?? 0, width: b["Width"] ?? 0, height: b["Height"] ?? 0)
        }
        return frames.first { $0.contains(p) } ?? frames.first ?? fallback
    }
    static let ownWindowKeys = "Freefall is the app in front, so keys would go to it; nothing was posted"
    static let ownBoxKeys = "the Freefall command box has the keyboard, so keys would go to it; nothing was posted"
    /// The command box, a non-activating panel, is the key window: keys go
    /// to it though another app is in front. Replaceable in tests.
    public var commandBoxHasKeyboard: () -> Bool = { CommandBoxKeyboard.shared.held }

    /// Freefall's own window is the frontmost one at a global point. Replaceable in tests.
    public lazy var ownWindowAt: (CGPoint) -> Bool = { [unowned self] p in
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return false
        }
        let own = OwnWindows.snapshot()
        return Self.topOwner(info, at: p, own: self.ownPID, ownClickThrough: own.clickThrough, ownTakingClicks: own.takingClicks,
                             pointer: self.pointerLocation()) == self.ownPID
    }

    /// The pid owning the frontmost window at `p` (Quartz global points), with
    /// the same rows dropped as `clickStack`: alpha 0, the pointer row, and
    /// Freefall's click-through windows; the parts of those that still take
    /// clicks (`ownTakingClicks`) count as Freefall's, on top.
    static func topOwner(_ info: [[String: Any]], at p: CGPoint, own: pid_t, ownClickThrough: Set<Int>,
                         ownTakingClicks: [CGRect], pointer: (x: Double, y: Double)? = nil,
                         windowServer: pid_t? = WindowServerProcess.pid) -> pid_t? {
        if ownTakingClicks.contains(where: { $0.contains(p) }) { return own }
        for w in info {
            guard let b = w[kCGWindowBounds as String] as? [String: CGFloat],
                  let x = b["X"], let y = b["Y"], let bw = b["Width"], let bh = b["Height"] else { continue }
            if let a = (w[kCGWindowAlpha as String] as? NSNumber)?.doubleValue, a <= 0 { continue }
            let owner = (w[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value
            let frame = CGRect(x: x, y: y, width: bw, height: bh)
            if let pointer, let windowServer, owner == windowServer,
               (w[kCGWindowLayer as String] as? NSNumber)?.int32Value == CGWindowLevelForKey(.cursorWindow),
               bw <= pointerMaxSide, bh <= pointerMaxSide,
               frame.insetBy(dx: -0.5, dy: -0.5).contains(CGPoint(x: pointer.x, y: pointer.y)) { continue }
            if owner == own, let n = (w[kCGWindowNumber as String] as? NSNumber)?.intValue, ownClickThrough.contains(n) { continue }
            if frame.contains(p) { return owner }
        }
        return nil
    }

    /// The largest side a pointer row may have, so a larger window at the
    /// cursor level still blocks.
    static let pointerMaxSide: CGFloat = 256
    /// A window covers a display: the same rectangle, give or take a point.
    static func covers(_ window: CGRect, _ display: CGRect) -> Bool {
        abs(window.minX - display.minX) <= 1 && abs(window.minY - display.minY) <= 1
            && abs(window.width - display.width) <= 1 && abs(window.height - display.height) <= 1
    }
    /// The `off_target_window` error line for the brain, plus a note for the
    /// user only. Another app's name never goes to the brain or a model: the
    /// error says just "blocked by another app's window", and the owner's name
    /// (kCGWindowOwnerName; "Window Server" for the menu bar) goes into the
    /// local note for the client log and the pill.
    static func offTarget(app: String, blocker: StackedWindow?) -> (error: String, localNote: LogLine?) {
        guard let blocker else {
            return ("off_target_window: that point is not on a visible part of \(app)'s windows (a gap or the border "
                + "around them); aim inside a visible part of the app", nil)
        }
        let name = blocker.owner.flatMap { $0.isEmpty ? nil : $0 }
        return ("off_target_window: blocked by another app's window", name.map { "Blocked by \($0)" as LogLine } ?? "Blocked by another window")
    }

    /// The real pointer (Quartz points), where a press without a point lands.
    public var pointerLocation: () -> (x: Double, y: Double) = {
        let p = CGEvent(source: nil)?.location ?? .zero
        return (Double(p.x), Double(p.y))
    }

    /// The frontmost app's pid: where drive-mode key events land.
    public var frontmostPID: () -> pid_t? = { Apps.frontmost?.processIdentifier }
    /// Candidate apps of open menu bar panels (Control Center, a menu extra),
    /// front to back: with no target app in Drive, element lines and the
    /// whole-screen table use the first candidate that lists elements instead
    /// of the app in front, which the panel never is. Replaceable in tests.
    public var menuBarPanelPIDs: () -> [pid_t] = { Apps.menuBarPanelPIDs() }
    /// Whether the app of a menu bar panel candidate lists any element in a
    /// whole-screen table (`screenPanelPID`). Replaceable in tests.
    public var panelHasElements: (pid_t) -> Bool = { Executor.listsElements($0) }
    /// Tight walk and IPC timeout budgets for probing panel candidates off
    /// the main thread, so a slow or hung accessory never stalls table reads.
    static let panelProbeMaxNodes = 200
    static let panelProbeTimeout: Float = 0.1
    /// At least one element of `pid` lands on a display, as a whole-screen
    /// table would list it. One element is enough; the walk stops there.
    static func listsElements(_ pid: pid_t) -> Bool {
        guard let app = NSRunningApplication(processIdentifier: pid) else { return false }
        return Displays.all().contains {
            !AXSearch.elements(of: app, mapping: Displays.mapping(for: $0), limit: 1,
                               maxNodes: panelProbeMaxNodes, messagingTimeout: panelProbeTimeout).1.isEmpty
        }
    }
    /// The first open menu bar panel candidate (`menuBarPanelPIDs`, front to
    /// back) that is not Freefall and lists at least one element, or nil. A
    /// candidate that lists no element is skipped so a real panel behind it
    /// (such as Control Center behind an invisible accessory window) still
    /// wins, and if none lists elements the app in front is read. Every panel
    /// window still covers what lies under it (ScreenTableFilter.covers,
    /// `covered(at:)`), so nothing behind a panel, readable or not, is listed
    /// or clicked.
    public func screenPanelPID() -> pid_t? {
        for panel in menuBarPanelPIDs() {
            if panel != ownPID, panelHasElements(panel) { return panel }
        }
        return nil
    }
    /// Background: the element under a click in the target app, and selecting
    /// a row or cell through Accessibility. Replaceable so tests need no app.
    public var backgroundHit: (pid_t, CGPoint) -> AXNode? = { pid, p in Executor.appForHitTest(pid).elementOrDeepest(at: p) }
    public var axSelect: (AXNode) -> Bool = { $0.selectByAX() }
    /// Asks macOS to bring a process to the front. The accessibility request
    /// is the fallback: macOS may decline `activate` from an app that is not
    /// active itself.
    var bringForward: (pid_t) -> Void = { pid in
        if NSRunningApplication(processIdentifier: pid)?.activate() != true {
            _ = AXNode.application(pid: pid).set(kAXFrontmostAttribute, kCFBooleanTrue)
        }
    }
    /// The process's window under a global point.
    var windowUnder: (pid_t, CGPoint) -> CGWindowID? = { CGEventPoster.windowID(pid: $0, at: $1) }
    /// Private mode: the process instance capture is bound to (the app the
    /// user shares). The session sets it; nil falls back to the target app
    /// by name, taken once per command.
    public var boundTarget: () -> ProcessIdentity? = { nil }
    /// The process instance is still the one running under its pid.
    public var targetAlive: (ProcessIdentity) -> Bool = { ProcessIdentity.stillBound($0, current: ProcessIdentity.of($0.pid)) }

    func keyTarget() -> ProcessIdentity? {
        if let bound = boundTarget() { return bound }
        return targetApp.flatMap { Apps.find($0)?.processIdentifier }.flatMap { ProcessIdentity.of($0) }
    }

    struct TargetLeftFront: Error {}
    /// Keys refused before they are posted; `message` is the outcome's error.
    struct RefusedKeys: Error { let message: String }
    static let sessionChordRefused = "bad_command: system chord (lock, log out or Force Quit) is never sent"
    static let appOnlyChordRefused = "bad_command: system shortcut (app search, app switcher, screenshot, Dock, "
        + "VoiceOver or a focus key) is not sent while keys go only to the shared app"
    static let modifiedTypeRefused = "bad_command: text is not typed while cmd or control is held (it would run "
        + "shortcuts); release them first"
    /// Chords loginwindow handles even when posted to one process (control+cmd+q
    /// posted to one pid locked a Mac): refused in every acting mode.
    static let sessionChords: [Set<String>] = [
        ["control", "cmd", "q"], ["cmd", "shift", "q"], ["cmd", "option", "shift", "q"],
        ["cmd", "option", "escape"], ["cmd", "option", "shift", "escape"],
    ]
    /// System shortcuts refused where keys go only to the shared app (Private
    /// Drive, Background), whether or not posting to a process reaches the
    /// system: app search, the app switcher, screenshots, the Dock, VoiceOver
    /// and the keyboard focus keys (menu bar, Dock, status menus).
    static let appOnlyChords: [Set<String>] = [
        ["cmd", "space"], ["cmd", "option", "space"], ["cmd", "tab"], ["cmd", "shift", "tab"],
        ["cmd", "option", "d"], ["cmd", "f5"], ["cmd", "option", "f5"],
        ["control", "f2"], ["control", "f3"], ["control", "f8"],
    ] + ["3", "4", "5"].flatMap { k -> [Set<String>] in [["cmd", "shift", k], ["cmd", "shift", "control", k]] }
    /// The chord as compared: names normalized, right-hand modifiers as left,
    /// fn and globe dropped (only control, cmd, option, shift and the main key count).
    static func chordKeys(_ keys: [String]) -> Set<String> {
        Set(keys.compactMap { name in
            let k = Keys.normalize(name) ?? name.lowercased()
            let base = k.hasPrefix("right") && k != "right" ? String(k.dropFirst(5)) : k
            return base == "fn" || base == "globe" ? nil : base
        })
    }
    /// Why these keys down together are never sent, or nil.
    static func refusedChord(_ keys: [String], appOnly: Bool) -> String? {
        let set = chordKeys(keys)
        if sessionChords.contains(set) { return sessionChordRefused }
        return appOnly && appOnlyChords.contains(set) ? appOnlyChordRefused : nil
    }
    static func isSessionChord(_ keys: [String]) -> Bool { sessionChords.contains(chordKeys(keys)) }
    /// Keys go only to the shared app: Private Drive and Background.
    var keysStayInApp: Bool { mode == .background || (mode == .drive && targetApp != nil && restrictClicksToTarget) }
    /// cmd or control is down, so typed text would run shortcuts.
    var shortcutModifierHeld: Bool { !Self.chordKeys(held.keys).isDisjoint(with: ["cmd", "control"]) }
    static let shortcutFlags = (Keys.modifierFlags["cmd"] ?? 0) | (Keys.modifierFlags["control"] ?? 0)
    /// Private Drive: the shared app's pid once keys went to it.
    private(set) var keyPID: pid_t?
    static let modifierNames: Set<String> = ["cmd", "control", "option", "shift", "fn", "rightcmd", "rightcontrol",
                                             "rightoption", "rightshift", "globe"]
    static func isKey(_ e: OSEvent) -> Bool { e.kind == .keyDown || e.kind == .keyUp || e.kind == .unicode }
    static let keysOffTarget = "target_not_front: the shared app is not in front; keys would reach another app"
    static let pressOffTarget = "target_not_front: the shared app did not come to the front; nothing was clicked"
    static let targetChanged = "target_changed: the shared app left the front while typing; stopped and released held keys"
    /// How long drive mode waits for the target to come forward after a click.
    public var frontmostWait: Double = 0.5
    /// How long a click waits for Freefall's own status pill to let it through.
    var pillWait: Double = 0.15
    /// How long `axType` polls `AXValue` after an AX write returns success, so
    /// asynchronous AX trees (Chromium/Electron `contenteditable`) settle before
    /// falling back to key events (which would otherwise insert a duplicate copy).
    public var axTypeSettleTimeout: Double = 0.2
    /// How long background `type` fallback polls `AXValue` after posting keys:
    /// a base plus a little per character typed (UTF-16 units, the way the
    /// keys go out), since Chromium and Electron update the value
    /// asynchronously and long text takes longer to land. 2000 characters
    /// reach the cap. Polling returns as soon as the text is seen.
    public var fallbackSettleBase: Double = 1.0
    public var fallbackSettlePerChar: Double = 0.002
    public var fallbackSettleMax: Double = 5.0
    var axTypeSleep: (useconds_t) -> Void = { usleep($0) }
    /// Drive mode: how long 'type' waits for keyboard focus to settle on a
    /// text input before it clicks the field again (InputFocus.swift).
    public var focusSettle: Double = 0.6
    /// Drive mode: how long the focused field's value may take to show typed text (0: not checked).
    /// Polling stops as soon as the text shows, so only a line that did not land waits it all.
    /// 0.6 s was too short for Safari's address bar after Cmd+L: the URL landed and the line
    /// still failed with typed_text_not_seen (case safari-005).
    public var typeLandWait: Double = 1.5
    /// Drive mode: how long a click waits to report the text input it focused.
    public var clickFocusWait: Double = 0.2
    var focusSleep: (useconds_t) -> Void = { usleep($0) }
    /// The focused element of this process is Mail's compose body under
    /// every MailComposeBody check. Replaceable in tests.
    var mailComposeBody: (pid_t) -> Bool = { MailComposeBody.isComposeBody(pid: $0) }
    /// The bundle id of a running process. Replaceable in tests.
    var bundleOfPID: (pid_t) -> String? = { NSRunningApplication(processIdentifier: $0)?.bundleIdentifier }
    /// Reads an app's keyboard focus. Replaceable in tests.
    var readFocus: (pid_t) -> FocusRead = { Executor.readAXFocus($0) }
    /// Event-driven macOS AXObserver watcher shared from `ClientSession` for
    /// instant wakeup on focus/window notifications.
    public weak var axWatcher: AXUIWatcher?
    /// Hit-tests an app at a Quartz global point. Replaceable in tests.
    var readElementAt: (pid_t, CGPoint) -> FocusRead = { Executor.readAXElement($0, at: $1) }
    /// The drive-mode left click just before, for the focus check of the next 'type'.
    var lastClickForFocus: PendingClick?

    public init(mode: InputMode, targetApp: String? = nil, poster: EventPoster? = nil, clock: SessionClock = SessionClock()) {
        self.mode = mode
        self.targetApp = targetApp
        // Dry-run and Guide never get a poster that can reach the OS.
        self.poster = poster ?? (mode == .dryRun || mode == .guide ? RecordingPoster() : CGEventPoster())
        self.clock = clock
    }

    public var inputBackend: String {
        switch mode {
        case .dryRun, .guide: return "none"
        case .background: return "ax+pid"
        case .drive: return "cgevent"
        }
    }

    /// Guide mode's refusal, for every command that is not guide-safe.
    public static let guideRefusal = "guide_mode: Guide never acts; point, circle or say instead"

    // MARK: - Target resolution

    /// Where a key line goes now, without waiting: an app, an app a
    /// Background `open` is still launching (keys wait for it), or none.
    public enum KeysTarget: Equatable {
        case app(pid_t)
        case launching(String)
        case none
    }

    /// `targetPID(at: nil)` without the launch wait, changing nothing: for the
    /// state report on the main thread, which must never block (public #3444).
    public func keysTarget() -> KeysTarget {
        if let name = targetApp { return Apps.find(name).map { .app($0.processIdentifier) } ?? .none }
        // Drive posts keys as HID events: they land in the app in front, as
        // `elementApp` and `focusIsSecure` say, whatever app an element line
        // last acted in. `press #N` in a browser, then `open "TextEdit"`,
        // reported the browser as where keys go, and a focus read of
        // TextEdit then counted as read in another app.
        if mode == .drive { return frontmostPID().flatMap { $0 == ownPID ? nil : .app($0) } ?? .none }
        if let path = launchingPath { return .launching(path) }
        if let last = lastPID { return .app(last) }
        if let f = frontmostPID(), f != ownPID { return .app(f) }
        return .none
    }

    /// Runs on the executor's queue: a key line may wait here for the app.
    public func targetPID(at point: CGPoint?) -> pid_t? {
        if targetApp == nil, let p = point, let pid = Apps.pidAt(p, excluding: [ownPID]) { return pid }
        switch keysTarget() {
        case .app(let pid): return pid
        case .none: return nil
        case .launching(let path):
            // A Background `open` of an app still launching: its keys wait for
            // it, and never go to the app used before or the one in front.
            guard let pid = waitRunning(path) else { return nil }
            launchingPath = nil
            lastPID = pid
            return pid
        }
    }

    // MARK: - Execute

    /// Marks the time this executor acts, so nothing it posts can approve
    /// the confirmation pill.
    var injected = InjectedInput.shared

    /// `confirmed`: the user said yes to this line (`WireCommand.confirmed`).
    /// Without it, typing into a password field is refused (`secure_field`).
    /// `activate` (`WireCommand.activate`): a Background `open` brings the
    /// app or folder forward; ignored for every other line and mode.
    public func execute(_ cmd: Command, mapping: Mapping?, confirmed: Bool = false, localMenu: Bool = false, activate: Bool = false) -> ExecOutcome {
        injected.begin()
        defer { injected.end() }
        commandDepth += 1
        defer { commandDepth -= 1 }
        if commandDepth == 1 { pillMoved = false }
        let selection = selectedAll
        selectedAll = nil
        // The click just before, for the focus check of a 'type'. A wait (or
        // anything that posts nothing) keeps it; any other input line drops it.
        let priorClick = lastClickForFocus
        if case .wait = cmd {} else if cmd.isMutating || cmd.element != nil { lastClickForFocus = nil }
        // Guide never acts: refused before planning, so nothing is posted or held.
        if mode == .guide && !cmd.isGuideSafe {
            return ExecOutcome(ok: false, error: Self.guideRefusal, via: "none")
        }
        // Lock, log out and Force Quit chords: never, whatever the mode or the
        // path (AX, pid or HID), including keys held earlier. Where keys go only
        // to the shared app, no system shortcut either. Text typed while cmd or
        // control is held would be shortcuts too.
        if mode != .dryRun && mode != .guide {
            if case .press(let keys) = cmd, let why = Self.refusedChord(held.keys + keys, appOnly: keysStayInApp) {
                return ExecOutcome(ok: false, error: why, via: "none")
            }
            if case .type = cmd, shortcutModifierHeld {
                return ExecOutcome(ok: false, error: Self.modifiedTypeRefused, via: "none")
            }
        }
        if cmd.element != nil {  // only executeElement acts on table ids
            return ExecOutcome(ok: false, error: "bad_command: element commands need an element table", via: "none")
        }
        if !confirmed, mode == .background || mode == .drive, Self.goesToFocusedField(cmd), typesIntoSecureField() {
            return Self.secureFieldRefusal
        }
        if case .menu(let path) = cmd {
            if mode == .dryRun { return ExecOutcome(ok: true, via: "dry-run", postedAt: clock.now()) }
            guard confirmed || (localMenu && MenuPath.isLocal(path)), held.keys.isEmpty, let pid = targetPID(at: nil), pid != ownPID,
                  frontmostPID() == pid, let item = MenuPath.resolve(path, pid: pid),
                  frontmostPID() == pid else {
                return ExecOutcome(ok: false, error: "menu unavailable or unconfirmed", via: "none")
            }
            let posted = clock.now()
            guard AXUIElementPerformAction(item, kAXPressAction as CFString) == .success else {
                return ExecOutcome(ok: false, error: "menu press failed", via: "ax-menu")
            }
            return ExecOutcome(ok: true, via: "ax-menu", postedAt: posted)
        }
        if case .open(let name) = cmd { return open(name, activate: activate) }
        // The picture travels with the wire command; the session calls copyPicture.
        if case .copyRegion = cmd { return copyPicture(nil) }
        var planHeld = held
        let planned: [OSEvent]
        do {
            planned = try EventPlanner.plan(documentEndsInText(cmd), mapping: mapping, held: &planHeld)
        } catch {
            return ExecOutcome(ok: false, error: "no_frame_mapping", via: "none")
        }
        let cursor: CGPoint? = cmd.point.flatMap { p in
            mapping.map { m in let g = m.toGlobal(Double(p.x), Double(p.y)); return CGPoint(x: g.x, y: g.y) }
        }
        if cmd.isShow {  // points and ink: the overlay draws them, in every mode
            return ExecOutcome(ok: true, via: "overlay", postedAt: clock.now(), cursor: cursor)
        }
        // A left click on an item of an open menu (a pop-up button's list, a
        // context or menu-bar menu): pressed through Accessibility. The menu
        // runs its own tracking loop: events posted to the app's process never
        // reach it (Background), and a posted click can miss it while it opens
        // or animates (real-119: "Dark" clicked again and again, the value
        // never changed). Not with a key or button held (a modified pick).
        // Not in Drive for a menu a web page draws itself: its script picks
        // the item on mouse events, and Chrome answers AXPress on it with
        // success while nothing happens (a video player's speed item pressed
        // seven times, its list never opened). The click goes out.
        if mode == .drive || mode == .background, case .click(_, _, let button, let count) = cmd,
           button == .left, count == 1, held.isEmpty, let p = cursor, let item = openMenuItemAt(p), menuItemInTarget(item),
           !(mode == .drive && inWebPage(item)) {
            if pressMenuItem(item) {
                return ExecOutcome(ok: true, via: "ax", postedAt: clock.now(), observed: item.summary, cursor: cursor)
            }
        }
        switch mode {
        case .guide:
            // Only guide-safe commands get here, and they plan no input
            // (a wait plans a sleep, which the session runs off this queue).
            return ExecOutcome(ok: true, via: "noop", postedAt: clock.now(), cursor: cursor)
        case .dryRun:
            held = planHeld
            for e in planned { try? poster.post(e, to: .system) }
            return ExecOutcome(ok: true, via: cmd.isMutating || cursor != nil ? "dry-run" : "noop", postedAt: clock.now(),
                               planned: planned, cursor: cursor)
        case .drive:
            // A release without a point (`release_mouse`) always goes through.
            if targetApp != nil, restrictClicksToTarget, planned.contains(where: { $0.kind == .mouseDown || $0.kind == .scroll || ($0.kind == .mouseUp && $0.x != nil) }) {
                // HID events land on the frontmost window under the point:
                // refuse any where that is not the target app's.
                OwnWindows.yieldPill()
                guard var stack = windowStack() else {
                    return ExecOutcome(ok: false, error: "no_target_app", via: "none", planned: planned, cursor: cursor)
                }
                // Freefall's own pill is over the point: it yields within a frame or two.
                let deadline = Date().addingTimeInterval(pillWait)
                while CaptureSource.offTarget(planned, stack: stack, pointer: pointerLocation())?.blocker?.owner == "Freefall",
                      Date() < deadline {
                    usleep(10_000)
                    stack = windowStack() ?? []
                }
                if let off = CaptureSource.offTarget(planned, stack: stack, pointer: pointerLocation()) {
                    let msg = Self.offTarget(app: targetApp ?? "the target app", blocker: off.blocker)
                    var out = ExecOutcome(ok: false, error: msg.error, via: "none", planned: planned, cursor: cursor)
                    out.localNote = msg.localNote
                    return out
                }
                if let press = planned.first(where: { $0.kind == .mouseDown }), let refused = frontBeforePress(press) {
                    return ExecOutcome(ok: false, error: refused, via: "none", planned: planned, cursor: cursor)
                }
            }
            // Private mode: HID keys go to whatever app is in front, and focus
            // can move between the chunks of one long `type`. Each key down
            // and each typed chunk first checks the bound target is still the
            // frontmost app; on a change nothing more is typed and held keys
            // are let go. (Whole-display Drive acts on any app, as before.)
            // Keys go to the shared app's process, not the HID stream, so a
            // panel that takes keyboard focus while the app stays in front
            // (Spotlight, Alfred, the emoji picker) and system shortcuts
            // (screenshots) never get them. Clicks stay HID events.
            var keyGuard: (() -> Bool)?
            var keysTo: PostTarget?
            if targetApp != nil, restrictClicksToTarget {
                if planned.contains(where: { $0.kind == .keyDown || $0.kind == .unicode }) {
                    guard let target = keyTarget() else {
                        releaseAll()  // keys an earlier `hold` line left down
                        return ExecOutcome(ok: false, error: "no_target_app", via: "none", planned: planned, cursor: cursor)
                    }
                    // Brought forward for the first key only, never once
                    // anything was typed.
                    guard comesToFront(target) else {
                        releaseAll()
                        return ExecOutcome(ok: false, error: Self.keysOffTarget, via: "none", planned: planned, cursor: cursor)
                    }
                    keyGuard = { [unowned self] in self.frontmostPID() == target.pid && self.targetAlive(target) }
                    keyPID = target.pid
                }
                // A release goes where its key went down.
                keysTo = keyPID.map { .process($0) }
            }
            // Never Freefall itself: a click on its command box or Settings
            // switched the app to Dry-run once. Private Drive refuses its
            // windows above as another app's; elsewhere HID events land on
            // whatever is on top, and keys on the app in front.
            if let why = ownWindowRefusal(planned, keysToPID: keysTo != nil) {
                return ExecOutcome(ok: false, error: "stale_target", via: "none", observed: ["detail": why],
                                   planned: planned, cursor: cursor)
            }
            // An open menu takes the keys while the app still names the field
            // behind it as focused (real-046: the Apple menu, opened by a click
            // at 0 0, took "Sound" typed for the Settings search field, and its
            // type-select highlighted an item that Return would have picked).
            // Nothing is sent and the menu is left as it is. Escape alone (what
            // closes it) and modifier keys still go out.
            if Self.keysReachMenu(planned), let pid = keysTo != nil ? keyPID : frontmostPID(), menuTakesKeys(pid) {
                return ExecOutcome(ok: false, error: "stale_target", via: "none", observed: ["detail": Self.menuTakesKeysRefusal],
                                   planned: planned, cursor: cursor)
            }
            // Keys land in whatever has keyboard focus: type only into a
            // verified text input (InputFocus.swift), else type nothing.
            var typedInto: FocusedInput?
            var valueBefore: String?
            var selectionBefore: String?
            var webBefore: String?
            if case .type(let text) = cmd, Self.typesText(text), !planned.isEmpty {
                let click = priorClick.flatMap { clock.now() - $0.time <= Self.pendingClickTTL ? $0 : nil }
                let boundPID = keysTo != nil ? keyPID : nil
                switch verifyInputFocus(pid: { [unowned self] in boundPID ?? self.frontmostPID() }, click: click) {
                case .failed(let why):
                    return ExecOutcome(ok: false, error: "\(Self.inputNotFocused): \(why); nothing was typed. Click inside "
                        + "the text field itself (or use type #N), then type again", via: "none", planned: planned, cursor: cursor)
                case .verified(let f):
                    // The wait (and a click on the field again) above can end
                    // in a password field the check before it did not see:
                    // never typed into without the user's yes, as there.
                    if !confirmed, f.isSecure || typesIntoSecureField() {
                        return ExecOutcome(ok: false, error: Self.secureFieldRefusal.error, via: "none",
                                           observed: Self.secureFieldRefusal.observed, planned: planned, cursor: cursor)
                    }
                    typedInto = f
                    valueBefore = f.isSecure ? nil : f.readValue()
                    selectionBefore = f.isSecure ? nil : f.readSelectedText()
                    webBefore = f.isSecure ? nil : f.readWebText?()
                case .unverifiable:
                    // Public #1368 review: never type into whatever happens to
                    // have focus. Accessibility cannot say which field that is,
                    // so nothing is typed and the brain tells the model why.
                    return ExecOutcome(ok: false, error: "\(Self.inputNotFocused): \(Self.focusUnreadable); nothing was typed. "
                        + "Use type #N with the field's id, or ask the user to type it", via: "none", planned: planned, cursor: cursor)
                }
            }
            var focusBefore: FocusedInput?
            if case .press(let keys) = cmd, !Set(keys).isSubset(of: Self.modifierNames) {
                focusBefore = focusBeforePress(pid: keysTo != nil ? keyPID : nil)
            }
            let copy = copyProbe(cmd, keysPID: keysTo != nil ? keyPID : nil)
            let t = clock.now()
            do {
                try postAll(planned, to: .system, keysTo: keysTo, beforeKey: keyGuard)
            } catch is TargetLeftFront {
                // Keys stop only on the pid path, so what went out went to the pid.
                return ExecOutcome(ok: false, error: Self.targetChanged, via: keysTo != nil ? "pid-events" : "hid-events",
                                   postedAt: t, planned: planned, cursor: cursor)
            } catch let refused as RefusedKeys {
                return ExecOutcome(ok: false, error: refused.message, via: "none", planned: planned, cursor: cursor)
            } catch {
                return ExecOutcome(ok: false, error: "\(error)", via: "hid-events", planned: planned, cursor: cursor)
            }
            // Keys posted to the shared app's process are not HID events.
            let via = planned.isEmpty ? "noop"
                : keysTo != nil && planned.allSatisfy({ Self.isKey($0) || $0.kind == .sleep }) ? "pid-events" : "hid-events"
            var observed: [String: String] = [:]
            if let f = typedInto {
                observed = f.report
                observed["focus_verified"] = "true"
                // The app the keys went to: some apps' fields never show their text.
                let typedBundle = ((keysTo != nil ? keyPID : nil) ?? frontmostPID()).flatMap(bundleOfPID)
                // Never report success for text the field does not show.
                if case .type(let text) = cmd, Self.checksLanding(text),
                   textLanded(text, before: valueBefore, webBefore: webBefore, in: f, bundle: typedBundle,
                              selected: selectionBefore) == false {
                    return ExecOutcome(ok: false, error: "\(Self.typedTextNotSeen): the keys were sent but \(f.describe) does "
                        + "not show the text; check the screen before typing again", via: via, postedAt: t, observed: observed,
                        planned: planned, cursor: cursor)
                }
                if case .type(let text) = cmd, Self.checksLines(text), linesLanded(text, before: valueBefore, in: f, bundle: typedBundle) == false {
                    return ExecOutcome(ok: false, error: "\(Self.typedTextNotSeen): the keys were sent but \(f.describe) does "
                        + "not show every line of the text (the line breaks may have landed without it); check the screen "
                        + "before typing again", via: via, postedAt: t, observed: observed, planned: planned, cursor: cursor)
                }
            }
            if case .click(_, _, let button, let count) = cmd, button == .left, count == 1, let p = cursor, let m = mapping {
                lastClickForFocus = PendingClick(command: cmd, mapping: m, at: p, time: clock.now())
                observed.merge(focusAfterClick(at: p)) { a, _ in a }
            } else if case .press(let keys) = cmd, !Set(keys).isSubset(of: Self.modifierNames) {
                // A key that may move focus (Cmd+L, Tab): report where it went,
                // once it is another field than before the key.
                observed.merge(focusAfterPress(before: focusBefore)) { a, _ in a }
                observed.merge(copiedText(copy)) { a, _ in a }
            }
            if pillMoved { observed["pill_moved"] = "true" }  // logged with the result
            return ExecOutcome(ok: true, via: via, postedAt: t, observed: observed, planned: planned, cursor: cursor)
        case .background:
            return background(cmd, planned: planned, planHeld: planHeld, cursor: cursor, selection: selection, mapping: mapping)
        }
    }

    /// `beforeKey`: checked before each key down and unicode chunk; false
    /// stops the batch (held keys are released) with `TargetLeftFront`.
    /// `keysTo`: where key and unicode events go instead of `target`
    /// (Private Drive: the shared app's pid).
    func postAll(_ evs: [OSEvent], to target: PostTarget, keysTo: PostTarget? = nil, beforeKey: (() -> Bool)? = nil) throws {
        do {
            for e in evs {
                if let beforeKey, e.kind == .keyDown || e.kind == .unicode, !beforeKey() { throw TargetLeftFront() }
                // Lock, log out and Force Quit chords reach loginwindow even when
                // posted to one process: never, in any acting mode, however the
                // keys were held. Nor system shortcuts where keys stay in the
                // app, nor text while cmd or control is down.
                if e.kind == .keyDown, let key = e.key, let why = Self.refusedChord(held.keys + [key], appOnly: keysStayInApp) {
                    throw RefusedKeys(message: why)
                }
                if e.kind == .unicode, shortcutModifierHeld || e.flags & Self.shortcutFlags != 0 {
                    throw RefusedKeys(message: Self.modifiedTypeRefused)
                }
                try poster.post(e, to: Self.isKey(e) ? keysTo ?? target : target)
                if e.kind != .sleep { postedCount += 1 }
                let at = e.x.flatMap { x in e.y.map { CGPoint(x: x, y: $0) } }
                // Track only events actually posted, including partial chords and drags.
                switch e.kind {
                case .keyDown:
                    if let key = e.key, !held.keys.contains(key) { held.keys.append(key) }
                case .keyUp: held.keys.removeAll { $0 == e.key }
                case .mouseDown:
                    held.button = e.button
                    pressedAt = at ?? lastPoint  // `hold mouse` goes down where the last move left the pointer
                case .mouseUp:
                    held.button = nil
                    pressedAt = nil
                default: break
                }
                if let at { lastPoint = at }
            }
        } catch {
            releaseAll()
            throw error
        }
    }

    func background(_ cmd: Command, planned: [OSEvent], planHeld: HeldState, cursor: CGPoint?, selection: SelectedAll?,
                    mapping: Mapping? = nil) -> ExecOutcome {
        func fail(_ why: String) -> ExecOutcome { ExecOutcome(ok: false, error: why, via: "none", planned: planned, cursor: cursor) }

        switch cmd {
        case .say, .done, .note, .taskAdd, .taskActivate, .taskDone:
            return ExecOutcome(ok: true, via: "noop", postedAt: clock.now(), planned: planned)
        case .wait(let ms):
            usleep(useconds_t(max(0, ms)) * 1000)
            return ExecOutcome(ok: true, via: "noop", postedAt: clock.now(), planned: planned)
        case .inspect:
            guard let p = cursor, let pid = targetPID(at: p) else { return fail("no_target_app") }
            let node = AXNode.application(pid: pid).element(at: p)
            return ExecOutcome(ok: true, via: "ax-read", postedAt: clock.now(), observed: node?.summary ?? [:], planned: planned, cursor: cursor)
        default:
            break
        }

        guard let pid = targetPID(at: cursor) else { return fail("no_target_app") }
        // Never Freefall itself (a shared app named Freefall, a pid it was told).
        if pid == ownPID {
            return ExecOutcome(ok: false, error: "stale_target", via: "none",
                               observed: ["detail": "the events would go to Freefall itself; nothing was posted"])
        }
        if !held.isEmpty && lastPID != pid {
            releaseAll()
            return fail("target_changed")
        }
        // A file window (Open or Save) run by macOS's panel service: neither
        // AX nor events to a pid reach it here, yet both report success
        // (public #2977). Refuse before anything is sent, never a false ok.
        if let why = Self.fileWindowRefusal(planned, windows: serviceFileWindows(pid)) {
            return fail(why)
        }
        lastPID = pid
        launchingPath = nil  // a click on another app names where keys go now
        if let selection, case .type(let text) = cmd {
            return replaceSelection(selection, text: text, pid: pid, requested: nil, planned: planned)
        }
        let app = AXNode.application(pid: pid)

        // Chromium browsers and Electron apps: their pages take no mouse
        // events posted to the process, and show their tree to Accessibility
        // only once asked (public #2526, #2137, #1297).
        let web = planned.contains(where: { $0.kind == .mouseDown }) && webContentApp(pid)
        if web { exposeWebTree(pid) }

        // AX first.
        switch preferAX ? cmd : .wait(ms: 0) {
        case .click(_, _, let button, let count) where button == .left && count == 1:
            if let p = cursor {
                if let out = axClickAt(pid, p, web, planned) { return out }
                // A page whose tree was just asked for builds it in the
                // background: look again for a short while.
                let deadline = clock.now() + (web ? webTreeWait : 0)
                while clock.now() < deadline {
                    usleep(50_000)
                    if let out = axClickAt(pid, p, web, planned) { return out }
                }
            }
        case .type(let text):
            if let out = backgroundAXType(text, app: app, planned: planned) { return out }
        case .press(let keys) where Self.isSelectAll(keys, held: planHeld):
            if let node = app.focused, node.pid == pid, node.isText, !node.isSecure {
                guard let process = ProcessIdentity.of(pid) else { return fail("stale_target") }
                return selectAll(field: AXTextField(node), pid: pid, planned: planned) { requested in
                    guard ProcessIdentity.stillBound(process, current: ProcessIdentity.of(pid)),
                          let focused = app.focused, focused.pid == pid, CFEqual(focused.element, node.element),
                          focused.isText, !focused.isSecure, focused.enabled else { return false }
                    return requested.map { CFEqual($0.element, focused.element) } ?? true
                }
            }
        case .press(let keys) where keys.count == 1:
            if let out = axPress(keys[0], app: app, planned: planned) { return out }
        case .scroll(_, _, let dx, let dy) where held.isEmpty:
            // A scroll posted to the process moves nothing (public #2673).
            if let p = cursor {
                let d = mapping.map { $0.scaleDelta(Double(dx), Double(dy)) } ?? (Double(dx), Double(dy))
                if let out = axScroll(scrollersAt(pid, p), dx: d.0, dy: d.1, planned: planned, cursor: p) { return out }
            }
        default:
            break
        }

        // A page in such an app drops mouse events posted to its process, so
        // posting them would report a click that never happened. Only the
        // app's own controls (tab strip, toolbar), shown to be outside any
        // page, keep the events; a point that cannot be placed (no hit yet, a
        // busy app, a very deep page) is refused.
        if web {
            let native = (cursor ?? lastPoint).map { onNativeUI(pid, $0) } ?? false
            if !native { return fail(Self.webClickRefused) }
        }

        // Fallback: events to the process; the real pointer stays put.
        if case .type(let text) = cmd, !text.isEmpty {
            return backgroundTypeFallback(text, planned: planned, pid: pid, field: backgroundField(app: app),
                                          cursor: cursor)
        }
        let copy = copyProbe(cmd, keysPID: pid)
        let t = clock.now()
        do {
            try postAll(planned, to: .process(pid))
        } catch let refused as RefusedKeys {
            return fail(refused.message)
        } catch {
            return fail("\(error)")
        }
        var observed: [String: String] = ["pid": String(pid)]
        if let f = app.focused { observed.merge(f.summary.mapValues { $0 }, uniquingKeysWith: { a, _ in a }) }
        observed.merge(copiedText(copy)) { a, _ in a }
        return ExecOutcome(ok: true, via: planned.isEmpty ? "noop" : "pid-events", postedAt: t, observed: observed, planned: planned, cursor: cursor)
    }

    /// The focused (or last focused) text field of the target app, as the
    /// seam `backgroundAXType` / `backgroundTypeFallback` operate on.
    func backgroundField(app: AXNode) -> AXTextField? {
        let candidates = [app.focused, lastFocused].compactMap { $0 }.filter { $0.isText && $0.pid == app.pid }
        guard let node = candidates.first else { return nil }
        return AXTextField(node, app: app)
    }

    /// AX typing for background `type`: try the focused field, else
    /// `lastFocused`. If AX inserts nothing while that field is not focused,
    /// focus it through AX and retry once before falling back to pid events.
    func backgroundAXType(_ text: String, app: AXNode, planned: [OSEvent]) -> ExecOutcome? {
        guard !text.isEmpty else { return nil }
        let focused = app.focused
        let candidates = [focused, lastFocused].compactMap { $0 }.filter { $0.isText && $0.pid == app.pid }
        guard let node = candidates.first else { return nil }
        let field = AXTextField(node, app: app)
        let isFocused = focused.map { $0.isText && $0.pid == app.pid && CFEqual($0.element, node.element) } ?? false
        return backgroundAXType(text, focusedField: isFocused ? field : nil,
                                lastFocusedField: isFocused ? nil : field,
                                planned: planned, onRefocus: { self.lastFocused = node })
    }

    /// Testable seam for background AX typing: choose the focused field if
    /// present, else the last focused one, and retry once after focusing.
    func backgroundAXType(_ text: String, focusedField: AXTextField?, lastFocusedField: AXTextField?,
                          planned: [OSEvent], onRefocus: () -> Void = {}) -> ExecOutcome? {
        guard !text.isEmpty, let field = focusedField ?? lastFocusedField else { return nil }
        if let out = axType(text, field: field, planned: planned) { return out }
        guard !field.isFocused(), field.focus() else { return nil }
        onRefocus()
        return axType(text, field: field, planned: planned)
    }

    /// Background `type` fallback: post keys to the process, then confirm
    /// through AX that the target field received `text`. A secure field is
    /// never read back or logged: posted events are trusted as they are.
    func backgroundTypeFallback(_ text: String, planned: [OSEvent], pid: pid_t, field: AXTextField?,
                                observed base: [String: String] = [:], cursor: CGPoint? = nil) -> ExecOutcome {
        let before: String?
        if let field, !field.isSecure {
            before = field.readValue() ?? ""
        } else {
            before = nil
        }
        let t = clock.now()
        do {
            try postAll(planned, to: .process(pid))
        } catch {
            return ExecOutcome(ok: false, error: "\(error)", via: "none", planned: planned, cursor: cursor)
        }
        var observed = base
        observed["pid"] = String(pid)
        if let field {
            var summary = field.summary()
            if field.isSecure { summary.removeValue(forKey: "value") }
            observed.merge(summary, uniquingKeysWith: { a, _ in a })
        }
        // A trailing line break can submit or end editing instead of landing
        // in the value: check the text before it. Only line breaks: nothing
        // to read back, so the posted events stand.
        let expected = Self.textToVerify(text)
        if field?.isSecure == true || expected.isEmpty {
            return ExecOutcome(ok: true, via: planned.isEmpty ? "noop" : "pid-events", postedAt: t,
                               observed: observed, planned: planned, cursor: cursor)
        }
        // A chat field that sends on the line break clears itself. A cleared
        // field proves the send only when it held text before the keys (it
        // changed) or the text was seen on a poll (that poll already confirms
        // it). An empty field that stays empty cannot tell a send that cleared
        // the box before the first read from keys that never arrived: that
        // case is reported as unconfirmed, neither ok nor failed.
        let clearsOnSend = expected.count < text.count
        let heldTextBefore = before.map { !Self.isClearedAXValue($0) } ?? false
        let timeout = fallbackSettleTimeout(characters: text.utf16.count)
        guard let field, let before else {
            // Keys that need no text field (Calculator, a canvas, a game) are
            // not wrong, and nothing here can tell: unconfirmed, so the brain
            // judges the screen instead and never takes it as proof (#214).
            observed["detail"] = "no readable text field in the target app; the text could not be confirmed"
            observed["confirm"] = Self.unconfirmed
            return ExecOutcome(ok: true, via: "pid-events", postedAt: t,
                               observed: observed, planned: planned, cursor: cursor)
        }
        let seen = waitForAXValue(field, timeout: timeout, matching: {
            Self.didAXInsert(expected, before: before, after: $0, requireCountIncrease: true)
                || (clearsOnSend && heldTextBefore && Self.isClearedAXValue($0))
        })
        guard let after = seen else {
            if clearsOnSend && !heldTextBefore, let last = field.readValue(), Self.isClearedAXValue(last) {
                observed["value"] = last
                observed["confirm"] = Self.unconfirmed
                observed["detail"] = "the field was empty before and after the line break: the text may have been "
                    + "sent before it could be read, or the keys never arrived"
                return ExecOutcome(ok: true, via: "pid-events", postedAt: t, observed: observed, planned: planned,
                                   cursor: cursor)
            }
            observed["detail"] = "the focused field's text did not change after the keys were posted"
            return ExecOutcome(ok: false, error: "type_not_delivered", via: "pid-events", postedAt: t,
                               observed: observed, planned: planned, cursor: cursor)
        }
        observed["value"] = after
        if clearsOnSend && Self.isClearedAXValue(after) {
            observed["detail"] = "the field held text and cleared after the line break; treated as sent"
        }
        return ExecOutcome(ok: true, via: planned.isEmpty ? "noop" : "pid-events", postedAt: t,
                           observed: observed, planned: planned, cursor: cursor)
    }

    /// `observed["confirm"]` for a command whose keys were posted but whose
    /// effect could not be confirmed or ruled out. Sent with `ok: true` (the
    /// keys went out; nothing to undo), the brain reports it as unconfirmed.
    public static let unconfirmed = "unconfirmed"

    /// Fallback read-back window: never shorter than `axTypeSettleTimeout`.
    func fallbackSettleTimeout(characters: Int) -> Double {
        let scaled = min(fallbackSettleMax, fallbackSettleBase + fallbackSettlePerChar * Double(max(0, characters)))
        return max(axTypeSettleTimeout, scaled)
    }

    /// An empty field, or a `contenteditable` holding only its empty-block line break.
    static func isClearedAXValue(_ s: String) -> Bool {
        normalizeAXText(s).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    // MARK: - File windows from the panel service (public #2977)

    /// The process that draws Open and Save panels for apps that do not run
    /// their own (Safari's "Choose File" window, sandboxed apps).
    static let panelServiceBundleID = "com.apple.appkit.xpc.openAndSavePanelService"
    static let fileWindowRefused = "file_window_unreachable: a macOS file window (Open or Save) is open there, and "
        + "Background mode cannot click or type in it; nothing was sent. Ask the user to close or use it, or to "
        + "switch to Drive mode"

    /// Global rects (Quartz points) of the panel service's file windows over
    /// `pid`'s windows; all of them when `pid` is the panel service itself.
    /// Replaceable in tests.
    public lazy var serviceFileWindows: (pid_t) -> [CGRect] = { pid in
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return []
        }
        var known: [pid_t: Bool] = [:]
        return Self.fileWindows(info, over: pid) { owner in
            if let k = known[owner] { return k }
            let found = NSRunningApplication(processIdentifier: owner)?.bundleIdentifier == Self.panelServiceBundleID
            known[owner] = found
            return found
        }
    }

    /// From CGWindowListCopyWindowInfo rows (front to back): the panel
    /// service's windows that sit in front of one of `pid`'s windows and
    /// overlap it (a sheet or a panel the app opened). A panel of another
    /// app's elsewhere on screen does not count.
    static func fileWindows(_ info: [[String: Any]], over pid: pid_t, isPanelService: (pid_t) -> Bool) -> [CGRect] {
        let service = isPanelService(pid)
        var panels: [CGRect] = []
        var out: [CGRect] = []
        for w in info {
            guard let owner = (w[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value,
                  let b = w[kCGWindowBounds as String] as? [String: CGFloat] else { continue }
            if let a = (w[kCGWindowAlpha as String] as? NSNumber)?.doubleValue, a <= 0 { continue }
            let r = CGRect(x: b["X"] ?? 0, y: b["Y"] ?? 0, width: b["Width"] ?? 0, height: b["Height"] ?? 0)
            if owner == pid {
                if service { out.append(r); continue }
                // The panels in front of this window that overlap it.
                for p in panels where p.intersects(r) && !out.contains(p) { out.append(p) }
            } else if isPanelService(owner) {
                panels.append(r)
            }
        }
        return out
    }

    /// Why these planned events would go nowhere, or nil: a key or text while
    /// such a file window is open (it has the keyboard), or a press, move,
    /// drag or scroll inside one. Releases always go through.
    static func fileWindowRefusal(_ planned: [OSEvent], windows: [CGRect]) -> String? {
        guard !windows.isEmpty else { return nil }
        let inside: (CGPoint) -> Bool = { p in windows.contains { $0.contains(p) } }
        for e in planned {
            switch e.kind {
            case .keyDown, .unicode:
                return fileWindowRefused
            case .mouseDown, .mouseMove, .mouseDrag, .scroll:
                if let x = e.x, let y = e.y, inside(CGPoint(x: x, y: y)) { return fileWindowRefused }
            default:
                break
            }
        }
        return nil
    }

    /// Background clicks into a Chromium browser or an Electron app: nothing
    /// pressable or focusable was found at the point through Accessibility,
    /// and its pages ignore mouse events posted to the process.
    static let webClickRefused = "background_web_click: this app's web pages ignore background clicks, and no link, "
        + "button or field was found at that point, so nothing was clicked"

    /// A Chromium browser or an Electron app. Replaceable in tests.
    public lazy var webContentApp: (pid_t) -> Bool = { pid in
        let running = NSRunningApplication(processIdentifier: pid)
        let electron = running?.bundleURL?.appendingPathComponent("Contents/Frameworks/Electron Framework.framework")
        return SecureFieldMask.wantsManualAccessibility(
            bundleID: running?.bundleIdentifier,
            electron: electron.map { FileManager.default.fileExists(atPath: $0.path) } ?? false)
    }
    /// Asks the app to build its pages' accessibility tree (once per process;
    /// set back when the session ends). Replaceable in tests.
    var exposeWebTree: (pid_t) -> Void = { SecureFieldMask.enableManualAccessibility(pid: $0) }
    /// The AX press or focus for a left click at a global point, or nil when
    /// none applies. `web`: a page in a Chromium browser or an Electron app.
    /// Replaceable in tests.
    lazy var axClickAt: (pid_t, CGPoint, Bool, [OSEvent]) -> ExecOutcome? = { [unowned self] pid, p, web, planned in
        guard let hit = self.backgroundHit(pid, p) else { return nil }
        return self.axClick(hit, planned: planned, cursor: p, web: web)
    }
    /// The point is on the app's own controls, shown to be outside any web
    /// page (`provenNative`). Replaceable in tests.
    lazy var onNativeUI: (pid_t, CGPoint) -> Bool = { pid, p in
        guard let hit = Self.appForHitTest(pid).elementOrDeepest(at: p) else { return Self.provenNative(nil) }
        var roles: [String] = []
        var node: AXNode? = hit
        var top: AXNode?
        while let n = node, roles.count < Self.nativeWalkLimit {
            roles.append(n.role)
            if n.role == "AXWindow" || n.role == "AXApplication" { top = n; break }
            node = n.parent
        }
        // A window whose page tree is not built yet shows no AXWebArea at all,
        // so its page would pass as the window itself.
        let built = top.map { w in w.first(maxNodes: 2000) { $0.role == "AXWebArea" } != nil } ?? false
        return Self.provenNative(roles, pageTreeBuilt: built)
    }
    /// How far up a point's ancestry is followed to place it.
    static let nativeWalkLimit = 64

    /// The roles from the element at a point up its parents (nil: the hit
    /// test found nothing) show native app UI: they reach the window or the
    /// application with no web page (AXWebArea) on the way. Anything else
    /// (no hit, a walk cut short, a page) is not shown to be native, nor is
    /// anything in a window whose page tree is not built (`pageTreeBuilt`
    /// false: no AXWebArea anywhere in it, so a page cannot be told from
    /// the window).
    static func provenNative(_ roles: [String]?, pageTreeBuilt: Bool = true) -> Bool {
        guard pageTreeBuilt, let roles, let top = roles.last, top == "AXWindow" || top == "AXApplication" else { return false }
        return !roles.contains("AXWebArea")
    }
    /// Whether an open menu of the app at a pid takes its keys while the
    /// focus is outside it (`AXSearch.menuTakingKeys`). Replaceable in tests.
    public lazy var menuTakesKeys: (pid_t) -> Bool = { pid in AXSearch.menuTakingKeys(pid: pid) != nil }

    static let menuTakesKeysRefusal = "a menu is open and takes the keys; close it first"

    /// Planned events that an open menu would take: typed text, or a key
    /// down other than a modifier or Escape (Escape alone closes the menu,
    /// which is what the refusal asks for).
    static func keysReachMenu(_ planned: [OSEvent]) -> Bool {
        planned.contains { e in
            if e.kind == .unicode { return true }
            guard e.kind == .keyDown else { return false }
            guard let key = e.key else { return true }
            return !modifierNames.contains(key) && key != "escape"
        }
    }

    /// The item of an open menu at a global point, of an app other than
    /// Freefall, or nil. The app answers its own hit test first, so
    /// Freefall's overlay cannot hide its menu: while the pointer is over a
    /// pill the overlay takes mouse events, and a system-wide hit test
    /// then fails anywhere on that screen (probe on a test Mac: error -25208,
    /// while Safari's own element still found its menu item). Replaceable
    /// in tests.
    public lazy var openMenuItemAt: (CGPoint) -> AXNode? = { [unowned self] p in
        var hits: [AXNode] = []
        let target = self.targetApp.flatMap { Apps.find($0)?.processIdentifier }
        if let pid = Self.menuHitPID(target: target, under: Apps.pidAt(p, excluding: [self.ownPID]), own: self.ownPID) {
            let app = AXNode.application(pid: pid)
            AXUIElementSetMessagingTimeout(app.element, 0.1)
            if let h = app.element(at: p) { hits.append(h) }
        }
        if hits.isEmpty {
            let sys = AXNode.systemWide
            AXUIElementSetMessagingTimeout(sys.element, 0.1)
            if let h = sys.element(at: p), h.pid != self.ownPID { hits.append(h) }
        }
        guard let hit = hits.first else { return nil }
        var roles: [String] = []
        var nodes: [AXNode] = []
        var n: AXNode? = hit
        while let x = n, roles.count < 4 {
            roles.append(x.role)
            nodes.append(x)
            n = x.parent
        }
        guard let i = Self.openMenuItemIndex(roles), nodes[i].enabled else { return nil }
        return nodes[i]
    }

    /// Whose element answers the menu hit test at a point: the shared app,
    /// else the app whose window is under it (Freefall excluded). Never
    /// Freefall itself: its overlay covers every screen.
    static func menuHitPID(target: pid_t?, under: pid_t?, own: pid_t) -> pid_t? {
        guard let pid = target ?? under, pid != own, pid > 0 else { return nil }
        return pid
    }

    /// Where, in the roles from a hit up its parents, the menu item of an
    /// open menu is: an AXMenuItem (the hit or up to two levels up, for its
    /// title or image) whose parent is an AXMenu. Nil otherwise: a menu bar
    /// title (AXMenuBarItem) is not an open menu's item.
    static func openMenuItemIndex(_ roles: [String]) -> Int? {
        for (i, r) in roles.prefix(3).enumerated() where r == "AXMenuItem" {
            return i + 1 < roles.count && roles[i + 1] == "AXMenu" ? i : nil
        }
        return nil
    }

    /// Presses a menu item. Replaceable in tests.
    var pressMenuItem: (AXNode) -> Bool = { $0.perform(kAXPressAction) }

    /// The part of a menu an element is, by its role: an item, or the
    /// button that opens one. Nil for anything else.
    enum WebMenuPart: Equatable { case item, opener }
    static func pageSelect(role: String, inPage: Bool, bundle: String?) -> Bool {
        guard inPage, role == "AXPopUpButton", let bundle else { return false }
        return bundle == "com.apple.Safari" || bundle == "com.apple.SafariTechnologyPreview"
            || SecureFieldMask.chromiumBrowsers.contains(bundle)
    }

    static func webMenuPart(role: String) -> WebMenuPart? {
        switch role {
        case "AXMenuItem": return .item
        case "AXPopUpButton", "AXMenuButton": return .opener
        default: return nil
        }
    }

    /// The element sits in a web page: an AXWebArea up its parents before
    /// the window. Replaceable in tests.
    lazy var inWebPage: (AXNode) -> Bool = { node in
        AXUIElementSetMessagingTimeout(node.element, 0.2)
        var n: AXNode? = node.parent
        for _ in 0..<Executor.nativeWalkLimit {
            guard let x = n else { return false }
            AXUIElementSetMessagingTimeout(x.element, 0.2)
            switch x.role {
            case "AXWebArea": return true
            case "AXWindow", "AXApplication": return false
            default: n = x.parent
            }
        }
        return false
    }

    /// Browsers by bundle id, for their address bar: the Chromium ones, Safari
    /// and Firefox.
    static let addressBarBrowsers: Set<String> = SecureFieldMask.chromiumBrowsers.union([
        "com.apple.Safari", "com.apple.SafariTechnologyPreview",
        "org.mozilla.firefox", "org.mozilla.firefoxdeveloperedition", "org.mozilla.nightly",
    ])
    static let addressBarRoles: Set<String> = ["AXTextField", "AXComboBox", "AXSearchField"]

    /// A browser's own address bar: a text field of a browser outside any web
    /// page. Told by its role and place, not its name, which differs per
    /// browser and language. Text put into it through AX shows there, but the
    /// browser never goes to the address (a live run typed a URL into it and
    /// Return opened nothing), so it gets keys, as a person types.
    static func browserAddressBar(role: String?, bundleID: String?, inWebPage: () -> Bool) -> Bool {
        guard let role, addressBarRoles.contains(role), let bundleID, addressBarBrowsers.contains(bundleID) else { return false }
        return !inWebPage()
    }

    /// `type #N` in Drive into a browser's address bar: keys only, never AX insert.
    func typesAsKeys(role: String?, pid: pid_t, inWebPage: () -> Bool) -> Bool {
        mode == .drive && Self.browserAddressBar(role: role, bundleID: bundleIDOf(pid), inWebPage: inWebPage)
    }

    /// The app's bundle id. Replaceable in tests.
    lazy var bundleIDOf: (pid_t) -> String? = { NSRunningApplication(processIdentifier: $0)?.bundleIdentifier }

    /// Select the whole text of the address bar before the keys, as a click
    /// there does, so the keys replace the address instead of adding to it.
    /// Best effort: a field that does not take the range keeps the caret
    /// where the browser put it. Never on a password field.
    static func selectWholeText(_ field: AXTextField) -> Bool {
        guard !field.isSecure, let value = field.readValue(), field.isSettable(kAXSelectedTextRangeAttribute) else { return false }
        return field.setRange(NSRange(location: 0, length: value.utf16.count))
    }

    /// A menu of the page is open: the opener says it is expanded, or the
    /// app's focus is on a menu item or in a menu (YouTube moves focus to
    /// the first item). Replaceable in tests.
    lazy var webMenuOpen: (AXNode) -> Bool = { opener in
        AXUIElementSetMessagingTimeout(opener.element, 0.2)
        if (opener.attr("AXExpanded") as? Bool) == true { return true }
        let app = AXNode.application(pid: opener.pid)
        AXUIElementSetMessagingTimeout(app.element, 0.2)
        guard let f = app.focused else { return false }
        return f.role == "AXMenuItem" || f.role == "AXMenu" || f.parent?.role == "AXMenu"
    }

    /// How long a press on a page's menu button waits for the menu to show.
    var webMenuWait: Double = 0.8

    /// After a press on a page's menu button: "opened" once its menu shows
    /// (checked every 50 ms, up to `webMenuWait`), "not_opened" when none
    /// did, "closed" when one was open before the press and is gone.
    func waitWebMenu(_ opener: AXNode, wasOpen: Bool) -> String {
        if wasOpen { usleep(150_000); return webMenuOpen(opener) ? "opened" : "closed" }
        let deadline = Date().addingTimeInterval(webMenuWait)
        repeat {
            if webMenuOpen(opener) { return "opened" }
            usleep(50_000)
        } while Date() < deadline
        return webMenuOpen(opener) ? "opened" : "not_opened"
    }

    /// An element's frame now, in global points. Replaceable in tests.
    lazy var itemFrame: (AXNode) -> CGRect? = { node in
        AXUIElementSetMessagingTimeout(node.element, 0.2)
        return node.frame
    }
    /// What the app hits at a global point: the call the inspect line uses.
    /// Replaceable in tests.
    lazy var hitAt: (pid_t, CGPoint) -> AXNode? = { pid, p in Executor.appForHitTest(pid).element(at: p) }
    /// An element's parent, for the hit check. Replaceable in tests.
    lazy var parentOf: (AXNode) -> AXNode? = { node in
        AXUIElementSetMessagingTimeout(node.element, 0.2)
        return node.parent
    }
    /// How long apart the two frame reads of a page's menu item are.
    var webSettle: Double = 0.05

    /// Chrome can expose a tab title through AXChildren without exposing
    /// its AXParent. Require the exact hit in the tab's own subtree in that
    /// case. Never infer ownership from overlapping frames or a common window.
    static func tabHit(_ hit: AXNode, tab: AXNode, parent: (AXNode) -> AXNode?,
                       role: (AXNode) -> String = { $0.role }, children: (AXNode) -> [AXNode] = { $0.children }) -> Bool {
        if CFEqual(hit.element, tab.element) { return true }
        let labels = ["AXStaticText", "AXGroup", "AXImage"]
        guard labels.contains(role(hit)) else { return false }
        if isWithin(hit, tab, parent: parent) { return true }
        var pending = Array(children(tab).prefix(16))
        for _ in 0..<32 {
            guard let child = pending.popLast() else { break }
            if CFEqual(child.element, hit.element) { return true }
            if role(child) == "AXGroup" { pending.append(contentsOf: children(child).prefix(16)) }
        }
        return false
    }

    /// Chrome can stop at the tab strip in both hit tests.
    lazy var systemTabHit: (CGPoint) -> AXNode? = { point in
        let system = AXNode.systemWide
        AXUIElementSetMessagingTimeout(system.element, 0.2)
        return system.element(at: point)
    }

    static func passiveTabGroup(_ node: AXNode) -> Bool {
        let read = node.reads([kAXTitleAttribute, kAXDescriptionAttribute, kAXSubroleAttribute])
        guard !read.failed.contains(true), (AXNode.text(read.values[0]) ?? "").isEmpty,
              (AXNode.text(read.values[1]) ?? "").isEmpty,
              ["", "AXUnknown", "AXTabGroup"].contains(AXNode.text(read.values[2]) ?? "") else { return false }
        var actions: CFArray?
        guard AXUIElementCopyActionNames(node.element, &actions) == .success, let actions else { return false }
        return CFArrayGetCount(actions) == 0
    }

    func browserTabHit(_ hit: AXNode?, tab: AXNode, centre: CGPoint,
                       pid: (AXNode) -> pid_t = { $0.pid }, role: (AXNode) -> String = { $0.role },
                       passive: (AXNode) -> Bool = Executor.passiveTabGroup) -> Bool {
        let owner = pid(tab)
        guard owner > 0 else { return false }
        let strip = ["AXGroup", "AXTabGroup"]
        func onStrip(_ node: AXNode) -> Bool {
            if Self.isWithin(tab, node, parent: parentOf) { return true }
            // Chrome can hit a transparent group beside the AXTabGroup
            // under the very same parent. A common window is insufficient.
            guard role(node) == "AXGroup", let tabs = parentOf(tab), role(tabs) == "AXTabGroup",
                  pid(tabs) == owner, let shared = parentOf(tabs), role(shared) == "AXGroup",
                  pid(shared) == owner, let parent = parentOf(node), CFEqual(parent.element, shared.element),
                  let a = itemFrame(tabs), let b = itemFrame(node), a.contains(centre), b.contains(centre),
                  abs(a.minX - b.minX) <= 2, abs(a.maxX - b.maxX) <= 2,
                  abs(a.minY - b.minY) <= 2, abs(a.maxY - b.maxY) <= 2 else { return false }
            return passive(node)
        }
        if let hit {
            guard pid(hit) == owner else { return false }
            if Self.tabHit(hit, tab: tab, parent: parentOf, role: role) { return true }
            guard (strip.contains(role(hit)) || ["AXWindow", "AXApplication"].contains(role(hit))),
                  onStrip(hit) else { return false }
        }
        guard let actual = systemTabHit(centre), pid(actual) == owner else { return false }
        if Self.tabHit(actual, tab: tab, parent: parentOf, role: role) { return true }
        // Both answers must identify this tab's strip.
        guard let hit, strip.contains(role(hit)), strip.contains(role(actual)) else { return false }
        return CFEqual(actual.element, hit.element) || onStrip(actual)
    }

    /// Before a click at the centre of a page's menu item: nil when it may
    /// go, else why not (the line is refused with `stale_target` and nothing
    /// is posted). Its frame must be the one the press was checked against
    /// (`checked`, x y w h) and stay so over two reads `webSettle` apart,
    /// and the app's hit test at its centre must be the item or inside it.
    /// `what` names the element in the reason.
    func webItemSteady(_ node: AXNode, checked: [Double], what: String = "menu item", browserTab: Bool = false) -> String? {
        guard checked.count == 4 else { return "the \(what) has no frame" }
        let seen = CGRect(x: checked[0], y: checked[1], width: checked[2], height: checked[3])
        guard let first = itemFrame(node), Self.sameFrame(first, seen) else {
            return "the \(what) moved; nothing was clicked"
        }
        usleep(useconds_t(max(0, webSettle) * 1_000_000))
        guard let second = itemFrame(node), Self.sameFrame(second, first) else {
            return what == "menu item" ? "the menu is still moving; nothing was clicked" : "the \(what) is still moving; nothing was clicked"
        }
        let centre = CGPoint(x: second.midX, y: second.midY)
        let hit = hitAt(node.pid, centre)
        let inside = browserTab ? browserTabHit(hit, tab: node, centre: centre)
            : hit.map { Self.isWithin($0, node, parent: parentOf) } ?? false
        guard inside else {
            return "another element is at the \(what)'s centre; nothing was clicked"
        }
        return nil
    }

    /// A combo box that takes no typing, only a pick from its list: an
    /// AXComboBox of a page that has no editable ancestor (a page's
    /// `role="combobox"` on a div, the ticket type of a flight search).
    /// Chrome says the value of that div is settable, so the settable flag
    /// cannot tell it from a field: a typed combo box ("Where from?") has
    /// AXEditableAncestor, this one does not. `editable` is read only for a
    /// combo box, and the rule is used only in a page.
    static func selectOnlyCombo(role: String, editable: () -> Bool) -> Bool {
        role == "AXComboBox" && !editable()
    }

    /// The page element takes typing: it has an editable ancestor (itself
    /// included, as Chrome and WebKit report it). Replaceable in tests.
    lazy var editableInPage: (AXNode) -> Bool = { node in
        AXUIElementSetMessagingTimeout(node.element, 0.2)
        return node.attr("AXEditableAncestor") != nil
    }

    /// What a file's name field labels: a row of a list view, or an item of
    /// an icon view.
    enum NameItem: Equatable { case row, icon }

    /// Where, in the roles up a text field's parents (index 0 is its
    /// parent), the item the field names is: a row whose parent is an
    /// outline or a table (a Finder list view: outline, row, cell, field),
    /// or the item right under a list (a Finder icon view: list, item,
    /// field). A field that is itself a list's child names no item. Nil for
    /// anything else, and for any role other than a plain text field.
    static func nameItemIndex(fieldRole: String, ancestors: [String]) -> (index: Int, kind: NameItem)? {
        guard fieldRole == "AXTextField" else { return nil }
        for (i, r) in ancestors.prefix(3).enumerated() {
            switch r {
            case "AXRow":
                guard i + 1 < ancestors.count, ["AXOutline", "AXTable"].contains(ancestors[i + 1]) else { return nil }
                return (i, .row)
            case "AXList":
                guard i > 0 else { return nil }
                return (i - 1, .icon)
            case "AXCell", "AXImage", "AXGroup":
                continue
            default:
                return nil
            }
        }
        return nil
    }

    /// The row or icon item a text field names (`nameItemIndex`), read up
    /// its parents. Replaceable in tests.
    lazy var nameItem: (AXNode) -> (item: AXNode, kind: NameItem)? = { field in
        AXUIElementSetMessagingTimeout(field.element, 0.2)
        guard field.role == "AXTextField" else { return nil }
        var chain: [AXNode] = []
        var n = field.parent
        while chain.count < 4, let x = n {
            AXUIElementSetMessagingTimeout(x.element, 0.2)
            chain.append(x)
            n = x.parent
        }
        guard let at = Executor.nameItemIndex(fieldRole: "AXTextField", ancestors: chain.map(\.role)) else { return nil }
        return (chain[at.index], at.kind)
    }
    /// The field is being edited (a file being renamed): the app's
    /// keyboard focus is the field or inside it. Replaceable in tests.
    lazy var fieldEditing: (AXNode) -> Bool = { field in
        let app = AXNode.application(pid: field.pid)
        AXUIElementSetMessagingTimeout(app.element, 0.2)
        guard let f = app.focused else { return false }
        return Executor.isSelfOrDescendant(f, of: field)
    }
    /// Selects the item alone through Accessibility; true only when the
    /// selection read back is the item alone. Replaceable in tests.
    lazy var selectNameItem: (AXNode, NameItem) -> Bool = { item, kind in
        AXUIElementSetMessagingTimeout(item.element, 0.2)
        return kind == .row ? item.selectByAX() : item.selectInList()
    }
    /// The item's selection read back now. Replaceable in tests.
    lazy var nameItemSelection: (AXNode, NameItem) -> AXNode.Selection = { item, kind in
        AXUIElementSetMessagingTimeout(item.element, 0.2)
        return item.selectionNow(row: kind == .row)
    }
    /// The item is a form, not a file: it has the app's keyboard focus (one
    /// of its fields is being edited), or it holds more than one text field.
    /// A reminder being edited in Reminders is a row with its title, notes,
    /// date, time and location fields; a file's row or icon has one name
    /// field. Replaceable in tests.
    lazy var itemIsForm: (AXNode) -> Bool = { item in
        AXUIElementSetMessagingTimeout(item.element, 0.2)
        let app = AXNode.application(pid: item.pid)
        AXUIElementSetMessagingTimeout(app.element, 0.2)
        let focusInside = app.focused.map { Executor.isSelfOrDescendant($0, of: item) } ?? false
        return Executor.formItem(focusInside: focusInside, textFields: Executor.textFieldCount(item, upTo: 2))
    }
    /// A row or icon with the keyboard inside it, or two or more text fields, is a form.
    static func formItem(focusInside: Bool, textFields: Int) -> Bool { focusInside || textFields > 1 }
    /// Text fields under `node`, 4 levels down, counted up to `limit`.
    static func textFieldCount(_ node: AXNode, upTo limit: Int) -> Int {
        var count = 0
        var level = node.children
        for _ in 0..<4 where count < limit && !level.isEmpty {
            var next: [AXNode] = []
            for n in level.prefix(64) {
                AXUIElementSetMessagingTimeout(n.element, 0.2)
                if n.isText { count += 1; if count >= limit { return count } }
                next += n.children
            }
            level = next
        }
        return count
    }
    /// The item a press on `field` selects instead of focusing it: the row
    /// or icon it names, outside a web page (a page's table can hold a
    /// field you type into), when it is no password field, is not being
    /// edited (a file being renamed keeps AX focus), and the item is no
    /// form (`itemIsForm`): a press on a reminder's "Add Date" selected the
    /// reminder's row, the keyboard stayed in its title, and the date typed
    /// next went into the title.
    func nameItemToSelect(_ field: AXNode) -> (item: AXNode, kind: NameItem)? {
        guard let named = nameItem(field), !field.isSecure, !inWebPage(field), !fieldEditing(field),
              !itemIsForm(named.item) else { return nil }
        return named
    }
    /// How long a click on a name field has to select its item.
    var nameItemWait: Double = 0.3

    /// A press on a name field selected nothing.
    public static let notSelected = "not_selected"
    static let notSelectedDetail = "the file was clicked but did not become selected"

    /// `press #N` on the name field of a file's row (list view) or icon
    /// (icon view), when the field is not being renamed: the item is
    /// selected, which is what a click on it does. AX focus on the field
    /// selected nothing, and copy or move lines planned after it went
    /// nowhere. Through Accessibility first (`ax-select`); when that is
    /// refused or the selection read back is not the item alone, the
    /// checked click (`click`, steadiness and hit test included) at the
    /// field's centre, unless the item is already selected alone (a click
    /// on a lone selected name starts a rename). The selection is read
    /// before the click and again after it, every 50 ms up to
    /// `nameItemWait`; the click counts only when the item is then selected
    /// alone, or was not selected before and is now (`clickSelected`).
    /// Anything else makes the line fail (`not_selected`), so a press that
    /// did nothing is never reported as done. `observed.selected` is "true"
    /// only when the read-back showed that.
    func pressNameItem(_ item: AXNode, kind: NameItem, axOnly: Bool, at t: Double, observed: [String: String],
                       cursor: CGPoint?, click: () -> ExecOutcome) -> ExecOutcome {
        var obs = observed
        obs["selected"] = "true"
        if selectNameItem(item, kind) { return ExecOutcome(ok: true, via: "ax-select", postedAt: t, observed: obs, cursor: cursor) }
        if axOnly { return Self.axFocusFailed }  // the normal path checks the click
        let before = nameItemSelection(item, kind)
        if before == .alone {
            return ExecOutcome(ok: true, via: "noop", postedAt: t, observed: obs, cursor: cursor)
        }
        var out = click()
        guard out.ok else { return out }
        let deadline = Date().addingTimeInterval(nameItemWait)
        while true {
            if Self.clickSelected(before: before, after: nameItemSelection(item, kind)) {
                out.observed["selected"] = "true"
                return out
            }
            if Date() >= deadline { break }
            usleep(50_000)
        }
        return ExecOutcome(ok: false, error: Self.notSelected, via: out.via, postedAt: out.postedAt,
                           observed: ["detail": Self.notSelectedDetail], planned: out.planned, cursor: cursor)
    }

    /// The click on a name field selected its item: the item is selected
    /// alone now, or it was not selected before and is now. An item that
    /// was already selected with others and still is says nothing about
    /// the click (a copy after it would take every selected file).
    static func clickSelected(before: AXNode.Selection, after: AXNode.Selection) -> Bool {
        after == .alone || (before == .no && after != .no)
    }

    /// Where an element's window stands before a press on it.
    enum WindowStep: Equatable { case front, behind, raised, failed(String) }

    /// The element's window when it is a standard one of the element's own
    /// app: a palette, a panel or a dialog is never main, so it is left as
    /// it is. Replaceable in tests.
    lazy var windowOf: (AXNode) -> AXNode? = { node in
        AXUIElementSetMessagingTimeout(node.element, 0.2)
        guard let w = node.node(kAXWindowAttribute), w.pid == node.pid else { return nil }
        AXUIElementSetMessagingTimeout(w.element, 0.2)
        return w.subrole == "AXStandardWindow" ? w : nil
    }
    /// The app's main window, the one in front of its others. Replaceable in tests.
    lazy var mainWindow: (pid_t) -> AXNode? = { pid in
        let app = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(app.element, 0.2)
        return app.node(kAXMainWindowAttribute)
    }
    /// Raises a window and makes it the app's main one. Replaceable in tests.
    lazy var raiseWindow: (AXNode) -> Bool = { window in
        AXUIElementSetMessagingTimeout(window.element, 0.2)
        let raised = window.perform(kAXRaiseAction)
        return window.set(kAXMainAttribute, kCFBooleanTrue) || raised
    }
    /// How long a raised window has to become the app's main one.
    var windowWait: Double = 0.5

    /// Before a press: `.front` when the element's window is the app's main
    /// one (or either is unknown: nothing to compare), `.raised` once a
    /// window behind came to the front, `.failed` (nothing is pressed) when
    /// it did not within `windowWait`. Only a window of the element's own
    /// app is ever raised. With `raise` false, `.behind` for a window behind
    /// and nothing is raised.
    func bringWindowForward(_ node: AXNode, raise: Bool = true) -> WindowStep {
        guard let window = windowOf(node), let main = mainWindow(node.pid) else { return .front }
        if CFEqual(window.element, main.element) { return .front }
        guard raise else { return .behind }
        guard raiseWindow(window) else { return .failed("the element's window could not be brought to the front; nothing was pressed") }
        let deadline = Date().addingTimeInterval(windowWait)
        repeat {
            if let now = mainWindow(node.pid), CFEqual(now.element, window.element) { return .raised }
            usleep(50_000)
        } while Date() < deadline
        return .failed("the element's window did not come to the front; nothing was pressed")
    }

    /// Whether a page's combo box shows its list of suggestions: it says it
    /// is expanded, or the field the app has focused (the box's own inner
    /// field) does. Replaceable in tests.
    lazy var webListOpen: (AXNode) -> Bool = { field in
        AXUIElementSetMessagingTimeout(field.element, 0.2)
        if (field.attr("AXExpanded") as? Bool) == true { return true }
        let app = AXNode.application(pid: field.pid)
        AXUIElementSetMessagingTimeout(app.element, 0.2)
        guard let f = app.focused, f.role == "AXComboBox" else { return false }
        AXUIElementSetMessagingTimeout(f.element, 0.2)
        return (f.attr("AXExpanded") as? Bool) == true
    }
    /// How long typing into a page's combo box waits for its suggestions.
    var webListWait: Double = 0.5

    /// After typing into a page's combo box: "opened" once its list of
    /// suggestions shows (checked every 50 ms, up to `webListWait`), else
    /// "not_opened".
    func waitWebList(_ field: AXNode) -> String {
        let deadline = Date().addingTimeInterval(webListWait)
        repeat {
            if webListOpen(field) { return "opened" }
            usleep(50_000)
        } while Date() < deadline
        return webListOpen(field) ? "opened" : "not_opened"
    }

    /// Two frames within 1 pt on every side, the element check's tolerance.
    static func sameFrame(_ a: CGRect, _ b: CGRect) -> Bool {
        abs(a.minX - b.minX) <= 1 && abs(a.minY - b.minY) <= 1 && abs(a.width - b.width) <= 1 && abs(a.height - b.height) <= 1
    }

    /// The hit is the node or one of its descendants (its title text, an
    /// icon): the node is found up the hit's parents, at most 8 levels.
    static func isWithin(_ hit: AXNode, _ node: AXNode, parent: (AXNode) -> AXNode?) -> Bool {
        var n: AXNode? = hit
        for _ in 0...webLevels {
            guard let x = n else { return false }
            if CFEqual(x.element, node.element) { return true }
            n = parent(x)
        }
        return false
    }

    /// Before the centre click on a text element (`pressesByClick`): nil
    /// when it may go, else why not (`stale_target`, nothing posted). Its
    /// checked frame must be more than 1 pt on each side, so both reads,
    /// within `sameFrame`'s 1 pt of it, are non-empty; then the menu item
    /// rules of `webItemSteady` (still over two reads, hit at its centre).
    func textClickSteady(_ node: AXNode, checked: [Double]) -> String? {
        guard checked.count == 4, checked[2] > 1, checked[3] > 1 else {
            return "the text has no frame to click; nothing was clicked"
        }
        return webItemSteady(node, checked: checked)
    }

    /// Roles whose click does something of their own: a click on text inside
    /// one of them activates it.
    static let controlRoles: Set<String> = [
        "AXLink", "AXButton", "AXMenuItem", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXTab",
    ]
    /// Where the walk up from a clicked text may end: the page, or for text
    /// outside any page, its window or app. Only reaching one allows the click.
    static let controlWalkEnds: Set<String> = ["AXWebArea", "AXWindow", "AXApplication"]
    /// How many parents the walk reads at most before it gives up (refused).
    static let controlWalkLimit = 40
    /// The refusal when the walk could not see what the text sits in.
    static let unreadAround = "inside_control: could not read what the text sits in"

    /// An element's role, subrole, the name it shows (title, else
    /// description) and whether it may have a press action, read with a
    /// short timeout. Replaceable in tests.
    lazy var roleAndName: (AXNode) -> (role: String, subrole: String, name: String, pressable: Bool) = { node in
        AXUIElementSetMessagingTimeout(node.element, 0.2)
        let title = node.title
        var names: CFArray?
        let read = AXUIElementCopyActionNames(node.element, &names)
        let pressable = Executor.mayPress(read: read, actions: (names as? [String]) ?? [])
        return (node.role, node.subrole, title.isEmpty ? node.label : title, pressable)
    }

    /// Whether an element counts as pressable for the text click's walk.
    /// Fail closed: only an actions read that succeeded can say it has no
    /// press action. A read that timed out or failed counts as pressable, so
    /// a clickable card whose actions could not be read is refused unless it
    /// is a passable container or carries the row's own name.
    static func mayPress(read: AXError, actions: [String]) -> Bool {
        read != .success || actions.contains(kAXPressAction)
    }

    /// Containers whose press action never makes them the control a click on
    /// their text presses: a list, table or scroll area holds many rows, a
    /// sheet, popover, drawer or web dialog holds a whole layer. A page gives
    /// them AXPress through a click listener high up (GitHub's "Label results"
    /// list). Rows, cells, groups of any other subrole and every other role
    /// keep the refusal.
    static let pressableContainers: Set<String> = [
        "AXList", "AXOutline", "AXTable", "AXGrid", "AXBrowser", "AXScrollArea", "AXSheet", "AXPopover", "AXDrawer",
    ]
    static let dialogSubroles: Set<String> = ["AXApplicationDialog", "AXDialog"]

    /// A pressable ancestor the walk may go past (that one level only).
    static func passableContainer(role: String, subrole: String) -> Bool {
        pressableContainers.contains(role) || (role == "AXGroup" && dialogSubroles.contains(subrole))
    }

    /// The root of an open layer: a web dialog, a sheet or a popover. The walk
    /// goes on past one to the page: a click bubbles through every DOM
    /// ancestor, so a dialog inside a "Buy now" link presses the link, and a
    /// control role or a named pressable element above the root refuses.
    static func layerRoot(role: String, subrole: String) -> Bool {
        role == "AXSheet" || role == "AXPopover" || (role == "AXGroup" && dialogSubroles.contains(subrole))
    }

    /// Whether a pressable unnamed group above an open layer's root (`root`,
    /// its frame) is the page's own layer holder, not a clickable card: it
    /// spans the page (`page`, the web area's frame) at the page's left edge
    /// and full width (1 point either way), and either holds the whole layer
    /// and more (a full-page backdrop) or is a strip under 20 points high at
    /// the page's top (an overlay anchor: GitHub's label dialog hangs from
    /// one 10 points high, the dialog itself drawn fixed below it). An anchor
    /// passes only when it is `bare` (`bareAnchor`): a cookie or sign-in bar
    /// at the top has content of its own. A card wrapping the dialog tightly,
    /// or narrower than the page, is neither.
    static func layerHolder(_ group: CGRect, root: CGRect, page: CGRect, bare: Bool) -> Bool {
        guard group.width > 1, abs(group.minX - page.minX) <= 1, abs(group.width - page.width) <= 1 else { return false }
        let backdrop = group.contains(root) && (group.width > root.width + 1 || group.height > root.height + 1)
        let anchor = group.height < anchorHeight && abs(group.minY - page.minY) <= 1 && bare
        return backdrop || anchor
    }

    /// Where the last `controlAround` walk ended (AXWebArea, AXWindow,
    /// AXApplication), "" when it did not reach an end.
    var walkEnd = ""

    /// The highest an overlay anchor may be (points).
    static let anchorHeight: CGFloat = 20
    /// Roles a bare anchor's other children may not have when they have a
    /// size: text, and anything that takes a click or text.
    static let anchorContentRoles: Set<String> = controlRoles.union([
        "AXStaticText", "AXHeading", "AXTextField", "AXTextArea", "AXComboBox", "AXSearchField", "AXImage",
    ])

    /// An element's children, or nil when they could not be read. Replaceable in tests.
    lazy var childrenOf: (AXNode) -> [AXNode]? = { node in
        AXUIElementSetMessagingTimeout(node.element, 0.2)
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(node.element, kAXChildrenAttribute as CFString, &value) == .success else { return nil }
        return (value as? [AXUIElement] ?? []).map(AXNode.init)
    }

    /// Whether an anchor candidate has nothing of its own: its children read
    /// once, every child but the one on the walk's path (`path`, toward the
    /// layer) has zero size, or is an empty box: no content role
    /// (`anchorContentRoles`), no press action and no children of its own (a
    /// wrapper holding a cookie bar's text has some). An unreadable list of
    /// children, or a child's unreadable frame or role, counts as content
    /// (fail closed).
    func bareAnchor(_ group: AXNode, path: AXNode) -> Bool {
        guard let kids = childrenOf(group) else { return false }
        for kid in kids where !CFEqual(kid.element, path.element) {
            guard let f = itemFrame(kid) else { return false }
            if f.width <= 0 || f.height <= 0 { continue }
            let (role, _, _, pressable) = roleAndName(kid)
            if role.isEmpty || pressable || Self.anchorContentRoles.contains(role) { return false }
            guard let inner = childrenOf(kid), inner.isEmpty else { return false }
        }
        return true
    }

    /// Before the centre click on a text element: nil when the click may go,
    /// else the error that refuses it (nothing is posted). A click on "$9.99"
    /// inside a "Buy now" button would press the button, which the gate never
    /// judged by its own name, so the planner presses that control instead
    /// (`inside_control: button "Buy now"`). Fail closed: the walk up the
    /// parents (at most `controlWalkLimit`) must reach the page, window or
    /// app; a missing parent, an empty role or the limit refuses
    /// (`unreadAround`). On the way, a control role refuses, and so does any
    /// element with a press action (Chromium gives one to clickable cards and
    /// divs, exposed as AXGroup), except the one named as the row the table
    /// lists (`rowName`), a menu item or a pressable wrapper of that same
    /// row: the gate judged that name. A pressable list, table, scroll area
    /// or layer (`passableContainer`) is gone past, that level only. Above an
    /// open layer's root (`layerRoot`), a pressable AXGroup with no name is
    /// kept as a candidate with its frame and the root's, and decided at the
    /// web area: it is gone past only when it holds the layer
    /// (`layerHolder`; a thin anchor also has to be bare, `bareAnchor`). An
    /// unreadable frame, or a walk that ends at a window or app with a
    /// candidate, refuses.
    func controlAround(_ node: AXNode, rowName: String) -> String? {
        var below = node
        var n = parentOf(node)
        var root: CGRect?
        var pastRoot = false
        var holders: [(group: CGRect, root: CGRect, bare: Bool)] = []
        let unnamedGroup = "inside_control: " + Self.describeControl(role: "AXGroup", name: "")
        walkEnd = ""
        for _ in 0..<Self.controlWalkLimit {
            guard let x = n else { return Self.unreadAround }
            let (role, subrole, name, pressable) = roleAndName(x)
            if role.isEmpty { return Self.unreadAround }
            if Self.controlWalkEnds.contains(role) {
                walkEnd = role
                if holders.isEmpty { return nil }
                guard role == "AXWebArea", let page = itemFrame(x),
                      holders.allSatisfy({ Self.layerHolder($0.group, root: $0.root, page: page, bare: $0.bare) }) else {
                    return unnamedGroup
                }
                return nil
            }
            let sameRow = Self.sameRow(name, rowName)
            if Self.controlRoles.contains(role), !(role == "AXMenuItem" && sameRow) {
                return "inside_control: " + Self.describeControl(role: role, name: name)
            }
            if pressable, !sameRow, !Self.passableContainer(role: role, subrole: subrole) {
                guard pastRoot, role == "AXGroup", name.isEmpty, let r = root, let g = itemFrame(x) else {
                    return "inside_control: " + Self.describeControl(role: role, name: name)
                }
                // Only a strip thin enough to be an anchor has its children read.
                let bare = g.height < Self.anchorHeight && bareAnchor(x, path: below)
                holders.append((group: g, root: r, bare: bare))
            }
            if Self.layerRoot(role: role, subrole: subrole) {
                pastRoot = true
                root = itemFrame(x)
            }
            below = x
            n = parentOf(x)
        }
        return Self.unreadAround
    }

    /// Two names of one row: the same words, any case; never two empty ones.
    static func sameRow(_ a: String, _ b: String) -> Bool {
        let x = a.split(whereSeparator: \.isWhitespace).joined(separator: " ").lowercased()
        let y = b.split(whereSeparator: \.isWhitespace).joined(separator: " ").lowercased()
        return !x.isEmpty && x == y
    }

    /// `link "Buy now"`: the role without AX, the name on one line, without
    /// quotes, at most 60 characters (untrusted app text).
    static func describeControl(role: String, name: String) -> String {
        let word = (role.hasPrefix("AX") ? String(role.dropFirst(2)) : role).lowercased()
        let clean = name.filter { $0 != "\"" }.split(whereSeparator: { $0.isWhitespace || $0.isNewline }).joined(separator: " ")
        return clean.isEmpty ? "\(word) with no name" : "\(word) \"\(clean.prefix(60))\""
    }

    /// With a shared app, only its own menus are pressed.
    func menuItemInTarget(_ item: AXNode) -> Bool {
        guard let name = targetApp else { return true }
        return Apps.find(name)?.processIdentifier == item.pid
    }

    /// The app element with a short messaging timeout, so a busy browser
    /// cannot hold a click for the default 6 s per call.
    static func appForHitTest(_ pid: pid_t) -> AXNode {
        let app = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(app.element, 0.2)
        return app
    }
    /// How long a Background click into a page looks again for a link, button
    /// or field once nothing was found (a tree just asked for is built late).
    var webTreeWait: Double = 0.3
    /// How far up from the hit a click into a page looks: links and buttons
    /// wrap images, text and groups (a thumbnail is often 5 levels down).
    static let webLevels = 8

    /// Press a button-like element, or focus a text element, up from the
    /// hit: 4 levels, or in a page (`web`) 8 levels, where any element with
    /// a press action counts (Chromium gives it to rows, cards and anything
    /// with a click handler), never past the page itself.
    func axClick(_ hit: AXNode, planned: [OSEvent], cursor: CGPoint, web: Bool = false) -> ExecOutcome? {
        var node: AXNode? = hit
        for _ in 0..<(web ? Self.webLevels : 4) {
            guard let n = node, n.role != "AXWebArea" else { break }
            if n.isText {
                let t = clock.now()
                guard n.set(kAXFocusedAttribute, kCFBooleanTrue) else { return nil }
                lastFocused = n
                var obs = n.summary
                obs["focused"] = String(AXNode.application(pid: n.pid).focused.map { CFEqual($0.element, n.element) } ?? false)
                return ExecOutcome(ok: true, via: "ax-focus", postedAt: t, observed: obs, planned: planned, cursor: cursor)
            }
            if web || AXNode.pressRoles.contains(n.role), n.actions.contains(kAXPressAction) {
                let t = clock.now()
                guard n.perform(kAXPressAction) else { return nil }
                return ExecOutcome(ok: true, via: "ax-press", postedAt: t, observed: n.summary, planned: planned, cursor: cursor)
            }
            // A sidebar or table row has no AXPress: select it (public #1297).
            let t = clock.now()
            if axSelect(n) {
                return ExecOutcome(ok: true, via: "ax-select", postedAt: t, observed: n.summary, planned: planned, cursor: cursor)
            }
            node = n.parent
        }
        return nil
    }

    /// One axis of a scroll area, behind a seam for tests: its scroll bar's
    /// value (0 at the top or left edge, 1 at the end) and how far the
    /// content reaches past the visible part, in points.
    struct AXScroller {
        var hidden: Double
        var readValue: () -> Double?
        var setValue: (Double) -> Bool
    }

    /// The nearest scroll area at a point with something to scroll, per axis.
    struct Scrollers {
        var vertical: AXScroller?
        var horizontal: AXScroller?
    }

    /// What can scroll at a global point in `pid`. Replaceable in tests.
    lazy var scrollersAt: (pid_t, CGPoint) -> Scrollers = { pid, p in Self.liveScrollers(pid: pid, at: p) }

    /// The scroll bar value after scrolling `points` (positive: down or
    /// right), kept inside 0...1.
    static func scrolledValue(_ value: Double, by points: Double, hidden: Double) -> Double {
        guard hidden > 0 else { return value }
        return min(1, max(0, value + points / hidden))
    }

    /// Background scroll through Accessibility: sets the scroll bar of the
    /// nearest scroll area for each axis that moves. nil (events to the
    /// process instead) when an axis has no scroll bar, or the app ignored
    /// the new value before anything moved. A scroll already at its end is
    /// done: nothing can move. Once one axis moved, a second axis that fails
    /// is reported (`failed`), never posted again as events.
    func axScroll(_ s: Scrollers, dx: Double, dy: Double, planned: [OSEvent], cursor: CGPoint) -> ExecOutcome? {
        let axes = [("vertical", dy, s.vertical), ("horizontal", dx, s.horizontal)].filter { $0.1 != 0 }
        guard !axes.isEmpty else { return nil }
        var steps: [(AXScroller, Double, Double)] = []
        for (_, d, bar) in axes {
            guard let bar, let v = bar.readValue(), v.isFinite else { return nil }
            steps.append((bar, v, Self.scrolledValue(v, by: d, hidden: bar.hidden)))
        }
        let t = clock.now()
        var observed: [String: String] = [:]
        var moved = false
        for ((name, _, _), (bar, from, to)) in zip(axes, steps) {
            if abs(to - from) < 1e-9 {
                observed[name] = "at_end"
                continue
            }
            guard bar.setValue(to), let now = settledValue(bar, from: from) else {
                if !moved { return nil }
                observed[name] = "failed"
                continue
            }
            moved = true
            observed[name] = String(format: "%.3f", now)
        }
        return ExecOutcome(ok: true, via: "ax-scroll", postedAt: t, observed: observed, planned: planned, cursor: cursor)
    }

    /// How long a scroll bar may take to show its new value (WebKit applies
    /// it asynchronously).
    var scrollSettle: Double = 0.1

    /// The scroll bar's value once it moved from `from`, read again for up to
    /// `scrollSettle` seconds; nil when it never moved.
    func settledValue(_ bar: AXScroller, from: Double) -> Double? {
        let deadline = clock.now() + scrollSettle
        while true {
            if let v = bar.readValue(), v.isFinite, abs(v - from) > 1e-9 { return v }
            if clock.now() >= deadline { return nil }
            usleep(10_000)
        }
    }

    /// From the element at the point up to the nearest scroll area whose
    /// content reaches past it, per axis (an inner text view with nothing to
    /// scroll gives way to the page around it), up to the window. Web pages
    /// nest deep, so the walk is bounded by the window, not a few levels.
    static func liveScrollers(pid: pid_t, at p: CGPoint) -> Scrollers {
        var out = Scrollers()
        let app = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(app.element, 0.2)  // a busy app cannot hold the scroll for 6 s per call
        var node = app.elementOrDeepest(at: p)
        for _ in 0..<64 {
            guard let n = node, out.vertical == nil || out.horizontal == nil,
                  n.role != "AXWindow", n.role != "AXApplication" else { break }
            if n.role == "AXScrollArea" {
                if out.vertical == nil { out.vertical = scroller(n, bar: kAXVerticalScrollBarAttribute, vertical: true) }
                if out.horizontal == nil { out.horizontal = scroller(n, bar: kAXHorizontalScrollBarAttribute, vertical: false) }
            }
            node = n.parent
        }
        return out
    }

    static func scroller(_ area: AXNode, bar name: String, vertical: Bool) -> AXScroller? {
        // The document is the largest child that is not a scroll bar (not a ruler).
        guard let bar = area.node(name), bar.isSettable(kAXValueAttribute), let visible = area.frame,
              let content = area.children.filter({ $0.role != "AXScrollBar" }).compactMap(\.frame)
                  .max(by: { $0.width * $0.height < $1.width * $1.height }) else { return nil }
        let hidden = Double(vertical ? content.height - visible.height : content.width - visible.width)
        guard hidden > 1 else { return nil }
        return AXScroller(hidden: hidden, readValue: { (bar.attr(kAXValueAttribute) as? NSNumber)?.doubleValue },
                          setValue: { bar.set(kAXValueAttribute, NSNumber(value: $0)) })
    }

    /// Testable seam for `axType`: wraps the AX attributes of one focused text field.
    struct AXTextField {
        var isSecure: Bool
        var readValue: () -> String?
        var isSettable: (String) -> Bool
        var set: (String, String) -> Bool
        var summary: () -> [String: String]
        var readRange: () -> NSRange? = { nil }
        var setRange: (NSRange) -> Bool = { _ in false }
        var isFocused: () -> Bool
        var focus: () -> Bool

        init(_ node: AXNode, app: AXNode? = nil) {
            isSecure = node.isSecure
            readValue = { node.value }
            isSettable = { node.isSettable($0) }
            set = { node.set($0, $1 as CFString) }
            summary = { node.summary }
            readRange = {
                guard let raw = node.attr(kAXSelectedTextRangeAttribute), CFGetTypeID(raw) == AXValueGetTypeID() else { return nil }
                var r = CFRange()
                guard AXValueGetValue(raw as! AXValue, .cfRange, &r) else { return nil }
                return NSRange(location: r.location, length: r.length)
            }
            setRange = { range in
                var r = CFRange(location: range.location, length: range.length)
                guard let value = AXValueCreate(.cfRange, &r) else { return false }
                return node.set(kAXSelectedTextRangeAttribute, value)
            }
            isFocused = {
                guard let app, let focused = app.focused else { return false }
                return CFEqual(focused.element, node.element)
            }
            focus = { node.set(kAXFocusedAttribute, kCFBooleanTrue) }
        }

        init(isSecure: Bool = false, readValue: @escaping () -> String?, isSettable: @escaping (String) -> Bool,
             set: @escaping (String, String) -> Bool, summary: @escaping () -> [String: String] = { ["role": "AXTextArea"] },
             isFocused: @escaping () -> Bool = { true }, focus: @escaping () -> Bool = { false })
        {
            self.isSecure = isSecure
            self.readValue = readValue
            self.isSettable = isSettable
            self.set = set
            self.summary = summary
            self.isFocused = isFocused
            self.focus = focus
        }
    }

    struct SelectedAll {
        let pid: pid_t
        let field: AXTextField
        let matchesFocus: (AXNode?) -> Bool
        let range: NSRange
        let valueHash: Int  // detect edits without retaining the field's text
    }

    static func isSelectAll(_ keys: [String], held: HeldState) -> Bool {
        held.isEmpty && keys.count == 2 && keys.contains("a") && (keys.contains("cmd") || keys.contains("rightcmd"))
    }

    /// A background app can ignore posted shortcuts. Verify the selection
    /// in the field before acknowledging Cmd+A.
    func selectAll(field: AXTextField, pid: pid_t, planned: [OSEvent], matchesFocus: @escaping (AXNode?) -> Bool) -> ExecOutcome {
        selectedAll = nil
        let t = clock.now()
        guard !field.isSecure, matchesFocus(nil), let value = field.readValue() else {
            return ExecOutcome(ok: false, error: "stale_target", via: "none")
        }
        let range = NSRange(location: 0, length: value.utf16.count)
        guard field.isSettable(kAXSelectedTextRangeAttribute), field.setRange(range), field.readRange() == range else {
            return ExecOutcome(ok: false, error: "selection_unverified", via: "none")
        }
        selectedAll = SelectedAll(pid: pid, field: field, matchesFocus: matchesFocus, range: range, valueHash: value.hashValue)
        return ExecOutcome(ok: true, via: "ax-select-all", postedAt: t, planned: planned)
    }

    /// Refocusing can collapse the selection. Replace in place and check the
    /// whole result, even when the original text already matched.
    func replaceSelection(_ selection: SelectedAll, text: String, pid: pid_t, requested: AXNode?, planned: [OSEvent]) -> ExecOutcome {
        let field = selection.field
        guard mode == .background, preferAX, held.isEmpty, selection.pid == pid, selection.matchesFocus(requested),
              let value = field.readValue(), value.utf16.count == selection.range.length,
              value.hashValue == selection.valueHash, field.readRange() == selection.range else {
            return ExecOutcome(ok: false, error: "stale_target", via: "none")
        }
        let t = clock.now()
        let expected = Self.normalizeAXText(text)
        guard let attribute = [kAXSelectedTextAttribute, kAXValueAttribute].first(where: field.isSettable) else {
            return ExecOutcome(ok: false, error: "replacement_unverified", via: "none")
        }
        let via = attribute == kAXSelectedTextAttribute ? "ax-insert" : "ax-value"
        guard field.set(attribute, text), waitForAXValue(field, matching: { Self.normalizeAXText($0) == expected }) != nil else {
            // An ambiguous write must never be retried as an append, and it
            // may be in the field: not reported as "none".
            return ExecOutcome(ok: false, error: "replacement_unverified", via: via)
        }
        return ExecOutcome(ok: true, via: via, postedAt: t, observed: field.summary(), planned: planned)
    }

    /// The part of a typed text a read-back can confirm: without trailing line breaks.
    static func textToVerify(_ text: String) -> String {
        var s = Substring(text)
        while let last = s.last, last.isNewline { s = s.dropLast() }
        return String(s)
    }

    static func normalizeAXText(_ s: String) -> String {
        s.replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
            .replacingOccurrences(of: "\u{00A0}", with: " ")
    }

    static func occurrenceCount(of needle: String, in haystack: String) -> Int {
        guard !needle.isEmpty else { return 0 }
        var count = 0
        var start = haystack.startIndex
        while let range = haystack.range(of: needle, range: start..<haystack.endIndex) {
            count += 1
            start = range.upperBound
        }
        return count
    }

    /// True when `after` reflects inserting `text` into `before`, allowing
    /// editor normalization (e.g. Electron/Chromium `contenteditable` reporting
    /// `"\n"` when empty and `text + "\n"` after insert, or NBSP spaces).
    static func didAXInsert(_ text: String, before: String, after: String, requireCountIncrease: Bool) -> Bool {
        let normText = normalizeAXText(text)
        guard !normText.isEmpty else { return false }
        let normBefore = normalizeAXText(before)
        let normAfter = normalizeAXText(after)
        guard normAfter != normBefore, normAfter.contains(normText) else { return false }
        if requireCountIncrease && normBefore.contains(normText) {
            return occurrenceCount(of: normText, in: normAfter) > occurrenceCount(of: normText, in: normBefore)
        }
        return true
    }

    func waitForAXInsert(_ text: String, before: String, field: AXTextField, requireCountIncrease: Bool) -> String? {
        waitForAXValue(field) { Self.didAXInsert(text, before: before, after: $0, requireCountIncrease: requireCountIncrease) }
    }

    func waitForAXValue(_ field: AXTextField, timeout: Double? = nil, matching accept: (String) -> Bool) -> String? {
        let stepUs: useconds_t = 10_000  // 10 ms
        let maxPolls = max(0, Int(((timeout ?? axTypeSettleTimeout) * 1000 / 10).rounded()))
        for attempt in 0...maxPolls {
            if let after = field.readValue(), accept(after) { return after }
            if attempt < maxPolls { axTypeSleep(stepUs) }
        }
        return nil
    }

    /// Insert text into the focused text element of the app.
    func axType(_ text: String, app: AXNode, planned: [OSEvent]) -> ExecOutcome? {
        let candidates = [app.focused, lastFocused].compactMap { $0 }.filter { $0.isText && $0.pid == app.pid }
        guard let node = candidates.first else { return nil }
        return axType(text, field: AXTextField(node), planned: planned)
    }

    func axType(_ text: String, field: AXTextField, planned: [OSEvent]) -> ExecOutcome? {
        guard !text.isEmpty else { return nil }
        let t = clock.now()
        // Secure fields are never read back: try to write and trust success.
        if field.isSecure {
            if field.isSettable(kAXSelectedTextAttribute), field.set(kAXSelectedTextAttribute, text) {
                return ExecOutcome(ok: true, via: "ax-insert", postedAt: t, observed: field.summary(), planned: planned)
            }
            if field.isSettable(kAXValueAttribute), field.set(kAXValueAttribute, text) {
                return ExecOutcome(ok: true, via: "ax-value", postedAt: t, observed: field.summary(), planned: planned)
            }
            return nil
        }
        let before = field.readValue() ?? ""
        // 1) Replace the selection (inserts at the caret, like typing).
        if field.isSettable(kAXSelectedTextAttribute), field.set(kAXSelectedTextAttribute, text) {
            if let after = waitForAXInsert(text, before: before, field: field, requireCountIncrease: false) {
                var obs = field.summary()
                obs["value"] = after
                return ExecOutcome(ok: true, via: "ax-insert", postedAt: t, observed: obs, planned: planned)
            }
        }
        // 2) Set the whole value. Empty Chromium/Electron `contenteditable`
        // fields report `"\n"` as their empty-block sentinel; drop it so we do
        // not prepend a stray leading newline/space before the dictated text.
        let nextValue = (before == "\n" || before == "\r\n") && !text.hasPrefix("\n") ? text : before + text
        if field.isSettable(kAXValueAttribute), field.set(kAXValueAttribute, nextValue) {
            if let after = waitForAXInsert(text, before: before, field: field, requireCountIncrease: true) {
                var obs = field.summary()
                obs["value"] = after
                return ExecOutcome(ok: true, via: "ax-value", postedAt: clock.now(), observed: obs, planned: planned)
            }
        }
        return nil
    }

    /// Return confirms and Escape cancels the focused element (or its immediate
    /// combo/search field wrapper, such as a browser address bar) when supported.
    func axPress(_ key: String, app: AXNode, planned: [OSEvent]) -> ExecOutcome? {
        guard let f = app.focused else { return nil }
        let action: String
        switch key {
        case "return": action = kAXConfirmAction
        case "escape": action = kAXCancelAction
        default: return nil
        }
        let t = clock.now()
        guard let node = Self.confirmWalk(from: f, action: action, pid: app.pid, parent: { $0.parent }, role: { $0.role },
                                          nodePid: { $0.pid }, actions: { $0.actions }, perform: { $0.perform($1) })
        else { return nil }
        return ExecOutcome(ok: true, via: "ax-confirm", postedAt: t, observed: node.summary, planned: planned)
    }

    /// Roles an ancestor may have for Return/Escape to confirm it in place of
    /// the focused field (a browser address bar's combo box, for example).
    static let fieldWrapperRoles: Set<String> = ["AXComboBox", "AXSearchField", "AXTextField"]

    /// Performs `action` on the focused node, or on up to two field-wrapper
    /// ancestors, and returns the node that took it. Every node must belong to
    /// the target `pid`: the walk never leaves the target app. Testable seam.
    static func confirmWalk<N>(from start: N, action: String, pid: pid_t, parent: (N) -> N?, role: (N) -> String,
                               nodePid: (N) -> pid_t, actions: (N) -> [String], perform: (N, String) -> Bool) -> N? {
        var candidate: N? = start
        for step in 0...2 {
            guard let node = candidate, nodePid(node) == pid else { return nil }
            if step > 0 && !fieldWrapperRoles.contains(role(node)) { return nil }
            if actions(node).contains(action) {
                // A refused action ends the walk: the key then goes to the
                // process as events, as before, and is not confirmed twice.
                return perform(node, action) ? node : nil
            }
            candidate = parent(node)
        }
        return nil
    }

    // MARK: - open "name"

    /// Name -> app or folder on this Mac (OpenTarget), else a running app by
    /// name or bundle id. Throws `ApplicationNames.DidYouMean` when nothing
    /// has that name and one installed app's is close: the only way a guess
    /// reaches `open`, so a test that replaces this never reads the Mac's
    /// app folders. Replaceable in tests.
    public var resolveOpen: (String) throws -> OpenTarget? = { name in
        let fm = FileManager.default
        let isFolder: (String) -> Bool = { p in
            var dir: ObjCBool = false
            return fm.fileExists(atPath: p, isDirectory: &dir) && dir.boolValue && !NSWorkspace.shared.isFilePackage(atPath: p)
        }
        if let t = OpenTarget.resolve(name, home: fm.homeDirectoryForCurrentUser.path, isFolder: isFolder,
                                      list: { (try? fm.contentsOfDirectory(atPath: $0)) ?? [] }) {
            return t
        }
        if !name.hasPrefix("/"), !name.hasPrefix("~"), let url = Apps.find(name)?.bundleURL { return .app(path: url.path) }
        return try ApplicationNames.find(name)
    }

    /// Opens the app (NSWorkspace) or the folder (in Finder). `activate`:
    /// bring it forward (drive); background opens without taking focus.
    /// Returns an error string or nil, and sets `openedPID` to the process
    /// NSWorkspace returned. Replaceable in tests.
    public lazy var performOpen: (OpenTarget, Bool) -> String? = { [unowned self] target, activate in
        let ws = NSWorkspace.shared
        let cfg = NSWorkspace.OpenConfiguration()
        cfg.activates = activate
        let done = DispatchSemaphore(value: 0)
        let result = OpenResult()
        self.openedPID = nil
        switch target {
        case .link(let url, let browser):
            if let browser {
                ws.open([url], withApplicationAt: browser, configuration: cfg) { app, e in
                    result.failed = e != nil
                    result.pid = app?.processIdentifier
                    done.signal()
                }
            } else {
                ws.open(url, configuration: cfg) { app, e in
                    result.failed = e != nil
                    result.pid = app?.processIdentifier
                    done.signal()
                }
            }
        case .app(let path):
            ws.openApplication(at: URL(fileURLWithPath: path), configuration: cfg) { app, e in
                result.failed = e != nil
                result.pid = app?.processIdentifier
                done.signal()
            }
        case .folder(let path):
            // Finder, never the folder's default handler: a folder only ever shows in Finder.
            guard let finder = ws.urlForApplication(withBundleIdentifier: "com.apple.finder") else { return "open_failed" }
            ws.open([URL(fileURLWithPath: path, isDirectory: true)], withApplicationAt: finder, configuration: cfg) { app, e in
                result.failed = e != nil
                result.pid = app?.processIdentifier
                done.signal()
            }
        }
        if done.wait(timeout: .now() + 5) == .timedOut { return "open_timeout" }
        if result.failed { return "open_failed" }
        self.openedPID = result.pid
        return nil
    }

    /// What NSWorkspace's completion handler said, read after it signalled.
    final class OpenResult: @unchecked Sendable {
        var failed = false
        var pid: pid_t?
    }

    /// Set by the session. Missing capture identity must never select a default browser.
    public var targetBrowser: () -> URL? = { nil }
    /// The app the current task opened last (open "Safari"), or nil. The
    /// session clears it when a new task starts.
    public var openedApp: URL?
    /// Whether this app can open the web link (a browser). Compared by bundle
    /// id: Safari's real path is in a cryptex, not the /Applications path.
    public var isBrowser: (URL, URL) -> Bool = { app, url in
        guard let id = Bundle(url: app)?.bundleIdentifier?.lowercased() else { return false }
        return NSWorkspace.shared.urlsForApplications(toOpen: url)
            .contains { Bundle(url: $0)?.bundleIdentifier?.lowercased() == id }
    }
    public var defaultHandler: (URL) -> URL? = { NSWorkspace.shared.urlForApplication(toOpen: $0) }
    /// The app in front, never Freefall itself, for a web link without a
    /// browser of its own task. Replaceable in tests.
    public lazy var frontApp: () -> URL? = { [unowned self] in
        guard let pid = self.frontmostPID(), pid != self.ownPID else { return nil }
        return NSRunningApplication(processIdentifier: pid)?.bundleURL
    }

    /// With a target app, `open` may only bring that app forward.
    func isTargetApp(_ path: String) -> Bool {
        guard let t = targetApp?.lowercased() else { return true }
        let url = URL(fileURLWithPath: path).standardizedFileURL
        if let running = Apps.find(t)?.bundleURL, Self.sameBundle(running, url) { return true }
        if url.deletingPathExtension().lastPathComponent.lowercased() == t { return true }
        return Bundle(url: url)?.bundleIdentifier?.lowercased() == t
    }

    // Only these names reach System Settings. Never accept a scheme, query
    // or extension identifier from an open line, or use a custom URL handler.
    static let settingsPanes = [
        "Accessibility Settings": "Accessibility-Settings.extension",
        "Appearance Settings": "Appearance-Settings.extension",
        "Bluetooth Settings": "BluetoothSettings",
        "Displays Settings": "Displays-Settings.extension",
        "Keyboard Settings": "Keyboard-Settings.extension",
        "Mouse Settings": "Mouse-Settings.extension",
        "Notifications Settings": "Notifications-Settings.extension",
        "Privacy & Security Settings": "settings.PrivacySecurity.extension",
        "Sound Settings": "Sound-Settings.extension",
        "Trackpad Settings": "Trackpad-Settings.extension",
        "Wallpaper Settings": "Wallpaper-Settings.extension",
        "Wi-Fi Settings": "wifi-settings-extension",
    ]

    /// `open "name"`: no input events. Dry-run resolves and reports only.
    /// Background opens without bringing anything forward; drive brings it
    /// forward. A session with a target app opens only that app. Drive
    /// reports only the opened app's display name for verification.
    /// `activate`: Background brings an app or folder forward too (never a link).
    func open(_ name: String, activate: Bool = false) -> ExecOutcome {
        func fail(_ why: String) -> ExecOutcome { ExecOutcome(ok: false, error: why, via: "none") }
        // execute() refuses this first in Guide; kept here too so no path opens an app.
        if mode == .guide { return fail(Self.guideRefusal) }
        let target: OpenTarget
        do {
            if let pane = Self.settingsPanes[name] {
                let settings = URL(fileURLWithPath: "/System/Applications/System Settings.app")
                guard isTargetApp(settings.path) else { return fail("off_target_app") }
                guard let url = URL(string: "x-apple.systempreferences:com.apple.\(pane)") else { return fail("open_failed") }
                target = .link(url: url, browser: settings)
            } else if let url = try OpenTarget.linkURL(name) {
                var browser: URL?
                if targetApp != nil {
                    guard url.scheme?.lowercased() != "mailto", let app = targetBrowser() else {
                        return fail("off_target_app")
                    }
                    browser = app
                } else if let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" {
                    // "open Safari, then the page": the page belongs in the
                    // browser this task just opened. Without one, in the
                    // browser in front (a search page went to the default
                    // browser, Safari, while the task ran in Chrome),
                    // and only then the default browser.
                    if let opened = openedApp, isBrowser(opened, url) {
                        browser = opened
                    } else if let front = frontApp(), isBrowser(front, url) {
                        browser = front
                    }
                }
                target = .link(url: url, browser: browser)
            } else {
                guard let resolved = try resolveOpen(name) else { return fail("open_not_found") }
                target = resolved
            }
        } catch let error as OpenTarget.LinkError {
            return fail(error.rawValue)
        } catch let close as ApplicationNames.DidYouMean {
            // Never opened: the brain asks the user, or hands the name to the
            // planner's one recovery turn. Private mode sends no guess at all,
            // not even the shared app's name: whether one came back, or which,
            // could tell of an app the user did not share.
            return fail(targetApp == nil ? "open_not_found: did_you_mean=\(close.name)" : "open_not_found")
        } catch {
            return fail("open_invalid_url")
        }
        let kind: String
        switch target {
        case .link(let url, _):
            switch url.scheme?.lowercased() {
            case "x-apple.systempreferences": kind = "app"
            case "mailto": kind = "draft"
            default: kind = "url"
            }
        case .app(let path):
            kind = "app"
            if !isTargetApp(path) { return fail("off_target_app") }
        case .folder:
            kind = "folder"
            if targetApp != nil { return fail("off_target_app") }
        }
        if mode == .dryRun {
            return ExecOutcome(ok: true, via: "dry-run", postedAt: clock.now(), observed: ["open": kind])
        }
        let t = clock.now()
        let forward = mode == .drive || (mode == .background && activate && kind != "url" && kind != "draft")
        openedPID = nil
        if let err = performOpen(target, forward) {
            // Asked, but no answer in time: it may still open.
            return err == "open_timeout" ? ExecOutcome(ok: false, error: err, via: "workspace") : fail(err)
        }
        switch target {
        case .app(let path):
            openedApp = URL(fileURLWithPath: path)
            noteOpened(path)
        case .link(let url, let browser): noteOpened((browser ?? defaultHandler(url))?.path)
        case .folder: openedApp = nil
        }
        // Background opens without bringing the app forward, so nothing says
        // where the next keys go: a `press cmd+l` straight after `open
        // "Safari"` came back as no_target_app, or went to the app used before.
        // The app just opened is now the one that receives pointless commands
        // (keys, typing) until a click names another.
        if mode == .background, held.isEmpty {
            launchingPath = nil
            switch target {
            case .app(let path):
                // NSWorkspace's list of running apps catches up on the main
                // run loop, after the launch completes: an app that was not
                // running can be missing from it here. Keys then went to the
                // app in front ("open calculator and add 2 and 2" typed into
                // Finder, public benchmark). Its keys wait for it instead.
                if let pid = pidOpened(path) {
                    lastPID = pid
                } else {
                    lastPID = nil
                    launchingPath = path
                }
            case .link(let url, let browser):
                // A following key must not go to the app used before the link.
                lastPID = (browser ?? defaultHandler(url)).flatMap { runningPID($0.path) }
            case .folder: break
            }
        }
        var observed = ["open": kind]
        // Brought forward (Drive, or a Background `activate`): name the app,
        // so the brain can check it is in front under a translated name.
        if forward, case .app(let path) = target, let pid = pidOpened(path),
           let app = NSRunningApplication(processIdentifier: pid), let bundle = app.bundleURL,
           Self.sameBundle(bundle, URL(fileURLWithPath: path)) {
            observed["opened_app"] = app.localizedName
        }
        // A link or a draft in Drive: name the app it was handed to (the
        // browser, Mail), so the brain sends keys only once a report names
        // that app, never to the app still in front while it comes forward.
        if forward, case .link(let url, let browser) = target,
           let path = (browser ?? defaultHandler(url))?.path, let pid = pidOpened(path), let name = appName(pid) {
            observed["opened_app"] = name
        }
        return ExecOutcome(ok: true, via: "workspace", postedAt: t, observed: observed)
    }

    // MARK: - copy X Y W H

    /// Largest picture accepted for the clipboard (a full 1280 px frame as PNG is well under this).
    public static let maxClipboardPNG = 12 * 1024 * 1024

    /// Puts PNG data on the general pasteboard. Replaceable in tests.
    public var writeClipboard: (Data) -> Bool = { png in
        guard NSImage(data: png) != nil else { return false }
        let pb = NSPasteboard.general
        pb.clearContents()
        return pb.setData(png, forType: .png)
    }

    // ---- The text the agent's own copy chord put on the clipboard ----------
    // After a cmd+c this executor sent, the clipboard's text goes back in the
    // line's result (copied_text), so the brain can check that a copy-into
    // task pasted what it copied. Only when the selection the chord copied
    // could be read first and the clipboard then changed once, to that same
    // text: never the clipboard from before the line, never a copy the user
    // made in the same moment. Never while focus is in a password field or a
    // password manager is in front or gets the keys (PasswordManagers, the
    // list the window blackout uses), never for text a password manager or a
    // clipboard tool marked concealed, transient or auto-generated, and at
    // most maxCopiedChars characters.

    /// The general pasteboard's change count. Replaceable in tests.
    public var pasteboardChangeCount: () -> Int = { NSPasteboard.general.changeCount }
    /// Pasteboard types that mark text as not to be read or kept
    /// (nspasteboard.org): password managers and clipboard tools set them.
    static let markedPasteboardTypes = ["org.nspasteboard.ConcealedType", "org.nspasteboard.TransientType",
                                        "org.nspasteboard.AutoGeneratedType"]
    /// The general pasteboard's plain text, and whether it carries one of
    /// markedPasteboardTypes (then the text is never read). Replaceable in tests.
    public var pasteboardText: () -> (text: String?, marked: Bool) = {
        let pb = NSPasteboard.general
        let types = Set((pb.types ?? []).map(\.rawValue))
        let marked = Executor.markedPasteboardTypes.contains(where: types.contains)
        return (marked ? nil : pb.string(forType: .string), marked)
    }
    /// The frontmost app's bundle id and name. Replaceable in tests.
    public var frontAppIdentity: () -> (bundleID: String?, name: String?) = {
        let app = NSWorkspace.shared.frontmostApplication
        return (app?.bundleIdentifier, app?.localizedName)
    }
    /// The bundle id and name of the app with this pid. Replaceable in tests.
    public var appOfPID: (pid_t) -> (bundleID: String?, name: String?) = { pid in
        let app = NSRunningApplication(processIdentifier: pid)
        return (app?.bundleIdentifier, app?.localizedName)
    }
    /// The text selected in the focused element of the app with this pid
    /// (the frontmost app for nil), nil when it cannot be read, and which read
    /// answered (selectionReads). Replaceable in tests.
    public lazy var selectedText: (pid_t?) -> (text: String?, via: String) = { [unowned self] pid in
        Executor.readSelection(pid: pid ?? self.frontmostPID())
    }
    /// observed.copy_selection after the agent's copy chord: which selection
    /// read answered (never the text), so a run log shows whether an app such
    /// as Safari exposes the selection at all.
    static let selectionReads = (text: "ax-selected-text", marker: "ax-text-marker", none: "none")
    /// How long the app gets to write the clipboard after the chord.
    /// Whether focus is in a password field when the agent's copy chord goes
    /// out (then nothing is reported). The same focus read as the key gate,
    /// kept as its own seam: the copy chord is never refused for the field,
    /// only its clipboard report is dropped. Replaceable in tests.
    public lazy var copySourceIsSecure: () -> Bool = { [unowned self] in self.focusIsSecure() }
    public var copyWait: TimeInterval = 0.3
    public var copySleep: (useconds_t) -> Void = { usleep($0) }
    public static let maxCopiedChars = 500
    static let copyChord: Set<String> = ["cmd", "c"]

    static func readSelection(pid: pid_t?) -> (text: String?, via: String) {
        let none: (text: String?, via: String) = (nil, selectionReads.none)
        guard let pid, let node = AXFocusReader.focusedNode(pid: pid, timeout: 0.2) else { return none }
        let el = node.element
        var text: CFTypeRef?
        if AXUIElementCopyAttributeValue(el, kAXSelectedTextAttribute as CFString, &text) == .success,
           let s = text as? String, !s.isEmpty {
            return (s, selectionReads.text)
        }
        // A web page: the selection as a text marker range.
        var range: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, "AXSelectedTextMarkerRange" as CFString, &range) == .success,
              let r = range else { return none }
        var out: CFTypeRef?
        guard AXUIElementCopyParameterizedAttributeValue(el, "AXStringForTextMarkerRange" as CFString, r, &out) == .success,
              let s = out as? String, !s.isEmpty else { return none }
        return (s, selectionReads.marker)
    }

    /// Whitespace runs as one space, trimmed: a copied line can gain a newline.
    static func sameText(_ a: String, _ b: String) -> Bool {
        func flat(_ s: String) -> String { s.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ") }
        return flat(a) == flat(b)
    }

    /// Taken just before a line: for the agent's own copy chord, the
    /// pasteboard's change count and the selection the chord will copy; nil
    /// for any other line, or when nothing may be reported.
    struct CopyProbe { let changeCount: Int; let selection: String?; let via: String }

    func copyProbe(_ cmd: Command, keysPID: pid_t? = nil) -> CopyProbe? {
        guard case .press(let keys) = cmd, Self.chordKeys(held.keys + keys) == Self.copyChord else { return nil }
        let front = frontAppIdentity()
        if PasswordManagers.matches(bundleID: front.bundleID, appName: front.name, title: nil) { return nil }
        if let pid = keysPID {
            let target = appOfPID(pid)
            if PasswordManagers.matches(bundleID: target.bundleID, appName: target.name, title: nil) { return nil }
        }
        if copySourceIsSecure() { return nil }
        let read = selectedText(keysPID)
        let selection = read.text.flatMap { $0.isEmpty ? nil : $0 }
        return CopyProbe(changeCount: pasteboardChangeCount(), selection: selection,
                         via: selection == nil ? Self.selectionReads.none : read.via)
    }

    /// After the chord went out: the text it put on the clipboard, capped,
    /// or nothing (no probe, the clipboard did not change in time or changed
    /// more than once, it holds other text than the selection, or it is
    /// marked).
    func copiedText(_ probe: CopyProbe?) -> [String: String] {
        guard let probe else { return [:] }
        let probed = ["copy_selection": probe.via]
        guard let selection = probe.selection else { return probed }  // the selection could not be read
        let deadline = Date().addingTimeInterval(copyWait)
        var seen = probe.changeCount
        while seen == probe.changeCount, Date() < deadline {
            copySleep(10_000)
            seen = pasteboardChangeCount()
        }
        guard seen != probe.changeCount else { return probed }
        // The rest of the window: another change (a copy the user made too) voids the report.
        while Date() < deadline {
            copySleep(10_000)
            if pasteboardChangeCount() != seen { return probed }
        }
        let read = pasteboardText()
        guard !read.marked, let text = read.text, !text.isEmpty, Self.sameText(text, selection) else { return probed }
        return probed.merging(["copied": "text", "copied_text": String(text.prefix(Self.maxCopiedChars)),
                               "copied_chars": String(text.count)]) { a, _ in a }
    }

    /// `copy X Y W H`: the picture the brain sent with the command goes to the
    /// clipboard. No input events. Dry-run reports only; Guide refuses.
    public func copyPicture(_ png: Data?) -> ExecOutcome {
        func fail(_ why: String) -> ExecOutcome { ExecOutcome(ok: false, error: why, via: "none") }
        if mode == .guide { return fail(Self.guideRefusal) }
        guard let png, !png.isEmpty, png.count <= Self.maxClipboardPNG,
              png.starts(with: [0x89, 0x50, 0x4E, 0x47]) else { return fail("bad_command: copy came without a picture") }
        if mode == .dryRun {
            return ExecOutcome(ok: true, via: "dry-run", postedAt: clock.now(), observed: ["copied": "picture"])
        }
        let t = clock.now()
        guard writeClipboard(png) else { return fail("copy_failed") }
        return ExecOutcome(ok: true, via: "clipboard", postedAt: t, observed: ["copied": "picture"])
    }

    /// The running process for an app bundle path. Replaceable in tests.
    public var runningPID: (String) -> pid_t? = { path in
        Executor.pid(of: path, among: NSWorkspace.shared.runningApplications.map { ($0.bundleURL, $0.processIdentifier) })
    }

    /// The app a Background `open` launched that was not in the running list
    /// yet (bundle path); nil once found, or after a click names another app.
    public private(set) var launchingPath: String?
    /// How long a key line waits for that app to appear. Replaceable in tests.
    public var launchWait: TimeInterval = 2.0

    /// `runningPID(path)`, asked again every 50 ms for up to `launchWait`.
    func waitRunning(_ path: String) -> pid_t? {
        let deadline = Date().addingTimeInterval(launchWait)
        while true {
            if let pid = runningPID(path) { return pid }
            if Date() >= deadline { return nil }
            usleep(50_000)
        }
    }

    /// A bundle path with links resolved. On macOS 26, /Applications/Safari.app
    /// is a link (../System/Cryptexes/App/System/Applications/Safari.app, itself
    /// through a link) and the running Safari reports its bundle at the final
    /// target under /System/Volumes/Preboot, so a plain comparison never found it.
    static func resolvedBundle(_ url: URL) -> String { url.standardizedFileURL.resolvingSymlinksInPath().path }

    /// Two bundle URLs name the same app, links resolved on both sides.
    static func sameBundle(_ a: URL, _ b: URL) -> Bool {
        a.standardizedFileURL.path == b.standardizedFileURL.path || resolvedBundle(a) == resolvedBundle(b)
    }

    /// The running process whose bundle is `path`. The same path as given
    /// wins; else the first whose bundle is the same once links are resolved.
    /// Only bundles with the same file name as the path or its link target
    /// are resolved, so a lookup does not touch the disk for every running app.
    static func pid(of path: String, among apps: [(bundle: URL?, pid: pid_t)]) -> pid_t? {
        let url = URL(fileURLWithPath: path).standardizedFileURL
        if let exact = apps.first(where: { $0.bundle?.standardizedFileURL.path == url.path }) { return exact.pid }
        let resolved = resolvedBundle(url)
        let names: Set<String> = [url.lastPathComponent, (resolved as NSString).lastPathComponent]
        return apps.first { app in
            guard let b = app.bundle?.standardizedFileURL, names.contains(b.lastPathComponent) else { return false }
            return resolvedBundle(b) == resolved
        }?.pid
    }

    /// The process NSWorkspace returned for the last `open` (the live
    /// `performOpen` sets it; nil when it named none). Where several running
    /// processes share the bundle, keys go to that one.
    var openedPID: pid_t?

    /// The pid of the app `open` just opened at `path`: the one NSWorkspace
    /// returned when it is that app and still runs, else the running list's.
    func pidOpened(_ path: String) -> pid_t? {
        if let pid = openedPID, isRunning(pid), let bundle = bundleOf(pid),
           Self.sameBundle(bundle, URL(fileURLWithPath: path)) {
            return pid
        }
        return runningPID(path)
    }

    /// The bundle of a running process. Replaceable in tests.
    var bundleOf: (pid_t) -> URL? = { NSRunningApplication(processIdentifier: $0)?.bundleURL }
    /// A running app's display name, as the client reports the app in front. Replaceable in tests.
    var appName: (pid_t) -> String? = { NSRunningApplication(processIdentifier: $0)?.localizedName }

    // MARK: element commands (press #N, type #N "...", focus #N)

    /// Act on an element of an `ax.elements` table. Refuses an element that
    /// is not in the target app (`off_target_element`) and one whose role,
    /// name or frame changed since the table was sent (`stale_target`).
    /// Dry-run only re-reads it. Otherwise the AX action comes first; when the
    /// element has none, the command falls back to a click or typed keys at
    /// the element (the same path, and checks, as pixel commands).
    /// `axOnly` (the brain's fast safety path): never fall back to a click or
    /// typed keys at the element's centre when AX focus or press fails;
    /// refuse with `ax_focus_failed` instead, so the brain checks the line
    /// the normal way before it is sent again.
    /// The app element tables are read from and element lines act in: the
    /// target app. With the whole screen shared and no target app, the app
    /// commands go to: in Background and dry-run the app the last command
    /// went to while it runs, else the app in front; in Drive and Guide the
    /// app in front. Never Freefall, so with Freefall in front there is none.
    public func elementApp() -> pid_t? {
        if let name = targetApp { return Apps.find(name)?.processIdentifier }
        if mode == .background || mode == .dryRun, let last = lastPID, last != ownPID, isRunning(last) { return last }
        if mode != .background, mode != .dryRun, let panel = screenPanelPID() { return panel }
        guard let f = frontmostPID(), f != ownPID else { return nil }
        return f
    }
    /// Bundle paths of the apps an `open` line opened (a link: its browser)
    /// since the task began: with the app the user named, the task's target
    /// apps, the only ones whose covered elements a whole-screen table lists.
    /// Written on the executor's queue, read on the main thread.
    private let openedLock = NSLock()
    private var opened: Set<String> = []
    public var openedApps: Set<String> {
        openedLock.lock()
        defer { openedLock.unlock() }
        return opened
    }
    func noteOpened(_ path: String?) {
        guard let path else { return }
        openedLock.lock()
        opened.insert(path)
        openedLock.unlock()
    }
    /// The page's menu button whose last press opened its menu
    /// (`observed.menu` "opened"), until a press says it closed or another
    /// opener's menu opened: the element table walks the menu found near it
    /// first (AXSearch.menuNear). Written on the executor's queue, read off it.
    private let menuOpenerLock = NSLock()
    private var menuOpenerNode: AXNode?
    public var openMenuOpener: AXNode? {
        menuOpenerLock.lock()
        defer { menuOpenerLock.unlock() }
        return menuOpenerNode
    }
    func noteWebMenu(_ opener: AXNode, state: String) {
        menuOpenerLock.lock()
        menuOpenerNode = state == "opened" ? opener : nil
        menuOpenerLock.unlock()
    }
    /// A new task: no app was opened for it yet.
    public func resetOpenedApps() {
        openedLock.lock()
        opened.removeAll()
        openedLock.unlock()
        menuOpenerLock.lock()
        menuOpenerNode = nil
        menuOpenerLock.unlock()
    }
    /// The process still runs. Replaceable in tests.
    public var isRunning: (pid_t) -> Bool = { NSRunningApplication(processIdentifier: $0).map { !$0.isTerminated } ?? false }
    /// The app whose window is on top at a global point (Freefall's own
    /// windows left out). Replaceable in tests.
    public var topPID: (CGPoint) -> pid_t? = { Apps.pidAt($0, excluding: [ProcessInfo.processInfo.processIdentifier]) }
    /// The whole screen is shared and the element's app is under another
    /// app's window at its centre: a click there would land in that app.
    /// The other app is never named to the brain.
    static let coveredByWindow = "covered_by_window: another app's window is over that element, so nothing was clicked"
    /// With no target app, another app's window is on top at `p`. A point
    /// with no window on top is not covered.
    static func covered(at p: CGPoint, pid: pid_t, hasTarget: Bool, top: (CGPoint) -> pid_t?) -> Bool {
        guard !hasTarget, let owner = top(p) else { return false }
        return owner != pid
    }

    /// A text element is pressed with a click at its centre, not AXPress:
    /// WebKit gives page text an AXPress that reports success and does
    /// nothing. GitHub's label menu lists each label as AXStaticText, and
    /// `press #4` on "bug Popular" changed nothing ten turns in a row.
    /// AX-only lines keep AXPress: no click may go out for them.
    static func pressesByClick(role: String, axOnly: Bool) -> Bool {
        !axOnly && role == "AXStaticText"
    }

    /// Chrome can update the selected radio and address bar on AXPress
    /// without activating the tab's web contents. Only native browser
    /// controls qualify. Web forms keep their ordinary press semantics.
    static func browserTab(role: String, bundleID: String?, native: () -> Bool) -> Bool {
        guard role == "AXRadioButton" || role == "AXTab", let bundleID, addressBarBrowsers.contains(bundleID) else { return false }
        return native()
    }

    /// A to-do row whose name starts with its done state (Reminders:
    /// "Incomplete, call mum, Reminders, Today"): AXPress on it marks it
    /// complete or not complete, which is user data the task never asked to
    /// change when it only meant to pick the row. `name` is a snapshot's:
    /// title, description, placeholder and identifier joined by U+001F, and
    /// a reminder's cell has no title (its words are its description), so
    /// each part is checked, not the whole.
    static func isTodoRow(role: String, name: String) -> Bool {
        ["AXCell", "AXRow"].contains(role) && name.split(separator: "\u{1F}").contains { part in
            part.hasPrefix("Incomplete, ") || part.hasPrefix("Completed, ")
        }
    }
    static let todoNotSelectedDetail = "the reminder was not selected, and its done state was left as it was"

    public func executeElement(_ cmd: Command, node: AXNode, expected: ElementSnapshot, mapping: Mapping?,
                               axOnly: Bool = false, confirmed: Bool = false, toggle: Bool = false) -> ExecOutcome {
        injected.begin()
        defer { injected.end() }
        commandDepth += 1
        defer { commandDepth -= 1 }
        if commandDepth == 1 { pillMoved = false }
        let selection = selectedAll
        selectedAll = nil
        lastClickForFocus = nil  // a click at the element's centre below sets it again
        func fail(_ why: String, _ detail: String? = nil) -> ExecOutcome {
            ExecOutcome(ok: false, error: why, via: "none", observed: detail.map { ["detail": $0] } ?? [:])
        }
        if mode == .guide && !cmd.isGuideSafe { return fail(Self.guideRefusal) }
        // With no target app the table is that of elementApp(): an element
        // from another app (the app commands go to changed) is refused.
        guard let pid = elementApp() else { return fail("no_target_app") }
        guard expected.pid == pid, node.pid == pid else {
            // The app in front is a system permission prompt (the Local
            // Network prompt a web page raised over Chrome):
            // say so, not "another app". Nothing is pressed either way; the
            // user answers privacy prompts, never the agent.
            if Self.isPromptHost(bundleOfPID(pid)) { return fail(Self.systemPromptInFront, Self.systemPromptDetail) }
            return fail("off_target_element")
        }
        let now = ElementReader.snapshot(node)
        if let why = ElementCheck.changed(expected, now) { return fail("stale_target", why) }
        guard let now else { return fail("stale_target", "element gone") }
        let center = now.center.map { CGPoint(x: $0.x, y: $0.y) }
        if cmd.isShow {
            // Re-read and checked like any element line; then only shown.
            var out = ExecOutcome(ok: true, via: "overlay", postedAt: clock.now(), observed: node.summary, cursor: center)
            if now.frame.count == 4 { out.area = CGRect(x: now.frame[0], y: now.frame[1], width: now.frame[2], height: now.frame[3]) }
            return out
        }
        if case .focusElement = cmd {} else if !now.enabled { return fail("element_disabled") }
        if mode == .dryRun {
            return ExecOutcome(ok: true, via: "dry-run", postedAt: clock.now(), observed: node.summary, cursor: center)
        }
        if !held.isEmpty && lastPID != pid {
            releaseAll()
            return fail("target_changed")
        }
        lastPID = pid
        let app = AXNode.application(pid: pid)
        let t = clock.now()

        var focusedNode = false
        func focus() -> Bool {
            guard node.set(kAXFocusedAttribute, kCFBooleanTrue) else { return false }
            lastFocused = node
            focusedNode = true
            return true
        }
        // The pixel path at the element's centre, for elements without the AX action.
        func atCenter(_ c: Command) -> ExecOutcome {
            if axOnly { return Self.axFocusFailed }
            guard let p = center, let m = mapping, let shot = m.toShot(Double(p.x), Double(p.y)) else {
                return fail("no_frame_mapping")
            }
            // With no target app a click at a point goes to the app on top
            // there, which may not be the element's.
            if Self.covered(at: p, pid: pid, hasTarget: targetApp != nil, top: topPID) { return fail(Self.coveredByWindow) }
            switch c {
            case .click: return execute(.click(x: shot.x, y: shot.y, button: .left, count: 1), mapping: m)
            default: return execute(c, mapping: m)
            }
        }

        switch cmd {
        case .pressElement:
            // A page can name its own controls Back or Forward. Only the
            // browser's own controls may use the navigation shortcut.
            if axOnly, !node.isText || now.name.lowercased().contains("address") {
                guard let bundle = bundleIDOf(pid) else { return Self.axFocusFailed }
                if bundle != "com.apple.systempreferences" && bundle != "com.apple.finder" {
                    guard Self.addressBarBrowsers.contains(bundle), let center,
                          onNativeUI(pid, center), !inWebPage(node) else { return Self.axFocusFailed }
                }
            }
            // An element in a window behind another of the app's windows, in
            // Drive: that window comes to the front first. A click at the
            // centre went to the window in front, and a press on a tab there
            // changed nothing the user could see. The fast path (`axOnly`)
            // raises nothing: it refuses, and the normal path raises the
            // window and checks the click after it.
            var raised = false
            if mode == .drive {
                switch bringWindowForward(node, raise: !axOnly) {
                case .front: break
                case .behind: return Self.axFocusFailed
                case .raised: raised = true
                case .failed(let why): return fail("stale_target", why)
                }
            }
            // A menu a web page draws itself, in Drive: its items get a real
            // click at their centre, never AXPress (see execute), and a
            // press on its opener reports whether the menu is open after it
            // (`observed.menu`), waiting a moment for the page to draw it:
            // a table read before the menu showed made the model press the
            // menu's button again, closing it. A page's combo box that takes
            // no typing (a ticket type list) is such an opener: AX focus is
            // all a press gave it, and its list never opened.
            let combo = mode == .drive && Self.selectOnlyCombo(role: node.role, editable: { self.editableInPage(node) })
            let web: WebMenuPart? = combo ? .opener : (mode == .drive && !node.isText ? Self.webMenuPart(role: node.role) : nil)
            let inPage = web != nil && inWebPage(node)
            let opener = inPage && web == .opener
            let wasOpen = opener && webMenuOpen(node)
            var out: ExecOutcome
            // The name field of a file's row or icon (Finder's list and icon
            // views) outside a web page, not being renamed: the press selects
            // the file. A name being renamed keeps AX focus below.
            if node.isText, let named = nameItemToSelect(node) {
                out = pressNameItem(named.item, kind: named.kind, axOnly: axOnly, at: t, observed: node.summary, cursor: center) {
                    if !axOnly, let why = webItemSteady(node, checked: now.frame, what: "file name") { return fail("stale_target", why) }
                    return atCenter(.click(x: 0, y: 0, button: .left, count: 1))
                }
                if raised { out.observed["window"] = "raised" }
                return out
            }
            if node.isText, !(inPage && combo), focus() {
                out = ExecOutcome(ok: true, via: "ax-focus", postedAt: t, observed: node.summary, cursor: center)
                if raised { out.observed["window"] = "raised" }
                return out
            } else if !toggle, Self.isTodoRow(role: now.role, name: now.name) {
                // A press on a reminder's row selects it; only a line the
                // brain marked `toggle` (the task asks to complete or
                // uncomplete one) presses it. Nothing else is tried: a click
                // could land on its check box.
                guard axSelect(node) else { return fail(Self.notSelected, Self.todoNotSelectedDetail) }
                out = ExecOutcome(ok: true, via: "ax-select", postedAt: t, observed: node.summary, cursor: center)
                out.observed["selected"] = "true"
            } else if mode == .drive, now.role == "AXRadioButton" || now.role == "AXTab",
                      Self.browserTab(role: now.role, bundleID: bundleIDOf(pid), native: {
                          guard let window = node.node(kAXWindowAttribute) else { return false }
                          return ElementReader.inChrome(node, window: window)
                      }) {
                // Refuse the AX-only attempt so the normal checked click
                // path can retry. Never post a click on an AX-only line.
                if axOnly { return Self.axFocusFailed }
                if let why = webItemSteady(node, checked: now.frame, what: "browser tab", browserTab: true) { return fail("stale_target", why) }
                out = atCenter(.click(x: 0, y: 0, button: .left, count: 1))
            } else if opener, Self.pageSelect(role: now.role, inPage: inPage, bundle: bundleIDOf(pid)) {
                // AXPress can block while a native select is tracking its
                // menu, starving the next focus and table reads. Open once
                // through the checked event path, never retry a blind press.
                if axOnly { return Self.axFocusFailed }
                if let why = webItemSteady(node, checked: now.frame, what: "list button") { return fail("stale_target", why) }
                out = atCenter(.click(x: 0, y: 0, button: .left, count: 1))
            } else if Self.pressesByClick(role: now.role, axOnly: axOnly) {
                // Page text (AXStaticText) is clicked at its centre, not AXPress, and
                // only where it holds still and is what the app hits there: a list
                // that re-renders (a menu filtered as you type) could put the click
                // on the row next to it, which the gate never judged. Text inside a
                // link or button: the click would press that control, so the
                // planner presses it by its own name.
                if let inside = controlAround(node, rowName: now.name) { return fail(inside) }
                if let why = textClickSteady(node, checked: now.frame) { return fail("stale_target", why) }
                out = atCenter(.click(x: 0, y: 0, button: .left, count: 1))
                // A page redraws a row (a check box) a moment after the click:
                // the brain waits for that before the next screenshot.
                if out.ok, walkEnd == "AXWebArea" {
                    out.observed["text_click"] = "web"
                    // Where the row is now (it may have moved since the table):
                    // the brain compares that band, in screenshot pixels.
                    if let m = mapping, now.frame.count == 4,
                       let r = AXSearch.shotRect(CGRect(x: now.frame[0], y: now.frame[1], width: now.frame[2], height: now.frame[3]), m) {
                        out.observed["row"] = "\(r.x),\(r.y),\(r.w),\(r.h)"
                    }
                }
            } else if !node.isText, !(inPage && web == .item), node.actions.contains(kAXPressAction), node.perform(kAXPressAction) {
                out = ExecOutcome(ok: true, via: "ax-press", postedAt: t, observed: node.summary, cursor: center)
            } else {
                // A page's menu item is clicked only where it holds still and
                // is what the app hits at its centre: a menu that animates or
                // re-renders could put the click on the item next to it
                // (Delete, Report), which the gate never judged. The same for
                // a select-only combo box, and for an element whose window
                // was just brought forward.
                if inPage, web == .item || combo, !axOnly,
                   let why = webItemSteady(node, checked: now.frame, what: combo ? "list button" : "menu item") {
                    return fail("stale_target", why)
                }
                if raised, !axOnly, let why = webItemSteady(node, checked: now.frame, what: "element") {
                    return fail("stale_target", why)
                }
                out = atCenter(.click(x: 0, y: 0, button: .left, count: 1))
            }
            if opener, out.ok {
                let state = waitWebMenu(node, wasOpen: wasOpen)
                out.observed["menu"] = state
                noteWebMenu(node, state: state)
            }
            if raised { out.observed["window"] = "raised" }
            return out
        case .focusElement:
            if focus() { return ExecOutcome(ok: true, via: "ax-focus", postedAt: t, observed: node.summary, cursor: center) }
            return atCenter(.click(x: 0, y: 0, button: .left, count: 1))
        case .typeElement(_, let text):
            if !confirmed, Self.mayBeSecure(node) { return Self.secureFieldRefusal }
            // A text area whose value cannot be set takes no typing: Mail's
            // viewer shows the selected message's header block as one
            // ("message.header.content"), and `type #20` meant for a new
            // message's body went there and never landed (case mail-005).
            // Refused before anything is focused or typed.
            if Self.readOnlyTextArea(role: node.role, valueSettable: node.isSettable(kAXValueAttribute),
                                     editableAncestor: node.attr("AXEditableAncestor") != nil) {
                return fail(Self.readOnlyField, Self.readOnlyFieldDetail)
            }
            if let selection {
                var out = replaceSelection(selection, text: text, pid: pid, requested: node, planned: [])
                if out.ok { out.cursor = center }
                return out
            }
            let keysOnly = typesAsKeys(role: node.role, pid: pid, inWebPage: { self.inWebPage(node) })
            func focusField() -> Bool {
                guard focus() else { return false }
                if keysOnly { _ = Self.selectWholeText(AXTextField(node)) }
                return true
            }
            var out = typeIntoElement(text, pid: pid, mapping: mapping, focus: focusField, axOnly: axOnly, keysOnly: keysOnly,
                                      axInsert: {
                                          // The field took AX focus: insert into it first. What the
                                          // app reports focused (a combo box's inner field) only
                                          // while that sits with the field, never a dialog's own field.
                                          if focusedNode, node.isText,
                                             let inserted = self.axType(text, field: AXTextField(node), planned: []) { return inserted }
                                          guard AXSearch.fieldFocus(node, app: app) == .inField else { return nil }
                                          return self.axType(text, app: app, planned: [])
                                      },
                                      clickCenter: { atCenter(.click(x: 0, y: 0, button: .left, count: 1)) },
                                      fieldFocus: { AXSearch.keysFocus(node, app: app) },
                                      centerCheck: {
                                          let first = node.frame
                                          self.focusSleep(50_000)
                                          let second = node.frame
                                          let hit = center.flatMap { app.element(at: $0) }
                                          return Self.centerClickRefusal(
                                              first: first, second: second, center: center,
                                              hitInField: hit.map { Self.isSelfOrDescendant($0, of: node) } ?? false)
                                      })
            if out.ok { out.cursor = center }
            // Text typed into a page's combo box (a "Where from?" field) only
            // counts once a suggestion is picked: say when the list showed,
            // so the next turn presses the suggestion (a row of its table).
            if out.ok, mode == .drive, node.role == "AXComboBox", inWebPage(node) {
                out.observed["list"] = waitWebList(node)
            }
            return out
        default:
            return fail("bad_command: not an element command")
        }
    }

    /// `press cmd+end` (or cmd+home) as Cmd+Down (Cmd+Up) while a text input
    /// (text field, text area, combo box or editable web content) has the
    /// keyboard focus of the app keys go to, read now; as written otherwise.
    /// In Finder and file lists Cmd+Down opens the selected item, so an
    /// unread or non-text focus never gets the rewrite.
    func documentEndsInText(_ cmd: Command) -> Command {
        guard case .press(let keys) = cmd else { return cmd }
        let text = EventPlanner.macDocumentEnds(keys)
        guard text != keys else { return cmd }
        guard case .app(let pid) = keysTarget(), case .element(let f) = readFocus(pid), f.editable, !f.isSecure else { return cmd }
        return .press(keys: text)
    }

    /// `type #N` on a text area that shows text but cannot be edited.
    public static let readOnlyField = "read_only_field"
    static let readOnlyFieldDetail = "that text area shows text but cannot be edited (such as a message's header); nothing was typed"

    /// A text area whose value Accessibility says cannot be set, and which is
    /// not inside editable web content. Text fields and combo boxes are not
    /// judged this way.
    static func readOnlyTextArea(role: String, valueSettable: Bool, editableAncestor: Bool) -> Bool {
        role == "AXTextArea" && !valueSettable && !editableAncestor
    }

    /// An element line found a macOS permission prompt in front.
    public static let systemPromptInFront = "system_prompt_in_front"
    static let systemPromptDetail = "a macOS permission prompt is in front of the app; the user answers it. Nothing was pressed"
    /// The processes that show macOS's permission prompts (tccd asks them):
    /// the brain's permission_prompts.PROMPT_APPS, macOS part.
    static let promptHostBundles: Set<String> = ["com.apple.usernotificationcenter", "com.apple.coreservices.uiagent",
                                                 "com.apple.universalaccessauthwarn"]

    static func isPromptHost(_ bundle: String?) -> Bool {
        bundle.map { promptHostBundles.contains($0.lowercased()) } ?? false
    }

    /// Why the one click on a field's centre in Drive `type #N` must not go
    /// out, or nil when it may: the field's frame was read twice about 50 ms
    /// apart and did not change, the centre lies in it, and the app's hit
    /// test there is the field or inside it. A click on a neighbouring
    /// element (a Send button beside the field, a list that scrolled) is
    /// never sent.
    static func centerClickRefusal(first: CGRect?, second: CGRect?, center: CGPoint?, hitInField: Bool) -> String? {
        guard let a = first, let b = second, a.width > 0, a.height > 0 else { return "the field's frame could not be read" }
        guard a == b else { return "the field moved while it was read; nothing was clicked" }
        guard let c = center, a.contains(c) else { return "the field's centre is not inside its frame; nothing was clicked" }
        guard hitInField else { return "another element is at the field's centre; nothing was clicked" }
        return nil
    }

    /// `hit` is `node` or lies inside it (at most 32 levels up).
    static func isSelfOrDescendant(_ hit: AXNode, of node: AXNode) -> Bool {
        var n: AXNode? = hit
        for _ in 0..<32 {
            guard let cur = n else { return false }
            if CFEqual(cur.element, node.element) { return true }
            n = cur.parent
        }
        return false
    }

    /// Typing, or Return or Space, into a password field without the user's
    /// yes on that line. Nothing is posted; the brain asks and sends the line
    /// again with `confirmed`.
    public static let secureFieldRefusal = ExecOutcome(ok: false, error: "secure_field", via: "none",
                                                       observed: ["detail": "the focused field is a password field or could not be read; nothing was posted"])

    /// Lines that put keys into the focused field: typing, Return with any
    /// modifiers (Cmd+Return can submit a form too), and Space with Shift at
    /// most, pressed or held (Space presses what has focus; Cmd+Space and
    /// Control+Space are system shortcuts, checked by the brain's gate).
    static func goesToFocusedField(_ cmd: Command) -> Bool {
        func name(_ key: String) -> String { Keys.normalize(key) ?? key }
        switch cmd {
        case .type: return true
        case .press(let keys):
            let names = keys.map(name)
            return names.contains("return") || (names.contains("space") && names.allSatisfy { $0 == "space" || $0 == "shift" })
        case .hold(let key): return ["return", "space"].contains(name(key))
        default: return false
        }
    }

    /// Whether those keys may land in a password field: the focused element
    /// of the app keys go to (the target app in Background, the frontmost
    /// app in Drive) is one or cannot be read, or the last background click
    /// focused one. Only the role is read, never a value.
    /// Replaceable in tests.
    public lazy var typesIntoSecureField: () -> Bool = { [unowned self] in self.focusIsSecure() }

    func focusIsSecure() -> Bool {
        let pid: pid_t? = mode == .drive ? (targetApp.flatMap { Apps.find($0)?.processIdentifier } ?? frontmostPID())
                                         : targetPID(at: nil)
        let lastSecure = pid.map { p in lastFocused.map { $0.pid == p && $0.isSecure } ?? false } ?? false
        // Mail's compose body shows no content, so the read below cannot rule
        // out a password field in it; under MailComposeBody's checks (Mail in
        // front and focused, the "message body" of a compose window, no sheet
        // or dialog, Secure Input off) it is a plain text area.
        if mode == .drive, !lastSecure, let pid, mailComposeBody(pid) { return false }
        return Self.secureOrUnread(pid: pid, lastSecure: lastSecure, read: { p in
            SecureFieldMask.enableManualAccessibility(pid: p)  // Electron apps list their fields only then
            return SecureFieldMask.focusedField(.app(p), Self.focusAX)
        }, pageClean: { SecureFieldMask.checkRememberedPage($0) == .clean })
    }

    /// The capture's AX reads with the executor's longer timeout (0.2 s):
    /// a read that times out refuses, so a slow app should get the time.
    static let focusAX: SecureFieldMask.AXOps<AXUIElement> = {
        var ax = SecureFieldMask.liveAX
        ax.setTimeout = { AXUIElementSetMessagingTimeout($0, 0.2) }
        return ax
    }()

    /// Fails closed (found in review): only a read that
    /// finds the focus on a field that is not a password field, or nothing
    /// focused, lets keys go without a yes. No app to read, an AX error or
    /// timeout, a page that does not say where its focus is, or a password
    /// field without bounds all count as a password field.
    ///
    /// A web page that does not say where its focus is counts as clean only
    /// when a check of that whole page finds no password field in it (the
    /// frame mask's own check, `SecureFieldMask.checkPage`). A review
    /// of this rule found Space and Return on a page body asking twice per
    /// message. A page whose content is hidden still refuses.
    static func secureOrUnread(pid: pid_t?, lastSecure: Bool,
                               read: (pid_t) -> SecureFieldMask.FocusedField,
                               pageClean: (Int) -> Bool = { _ in false }) -> Bool {
        guard let pid else { return true }
        if lastSecure { return true }
        switch read(pid) {
        case .none: return false
        case .webArea(let page): return !pageClean(page)
        default: return true
        }
    }

    /// The same for an element of the table (`type #N`): a password field,
    /// or one whose role cannot be read.
    static func mayBeSecure(_ node: AXNode) -> Bool {
        let ax = focusAX
        ax.setTimeout(node.element)
        return SecureFieldMask.classify(focus: .value(node.element), role: ax.role, subrole: ax.subrole,
                                        frame: ax.frame) != .none
    }

    /// `type #N`: focus the field (or click it), insert the text through AX,
    /// else fall back to key events. In drive mode key events go to the
    /// system, that is to the frontmost app, and AX focus does not bring the
    /// target forward, so the fallback runs only while the target is
    /// frontmost: if it is not, the element's centre is clicked (the pixel
    /// path, with its window checks) and the target must then be frontmost,
    /// otherwise nothing is typed (`off_target_element`). Background mode
    /// posts keys to the target's pid, so it needs no such check.
    /// `axOnly`: no click at the centre; a field that refuses AX focus, or a
    /// drive-mode target that is not frontmost, refuses with `ax_focus_failed`.
    static let axFocusFailed = ExecOutcome(ok: false, error: "ax_focus_failed", via: "none",
                                           observed: ["detail": "the field refused AX focus; nothing was clicked or typed"])

    static let focusLeftFieldRefusal = ExecOutcome(
        ok: false, error: "stale_target", via: "none",
        observed: ["detail": "focus is in a sheet, dialog or menu outside the field; nothing was typed"])

    /// The field is in a window behind the one in front (a draft behind
    /// another draft), which the click could not bring forward, or which is
    /// covered at the field's centre: keys would reach the window in front.
    static let windowBehindRefusal = ExecOutcome(
        ok: false, error: "stale_target", via: "none",
        observed: ["detail": "the field is in a window behind the one in front; nothing was typed"])

    /// Key events go to whatever has focus. `fieldFocus` says where that is
    /// (`FocusGuard.fieldFocus`). In a sheet, dialog or menu outside the
    /// field (a modal dialog that kept focus on its default button while AX
    /// focus on the field behind it was accepted) nothing is typed
    /// (`stale_target`). In another ordinary window of the app the field is
    /// clicked once to bring its window forward, then checked again.
    /// `keysOnly`: no AX insert, the text goes in as keys (a browser's address
    /// bar, `browserAddressBar`), with all the checks of the key path.
    func typeIntoElement(_ text: String, pid: pid_t, mapping: Mapping?, focus: () -> Bool, axOnly: Bool = false,
                         keysOnly: Bool = false,
                         axInsert: () -> ExecOutcome?, clickCenter: () -> ExecOutcome,
                         fieldFocus: () -> FocusGuard<AXContainer>.FieldFocus = { .inField },
                         centerCheck: () -> String? = { "the field's centre was not checked" }) -> ExecOutcome {
        var clicked = false
        var clickedVia: String?
        // "none" means no input was posted. After the click that is not so,
        // even when nothing was typed.
        func afterClick(_ out: ExecOutcome) -> ExecOutcome {
            guard let clickedVia, !out.ok, out.via == "none" else { return out }
            var out = out
            out.via = clickedVia
            return out
        }
        if !focus() {
            if axOnly { return Self.axFocusFailed }
            let c = clickCenter()
            guard c.ok else { return c }
            clicked = true
            clickedVia = c.via
        }
        if !keysOnly, let out = axInsert() { return afterClick(out) }
        if mode == .drive && frontmostPID() != pid {
            if clickedVia == nil {
                if axOnly { return Self.axFocusFailed }
                let c = clickCenter()
                guard c.ok else { return c }
                clickedVia = c.via
            }
            guard waitFrontmost(pid) else {
                return afterClick(ExecOutcome(ok: false, error: "off_target_element", via: "none",
                                              observed: ["detail": "target app is not frontmost; keys would reach another app"]))
            }
        }
        // Drive: AX can accept focus on the field while the page puts keyboard
        // focus elsewhere. Google Maps' directions field took AX focus, a
        // button ("Search") had keyboard focus, and `type #22` failed with
        // input_not_focused without any click (cases real-212, real-213).
        // Click the field once, as a person would; the type checks focus again.
        // The click must land on the field itself (`centerCheck`): its frame is
        // the same in two reads and the hit test at its centre is the field or
        // inside it. Otherwise nothing is sent (`stale_target`).
        if mode == .drive, clickedVia == nil, !axOnly, case .element(let f) = readFocus(pid), !f.editable {
            if let why = centerCheck() {
                return ExecOutcome(ok: false, error: "stale_target", via: "none", observed: ["detail": why])
            }
            let c = clickCenter()
            guard c.ok else { return c }
            clicked = true
            clickedVia = c.via
        }
        switch fieldFocus() {
        case .inField: break
        case .blocked: return afterClick(Self.focusLeftFieldRefusal)
        case .otherWindow:
            // The field is in a window behind the one in front. One click at
            // its centre brings that window forward, only where the field is
            // what the app hits there (`centerCheck`): over a window in front
            // the click would land in that window instead (case mail-005, a
            // draft behind another draft). Then focus is checked again.
            if clicked || axOnly { return afterClick(Self.windowBehindRefusal) }
            if centerCheck() != nil { return Self.windowBehindRefusal }
            let c = clickCenter()
            guard c.ok else {
                return c.error?.hasPrefix("covered_by_window") == true ? Self.windowBehindRefusal : c
            }
            clickedVia = c.via
            guard fieldFocusSettles(fieldFocus) else { return afterClick(Self.windowBehindRefusal) }
        }
        let prevPreferAX = preferAX
        preferAX = false
        defer { preferAX = prevPreferAX }
        return afterClick(execute(.type(text: text), mapping: mapping))  // keys to the focused field
    }

    /// After the click that brings a field's window forward: its focus is
    /// in the field within about 0.3 s (the window takes a moment to become
    /// the focused one).
    func fieldFocusSettles(_ fieldFocus: () -> FocusGuard<AXContainer>.FieldFocus) -> Bool {
        for i in 0..<10 {
            if fieldFocus() == .inField { return true }
            if i < 9 { focusSleep(30_000) }
        }
        return false
    }

    /// Private Drive: the first press on a window of an app that is not in
    /// front only brings the app forward; many apps (Chrome) drop the click
    /// itself, and it would still be reported as done. So the shared app comes
    /// to the front first. Returns the error when nothing may be pressed: it
    /// did not come, or another of its windows now lies under the point
    /// (`stale_target`: the brain looks again and retries).
    func frontBeforePress(_ press: OSEvent) -> String? {
        guard let target = keyTarget(), frontmostPID() != target.pid else { return nil }
        let pointer = pointerLocation()
        let at = CGPoint(x: press.x ?? pointer.x, y: press.y ?? pointer.y)
        let window = windowUnder(target.pid, at)
        guard comesToFront(target) else { return Self.pressOffTarget }
        guard windowUnder(target.pid, at) == window, let stack = windowStack(),
              CaptureSource.offTarget([press], stack: stack, pointer: pointer) == nil else { return "stale_target" }
        return nil
    }

    /// True once the bound process is the frontmost app, asking macOS to
    /// bring it there if it is not.
    func comesToFront(_ target: ProcessIdentity) -> Bool {
        guard targetAlive(target) else { return false }
        if frontmostPID() == target.pid { return true }
        bringForward(target.pid)
        return waitFrontmost(target.pid) && targetAlive(target)
    }

    func waitFrontmost(_ pid: pid_t) -> Bool {
        let deadline = Date().addingTimeInterval(frontmostWait)
        while true {
            if frontmostPID() == pid { return true }
            if !(Date() < deadline) { return false }  // `<` only: see #1167
            usleep(20_000)
        }
    }

    // MARK: - Stop

    /// Release every held key and button. Returns the names released
    /// (for `computer.input.nack.released`).
    @discardableResult
    public func releaseAll() -> [String] {
        selectedAll = nil
        let names = held.names
        guard !names.isEmpty else { return [] }
        // Esc twice, a takeover, a closed connection or a crash: the button
        // goes back to where it went down before it is let go.
        let evs = EventPlanner.releaseAll(&held, at: pressedAt.map { (x: Double($0.x), y: Double($0.y)) })
        pressedAt = nil
        switch mode {
        case .dryRun, .guide: break
        case .drive:
            // Private Drive posted keys to the shared app: release them there.
            let keys: PostTarget = keyPID.map { .process($0) } ?? .system
            for e in evs { try? poster.post(e, to: Self.isKey(e) ? keys : .system) }
        case .background:
            if let pid = lastPID { for e in evs { try? poster.post(e, to: .process(pid)) } }
        }
        return names
    }
}

/// The real WindowServer process, found once by its executable path
/// (proc_pidpath), never by the name a process gives itself.
enum WindowServerProcess {
    static let executable = "/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer"
    /// nil when it cannot be found: then no window is taken for the pointer.
    static let pid: pid_t? = find()

    /// The first process running this executable (real paths compared).
    static func find(_ executable: String = executable) -> pid_t? {
        guard let want = realPath(executable) else { return nil }
        let count = proc_listallpids(nil, 0)
        guard count > 0 else { return nil }
        var pids = [pid_t](repeating: 0, count: Int(count) + 64)
        let got = pids.withUnsafeMutableBytes { proc_listallpids($0.baseAddress, Int32($0.count)) }
        guard got > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN))  // PROC_PIDPATHINFO_MAXSIZE
        for p in pids.prefix(Int(got)) where p > 0 {
            if proc_pidpath(p, &buf, UInt32(buf.count)) > 0, realPath(String(cString: buf)) == want { return p }
        }
        return nil
    }

    static func realPath(_ path: String) -> String? {
        guard let r = realpath(path, nil) else { return nil }
        defer { free(r) }
        return String(cString: r)
    }
}

/// The real Dock process, by its executable path like `WindowServerProcess`.
/// The Dock restarts (killall Dock, a crash) under a new pid, so the cached
/// pid is checked against the path on every use and found again when it moved.
enum DockProcess {
    static let executable = "/System/Library/CoreServices/Dock.app/Contents/MacOS/Dock"
    private static let lock = NSLock()
    nonisolated(unsafe) private static var cached: pid_t?

    /// This login session's Dock (another user's Dock under fast user
    /// switching is not ours). nil when it cannot be found: then the Dock's
    /// rows are left as they are.
    static func pid() -> pid_t? {
        lock.lock()
        defer { lock.unlock() }
        if let p = cached, isDock(p) { return p }
        cached = NSRunningApplication.runningApplications(withBundleIdentifier: "com.apple.dock")
            .map(\.processIdentifier).first(where: isDock)
        return cached
    }

    static func isDock(_ p: pid_t) -> Bool {
        var buf = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN))
        guard proc_pidpath(p, &buf, UInt32(buf.count)) > 0 else { return false }
        return WindowServerProcess.realPath(String(cString: buf)) == WindowServerProcess.realPath(executable)
    }

    /// The Dock's bar as Accessibility shows it: the frames of its lists, in
    /// Quartz global points. nil (the Dock's row then keeps blocking) when it
    /// cannot be read, when the Dock shows anything but lists (Mission
    /// Control, App Exposé, a folder stack), or when it shows none.
    static func bar(pid: pid_t) -> [CGRect]? {
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.1)
        var children: CFTypeRef?
        guard AXUIElementCopyAttributeValue(app, kAXChildrenAttribute as CFString, &children) == .success,
              let list = children as? [AXUIElement], !list.isEmpty else { return nil }
        var out: [CGRect] = []
        for el in list {
            AXUIElementSetMessagingTimeout(el, 0.1)
            let node = AXNode(el)
            guard node.role == "AXList", let f = node.frame else { return nil }
            out.append(f)
        }
        return out
    }

    /// What of the Dock blocks a click: the band from the bar's display edge
    /// to twice the bar's depth (magnified icons grow out of the bar), the
    /// whole length of that edge. nil when the bar is not wholly on one
    /// display (an autohidden Dock, a bar being moved): the row then blocks.
    static func band(_ bar: [CGRect], displays: [CGRect]) -> [CGRect]? {
        guard let first = bar.first else { return nil }
        let u = bar.dropFirst().reduce(first) { $0.union($1) }
        guard u.width > 0, u.height > 0,
              let d = displays.first(where: { $0.insetBy(dx: -1, dy: -1).contains(u) }) else { return nil }
        if u.width >= u.height {  // along the bottom
            let top = max(d.minY, u.minY - u.height)
            return [CGRect(x: d.minX, y: top, width: d.width, height: d.maxY - top)]
        }
        if u.midX < d.midX {  // on the left
            let right = min(d.maxX, u.maxX + u.width)
            return [CGRect(x: d.minX, y: d.minY, width: right - d.minX, height: d.height)]
        }
        let left = max(d.minX, u.minX - u.width)  // on the right
        return [CGRect(x: left, y: d.minY, width: d.maxX - left, height: d.height)]
    }
}
