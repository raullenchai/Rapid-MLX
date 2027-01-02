import CoreGraphics
import Foundation

/// What the client remembers about an element when it lists it in an
/// `ax.elements` table, and reads again right before acting on it. Pure
/// value, so the stale check is testable without the Accessibility API.
public struct ElementSnapshot: Equatable, Sendable {
    public var role: String
    /// Title, description, placeholder and identifier: what the element is
    /// called. Its value (typed text, a label's text) is not part of it, so
    /// typing into a field does not make the field stale.
    public var name: String
    /// Frame in Quartz global points: x, y, w, h.
    public var frame: [Double]
    public var enabled: Bool
    public var pid: Int32

    public init(role: String, name: String, frame: [Double], enabled: Bool, pid: Int32) {
        self.role = role
        self.name = name
        self.frame = frame
        self.enabled = enabled
        self.pid = pid
    }

    public var center: (x: Double, y: Double)? {
        guard frame.count == 4 else { return nil }
        return (frame[0] + frame[2] / 2, frame[1] + frame[3] / 2)
    }
}

/// Whole-screen tables (no target app): only what is not under another
/// app's window, so the brain never takes a covered element for what a
/// click there reaches. Pure, testable without the window server.
public enum ScreenTableFilter {
    /// One on-screen window that can be over an element, front to back:
    /// normal windows (layer 0) and those above them (floating panels,
    /// modal and system prompts, other apps' menus), but not the Dock, the
    /// menu bar, its status items or the pointer (`passThrough`).
    public struct Window: Sendable {
        public var pid: Int32
        public var rect: CGRect
        public var layer: Int
        public init(pid: Int32, rect: CGRect, layer: Int = 0) {
            self.pid = pid
            self.rect = rect
            self.layer = layer
        }
    }

    /// The cursor window level (CGWindowLevelForKey(.cursorWindow)).
    public static let cursorLevel = 2_147_483_630

    /// Window levels that never take an element's place in a table: the
    /// Dock (20), the menu bar (24) and its status items (25). The app's
    /// own menu bar items sit under them. Every other level above normal
    /// counts, so a system prompt over an app hides the app's elements there.
    public static let passThrough: Set<Int> = [20, 24, 25]

    /// A window from the window list that can cover an element: on a level
    /// at or above normal, not `passThrough`, and drawn (alpha above 0).
    public static func covers(layer: Int, alpha: Double) -> Bool {
        layer >= 0 && !passThrough.contains(layer) && alpha > 0
    }

    /// The pointer itself: the Window Server draws it in a small window at
    /// the cursor level, above everything, and a click goes through it to
    /// what is under the pointer. Counted as covering, it dropped the
    /// element under the pointer from every table. Only that window: any
    /// other owner's window at the cursor level (a drawing tool, a click
    /// visualiser, a screen-share overlay), or one larger than a pointer,
    /// still covers.
    public static func isPointer(layer: Int, owner: String?, rect: CGRect) -> Bool {
        layer == cursorLevel && owner == "Window Server" && rect.width <= 256 && rect.height <= 256
    }

    /// System agents that keep one window over the whole display while they
    /// draw only part of it: Notification Center (its banners and alerts,
    /// and its panel when open). Counted whole, that window covered every
    /// element of every app, so every whole-screen table went out empty
    /// while a notification stayed on screen.
    public static let overlayAgents: Set<String> = ["com.apple.notificationcenterui"]

    /// Processes whose menu bar panels a whole-screen table reads instead of
    /// the app in front: Control Center (its panel and its modules' panels,
    /// such as Focus) and SystemUIServer (the older menu extras). Neither
    /// ever becomes the app in front, so with a panel open the table read
    /// the app behind it, and the panel's controls were never listed (a
    /// Do Not Disturb row a run turned on could not be read).
    public static let menuBarPanelOwners: Set<String> = ["com.apple.controlcenter", "com.apple.systemuiserver"]
    /// The widest window counted as a menu bar panel (points): wider ones
    /// are app windows or overlays, never a status item's panel. Control
    /// Center's window is wider than the panel it draws: 656 pt on macOS
    /// 26.6 (layer 22, from the top of the display, 964 pt tall).
    public static let menuBarPanelMaxWidth: CGFloat = 800

    /// A window on screen as `menuBarPanel` judges it.
    public struct PanelWindow: Sendable {
        public var pid: Int32
        public var rect: CGRect
        public var layer: Int
        public var alpha: Double
        public var bundle: String?
        /// The owner is an accessory app (a menu bar extra with no Dock icon).
        public var accessory: Bool
        public init(pid: Int32, rect: CGRect, layer: Int, alpha: Double = 1, bundle: String?, accessory: Bool) {
            self.pid = pid
            self.rect = rect
            self.layer = layer
            self.alpha = alpha
            self.bundle = bundle
            self.accessory = accessory
        }
    }

    /// The processes of open menu bar panel candidates, front to back and
    /// distinct: each of `windows` (front to back) that can cover an element
    /// (`covers`), or that sits on the menu bar's or status items' level
    /// (24, 25) and is taller than the menu bar (a panel a status item opens
    /// may share its level; the bar and its items never are that tall), whose
    /// top edge lies within `menuBarHeight` + 8 points of the top of the
    /// display it is on (`displays`), at most `menuBarPanelMaxWidth` wide,
    /// owned by a process that is neither `front` nor `own`, and that is
    /// Control Center or SystemUIServer (`menuBarPanelOwners`) or an
    /// accessory app. Notification Center keeps its own handling
    /// (`overlayAgents`).
    public static func menuBarPanels(_ windows: [PanelWindow], displays: [CGRect], menuBarHeight: CGFloat,
                                     front: Int32?, own: Int32) -> [Int32] {
        var out: [Int32] = []
        var seen: Set<Int32> = []
        for w in windows {
            let barLevelPanel = (w.layer == 24 || w.layer == 25) && w.alpha > 0 && w.rect.height > menuBarHeight + 8
            guard covers(layer: w.layer, alpha: w.alpha) || barLevelPanel, w.pid != own, w.pid != front,
                  w.rect.width > 0, w.rect.height > 0, w.rect.width <= menuBarPanelMaxWidth else { continue }
            if let b = w.bundle, overlayAgents.contains(b) { continue }
            guard w.accessory || w.bundle.map(menuBarPanelOwners.contains) == true else { continue }
            guard let display = displays.first(where: { $0.contains(CGPoint(x: w.rect.midX, y: w.rect.minY + 1)) })
            else { continue }
            if w.rect.minY - display.minY <= menuBarHeight + 8, seen.insert(w.pid).inserted {
                out.append(w.pid)
            }
        }
        return out
    }

    /// The frontmost matching menu bar panel candidate (`menuBarPanels`), or nil.
    public static func menuBarPanel(_ windows: [PanelWindow], displays: [CGRect], menuBarHeight: CGFloat,
                                    front: Int32?, own: Int32) -> Int32? {
        menuBarPanels(windows, displays: displays, menuBarHeight: menuBarHeight, front: front, own: own).first
    }

    /// What `w` covers. Any window: itself. A window of an overlay agent
    /// (`bundle`, read only for a window that spans a display) that spans
    /// one of `displays`: only the parts it draws, `drawn` (the frames of
    /// its accessibility windows and their contents, in global points),
    /// clipped to `w`, so a banner still covers the rows under it, also
    /// partly. `drawn` nil (its windows could not be read): the whole
    /// window, as before, so the table stays empty (fails closed).
    public static func coverParts(_ w: Window, displays: [CGRect], bundle: () -> String?, drawn: () -> [CGRect]?) -> [Window] {
        guard displays.contains(where: { !$0.isEmpty && w.rect.contains($0) }),
              let b = bundle(), overlayAgents.contains(b) else { return [w] }
        guard let parts = drawn() else { return [w] }
        return parts.map { $0.intersection(w.rect) }
            .filter { !$0.isNull && $0.width > 0 && $0.height > 0 }
            .map { Window(pid: w.pid, rect: $0, layer: w.layer) }
    }

    /// The process whose window is first in front at `p` (`windows`: the
    /// cover filter's windows, front to back, so the pointer, the Dock and
    /// the menu bar are already left out and Notification Center counts only
    /// where it draws), or nil when no such window holds the point. A hit
    /// test names a click's point only when this is the app it reads.
    public static func frontPID(at p: CGPoint, windows: [Window]) -> Int32? {
        windows.first { $0.rect.contains(p) }?.pid
    }

    /// One node of an overlay agent's accessibility tree, as read.
    /// `children` nil: not read (a failed read, or past the read limit).
    public struct OverlayNode: Sendable {
        public var role: String
        public var subrole: String
        /// A title or description of its own.
        public var named: Bool
        public var frame: CGRect?
        public var children: [OverlayNode]?
        public init(role: String, subrole: String = "", named: Bool = false, frame: CGRect?, children: [OverlayNode]? = []) {
            self.role = role
            self.subrole = subrole
            self.named = named
            self.frame = frame
            self.children = children
        }
    }

    /// Roles walked through to what they hold when they have no name.
    static let overlayContainers: Set<String> = ["AXGroup", "AXScrollArea", "AXSplitGroup", "AXLayoutArea"]

    /// The only things Notification Center may draw for its window to cover
    /// just them: an alert or banner, or a stack of them. Anything else
    /// drawn (a widget, the open panel, a button) means the window may take
    /// a click anywhere (a click outside the open panel only closes it).
    public static let notificationSubroles: Set<String> = [
        "AXNotificationCenterAlertStack", "AXNotificationCenterAlert", "AXNotificationCenterBanner",
    ]

    /// Points around each drawn alert that cover too: its hover close
    /// button, its shadow and the edges of stacked cards stick out past
    /// its frame, so the error falls on the covering side.
    public static let alertMargin: CGFloat = 8

    /// Where an overlay agent draws (`coverParts` `drawn`), from its
    /// accessibility windows: the frames of its alerts and banners
    /// (`notificationSubroles`), each grown by `alertMargin`. A window, an
    /// unnamed container (the hosting view, the scroll area of the
    /// notification stack) and a zero-size node (SwiftUI groups often
    /// report one while their children have real frames) are walked into;
    /// an empty scroll area or zero-size node draws nothing. nil, unknown,
    /// so the whole window covers: no window, a node with no frame, a walked
    /// node whose children were not read, or anything drawn that is not an
    /// alert or banner (the open panel, a widget, a button, an empty window
    /// or container).
    public static func drawnFrames(_ windows: [OverlayNode]) -> [CGRect]? {
        guard !windows.isEmpty else { return nil }
        var out: [CGRect] = []
        var stack = windows
        while let n = stack.popLast() {
            guard let f = n.frame else { return nil }
            let zero = f.width <= 0 || f.height <= 0
            let alert = notificationSubroles.contains(n.subrole)
            if !alert && (zero || n.role == "AXWindow" || (!n.named && overlayContainers.contains(n.role))) {
                guard let kids = n.children else { return nil }
                if !kids.isEmpty {
                    stack += kids
                    continue
                }
                if zero || n.role == "AXScrollArea" { continue }  // nothing in it: nothing drawn
            }
            guard alert else { return nil }  // something else drawn: it may take any click
            out.append(f.insetBy(dx: -alertMargin, dy: -alertMargin))
        }
        return out
    }

    /// No window of another app in front of the element's own window (the
    /// first of `pid`'s windows under its centre; every window when none
    /// is) overlaps any part of its frame. A wide row half under a prompt is
    /// covered as a whole: a click on the prompt part must never be named by
    /// the row. Elements of an open menu or popover are kept over another
    /// app's normal window (they draw above it), not under a window above
    /// normal level (a floating panel or a system prompt). No frame: covered.
    public static func uncovered(_ snap: ElementSnapshot, layer: String?, pid: Int32, windows: [Window]) -> Bool {
        guard let c = snap.center else { return false }
        let rect = CGRect(x: snap.frame[0], y: snap.frame[1], width: snap.frame[2], height: snap.frame[3])
        let centre = CGPoint(x: c.x, y: c.y)
        let menu = layer == "menu" || layer == "popover"
        let own = windows.firstIndex { $0.pid == pid && $0.rect.contains(centre) } ?? windows.endIndex
        for w in windows[..<own] where w.pid != pid && !(menu && w.layer == 0) {
            let overlap = w.rect.intersection(rect)
            if !overlap.isNull && overlap.width > 0 && overlap.height > 0 { return false }
        }
        return true
    }
}

public enum ElementCheck {
    /// Frames may differ by this much (points) from rounding alone.
    public static let tolerance = 1.0

    /// nil when `now` is still the element the table listed; otherwise why
    /// not (the client reports any of these as `stale_target`).
    public static func changed(_ then: ElementSnapshot, _ now: ElementSnapshot?) -> String? {
        guard let now else { return "element gone" }
        if now.pid != then.pid { return "element in another process" }
        if now.role != then.role { return "role changed" }
        if now.name != then.name { return "label changed" }
        guard now.frame.count == 4, then.frame.count == 4 else { return "frame unknown" }
        for i in 0..<4 where abs(now.frame[i] - then.frame[i]) > tolerance { return "frame changed" }
        return nil
    }
}

/// One listed element: what goes on the wire, plus the client's handle and
/// snapshot for the re-check.
public struct ElementEntry<Ref> {
    public var info: AXElementInfo
    public var actionable: Bool
    public var snapshot: ElementSnapshot
    public var ref: Ref

    public init(info: AXElementInfo, actionable: Bool, snapshot: ElementSnapshot, ref: Ref) {
        self.info = info
        self.actionable = actionable
        self.snapshot = snapshot
        self.ref = ref
    }
}

public enum ElementOrdering {
    public static let defaultLimit = 150

    /// What sits in an open menu, popover, sheet or dialog first (`layer`):
    /// it is on top, and a cap must never cut it for controls behind it.
    /// Then, within each, visible and actionable first (enabled controls,
    /// then disabled ones, then text and images), each group in reading
    /// order; capped at `limit` and numbered from 1. Returns the entries and
    /// whether any were cut.
    /// Grid and list rows/cells rank after primary controls (buttons, fields,
    /// tabs, menus) so dense calendars or file lists never push toolbar
    /// controls past the 150-row cap.
    static let listItemRoles: Set<String> = ["AXCell", "AXRow"]

    public static func numbered<Ref>(_ items: [ElementEntry<Ref>], limit: Int = defaultLimit) -> ([ElementEntry<Ref>], Bool) {
        func group(_ e: ElementEntry<Ref>) -> Int {
            let base = e.info.layer == nil ? 4 : 0
            if e.actionable {
                if !e.snapshot.enabled { return base + 2 }
                return listItemRoles.contains(e.info.role) ? base + 1 : base
            }
            return base + 3
        }
        let sorted = items.enumerated().sorted { a, b in
            let ka = (group(a.element), a.element.info.y / 8, a.element.info.x, a.offset)
            let kb = (group(b.element), b.element.info.y / 8, b.element.info.x, b.offset)
            return ka < kb
        }.map(\.element)
        var out = Array(sorted.prefix(max(0, limit)))
        for i in out.indices {
            out[i].info.n = i + 1
            out[i].info.enabled = out[i].snapshot.enabled ? nil : false
        }
        return (out, items.count > out.count)
    }

    /// Same elements, same names, same rects: the brain's table still holds.
    /// A crop can follow a moving window, leaving screenshot rects unchanged
    /// even though the stored global frames would fail the action-time check,
    /// so the stored snapshots must also pass that check (public #3575).
    public static func sameTable<Ref>(_ a: [ElementEntry<Ref>], _ b: [ElementEntry<Ref>]) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy {
            $0.info == $1.info && ElementCheck.changed($0.snapshot, $1.snapshot) == nil
        }
    }
}

/// The client's last few tables, so a command written against a table the
/// brain showed a moment ago still resolves (and is then re-checked).
public struct ElementTableStore<Ref> {
    public var capacity: Int
    public private(set) var order: [String] = []
    var tables: [String: [Int: ElementEntry<Ref>]] = [:]
    var counter = 0

    public init(capacity: Int = 8) { self.capacity = capacity }

    /// Store a numbered table; returns its id.
    public mutating func add(_ entries: [ElementEntry<Ref>]) -> String {
        counter += 1
        let id = "e\(counter)"
        var byN: [Int: ElementEntry<Ref>] = [:]
        for e in entries { if let n = e.info.n { byN[n] = e } }
        tables[id] = byN
        order.append(id)
        while order.count > capacity { tables[order.removeFirst()] = nil }
        return id
    }

    public var latest: String? { order.last }

    public func lookup(table: String, n: Int) -> ElementEntry<Ref>? { tables[table]?[n] }

    public mutating func removeAll() {
        tables.removeAll()
        order.removeAll()
    }
}
