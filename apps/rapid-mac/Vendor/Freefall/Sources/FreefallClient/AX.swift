import AppKit
import ApplicationServices
import FreefallCore

/// Thin, fail-soft wrapper over the Accessibility API. Every call returns nil
/// or false instead of throwing, so the executor can fall back to events.
public struct AXNode: CustomStringConvertible {
    public let element: AXUIElement

    public init(_ element: AXUIElement) { self.element = element }

    public static func application(pid: pid_t) -> AXNode { AXNode(AXUIElementCreateApplication(pid)) }
    public static var systemWide: AXNode { AXNode(AXUIElementCreateSystemWide()) }

    public func attr(_ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(element, name as CFString, &value)
        return err == .success ? value : nil
    }

    /// Several attributes in one round trip to the app
    /// (`AXUIElementCopyMultipleAttributeValues`), in the order asked; nil for
    /// one the app has no value for. A batch the app cannot complete (busy or
    /// hung) leaves every value unread at once, instead of waiting out the
    /// messaging timeout once per attribute. Any other failure, or a short
    /// answer, falls back to one read per attribute.
    public func attrs(_ names: [String]) -> [CFTypeRef?] { reads(names).values }

    /// `attrs`, with whether each read failed (`readFailed`): the app gave
    /// an error, so the value is unknown, not absent.
    func reads(_ names: [String]) -> (values: [CFTypeRef?], failed: [Bool]) {
        var out: CFArray?
        let err = AXUIElementCopyMultipleAttributeValues(element, names as CFArray, AXCopyMultipleAttributeOptions(rawValue: 0), &out)
        if let batch = AXNode.batchReads(err: err, values: out as [AnyObject]?, count: names.count) { return batch }
        var values: [CFTypeRef?] = [], failed: [Bool] = []
        for name in names {
            var value: CFTypeRef?
            let e = AXUIElementCopyAttributeValue(element, name as CFString, &value)
            values.append(e == .success ? value : nil)
            failed.append(AXNode.readFailed(e))
        }
        return (values, failed)
    }

    /// The values of a batch read; nil when it has to be read one by one.
    /// In a batch, an attribute the element lacks comes back as an AXValue
    /// holding its error: that is no value.
    static func batchValues(err: AXError, values: [AnyObject]?, count: Int) -> [CFTypeRef?]? {
        batchReads(err: err, values: values, count: count)?.values
    }

    /// `batchValues`, with whether each read failed. A batch the app cannot
    /// complete failed for every attribute.
    static func batchReads(err: AXError, values: [AnyObject]?, count: Int) -> (values: [CFTypeRef?], failed: [Bool])? {
        if err == .cannotComplete { return (Array(repeating: nil, count: count), Array(repeating: true, count: count)) }
        guard err == .success, let values, values.count == count else { return nil }
        var out: [CFTypeRef?] = [], failed: [Bool] = []
        for v in values {
            var e = AXError.success
            if CFGetTypeID(v) == AXValueGetTypeID(), AXValueGetType(v as! AXValue) == .axError {
                AXValueGetValue(v as! AXValue, .axError, &e)
                out.append(nil)
            } else {
                out.append(v is NSNull ? nil : v)
            }
            failed.append(readFailed(e))
        }
        return (out, failed)
    }

    /// The app did not answer for this attribute, which says nothing about
    /// its value. No value and an unsupported attribute are answers.
    static func readFailed(_ e: AXError) -> Bool { e != .success && e != .noValue && e != .attributeUnsupported }

    public func string(_ name: String) -> String? { AXNode.text(attr(name)) }

    static func text(_ v: CFTypeRef?) -> String? {
        if let s = v as? String { return s }
        if let n = v as? NSNumber { return n.stringValue }
        return nil
    }

    /// A frame from AXPosition and AXSize values.
    static func rect(position p: CFTypeRef?, size s: CFTypeRef?) -> CGRect? {
        guard let p, let s, CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID() else { return nil }
        var point = CGPoint.zero
        var size = CGSize.zero
        AXValueGetValue(p as! AXValue, .cgPoint, &point)
        AXValueGetValue(s as! AXValue, .cgSize, &size)
        return CGRect(origin: point, size: size)
    }

    public var role: String { string(kAXRoleAttribute) ?? "" }
    public var subrole: String { string(kAXSubroleAttribute) ?? "" }
    public var title: String { string(kAXTitleAttribute) ?? "" }
    public var identifier: String { string(kAXIdentifierAttribute) ?? "" }
    public var label: String { string(kAXDescriptionAttribute) ?? "" }
    public var value: String? { string(kAXValueAttribute) }
    public var enabled: Bool { (attr(kAXEnabledAttribute) as? Bool) ?? true }
    public var pid: pid_t {
        var p: pid_t = 0
        AXUIElementGetPid(element, &p)
        return p
    }

    public var children: [AXNode] {
        guard let arr = attr(kAXChildrenAttribute) as? [AXUIElement] else { return [] }
        return arr.map(AXNode.init)
    }

    public var parent: AXNode? {
        guard let v = attr(kAXParentAttribute), CFGetTypeID(v) == AXUIElementGetTypeID() else { return nil }
        return AXNode(v as! AXUIElement)
    }

    public var focused: AXNode? {
        guard let v = attr(kAXFocusedUIElementAttribute), CFGetTypeID(v) == AXUIElementGetTypeID() else { return nil }
        return AXNode(v as! AXUIElement)
    }

    public var windows: [AXNode] {
        guard let arr = attr(kAXWindowsAttribute) as? [AXUIElement] else { return [] }
        return arr.map(AXNode.init)
    }

    func node(_ name: String) -> AXNode? {
        guard let v = attr(name), CFGetTypeID(v) == AXUIElementGetTypeID() else { return nil }
        return AXNode(v as! AXUIElement)
    }

    /// Every window we can reach. `AXWindows` can come back empty (for example
    /// while the app's windows sit on another Space), so also try the main and
    /// focused window, the focused element's window, and window children.
    public var allWindows: [AXNode] {
        var out = windows
        let extra = [node(kAXMainWindowAttribute), node(kAXFocusedWindowAttribute), focused?.node(kAXWindowAttribute),
                     focused.flatMap { $0.role == "AXWindow" ? $0 : nil }]
        for case let w? in extra where !out.contains(where: { CFEqual($0.element, w.element) }) { out.append(w) }
        for c in children where c.role == "AXWindow" && !out.contains(where: { CFEqual($0.element, c.element) }) { out.append(c) }
        return out
    }

    /// Frame in Quartz global points (top-left origin).
    public var frame: CGRect? {
        guard let p = attr(kAXPositionAttribute), let s = attr(kAXSizeAttribute) else { return nil }
        return AXNode.rect(position: p, size: s)
    }

    public var actions: [String] {
        var names: CFArray?
        guard AXUIElementCopyActionNames(element, &names) == .success, let arr = names as? [String] else { return [] }
        return arr
    }

    public func isSettable(_ name: String) -> Bool {
        var settable = DarwinBoolean(false)
        return AXUIElementIsAttributeSettable(element, name as CFString, &settable) == .success && settable.boolValue
    }

    @discardableResult
    public func perform(_ action: String) -> Bool {
        AXUIElementPerformAction(element, action as CFString) == .success
    }

    @discardableResult
    public func set(_ name: String, _ value: CFTypeRef) -> Bool {
        AXUIElementSetAttributeValue(element, name as CFString, value) == .success
    }

    /// Hit test. On an application element the app itself answers, so this
    /// works even when other windows cover the point.
    public func element(at point: CGPoint) -> AXNode? {
        var out: AXUIElement?
        guard AXUIElementCopyElementAtPosition(element, Float(point.x), Float(point.y), &out) == .success, let e = out else {
            return nil
        }
        return AXNode(e)
    }

    /// Hit test with a fallback: when the app does not answer the hit test
    /// (seen right after launch), walk its windows for the smallest element
    /// whose frame holds the point.
    public func elementOrDeepest(at p: CGPoint) -> AXNode? {
        // Inactive apps can answer with an element that does not hold the point
        // (often their menu bar); ignore such hits.
        let hit = element(at: p).flatMap { h -> AXNode? in
            guard h.role != "AXApplication" else { return h }
            return (h.frame?.contains(p) ?? false) ? h : nil
        }
        // A hit on a leaf is final; a hit on a container (window, group) is
        // refined by walking down, because some apps answer coarse hit tests
        // when their window is not on the current Space.
        let containers: Set<String> = ["AXApplication", "AXWindow", "AXGroup", "AXScrollArea", "AXSplitGroup", "AXLayoutArea"]
        if let h = hit, !containers.contains(h.role) { return h }
        var best: (AXNode, CGFloat)?
        let roots = hit.map { $0.role == "AXApplication" ? allWindows : [$0] } ?? allWindows
        var stack = roots.filter { $0.frame?.contains(p) ?? false }
        var seen = 0
        while let n = stack.popLast(), seen < 3000 {
            seen += 1
            guard let f = n.frame, f.contains(p) else { continue }
            let area = f.width * f.height
            if best == nil || area <= best!.1 { best = (n, area) }
            stack.append(contentsOf: n.children)
        }
        return best?.0
    }

    /// Depth-first search, bounded so a huge tree cannot stall the executor.
    public func first(maxNodes: Int = 4000, where match: (AXNode) -> Bool) -> AXNode? {
        var stack = [self]
        var seen = 0
        while let n = stack.popLast(), seen < maxNodes {
            seen += 1
            if match(n) { return n }
            stack.append(contentsOf: n.children.reversed())
        }
        return nil
    }

    public static let textRoles: Set<String> = ["AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"]
    public static let pressRoles: Set<String> = [
        "AXButton", "AXCheckBox", "AXRadioButton", "AXMenuItem", "AXMenuButton", "AXPopUpButton",
        "AXLink", "AXDisclosureTriangle", "AXMenuBarItem", "AXTab",
    ]

    /// Rows and cells are selected, not pressed: outline sidebars (System
    /// Settings) and tables whose rows have no AXPress (public #1297).
    public static let selectRoles: Set<String> = ["AXRow", "AXCell"]

    /// Select this row or cell through Accessibility, never posting input:
    /// `AXSelectedRows` = [row] on the enclosing table or outline, or, only
    /// when that cannot be set, `AXSelected` on the row. Then the table's
    /// `AXSelectedRows` is read back and must be exactly this row: in a
    /// multi-select table `AXSelected` may add the row to what was selected
    /// (found in review). Anything else, or no table whose
    /// selection can be read, returns false and the click goes out as events.
    /// Only this element is selected, never an ancestor of it, so a button
    /// inside a cell is still pressed.
    public func selectByAX() -> Bool {
        guard Self.selectRoles.contains(role) else { return false }
        // A cell is selected through its row.
        let row = role == "AXCell" ? parent.flatMap { $0.role == "AXRow" ? $0 : nil } ?? self : self
        var container = row.parent
        var table: AXNode?
        for _ in 0..<4 {
            guard let c = container else { break }
            if c.attr(kAXSelectedRowsAttribute) is [AXUIElement] {
                table = c
                break
            }
            container = c.parent
        }
        guard let table else { return false }
        return Self.selectOnly(
            setRows: table.isSettable(kAXSelectedRowsAttribute)
                ? { table.set(kAXSelectedRowsAttribute, [row.element] as CFArray) } : nil,
            setSelected: row.isSettable(kAXSelectedAttribute) ? { row.set(kAXSelectedAttribute, kCFBooleanTrue) } : nil,
            selectedIsOnlyTheRow: {
                guard let rows = table.attr(kAXSelectedRowsAttribute) as? [AXUIElement] else { return false }
                return rows.count == 1 && CFEqual(rows[0], row.element)
            })
    }

    /// The order of `selectByAX`, apart from Accessibility for tests: the
    /// table's selected rows first, the row's own flag only when that cannot
    /// be set; either counts only when the selection read back is the row alone.
    static func selectOnly(setRows: (() -> Bool)?, setSelected: (() -> Bool)?, selectedIsOnlyTheRow: () -> Bool) -> Bool {
        if let setRows, setRows() { return selectedIsOnlyTheRow() }
        if let setSelected, setSelected() { return selectedIsOnlyTheRow() }
        return false
    }

    /// Select this item of a list (a Finder icon view) through
    /// Accessibility, never posting input: `AXSelectedChildren` = [item] on
    /// the list, or, only when that cannot be set, `AXSelected` on the item.
    /// Counts only when the list's selected children read back are this
    /// item alone, as `selectByAX` does for rows.
    public func selectInList() -> Bool {
        guard let list = parent, list.role == "AXList" else { return false }
        let item = self
        return Self.selectOnly(
            setRows: list.isSettable(kAXSelectedChildrenAttribute)
                ? { list.set(kAXSelectedChildrenAttribute, [item.element] as CFArray) } : nil,
            setSelected: isSettable(kAXSelectedAttribute) ? { item.set(kAXSelectedAttribute, kCFBooleanTrue) } : nil,
            selectedIsOnlyTheRow: { item.selection(in: list, attribute: kAXSelectedChildrenAttribute) == .alone })
    }

    /// Whether this row or list item is selected, read back from its
    /// table's `AXSelectedRows` (rows) or its list's `AXSelectedChildren`
    /// (list items), else from its own `AXSelected`.
    public enum Selection: Equatable { case alone, withOthers, no }
    public func selectionNow(row: Bool) -> Selection {
        var container = parent
        let name = row ? kAXSelectedRowsAttribute : kAXSelectedChildrenAttribute
        for _ in 0..<(row ? 4 : 1) {
            guard let c = container else { break }
            if c.attr(name) is [AXUIElement] { return selection(in: c, attribute: name) }
            container = c.parent
        }
        return (attr(kAXSelectedAttribute) as? Bool) == true ? .withOthers : .no
    }

    func selection(in container: AXNode, attribute: String) -> Selection {
        guard let picked = container.attr(attribute) as? [AXUIElement],
              picked.contains(where: { CFEqual($0, element) }) else { return .no }
        return picked.count == 1 ? .alone : .withOthers
    }

    public var isText: Bool { Self.textRoles.contains(role) }
    public var isPressable: Bool { Self.pressRoles.contains(role) || actions.contains(kAXPressAction) && role != "AXWindow" }

    /// A password field (NSSecureTextField reports role AXTextField with
    /// subrole AXSecureTextField). Its value is never read back or reported.
    public var isSecure: Bool { AXSearch.isSecure(role: role, subrole: subrole) }

    public var summary: [String: String] {
        var d = ["role": role]
        if !title.isEmpty { d["title"] = title }
        if !identifier.isEmpty { d["id"] = identifier }
        if !label.isEmpty { d["label"] = label }
        if !isSecure, let v = value, !v.isEmpty { d["value"] = String(v.prefix(200)) }
        return d
    }

    public var description: String {
        let name = [title, label, identifier].first(where: { !$0.isEmpty }) ?? ""
        return "\(role)\(name.isEmpty ? "" : " '\(name)'")\(value.map { " value='\($0.prefix(60))'" } ?? "")"
    }
}

/// One node of the element walk, read in at most two batched calls instead
/// of one call per attribute: first its role, subrole and frame; then, only
/// when it is not a password field, the names, help, value and children the
/// walk uses. A password field's name, value or children are never asked for.
/// A text field whose subrole could not be read may be one, so it counts as one.
struct NodeRead {
    var role = "", subrole = "", frame: CGRect?
    var subroleUnread = false
    var title = "", label = "", identifier = "", placeholder = "", help = "", value: String?
    var children: [AXNode] = []

    static let first = [kAXRoleAttribute, kAXSubroleAttribute, kAXPositionAttribute, kAXSizeAttribute]

    /// What the second read asks for: names always (ancestors and dialogs
    /// need them), the rest only for a listed role, children only for a node
    /// the walk goes into.
    static func second(listed: Bool, walk: Bool) -> [String] {
        [kAXTitleAttribute, kAXDescriptionAttribute]
            + (listed ? [kAXIdentifierAttribute, "AXPlaceholderValue", kAXHelpAttribute, kAXValueAttribute] : [])
            + (walk ? [kAXChildrenAttribute] : [])
    }

    var isSecure: Bool {
        AXSearch.isSecure(role: role, subrole: subrole) || subroleUnread && AXNode.textRoles.contains(role)
    }

    init(_ n: AXNode, listed: (String) -> Bool, walk: (String) -> Bool) {
        let first = n.reads(NodeRead.first)
        self.init(first: first.values, failed: first.failed)
        guard !isSecure else { return }
        let l = listed(role), w = walk(role)
        fill(second: n.attrs(NodeRead.second(listed: l, walk: w)), listed: l, walk: w)
    }

    /// `failed`: which of the first reads failed (`AXNode.readFailed`).
    init(first v: [CFTypeRef?], failed: [Bool] = []) {
        role = AXNode.text(v[0]) ?? ""
        subrole = AXNode.text(v[1]) ?? ""
        subroleUnread = failed.count > 1 && failed[1]
        frame = AXNode.rect(position: v[2], size: v[3])
    }

    mutating func fill(second v: [CFTypeRef?], listed: Bool, walk: Bool) {
        title = AXNode.text(v[0]) ?? ""
        label = AXNode.text(v[1]) ?? ""
        var i = 2
        if listed {
            identifier = AXNode.text(v[2]) ?? ""
            placeholder = AXNode.text(v[3]) ?? ""
            help = AXNode.text(v[4]) ?? ""
            value = AXNode.text(v[5])
            i = 6
        }
        if walk, let arr = v[i] as? [AXUIElement] { children = arr.map(AXNode.init) }
    }
}

public enum AXPermission {
    /// Whether the grant may be read now. On macOS 26 even a plain
    /// AXIsProcessTrusted() from an app that never asked puts up the
    /// Accessibility alert, usually behind other windows, and while it is open
    /// macOS drops the next Screen Recording request. The app turns this off
    /// until it has asked (FreefallCore AccessibilityCheck); unread counts as not allowed.
    nonisolated(unsafe) public static var mayCheck: () -> Bool = { true }

    public static var trusted: Bool { mayCheck() && AXIsProcessTrusted() }

    /// Shows the system prompt only when `prompt` is true.
    public static func check(prompt: Bool) -> Bool {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        return AXIsProcessTrustedWithOptions([key: prompt] as CFDictionary)
    }
}

/// Finding running apps by name or bundle id.
public enum Apps {
    public static func find(_ nameOrBundle: String) -> NSRunningApplication? {
        let q = nameOrBundle.lowercased()
        let apps = NSWorkspace.shared.runningApplications
        return apps.first { $0.bundleIdentifier?.lowercased() == q }
            ?? apps.first { $0.localizedName?.lowercased() == q }
            ?? apps.first { $0.executableURL?.lastPathComponent.lowercased() == q }
    }

    public static var frontmost: NSRunningApplication? { NSWorkspace.shared.frontmostApplication }

    /// The app of an open menu bar panel (Control Center or one of its
    /// modules, a menu extra), read from the window list now
    /// (ScreenTableFilter.menuBarPanel), or nil. Freefall's own windows and
    /// the app in front never count.
    /// The tallest menu bar (points): 24 on most displays, 37 beside a
    /// camera notch. A constant, so the read runs off the main thread.
    static let menuBarHeight: CGFloat = 38

    /// Candidate processes of open menu bar panels (Control Center or one of
    /// its modules, a menu extra), front to back and distinct, read from the
    /// window list now (`ScreenTableFilter.menuBarPanels`). Freefall's own
    /// windows and the app in front never count.
    public static func menuBarPanelPIDs() -> [pid_t] {
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] else { return [] }
        var apps: [pid_t: NSRunningApplication?] = [:]
        func app(_ pid: pid_t) -> NSRunningApplication? {
            if let a = apps[pid] { return a }
            let a = NSRunningApplication(processIdentifier: pid)
            apps[pid] = a
            return a
        }
        let windows = info.compactMap { w -> ScreenTableFilter.PanelWindow? in
            guard let layer = w[kCGWindowLayer as String] as? Int, let pid = w[kCGWindowOwnerPID as String] as? pid_t,
                  let b = w[kCGWindowBounds as String] as? [String: CGFloat] else { return nil }
            let rect = CGRect(x: b["X"] ?? 0, y: b["Y"] ?? 0, width: b["Width"] ?? 0, height: b["Height"] ?? 0)
            let alpha = (w[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 1
            let a = app(pid)
            return ScreenTableFilter.PanelWindow(pid: pid, rect: rect, layer: layer, alpha: alpha,
                                                 bundle: a?.bundleIdentifier, accessory: a?.activationPolicy == .accessory)
        }
        return ScreenTableFilter.menuBarPanels(windows, displays: displayBounds(),
                                               menuBarHeight: menuBarHeight,
                                               front: frontmost?.processIdentifier,
                                               own: ProcessInfo.processInfo.processIdentifier)
    }

    public static func menuBarPanelApp() -> NSRunningApplication? {
        menuBarPanelPIDs().first.flatMap { NSRunningApplication(processIdentifier: $0) }
    }

    /// On-screen windows that can cover an element (ScreenTableFilter.covers:
    /// normal windows and those above them, not the Dock, the menu bar,
    /// invisible ones or the pointer itself, ScreenTableFilter.isPointer),
    /// front to back, in global points, without those of `excluding`. A
    /// full-display window of Notification Center covers only its alerts
    /// and banners (ScreenTableFilter.coverParts), and the whole display
    /// while Notification Center is the front app (its panel is open).
    /// Read once per table.
    public static func coveringWindows(excluding: Set<pid_t> = []) -> [ScreenTableFilter.Window] {
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return []
        }
        let displays = displayBounds()
        return info.flatMap { w -> [ScreenTableFilter.Window] in
            let alpha = (w[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 1
            guard let layer = w[kCGWindowLayer as String] as? Int, ScreenTableFilter.covers(layer: layer, alpha: alpha),
                  let pid = w[kCGWindowOwnerPID as String] as? pid_t, !excluding.contains(pid),
                  let b = w[kCGWindowBounds as String] as? [String: CGFloat]
            else { return [] }
            let rect = CGRect(x: b["X"] ?? 0, y: b["Y"] ?? 0, width: b["Width"] ?? 0, height: b["Height"] ?? 0)
            if ScreenTableFilter.isPointer(layer: layer, owner: w[kCGWindowOwnerName as String] as? String, rect: rect) {
                return []
            }
            let win = ScreenTableFilter.Window(pid: pid, rect: rect, layer: layer)
            return ScreenTableFilter.coverParts(win, displays: displays,
                                                bundle: { NSRunningApplication(processIdentifier: pid)?.bundleIdentifier },
                                                drawn: {
                                                    // Its panel open (it is the front app): a click anywhere
                                                    // on that display only closes it.
                                                    guard NSWorkspace.shared.frontmostApplication?.processIdentifier != pid
                                                    else { return nil }
                                                    return overlayTree(pid: pid).flatMap(ScreenTableFilter.drawnFrames)
                                                })
        }
    }

    /// The windows a hit test's front check reads (ScreenTableFilter.frontPID):
    /// those of the menu bar, its status items and the Dock first, which
    /// take a click before any app window under them, then the cover
    /// filter's (`coveringWindows`). The Dock's own window spans the
    /// display, so it counts only where its accessibility list draws (the
    /// tiles and the Trash); when that list cannot be read its whole window
    /// counts, and the hit test names nothing (fails closed).
    public static func hitWindows(excluding: Set<pid_t> = []) -> [ScreenTableFilter.Window] {
        let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
        let bars = info.flatMap { w -> [ScreenTableFilter.Window] in
            guard let layer = w[kCGWindowLayer as String] as? Int, ScreenTableFilter.passThrough.contains(layer),
                  let pid = w[kCGWindowOwnerPID as String] as? pid_t, !excluding.contains(pid),
                  let b = w[kCGWindowBounds as String] as? [String: CGFloat],
                  ((w[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 1) > 0
            else { return [] }
            let win = ScreenTableFilter.Window(pid: pid, rect: CGRect(x: b["X"] ?? 0, y: b["Y"] ?? 0, width: b["Width"] ?? 0,
                                                                      height: b["Height"] ?? 0), layer: layer)
            guard layer == 20 else { return [win] }  // the menu bar and status items: their own frames
            guard let lists = dockLists(pid: pid) else { return [win] }
            return lists.map { ScreenTableFilter.Window(pid: pid, rect: $0.intersection(win.rect), layer: layer) }
                .filter { !$0.rect.isNull && !$0.rect.isEmpty }
        }
        return bars + coveringWindows(excluding: excluding)
    }

    /// The frames of the Dock's lists (its tiles and the Trash), each read
    /// with a 0.2 s timeout; nil when they cannot be read.
    static func dockLists(pid: pid_t) -> [CGRect]? {
        let dock = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(dock.element, 0.2)
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(dock.element, kAXChildrenAttribute as CFString, &value) == .success,
              let kids = value as? [AXUIElement] else { return nil }
        var out: [CGRect] = []
        for k in kids {
            let n = AXNode(k)
            AXUIElementSetMessagingTimeout(k, 0.2)
            guard n.role == "AXList" else { continue }
            guard let f = n.frame else { return nil }
            out.append(f)
        }
        return out.isEmpty ? nil : out
    }

    /// The bounds of every active display, in global points.
    static func displayBounds() -> [CGRect] {
        var count: UInt32 = 0
        guard CGGetActiveDisplayList(0, nil, &count) == .success, count > 0 else { return [] }
        var ids = [CGDirectDisplayID](repeating: 0, count: Int(count))
        guard CGGetActiveDisplayList(count, &ids, &count) == .success else { return [] }
        return ids.prefix(Int(count)).map { CGDisplayBounds($0) }
    }

    /// An overlay agent's accessibility windows (ScreenTableFilter.drawnFrames),
    /// read `depth` levels down, at most `limit` nodes and `seconds` in all,
    /// each element read with a 0.1 s timeout. nil, so the whole window
    /// covers, when the agent's windows cannot be read or the time runs out;
    /// a node past the depth or node limit has its children unread (nil),
    /// which drawnFrames counts as unknown too.
    static func overlayTree(pid: pid_t, depth: Int = 6, limit: Int = 200, seconds: Double = 1) -> [ScreenTableFilter.OverlayNode]? {
        let deadline = Date().addingTimeInterval(seconds)
        let app = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(app.element, 0.1)
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(app.element, kAXWindowsAttribute as CFString, &value) == .success,
              let windows = value as? [AXUIElement] else { return nil }
        var budget = limit
        var late = false
        func read(_ e: AXUIElement, _ level: Int) -> ScreenTableFilter.OverlayNode {
            budget -= 1
            if Date() >= deadline { late = true }
            AXUIElementSetMessagingTimeout(e, 0.1)  // per element: the app's own timeout does not carry over
            let v: [CFTypeRef?] = late ? Array(repeating: nil, count: 6)
                : AXNode(e).attrs([kAXRoleAttribute, kAXSubroleAttribute, kAXTitleAttribute, kAXDescriptionAttribute,
                                   kAXPositionAttribute, kAXSizeAttribute])
            let named = !(AXNode.text(v[2]) ?? "").isEmpty || !(AXNode.text(v[3]) ?? "").isEmpty
            let frame = AXNode.rect(position: v[4], size: v[5])
            var children: [ScreenTableFilter.OverlayNode]?
            // No frame makes the whole read unknown: nothing under it is read.
            if frame != nil && level < depth && budget > 0 && !late {
                var c: CFTypeRef?
                let err = AXUIElementCopyAttributeValue(e, kAXChildrenAttribute as CFString, &c)
                if err == .success, let arr = c as? [AXUIElement] {
                    var kids: [ScreenTableFilter.OverlayNode]? = []
                    for child in arr {
                        guard budget > 0, !late else { kids = nil; break }  // past a limit: unknown
                        kids?.append(read(child, level + 1))
                    }
                    children = kids
                } else if err == .noValue {
                    children = []
                }
            }
            return ScreenTableFilter.OverlayNode(role: AXNode.text(v[0]) ?? "", subrole: AXNode.text(v[1]) ?? "", named: named,
                                                 frame: frame, children: children)
        }
        var out: [ScreenTableFilter.OverlayNode] = []
        for w in windows {
            guard budget > 0, !late else { return nil }
            out.append(read(w, 0))
        }
        return late ? nil : out
    }

    /// The app that owns the on-screen window under a global point.
    public static func pidAt(_ p: CGPoint, excluding: Set<pid_t> = []) -> pid_t? {
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return nil
        }
        for w in info {
            guard let layer = w[kCGWindowLayer as String] as? Int, layer == 0,
                let pid = w[kCGWindowOwnerPID as String] as? pid_t, !excluding.contains(pid),
                let b = w[kCGWindowBounds as String] as? [String: CGFloat]
            else { continue }
            let r = CGRect(x: b["X"] ?? 0, y: b["Y"] ?? 0, width: b["Width"] ?? 0, height: b["Height"] ?? 0)
            if r.contains(p) { return pid }
        }
        return nil
    }
}
