import AVFoundation
import AppKit
import FreefallCore

extension AXNode: ContextNode {}

/// One AX element compared by identity (CFEqual): the container a focus
/// read found, for `FocusGuard`.
public struct AXContainer: Equatable, @unchecked Sendable {
    public let element: AXUIElement
    public init(_ element: AXUIElement) { self.element = element }
    public static func == (a: AXContainer, b: AXContainer) -> Bool { CFEqual(a.element, b.element) }
}

/// An open menu as a focus read saw it: the menu, and each item's name and
/// frame (Quartz global points). The open-menu stale check compares the item
/// under a click's point now with the one there on the line's frame.
public struct MenuSnapshot: Equatable, @unchecked Sendable {
    public struct Item: Equatable, Sendable {
        public var title: String
        public var frame: CGRect
        public init(title: String, frame: CGRect) { self.title = title; self.frame = frame }
    }
    public let menu: AXContainer
    public let items: [Item]
    public init(menu: AXContainer, items: [Item]) { self.menu = menu; self.items = items }

    /// The name of the item whose frame holds `p`, if one does.
    public func title(at p: CGPoint) -> String? { items.first(where: { $0.frame.contains(p) })?.title }
}

/// Answers `ax.query`: the actionable elements of the target app (or, only
/// in a session without a target, the frontmost app) with their frames in
/// screenshot pixels. The brain matches spoken targets ("the search field",
/// "the second result") against these before it pays for a grounding model.
public enum AXSearch {
    /// A table may expose the same text through both rows and columns.
    /// Compare AX identity within this walk only. Equal text in distinct
    /// cells must survive, as must every interactive or sensitive control.
    struct WebTextVisits {
        private var seen = Set<AXUIElement>()

        mutating func include(_ node: AXNode, role: String, browser: Bool) -> Bool {
            !browser || role != "AXStaticText" || seen.insert(node.element).inserted
        }
    }

    /// AXSlider is listed with its value (System Settings' Output volume
    /// slider, case real-046: only its Decrease and Increase buttons were).
    static let roles: Set<String> = AXNode.textRoles.union(AXNode.pressRoles).union([
        "AXStaticText", "AXCell", "AXRow", "AXImage", "AXLink", "AXDisclosureTriangle", "AXSlider",
    ])

    /// The app AX may read. With a target set, only that target: the process
    /// instance the capture is bound to (pid plus start time) when there is
    /// one, else the target by name, bundle id or pid; nil when it is not
    /// running. Never another app then, not even the frontmost one. Only a
    /// session without a target falls back to the frontmost app.
    public static func app(target: String?, bound: ProcessIdentity? = nil) -> NSRunningApplication? {
        if let t = target {
            if let b = bound {
                guard ProcessIdentity.stillBound(b, current: ProcessIdentity.of(b.pid)) else { return nil }
                return NSRunningApplication(processIdentifier: b.pid)
            }
            return ScreenCapturer.targetProcess(t)
        }
        let own = ProcessInfo.processInfo.processIdentifier
        if let f = Apps.frontmost, f.processIdentifier != own { return f }
        return nil
    }

    /// Password fields (NSSecureTextField reports role AXTextField with
    /// subrole AXSecureTextField) are listed by role and frame only, so their
    /// names and values never leave.
    public static func isSecure(role: String, subrole: String) -> Bool {
        ElementContext.isSecure(role: role, subrole: subrole)
    }

    /// The role the brain sees. A search field is a text field with subrole
    /// AXSearchField and is reported as AXSearchField: the safety gate lets
    /// Return there search without asking, and never trusts a field's label
    /// for that ("Email address" is a form field).
    public static func reportedRole(role: String, subrole: String) -> String {
        role == "AXTextField" && subrole == "AXSearchField" ? "AXSearchField" : role
    }

    /// A suggestion of a field's list, listed as such (`suggestion`): static
    /// text right under a list, in an open layer, that takes AXPress. A
    /// Chrome probe of a flight search's "Where from?" dialog: each airport
    /// row is AXStaticText with AXPress, its parent an AXList ("list box")
    /// named after the field, inside the open dialog; the texts inside a row
    /// sit under a group, not the list. No option, row or menu item role,
    /// so the table showed them as plain text and the model never pressed
    /// one. `pressable` is read only for such a candidate.
    static func isSuggestion(role: String, underList: Bool, layer: String?, pressable: () -> Bool) -> Bool {
        role == "AXStaticText" && underList && layer != nil && pressable()
    }

    public static func elements(of a: NSRunningApplication?, mapping: Mapping?, limit: Int = 300, maxNodes: Int = 4000,
                                messagingTimeout: Float? = nil) -> (String?, [AXElementInfo]) {
        let (name, found) = collect(of: a, mapping: mapping, limit: limit, maxNodes: maxNodes,
                                    messagingTimeout: messagingTimeout)
        return (name, found.map(\.1))
    }

    /// Top-level menu bar titles of `a` (e.g. File, Edit, View, Format, Window, Help),
    /// read in one bounded pass over `kAXMenuBarAttribute` without opening any menu.
    public static func menuBarTitles(of a: NSRunningApplication?, limit: Int = 20) -> [String] {
        guard let a else { return [] }
        let root = AXNode.application(pid: a.processIdentifier)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        guard let bar = timed(root.node(kAXMenuBarAttribute)) else { return [] }
        let raw = bar.children.prefix(40).compactMap { item -> String? in
            guard let n = timed(item) else { return nil }
            let title = n.title.isEmpty ? n.label : n.title
            return title.isEmpty ? nil : title
        }
        return cleanMenuBarTitles(raw, limit: limit)
    }

    /// Sanitize and deduplicate raw menu bar item titles: drop the Apple menu
    /// and blanks, collapse whitespace, strip quotes, cap each title at 40 chars
    /// and the list at `limit`. Pure helper for tests.
    static func cleanMenuBarTitles(_ titles: [String], limit: Int = 20) -> [String] {
        var out: [String] = []
        var seen: Set<String> = []
        for raw in titles {
            let clean = raw
                .replacingOccurrences(of: "\"", with: "'")
                .split(whereSeparator: { $0.isWhitespace || $0.isNewline })
                .joined(separator: " ")
            let trimmed = String(clean.prefix(40))
            let key = trimmed.lowercased()
            if trimmed.isEmpty || key == "apple" || seen.contains(key) { continue }
            seen.insert(key)
            out.append(trimmed)
            if out.count >= limit { break }
        }
        return out
    }

    /// Normalize a control name or query for beyond-cap lookup: lowercase,
    /// single spaces, trailing ellipsis removed.
    static func normalizedName(_ raw: String) -> String {
        var s = raw.split(whereSeparator: { $0.isWhitespace || $0.isNewline }).joined(separator: " ").lowercased()
        while s.hasSuffix("…") { s.removeLast() }
        while s.hasSuffix("...") { s.removeLast(3) }
        return s.trimmingCharacters(in: .whitespaces)
    }

    /// Whether a control's accessible names match a `press "Name"` query:
    /// exact match or leading whole-word match (matching `named_press.py`).
    static func matchesNamedQuery(_ query: String, title: String, label: String, placeholder: String,
                                  help: String, id: String) -> Bool {
        let want = normalizedName(query)
        guard !want.isEmpty else { return false }
        let names = [title, label, placeholder, help, id].map(normalizedName).filter { !$0.isEmpty }
        guard let first = names.first else { return false }
        if first == want { return true }
        if first.hasPrefix(want + " ") { return true }
        return false
    }

    /// Construct an `AXElementInfo` for a matched overflow control, preserving
    /// disabled state (`enabled == false`) and nearest named ancestor metadata
    /// for safety gating and refusal diagnostics. Pure helper for tests.
    static func namedElementInfo(
        role: String, title: String, label: String, placeholder: String, id: String, value: String,
        rect r: (x: Int, y: Int, w: Int, h: Int), enabled: Bool, help: String, ancestor: String,
        dialog: String, layer: String?, suggestion: Bool
    ) -> AXElementInfo {
        AXElementInfo(
            role: role, title: title.nilIfEmpty, label: label.nilIfEmpty,
            placeholder: placeholder.nilIfEmpty, id: id.nilIfEmpty, value: value.nilIfEmpty,
            x: r.x, y: r.y, w: r.w, h: r.h, enabled: enabled ? nil : false,
            help: help.nilIfEmpty, ancestor: ancestor.nilIfEmpty, dialog: dialog.nilIfEmpty,
            layer: layer, suggestion: suggestion ? true : nil
        )
    }

    /// Search up to `maxNodes` across the app's accessibility tree for visible
    /// controls matching `name`, bypassing the 150-row table display cap.
    /// Password fields are never matched by name or descended into.
    static func findNamed(of a: NSRunningApplication?, name query: String, mapping: Mapping?,
                          limit: Int = 24, maxNodes: Int = 4000, menuOpener: AXNode? = nil)
        -> (String?, [(AXNode, AXElementInfo)])
    {
        guard let a, let m = mapping, !normalizedName(query).isEmpty else { return (nil, []) }
        let root = AXNode.application(pid: a.processIdentifier)
        var out: [(AXNode, AXElementInfo)] = []
        let windows = root.allWindows
        let opener = menuOpener.flatMap { $0.pid == a.processIdentifier ? $0 : nil }
        let transient = transientRoots(root, windows: windows, menuOpener: opener)
        var stack: [(AXNode, String, String, String?, Bool, Bool)] = windows.map { ($0, "", "", nil, false, false) }
        stack += transient.reversed().map { ($0.node, "", ElementContext.inheritedDialogText($0.node), $0.layer, true, false) }
        var seen = 0
        while let (n, ancestor, dialog, inherited, isRoot, underList) = stack.popLast(), seen < maxNodes, out.count < limit {
            seen += 1
            if !isRoot, transient.contains(where: { CFEqual($0.node.element, n.element) }) { continue }
            let read = NodeRead(n, listed: { roles.contains($0) }, walk: { !AXNode.textRoles.contains($0) })
            let role = read.role, subrole = read.subrole
            if read.isSecure { continue }
            let layer = ElementContext.layer(role: role, subrole: subrole) ?? inherited
            let title = read.title, label = read.label
            if roles.contains(role), let f = read.frame, f.width > 1, f.height > 1, let r = shotRect(f, m) {
                let id = read.identifier
                let placeholder = read.placeholder
                let help = String(read.help.prefix(ElementContext.nameLimit))
                let value = String((read.value ?? "").prefix(120))
                if matchesNamedQuery(query, title: title, label: label, placeholder: placeholder, help: help, id: id) {
                    let readOnly = role == "AXTextArea"
                        && Executor.readOnlyTextArea(role: role, valueSettable: n.isSettable(kAXValueAttribute),
                                                     editableAncestor: n.attr("AXEditableAncestor") != nil)
                    let shown = readOnly ? "AXStaticText" : reportedRole(role: role, subrole: subrole)
                    let isSug = Self.isSuggestion(role: role, underList: underList, layer: layer,
                                                  pressable: { n.actions.contains(kAXPressAction) })
                    out.append((n, Self.namedElementInfo(
                        role: shown, title: title, label: label, placeholder: placeholder, id: id, value: value,
                        rect: r, enabled: n.enabled, help: help, ancestor: ancestor, dialog: dialog,
                        layer: layer, suggestion: isSug
                    )))
                }
            }
            if !AXNode.textRoles.contains(role) {
                let own = title.isEmpty ? label : title
                let childAncestor = ElementContext.ancestor(role: role, ownName: own, inherited: ancestor)
                let childDialog = ElementContext.isDialog(role: role, subrole: subrole, title: own) ? dialogText(n, title: own) : dialog
                stack.append(contentsOf: read.children.reversed().map { ($0, childAncestor, childDialog, layer, false, role == "AXList") })
            }
        }
        return (a.localizedName, out)
    }

    /// The walk behind `elements` and the element table (`ElementReader`):
    /// each listed element with its AX handle.
    /// `menuOpener`: the page's menu button whose press just opened its menu
    /// (Executor.openMenuOpener); the menu found near it is walked first.
    static func collect(of a: NSRunningApplication?, mapping: Mapping?, limit: Int, maxNodes: Int,
                        menuOpener: AXNode? = nil, messagingTimeout: Float? = nil) -> (String?, [(AXNode, AXElementInfo)]) {
        guard let a, let m = mapping else { return (nil, []) }
        let root = AXNode.application(pid: a.processIdentifier)
        if let messagingTimeout { AXUIElementSetMessagingTimeout(root.element, messagingTimeout) }
        var out: [(AXNode, AXElementInfo)] = []
        let browser = Executor.addressBarBrowsers.contains(a.bundleIdentifier ?? "")
        var visits = WebTextVisits()
        let windows = root.allWindows
        // Open menus, popovers, sheets and dialogs are walked first, so the
        // node and element caps never cut them for controls behind them.
        // Only this app's tree: the same root, the same secure-field rule.
        let opener = menuOpener.flatMap { $0.pid == a.processIdentifier ? $0 : nil }
        let transient = transientRoots(root, windows: windows, menuOpener: opener, messagingTimeout: messagingTimeout)
        // Each node with the nearest named ancestor and the dialog text it
        // inherits (ElementContext), for the brain's safety gate, and the
        // open container it sits in (`layer`).
        // The fifth field is true only for an open container's own entry, the
        // sixth for a child of a list (`isSuggestion`).
        var stack: [(AXNode, String, String, String?, Bool, Bool)] = windows.map { ($0, "", "", nil, false, false) }
        // An open container starts with the dialog text of the dialog it sits
        // in (a popover in a "Delete account?" dialog window), as it would
        // have had walked from its window: the gate reads it.
        stack += transient.reversed().map { ($0.node, "", ElementContext.inheritedDialogText($0.node), $0.layer, true, false) }
        var seen = 0
        while let (n, ancestor, dialog, inherited, isRoot, underList) = stack.popLast(), seen < maxNodes, out.count < limit {
            seen += 1
            // An open container is walked once, from its own entry: not again
            // from its window, nor from a dialog window it sits in (a popover
            // or sheet inside a dialog).
            if !isRoot, transient.contains(where: { CFEqual($0.node.element, n.element) }) { continue }
            if let messagingTimeout { AXUIElementSetMessagingTimeout(n.element, messagingTimeout) }
            // Two batched reads per node (NodeRead), not one per attribute.
            let read = NodeRead(n, listed: { roles.contains($0) }, walk: { !AXNode.textRoles.contains($0) })
            let role = read.role, subrole = read.subrole
            if read.isSecure {
                // Listed by role and frame only (never a name or value), so
                // the brain's gate can tell a click or typing lands in a
                // password field; nothing under it is walked.
                if let f = read.frame, f.width > 1, f.height > 1, let r = shotRect(f, m) {
                    out.append((n, AXElementInfo(role: "AXSecureTextField", x: r.x, y: r.y, w: r.w, h: r.h)))
                }
                continue
            }
            let layer = ElementContext.layer(role: role, subrole: subrole) ?? inherited
            let title = read.title, label = read.label
            // Mail's compose body (an editable web area named "message body"
            // in a window that holds the To or Subject field) is listed as a
            // text area, so a line can name it (MailComposeBody).
            let mailBody = role == "AXWebArea"
                && MailComposeBody.listsAsTextArea(
                    name: MailComposeBody.name(title: title, label: label), bundle: a.bundleIdentifier,
                    editable: { MailBodyFocus.isComposeBody(role: role, valueSettable: n.isSettable(kAXValueAttribute),
                                                            editableAncestor: n.attr("AXEditableAncestor") != nil) },
                    composeWindow: {
                        n.node(kAXWindowAttribute).map {
                            MailComposeBody.holdsComposeFields($0, id: { $0.identifier }, children: { $0.children })
                        } ?? false
                    })
            if roles.contains(role) || mailBody, let f = read.frame, f.width > 1, f.height > 1, let r = shotRect(f, m) {
                let id = read.identifier
                let placeholder = read.placeholder
                let help = String(read.help.prefix(ElementContext.nameLimit))
                let value = String((read.value ?? "").prefix(120))
                let named = !(title.isEmpty && label.isEmpty && id.isEmpty && placeholder.isEmpty && value.isEmpty)
                // A text area that cannot be edited (Mail's viewer header,
                // "message.header.content", taken for a new message's body in
                // case mail-005) is listed as static text: readable, never
                // offered as a field to type into.
                let readOnly = role == "AXTextArea"
                    && Executor.readOnlyTextArea(role: role, valueSettable: n.isSettable(kAXValueAttribute),
                                                 editableAncestor: n.attr("AXEditableAncestor") != nil)
                if visits.include(n, role: role, browser: browser),
                   named || ElementContext.listsUnnamed(pressable: AXNode.pressRoles.contains(role), help: help, ancestor: ancestor,
                                                        textInput: AXNode.textRoles.contains(role) && !readOnly) {
                    let unnamed = title.isEmpty && label.isEmpty && placeholder.isEmpty && help.isEmpty && id.isEmpty
                    let shown = mailBody ? "AXTextArea" : readOnly ? "AXStaticText" : reportedRole(role: role, subrole: subrole)
                    out.append((n, AXElementInfo(role: shown, title: title.nilIfEmpty, label: label.nilIfEmpty, placeholder: placeholder.nilIfEmpty,
                                                 id: id.nilIfEmpty, value: value.nilIfEmpty,
                                                 x: r.x, y: r.y, w: r.w, h: r.h,
                                                 help: help.nilIfEmpty, ancestor: unnamed ? ancestor.nilIfEmpty : nil,
                                                 dialog: dialog.nilIfEmpty, layer: layer,
                                                 suggestion: Self.isSuggestion(role: role, underList: underList, layer: layer,
                                                                               pressable: { n.actions.contains(kAXPressAction) }) ? true : nil)))
                }
            }
            // Text fields and buttons rarely hold more actionable children.
            if !AXNode.textRoles.contains(role) {
                let own = title.isEmpty ? label : title
                let childAncestor = ElementContext.ancestor(role: role, ownName: own, inherited: ancestor)
                let childDialog = ElementContext.isDialog(role: role, subrole: subrole, title: own) ? dialogText(n, title: own) : dialog
                stack.append(contentsOf: read.children.reversed().map { ($0, childAncestor, childDialog, layer, false, role == "AXList") })
            }
        }
        return (a.localizedName, out)
    }

    /// An AX frame (global points) in screenshot pixels, clipped to the
    /// display; nil when its top-left is off the frame.
    static func shotRect(_ f: CGRect, _ m: Mapping) -> (x: Int, y: Int, w: Int, h: Int)? {
        guard let p0 = m.toShot(f.minX, f.minY),
              let p1 = m.toShot(min(f.maxX, m.display.x + m.display.widthPt - 0.5), min(f.maxY, m.display.y + m.display.heightPt - 0.5))
        else { return nil }
        return (p0.x, p0.y, max(1, p1.x - p0.x), max(1, p1.y - p0.y))
    }

    /// The app's open menus, popovers, sheets and dialogs, found cheaply
    /// (a few attribute reads, no tree walk): dialog windows, sheets and
    /// popovers directly in a window, menus and popovers hanging off the
    /// app (context and pop-up menus), the open menu of the menu bar, and
    /// the container the focused element sits in. Closed menus have no
    /// frame and are left out. Never another app: everything comes from `root`.
    static func transientRoots(_ root: AXNode, windows: [AXNode], menuOpener: AXNode? = nil,
                               messagingTimeout: Float? = nil) -> [(node: AXNode, layer: String)] {
        var out: [(node: AXNode, layer: String)] = []
        func bound(_ n: AXNode) -> AXNode {
            if let messagingTimeout { AXUIElementSetMessagingTimeout(n.element, messagingTimeout) }
            return n
        }
        func add(_ raw: AXNode) {
            let n = bound(raw)
            guard let layer = ElementContext.layer(role: n.role, subrole: n.subrole) else { return }
            guard let f = n.frame, f.width > 1, f.height > 1 else { return }
            if out.contains(where: { CFEqual($0.node.element, n.element) }) { return }
            out.append((n, layer))
        }
        root.children.forEach(add)  // context and pop-up menus
        for rawWindow in windows {
            let w = bound(rawWindow)
            add(w)  // a dialog or alert window
            w.children.forEach(add)  // its sheet or popover
        }
        // An open menu bar menu hangs off its selected item.
        if let bar = root.node(kAXMenuBarAttribute).map(bound) {
            for rawItem in bar.children {
                let item = bound(rawItem)
                if (item.attr(kAXSelectedAttribute) as? Bool) == true { item.children.forEach(add) }
            }
        }
        // Focus sits in what just opened (a menu item, a popover's field).
        var p = (AXFocusReader.focusedNode(pid: root.pid, timeout: messagingTimeout ?? 0.1) ?? root.focused).map(bound)
        for _ in 0..<16 {
            guard let n = p else { break }
            let role = n.role
            if ElementContext.layer(role: role, subrole: n.subrole) != nil {
                add(n)
                break
            }
            if role == "AXApplication" || role == "AXWindow" { break }
            p = n.parent.map(bound)
        }
        // A menu a web page draws itself sits deep in the page, not off the
        // app or a window, and focus can move into it late (a YouTube
        // player's settings menu: about 2 s after the press). In a live run
        // no table listed its items in any of the four turns it was open,
        // only the button that opened it, and the planner pressed that
        // button again each time, closing the menu. Found near its opener
        // and walked first, it is listed whatever the page's size or focus.
        if let opener = menuOpener {
            AXUIElementSetMessagingTimeout(opener.element, 0.2)
            let children = { (n: AXNode) -> [AXNode] in
                AXUIElementSetMessagingTimeout(n.element, 0.2)  // a page that hangs answers late
                return n.children
            }
            if let menu = menuNear(opener, parent: { $0.parent }, children: children, role: { $0.role },
                                   framed: { n in n.frame.map { $0.width > 1 && $0.height > 1 } ?? false }) {
                add(menu)
            }
        }
        return out
    }

    /// How far up from a page's menu button `menuNear` looks (YouTube: the
    /// button, its control bar, then the player that holds the menu), and how
    /// many nodes it reads at most.
    static let menuNearUp = 3
    static let menuNearNodes = 400

    /// The open menu (an AXMenu with a frame) nearest a page's menu button:
    /// searched breadth first under the button's parents, nearest first, up
    /// to `up` levels and never past the web area or the window, reading at
    /// most `maxNodes` nodes. Nil when none is open.
    static func menuNear<N>(_ opener: N, parent: (N) -> N?, children: (N) -> [N], role: (N) -> String,
                            framed: (N) -> Bool, up: Int = menuNearUp, maxNodes: Int = menuNearNodes) -> N? {
        var read = 0
        var level: N? = parent(opener)
        for _ in 0..<up {
            guard let top = level else { return nil }
            let r = role(top)
            if r == "AXWebArea" || r == "AXWindow" || r == "AXApplication" { return nil }
            var queue = children(top)
            var i = 0
            while i < queue.count, read < maxNodes {
                let n = queue[i]
                i += 1
                read += 1
                if role(n) == "AXMenu" {
                    if framed(n) { return n }
                    continue  // a closed menu: nothing open under it
                }
                queue += children(n)
            }
            if read >= maxNodes { return nil }
            level = parent(top)
        }
        return nil
    }

    /// A dialog's title and the text in it (static texts, a bounded walk,
    /// never under a password field), for the gate: "Delete “Report 12”?
    /// This cannot be undone."
    static func dialogText(_ d: AXNode, title: String, maxNodes: Int = 80) -> String {
        ElementContext.dialogText(of: d, title: title, maxNodes: maxNodes)
    }

    /// The focused element of the app AX may read (`app(target:bound:)`):
    /// its role, name (title, description, placeholder, help, else its
    /// nearest named ancestor), the dialog around it, and whether it is the
    /// app's own chrome (`chrome`, see `chromeWalk`). Never a value.
    /// Call it off the main thread: an app that hangs answers late.
    public static func focus(of a: NSRunningApplication?) -> (role: String, title: String, context: String, chrome: Bool?)? {
        focus(of: a, watcher: nil, settleBudget: 0)
    }

    /// `focus(of:)`, optionally waiting up to `settleBudget` seconds via
    /// `watcher` when focus is transiently `nil` right after an action or
    /// app activation. Fails closed (`nil`) if focus remains absent.
    public static func focus(
        of a: NSRunningApplication?,
        watcher: AXUIWatcher?,
        settleBudget: TimeInterval
    ) -> (role: String, title: String, context: String, chrome: Bool?)? {
        guard let a else { return nil }
        let root = AXNode.application(pid: a.processIdentifier)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        let f: AXNode?
        if let direct = keyboardFocus(root) {
            f = direct
        } else if settleBudget > 0,
                  let recovered = AXFocusReader.focusedNodeWithSettle(
                      pid: a.processIdentifier, watcher: watcher, budget: settleBudget, timeout: 0.1) {
            f = keyboardTarget(root, preloadedFocus: recovered)?.focus ?? recovered
        } else {
            f = nil
        }
        guard let f else { return nil }
        let role = isSecure(role: f.role, subrole: f.subrole) ? "AXSecureTextField" : reportedRole(role: f.role, subrole: f.subrole)
        var title = ElementContext.name(title: f.title, label: f.label, placeholder: f.string("AXPlaceholderValue") ?? "",
                                        help: f.string(kAXHelpAttribute) ?? "")
        var context = ""
        var p = f.parent
        var depth = 0
        var ancestors: [String] = []
        var chromeKnown = f.role == "AXWebArea"
        while let n = p, depth < chromeWalkLimit, n.role != "AXApplication" {
            depth += 1
            ancestors.append(n.role)
            if depth <= 12 {  // the name and dialog walk, as before
                let own = n.title.isEmpty ? n.label : n.title
                if title.isEmpty, n.role != "AXWindow", !own.isEmpty { title = String(own.prefix(ElementContext.nameLimit)) }
                if context.isEmpty, ElementContext.isDialog(role: n.role, subrole: n.subrole, title: own) {
                    context = dialogText(n, title: own)
                }
            }
            // Stop once the name, the dialog and the chrome answer (known at a
            // web area or the window) are all in; the dialog search still runs
            // past a web area (a web view in a sheet).
            if n.role == "AXWindow" || n.role == "AXWebArea" { chromeKnown = true }
            if !title.isEmpty && !context.isEmpty && chromeKnown { break }
            if depth >= 12 && chromeKnown { break }
            p = n.parent
        }
        return (role, title, context, chromeWalk(focusRole: f.role, ancestors: ancestors))
    }

    /// How far `focus(of:)` walks up for the chrome answer: page content can
    /// sit deep in a web area, so further than the 12 steps the name walk takes.
    static let chromeWalkLimit = 40

    /// Whether the focused element is the app's own chrome, from its role and
    /// its ancestors' roles, nearest first, as `focus(of:)` walked them: true
    /// when the walk reached the window with no AXWebArea on the way (a page
    /// cannot put a field outside its web area, so a browser's address bar
    /// read this way is the browser's own); false when it met an AXWebArea
    /// (or the element is one); nil when it stopped before the window.
    static func chromeWalk(focusRole: String, ancestors: [String]) -> Bool? {
        if focusRole == "AXWebArea" { return false }
        for r in ancestors {
            if r == "AXWebArea" { return false }
            if r == "AXWindow" { return true }
        }
        return nil
    }

    /// The containers an element table's entries sit in, found as focus
    /// reads find theirs (`container(of:)`): one walk for each of the first
    /// `perLayer` entries of each layer (the window's own rows, an open menu,
    /// popover, sheet or dialog), `cap` walks at most, so a 150-row table
    /// costs a handful. A container no walked entry is in is left out; the
    /// check this feeds then falls back to the frame-time rule. Off the main
    /// thread, with the table read.
    public static func tableContainers(_ entries: [ElementEntry<AXNode>], perLayer: Int = 3, cap: Int = 12) -> [AXContainer] {
        var walked: [String: Int] = [:]
        var out: [AXContainer] = []
        var walks = 0
        for e in entries where walks < cap {
            let layer = e.info.layer ?? ""
            guard walked[layer, default: 0] < perLayer else { continue }
            walked[layer, default: 0] += 1
            walks += 1
            if let c = container(of: e.ref).map({ AXContainer($0.element) }), !out.contains(c) { out.append(c) }
        }
        return out
    }

    /// The sheet, dialog, menu, popover or window around the focused element
    /// of the app AX may read (`FocusGuard`): what Return or Space would land
    /// in. Off the main thread, like `focus(of:)`.
    public static func focusContainer(of a: NSRunningApplication?) -> AXContainer? {
        guard let a else { return nil }
        let root = AXNode.application(pid: a.processIdentifier)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        guard let f = timed(keyboardFocus(root)) else { return nil }
        return container(of: f).map { AXContainer($0.element) }
    }

    /// While keys go to the open menu of the app's focused pop-up button:
    /// the button's own container (its window or sheet), for
    /// `FocusGuard.allows(opener:)`. nil otherwise, and for an app-level
    /// menu (a context menu), which no read of the window could have shown.
    public static func focusOpener(of a: NSRunningApplication?) -> AXContainer? {
        guard let a else { return nil }
        let root = AXNode.application(pid: a.processIdentifier)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        guard let button = keyboardTarget(root)?.opener.flatMap({ timed($0) }) else { return nil }
        return container(of: button).map { AXContainer($0.element) }
    }

    /// What keys go to in the app: the highlighted item of an open menu when
    /// one is open (a pop-up button's list, a context menu), else the app's
    /// focused element. While a menu is open the keyboard moves its
    /// highlight and Return picks it, but the app still names the pop-up
    /// button as focused (real-119: after press down the report said
    /// AXPopUpButton "Theme", so the gate could not tell an open list from a
    /// closed button, where Return presses the window's default button).
    static func keyboardFocus(_ root: AXNode) -> AXNode? {
        keyboardTarget(root)?.focus
    }

    /// `keyboardFocus`, and the pop-up button whose open menu holds it
    /// (nil for the app's focused element and for an app-level menu).
    static func keyboardTarget(_ root: AXNode, preloadedFocus: AXNode? = nil) -> (focus: AXNode, opener: AXNode?)? {
        let focused = preloadedFocus ?? AXFocusReader.focusedNode(pid: root.pid)
        let (menus, opener) = openMenus(root, focused: focused)
        let pick = menuSelection(Array(menus.prefix(4)), items: { Array($0.children.prefix(200)) }, role: { $0.role },
                                 selected: { ($0.attr(kAXSelectedAttribute) as? Bool) == true })
        if let pick { return (pick, opener) }
        return focused.map { ($0, nil) }
    }

    /// The app's open menus: those that hang off the app (a context menu),
    /// else the open menu of its focused pop-up button, with that button.
    static func openMenus(_ root: AXNode, focused: AXNode?) -> (menus: [AXNode], opener: AXNode?) {
        let menus = root.children.filter { $0.role == "AXMenu" }
        guard menus.isEmpty, let f = focused, Self.opensMenu.contains(f.role) else { return (menus, nil) }
        var own = f.children.filter { $0.role == "AXMenu" }
        if own.isEmpty, let m = menuOver(f) { own = [m] }
        return (own, f)
    }

    /// The app's open menu and each item's title and frame (global points),
    /// read with the focus: what a click at a point on a frame would have
    /// pressed. nil when no menu is open. At most `maxItems` items.
    public static func menuSnapshot(of a: NSRunningApplication?, maxItems: Int = 40) -> MenuSnapshot? {
        guard let a else { return nil }
        let root = AXNode.application(pid: a.processIdentifier)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        guard let menu = openMenus(root, focused: AXFocusReader.focusedNode(pid: root.pid)).menus.first.flatMap({ timed($0) }) else { return nil }
        let items: [MenuSnapshot.Item] = menu.children.prefix(maxItems).compactMap { c in
            guard let n = timed(c), n.role == "AXMenuItem", let f = n.frame else { return nil }
            return MenuSnapshot.Item(title: menuItemTitle(n), frame: f)
        }
        return MenuSnapshot(menu: AXContainer(menu.element), items: items)
    }

    /// The open menu that takes the keys of the app at a pid while its
    /// focused element is outside that menu: a context menu, or the open menu
    /// of the menu bar (the Apple menu included). An open menu runs its own
    /// tracking: typed text goes to its type-select and Return picks its
    /// highlighted item, while the app still names the field behind it as
    /// focused. nil when no menu is open, when the focus is inside the open
    /// menu (a menu's own search field), and for the open list of the focused
    /// pop-up button, whose keys are meant for it. Each read answers within
    /// 0.1 s; a menu without a frame is closed.
    public static func menuTakingKeys(pid: pid_t) -> AXNode? {
        let root = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        let focused = AXFocusReader.focusedNode(pid: pid)
        let (menus, opener) = openMenus(root, focused: focused)
        if opener != nil, !menus.isEmpty { return nil }
        func shown(_ n: AXNode) -> Bool { n.frame.map { $0.width > 1 && $0.height > 1 } ?? false }
        var open = menus.compactMap { timed($0) }.filter(shown)
        if let bar = timed(root.node(kAXMenuBarAttribute)) {
            for item in bar.children.prefix(40) where (timed(item)?.attr(kAXSelectedAttribute) as? Bool) == true {
                open += item.children.compactMap { timed($0) }.filter { $0.role == "AXMenu" && shown($0) }
            }
        }
        var chain: [AXNode] = []
        var p = focused
        while let n = p, chain.count < 16 {
            chain.append(n)
            if n.role == "AXApplication" { break }
            p = timed(n.parent)
        }
        return menuHoldingKeys(open, focusChain: chain, same: { CFEqual($0.element, $1.element) })
    }

    /// The first open menu, unless the focus or one of its ancestors
    /// (`focusChain`, the focused element first) is one of the open menus.
    static func menuHoldingKeys<N>(_ open: [N], focusChain: [N], same: (N, N) -> Bool) -> N? {
        guard let first = open.first else { return nil }
        if focusChain.contains(where: { f in open.contains { same($0, f) } }) { return nil }
        return first
    }

    /// A menu item's name as the stale check compares it: its title, else
    /// its description.
    static func menuItemTitle(_ n: AXNode) -> String { n.title.isEmpty ? n.label : n.title }

    /// Elements whose own menu opens under them.
    static let opensMenu: Set<String> = ["AXPopUpButton", "AXMenuButton", "AXComboBox"]

    /// The open menu of a pop-up button that AX lists under neither the app
    /// nor the button (Safari's `<select>` on a test Mac: the app's children
    /// stay [AXWindow, AXMenuBar] while it is open). A pop-up menu opens
    /// with its current item over the button, a pull-down list just below
    /// it, so a system-wide hit test there finds the menu while it is open
    /// and nothing of it when it is closed. Only the button's own app counts.
    static func menuOver(_ button: AXNode) -> AXNode? {
        guard let r = button.frame else { return nil }
        // The button's app answers its own hit test: Freefall's overlay,
        // while it takes mouse events (the pointer over a pill), would make
        // a system-wide one fail anywhere on the screen.
        let pid = button.pid
        let app = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(app.element, 0.1)
        return menuAt(menuProbePoints(r), hit: { p in app.element(at: p).flatMap { $0.pid == pid ? timed($0) : nil } },
                      parent: { timed($0.parent) }, role: { $0.role })
    }

    /// Where `menuOver` looks: the button's centre, then 8 points below it.
    static func menuProbePoints(_ r: CGRect) -> [CGPoint] {
        guard r.width > 0, r.height > 0 else { return [] }
        return [CGPoint(x: r.midX, y: r.midY), CGPoint(x: r.midX, y: r.maxY + 8)]
    }

    /// The first AXMenu that is the hit at one of `points` or up to three
    /// levels above it (an item's title or image is the hit).
    static func menuAt<N>(_ points: [CGPoint], hit: (CGPoint) -> N?, parent: (N) -> N?, role: (N) -> String) -> N? {
        for p in points {
            var n = hit(p)
            var depth = 0
            while let x = n, depth < 4 {
                if role(x) == "AXMenu" { return x }
                n = parent(x)
                depth += 1
            }
        }
        return nil
    }

    /// The highlighted item of the first open menu that has one: an
    /// AXMenuItem marked selected. Nil when no menu is open or none is
    /// highlighted yet (the report then names the app's focused element).
    static func menuSelection<N>(_ menus: [N], items: (N) -> [N], role: (N) -> String, selected: (N) -> Bool) -> N? {
        for m in menus {
            if let item = items(m).first(where: { role($0) == "AXMenuItem" && selected($0) }) { return item }
        }
        return nil
    }

    /// Each AX read here answers within 0.1 s: these run on the input queue,
    /// and an app that hangs must not hold it (and Stop) for seconds.
    static func timed(_ n: AXNode?) -> AXNode? {
        if let n { AXUIElementSetMessagingTimeout(n.element, 0.1) }
        return n
    }

    /// The nearest sheet, dialog, menu, popover or window that is or holds
    /// `n` (`FocusGuard.container`), without the window fallback.
    static func walkContainer(of n: AXNode) -> AXNode? {
        FocusGuard<AXContainer>.container(of: n, parent: { timed($0.parent) }, role: { $0.role }, subrole: { $0.subrole })
    }

    /// `walkContainer`, else the element's window (a web field can sit
    /// deeper than the walk goes).
    static func container(of n: AXNode) -> AXNode? {
        walkContainer(of: n) ?? timed(n.node(kAXWindowAttribute))
    }

    /// Where key events typed for `field` would land (`FocusGuard.fieldFocus`).
    static func fieldFocus(_ field: AXNode, app: AXNode) -> FocusGuard<AXContainer>.FieldFocus {
        AXUIElementSetMessagingTimeout(app.element, 0.1)
        return FocusGuard<AXContainer>.fieldFocus(
            focused: timed(AXFocusReader.focusedNode(pid: app.pid)), field: field, container: { walkContainer(of: $0) },
            window: { timed($0.node(kAXWindowAttribute)) }, role: { $0.role }, subrole: { $0.subrole },
            same: { CFEqual($0.element, $1.element) })
    }

    /// The window of `field` is a standard window behind the app's focused
    /// one (`FocusGuard.inWindowBehind`); false when either cannot be read.
    static func inWindowBehind(_ field: AXNode, app: AXNode) -> Bool {
        AXUIElementSetMessagingTimeout(app.element, 0.1)
        return FocusGuard<AXContainer>.inWindowBehind(
            fieldWindow: timed(field.node(kAXWindowAttribute)), focusedWindow: timed(app.node(kAXFocusedWindowAttribute)),
            role: { $0.role }, subrole: { $0.subrole }, same: { CFEqual($0.element, $1.element) })
    }

    /// `fieldFocus` before keys go out for `field` after AX focus: a field in
    /// a window behind the focused one counts as .otherWindow, even when the
    /// app names it focused (keys go to the window in front).
    static func keysFocus(_ field: AXNode, app: AXNode) -> FocusGuard<AXContainer>.FieldFocus {
        let f = fieldFocus(field, app: app)
        return f == .inField && inWindowBehind(field, app: app) ? .otherWindow : f
    }

    /// The app's on-screen window rectangles in frame pixels (the same
    /// rectangles the capture mask keeps), so the brain can check that a
    /// frame shows nothing outside them.
    public static func windowRects(of a: NSRunningApplication?, mapping: Mapping?) -> [[Int]] {
        guard let a, let m = mapping else { return [] }
        return CaptureSource.maskRects(windows: ScreenCapturer.windowBounds(pid: a.processIdentifier), mapping: m)
    }

    /// Every visible window that can put something in front of the app
    /// with `pid` (CaptureSource.coverWindows), Quartz global points.
    static func coverBounds(pid: pid_t) -> [(x: Double, y: Double, w: Double, h: Double)] {
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return []
        }
        var bundles: [pid_t: String?] = [:]
        let listed: [CaptureSource.ListedWindow] = info.compactMap { w in
            guard let owner = w[kCGWindowOwnerPID as String] as? pid_t, let layer = w[kCGWindowLayer as String] as? Int,
                  let b = w[kCGWindowBounds as String] as? [String: CGFloat] else { return nil }
            if bundles[owner] == nil { bundles[owner] = .some(NSRunningApplication(processIdentifier: owner)?.bundleIdentifier) }
            let alpha = (w[kCGWindowAlpha as String] as? Double) ?? 1
            return CaptureSource.ListedWindow(pid: owner, layer: layer, alpha: alpha, bundleID: bundles[owner] ?? nil,
                                              bounds: (Double(b["X"] ?? 0), Double(b["Y"] ?? 0), Double(b["Width"] ?? 0), Double(b["Height"] ?? 0)))
        }
        return CaptureSource.coverWindows(listed, pid: pid, own: ProcessInfo.processInfo.processIdentifier)
    }

    /// Rectangles, in frame pixels, of every window that can put something
    /// in front of the app: its windows on every layer, alerts and system
    /// prompts (not the menu bar, the clock, the Dock or notifications).
    public static func coverRects(of a: NSRunningApplication?, mapping: Mapping?) -> [[Int]] {
        guard let a, let m = mapping else { return [] }
        return CaptureSource.maskRects(windows: coverBounds(pid: a.processIdentifier), mapping: m)
    }
}

extension AXSearch {
    /// Roles a click acts on as a whole. A hit test often answers with the
    /// text or image inside one (a link's words, a row's label, a button's
    /// icon), and the click reaches the control around it.
    static let clickTargets: Set<String> = AXNode.textRoles.union(AXNode.pressRoles)
        .union(["AXCell", "AXRow", "AXLink", "AXMenuItem", "AXSecureTextField", "AXDisclosureTriangle"])

    /// What a click at global point `p` lands on in `app`, for the brain's
    /// unnamed-point check (`ax.query` with `point`): the app's own hit test
    /// at the point, or, when what it answers has no name of its own and is
    /// not a control, the nearest control around it (three levels up, its
    /// frame holding the point: a link around its words, a button around its
    /// icon). A named hit is never swapped for its container (an image named
    /// "Delete" inside a row stays the image). Given as a table row lists it
    /// (ElementReader: names, help, the nearest named ancestor of an unnamed
    /// one, the dialog it sits in, its open layer), in pixels of `m`; a
    /// password field by role and frame only. nil when the app answers
    /// nothing there, an element of another process, one whose frame does
    /// not hold the point, or a role a table does not list. A browser
    /// canvas can report the document without naming a control. Every
    /// read waits at most 0.2 s.
    static func hitElement(of app: NSRunningApplication, at p: CGPoint, mapping m: Mapping) -> AXElementInfo? {
        let pid = app.processIdentifier
        let root = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(root.element, 0.2)
        guard var node = root.element(at: p) else { return nil }
        AXUIElementSetMessagingTimeout(node.element, 0.2)
        guard node.pid == pid, let f0 = node.frame, f0.contains(p) else { return nil }
        let hitNamed = !(node.title.isEmpty && node.label.isEmpty && (node.string("AXPlaceholderValue") ?? "").isEmpty
            && (node.string(kAXHelpAttribute) ?? "").isEmpty && node.identifier.isEmpty)
        var inWebArea = false
        if !hitNamed && !clickTargets.contains(node.role) {
            var up = node.parent
            for _ in 0..<3 {
                guard let n = up else { break }
                AXUIElementSetMessagingTimeout(n.element, 0.2)
                let role = n.role
                if role == "AXWindow" || role == "AXApplication" { break }
                if role == "AXWebArea" { inWebArea = true }
                if clickTargets.contains(role), let f = n.frame, f.contains(p) {
                    node = n
                    break
                }
                up = n.parent
            }
        }
        guard let f = node.frame, let r = shotRect(f, m) else { return nil }
        let role = node.role, subrole = node.subrole
        if isSecure(role: role, subrole: subrole) {
            return AXElementInfo(role: "AXSecureTextField", x: r.x, y: r.y, w: r.w, h: r.h)
        }
        // A missing hit can also mean another app covers the point. Only
        // a hit in the focused browser window can identify its canvas.
        if role == "AXWebArea" || (role == "AXGroup" && inWebArea && !hitNamed && !node.isPressable),
           Executor.addressBarBrowsers.contains(app.bundleIdentifier ?? ""),
           let window = node.node(kAXWindowAttribute), let active = root.node(kAXFocusedWindowAttribute),
           CFEqual(window.element, active.element), let url = ElementReader.browserDocument(in: window) {
            var hit = AXElementInfo(role: role, x: r.x, y: r.y, w: r.w, h: r.h)
            hit.page_url = url
            return hit
        }
        guard roles.contains(role) else { return nil }
        let title = node.title, label = node.label, ident = node.identifier
        let placeholder = node.string("AXPlaceholderValue") ?? ""
        let help = String((node.string(kAXHelpAttribute) ?? "").prefix(ElementContext.nameLimit))
        let value = String((node.value ?? "").prefix(120))
        let unnamed = title.isEmpty && label.isEmpty && placeholder.isEmpty && help.isEmpty && ident.isEmpty
        // Up the tree: the nearest named ancestor (not a window) of an unnamed
        // element, and the open menu, popover, sheet or dialog it sits in.
        var ancestor = "", layer = ElementContext.layer(role: role, subrole: subrole)
        var up = node.parent
        for _ in 0..<16 {
            guard let n = up else { break }
            AXUIElementSetMessagingTimeout(n.element, 0.2)
            let nrole = n.role
            if nrole == "AXApplication" { break }
            if layer == nil { layer = ElementContext.layer(role: nrole, subrole: n.subrole) }
            if unnamed && ancestor.isEmpty && nrole != "AXWindow" {
                let own = n.title.isEmpty ? n.label : n.title
                ancestor = String(own.prefix(ElementContext.nameLimit))
            }
            if nrole == "AXWindow" || (layer != nil && (!unnamed || !ancestor.isEmpty)) { break }
            up = n.parent
        }
        let dialog = ElementContext.inheritedDialogText(node)
        return AXElementInfo(role: reportedRole(role: role, subrole: subrole), title: title.nilIfEmpty, label: label.nilIfEmpty,
                             placeholder: placeholder.nilIfEmpty, id: ident.nilIfEmpty, value: value.nilIfEmpty,
                             x: r.x, y: r.y, w: r.w, h: r.h, help: help.nilIfEmpty, ancestor: ancestor.nilIfEmpty,
                             dialog: dialog.nilIfEmpty, layer: layer)
    }
}

extension String {
    var nilIfEmpty: String? { isEmpty ? nil : self }
}

/// Plays the live agent's voice (PCM16 24 kHz mono chunks) as it streams in.
public final class VoicePlayer {
    let engine = AVAudioEngine()
    let node = AVAudioPlayerNode()
    let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24_000, channels: 1, interleaved: false)!
    /// Setup, scheduling and flushing never overlap: a node is attached before
    /// it is connected, and scheduling on it in between crashes.
    private let lock = NSLock()
    public var onLevel: ((Double) -> Void)?

    public init() {}

    public func play(_ pcm: Data) {
        let n = pcm.count / 2
        guard n > 0, let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else { return }
        buf.frameLength = AVAudioFrameCount(n)
        var samples = [Int16](repeating: 0, count: n)
        _ = samples.withUnsafeMutableBytes { pcm.copyBytes(to: $0) }
        let dst = buf.floatChannelData![0]
        for i in 0..<n { dst[i] = Float(Int16(littleEndian: samples[i])) / 32768 }
        onLevel?(AudioLevel.level(samples))
        lock.lock()
        defer { lock.unlock() }
        if node.engine == nil {
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: format)
        }
        // Core Audio can stop the engine after a hardware format change
        // while leaving its nodes attached and connected.
        if !engine.isRunning {
            node.stop()
            do { try engine.start() } catch { return }
        }
        node.scheduleBuffer(buf)
        if !node.isPlaying { node.play() }
    }

    /// Barge-in: drop whatever is still queued.
    public func flush() {
        lock.lock()
        defer { lock.unlock() }
        if node.engine != nil { node.stop() }
    }

    public func stop() {
        lock.lock()
        defer { lock.unlock() }
        if node.engine != nil { node.stop() }
        engine.stop()
    }
}
