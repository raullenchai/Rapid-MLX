import AppKit
import FreefallCore

/// Reads the target app's element table (`ax.elements`) with the same walk
/// `ax.query` uses (`AXSearch`), and re-reads one element before acting.
///
/// Privacy: only the app the capture is bound to (pid plus start time) is
/// read, never another app; password fields are listed by role and frame
/// only and nothing under them is read; elements whose top-left is not on the frame are skipped.
public enum ElementReader {
    /// Roles the model acts on directly (listed first).
    static let actionable: Set<String> = AXNode.textRoles.union(AXNode.pressRoles).union(["AXCell", "AXRow", "AXSecureTextField"])

    static let snapshotAttributes = [kAXRoleAttribute, kAXPositionAttribute, kAXSizeAttribute, kAXTitleAttribute,
                                     kAXDescriptionAttribute, "AXPlaceholderValue", kAXIdentifierAttribute, kAXEnabledAttribute]

    /// What an element is now, in one batched read (no value: typing into a
    /// field does not make it stale).
    public static func snapshot(_ n: AXNode) -> ElementSnapshot? {
        snapshot(values: n.attrs(snapshotAttributes), pid: n.pid)
    }

    static func snapshot(values v: [CFTypeRef?], pid: pid_t) -> ElementSnapshot? {
        let role = AXNode.text(v[0]) ?? ""
        guard !role.isEmpty, let f = AXNode.rect(position: v[1], size: v[2]) else { return nil }  // gone, or not on screen
        let name = (3...6).map { AXNode.text(v[$0]) ?? "" }.joined(separator: "\u{1F}")
        return ElementSnapshot(role: role, name: name, frame: [Double(f.minX), Double(f.minY), Double(f.width), Double(f.height)],
                               enabled: (v[7] as? Bool) ?? true, pid: pid)
    }

    /// The numbered table for one frame: actionable and enabled first, at most `limit`.
    /// `keep` drops elements before they are numbered (whole-screen tables:
    /// ScreenTableFilter).
    /// `menuOpener`: the page's menu button whose press opened its menu (AXSearch.collect).
    public static func table(of app: NSRunningApplication?, mapping: Mapping?, limit: Int = ElementOrdering.defaultLimit,
                             keep: ((ElementSnapshot, AXElementInfo) -> Bool)? = nil, menuOpener: AXNode? = nil)
        -> (entries: [ElementEntry<AXNode>], truncated: Bool)
    {
        let (_, found) = AXSearch.collect(of: app, mapping: mapping, limit: limit * 3, maxNodes: 4000, menuOpener: menuOpener)
        let entries: [ElementEntry<AXNode>] = found.compactMap { node, info in
            guard let snap = snapshot(node) else { return nil }
            if let keep, !keep(snap, info) { return nil }
            return ElementEntry(info: info, actionable: actionable.contains(info.role), snapshot: snap, ref: node)
        }
        let (listed, cut) = ElementOrdering.numbered(entries, limit: limit)
        var numbered = listed
        if let app, let mapping { documentState(&numbered, app: app, mapping: mapping) }
        return (numbered, cut || found.count >= limit * 3)
    }

    /// Bind metadata to an already listed row in the focused window. It then
    /// participates in sameTable, even if saving changed no text or pixels.
    static func documentState(_ rows: inout [ElementEntry<AXNode>], app: NSRunningApplication, mapping: Mapping) {
        guard let bundle = app.bundleIdentifier, !rows.isEmpty else { return }
        let browser = Executor.addressBarBrowsers.contains(bundle)
        let editors = ["com.microsoft.VSCode", "com.microsoft.VSCodeInsiders", "com.todesktop.230313mzl4w4u92"]
        guard browser || bundle == "com.apple.TextEdit" || bundle == "com.apple.finder" || editors.contains(bundle) else { return }
        let root = AXNode.application(pid: app.processIdentifier)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        guard let window = root.node(kAXFocusedWindowAttribute), window.pid == app.processIdentifier,
              window.subrole == "AXStandardWindow" else { return }
        if bundle == "com.apple.finder" {
            // Dotfiles may stay in the AX tree even when Finder hides them.
            // Read only this preference and bind it to a row in the active window.
            guard let i = rows.firstIndex(where: { row in
                guard row.info.layer == nil, let owner = row.ref.node(kAXWindowAttribute) else { return false }
                return CFEqual(owner.element, window.element)
            }) else { return }
            let value = CFPreferencesCopyAppValue("AppleShowAllFiles" as CFString, bundle as CFString)
            rows[i].info.finder_shows_hidden = finderVisibility(value)
            return
        }
        if bundle == "com.apple.TextEdit" {
            guard let url = window.string(kAXDocumentAttribute).flatMap({ URL(string: $0) }),
                  url.isFileURL, !url.lastPathComponent.isEmpty,
                  let focus = root.focused, let owner = focus.node(kAXWindowAttribute),
                  CFEqual(owner.element, window.element),
                  let i = rows.firstIndex(where: { $0.info.role == "AXTextArea" && CFEqual($0.ref.element, focus.element) })
            else { return }
            rows[i].info.editor_file = url.lastPathComponent
            rows[i].info.editor_dirty = window.attr("AXEdited") as? Bool
            return
        }
        if browser {
            guard let frame = window.frame, let rect = AXSearch.shotRect(frame, mapping) else { return }
            for i in rows.indices where Executor.addressBarRoles.contains(rows[i].info.role) {
                let row = rows[i].info
                guard row.layer == nil, row.value != nil,
                      [row.title, row.label, row.id].compactMap({ $0?.lowercased() }).contains(where: barNames.contains),
                      inChrome(rows[i].ref, window: window) else { continue }
                rows[i].info.page_title = String(window.title.prefix(200))
                rows[i].info.page_url = browserDocument(in: window)
                rows[i].info.page_rect = [rect.x, rect.y, rect.w, rect.h]
                return
            }
            return
        }
        guard let focus = root.focused,
              let i = rows.firstIndex(where: {
                  ["AXTextArea", "AXTextField"].contains($0.info.role) && CFEqual($0.ref.element, focus.element)
              }),
              let parent = focus.node(kAXWindowAttribute), CFEqual(parent.element, window.element),
              let classes = focus.attr("AXDOMClassList") as? [String],
              classes.contains("inputarea") || classes.contains("native-edit-context") else { return }
        // The editor's active tab carries the dirty marker. The window title
        // alone can stay unchanged through both an edit and a save on macOS.
        let title = window.title
        let file = window.string(kAXDocumentAttribute).flatMap { URL(string: $0) }
            .flatMap { $0.isFileURL ? $0.lastPathComponent : nil } ?? title.components(separatedBy: " \u{2014} ")[0]
        guard !file.isEmpty, file.count <= 120, !file.contains("/") else { return }
        rows[i].info.editor_file = file
        let tabs = rows.filter { ["AXTab", "AXRadioButton"].contains($0.info.role) &&
            [$0.info.title, $0.info.label].contains(where: { $0 == file || $0?.hasPrefix(file + ",") == true }) }
        guard tabs.count == 1, let tab = tabs.first, let owner = tab.ref.node(kAXWindowAttribute),
              CFEqual(owner.element, window.element),
              let state = tab.ref.attr("AXDOMClassList") as? [String] else { return }
        rows[i].info.editor_dirty = tabDirty(state)
    }

    static func finderVisibility(_ value: Any?) -> Bool? {
        guard let number = value as? NSNumber, number == 0 || number == 1 else { return nil }
        return number.boolValue
    }

    static func tabDirty(_ classes: [String]) -> Bool? {
        guard classes.contains("tab"), classes.contains("active") else { return nil }
        return classes.contains("dirty")
    }

    static let barNames: Set<String> = ["address and search bar", "search or enter address", "smart search field",
                                       "web_browser_address_and_search_field", "urlbar-input"]

    static func inChrome(_ node: AXNode, window: AXNode) -> Bool {
        var parent = node.parent
        for _ in 0..<AXSearch.chromeWalkLimit {
            guard let n = parent else { return false }
            switch n.role {
            case "AXWebArea", "AXApplication", "": return false
            case "AXWindow": return CFEqual(n.element, window.element)
            default: break
            }
            parent = n.parent
        }
        return false
    }

    /// Safari may omit AXDocument. Read only the focused window's outer
    /// web area, never an address being edited, a link or an embedded frame.
    static func browserDocument(in window: AXNode) -> String? {
        webDocument(window.string(kAXDocumentAttribute)) {
            var pending = window.children
            var page: AXNode?
            for _ in 0..<256 {
                guard let node = pending.popLast() else { break }
                switch node.role {
                case "AXWebArea":
                    guard page == nil else { return nil }
                    page = node
                case "AXGroup", "AXScrollArea", "AXSplitGroup", "AXTabGroup", "AXLayoutArea":
                    pending.append(contentsOf: node.children)
                default: break
                }
            }
            guard pending.isEmpty else { return nil }
            return page?.attr(kAXURLAttribute)
        }
    }

    static func webDocument(_ document: String?, webAreaURL: () -> Any? = { nil }) -> String? {
        var text = document
        if document == nil {
            let value = webAreaURL()
            text = (value as? URL)?.absoluteString ?? (value as? String)
        }
        guard let text, var url = URLComponents(string: text), ["http", "https"].contains(url.scheme),
              url.user == nil, url.password == nil, url.host != nil else { return nil }
        // An edit or sign-in route can live in the query alone.
        if url.queryItems?.contains(where: { ["action", "veaction", "login", "submit"].contains($0.name.lowercased()) }) == true {
            return nil
        }
        url.query = nil
        url.fragment = nil
        guard let page = url.string, page.count <= 200 else { return nil }
        return page
    }
}
