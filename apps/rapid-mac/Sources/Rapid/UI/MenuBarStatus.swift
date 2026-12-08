import Foundation

/// Pure, testable model backing the app's single menu-bar (tray)
/// surface.
///
/// Issue #502: SwiftUI's ``MenuBarExtra`` glyph does not render on
/// macOS 26 (Darwin 25.x / Tahoe), so the tray icon — the primary
/// affordance for reopen / new chat / model status / settings / quit —
/// silently vanished for those users. The tray is now an AppKit
/// ``NSStatusItem`` (see ``MenuBarController``), which renders reliably
/// on every macOS version.
///
/// The rendered ``NSMenu`` is not AX-introspectable, so the strongest
/// available regression guard is to keep the tray's dynamic content —
/// the status line, the ordered menu items, and their conditional
/// branches — in these pure helpers and pin them with unit tests.
/// ``MenuBarController`` renders this description into AppKit and owns
/// nothing the tests can't reach here.
enum MenuBarStatus {

    /// One-line "<model> · <state>" or just "<state>" when no model is
    /// resolved yet. Rendered as a disabled informational row in the
    /// tray menu; the user reads it, doesn't act on it.
    static func statusLine(state: ServerState) -> String {
        switch state {
        case .idle:
            return String(localized: "Idle")
        case .stopped:
            return String(localized: "Idle")
        case .missing:
            return String(localized: "Setup needed")
        case .starting(let alias):
            return alias.isEmpty ? String(localized: "Starting…") : String(localized: "\(ModelDisplayName.name(for: alias)) · Starting…")
        case .ready(let alias):
            return alias.isEmpty ? String(localized: "Ready") : String(localized: "\(ModelDisplayName.name(for: alias)) · Ready")
        case .crashed(let alias, _):
            return alias.isEmpty ? String(localized: "Crashed") : String(localized: "\(ModelDisplayName.name(for: alias)) · Crashed")
        }
    }

    // NOTE: a ``glyphIsTemplate(hasUpdate:)`` helper used to live here,
    // encoding "the tray glyph goes non-template amber when an update is
    // waiting". The tray mark is now unconditionally a template (see
    // ``MenuBarController/trayGlyph``) so macOS owns its colour, and the
    // update signal is carried by the "Update available — vX.Y.Z" row in
    // ``menuItems`` below. The helper had no remaining branch to
    // describe, so it was removed rather than left returning a constant.

    // MARK: - Menu model

    /// Which action a tappable tray menu item performs. Stored as the
    /// ``NSMenuItem.tag`` so ``MenuBarController`` can dispatch every
    /// item through a single ``@objc`` handler without one selector per
    /// row. Raw ``Int`` values are an ABI detail of that tag bridge and
    /// carry no other meaning.
    enum MenuBarAction: Int, Equatable {
        case open
        case newChat
        case copyEndpoint
        case update
        case checkForUpdates
        case about
        case settings
        case quit
        // Appended last: raw values are the NSMenuItem tags, keep them stable.
        case connectAgent
    }

    /// A keyboard chord attached to a tray menu item. AppKit-free so
    /// the menu model stays pure; ``MenuBarController`` maps ``modifiers``
    /// onto ``NSEvent.ModifierFlags`` at render time.
    enum MenuModifier: Equatable {
        case command
        case option
    }

    struct MenuShortcut: Equatable {
        let key: Character
        let modifiers: [MenuModifier]
    }

    /// One row of the tray menu, in display order.
    enum MenuBarItem: Equatable {
        /// A tappable command.
        case button(MenuBarAction, title: String, enabled: Bool, shortcut: MenuShortcut?)
        /// A non-interactive, disabled informational line.
        case status(String)
        /// A separator rule.
        case separator
    }

    /// The full, ordered tray menu given the live inputs. This is the
    /// single source of truth for the menu's structure and its dynamic
    /// branches (the "Copy API endpoint" row only appears while the
    /// backend is serving, the update row only when one is available;
    /// "Check for updates…" is disabled mid-check).
    /// ``MenuBarController.rebuildMenu`` renders exactly this list, so a
    /// test against it pins the real menu.
    static func menuItems(
        state: ServerState,
        hasUpdate: Bool,
        updateVersion: String,
        checking: Bool,
        baseURL: String?
    ) -> [MenuBarItem] {
        var items: [MenuBarItem] = [
            .button(.open, title: String(localized: "Open Rapid-MLX Desktop"), enabled: true, shortcut: nil),
            .button(
                .newChat,
                title: String(localized: "New Chat"),
                enabled: true,
                shortcut: MenuShortcut(key: "n", modifiers: [.command])
            ),
            .separator,
            .status(statusLine(state: state)),
        ]

        // Serve-type users live in the tray and never open the main
        // window; their highest-frequency action is copying the API
        // endpoint into their own agent/script. Only render the row when
        // the server is actually serving on a known host:port — otherwise
        // it would be a dead click for a user whose backend isn't up yet.
        if let baseURL {
            items.append(
                .button(
                    .copyEndpoint,
                    title: String(localized: "Copy API endpoint"),
                    enabled: true,
                    shortcut: nil
                )
            )
        }
        // Developers live in the tray: one click to the Launch section,
        // which lists the coding agents and how to point them at Rapid-MLX.
        // Always shown — it does not depend on the server being up.
        items.append(
            .button(
                .connectAgent,
                title: String(localized: "Connect a coding agent…"),
                enabled: true,
                shortcut: nil
            )
        )
        items.append(.separator)

        if hasUpdate {
            // Newer version visible — surface it as the primary
            // call-to-action above the line. Selecting it hands off to
            // Sparkle's own update panel, which renders its own progress.
            items.append(
                .button(
                    .update,
                    title: String(localized: "Update available — v\(updateVersion)"),
                    enabled: true,
                    shortcut: nil
                )
            )
            items.append(.separator)
        }

        items.append(
            .button(.checkForUpdates, title: String(localized: "Check for updates…"), enabled: !checking, shortcut: nil)
        )
        items.append(.separator)
        items.append(.button(.about, title: String(localized: "About Rapid-MLX Desktop…"), enabled: true, shortcut: nil))
        items.append(.separator)
        items.append(
            .button(
                .settings,
                title: String(localized: "Settings…"),
                enabled: true,
                shortcut: MenuShortcut(key: ",", modifiers: [.command])
            )
        )
        items.append(
            .button(
                .quit,
                title: String(localized: "Quit"),
                enabled: true,
                shortcut: MenuShortcut(key: "q", modifiers: [.command])
            )
        )
        return items
    }
}

/// A sidebar section asked for from outside the main window's view tree
/// (the tray). Stored until ``ContentView`` consumes it, either from the
/// notification when the window is alive or from ``onAppear`` when SwiftUI
/// re-creates a closed window.
@MainActor
enum SidebarSectionRequest {
    static let didRequest = Notification.Name("RapidSidebarSectionRequest")
    private static var pending: SidebarSection?

    static func request(_ section: SidebarSection) {
        pending = section
        NotificationCenter.default.post(name: didRequest, object: nil)
    }

    static func consume() -> SidebarSection? {
        defer { pending = nil }
        return pending
    }
}
