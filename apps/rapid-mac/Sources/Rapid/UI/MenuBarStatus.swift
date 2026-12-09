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
        case switchModel
    }

    /// One downloaded model offered by the tray's "Switch model" submenu.
    struct ModelChoice: Equatable {
        let alias: String
        let title: String
        let isCurrent: Bool
    }

    /// Max rows in the "Switch model" submenu.
    static let maxModelChoices = 5

    /// Up to ``maxModelChoices`` cached aliases, the current one first.
    static func modelChoices(cachedAliases: [String], current: String?) -> [ModelChoice] {
        var ordered = cachedAliases
        if let current, let index = ordered.firstIndex(of: current) {
            ordered.remove(at: index)
            ordered.insert(current, at: 0)
        }
        return ordered.prefix(maxModelChoices).map {
            ModelChoice(alias: $0, title: ModelDisplayName.name(for: $0), isCurrent: $0 == current)
        }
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
        /// A submenu of models to switch to (``MenuBarAction.switchModel``).
        case modelSwitch(title: String, choices: [ModelChoice])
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
        baseURL: String?,
        cachedAliases: [String] = []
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
        // Switch the chat model without opening the picker. Hidden with no
        // downloaded models, and while the server is mid-start / stopping.
        var current: String?
        var transitioning = false
        switch state {
        case .ready(let alias): current = alias.isEmpty ? nil : alias
        case .starting: transitioning = true
        default: break
        }
        let choices = modelChoices(cachedAliases: cachedAliases, current: current)
        if !choices.isEmpty && !transitioning {
            items.append(.modelSwitch(title: String(localized: "Switch model"), choices: choices))
        }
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

/// A model the tray asked to start. Consumed by ``ModelPickerBar``, which runs
/// it through the same Start path as the picker button (memory guards and
/// alerts included).
@MainActor
enum ModelSwitchRequest {
    static let didRequest = Notification.Name("RapidModelSwitchRequest")
    /// A request older than this is dropped, so a switch the window could not
    /// act on never fires on a much later visit.
    static let maxAge: TimeInterval = 10
    private static var pending: (alias: String, at: Date)?

    static func request(_ alias: String, now: Date = Date()) {
        pending = (alias, now)
        NotificationCenter.default.post(name: didRequest, object: nil)
    }

    static func consume(now: Date = Date()) -> String? {
        defer { pending = nil }
        guard let pending, now.timeIntervalSince(pending.at) <= maxAge else { return nil }
        return pending.alias
    }
}

/// Downloaded chat aliases, published after each catalog load so the tray
/// (which has no catalog of its own) can list them. ``ContentView`` publishes
/// on every load; ``ModelPickerBar`` republishes when the chat picker reloads.
@MainActor
enum TrayModelSource {
    static var cachedAliases: [String] = []

    /// Publish from a raw catalog read: downloaded, resolvable chat models.
    static func publish(catalog: [ModelEntry]) {
        cachedAliases = ModelSelectionPurpose.chat.entries(in: catalog)
            .filter { $0.cached && !ModelDisplayName.isUnresolved($0.alias) }
            .map(\.alias)
    }
}
