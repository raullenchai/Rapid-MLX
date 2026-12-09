import Foundation
import Testing
@testable import Rapid

/// Pins the tray menu's ordering and conditional branches.
///
/// The rendered ``NSMenu`` is not AX-introspectable (see
/// ``MenuBarStatus``), so the strongest regression guard for the menu's
/// dynamic content — the status line, the update row, and now the
/// "Copy API endpoint" row — is to pin the pure ``menuItems(_:)`` model
/// directly. These tests assert the presence/enablement/order of rows
/// the way ``MenuBarController.rebuildMenu`` actually renders them, not
/// against a mock menu.
@Suite("Menu-bar status menu model")
struct MenuBarStatusTests {

    /// The ``MenuBarStatus.MenuBarAction`` carried by the tray's
    /// copy-endpoint row.
    private let copyAction = MenuBarStatus.MenuBarAction.copyEndpoint

    /// Locate the copy-endpoint row (if any) in a rendered menu.
    private func copyRow(in items: [MenuBarStatus.MenuBarItem])
        -> (title: String, enabled: Bool)?
    {
        guard let row = items.first(where: {
            if case .button(let action, _, _, _) = $0 { return action == .copyEndpoint }
            return false
        }) else { return nil }
        guard case .button(_, let title, let enabled, _) = row else { return nil }
        return (title, enabled)
    }

    @Test("The 'Copy API endpoint' row appears, enabled, directly under the status line, when serving")
    func copyEndpointRowPresentWhenServing() {
        let items = MenuBarStatus.menuItems(
            state: .ready(alias: "lfm2.5-1.2b"),
            hasUpdate: false,
            updateVersion: "",
            checking: false,
            baseURL: "http://127.0.0.1:8000/v1"
        )

        // Exactly one copy row, correctly labelled and enabled.
        let count = items.filter {
            if case .button(let a, _, _, _) = $0 { return a == copyAction }
            return false
        }.count
        #expect(count == 1, "Expected exactly one Copy API endpoint row, got \(count)")

        let row = copyRow(in: items)
        #expect(row?.title == "Copy API endpoint")
        #expect(row?.enabled == true, "The copy row must be enabled while the server is serving")

        // It sits immediately below the status line — the highest-value
        // action floats toward the top for serve-type users.
        let statusIndex = items.firstIndex {
            if case .status = $0 { return true }
            return false
        }
        let copyIndex = items.firstIndex {
            if case .button(let a, _, _, _) = $0 { return a == copyAction }
            return false
        }
        #expect(
            copyIndex == statusIndex.map { $0 + 1 },
            "Copy row (at \(copyIndex.map(String.init) ?? "nil")) must sit right under the status line"
        )
    }

    @Test("The 'Copy API endpoint' row is absent when the backend is not serving")
    func copyEndpointRowAbsentWhenNotServing() {
        // An idle backend — the controller passes baseURL: nil — must not
        // surface a dead "copy" click.
        let items = MenuBarStatus.menuItems(
            state: .idle,
            hasUpdate: false,
            updateVersion: "",
            checking: false,
            baseURL: nil
        )
        #expect(
            copyRow(in: items) == nil,
            "No Copy API endpoint row may render while the server is not serving"
        )
    }

    @Test("No copy row for a ready state that reports no resolvable URL")
    func readyWithoutPortHasNoCopyRow() {
        // A `.ready` state with a nil baseURL (controller couldn't
        // resolve host/port — e.g. server deallocated) must not render
        // the row: copying an unknown URL would be a dead click.
        let items = MenuBarStatus.menuItems(
            state: .ready(alias: "demo"),
            hasUpdate: false,
            updateVersion: "",
            checking: false,
            baseURL: nil
        )
        #expect(copyRow(in: items) == nil)
    }
}

@Suite("Menu-bar bottom grouping")
struct MenuBarBottomGroupTests {
    private func shape(hasUpdate: Bool) -> [String] {
        MenuBarStatus.menuItems(state: .idle, hasUpdate: hasUpdate, updateVersion: "9.9", checking: false, baseURL: nil)
            .suffix(hasUpdate ? 7 : 5).map {
                switch $0 {
                case .separator: "-"
                case .button(let action, _, _, _): "\(action)"
                default: "?"
                }
            }
    }

    @Test("Update checks and About share a group; one separator precedes Settings and Quit")
    func updatesAndAboutGrouped() {
        #expect(shape(hasUpdate: false) == ["-", "checkForUpdates", "about", "-", "settings", "quit"].suffix(5).map { $0 })
        #expect(shape(hasUpdate: true) == ["-", "update", "-", "checkForUpdates", "about", "-", "settings", "quit"].suffix(7).map { $0 })
    }
}

@Suite("Menu-bar connect-agent row")
struct MenuBarConnectAgentTests {
    private func hasConnect(_ items: [MenuBarStatus.MenuBarItem]) -> Bool {
        items.contains {
            if case .button(.connectAgent, let title, let enabled, _) = $0 {
                return title == "Connect a coding agent…" && enabled
            }
            return false
        }
    }

    @Test("'Connect a coding agent…' is present whether or not the server is serving")
    func connectRowAlwaysPresent() {
        for (state, url) in [
            (ServerState.idle, String?.none),
            (ServerState.ready(alias: "demo"), String?.none),
            (ServerState.ready(alias: "demo"), "http://127.0.0.1:8000/v1"),
        ] {
            let items = MenuBarStatus.menuItems(
                state: state, hasUpdate: false, updateVersion: "", checking: false, baseURL: url
            )
            #expect(hasConnect(items))
        }
    }

    @Test("connectAgent is appended last so existing tag raw values stay stable")
    func connectAgentRawValueStable() {
        #expect(MenuBarStatus.MenuBarAction.quit.rawValue == 7)
        #expect(MenuBarStatus.MenuBarAction.connectAgent.rawValue == 8)
    }

    @Test("A tray section request is consumed exactly once")
    @MainActor
    func sectionRequestConsumedOnce() {
        SidebarSectionRequest.request(.launch)
        #expect(SidebarSectionRequest.consume() == .launch)
        #expect(SidebarSectionRequest.consume() == nil)
    }
}

@Suite("Tray Switch model submenu")
@MainActor
struct TrayModelSwitchTests {
    private func switchRow(_ state: ServerState, cached: [String]) -> [MenuBarStatus.ModelChoice]? {
        let items = MenuBarStatus.menuItems(
            state: state, hasUpdate: false, updateVersion: "", checking: false,
            baseURL: nil, cachedAliases: cached
        )
        for case .modelSwitch(_, let choices) in items { return choices }
        return nil
    }

    @Test("Present only with cached models, hidden mid-start")
    func visibility() {
        #expect(switchRow(.idle, cached: ["a", "b"])?.map(\.alias) == ["a", "b"])
        #expect(switchRow(.idle, cached: []) == nil)
        #expect(switchRow(.starting(alias: "a"), cached: ["a", "b"]) == nil)
    }

    @Test("Current model is marked, listed first, list capped at 5")
    func currentMarkedAndCapped() {
        let choices = switchRow(.ready(alias: "c"), cached: ["a", "b", "c", "d", "e", "f", "g"])
        #expect(choices?.count == 5)
        #expect(choices?.first?.alias == "c")
        #expect(choices?.filter(\.isCurrent).map(\.alias) == ["c"])
    }

    @Test("Existing action raw values are unchanged; new case is last")
    func rawValues() {
        #expect(MenuBarStatus.MenuBarAction.open.rawValue == 0)
        #expect(MenuBarStatus.MenuBarAction.quit.rawValue == 7)
        #expect(MenuBarStatus.MenuBarAction.connectAgent.rawValue == 8)
        #expect(MenuBarStatus.MenuBarAction.switchModel.rawValue == 9)
    }

    @Test("consume clears the pending request")
    func requestConsume() {
        _ = ModelSwitchRequest.consume()
        ModelSwitchRequest.request("a")
        #expect(ModelSwitchRequest.consume() == "a")
        #expect(ModelSwitchRequest.consume() == nil)
    }

    @Test("a stale request is dropped")
    func staleRequest() {
        let then = Date(timeIntervalSince1970: 1_000)
        ModelSwitchRequest.request("a", now: then)
        #expect(ModelSwitchRequest.consume(now: then.addingTimeInterval(ModelSwitchRequest.maxAge + 1)) == nil)
        #expect(ModelSwitchRequest.consume(now: then) == nil)
        ModelSwitchRequest.request("b", now: then)
        #expect(ModelSwitchRequest.consume(now: then.addingTimeInterval(1)) == "b")
    }

    /// The tray must list downloaded chat models from any catalog load, not
    /// only after the chat picker has appeared (first launch can end on the
    /// Launch page).
    @Test("publish keeps downloaded chat models only")
    func publishFiltersCatalog() {
        defer { TrayModelSource.cachedAliases = [] }
        TrayModelSource.publish(catalog: [
            ModelEntry(alias: "chat-a", hfRepo: "t/a", sizeOnDisk: nil, cached: true, taskTypes: [.textGeneration], operationModes: [.chat]),
            ModelEntry(alias: "chat-b", hfRepo: "t/b", sizeOnDisk: nil, cached: false, taskTypes: [.textGeneration], operationModes: [.chat]),
            ModelEntry(alias: "asr", hfRepo: "t/c", sizeOnDisk: nil, cached: true, taskTypes: [.speechRecognition]),
        ])
        #expect(TrayModelSource.cachedAliases == ["chat-a"])
        let items = MenuBarStatus.menuItems(
            state: .ready(alias: "chat-a"), hasUpdate: false, updateVersion: "",
            checking: false, baseURL: nil, cachedAliases: TrayModelSource.cachedAliases
        )
        #expect(items.contains {
            if case .modelSwitch(_, let choices) = $0 { return choices.map(\.alias) == ["chat-a"] }
            return false
        })
    }
}
