import AppKit
import ApplicationServices
import FreefallCore

/// Mail's message body is a web view that never shows its content to
/// Accessibility. While it has keyboard focus the password check cannot see
/// inside it and holds every frame (`SecureFieldMask.Hold.webPageHidden`), so
/// a run that clicked a message while the body had focus stalled until the
/// brain gave up ("the app stopped sending the screen").
///
/// During a task, with no command running and none finished in the last
/// second, the client moves Mail's keyboard focus to its message list, as a
/// click on the list would. Nothing on screen moves and what is masked does
/// not change: the next frame is checked as every frame is, and a focus that
/// lands in another hidden page still holds.
enum MailBodyFocus {
    static let bundleID = "com.apple.mail"
    /// No command may have finished this recently: a key the run just sent
    /// may still be reaching the body.
    static let quietAfterCommand = 1.0
    /// Mail's message list, in the window that holds the body. Not an
    /// outline: the Mailboxes sidebar is one, and focus there would turn the
    /// run's next Down or Delete on mailboxes. No table leaves the hold as
    /// it was.
    static let listRoles: Set<String> = ["AXTable"]
    /// Elements read at most while looking for the list.
    static let searchLimit = 400

    /// Whether to move focus for this hold: the body of Mail hides its
    /// content, a task is running, no command is running or just finished,
    /// and no move was tried for this hold yet.
    static func shouldMove(hold: SecureFieldMask.Hold?, bundle: String?, taskActive: Bool, commandRunning: Bool,
                           lastFinishedAt: Double?, now: Double, triedThisHold: Bool) -> Bool {
        moveRefusal(hold: hold, bundle: bundle, taskActive: taskActive, commandRunning: commandRunning,
                    lastFinishedAt: lastFinishedAt, now: now, triedThisHold: triedThisHold) == nil
    }

    /// Why `shouldMove` says no, for the session log; nil when it says yes.
    static func moveRefusal(hold: SecureFieldMask.Hold?, bundle: String?, taskActive: Bool, commandRunning: Bool,
                            lastFinishedAt: Double?, now: Double, triedThisHold: Bool) -> String? {
        if hold != .webPageHidden { return "not the hidden-page hold" }
        if bundle != bundleID { return "not Mail" }
        if !taskActive { return "no task is running" }
        if commandRunning { return "a command is running" }
        if triedThisHold { return "already tried for this hold" }
        if let t = lastFinishedAt, now - t < quietAfterCommand { return "a command finished under 1 s ago" }
        return nil
    }

    /// How long the hold may stay on after a move that took the focus
    /// before frames are sent anyway (`shouldLift`).
    static let liftAfterMove = 3.0

    /// Whether a held frame is sent anyway, when the move did not lift the
    /// hold: all of
    /// 1. the app in front is Mail,
    /// 2. full-screen mode (never Private mode),
    /// 3. the hold is the hidden web page (never a focused field that could
    ///    not be checked, no access, no bounds or a page too large),
    /// 4. Secure Input is off: no secret is being typed anywhere (read again
    ///    for every frame, so the hold is back on the frame after it turns on),
    /// 5. the move was tried and failed, or took the focus at least
    ///    `liftAfterMove` s ago and the hold is still on.
    /// Password-manager windows are blacked out of these frames as of every
    /// frame (the capture adds them after this), and the password fields the
    /// last scan of the app found are masked.
    /// Mail renders received mail with scripts off, so its message body
    /// holds no live password field; every other app keeps the hold.
    static func shouldLift(hold: SecureFieldMask.Hold, bundle: String?, fullScreen: Bool, secureInput: Bool,
                           move: LastMove.Result?, now: Double) -> Bool {
        guard bundle == bundleID, fullScreen, hold == .webPageHidden, !secureInput, let move else { return false }
        return !move.moved || now - move.at >= liftAfterMove
    }

    /// The pid of the app Accessibility names as focused, system-wide (the
    /// app the full-screen password check reads focus in), with a short
    /// timeout; nil when it cannot tell.
    static func systemFocusedAppPID() -> pid_t? {
        let system = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(system, 0.1)
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(system, kAXFocusedApplicationAttribute as CFString, &value) == .success,
              let value, CFGetTypeID(value) == AXUIElementGetTypeID()
        else { return nil }
        var pid: pid_t = 0
        guard AXUIElementGetPid(value as! AXUIElement, &pid) == .success, pid > 0 else { return nil }
        return pid
    }

    /// The last move's result for this hold, read from the capture queue
    /// for every frame and written on main.
    final class LastMove: @unchecked Sendable {
        struct Result: Equatable { var moved: Bool; var at: Double }
        private let lock = NSLock()
        private var result: Result?
        func set(_ r: Result?) { lock.lock(); result = r; lock.unlock() }
        var value: Result? { lock.lock(); defer { lock.unlock() }; return result }
    }

    /// What the brain is told while frames go out this way.
    static let unreadableLog: LogLine = """
    Mail: frames sent while the message body hides its content from Accessibility \
    (Mail in front, full-screen mode, no Secure Input, the focus move did not lift the hold)
    """

    /// The message list in `window`: the first table found
    /// breadth-first, at most `limit` elements read. Nil when there is none.
    static func messageList<N>(in window: N, role: (N) -> String, children: (N) -> [N], limit: Int = searchLimit) -> N? {
        var queue = [window]
        var i = 0
        while i < queue.count, i < limit {
            let n = queue[i]
            i += 1
            if listRoles.contains(role(n)) { return n }
            queue += children(n)
        }
        return nil
    }

    /// What a move did, for the client log.
    enum Outcome: Equatable {
        case moved(String)  // how: the way that took the focus
        case noWindow
        case noList(Int)  // windows searched
        case refused([String])  // every way tried, none took the focus
        case composeBody  // focus is in an editable body (a compose window): left there

        var moved: Bool { if case .moved = self { return true } else { return false } }

        var line: LogLine {
            switch self {
            case .moved(let how):
                return "Mail: keyboard focus moved from the message body (which hides its content) to the message list (\(public: how))"
            case .noWindow:
                return "Mail: the message body hides its content and Mail named no window to search for the message list"
            case .noList(let n):
                return "Mail: the message body hides its content and no message list was found in \(public: n) window(s)"
            case .refused(let tried):
                return "Mail: the message body hides its content and the message list would not take focus (tried \(public: tried.joined(separator: ", ")))"
            case .composeBody:
                return "Mail: focus is in an editable message body that shows no content (an empty compose body): it stays there"
            }
        }
    }

    /// An editable web area: a compose body, empty so far (it shows no
    /// children). Typing goes there, so focus is never moved off it; the
    /// hold on it is lifted as when the move fails (`shouldLift`).
    static func isComposeBody(role: String, valueSettable: Bool, editableAncestor: Bool) -> Bool {
        role == "AXWebArea" && (valueSettable || editableAncestor)
    }

    /// The first window, in order, that holds a message list, and that list.
    static func firstList<N>(in windows: [N], role: (N) -> String, children: (N) -> [N]) -> (window: N, list: N)? {
        for w in windows {
            if let list = messageList(in: w, role: role, children: children) { return (w, list) }
        }
        return nil
    }

    /// Moves `pid`'s keyboard focus from its hidden message body to its
    /// message list. Windows searched: the focused element's, the focused
    /// one, the main one, then every other. Ways tried, each checked by
    /// reading the app's focused element back: focus the table; set the
    /// app's focused element to it; focus the scroll area that holds it.
    static func move(pid: pid_t) -> Outcome {
        let app = AXNode.application(pid: pid)
        if let f = app.focused,
           isComposeBody(role: f.role, valueSettable: f.isSettable(kAXValueAttribute),
                         editableAncestor: f.attr("AXEditableAncestor") != nil) {
            return .composeBody
        }
        var windows: [AXNode] = []
        for w in [app.focused?.node(kAXWindowAttribute), app.node(kAXFocusedWindowAttribute), app.node(kAXMainWindowAttribute)]
            + app.windows.map(Optional.some) {
            if let w, !windows.contains(where: { CFEqual($0.element, w.element) }) { windows.append(w) }
        }
        guard !windows.isEmpty else { return .noWindow }
        guard let (_, list) = firstList(in: windows, role: { $0.role }, children: { $0.children }) else {
            return .noList(windows.count)
        }
        func focusIsOn(_ n: AXNode) -> Bool {
            guard let f = app.focused else { return false }
            return CFEqual(f.element, n.element) || f.parent.map { CFEqual($0.element, n.element) } == true
        }
        var tried: [String] = []
        tried.append("AXFocused on the table")
        if list.set(kAXFocusedAttribute, kCFBooleanTrue), focusIsOn(list) { return .moved(tried[0]) }
        tried.append("the app's focused element")
        if app.set(kAXFocusedUIElementAttribute, list.element), focusIsOn(list) { return .moved(tried[1]) }
        if let area = list.parent, area.role == "AXScrollArea" {
            tried.append("AXFocused on its scroll area")
            if area.set(kAXFocusedAttribute, kCFBooleanTrue), focusIsOn(list) || focusIsOn(area) { return .moved(tried[2]) }
        }
        return .refused(tried)
    }
}
