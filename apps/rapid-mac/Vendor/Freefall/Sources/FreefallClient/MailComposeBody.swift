import AppKit
import ApplicationServices
import Carbon
import FreefallCore

/// Mail's compose body: the editable web area ("message body") of a new
/// message window. It shows no content to Accessibility, so the check before
/// typing could not rule out a password field inside it and refused every
/// key there (secure_field), and the element table had no row for it (case
/// mail-002: the planner clicked a point in it, which asks as a possible
/// Send). Mail writes messages with scripts off, so a compose body holds no
/// live password field, under the checks below.
///
/// It counts as a plain text area only when every check holds:
/// 1. the app is Mail (com.apple.mail), in front and named focused by
///    Accessibility system-wide,
/// 2. its focused element is an editable web area named "message body",
/// 3. that element's window is a compose window: it holds Mail's To or
///    Subject field,
/// 4. no sheet or dialog is in front: the element's window is the app's
///    focused window, it is no dialog, and it shows no sheet,
/// 5. Secure Input is off.
/// Anything else, or anything that cannot be read, is no compose body: the
/// checks that ask stay as they were. Send, cmd+shift+d and every credential
/// rule are judged as before.
enum MailComposeBody {
    static let bundleID = "com.apple.mail"
    static let bodyName = "message body"
    /// Mail's own field ids in a compose window (seen in the element table).
    static let composeFieldIDs: Set<String> = ["Mail.toField", "Mail.subjectField"]
    /// Elements read at most while looking for those fields.
    static let searchLimit = 300

    /// What a live read found; nil where it could not tell.
    struct Read: Equatable {
        var bundle: String?
        var frontAndFocused: Bool?
        var role: String?
        var name: String?
        var editable: Bool?
        var composeWindow: Bool?
        var sheetOrDialogInFront: Bool?
        var secureInput: Bool?
    }

    /// Every check holds, and nothing was left unread.
    static func qualifies(_ r: Read) -> Bool {
        guard r.bundle?.lowercased() == bundleID, r.frontAndFocused == true, r.role == "AXWebArea",
              r.name?.lowercased() == bodyName, r.editable == true, r.composeWindow == true,
              r.sheetOrDialogInFront == false, r.secureInput == false
        else { return false }
        return true
    }

    /// The element table lists a web area as a text area only when it is
    /// Mail's compose body: Mail, named "message body", editable, in a
    /// window that holds the To or Subject field. The two reads run only
    /// once the name and app match.
    static func listsAsTextArea(name: String, bundle: String?, editable: () -> Bool, composeWindow: () -> Bool) -> Bool {
        guard bundle?.lowercased() == bundleID, name.lowercased() == bodyName else { return false }
        return editable() && composeWindow()
    }

    /// The check before typing counts a web area as a text input only when
    /// it is Mail's compose body, by the same checks as the table. A web
    /// area with a settable value in any other app (a page in Safari or
    /// Chrome) is no text input.
    static func webAreaTakesTyping(role: String, name: String, bundle: String?, valueSettable: () -> Bool,
                                   composeWindow: () -> Bool) -> Bool
    {
        role == "AXWebArea" && listsAsTextArea(name: name, bundle: bundle, editable: valueSettable, composeWindow: composeWindow)
    }

    /// The live form of webAreaTakesTyping for a focused element.
    static func webAreaTakesTyping(_ node: AXNode) -> Bool {
        guard node.role == "AXWebArea" else { return false }
        var pid: pid_t = 0
        guard AXUIElementGetPid(node.element, &pid) == .success else { return false }
        return webAreaTakesTyping(
            role: node.role, name: name(title: node.title, label: node.label),
            bundle: NSRunningApplication(processIdentifier: pid)?.bundleIdentifier,
            valueSettable: { node.isSettable(kAXValueAttribute) },
            composeWindow: {
                node.node(kAXWindowAttribute).map {
                    holdsComposeFields($0, id: { $0.identifier }, children: { $0.children })
                } ?? false
            })
    }

    /// The name a web area goes by: its title, else its description.
    static func name(title: String, label: String) -> String { title.isEmpty ? label : title }

    /// A window holds Mail's To or Subject field (`children` walked
    /// breadth-first, at most `limit` elements).
    static func holdsComposeFields<N>(_ window: N, id: (N) -> String, children: (N) -> [N], limit: Int = searchLimit) -> Bool {
        var queue = [window]
        var i = 0
        while i < queue.count, i < limit {
            let n = queue[i]
            i += 1
            if composeFieldIDs.contains(id(n)) { return true }
            queue += children(n)
        }
        return false
    }

    /// The live read for `pid`, off the main thread (AX calls).
    static func read(pid: pid_t) -> Read {
        var r = Read()
        r.bundle = NSRunningApplication(processIdentifier: pid)?.bundleIdentifier
        guard r.bundle?.lowercased() == bundleID else { return r }
        r.frontAndFocused = Apps.frontmost?.processIdentifier == pid && MailBodyFocus.systemFocusedAppPID() == pid
        r.secureInput = IsSecureEventInputEnabled()
        let app = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(app.element, 0.2)
        guard let f = app.focused else { return r }
        r.role = f.role
        r.name = name(title: f.title, label: f.label)
        r.editable = MailBodyFocus.isComposeBody(role: f.role, valueSettable: f.isSettable(kAXValueAttribute),
                                                 editableAncestor: f.attr("AXEditableAncestor") != nil)
        guard let window = f.node(kAXWindowAttribute) else { return r }
        let focusedWindow = app.node(kAXFocusedWindowAttribute)
        let sameWindow = focusedWindow.map { CFEqual($0.element, window.element) } ?? false
        let dialog = ElementContext.isDialog(role: window.role, subrole: window.subrole, title: window.title)
        let sheet = window.children.contains { $0.role == "AXSheet" }
        r.sheetOrDialogInFront = !sameWindow || dialog || sheet
        r.composeWindow = holdsComposeFields(window, id: { $0.identifier }, children: { $0.children })
        return r
    }

    static func isComposeBody(pid: pid_t) -> Bool { qualifies(read(pid: pid)) }
}
