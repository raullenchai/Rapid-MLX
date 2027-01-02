import Foundation

/// What macOS shows for each permission, said on the row before the user
/// clicks, so no system alert, password sheet or relaunch comes as a surprise.
/// A new user watched on a test Mac wandered through other apps' privacy
/// pages, switched their rows and asked why the Mac password was needed
/// (docs/onboarding.md, Permissions).
public enum PermissionPrompt {
    /// Every row: the switch to turn on is Freefall's, the rest of the list is not ours.
    public static let onlyFreefall = "Turn on only the switch next to Freefall. Leave the other apps in the list as they are."

    /// macOS asks for the Mac's password (or Touch ID) to change a privacy switch.
    public static let password = "macOS may ask for your Mac password to change the switch. That goes to macOS, never to Freefall."

    /// An open macOS alert was brought to the front instead of asking again.
    public static let answerOpenAlert = "A macOS alert was waiting behind your windows and is in front now. "
        + "Answer it (Open System Settings, or Deny), then click this button again."
    // The command box closes when it brings the alert forward, since it floats above it.

    /// When Freefall is not in the list on the page that opened.
    public static let notListed = "Freefall not in the list? Click + under the list and pick Freefall in Applications, "
        + "or drag Freefall in from the Finder window that Show in Finder opens."

    /// What happens after the click, in order, for `p`.
    public static func steps(_ p: OnboardingPermission) -> String {
        switch p {
        case .accessibility:
            return "macOS shows an alert first: click Open System Settings. " + onlyFreefall + " " + password
                + " Freefall comes back here by itself."
        case .screenRecording:
            return "System Settings opens on Screen & System Audio Recording. " + onlyFreefall + " " + password
                + " macOS then asks to quit and reopen Freefall: click Quit & Reopen, setup comes back here."
        case .microphone:
            return "macOS asks once in its own alert: click Allow. Nothing is recorded until you hold the talk keys."
        case .inputMonitoring:
            return "System Settings opens on Input Monitoring. " + onlyFreefall + " " + password
                + " Freefall comes back here by itself."
        }
    }

    /// Rows whose grant macOS applies at once, so Freefall can come back to
    /// the front by itself. Screen Recording is not one: macOS shows its own
    /// Quit & Reopen sheet in System Settings, and coming forward would hide it.
    public static func returnsByItself(_ p: OnboardingPermission) -> Bool {
        p == .accessibility || p == .inputMonitoring
    }
}

/// One way to each permission page. macOS shows Accessibility and Screen
/// Recording alerts from one helper; while one of its alerts is open, a new
/// Screen Recording request shows nothing and System Settings never lists
/// Freefall (seen on a test Mac, macOS 26.6: docs/onboarding.md). Freefall
/// used to put up the alert and open System Settings at once; the user
/// answered in System Settings and the alert stayed open behind it, so the
/// next permission could not be granted. Now the alert's own Open System
/// Settings button opens the page, and Freefall opens it only when no alert came.
public enum PermissionAsk {
    /// How long macOS gets to put its alert up before Freefall opens the page itself.
    public static let alertWait: Duration = .milliseconds(1200)

    public enum Outcome: Equatable, Sendable {
        /// macOS showed its alert; its Open System Settings button opens the page.
        case alertShown
        /// Freefall opened the page itself (already allowed, or no alert came).
        case openedPage
        /// A macOS permission alert was already open (often behind other
        /// windows); it was brought to the front and nothing was asked, since
        /// macOS would drop this request while it is open.
        case answerOpenAlertFirst
        /// The wait was cancelled.
        case cancelled
    }

    /// `bringOpenAlertForward` brings an already open macOS permission
    /// alert to the front and says whether there was one. On macOS 26 even a
    /// plain `AXIsProcessTrusted()` from an app never asked before puts up the
    /// Accessibility alert, so one is often waiting from Freefall's start.
    /// `request` asks macOS (it may show its alert); after `wait`,
    /// `alertShown` says whether an alert took the front (Freefall is no
    /// longer the active app). Freefall opens the page itself only when none
    /// did, or when the permission is already allowed.
    @discardableResult
    public static func ask(alreadyAllowed: Bool, bringOpenAlertForward: () -> Bool = { false }, request: () -> Void,
                           wait: () async throws -> Void, alertShown: () -> Bool,
                           alertOpen: () -> Bool = { false }, settingsInFront: () -> Bool = { false },
                           poll: () async throws -> Void = {},
                           openSettings: () -> Void) async -> Outcome {
        if alreadyAllowed { openSettings(); return .openedPage }
        if bringOpenAlertForward() { return .answerOpenAlertFirst }
        request()
        do { try await wait() } catch { return .cancelled }
        // The alert can come up late, and with Freefall still the active app
        // (test Mac log: Freefall opened the page while the Accessibility alert
        // came up, and that alert then stayed open). Look a few more times
        // before opening the page as the only way in.
        var shown = alertShown()
        for _ in 0..<alertLatePolls where !shown {
            do { try await poll() } catch { return .cancelled }
            shown = alertShown()
        }
        if shown {
            // Its Open System Settings button does not switch a System Settings
            // window that is already open on another page (seen on macOS 26.6):
            // once the alert is answered, the exact page opens.
            // Answered: the alert is gone, or its button brought System Settings
            // forward (its window may stay listed a while after it closes).
            for _ in 0..<alertAnswerPolls {
                if settingsInFront() {
                    do { try await poll() } catch { return .cancelled }  // let System Settings finish opening
                    return await openAndReopen(settingsInFront: settingsInFront, poll: poll, openSettings: openSettings)
                }
                guard alertOpen() else {
                    return await openAndReopen(settingsInFront: settingsInFront, poll: poll, openSettings: openSettings)
                }
                do { try await poll() } catch { return .cancelled }
            }
            return .alertShown
        }
        openSettings()
        return .openedPage
    }

    /// How long Freefall waits for the alert to be answered (polls of `poll`).
    public static let alertAnswerPolls = 120

    /// Extra looks for a late alert after `alertWait`, before Freefall opens the page itself.
    public static let alertLatePolls = 4

    /// After the alert is answered, the page opens, and opens again while
    /// System Settings stays in front: once it is still bringing back its last
    /// page (Accessibility), the first open can be lost (seen in test-Mac runs:
    /// it stayed on Accessibility).
    /// Opening the page it already shows changes nothing.
    public static let pageReopens = 2

    static func openAndReopen(settingsInFront: () -> Bool, poll: () async throws -> Void,
                              openSettings: () -> Void) async -> Outcome {
        openSettings()
        for _ in 0..<pageReopens {
            do { try await poll() } catch { return .alertShown }
            guard settingsInFront() else { break }
            openSettings()
        }
        return .alertShown
    }
}

/// When Freefall may read its Accessibility grant (FreefallClient AXPermission.mayCheck):
/// once it has asked (its Accessibility button, `askedKey`), or on an install
/// that finished setup before. A fresh install reads nothing at start, so no
/// hidden Accessibility alert is open before the permissions page.
public enum AccessibilityCheck {
    public static let askedKey = "accessibilityAsked"
    public static func mayRead(asked: Bool, onboarded: Bool) -> Bool { asked || onboarded }
}

/// The macOS helper that shows the Accessibility and Screen Recording alerts.
public enum PermissionAlertWindow {
    public static let owner = "universalAccessAuthWarn"

    /// The pid of an open alert window in a window list (CGWindowListCopyWindowInfo
    /// entries: owner name, owner pid and layer need no permission to read), or nil.
    public static func pid(in windows: [[String: Any]]) -> Int32? {
        for w in windows where (w["kCGWindowOwnerName"] as? String) == owner {
            if let pid = (w["kCGWindowOwnerPID"] as? NSNumber)?.int32Value ?? (w["kCGWindowOwnerPID"] as? Int32) {
                return pid
            }
        }
        return nil
    }
}

/// Coming back from System Settings once the switch the user went for is on.
public enum PermissionReturn {
    /// True once: the row `awaiting` (the one whose button was clicked) went
    /// from off to on while another app is in front.
    public static func bringBack(awaiting: OnboardingPermission?, before: [Bool], after: [Bool], freefallActive: Bool) -> Bool {
        guard let p = awaiting, PermissionPrompt.returnsByItself(p), !freefallActive else { return false }
        let i = p.rawValue
        guard i < before.count, i < after.count else { return false }
        return !before[i] && after[i]
    }
}

/// The first screen after setup: how to start a task in one line, and one
/// sample task (the watched new user finished setup and found no way to start).
public enum FirstTask {
    /// An instant command: no model, key or network, and it still goes
    /// through the safety gate and the mode like any other line. Harmless
    /// (opens an app, sends nothing), and visible in Background and Drive.
    public static let sample = "open Calculator"

    /// The one line. `open` is the working open-the-box shortcut (nil when
    /// none works on this Mac), `talk` the talk shortcut.
    public static func line(open: String?, talk: String) -> String {
        if let open {
            return "Start a task: type it below and click Start, or press \(open) in any app to open this box."
        }
        return "Start a task: type it below and click Start, or click Freefall in the menu bar. Hold \(talk) to say it."
    }

    /// A first task refused for a missing permission: one line saying which,
    /// and one button that opens exactly that page. `problemID` is
    /// InputReadiness.Problem.id; nil for anything that is not a permission.
    public struct Fix: Equatable, Sendable {
        public let line, button, pane: String
    }

    public static func fix(for problemID: String) -> Fix? {
        let (name, pane): (String, String)
        switch problemID {
        case "screen-recording": (name, pane) = ("Screen Recording", "Privacy_ScreenCapture")
        case "accessibility": (name, pane) = (ControlPermission.name(), "Privacy_Accessibility")
        case "microphone": (name, pane) = ("Microphone", "Privacy_Microphone")
        case "input-monitoring": (name, pane) = ("Input Monitoring", "Privacy_ListenEvent")
        default: return nil
        }
        return Fix(line: "Not started: \(name) is off for Freefall. Turn it on, then click Start again.",
                   button: "Open \(name)", pane: pane)
    }

    /// The sample's button text.
    public static var sampleTitle: String { "Try \u{201C}\(sample)\u{201D}" }

    /// The written result of the first task, for the answer card, when the
    /// task itself said nothing (an instant command, or a dry run). The watched
    /// new user ran the sample: it finished in Recent, but nothing on screen
    /// said so, and in a dry run (the Demo model) nothing opened either.
    /// `state` is the task's end state ("done" or "stopped"); `note` its last note.
    public static func result(title: String, state: String, dryRun: Bool, note: String?) -> String? {
        let t = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let name = t.isEmpty ? "Your first task" : "\u{201C}\(t)\u{201D}"
        switch state {
        case "done":
            if dryRun {
                return "Done: \(name) ran as a dry run. Freefall planned it and clicked nothing, so nothing opened. "
                    + "The Demo model always runs this way; pick a real model in Settings > Models to get work done."
            }
            return "Done: \(name) finished."
        case "stopped":
            let why = note?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return why.isEmpty ? "Stopped: \(name) did not finish." : "Stopped: \(name) did not finish. \(why)"
        default:
            return nil
        }
    }
}
