import CoreGraphics
import Foundation

/// Password managers and the system's password windows. Their windows are
/// blacked out of every frame before encoding, on the whole screen and in
/// Private mode, unless Settings > Privacy turns it off. Matched by bundle id,
/// else by the app's name (case and punctuation ignored), so a renamed copy
/// of a known app still counts.
public enum PasswordManagers {
    public static let bundleIDs: Set<String> = [
        "com.1password.1password", "com.agilebits.onepassword7", "com.agilebits.onepassword-osx",
        "com.bitwarden.desktop", "org.keepassxc.keepassxc", "com.dashlane.dashlanephonefinal", "com.dashlane.Dashlane",
        "com.lastpass.LastPass", "me.proton.pass.electron", "ch.protonmail.pass",
        // System: Keychain Access, the Passwords app, password and Touch ID prompts.
        "com.apple.keychainaccess", "com.apple.Passwords", "com.apple.SecurityAgent",
        "com.markmcguill.strongbox.mac", "com.markmcguill.strongbox", "com.hicknhacksoftware.MacPass",
        "com.keepassium.mac", "com.keepassium.ios",
    ]
    /// App names (squashed: lowercase letters and digits only), as prefixes.
    public static let names = ["1password", "bitwarden", "keepassxc", "keepass", "dashlane", "lastpass", "protonpass",
                               "keychainaccess", "strongbox", "macpass"]
    /// System Settings shows passwords in a pane titled Passwords.
    public static let settingsBundle = "com.apple.systempreferences"

    /// What a whole-screen table's source app shows now, for `hidesTable`:
    /// its on-screen window titles, the accessibility identifiers of its
    /// windows' top levels (a System Settings pane names its extension there,
    /// in no language), whether Secure Input is on, and whether the app is in
    /// front (Secure Input belongs to the app taking the secret).
    public struct Showing: Equatable, Sendable {
        public var windowTitles: [String]
        public var identifiers: [String]
        public var secureInput: Bool
        public var front: Bool
        public init(windowTitles: [String] = [], identifiers: [String] = [], secureInput: Bool = false, front: Bool = false) {
            self.windowTitles = windowTitles
            self.identifiers = identifiers
            self.secureInput = secureInput
            self.front = front
        }
    }

    /// System Settings with its Passwords pane open, by pane identity (an
    /// identifier that names the Passwords extension) or by a window titled
    /// Passwords.
    public static func passwordsPane(bundleID: String?, showing: Showing) -> Bool {
        guard bundleID == settingsBundle else { return false }
        return showing.identifiers.contains { squash($0).contains("passwords") }
            || showing.windowTitles.contains { squash($0) == "passwords" }
    }

    /// No element table at all for this app: a password manager while hiding
    /// them is on (as in the frames), the Passwords pane of System Settings,
    /// or any app in front while Secure Input is on (a secret is being taken:
    /// a password field, a secure pane). The last two always, whatever the
    /// setting: a table carries text a frame mask cannot hide.
    public static func hidesTable(bundleID: String?, appName: String?, hidePasswordManagers: Bool,
                                  showing: Showing = Showing()) -> Bool {
        if showing.secureInput && showing.front { return true }
        if passwordsPane(bundleID: bundleID, showing: showing) { return true }
        guard hidePasswordManagers else { return false }
        return matches(bundleID: bundleID, appName: appName, title: nil)
            || showing.windowTitles.contains { matches(bundleID: bundleID, appName: appName, title: $0) }
    }

    static func squash(_ s: String) -> String {
        String(s.lowercased().unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) }.map(Character.init))
    }

    /// Whether a window belongs to a password manager.
    public static func matches(bundleID: String?, appName: String?, title: String?) -> Bool {
        if let b = bundleID {
            if bundleIDs.contains(b) { return true }
            if b == settingsBundle, let t = title, squash(t) == "passwords" { return true }
        }
        let name = squash(appName ?? "")
        if name == "passwords" { return true }  // the Passwords app, by name
        return !name.isEmpty && names.contains { name.hasPrefix($0) }
    }

    /// The visible parts of on-screen password manager windows in a
    /// CGWindowList answer (front to back, Quartz global points). A window in
    /// front covers a vault only when it is a normal window (layer 0), fully
    /// opaque by its alpha, shared with capture and not this app's own (the
    /// capture leaves Freefall's windows out, so what is behind them shows).
    /// `bundleOf` names a window owner's bundle id. In Private mode
    /// `capturedPID` is the bound process: only its own windows cover its
    /// vaults in the frame, since other apps' windows are not captured.
    public static func rects(_ windows: [[String: Any]], me: pid_t = ProcessInfo.processInfo.processIdentifier,
                             capturedPID: pid_t? = nil,
                             bundleOf: (pid_t) -> String?) -> [CGRect] {
        var out: [CGRect] = [], above: [CGRect] = [], aboveTarget: [CGRect] = []
        for w in windows {
            guard let pid = (w[kCGWindowOwnerPID as String] as? NSNumber).map({ pid_t($0.int32Value) }),
                  (w[kCGWindowIsOnscreen as String] as? Bool) ?? true,
                  let b = w[kCGWindowBounds as String] as? NSDictionary,
                  let r = CGRect(dictionaryRepresentation: b as CFDictionary), r.width > 0, r.height > 0
            else { continue }
            if matches(bundleID: bundleOf(pid), appName: w[kCGWindowOwnerName as String] as? String,
                       title: w[kCGWindowName as String] as? String) {
                out += visibleParts(r, above: capturedPID == pid ? aboveTarget : above)
            }
            let layer = (w[kCGWindowLayer as String] as? NSNumber)?.intValue ?? -1
            let alpha = (w[kCGWindowAlpha as String] as? NSNumber)?.doubleValue ?? 0
            let shared = (w[kCGWindowSharingState as String] as? NSNumber)?.intValue ?? 0
            if layer == 0, alpha >= 1, shared != 0, pid != me {
                above.append(r)
                if capturedPID == pid { aboveTarget.append(r) }
            }
        }
        return out
    }

    /// `rect` minus every rect in `above`, as non-overlapping rects.
    public static func visibleParts(_ rect: CGRect, above: [CGRect]) -> [CGRect] {
        var parts = [rect]
        for hole in above {
            parts = parts.flatMap { p -> [CGRect] in
                let h = p.intersection(hole)
                guard !h.isNull, !h.isEmpty else { return [p] }
                var pieces: [CGRect] = []
                if h.minY > p.minY { pieces.append(CGRect(x: p.minX, y: p.minY, width: p.width, height: h.minY - p.minY)) }
                if h.maxY < p.maxY { pieces.append(CGRect(x: p.minX, y: h.maxY, width: p.width, height: p.maxY - h.maxY)) }
                if h.minX > p.minX { pieces.append(CGRect(x: p.minX, y: h.minY, width: h.minX - p.minX, height: h.height)) }
                if h.maxX < p.maxX { pieces.append(CGRect(x: h.maxX, y: h.minY, width: p.maxX - h.maxX, height: h.height)) }
                return pieces
            }
        }
        return parts
    }
}
