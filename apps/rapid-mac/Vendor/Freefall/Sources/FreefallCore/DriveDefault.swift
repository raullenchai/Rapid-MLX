import Foundation

/// Drive is the default mode. A mode the user picked is kept. A user who
/// never picked one runs Drive, but only after saying yes to it once:
/// Drive uses the real mouse and keyboard, so its consent is never assumed.
/// Until that yes, the app runs Background, as before.
///
/// The yes comes from a one-time step shown before tasks start
/// (after setup for a new install, at the next start for an install that
/// never picked a mode). "Use Drive" allows Drive and asks for Input
/// Monitoring. "Use Background instead" picks Background. Closing it keeps
/// Background and does not ask again.
public enum DriveDefault {
    /// Saved settings keys.
    public static let chosenKey = "modeChosen"
    public static let stepShownKey = "driveStepShown"

    /// Did the user pick a mode? `flag` is the saved chosen flag (nil on an
    /// install from before it). Before the flag, the mode was saved only when
    /// it changed, so a saved mode counts as picked: a Background user keeps it.
    public static func chosen(flag: Bool?, storedMode: String?) -> Bool {
        flag ?? (storedMode.flatMap(InputMode.init(rawValue:)) != nil)
    }

    /// The mode the app starts in. A picked mode stays; otherwise Drive once
    /// it is allowed, else Background.
    public static func startMode(stored: String?, chosen: Bool, driveConsent: Bool) -> InputMode {
        if chosen, let m = stored.flatMap(InputMode.init(rawValue:)) { return m }
        return driveConsent ? .drive : .background
    }

    /// Show the one-time Drive step: no mode picked, Drive not allowed, and
    /// the step not shown before. Anyone who already allowed Drive gets
    /// Drive with no step.
    public static func offersStep(chosen: Bool, driveConsent: Bool, shown: Bool) -> Bool {
        !chosen && !driveConsent && !shown
    }

    /// The step's words: short enough to read in one look.
    public static let title = "Freefall works in Drive"
    public static let lines = [
        "It uses your real mouse and keyboard while it acts.",
        "While it acts, its pill with Stop stays on screen.",
        "Press Esc twice to stop it; touch the mouse or keyboard to pause it.",
        "Background works behind your windows and never moves your pointer.",
    ]
    public static let useDrive = "Use Drive"
    public static let useBackground = "Use Background instead"
    public static let switchHint = "Switch any time in Settings; Drive needs Safety > Allow Drive mode."
}
