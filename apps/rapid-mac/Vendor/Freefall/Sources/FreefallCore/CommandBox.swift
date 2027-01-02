import CoreGraphics
import Foundation

/// Where the command box (the popover with the ask field) opens.
///
/// On a MacBook with a camera notch and a full menu bar, macOS can put the
/// Freefall icon behind the notch or drop it, and then the popover has
/// nothing to hang from. The command box then opens as a floating window
/// instead. It also opens from the global shortcut and when Freefall is
/// opened again from the Dock, Finder or Spotlight.
public enum CommandBox {
    public enum Presentation: Equatable, Sendable { case popover, floating }

    /// The popover only when the icon's button is drawn, visible, on its
    /// screen and clear of the notch; the floating window otherwise.
    /// All rects in screen coordinates.
    public static func presentation(button: CGRect?, visible: Bool, screen: CGRect?, notch: CGRect?) -> Presentation {
        guard visible, let b = button, b.width > 0, b.height > 0, let s = screen,
              s.contains(CGPoint(x: b.midX, y: b.midY)) else { return .floating }
        if let n = notch, n.intersects(b) { return .floating }
        return .popover
    }

    /// The notch: the strip at the top between the two areas beside it
    /// (`NSScreen.auxiliaryTopLeftArea` and `auxiliaryTopRightArea`); nil on
    /// a screen without one.
    public static func notch(leftArea: CGRect?, rightArea: CGRect?) -> CGRect? {
        guard let l = leftArea, let r = rightArea, !l.isEmpty, !r.isEmpty, r.minX > l.maxX else { return nil }
        return CGRect(x: l.maxX, y: min(l.minY, r.minY), width: r.minX - l.maxX, height: max(l.height, r.height))
    }

    /// Why the open shortcut cannot work on this Mac, in plain words; nil
    /// when it can. `systemHeld`: macOS itself acts on it (an input-source
    /// shortcut, `SystemShortcuts.holds`). `registered`: false when another
    /// app already holds it. Checked every time the shortcuts are registered.
    public static func openShortcutProblem(open: Shortcut?, talk: Shortcut, stop: Shortcut?,
                                           systemHeld: Bool, registered: Bool = true) -> String? {
        guard let open else { return nil }
        let fix = "Pick another in Settings > Shortcuts > Open the command box."
        if open == talk { return "\(open.display) is your talk shortcut, so it cannot also open the command box. \(fix)" }
        if open == stop { return "\(open.display) is your stop shortcut, so it cannot also open the command box. \(fix)" }
        if systemHeld { return "\(open.display) switches the keyboard input source on this Mac. \(fix)" }
        if !registered { return "\(open.display) is already used by another app. \(fix)" }
        return nil
    }

    // Placement (public #1007, #854). Every rect is in AppKit screen
    // coordinates (origin bottom-left of the main display; a display above
    // it has y above its height). `visibleFrame` is NSScreen.visibleFrame:
    // the screen without the menu bar (and the notch strip beside it) and
    // without the Dock.

    /// Points kept free of the box in the visible frame's height: the
    /// popover's arrow and border, or the floating window's 12-point gap
    /// under the menu bar and its shadow.
    public static let reserve: CGFloat = 48

    /// The tallest the command box may be on a screen with this visible
    /// frame. Taller content (answers, task steps, recent tasks) scrolls
    /// inside it, so the ask field, the mode and the footer stay in reach.
    public static func maxHeight(visibleFrame v: CGRect) -> CGFloat {
        max(0, (v.height - reserve).rounded(.down))
    }

    /// The box lies fully inside the visible frame: nothing under the menu
    /// bar, behind the notch, past an edge or on another display.
    /// `tolerance` absorbs fractional backing-scale rounding.
    public static func fits(_ frame: CGRect, in v: CGRect, tolerance: CGFloat = 1) -> Bool {
        v.insetBy(dx: -tolerance, dy: -tolerance).contains(frame)
    }

    /// `frame` moved the least to lie fully inside the visible frame; made
    /// smaller only when it is larger than the visible frame, keeping its top
    /// edge so the ask field stays at the top.
    public static func clamped(_ frame: CGRect, to v: CGRect) -> CGRect {
        let w = min(frame.width, v.width), h = min(frame.height, v.height)
        let x = min(max(frame.minX, v.minX), v.maxX - w)
        let top = min(max(frame.maxY, v.minY + h), v.maxY)
        return CGRect(x: x, y: top - h, width: w, height: h)
    }

    /// Window origin (bottom-left) of the floating command box: centred,
    /// `gap` under the top of the visible frame (the menu bar), and always
    /// fully inside it.
    public static func floatingOrigin(size: CGSize, visibleFrame v: CGRect, gap: CGFloat = 12) -> CGPoint {
        let want = CGRect(x: (v.midX - size.width / 2).rounded(), y: (v.maxY - size.height - gap).rounded(),
                          width: size.width, height: size.height)
        return clamped(want, to: v).origin
    }

    /// The visible frame of the display the floating box opens on: the one
    /// the pointer is on, else the first in `screens` (NSScreen.screens
    /// lists the primary display, the one at the origin, first). `screens`
    /// pairs each display's frame with its visible frame.
    public static func visibleFrame(at pointer: CGPoint, screens: [(frame: CGRect, visible: CGRect)]) -> CGRect? {
        // Every edge counts as on the display: NSEvent.mouseLocation can sit
        // on a top or right edge, which CGRect.contains leaves out. Where two
        // displays touch, the one listed first wins.
        let on = screens.first { s in
            s.frame.minX <= pointer.x && pointer.x <= s.frame.maxX && s.frame.minY <= pointer.y && pointer.y <= s.frame.maxY
        }
        return (on ?? screens.first)?.visible
    }
}
