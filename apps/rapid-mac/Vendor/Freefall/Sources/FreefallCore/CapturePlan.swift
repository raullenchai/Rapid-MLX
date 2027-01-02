import Foundation

/// The capture setting. `screen` (the default) streams the whole display the
/// user works on, every window, like other screen agents. `app` is Private
/// mode: only the target app's windows, fail-closed, masked, first frame
/// checked; without a target app nothing is captured.
public enum CaptureMode: String, Codable, CaseIterable, Sendable {
    case screen
    case app

    public static let defaultMode: CaptureMode = .screen

    /// `freefall-client connect --capture`: an explicit value wins. Without one, naming a
    /// target app keeps its old meaning (capture only that app), so older
    /// scripts never start streaming the whole screen; otherwise `screen`.
    public static func resolve(_ raw: String?, targetApp: String?) -> CaptureMode? {
        if let raw { return CaptureMode(rawValue: raw) }
        return targetApp == nil ? defaultMode : .app
    }

    /// Frames are masked to the target's windows, cropped, and bound to its
    /// process instance (Private mode only).
    public func guardsFrames(targetApp: String?) -> Bool { self == .app && targetApp != nil }

    /// Drive mode refuses clicks that would land on another app's window
    /// (Private mode only; on the whole screen the agent may act anywhere).
    public func restrictsClicks(targetApp: String?) -> Bool { self == .app && targetApp != nil }
}

/// What the screen capturer may show the brain. Pure, so the privacy rule is
/// testable: in Private mode the rest of the display is never captured.
public enum CaptureSource: String, Equatable, Sendable {
    /// Whole display (minus Freefall's own windows).
    case display
    /// Only the target app's windows, at their screen positions.
    case targetApp = "target-app"
    /// Capture nothing.
    case refuse

    public static func choose(mode: CaptureMode, targetApp: String?, appCapturable: Bool) -> CaptureSource {
        switch mode {
        case .screen:
            return .display
        case .app:
            // Fail closed: no app named, or none on screen, means no frames.
            guard targetApp != nil, appCapturable else { return .refuse }
            return .targetApp
        }
    }

    /// One window as ScreenCaptureKit lists it.
    public struct Window: Equatable, Sendable {
        public var pid: Int32
        public var onScreen: Bool
        public var layer: Int
        public init(pid: Int32, onScreen: Bool, layer: Int) {
            self.pid = pid
            self.onScreen = onScreen
            self.layer = layer
        }
    }

    /// The target is capturable only when the exact process (by pid, so a
    /// second instance of the same app does not count) has a normal window on
    /// screen. Off-screen windows would capture as black at best.
    public static func capturable(pid: Int32, windows: [Window]) -> Bool {
        windows.contains { $0.pid == pid && $0.onScreen && $0.layer == 0 }
    }

    /// The crop around the target's windows (the same windows the mask
    /// keeps): their bounding box grown by `pad` points, rounded outward and
    /// clipped to the display. Nil without a window on this display. The
    /// result is a display-like geometry, so `Mapping` maps it unchanged.
    public static func cropRegion(windows: [(x: Double, y: Double, w: Double, h: Double)], display d: DisplayGeometry,
                                  pad: Double = 8) -> DisplayGeometry? {
        var x0 = Double.infinity, y0 = Double.infinity, x1 = -Double.infinity, y1 = -Double.infinity
        for r in windows where r.w >= 8 && r.h >= 8 {
            x0 = min(x0, r.x); y0 = min(y0, r.y); x1 = max(x1, r.x + r.w); y1 = max(y1, r.y + r.h)
        }
        guard x1 > x0, y1 > y0 else { return nil }
        let cx0 = max(d.x, (x0 - pad).rounded(.down)), cy0 = max(d.y, (y0 - pad).rounded(.down))
        let cx1 = min(d.x + d.widthPt, (x1 + pad).rounded(.up)), cy1 = min(d.y + d.heightPt, (y1 + pad).rounded(.up))
        guard cx1 - cx0 >= 16, cy1 - cy0 >= 16 else { return nil }
        return DisplayGeometry(id: d.id, x: cx0, y: cy0, widthPt: cx1 - cx0, heightPt: cy1 - cy0, scale: d.scale)
    }

    /// Frame-pixel rectangles [x, y, w, h] of the target's windows (Quartz
    /// global points), clipped to the frame. Everything outside them is
    /// blacked out before a frame leaves the client, whatever the capture
    /// filter returned. Windows on other displays are dropped.
    public static func maskRects(windows: [(x: Double, y: Double, w: Double, h: Double)], mapping m: Mapping) -> [[Int]] {
        let d = m.display
        var out: [[Int]] = []
        for r in windows {
            let x0 = max(r.x, d.x), y0 = max(r.y, d.y)
            let x1 = min(r.x + r.w, d.x + d.widthPt), y1 = min(r.y + r.h, d.y + d.heightPt)
            guard x1 > x0, y1 > y0 else { continue }
            let sx = Double(m.shotW) / d.widthPt, sy = Double(m.shotH) / d.heightPt
            let px = Int(((x0 - d.x) * sx).rounded(.down)), py = Int(((y0 - d.y) * sy).rounded(.down))
            let pw = min(m.shotW - px, Int(((x1 - x0) * sx).rounded(.up)))
            let ph = min(m.shotH - py, Int(((y1 - y0) * sy).rounded(.up)))
            if pw > 0, ph > 0 { out.append([px, py, pw, ph]) }
        }
        return out
    }

    /// One on-screen window as the window server lists it (Quartz points).
    public struct ListedWindow: Sendable {
        public var pid: Int32
        public var layer: Int
        public var alpha: Double
        public var bundleID: String?
        public var bounds: (x: Double, y: Double, w: Double, h: Double)
        public init(pid: Int32, layer: Int, alpha: Double = 1, bundleID: String? = nil,
                    bounds: (x: Double, y: Double, w: Double, h: Double)) {
            self.pid = pid
            self.layer = layer
            self.alpha = alpha
            self.bundleID = bundleID
            self.bounds = bounds
        }
    }

    /// Window layers that never hold a dialog for the task: the Dock (20),
    /// the menu bar (24) and its status items and clock (25).
    public static let chromeLayers: Set<Int> = [20, 24, 25]

    /// Processes that show system prompts (permission, password, Gatekeeper,
    /// save panels) on any layer, the normal one included.
    public static let promptOwners: Set<String> = [
        "com.apple.UserNotificationCenter", "com.apple.SecurityAgent", "com.apple.coreautha",
        "com.apple.CoreServicesUIAgent", "com.apple.universalaccessAuthWarn",
        "com.apple.appkit.xpc.openAndSavePanelService", "com.apple.LocalAuthenticationRemoteService",
    ]

    /// Notification banners: never a dialog of the task.
    public static let notificationOwners: Set<String> = ["com.apple.notificationcenterui"]

    /// Every visible window that can put something in front of the target
    /// app `pid`: all its own windows, alerts and panels on any layer
    /// included; any other process's window above the normal layer (an
    /// alert, a system prompt), except the Dock, the menu bar and its clock,
    /// notification banners and Freefall's own windows (`own`); and system
    /// prompt processes' windows on any layer. Another app's normal window
    /// is left out. The replan check counts only changes inside these.
    public static func coverWindows(_ listed: [ListedWindow], pid: Int32, own: Int32) -> [(x: Double, y: Double, w: Double, h: Double)] {
        listed.compactMap { w in
            guard w.alpha > 0, w.bounds.w > 0, w.bounds.h > 0 else { return nil }
            if w.pid == pid { return w.layer >= 0 ? w.bounds : nil }
            if w.pid == own { return nil }
            if let b = w.bundleID, notificationOwners.contains(b) { return nil }
            if let b = w.bundleID, promptOwners.contains(b) { return w.bounds }
            return w.layer > 0 && !chromeLayers.contains(w.layer) ? w.bounds : nil
        }
    }

    /// The first point where `planned` would press, release or scroll that is
    /// not on any of the target's windows (Quartz global points), e.g. a gap
    /// between two windows or the crop's padding. In drive mode such an event
    /// reaches whatever app is under that point. A press without a point
    /// (`hold_mouse`) acts at `pointer`. A release without a point is never
    /// refused, so a held button can always be let go. Nil when all are on a window.
    public static func offWindow(_ planned: [OSEvent], windows: [(x: Double, y: Double, w: Double, h: Double)],
                                 pointer: (x: Double, y: Double)) -> (x: Double, y: Double)? {
        offWindow(planned, stack: windows.map { StackedWindow(x: $0.x, y: $0.y, w: $0.w, h: $0.h, isTarget: true) }, pointer: pointer)
    }

    /// Same, with stacking order: `stack` is every on-screen window on every layer,
    /// front to back (CGWindowListCopyWindowInfo order). A point passes only
    /// when the frontmost window under it is the target's, so a point on the
    /// target's window but covered by another app's window is refused.
    public static func offWindow(_ planned: [OSEvent], stack: [StackedWindow],
                                 pointer: (x: Double, y: Double)) -> (x: Double, y: Double)? {
        offTarget(planned, stack: stack, pointer: pointer)?.point
    }

    /// Same, plus the window that would take the event instead: another
    /// app's window on top, or nil for a point no window covers (a gap, the
    /// padding, the desktop).
    public static func offTarget(_ planned: [OSEvent], stack: [StackedWindow], pointer: (x: Double, y: Double))
        -> (point: (x: Double, y: Double), blocker: StackedWindow?)?
    {
        for e in planned {
            let p: (x: Double, y: Double)
            switch e.kind {
            case .mouseDown, .mouseUp, .scroll:
                if let x = e.x, let y = e.y { p = (x, y) } else if e.kind == .mouseDown { p = pointer } else { continue }
            default:
                continue
            }
            let top = stack.first(where: { $0.contains(p.x, p.y) })
            if top?.isTarget != true { return (p, top) }
        }
        return nil
    }
}

/// One on-screen window (Quartz global points), whether the target owns it,
/// and its owning app's name (kCGWindowOwnerName) when known.
public struct StackedWindow: Equatable, Sendable {
    public var x, y, w, h: Double
    public var isTarget: Bool
    public var owner: String?
    public init(x: Double, y: Double, w: Double, h: Double, isTarget: Bool, owner: String? = nil) {
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.isTarget = isTarget
        self.owner = owner
    }

    public func contains(_ px: Double, _ py: Double) -> Bool { px >= x && px < x + w && py >= y && py < y + h }
}

/// A process instance: pid plus kernel start time. A pid alone can be reused
/// by an unrelated app after the target exits; the start time cannot.
public struct ProcessIdentity: Hashable, Sendable {
    public var pid: Int32
    public var startSec: Int
    public var startUsec: Int
    public init(pid: Int32, startSec: Int, startUsec: Int) {
        self.pid = pid
        self.startSec = startSec
        self.startUsec = startUsec
    }

    /// Frames may be emitted only while the bound process is the one running
    /// under that pid. `current` is nil once the pid has exited.
    public static func stillBound(_ bound: ProcessIdentity, current: ProcessIdentity?) -> Bool {
        current == bound
    }
}
