import CoreGraphics
import Foundation

/// While Freefall acts, something on screen says so and offers Stop, in every
/// mode (Background, Drive, Guide, Private), also with the companion turned
/// off in Settings. With the companion on that is the pill under the buddy;
/// with it off, a fixed capsule that never follows the pointer. Pure, so the
/// rule, the placement and the "seen" check are unit tested.
public enum ActivityIndicator {
    /// What is on screen for the indicator.
    public enum Kind: Equatable, Sendable {
        case none
        /// The label pill under the buddy (companion on).
        case pill
        /// The fixed capsule (companion off).
        case capsule
    }

    /// A task is in progress: from the request until done, stopped or failed.
    public static func acting(_ s: BuddyState) -> Bool {
        switch s {
        case .thinking, .working, .waiting, .paused: return true
        case .idle, .listening, .error, .done: return false
        }
    }

    /// Concise badge text shown on the live overlay pill whenever whole-screen
    /// capture is active.
    public static let wholeScreenBadge = "Whole screen"
    /// Tooltip and VoiceOver accessibility label for the whole-screen badge.
    public static let wholeScreenAccessibilityLabel = "Freefall is sharing your whole screen"

    /// Whether the live overlay pill should display the whole-screen sharing
    /// badge: true while whole-screen capture is active and a session or task
    /// is running (acting or listening).
    public static func showsWholeScreenBadge(sharingWholeScreen: Bool, state: BuddyState) -> Bool {
        guard sharingWholeScreen else { return false }
        return acting(state) || state == .listening
    }

    /// The pill shows a state worth a word: a task in progress, or the
    /// short done mark or error that ends it.
    static func hasWord(_ s: BuddyState) -> Bool { acting(s) || s == .done || s == .error }

    public static func kind(state: BuddyState, companionOn: Bool, confirmPending: Bool = false,
                            sharingWholeScreen: Bool = false) -> Kind {
        if confirmPending { return companionOn ? .pill : .capsule }
        guard hasWord(state) || (sharingWholeScreen && state == .listening) else { return .none }
        return companionOn ? .pill : .capsule
    }

    /// Below this opacity a fading pill no longer counts as seen.
    public static let minAlpha: Double = 0.5

    /// What the user can see of one indicator window right now.
    public struct Seen: Equatable, Sendable {
        public var orderedIn: Bool
        public var alpha: Double
        /// `NSWindow.occlusionState.contains(.visible)`.
        public var occlusionVisible: Bool
        /// The indicator view is drawn in it (a pill or the capsule).
        public var drawn: Bool

        public init(orderedIn: Bool, alpha: Double, occlusionVisible: Bool, drawn: Bool) {
            self.orderedIn = orderedIn
            self.alpha = alpha
            self.occlusionVisible = occlusionVisible
            self.drawn = drawn
        }
    }

    /// On screen the way a user sees it, not only "the window exists".
    public static func seen(_ s: Seen) -> Bool {
        s.orderedIn && s.alpha >= minAlpha && s.occlusionVisible && s.drawn
    }

    /// Points between the capsule and the window or screen edge.
    static let gap: CGFloat = 8

    /// Where the capsule sits (Quartz global points, y down): next to the
    /// frontmost window, outside its frame, so it never covers what the agent
    /// clicks (our panels are not in the frames the model sees). Tried in
    /// order: below the window's bottom-left, above its top-left, left of it,
    /// right of it. With no room, the bottom-left corner of the visible frame.
    /// Never the top-right, where browser menus, window controls and
    /// Notification Center sit.
    public static func capsuleOrigin(size: CGSize, frontWindow: CGRect?, visible: CGRect) -> CGPoint {
        let fallback = CGPoint(x: visible.minX + gap, y: visible.maxY - gap - size.height)
        guard let w = frontWindow, !w.isNull, !w.isEmpty else { return fallback }
        let candidates = [
            CGPoint(x: w.minX, y: w.maxY + gap),
            CGPoint(x: w.minX, y: w.minY - gap - size.height),
            CGPoint(x: w.minX - gap - size.width, y: w.maxY - size.height),
            CGPoint(x: w.maxX + gap, y: w.maxY - size.height),
        ]
        let inside = visible.insetBy(dx: gap - 0.5, dy: gap - 0.5)
        for c in candidates {
            // Slide along the window edge to stay on screen, never into the window.
            let x = min(max(c.x, visible.minX + gap), visible.maxX - gap - size.width)
            let y = min(max(c.y, visible.minY + gap), visible.maxY - gap - size.height)
            let r = CGRect(origin: CGPoint(x: x, y: y), size: size)
            if inside.contains(r) && !r.intersects(w) { return r.origin }
        }
        return fallback
    }

    /// The frontmost normal window that is not Freefall's (Quartz points);
    /// nil when none is on screen. The window list runs front to back.
    public static func frontWindowFrame(own: pid_t = ProcessInfo.processInfo.processIdentifier) -> CGRect? {
        guard let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] else { return nil }
        for w in info {
            guard let layer = w[kCGWindowLayer as String] as? Int, layer == 0,
                  let pid = w[kCGWindowOwnerPID as String] as? pid_t, pid != own,
                  let b = w[kCGWindowBounds as String] as? [String: CGFloat]
            else { continue }
            let r = CGRect(x: b["X"] ?? 0, y: b["Y"] ?? 0, width: b["Width"] ?? 0, height: b["Height"] ?? 0)
            if r.width > 40 && r.height > 40 { return r }
        }
        return nil
    }
}

/// Counts what the brain got while nothing on screen showed that Freefall
/// was acting: frames sent and commands run during a task with no indicator
/// seen. The overlay publishes from the main thread at 60 Hz; the session
/// checks from wherever it sends. Read by the diagnostic report and the
/// review-1 end-to-end case, which wants zero misses.
public enum IndicatorWatch {
    /// A new task gets this long (seconds) for its pill to appear.
    public static let grace: Double = 0.3

    private static let lock = NSLock()
    private static var acting = false
    private static var shown = false
    private static var actingSince: Double?
    private static var frameMisses = 0
    private static var commandMisses = 0
    private static var checkedFrames = 0
    private static var checkedCommands = 0

    public static var now: Double { ProcessInfo.processInfo.systemUptime }

    /// The overlay's view of this moment.
    public static func publish(acting a: Bool, shown s: Bool, at t: Double = now) {
        lock.lock()
        defer { lock.unlock() }
        if a && !acting { actingSince = t }
        if !a { actingSince = nil }
        acting = a
        shown = s
    }

    public enum Event: Sendable { case frame, command }

    /// A frame went to the brain, or a command is about to run. True when
    /// that was a miss: a task under way and nothing on screen showing it.
    @discardableResult
    public static func check(_ e: Event, at t: Double = now) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard acting else { return false }
        switch e {
        case .frame: checkedFrames += 1
        case .command: checkedCommands += 1
        }
        guard !shown, let since = actingSince, t - since > grace else { return false }
        switch e {
        case .frame: frameMisses += 1
        case .command: commandMisses += 1
        }
        return true
    }

    public struct Counts: Equatable, Sendable, Codable {
        public var frames: Int
        public var frameMisses: Int
        public var commands: Int
        public var commandMisses: Int
        public var misses: Int { frameMisses + commandMisses }
    }

    public static var counts: Counts {
        lock.lock()
        defer { lock.unlock() }
        return Counts(frames: checkedFrames, frameMisses: frameMisses, commands: checkedCommands, commandMisses: commandMisses)
    }

    /// Tests and a new self-test run start from zero.
    public static func reset() {
        lock.lock()
        defer { lock.unlock() }
        acting = false
        shown = false
        actingSince = nil
        frameMisses = 0
        commandMisses = 0
        checkedFrames = 0
        checkedCommands = 0
    }
}
