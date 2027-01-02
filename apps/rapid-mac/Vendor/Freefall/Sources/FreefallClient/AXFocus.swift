import ApplicationServices
import Foundation
import FreefallCore

/// Where a genuine macOS Accessibility focus element was read from.
public enum AXFocusSource: String, Equatable, Sendable {
    case app
    case systemWide
}

/// Pure, testable focus-resolution logic with zero fabrication.
///
/// On macOS, `AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute)`
/// frequently returns `.noValue` or `.cannotComplete` right after a click,
/// app activation, tab switch, or sheet transition while the system-wide
/// focused element already holds the real focused node for that same PID
/// (or while focus is mid-transition for a few tens of milliseconds).
///
/// Rules:
/// 1. Try the target app's own `kAXFocusedUIElementAttribute`.
/// 2. If `nil`, try `systemWide.focusedUIElement`, accepting it ONLY when its
///    PID matches `targetPID` and is never our own process.
/// 3. During a post-action settle window, optionally wait boundedly (up to
///    `budget`, e.g. 120 ms) using event-driven AX notification wakeup instead
///    of snapshotting `nil` mid-transition.
/// 4. If focus is still absent after the bounded window, fail closed (`nil`).
///    Never guess, infer, or fabricate a focused element.
public enum AXFocusResolution {
    /// Default bounded wait when focus reads `nil` right after an action.
    public static let defaultNilRetryBudget: TimeInterval = 0.12
    /// Slice interval when no AXObserver notification wakes the wait early.
    public static let defaultRetryStep: TimeInterval = 0.025

    /// Resolve a genuine focused element from the app first, then PID-verified
    /// system-wide fallback. Fails closed (`nil`) if neither matches `targetPID`.
    public static func resolve<E>(
        appFocus: () -> E?,
        systemWideFocus: () -> (element: E, pid: pid_t)?,
        targetPID: pid_t,
        ownPID: pid_t
    ) -> (element: E, source: AXFocusSource)? {
        guard targetPID > 0, targetPID != ownPID else { return nil }
        if let elem = appFocus() {
            return (elem, .app)
        }
        if let sys = systemWideFocus(), sys.pid == targetPID, sys.pid != ownPID {
            return (sys.element, .systemWide)
        }
        return nil
    }

    /// Resolve focus, waiting up to `budget` seconds via `waitNext` if both
    /// `appFocus` and PID-verified `systemWideFocus` are transiently `nil`.
    /// Returns immediately on first hit (0 ms wait). Fails closed (`nil`) if
    /// focus remains absent at the deadline.
    public static func resolveWithSettle<E>(
        targetPID: pid_t,
        ownPID: pid_t,
        budget: TimeInterval = defaultNilRetryBudget,
        retryStep: TimeInterval = defaultRetryStep,
        now: () -> Double,
        waitNext: (TimeInterval) -> Bool,
        appFocus: () -> E?,
        systemWideFocus: () -> (element: E, pid: pid_t)?
    ) -> (element: E, source: AXFocusSource, retries: Int)? {
        guard targetPID > 0, targetPID != ownPID else { return nil }
        if let first = resolve(appFocus: appFocus, systemWideFocus: systemWideFocus,
                               targetPID: targetPID, ownPID: ownPID) {
            return (first.element, first.source, 0)
        }
        guard budget > 0 else { return nil }
        let deadline = now() + budget
        var retries = 0
        let step = max(0.005, retryStep)
        while true {
            let remaining = deadline - now()
            guard remaining > 0 else { return nil }
            let woke = waitNext(min(remaining, step))
            retries += 1
            if let hit = resolve(appFocus: appFocus, systemWideFocus: systemWideFocus,
                                 targetPID: targetPID, ownPID: ownPID) {
                return (hit.element, hit.source, retries)
            }
            if woke && now() >= deadline { return nil }
        }
    }
}

/// Concrete macOS AX focus reader built on `AXFocusResolution`.
public enum AXFocusReader {
    /// Read `kAXFocusedUIElementAttribute` from the system-wide AX element,
    /// returning the element and its owning PID, or `nil` on error/absence.
    public static func systemWideFocused(timeout: Float = 0.1) -> (node: AXNode, pid: pid_t)? {
        let sys = AXNode.systemWide
        AXUIElementSetMessagingTimeout(sys.element, timeout)
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(sys.element, kAXFocusedUIElementAttribute as CFString, &value) == .success,
              let v = value, CFGetTypeID(v) == AXUIElementGetTypeID()
        else { return nil }
        let el = v as! AXUIElement
        AXUIElementSetMessagingTimeout(el, timeout)
        var elemPID: pid_t = 0
        guard AXUIElementGetPid(el, &elemPID) == .success, elemPID > 0 else { return nil }
        return (AXNode(el), elemPID)
    }

    /// Read the focused element of `pid` using the app's own attribute first,
    /// falling back to PID-verified `systemWide.focusedUIElement` when nil.
    /// Preserves `AXSecureTextField` detection intact and fails closed (`nil`).
    public static func focusedNode(
        pid: pid_t,
        timeout: Float = 0.1,
        ownPID: pid_t = ProcessInfo.processInfo.processIdentifier
    ) -> AXNode? {
        guard pid > 0, pid != ownPID else { return nil }
        let app = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(app.element, timeout)
        return AXFocusResolution.resolve(
            appFocus: { app.focused },
            systemWideFocus: {
                systemWideFocused(timeout: timeout).map { ($0.node, $0.pid) }
            },
            targetPID: pid,
            ownPID: ownPID
        )?.element
    }

    /// Build a non-spinning waiter closure over `watcher` that advances its
    /// observed sequence after every wakeup so an early event while focus is
    /// still `nil` never causes a busy spin-loop.
    static func makeWatcherWaiter(
        watcher: AXUIWatcher?,
        pid: pid_t,
        fallbackSleep: @escaping (TimeInterval) -> Void = { Thread.sleep(forTimeInterval: $0) }
    ) -> (TimeInterval) -> Bool {
        var seq = watcher?.currentSequence ?? 0
        return { slice in
            if let watcher, watcher.watchedPID == pid {
                let woke = watcher.waitForFocusChange(since: seq, timeout: slice)
                seq = watcher.currentSequence
                return woke
            }
            fallbackSleep(slice)
            return false
        }
    }

    /// Same as `focusedNode`, plus a bounded event-driven wait (up to `budget`,
    /// default 120 ms) when focus is transiently `nil` mid-transition.
    public static func focusedNodeWithSettle(
        pid: pid_t,
        watcher: AXUIWatcher?,
        budget: TimeInterval = AXFocusResolution.defaultNilRetryBudget,
        timeout: Float = 0.1,
        ownPID: pid_t = ProcessInfo.processInfo.processIdentifier
    ) -> AXNode? {
        guard pid > 0, pid != ownPID else { return nil }
        let app = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(app.element, timeout)
        let waitNext = makeWatcherWaiter(watcher: watcher, pid: pid)
        return AXFocusResolution.resolveWithSettle(
            targetPID: pid,
            ownPID: ownPID,
            budget: budget,
            now: { ProcessInfo.processInfo.systemUptime },
            waitNext: waitNext,
            appFocus: { app.focused },
            systemWideFocus: {
                systemWideFocused(timeout: timeout).map { ($0.node, $0.pid) }
            }
        )?.element
    }
}
