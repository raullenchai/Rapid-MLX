import ApplicationServices
import Foundation

/// Accessibility notification categories watched for event-driven settle.
public enum AXUIEventKind: String, Equatable, Sendable, CaseIterable {
    case focusedElementChanged
    case focusedWindowChanged
    case windowCreated
    case sheetCreated
    case valueChanged

    var axNotification: String {
        switch self {
        case .focusedElementChanged: return kAXFocusedUIElementChangedNotification
        case .focusedWindowChanged: return kAXFocusedWindowChangedNotification
        case .windowCreated: return kAXWindowCreatedNotification
        case .sheetCreated: return kAXSheetCreatedNotification
        case .valueChanged: return kAXValueChangedNotification
        }
    }

    init?(axNotification name: String) {
        switch name {
        case kAXFocusedUIElementChangedNotification: self = .focusedElementChanged
        case kAXFocusedWindowChangedNotification: self = .focusedWindowChanged
        case kAXWindowCreatedNotification: self = .windowCreated
        case kAXSheetCreatedNotification: self = .sheetCreated
        case kAXValueChangedNotification: self = .valueChanged
        default: return nil
        }
    }

    /// Notifications that signal a focus, window, or modal transition.
    var isFocusOrWindowChange: Bool {
        switch self {
        case .focusedElementChanged, .focusedWindowChanged, .windowCreated, .sheetCreated:
            return true
        case .valueChanged:
            return false
        }
    }

    /// Notifications indicating a new sheet or window is appearing and may animate in.
    var isOpeningContainer: Bool {
        self == .sheetCreated || self == .windowCreated
    }
}

/// One accessibility event emitted by an observed process.
public struct AXUIEvent: Equatable, Sendable {
    public let kind: AXUIEventKind
    public let pid: pid_t
    public let timestamp: Double
    public let sequence: UInt64

    public init(kind: AXUIEventKind, pid: pid_t, timestamp: Double, sequence: UInt64) {
        self.kind = kind
        self.pid = pid
        self.timestamp = timestamp
        self.sequence = sequence
    }
}

/// Result of evaluating whether post-action UI state has settled.
public enum AXSettleDecision: Equatable, Sendable {
    case settled(waited: Double, reason: String)
    case wait(until: Double, reason: String)

    public var isSettled: Bool {
        if case .settled = self { return true }
        return false
    }
}

/// Pure, clock-injected settle decision rules over AXObserver events.
///
/// Finishes early once the target app emits a focus or value change and goes
/// quiet for `quietWindow`, saving fixed timer sleeps, while extending the wait
/// through `sheetGraceWindow` whenever a sheet or window was just created so
/// dialogs and sheets finish animating before the next step acts.
public enum AXSettlePolicy {
    public static let defaultQuietWindow: Double = 0.05
    public static let defaultSheetGraceWindow: Double = 0.25
    public static let defaultMaxWait: Double = 0.35

    public static func evaluate(
        actionAt: Double,
        now: Double,
        events: [AXUIEvent],
        quietWindow: Double = defaultQuietWindow,
        sheetGraceWindow: Double = defaultSheetGraceWindow,
        maxWait: Double = defaultMaxWait
    ) -> AXSettleDecision {
        let elapsed = max(0, now - actionAt)
        let deadline = actionAt + max(0, maxWait)
        if now >= deadline {
            return .settled(waited: elapsed, reason: "timeout")
        }
        let recent = events.filter { $0.timestamp >= actionAt }
        guard let latest = recent.max(by: { $0.timestamp < $1.timestamp }) else {
            return .wait(until: deadline, reason: "awaiting_event")
        }
        // A newly created sheet or window must get its full grace window even
        // if focus already moved into it, so dialogs finish animating in.
        if let opening = recent.filter({ $0.kind.isOpeningContainer }).max(by: { $0.timestamp < $1.timestamp }) {
            let graceEnd = opening.timestamp + max(0, sheetGraceWindow)
            let quietEnd = latest.timestamp + max(0, quietWindow)
            let holdUntil = max(graceEnd, quietEnd)
            if now < holdUntil {
                let reason = opening.kind == .sheetCreated ? "sheet_opening" : "window_opening"
                return .wait(until: min(deadline, holdUntil), reason: reason)
            }
            let reason = opening.kind == .sheetCreated ? "sheet_settled" : "window_settled"
            return .settled(waited: elapsed, reason: reason)
        }
        let quietEnd = latest.timestamp + max(0, quietWindow)
        if now < quietEnd {
            return .wait(until: min(deadline, quietEnd), reason: "settling")
        }
        let reason = latest.kind == .valueChanged ? "value_settled" : "focus_settled"
        return .settled(waited: elapsed, reason: reason)
    }
}

/// Weak indirection box retained by the active `AXObserver` registration and
/// released ONLY after unconditional notification + runloop source teardown.
final class WeakWatcherBox: @unchecked Sendable {
    weak var watcher: AXUIWatcher?
    init(_ watcher: AXUIWatcher) { self.watcher = watcher }
}

/// Run-loop-owned observer registration state. Held strongly by the runloop
/// teardown block so `AXObserverRemoveNotification`, `CFRunLoopRemoveSource`,
/// and `refconBox.release()` ALWAYS execute even if `AXUIWatcher` has already
/// deallocated.
final class AXObserverState: @unchecked Sendable {
    private let lock = NSLock()
    var observer: AXObserver?
    var observedApp: AXUIElement?
    var observedSource: CFRunLoopSource?
    var refconBox: Unmanaged<WeakWatcherBox>?
    private var _teardownCount = 0

    var teardownCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _teardownCount
    }

    func install(for pid: pid_t?, watcher: AXUIWatcher, on rl: CFRunLoop) {
        teardown(on: rl)
        guard let pid, pid > 0 else { return }
        var obs: AXObserver?
        let err = AXObserverCreate(pid, axWatcherCallback, &obs)
        guard err == .success, let obs else { return }
        let app = AXUIElementCreateApplication(pid)
        let retained = Unmanaged.passRetained(WeakWatcherBox(watcher))
        let refcon = retained.toOpaque()
        var registered = 0
        for kind in AXUIWatcher.watchedNotifications {
            let addErr = AXObserverAddNotification(obs, app, kind.axNotification as CFString, refcon)
            if addErr == .success || addErr == .notificationAlreadyRegistered {
                registered += 1
            }
        }
        guard registered > 0 else {
            retained.release()
            return
        }
        let source = AXObserverGetRunLoopSource(obs)
        CFRunLoopAddSource(rl, source, .defaultMode)
        observer = obs
        observedApp = app
        observedSource = source
        refconBox = retained
    }

    /// Unconditionally remove all AX notifications and the runloop source
    /// BEFORE releasing the retained `WeakWatcherBox` refcon.
    func teardown(on rl: CFRunLoop) {
        let hadRegistration = observer != nil || observedSource != nil || refconBox != nil
        if let obs = observer, let app = observedApp {
            for kind in AXUIWatcher.watchedNotifications {
                AXObserverRemoveNotification(obs, app, kind.axNotification as CFString)
            }
        }
        if let src = observedSource {
            CFRunLoopRemoveSource(rl, src, .defaultMode)
        }
        observer = nil
        observedApp = nil
        observedSource = nil
        if let box = refconBox {
            box.release()
            refconBox = nil
        }
        if hadRegistration {
            lock.lock()
            _teardownCount += 1
            lock.unlock()
        }
    }
}

/// Lightweight, thread-safe macOS `AXObserver` watcher for one target process.
///
/// Runs its `CFRunLoopSource` on a dedicated low-overhead thread so AX
/// notifications arrive immediately without waiting on main-thread timers or
/// blocking the serial executor queue. Exposes `NSCondition`-based waits for
/// zero-busy-wait event wakeup and synthetic event injection for unit tests.
public final class AXUIWatcher: @unchecked Sendable {
    public static let watchedNotifications: [AXUIEventKind] = AXUIEventKind.allCases

    private let condition = NSCondition()
    private var _watchedPID: pid_t?
    private var _sequence: UInt64 = 0
    private var _events: [AXUIEvent] = []
    private var _stopped = false

    private var thread: Thread?
    private var runLoop: CFRunLoop?
    let observerState = AXObserverState()
    private var runLoopReady = DispatchSemaphore(value: 0)
    /// Test hook called on the runloop thread right after teardown finishes.
    var onRunLoopExited: (() -> Void)?

    /// Monotonic clock seam for deterministic tests.
    public var now: () -> Double = { ProcessInfo.processInfo.systemUptime }
    /// Called outside the internal lock whenever an AX notification arrives.
    public var onEvent: ((AXUIEvent) -> Void)?

    private static let maxRetainedEvents = 64

    public init() {}

    deinit {
        stop()
    }

    public var watchedPID: pid_t? {
        condition.lock()
        defer { condition.unlock() }
        return _watchedPID
    }

    public var currentSequence: UInt64 {
        condition.lock()
        defer { condition.unlock() }
        return _sequence
    }

    /// Timestamp of the most recent sheet or window creation event, if any.
    public var lastOpeningEventAt: Double? {
        condition.lock()
        defer { condition.unlock() }
        return _events.last(where: { $0.kind.isOpeningContainer })?.timestamp
    }

    /// Start or switch watching to `pid`. Passing `nil` detaches the current
    /// observer without stopping the watcher permanently. Safe from any thread.
    public func watch(pid: pid_t?) {
        let own = ProcessInfo.processInfo.processIdentifier
        let target: pid_t? = (pid != nil && pid != own && pid! > 0) ? pid : nil
        condition.lock()
        if _stopped {
            condition.unlock()
            return
        }
        if _watchedPID == target {
            condition.unlock()
            return
        }
        _watchedPID = target
        condition.unlock()

        guard AXPermission.trusted else { return }
        ensureRunLoop()
        guard let rl = currentRunLoop() else { return }
        let state = observerState
        CFRunLoopPerformBlock(rl, CFRunLoopMode.defaultMode.rawValue) { [weak self] in
            guard let self else {
                state.teardown(on: rl)
                return
            }
            state.install(for: target, watcher: self, on: rl)
        }
        CFRunLoopWakeUp(rl)
    }

    /// Stop watching, unconditionally remove all AX notifications and release
    /// the retained refcon box on the runloop thread, then stop the runloop.
    public func stop() {
        condition.lock()
        _stopped = true
        _watchedPID = nil
        let rl = runLoop
        condition.broadcast()
        condition.unlock()

        if let rl {
            let state = observerState
            CFRunLoopPerformBlock(rl, CFRunLoopMode.defaultMode.rawValue) {
                state.teardown(on: rl)
                CFRunLoopStop(rl)
            }
            CFRunLoopWakeUp(rl)
        }
    }

    /// Inject an event directly (used by unit tests without Accessibility grant).
    public func recordSyntheticEvent(_ kind: AXUIEventKind, pid: pid_t = 0, at timestamp: Double? = nil) {
        record(kind: kind, pid: pid, at: timestamp ?? now())
    }

    /// Snapshot recent events since `sinceTimestamp`.
    public func recentEvents(since timestamp: Double = 0) -> [AXUIEvent] {
        condition.lock()
        defer { condition.unlock() }
        return _events.filter { $0.timestamp >= timestamp }
    }

    /// Block the calling thread until a focus/window/sheet AX event arrives
    /// with `sequence > sinceSequence`, or until `timeout` elapses.
    @discardableResult
    public func waitForFocusChange(since sequence: UInt64, timeout: TimeInterval) -> Bool {
        guard timeout > 0 else { return false }
        let deadline = Date().addingTimeInterval(timeout)
        condition.lock()
        defer { condition.unlock() }
        while !_stopped {
            if _events.contains(where: { $0.sequence > sequence && $0.kind.isFocusOrWindowChange }) {
                return true
            }
            if !condition.wait(until: deadline) {
                return _events.contains(where: { $0.sequence > sequence && $0.kind.isFocusOrWindowChange })
            }
        }
        return false
    }

    /// Wait using `AXSettlePolicy` until post-action UI events settle or
    /// `maxWait` expires. Returns early on focus/value settle, while extending
    /// through `sheetGraceWindow` whenever a sheet or window was just created.
    public func waitForSettle(
        actionAt: Double? = nil,
        quietWindow: Double = AXSettlePolicy.defaultQuietWindow,
        sheetGraceWindow: Double = AXSettlePolicy.defaultSheetGraceWindow,
        maxWait: Double = AXSettlePolicy.defaultMaxWait
    ) -> AXSettleDecision {
        let start = actionAt ?? now()
        condition.lock()
        defer { condition.unlock() }
        while !_stopped {
            let t = now()
            let decision = AXSettlePolicy.evaluate(
                actionAt: start,
                now: t,
                events: _events,
                quietWindow: quietWindow,
                sheetGraceWindow: sheetGraceWindow,
                maxWait: maxWait
            )
            switch decision {
            case .settled:
                return decision
            case .wait(let until, _):
                let sleepFor = max(0.001, until - t)
                _ = condition.wait(until: Date().addingTimeInterval(sleepFor))
            }
        }
        return .settled(waited: max(0, now() - start), reason: "stopped")
    }

    // MARK: - Internal observer lifecycle

    private func record(kind: AXUIEventKind, pid: pid_t, at timestamp: Double) {
        let event: AXUIEvent
        let handler: ((AXUIEvent) -> Void)?
        condition.lock()
        _sequence &+= 1
        event = AXUIEvent(kind: kind, pid: pid, timestamp: timestamp, sequence: _sequence)
        _events.append(event)
        if _events.count > Self.maxRetainedEvents {
            _events.removeFirst(_events.count - Self.maxRetainedEvents)
        }
        handler = onEvent
        condition.broadcast()
        condition.unlock()
        handler?(event)
    }

    private func currentRunLoop() -> CFRunLoop? {
        condition.lock()
        defer { condition.unlock() }
        return runLoop
    }

    func ensureRunLoop() {
        condition.lock()
        if runLoop != nil || thread != nil || _stopped {
            condition.unlock()
            return
        }
        let sem = DispatchSemaphore(value: 0)
        runLoopReady = sem
        let state = observerState
        let onExit = onRunLoopExited
        let t = Thread { [weak self] in
            guard let rl = CFRunLoopGetCurrent() else { sem.signal(); return }
            // Keep the run loop alive until stop() is called.
            var ctx = CFRunLoopSourceContext()
            let keepAlive = CFRunLoopSourceCreate(kCFAllocatorDefault, 0, &ctx)
            if let keepAlive { CFRunLoopAddSource(rl, keepAlive, .defaultMode) }
            var alreadyStopped = true
            if let self {
                self.condition.lock()
                self.runLoop = rl
                alreadyStopped = self._stopped
                self.condition.unlock()
            }
            sem.signal()
            if !alreadyStopped {
                CFRunLoopRun()
            }
            // Guarantee teardown even if stop() raced install or deinit fired.
            state.teardown(on: rl)
            if let keepAlive { CFRunLoopRemoveSource(rl, keepAlive, .defaultMode) }
            onExit?()
        }
        t.name = "freefall.ax.observer"
        t.qualityOfService = .userInteractive
        thread = t
        condition.unlock()
        t.start()
        _ = sem.wait(timeout: .now() + 1.0)
    }

    fileprivate func handleCallback(element: AXUIElement, notification: String) {
        guard let kind = AXUIEventKind(axNotification: notification) else { return }
        var pid: pid_t = 0
        AXUIElementGetPid(element, &pid)
        let resolvedPID = pid > 0 ? pid : (watchedPID ?? 0)
        record(kind: kind, pid: resolvedPID, at: now())
    }
}

func axWatcherCallback(
    _ observer: AXObserver,
    _ element: AXUIElement,
    _ notification: CFString,
    _ refcon: UnsafeMutableRawPointer?
) {
    guard let refcon else { return }
    let box = Unmanaged<WeakWatcherBox>.fromOpaque(refcon).takeUnretainedValue()
    guard let watcher = box.watcher else { return }
    watcher.handleCallback(element: element, notification: notification as String)
}
