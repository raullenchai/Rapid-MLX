import CoreGraphics
import Foundation
import FreefallCore

/// Listen-only CGEventTap: tells the session when the user touches the mouse
/// or keyboard (stop, NACK) and when Esc is pressed twice (stop everything).
/// It never modifies or blocks events. Events Freefall posts carry
/// `Freefall.eventTag` and are ignored.
public final class UserInputTap {
    public var onDecision: ((InputArbiter.Decision, ObservedInput) -> Void)?
    /// Every Esc the user presses (not ours): stops speech and clears ink.
    public var onEscape: (() -> Void)?
    /// Whether the session is planning or running a command the user can interrupt.
    public var agentBusy: () -> Bool = { false }
    public private(set) var arbiter = InputArbiter()
    public private(set) var error: String?
    let clock: SessionClock
    var tap: CFMachPort?
    var source: CFRunLoopSource?
    /// The system calls behind `start`; tests replace them (no permission needed).
    var createTap: (CGEventTapCallBack, UnsafeMutableRawPointer) -> CFMachPort? = {
        CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
                          eventsOfInterest: UserInputTap.mask, callback: $0, userInfo: $1)
    }
    var isEnabled: (CFMachPort) -> Bool = { CGEvent.tapIsEnabled(tap: $0) }

    public init(clock: SessionClock) { self.clock = clock }

    /// Input Monitoring. macOS lists an app under Privacy & Security > Input
    /// Monitoring only once it has asked: when the preflight says no, ask
    /// (CGRequestListenEventAccess, which may show the prompt). True when
    /// listening is allowed now.
    @discardableResult
    public static func ensureListenAccess(preflight: () -> Bool = { CGPreflightListenEventAccess() },
                                          request: () -> Bool = { CGRequestListenEventAccess() }) -> Bool {
        preflight() || request()
    }

    public static let mask: CGEventMask = {
        let types: [CGEventType] = [.keyDown, .keyUp, .flagsChanged, .leftMouseDown, .rightMouseDown, .otherMouseDown,
                                    .leftMouseUp, .mouseMoved, .leftMouseDragged, .rightMouseDragged, .scrollWheel]
        return types.reduce(CGEventMask(0)) { $0 | (CGEventMask(1) << $1.rawValue) }
    }()

    /// Reduce a CGEvent to what the arbiter needs. Pure; tests feed synthetic events.
    public static func observe(_ type: CGEventType, _ event: CGEvent, time: Double) -> ObservedInput? {
        let kind: ObservedInput.Kind
        switch type {
        case .keyDown: kind = .keyDown
        case .keyUp: kind = .keyUp
        case .flagsChanged: kind = .flagsChanged
        case .leftMouseDown, .rightMouseDown, .otherMouseDown: kind = .mouseDown
        case .leftMouseUp, .rightMouseUp, .otherMouseUp: kind = .mouseUp
        case .mouseMoved: kind = .mouseMove
        case .leftMouseDragged, .rightMouseDragged, .otherMouseDragged: kind = .mouseDrag
        case .scrollWheel: kind = .scroll
        default: return nil
        }
        let isKey = kind == .keyDown || kind == .keyUp || kind == .flagsChanged
        let code = (kind == .keyDown || kind == .keyUp) ? UInt16(event.getIntegerValueField(.keyboardEventKeycode)) : nil
        let p = isKey ? nil : Optional(event.location)
        let flags = kind == .flagsChanged ? Optional(event.flags.rawValue & modifierMask) : nil
        return ObservedInput(kind: kind, keyCode: code, userData: event.getIntegerValueField(.eventSourceUserData), time: time,
                             x: p.map { Double($0.x) }, y: p.map { Double($0.y) }, flags: flags)
    }

    /// The device-independent modifier bits: caps lock, shift, control,
    /// option, command and fn. Side (left/right) and coalescing bits are left
    /// out, so a remapper's virtual keyboard reporting the same modifiers
    /// counts as the same state (#371).
    public static let modifierMask: UInt64 = (CGEventFlags.maskAlphaShift.rawValue | CGEventFlags.maskShift.rawValue
        | CGEventFlags.maskControl.rawValue | CGEventFlags.maskAlternate.rawValue | CGEventFlags.maskCommand.rawValue
        | CGEventFlags.maskSecondaryFn.rawValue)

    /// How much pointer motion counts as the user taking over.
    public var tolerance: PointerTolerance = .standard {
        didSet { arbiter.apply(tolerance) }
    }

    /// Feed one event through the arbiter (also used by tests).
    @discardableResult
    public func handle(_ input: ObservedInput) -> InputArbiter.Decision {
        if input.kind == .keyDown, input.keyCode == 53, !input.isOurs { onEscape?() }
        let d = arbiter.observe(input, agentBusy: agentBusy())
        if d != .ignore { onDecision?(d, input) }
        return d
    }

    public func resetKillSwitch() { arbiter.killSwitch.reset() }

    /// Install on the main run loop. Needs Accessibility or Input Monitoring;
    /// returns false (and sets `error`) when the system refuses.
    @discardableResult
    public func start() -> Bool {
        let ref = Unmanaged.passUnretained(self).toOpaque()
        let cb: CGEventTapCallBack = { _, type, event, refcon in
            guard let refcon else { return Unmanaged.passUnretained(event) }
            let me = Unmanaged<UserInputTap>.fromOpaque(refcon).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                if let t = me.tap { CGEvent.tapEnable(tap: t, enable: true) }
            } else if let o = UserInputTap.observe(type, event, time: me.clock.now()) {
                me.handle(o)
            }
            return Unmanaged.passUnretained(event)
        }
        guard let t = createTap(cb, ref) else {
            error = "cannot create the input tap (grant Accessibility or Input Monitoring)"
            return false
        }
        tap = t
        source = CFMachPortCreateRunLoopSource(nil, t, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: t, enable: true)
        // Without permission macOS can return a tap that stays disabled: it
        // would hear no Esc and no takeover, so it counts as no tap.
        guard isEnabled(t) else {
            stop()
            CFMachPortInvalidate(t)
            error = "macOS keeps the input tap disabled (grant Input Monitoring to this copy of Freefall, then reopen it)"
            return false
        }
        error = nil
        return true
    }

    public func stop() {
        if let t = tap { CGEvent.tapEnable(tap: t, enable: false) }
        if let s = source { CFRunLoopRemoveSource(CFRunLoopGetMain(), s, .commonModes) }
        tap = nil
        source = nil
    }
}
