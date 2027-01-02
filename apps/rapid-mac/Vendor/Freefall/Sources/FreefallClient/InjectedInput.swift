import CoreGraphics
import AppKit
import Foundation
import FreefallCore

/// Input Freefall posts itself, so nothing it posts can answer its own
/// question (the confirmation pill): events carry `Freefall.eventTag`, and
/// the executor marks the time it spends acting, plus a short grace for
/// events still in flight once it returns.
public final class InjectedInput: @unchecked Sendable {
    public static let shared = InjectedInput()
    /// Seconds after the executor returns during which input still counts as its own.
    public static let grace = 0.3

    var clock: () -> Double = { ProcessInfo.processInfo.systemUptime }
    private let lock = NSLock()
    private var active = 0
    private var lastEnd = -Double.infinity

    public init() {}

    public func begin() {
        lock.lock()
        active += 1
        lock.unlock()
    }

    public func end() {
        lock.lock()
        active = max(0, active - 1)
        lastEnd = clock()
        lock.unlock()
    }

    /// The executor is acting, or stopped less than `grace` seconds ago.
    public var posting: Bool {
        lock.lock()
        defer { lock.unlock() }
        return active > 0 || clock() - lastEnd < Self.grace
    }

    /// An event Freefall posted (kCGEventSourceUserData is its tag).
    /// Key and button events a Freefall window must never act on: input
    /// Freefall posted itself (the agent cannot answer its own question or
    /// press its own controls). Every Freefall panel drops them in sendEvent.
    public static let inputTypes: Set<NSEvent.EventType> = [
        .keyDown, .keyUp, .flagsChanged, .leftMouseDown, .leftMouseUp, .rightMouseDown, .rightMouseUp,
        .otherMouseDown, .otherMouseUp,
    ]

    public static func dropsAtOwnWindow(_ type: NSEvent.EventType, _ event: CGEvent?) -> Bool {
        inputTypes.contains(type) && isOurs(event)
    }

    public static func isOurs(_ event: CGEvent?) -> Bool {
        event?.getIntegerValueField(.eventSourceUserData) == Freefall.eventTag
    }
}
