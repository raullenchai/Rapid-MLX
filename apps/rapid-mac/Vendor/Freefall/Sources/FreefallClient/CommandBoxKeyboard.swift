import Foundation

/// Whether Freefall's command box has the keyboard. The box opens as a
/// non-activating panel (as Spotlight does): it takes key events without
/// making Freefall the active app, so "Freefall is the app in front" no
/// longer covers every case where Drive keys would reach Freefall. The app
/// sets it on the main thread when the box becomes or stops being the key
/// window; the executor reads it on its own queue.
public final class CommandBoxKeyboard: @unchecked Sendable {
    public static let shared = CommandBoxKeyboard()
    private let lock = NSLock()
    private var value = false

    public init() {}

    public var held: Bool {
        get { lock.lock(); defer { lock.unlock() }; return value }
        set { lock.lock(); value = newValue; lock.unlock() }
    }
}
