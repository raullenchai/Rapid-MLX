import CoreGraphics
import Foundation

/// Freefall's own windows as the drive-mode click check sees them. AppKit
/// state lives on the main thread, but commands run on the input queue, and
/// `ClientSession.halt` waits on that queue from main, so the check cannot
/// ask main. The overlay publishes here instead and the check reads a copy.
public enum OwnWindows {
    private static let lock = NSLock()
    private static var clickThrough: Set<Int> = []
    private static var takingClicks: [String: [CGRect]] = [:]

    /// Record whether window `number` ignores mouse events right now.
    public static func set(_ number: Int, ignoresMouseEvents: Bool) {
        guard number > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        if ignoresMouseEvents { clickThrough.insert(number) } else { clickThrough.remove(number) }
    }

    /// Parts of click-through windows that still take clicks (Quartz global
    /// points), e.g. the overlay's pill, which turns mouse events on as soon
    /// as the pointer reaches it. Each `source` (the pill, the drawings)
    /// keeps its own list.
    public static func setTakingClicks(_ rects: [CGRect], source: String = "pill", kind: String? = nil) {
        lock.lock()
        defer { lock.unlock() }
        takingClicks[source] = rects
        takingKinds[source] = kind ?? source
    }

    /// What each click-taking source is right now ("pill", "confirmation
    /// pill", "answer card"), for a refusal that names the window.
    private static var takingKinds: [String: String] = [:]
    /// What each of Freefall's windows is, by window number ("command box",
    /// "overlay", "draw layer").
    private static var kinds: [Int: String] = [:]

    public static func setKind(_ number: Int, _ kind: String) {
        guard number > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        kinds[number] = kind
    }

    public static func kind(of number: Int) -> String? {
        lock.lock()
        defer { lock.unlock() }
        return kinds[number]
    }

    /// The kind of the click-taking part of a Freefall window at a global
    /// point, or nil when none is there.
    public static func takingClicksKind(at p: CGPoint) -> String? {
        lock.lock()
        defer { lock.unlock() }
        for source in takingClicks.keys.sorted() where takingClicks[source]?.contains(where: { $0.contains(p) }) == true {
            return takingKinds[source] ?? source
        }
        return nil
    }

    private static var yieldUntil = 0.0

    /// Freefall is about to click: for a moment the status pill lets clicks
    /// through, so it never blocks or takes Freefall's own. A confirmation
    /// pill does not yield.
    public static func yieldPill(for seconds: Double = 0.4) {
        lock.lock()
        defer { lock.unlock() }
        yieldUntil = ProcessInfo.processInfo.systemUptime + seconds
    }

    public static var pillYields: Bool {
        lock.lock()
        defer { lock.unlock() }
        return ProcessInfo.processInfo.systemUptime < yieldUntil
    }

    public static func snapshot() -> (clickThrough: Set<Int>, takingClicks: [CGRect]) {
        lock.lock()
        defer { lock.unlock() }
        return (clickThrough, takingClicks.keys.sorted().flatMap { takingClicks[$0] ?? [] })
    }

    /// The drawing layer's windows and whether frames may show them
    /// (Settings > Drawings: "Let the model see its drawings"). Read by the
    /// capture filter.
    private static var drawWindows: [UInt32] = []
    private static var drawVisible = true

    public static func setDrawWindows(_ ids: [UInt32], visible: Bool) {
        lock.lock()
        defer { lock.unlock() }
        drawWindows = ids
        drawVisible = visible
    }

    public static func drawLayer() -> (ids: [UInt32], visible: Bool) {
        lock.lock()
        defer { lock.unlock() }
        return (drawWindows, drawVisible)
    }
}
