import AppKit
import FreefallCore
import SwiftUI

/// Every drawing on screen (docs/draw.md). Main thread only.
public final class DrawingStore: ObservableObject {
    @Published public private(set) var board = DrawBoard()
    @Published public private(set) var now: Double = 0
    /// The drawing under the pointer (shows its close button).
    @Published public var hover: String?
    /// The user turned drawing off: new lines are refused with draw_paused.
    @Published public private(set) var paused = false
    /// Card and answer frames as laid out (global points), for clicks.
    public var cardFrames: [String: CGRect] = [:]
    /// Elements drawings follow (`box #N`), re-read by the tracker.
    var elements: [String: AXNode] = [:]
    /// What the brain should hear: cleared, dismissed, moved, paused.
    public var onEvent: ((DrawEvent) -> Void)?

    public init() {}

    public var items: [DrawItem] { board.items }

    /// Add a drawing. Throws `draw_limit` (too many kept or on screen) or `draw_paused`.
    public func add(_ item: DrawItem, element: AXNode? = nil) throws {
        if paused { throw DrawError.limit("draw_paused: the user turned drawing off") }
        let evicted = try board.add(item)
        for id in evicted { forget(id) }
        if let element { elements[item.id] = element }
        now = BuddyModel.now
    }

    func forget(_ id: String) {
        elements[id] = nil
        cardFrames[id] = nil
        lastMoved[id] = nil
        if hover == id { hover = nil }
    }

    /// `erase @id`: true when there was one.
    @discardableResult
    public func erase(name: String) -> Bool {
        guard let it = board.erase(name: name) else { return false }
        forget(it.id)
        return true
    }

    /// `erase X Y W H` (global points).
    @discardableResult
    public func erase(touching r: CGRect) -> Int {
        let gone = board.erase(touching: r)
        gone.forEach { forget($0.id) }
        return gone.count
    }

    /// `clear` (the model) or Esc and the menu (the user, who the brain hears about).
    public func clear(byUser: Bool) {
        let names = board.items.compactMap(\.name)
        guard board.clear() > 0 else { return }
        elements.removeAll()
        cardFrames.removeAll()
        lastMoved.removeAll()
        hover = nil
        if byUser { onEvent?(DrawEvent(kind: .cleared, ids: names, byUser: true)) }
    }

    /// A click on a drawing, its close button or "Erase this drawing".
    public func dismiss(id: String, byUser: Bool = true) {
        guard let it = board.dismiss(id: id) else { return }
        forget(id)
        onEvent?(DrawEvent(kind: .dismissed, ids: it.name.map { [$0] } ?? [], byUser: byUser))
    }

    /// "Erase drawings in this window", or the window closed.
    public func dismiss(window: UInt32, byUser: Bool) {
        let gone = board.dismiss(window: window)
        guard !gone.isEmpty else { return }
        gone.forEach { forget($0.id) }
        onEvent?(DrawEvent(kind: .dismissed, ids: gone.compactMap(\.name), byUser: byUser))
    }

    public func setPaused(_ on: Bool) {
        guard on != paused else { return }
        paused = on
        if on { clear(byUser: false) }
        onEvent?(DrawEvent(kind: on ? .paused : .resumed, byUser: true))
    }

    /// Drawings that moved and when they last did (item id -> time). The
    /// brain hears one `moved` per drawing once it has stood still for
    /// `settle` seconds, not one per tracker tick while a window is dragged.
    var lastMoved: [String: Double] = [:]
    static let settle = 0.5

    /// Move a window's drawings with it (dx, dy in points).
    func move(window: UInt32, dx: Double, dy: Double, at t: Double = BuddyModel.now) {
        for id in board.move(window: window, dx: dx, dy: dy) { lastMoved[id] = t }
    }

    func setPlace(id: String, _ place: DrawPlacement, at t: Double = BuddyModel.now) {
        board.setPlace(id: id, place)
        lastMoved[id] = t
    }

    /// Tell the brain about drawings that moved and have now settled: one
    /// event for the named ones (each id once) and one for unnamed ones.
    func settleMoves(at t: Double) {
        guard !lastMoved.isEmpty else { return }
        let live = Set(board.items.map(\.id))
        var settled: [String] = []
        for (id, when) in lastMoved where !live.contains(id) || t - when >= Self.settle {
            lastMoved[id] = nil
            if live.contains(id) { settled.append(id) }
        }
        guard !settled.isEmpty else { return }
        let items = board.items.filter { settled.contains($0.id) }
        let names = items.compactMap(\.name)
        if !names.isEmpty { onEvent?(DrawEvent(kind: .moved, ids: names, byUser: false)) }
        if items.contains(where: { $0.name == nil }) { onEvent?(DrawEvent(kind: .moved, byUser: false)) }
    }

    /// One frame: advance the clock, drop faded drawings.
    func tick(_ t: Double) {
        settleMoves(at: t)
        guard !board.items.isEmpty else { return }
        let before = board.items.count
        board.expire(at: t)
        if board.items.count != before {
            let ids = Set(board.items.map(\.id))
            for k in Array(elements.keys) where !ids.contains(k) { elements[k] = nil }
            for k in Array(cardFrames.keys) where !ids.contains(k) { cardFrames[k] = nil }
        }
        now = t
    }
}

/// What is under a point on the drawing layer.
enum DrawHit: Equatable {
    case shape(String)
    case close(String)
    case card(String)

    var id: String {
        switch self {
        case .shape(let i), .close(let i), .card(let i): return i
        }
    }
}

enum DrawHitTest {
    /// Topmost first. Cards take the whole card; shapes only their outline
    /// (a 12 pt band), label, badge or close button, so the inside of a box
    /// stays click-through for the app under it.
    static func hit(_ p: CGPoint, items: [DrawItem], cards: [String: CGRect], hover: String?, time: Double,
                    bounds: (CGPoint) -> CGRect?) -> DrawHit? {
        if let h = hover, let it = items.first(where: { $0.id == h }), !it.isCard,
           DrawMetrics.closeRect(for: it).insetBy(dx: -3, dy: -3).contains(p) {
            return .close(h)
        }
        for it in items.reversed() where it.opacity(at: time) > 0.3 {
            if it.isCard {
                if let r = cards[it.id], r.contains(p) { return .card(it.id) }
                continue
            }
            if solids(it, bounds: bounds(it.place.anchor)).contains(where: { $0.contains(p) }) { return .shape(it.id) }
            if let path = it.path {
                let band = path.cgPath.copy(strokingWithWidth: max(12, it.lineWidth + 8), lineCap: .round, lineJoin: .round,
                                            miterLimit: 4)
                if band.contains(p) { return .shape(it.id) }
            }
        }
        return nil
    }

    static func solids(_ it: DrawItem, bounds: CGRect?) -> [CGRect] {
        let a = it.place.anchor
        switch it.spec.shape {
        case .step:
            var out = [CGRect(x: a.x - 13, y: a.y - 13, width: 26, height: 26)]
            if let l = it.spec.text, !l.isEmpty {
                var at = DrawMetrics.labelAnchor(for: it, bounds: bounds)
                if it.spec.icon != nil { at.x += 9 }
                out.append(DrawMetrics.labelRect(l, icon: it.spec.icon, at: at))
            }
            return out
        case .label:
            return [DrawMetrics.labelRect(it.spec.text ?? "", icon: it.spec.icon, at: a)]
        case .text:
            let s = DrawMetrics.textSize(it.spec.text ?? "", font: DrawMetrics.textFont)
            return [CGRect(x: a.x, y: a.y - s.height / 2, width: s.width + DrawMetrics.markSpan, height: s.height)]
        default:
            if let l = it.spec.text, !l.isEmpty {
                return [DrawMetrics.labelRect(l, icon: nil, at: DrawMetrics.labelAnchor(for: it, bounds: bounds))]
            }
            return []
        }
    }
}

/// One transparent, click-through panel per display for the drawings: above
/// normal and full-screen windows (one level under the companion), on every
/// Space, never key or main, never activating Freefall. It takes mouse
/// events only while the pointer is on a drawing.
final class DrawPanel: NSPanel {
    let display: DisplayGeometry
    weak var controller: DrawOverlayController?

    init(display d: DisplayGeometry, mainHeight: Double) {
        display = d
        let frame = OverlayGeometry.appKitFrame(of: d, mainHeight: mainHeight)
        super.init(contentRect: frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        level = NSWindow.Level(rawValue: NSWindow.Level.screenSaver.rawValue - 1)
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        ignoresMouseEvents = true
        isReleasedWhenClosed = false
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        isMovable = false
        collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary, .ignoresCycle]
        setFrame(frame, display: false)
    }

    override var canBecomeKey: Bool { false }
    override var canBecomeMain: Bool { false }
    override var ignoresMouseEvents: Bool {
        didSet {
            OwnWindows.set(windowNumber, ignoresMouseEvents: ignoresMouseEvents)
            OwnWindows.setKind(windowNumber, "draw layer")
        }
    }

    override func sendEvent(_ event: NSEvent) {
        if controller?.handle(event, in: self) == true { return }
        super.sendEvent(event)
    }
}

/// Hosting view that takes the first click (the panel is never key).
final class FirstClickHostingView<V: View>: NSHostingView<V> {
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

/// Owns the drawing panels, steps them with the companion's 60 Hz timer,
/// routes clicks, follows windows and elements, and tells capture which
/// windows are the drawing layer.
public final class DrawOverlayController {
    public let store: DrawingStore
    var panels: [DrawPanel] = []
    var displays: [DisplayGeometry] = []
    var lastTrack: Double = 0
    var windowOrigins: [UInt32: CGPoint] = [:]
    var elementFrames: [String: CGRect] = [:]
    var tracking = false
    let trackQueue = DispatchQueue(label: "freefall.draw.track")

    /// Frames sent to the model include the drawings (default on).
    public private(set) var visibleToModel = true
    public static let windowsChanged = Notification.Name("FreefallDrawWindowsChanged")

    public init(store: DrawingStore = DrawingStore()) { self.store = store }

    public var windowNumbers: [UInt32] { panels.map { UInt32($0.windowNumber) } }

    public func setVisibleToModel(_ on: Bool) {
        visibleToModel = on
        panels.forEach { $0.sharingType = on ? .readOnly : .none }
        publish()
    }

    func publish() {
        OwnWindows.setDrawWindows(windowNumbers, visible: visibleToModel)
        NotificationCenter.default.post(name: Self.windowsChanged, object: nil)
    }

    public func show() { rebuild() }

    public func hide() {
        panels.forEach { $0.orderOut(nil) }
        OwnWindows.setTakingClicks([], source: "drawings")
        OwnWindows.setTakingClicks([], source: "cards")
    }

    func rebuild() {
        for p in panels {
            p.orderOut(nil)
            OwnWindows.set(p.windowNumber, ignoresMouseEvents: false)
        }
        displays = Displays.all()
        let mainH = CGDisplayBounds(CGMainDisplayID()).height
        panels = displays.map { d in
            let p = DrawPanel(display: d, mainHeight: mainH)
            p.controller = self
            p.sharingType = visibleToModel ? .readOnly : .none
            p.contentView = FirstClickHostingView(rootView: DrawLayerView(store: store, bounds: OverlayGeometry.frame(of: d),
                                                                          controller: self))
            p.orderFrontRegardless()
            OwnWindows.set(p.windowNumber, ignoresMouseEvents: true)
            return p
        }
        publish()
    }

    func bounds(for p: CGPoint) -> CGRect? {
        OverlayGeometry.display(for: p, in: displays).map(OverlayGeometry.frame(of:))
    }

    /// One frame (main thread, 60 Hz).
    func step(pointer: CGPoint, now t: Double) {
        store.tick(t)
        let items = store.items
        let hit = items.isEmpty ? nil : DrawHitTest.hit(pointer, items: items, cards: store.cardFrames, hover: store.hover,
                                                        time: t, bounds: bounds(for:))
        let hover: String? = { if case .shape(let i)? = hit { return i }; if case .close(let i)? = hit { return i }; return nil }()
        if hover != store.hover { store.hover = hover }
        let interactive = hit != nil
        for p in panels {
            let on = interactive && OverlayGeometry.frame(of: p.display).contains(pointer)
            if p.ignoresMouseEvents == on { p.ignoresMouseEvents = !on }
        }
        // Drive mode treats these as windows on top (OwnWindows).
        var rects: [CGRect] = []
        if let h = store.hover, let it = items.first(where: { $0.id == h }) {
            rects.append(DrawMetrics.closeRect(for: it))
            rects += DrawHitTest.solids(it, bounds: bounds(for: it.place.anchor))
        }
        OwnWindows.setTakingClicks(Array(store.cardFrames.values), source: "cards", kind: "answer card")
        OwnWindows.setTakingClicks(rects, source: "drawings", kind: "drawing")
        if t - lastTrack > 0.125, items.contains(where: { $0.window != nil || $0.onElement }) {
            lastTrack = t
            track()
        }
    }

    // MARK: clicks

    /// Left click: dismiss. Right click: the menu. Cards handle their own clicks.
    func handle(_ e: NSEvent, in panel: DrawPanel) -> Bool {
        guard e.type == .leftMouseDown || e.type == .rightMouseDown || (e.type == .leftMouseDown && e.modifierFlags.contains(.control)) else {
            return false
        }
        let p = Displays.pointer
        guard let hit = DrawHitTest.hit(p, items: store.items, cards: store.cardFrames, hover: store.hover, time: store.now,
                                        bounds: bounds(for:)) else { return false }
        let right = e.type == .rightMouseDown || e.modifierFlags.contains(.control)
        switch hit {
        case .card:
            if right { menu(for: hit.id, event: e, in: panel); return true }
            return false
        case .close(let id):
            store.dismiss(id: id)
            return true
        case .shape(let id):
            if right { menu(for: id, event: e, in: panel) } else { store.dismiss(id: id) }
            return true
        }
    }

    func menu(for id: String, event: NSEvent, in panel: DrawPanel) {
        let m = NSMenu(title: "Drawing")
        m.addItem(BlockMenuItem("Erase this drawing") { [weak self] in self?.store.dismiss(id: id) })
        if let w = store.items.first(where: { $0.id == id })?.window {
            m.addItem(BlockMenuItem("Erase drawings in this window") { [weak self] in self?.store.dismiss(window: w, byUser: true) })
        }
        m.addItem(BlockMenuItem("Erase all drawings") { [weak self] in self?.store.clear(byUser: true) })
        if let v = panel.contentView { NSMenu.popUpContextMenu(m, with: event, for: v) }
    }

    // MARK: following windows and elements

    /// The frontmost normal window under `p` that is not ours: its id and origin.
    public static func window(at p: CGPoint, excluding pid: pid_t = ProcessInfo.processInfo.processIdentifier)
        -> (id: UInt32, origin: CGPoint, pid: pid_t)?
    {
        guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] else { return nil }
        for w in list {
            guard (w[kCGWindowLayer as String] as? Int) == 0,
                  let owner = w[kCGWindowOwnerPID as String] as? pid_t, owner != pid,
                  ((w[kCGWindowAlpha as String] as? Double) ?? 1) > 0,
                  let b = w[kCGWindowBounds as String] as? NSDictionary,
                  let r = CGRect(dictionaryRepresentation: b), r.contains(p),
                  let id = w[kCGWindowNumber as String] as? UInt32 else { continue }
            return (id, r.origin, owner)
        }
        return nil
    }

    static func origin(of window: UInt32) -> CGPoint? {
        guard let list = CGWindowListCopyWindowInfo([.optionIncludingWindow], window) as? [[String: Any]],
              let w = list.first, (w[kCGWindowIsOnscreen as String] as? Bool) == true,
              let b = w[kCGWindowBounds as String] as? NSDictionary,
              let r = CGRect(dictionaryRepresentation: b) else { return nil }
        return r.origin
    }

    func anchor(window: UInt32, origin: CGPoint) {
        if windowOrigins[window] == nil { windowOrigins[window] = origin }
    }

    /// 8 times a second, off the main thread: did a window or element move?
    func track() {
        guard !tracking else { return }
        tracking = true
        let windows = Set(store.items.compactMap(\.window)).filter { w in
            store.items.contains { $0.window == w && !$0.onElement }
        }
        let elements = store.elements
        trackQueue.async { [weak self] in
            let origins = windows.map { ($0, Self.origin(of: $0)) }
            let frames = elements.map { ($0.key, $0.value.frame) }
            DispatchQueue.main.async {
                guard let self else { return }
                self.tracking = false
                self.apply(origins: origins, frames: frames)
            }
        }
    }

    func apply(origins: [(UInt32, CGPoint?)], frames: [(String, CGRect?)]) {
        let now = BuddyModel.now
        for (w, o) in origins {
            guard let o else {  // closed or minimized: its drawings go with it
                store.dismiss(window: w, byUser: false)
                windowOrigins[w] = nil
                continue
            }
            guard let old = windowOrigins[w] else { windowOrigins[w] = o; continue }
            let dx = o.x - old.x, dy = o.y - old.y
            if abs(dx) > 0.5 || abs(dy) > 0.5 {
                windowOrigins[w] = o
                store.move(window: w, dx: dx, dy: dy, at: now)
            }
        }
        for (id, f) in frames {
            guard let item = store.items.first(where: { $0.id == id }) else { continue }
            guard let f, f.width > 0 else { store.dismiss(id: id, byUser: false); continue }
            if let old = elementFrames[id], abs(old.minX - f.minX) <= 1, abs(old.minY - f.minY) <= 1,
               abs(old.width - f.width) <= 1, abs(old.height - f.height) <= 1 { continue }
            let first = elementFrames[id] == nil
            elementFrames[id] = f
            if first { continue }
            if let place = DrawGeometry.place(item.spec, mapping: nil, element: f, bounds: bounds(for: CGPoint(x: f.midX, y: f.midY))) {
                store.setPlace(id: id, place, at: now)
            }
        }
        for k in Array(elementFrames.keys) where !store.items.contains(where: { $0.id == k }) { elementFrames[k] = nil }
    }
}

/// The panel's root: re-renders on every store change (60 Hz while drawings animate).
struct DrawLayerView: View {
    @ObservedObject var store: DrawingStore
    let bounds: CGRect
    weak var controller: DrawOverlayController?

    var body: some View {
        DrawLayerContent(items: store.items.filter { touches($0) }, time: store.now, bounds: bounds, hover: store.hover,
                         pointer: Displays.pointer,
                         onDismiss: { [weak store] id in store?.dismiss(id: id) },
                         onCardFrame: { [weak store] id, r in store?.cardFrames[id] = r })
    }

    func touches(_ it: DrawItem) -> Bool {
        if it.isCard {
            // A card belongs to the display of its anchor (or the pointer's, for an answer without one).
            let p = it.spec.shape == .answer && it.spec.nums.isEmpty && it.spec.element == nil ? Displays.pointer : it.place.anchor
            return bounds.contains(p) || (OverlayGeometry.display(for: p, in: Displays.all()).map {
                OverlayGeometry.frame(of: $0) == bounds } ?? false)
        }
        return bounds.intersects(it.place.rect.insetBy(dx: -40, dy: -40)) || bounds.contains(it.place.anchor)
    }
}

final class BlockMenuItem: NSMenuItem {
    let block: () -> Void
    init(_ title: String, _ block: @escaping () -> Void) {
        self.block = block
        super.init(title: title, action: #selector(run), keyEquivalent: "")
        target = self
    }

    required init(coder: NSCoder) { fatalError("not used") }
    @objc func run() { block() }
}

/// Password fields of an app: their frames only (never their values), so
/// nothing is drawn over one.
public enum SecureFields {
    public static func rects(pid: pid_t, maxNodes: Int = 3000) -> [CGRect] {
        var out: [CGRect] = []
        var seen = 0
        var stack = AXNode.application(pid: pid).windows
        while let n = stack.popLast(), seen < maxNodes {
            seen += 1
            if n.isSecure {
                if let f = n.frame { out.append(f) }
                continue  // nothing under a password field is read
            }
            stack.append(contentsOf: n.children)
        }
        return out
    }

    /// True when the drawing's ink would cover part of a password field.
    public static func covers(_ place: DrawPlacement, shape: DrawShape, fields: [CGRect]) -> Bool {
        guard !fields.isEmpty else { return false }
        let r: CGRect
        switch shape {
        case .step, .label, .text, .card, .answer:
            r = CGRect(x: place.anchor.x - 14, y: place.anchor.y - 14, width: 28, height: 28).union(place.rect)
        default:
            r = place.rect.insetBy(dx: -4, dy: -4)
        }
        return fields.contains { $0.intersects(r) }
    }
}
