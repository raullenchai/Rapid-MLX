import AppKit
import Combine
import SwiftUI

/// Transparent panel covering one screen at screen-saver level. Click-through
/// everywhere except over a pill (stop, cancel, now): `OverlayController`
/// turns mouse events on only while the pointer is over one. Never activates
/// Freefall. `sharingType = .none` keeps it out of ScreenCaptureKit unless the
/// user lets the model see Freefall.
final class OverlayPanel: NSPanel {
    let displayID: CGDirectDisplayID

    init(screen: NSScreen, displayID: CGDirectDisplayID) {
        self.displayID = displayID
        super.init(contentRect: screen.frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        level = .screenSaver
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        ignoresMouseEvents = true
        isReleasedWhenClosed = false
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary, .ignoresCycle]
        sharingType = .none
        setFrame(screen.frame, display: false)
    }
    /// Drive mode lets clicks through this window only while it ignores mouse events.
    override var ignoresMouseEvents: Bool {
        didSet {
            OwnWindows.set(windowNumber, ignoresMouseEvents: ignoresMouseEvents)
            OwnWindows.setKind(windowNumber, "overlay")
        }
    }
    override var canBecomeKey: Bool { true }  // Esc on the confirmation pill
    override var canBecomeMain: Bool { false }

    /// Input Freefall posted itself never reaches the pill: the agent cannot
    /// answer its own question.
    override func sendEvent(_ event: NSEvent) {
        if Self.dropsInjected(event.type, event.cgEvent) { return }
        super.sendEvent(event)
    }

    static func dropsInjected(_ type: NSEvent.EventType, _ event: CGEvent?) -> Bool {
        InjectedInput.dropsAtOwnWindow(type, event)
    }
}

struct PillFrameKey: PreferenceKey {
    static var defaultValue: CGRect = .null
    static func reduce(value: inout CGRect, nextValue: () -> CGRect) {
        let n = nextValue()
        if !n.isNull { value = n }
    }
}

/// The fixed capsule's frame (companion off).
struct CapsuleFrameKey: PreferenceKey {
    static var defaultValue: CGRect = .null
    static func reduce(value: inout CGRect, nextValue: () -> CGRect) {
        let n = nextValue()
        if !n.isNull { value = n }
    }
}

/// The Stop button's frame on the label pill or capsule.
struct StopFrameKey: PreferenceKey {
    static var defaultValue: CGRect = .null
    static func reduce(value: inout CGRect, nextValue: () -> CGRect) {
        let n = nextValue()
        if !n.isNull { value = n }
    }
}

/// Everything drawn on one screen: ink, trail, ripple, buddy, bubble, pill.
struct OverlayRootView: View {
    @ObservedObject var model: BuddyModel
    /// Quartz origin of this screen (global points, top-left).
    let origin: CGPoint
    let size: CGSize
    /// Every screen (this one at `index`), for where the pill goes.
    var screens: [PillPlacement.Screen] = []
    var index = 0
    @ViewState private var pillSize = PillPlacement.defaultSize

    func local(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x - origin.x, y: p.y - origin.y) }

    /// Whether this screen draws the pill (label or confirmation). Only the
    /// screen that owns it (PillPlacement.owner: the tip's screen, else the
    /// nearest) ever does. The label goes with the buddy: shown, with its tip
    /// on or near this screen. A question is drawn whenever one is open, even
    /// with the buddy hidden (Show the buddy off) or its tip off every
    /// screen; PillPlacement keeps it inside the visible frame. Before, both
    /// cases left a confirmation waiting with no control (public #3211).
    static func drawsPill(buddyVisible: Bool, asking: Bool, tipNear: Bool, owns: Bool) -> Bool {
        guard owns else { return false }
        return asking || (buddyVisible && tipNear)
    }

    /// This screen is the one the capsule is placed on.
    var capsuleHere: Bool {
        guard let o = model.capsuleOrigin else { return false }
        return CGRect(origin: .zero, size: size).contains(local(o))
    }

    var body: some View {
        let pose = model.pose
        let tip = local(pose.tip)
        let center = CGPoint(x: tip.x + Theme.Buddy.tipToCenter.width, y: tip.y + Theme.Buddy.tipToCenter.height)
        let onThisScreen = CGRect(origin: .zero, size: size).insetBy(dx: -60, dy: -60).contains(tip)
        let ownsPill = PillPlacement.owner(tip: pose.tip, screens: screens).map { $0 == index } ?? true
        let visible = screens.indices.contains(index)
            ? screens[index].visible.offsetBy(dx: -origin.x, dy: -origin.y) : CGRect(origin: .zero, size: size)
        let pillCenter = PillPlacement.center(body: center, size: pillSize, visible: visible)
        ZStack(alignment: .topLeading) {
            Color.clear
            if !model.ink.isEmpty { InkLayer(inks: model.ink, origin: origin, time: pose.time) }
            if !pose.trail.isEmpty && !Theme.Motion.reduce {
                Canvas { ctx, _ in
                    for d in pose.trail {
                        let p = local(d.point)
                        ctx.fill(Path(ellipseIn: CGRect(x: p.x - d.size / 2, y: p.y - d.size / 2, width: d.size, height: d.size)),
                                 with: .color(Theme.Palette.canopy.opacity(d.alpha)))
                    }
                }
                .allowsHitTesting(false)
            }
            if let r = model.ripple {
                let k = max(0, (pose.time - r.time) / 0.6)
                Circle().stroke(Theme.Palette.canopy, lineWidth: 2)
                    .frame(width: 26, height: 26)
                    .scaleEffect(0.4 + 1.2 * k)
                    .opacity(max(0, 0.7 * (1 - k)))
                    .position(local(r.point))
                    .allowsHitTesting(false)
            }
            if model.visible && onThisScreen {
                BuddyView(state: model.state, micLevel: model.micLevel, time: pose.time, breath: pose.breath,
                          burst: model.burstStart.map { pose.time - $0 })
                    .scaleEffect(pose.scale, anchor: UnitPoint(x: 16 / 28, y: 16 / 28))
                    .rotationEffect(.degrees(pose.tilt), anchor: UnitPoint(x: 16 / 28, y: 16 / 28))
                    .position(x: tip.x - 3 + 14 + pose.shake, y: tip.y - 3 + 14)
                    .allowsHitTesting(false)
                if let b = model.bubble {
                    let flip = center.x + 24 + 240 > size.width
                    let w: CGFloat = 264, h: CGFloat = 140
                    // Tail tip sits 16 pt from the body centre (bubble edge 24 pt).
                    let x = flip ? center.x - 16 - w / 2 : center.x + 16 + w / 2
                    SpeechBubble(bubble: b, time: pose.time, tailOnLeft: !flip)
                        .frame(width: w, height: h, alignment: flip ? .trailing : .leading)
                        .position(x: x, y: center.y)
                        .allowsHitTesting(false)
                }
            }
            // Pill: under the body centre, kept inside this screen's visible
            // frame (PillPlacement), on one screen only. A confirmation is
            // always drawn (drawsPill): a question the user cannot see only
            // times out.
            if Self.drawsPill(buddyVisible: model.visible, asking: model.confirm != nil, tipNear: onThisScreen,
                              owns: ownsPill)
            {
                PillContent(model: model, time: pose.time, control: .pill)
                    .background(GeometryReader { g in
                        Color.clear.preference(key: PillFrameKey.self, value: g.frame(in: .named("overlay")))
                    })
                    .frame(width: 600, height: 60)
                    .position(pillCenter)
            }
            // Companion off: a task in progress still shows, in a capsule
            // that stays put next to the front window (ActivityIndicator).
            if !model.visible, let o = model.capsuleOrigin, CGRect(origin: .zero, size: size).contains(local(o)),
               model.indicatorKind == .capsule {
                PillContent(model: model, time: pose.time, control: .capsule)
                    .fixedSize()
                    .background(GeometryReader { g in
                        Color.clear.preference(key: CapsuleFrameKey.self, value: g.frame(in: .named("overlay")))
                    })
                    .padding(.leading, local(o).x)
                    .padding(.top, local(o).y)
            }
        }
        .coordinateSpace(name: "overlay")
        .frame(width: size.width, height: size.height)
        .onPreferenceChange(StopFrameKey.self) { r in
            // Only the screen showing the pill or capsule clears it.
            let shows = model.visible ? ownsPill : capsuleHere
            if r.isNull { if shows { model.stopRect = nil }; return }
            model.stopRect = r.offsetBy(dx: origin.x, dy: origin.y)
        }
        .onPreferenceChange(CapsuleFrameKey.self) { r in
            if r.isNull { if capsuleHere { model.capsuleRect = nil }; return }
            model.capsuleRect = r.offsetBy(dx: origin.x, dy: origin.y)
        }
        .onPreferenceChange(PillFrameKey.self) { r in
            if !r.isNull { pillSize = r.size }
            // Only the screen that shows the pill clears it, so a screen that
            // just gave the pill to another never drops its click rect.
            if r.isNull && !ownsPill { return }
            model.pillRect = r.isNull ? nil : r.offsetBy(dx: origin.x, dy: origin.y)
        }
        .accessibilityHidden(model.confirm == nil)
    }
}

/// All ink on one screen, drawn in one canvas. Shapes are clipped to their
/// `clip` rects (the target app's windows); labels are not, so a label next
/// to a window edge stays readable.
struct InkLayer: View {
    let inks: [BuddyModel.Ink]
    let origin: CGPoint
    let time: Double

    var body: some View {
        Canvas { ctx, size in
            for ink in inks {
                var c = ctx
                c.opacity = ink.opacity(at: time)
                let r = ink.rect.offsetBy(dx: -origin.x, dy: -origin.y)
                if let clip = ink.clip, ink.shape != "label" {
                    var p = Path()
                    for w in clip { p.addRect(w.offsetBy(dx: -origin.x, dy: -origin.y)) }
                    c.clip(to: p)
                }
                switch ink.shape {
                case "circle":
                    c.stroke(Path(ellipseIn: r), with: .color(ink.color), lineWidth: 3)
                case "highlight":
                    let p = Path(roundedRect: r.insetBy(dx: -3, dy: -3), cornerRadius: 6)
                    c.fill(p, with: .color(ink.color.opacity(0.14)))
                    c.stroke(p, with: .color(ink.color), lineWidth: 2.5)
                case "arrow":
                    guard let e = ink.end else { continue }
                    Self.arrow(&c, from: r.origin, to: CGPoint(x: e.x - origin.x, y: e.y - origin.y), color: ink.color)
                case "label":
                    Self.label(&c, ink.text ?? "", near: r, size: size, color: ink.color)
                case "text":
                    c.draw(c.resolve(Text(ink.text ?? "").font(Theme.Typography.headline).foregroundColor(ink.color)),
                           at: CGPoint(x: r.midX, y: r.midY))
                default:  // rect (inspect)
                    c.stroke(Path(roundedRect: r, cornerRadius: 6), with: .color(ink.color),
                             style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
                }
            }
        }
        .allowsHitTesting(false)
    }

    static func arrow(_ c: inout GraphicsContext, from a: CGPoint, to b: CGPoint, color: Color) {
        let angle = atan2(b.y - a.y, b.x - a.x), head: CGFloat = 14
        var line = Path()
        line.move(to: a)
        line.addLine(to: CGPoint(x: b.x - cos(angle) * head * 0.6, y: b.y - sin(angle) * head * 0.6))
        c.stroke(line, with: .color(color), style: StrokeStyle(lineWidth: 3, lineCap: .round))
        var tip = Path()
        tip.move(to: b)
        tip.addLine(to: CGPoint(x: b.x - cos(angle - .pi / 7) * head, y: b.y - sin(angle - .pi / 7) * head))
        tip.addLine(to: CGPoint(x: b.x - cos(angle + .pi / 7) * head, y: b.y - sin(angle + .pi / 7) * head))
        tip.closeSubpath()
        c.fill(tip, with: .color(color))
    }

    /// A bubble below the target (above it near the bottom edge), kept on screen.
    static func label(_ c: inout GraphicsContext, _ text: String, near r: CGRect, size: CGSize, color: Color) {
        guard !text.isEmpty else { return }
        let t = c.resolve(Text(text).font(Theme.Typography.headline).foregroundColor(.white))
        let m = t.measure(in: CGSize(width: 280, height: 60))
        let w = m.width + 20, h = m.height + 10
        let below = r.maxY + 10 + h < size.height
        let x = min(max(8, r.midX - w / 2), size.width - w - 8)
        let y = below ? r.maxY + 10 : r.minY - 10 - h
        let box = CGRect(x: x, y: y, width: w, height: h)
        c.fill(Path(roundedRect: box, cornerRadius: h / 2), with: .color(color))
        c.draw(t, in: box.insetBy(dx: 10, dy: 5))
    }
}

/// Confirmation pill when a confirm is pending, else the label pill.
struct PillContent: View {
    @ObservedObject var model: BuddyModel
    let time: Double
    /// Which confirmation view this is, for the rest a click on Allow needs.
    var control: BuddyModel.ConfirmControl = .pill

    /// What the pill's one slot shows.
    enum Slot: Equatable { case confirm, label, empty }

    static func slot(for model: BuddyModel) -> Slot {
        if model.confirm != nil { return .confirm }
        if model.state != .idle && !model.labelText.isEmpty { return .label }
        return .empty
    }

    var body: some View {
        Group {
            switch Self.slot(for: model) {
            case .confirm:
                if let c = model.confirm {
                    ConfirmPill(summary: c.summary, remaining: c.remaining(at: time), total: c.total,
                                hovering: c.hoverStart != nil, armed: c.armed(at: time),
                                onApprove: { model.answerConfirm(true, source: $0, from: control) },
                                onCancel: { model.answerConfirm(false) })
                        // Every move, so a move Freefall posts restarts the rest Allow needs.
                        .onContinuousHover { phase in
                            if case .active = phase { model.hoverConfirm(true, on: control) } else { model.hoverConfirm(false, on: control) }
                        }
                }
            case .label:
                LabelPill(state: model.state, text: model.labelText, time: time, minWidth: model.holdWidth,
                          sharingWholeScreen: model.sharingWholeScreen, onStop: { model.onStop?() })
            case .empty:
                EmptyView()
            }
        }
        .animation(Theme.Motion.snappy, value: model.state)
    }
}

/// Owns the overlay windows and adapts the step rate to activity.
public final class OverlayController {
    public let model: BuddyModel
    /// The drawing layer: shapes, ink and the answer card (DrawOverlay.swift).
    public let drawing = DrawOverlayController()
    var panels: [OverlayPanel] = []
    var timer: Timer?
    /// Every screen as the last rebuild saw it (for the capsule's place).
    var screenFrames: [PillPlacement.Screen] = []
    /// When the capsule's place was last worked out (it follows the front window).
    var capsulePlacedAt = -Double.infinity
    var observer: NSObjectProtocol?
    var readPointer: () -> CGPoint = { Displays.pointer }
    var lastPointer: CGPoint = .zero
    var fastUntil: Double = 0
    private static let activeInterval = 1.0 / 60
    private var idleWake: AnyCancellable?
    private var stepping = false

    public init(model: BuddyModel = BuddyModel()) {
        self.model = model
    }

    public func presentConfirmation() {
        guard model.confirm != nil else { return }
        // Only a controller already shown by the app owns windows. A headless
        // session must never create panels or a display timer on a request.
        if observer != nil && (panels.isEmpty || timer == nil) { show() }
        for panel in panels { panel.orderFrontRegardless() }
        drawNow()
    }

    public func show() {
        drawing.show()
        rebuild()
        startStepping()
        if observer == nil {
            observer = NotificationCenter.default.addObserver(
                forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
            ) { [weak self] _ in
                self?.drawing.rebuild()
                self?.rebuild()
            }
        }
    }

    public func hide() {
        idleWake = nil
        timer?.invalidate()
        timer = nil
        panels.forEach { $0.orderOut(nil) }
        OwnWindows.setTakingClicks([])
        drawing.hide()
    }

    /// Times `drawNow` ran (tests check it runs before slow work).
    public private(set) var draws = 0

    /// Draws every panel now and hands the frame to the window server, so a
    /// state just set is on screen before slow work that follows on the main
    /// thread (the talk key opening the microphone). Without it, the frame
    /// waits until that work returns to the run loop.
    public func drawNow() {
        draws += 1
        for p in panels {
            p.contentView?.layoutSubtreeIfNeeded()
            p.displayIfNeeded()
        }
        CATransaction.flush()
    }

    /// Let the model see Freefall: include the overlay in screen capture.
    public func setVisibleToCapture(_ on: Bool) {
        visibleToCapture = on
        panels.forEach { $0.sharingType = on ? .readOnly : .none }
    }

    /// True when the user lets the model see Freefall: then anything on the
    /// pill can reach the model through a frame.
    public private(set) var visibleToCapture = false

    /// Window numbers to exclude from capture by id (belt and braces).
    public var windowNumbers: [Int] { panels.map(\.windowNumber) }

    func rebuild() {
        for p in panels {
            p.orderOut(nil)
            OwnWindows.set(p.windowNumber, ignoresMouseEvents: false)  // the number may go to another window of ours
        }
        let all = NSScreen.screens
        let primaryHeight = all.first?.frame.height ?? 0
        let ids = all.map { ($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? CGMainDisplayID() }
        let screens = zip(all, ids).map { screen, id in
            PillPlacement.Screen(bounds: CGDisplayBounds(id),
                                 visible: PillPlacement.quartz(appKit: screen.visibleFrame, primaryHeight: primaryHeight))
        }
        screenFrames = screens
        panels = zip(all, ids).enumerated().map { i, pair in
            let (screen, id) = pair
            let p = OverlayPanel(screen: screen, displayID: id)
            let b = CGDisplayBounds(id)
            let host = NSHostingView(rootView: OverlayRootView(model: model, origin: b.origin, size: b.size, screens: screens, index: i))
            p.contentView = host
            p.orderFrontRegardless()
            OwnWindows.set(p.windowNumber, ignoresMouseEvents: p.ignoresMouseEvents)
            return p
        }
    }

    func startStepping() {
        lastPointer = readPointer()
        fastUntil = 0
        schedule(every: Self.activeInterval)
    }

    // Keep a repeating timer at each rate. Re-arming a one-shot after
    // drawing would add the cost of the step to every frame interval.
    private func schedule(every interval: Double) {
        timer?.invalidate()
        idleWake = nil
        let t = Timer(timeInterval: interval, repeats: true) { [weak self] timer in
            guard let self else { timer.invalidate(); return }
            self.stepping = true
            self.step()
            self.stepping = false
            guard self.timer === timer else { return }
            let next = self.nextInterval()
            if next != interval { self.schedule(every: next) }
        }
        RunLoop.main.add(t, forMode: .common)
        timer = t

        // An active timer is already running at full speed. Only listen
        // while idle, so each animated pose avoids a redundant wake-up.
        guard interval != Self.activeInterval else { return }
        idleWake = model.objectWillChange.merge(with: model.animationStarted, drawing.store.$board.dropFirst().map { _ in () })
            .sink { [weak self] _ in
                guard let self, !self.stepping, self.timer != nil else { return }
                self.schedule(every: Self.activeInterval)
            }
    }

    /// Drawings, clicks and confirmations continue when hidden. Pointer
    /// motion needs the fast rate only while the buddy is visible.
    func nextInterval() -> Double {
        if model.wantsFastSteps { return Self.activeInterval }
        let visible = model.visible
        let fast = (visible && BuddyModel.now < fastUntil) || !drawing.store.items.isEmpty
        return Self.stepInterval(visible: visible, fast: fast)
    }

    /// 60 Hz while something animates, hidden buddy or not; otherwise the
    /// idle breath at 12 Hz, or 4 Hz when the buddy is hidden.
    static func stepInterval(visible: Bool, fast: Bool) -> Double {
        if fast { return activeInterval }
        return visible ? 1.0 / 12 : 0.25
    }

    func step() {
        let pointer = readPointer()
        let now = BuddyModel.now
        // The pointer moving wakes the 60 Hz spring for the follow animation.
        if hypot(pointer.x - lastPointer.x, pointer.y - lastPointer.y) > 0.5 { fastUntil = now + 0.4 }
        lastPointer = pointer
        let tip = model.pose.tip
        model.advance(pointer: pointer, now: now)
        let pose = model.pose
        // Returning from Guide or Working can move the tip while the pointer is still.
        if hypot(pose.tip.x - tip.x, pose.tip.y - tip.y) > 0.5 { fastUntil = now + 0.4 }
        drawing.step(pointer: pointer, now: pose.time)
        placeCapsule(now: pose.time)
        // Clicks pass through except over a pill.
        let clickable = Self.clickRects(companionOn: model.visible, confirmPending: model.confirm != nil,
                                        yields: OwnWindows.pillYields, pill: model.pillRect,
                                        capsule: model.capsuleRect, stop: model.stopRect)
        // The pill takes clicks once the pointer reaches it, so drive mode
        // treats it as a window on top even while the panel lets clicks through.
        OwnWindows.setTakingClicks(clickable,
                                   kind: model.confirm != nil ? "confirmation pill" : (model.visible ? "pill" : "stop button"))
        let overPill = clickable.contains { $0.contains(pointer) }
        model.pointerPolled(overPill: overPill,
                            overControls: Self.confirmControlMask(at: pointer, companionOn: model.visible,
                                                                  confirmPending: model.confirm != nil,
                                                                  pill: model.pillRect, capsule: model.capsuleRect))
        for p in panels where p.ignoresMouseEvents == overPill {
            p.ignoresMouseEvents = !overPill
        }
        IndicatorWatch.publish(acting: ActivityIndicator.acting(model.state) || model.confirm != nil, shown: indicatorSeen())
    }

    /// The part of the overlay that takes clicks (Quartz global points). With
    /// the companion on, the whole pill, as before. With it off, only the
    /// capsule's Stop button, so an agent click next to it still lands; a
    /// confirmation takes its whole capsule (Approve and Cancel). A status
    /// pill yields for a moment while Freefall clicks; a confirmation never.
    static func clickRect(companionOn: Bool, confirmPending: Bool, yields: Bool,
                          pill: CGRect?, capsule: CGRect?, stop: CGRect?) -> CGRect? {
        if yields && !confirmPending { return nil }
        let r = companionOn ? pill : (confirmPending ? capsule : stop)
        return paddedClickRect(r)
    }

    /// `r` with the 2 pt margin a click area gets, or nil when there is no
    /// frame yet: a null or empty rect never becomes a 4 x 4 point target.
    static func paddedClickRect(_ r: CGRect?) -> CGRect? {
        guard let r, !r.isNull, !r.isEmpty else { return nil }
        return r.insetBy(dx: -2, dy: -2)
    }

    /// Every part of the overlay that takes clicks: `clickRect`, plus, with
    /// the companion off and a confirmation pending, the pill drawn under the
    /// pointer (`drawsPill` always draws a question). Before, only the capsule
    /// took clicks then, so Allow in that pill never got hover or a click
    /// (public #3561). Without a confirmation, or with the companion on, this
    /// is `clickRect` alone. Each part is listed once.
    static func clickRects(companionOn: Bool, confirmPending: Bool, yields: Bool,
                           pill: CGRect?, capsule: CGRect?, stop: CGRect?) -> [CGRect] {
        var out = [clickRect(companionOn: companionOn, confirmPending: confirmPending, yields: yields,
                             pill: pill, capsule: capsule, stop: stop)].compactMap { $0 }
        if confirmPending, !companionOn, let p = paddedClickRect(pill), !out.contains(p) { out.append(p) }
        return out
    }

    /// Which confirmation controls `pointer` is on, as `ConfirmControl` bits:
    /// the capsule (companion off only) and the pill. 0 with no confirmation.
    static func confirmControlMask(at pointer: CGPoint, companionOn: Bool, confirmPending: Bool,
                                   pill: CGRect?, capsule: CGRect?) -> UInt8 {
        guard confirmPending else { return 0 }
        var mask: UInt8 = 0
        if !companionOn, paddedClickRect(capsule)?.contains(pointer) == true {
            mask |= BuddyModel.ConfirmControl.capsule.rawValue
        }
        if paddedClickRect(pill)?.contains(pointer) == true { mask |= BuddyModel.ConfirmControl.pill.rawValue }
        return mask
    }

    /// Companion off: put the capsule next to the front window, twice a second.
    func placeCapsule(now: Double) {
        guard !model.visible, model.indicatorKind == .capsule else {
            if model.capsuleOrigin != nil { model.capsuleOrigin = nil }
            // No screen reports the gone capsule's frame any more: drop it
            // here, or the watch would count a capsule nobody sees as shown.
            model.capsuleRect = nil
            if !model.visible { model.stopRect = nil }
            capsulePlacedAt = -Double.infinity
            return
        }
        guard now - capsulePlacedAt >= 0.5 || model.capsuleOrigin == nil else { return }
        capsulePlacedAt = now
        let front = ActivityIndicator.frontWindowFrame()
        let anchor = front.map { CGPoint(x: $0.midX, y: $0.midY) } ?? Displays.pointer
        guard let screen = PillPlacement.owner(tip: anchor, screens: screenFrames).map({ screenFrames[$0] }) else { return }
        let size = model.capsuleRect?.size ?? PillPlacement.defaultSize
        let o = ActivityIndicator.capsuleOrigin(size: size, frontWindow: front.flatMap { screen.bounds.intersects($0) ? $0 : nil },
                                                visible: screen.visible)
        if model.capsuleOrigin != o { model.capsuleOrigin = o }
    }

    /// The pill or capsule is on screen the way the user sees it: its panel
    /// ordered in, opaque enough, not covered, and the view drawn.
    func indicatorSeen() -> Bool {
        guard let r = model.visible ? model.pillRect : model.capsuleRect else { return false }
        let mid = CGPoint(x: r.midX, y: r.midY)
        guard let i = PillPlacement.owner(tip: mid, screens: screenFrames), panels.indices.contains(i) else { return false }
        let p = panels[i]
        return ActivityIndicator.seen(.init(orderedIn: p.isVisible, alpha: Double(p.alphaValue),
                                            occlusionVisible: p.occlusionState.contains(.visible), drawn: true))
    }
}
