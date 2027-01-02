import AppKit
import Combine
import FreefallCore
import QuartzCore
import SwiftUI

/// State of the companion and everything around it (label pill, bubble,
/// confirmation pill, ink). Positions are Quartz global points. Advanced at
/// up to 60 Hz by `OverlayController`; views read `pose` and the published fields.
public final class BuddyModel: ObservableObject {
    public struct Pose: Equatable {
        public var tip: CGPoint = .zero
        public var tilt: Double = 0
        public var scale: Double = 1
        public var breath: Double = 0  // 0...1
        public var trail: [TrailDot] = []
        public var shake: CGFloat = 0
        public var time: Double = 0
    }

    public struct TrailDot: Equatable, Identifiable {
        public var id: Int
        public var point: CGPoint
        public var size: CGFloat
        public var alpha: Double
    }

    public struct Bubble: Equatable {
        public enum Style: Equatable { case transcript, say }
        public var text: String
        public var style: Style
        public var start: Double
        /// The words so far of a say line still streaming (`say.partial`):
        /// it stays up, without fading, until its complete line replaces it.
        public var partial = false
        /// Seconds per typed-on character for a text of `count` characters.
        public static func perChar(_ count: Int) -> Double { min(0.022, 0.9 / Double(max(1, count))) }
        /// Characters visible at `time` (type-on 22 ms per char, capped 0.9 s).
        public func visible(at time: Double) -> Int {
            guard style == .say else { return text.count }
            return min(text.count, max(0, Int((time - start) / Self.perChar(text.count))))
        }
        public func expired(at time: Double) -> Bool {
            guard style == .say else { return false }
            if partial { return time > start + Self.partialLimit }  // its line never came
            let typed = min(0.9, 0.022 * Double(text.count))
            let words = Double(text.split(separator: " ").count)
            return time > start + typed + 3 + 0.04 * words + Theme.Duration.slow
        }
        /// Streamed words with no complete line after this long are gone (a lost connection).
        public static let partialLimit = 30.0
        public func opacity(at time: Double) -> Double {
            guard style == .say, !partial else { return 1 }
            let typed = min(0.9, 0.022 * Double(text.count))
            let words = Double(text.split(separator: " ").count)
            let fadeStart = start + typed + 3 + 0.04 * words
            return time < fadeStart ? 1 : max(0, 1 - (time - fadeStart) / Theme.Duration.slow)
        }
    }

    /// Which of the two confirmation views a hover or click came from: with
    /// the companion off a confirmation is drawn both in the pill under the
    /// pointer and in the capsule next to the front window.
    public enum ConfirmControl: UInt8, Equatable, Sendable {
        case capsule = 0b01
        case pill = 0b10
    }

    public struct Confirm: Equatable {
        public var id: String
        public var summary: String
        public var total: Double
        public var start: Double
        public var pausedFor: Double = 0
        public var hoverStart: Double?
        /// When the user's pointer came to rest on the pill: set by a hover
        /// or move Freefall did not post, cleared when the pointer leaves or
        /// Freefall moves it. A click on Allow needs `pointerRest` of it.
        public var restStart: Double?
        /// The control the pointer hovers, which owns `restStart`.
        public var hoverControl: ConfirmControl?
        public func remaining(at time: Double) -> Double {
            let paused = pausedFor + (hoverStart.map { time - $0 } ?? 0)
            return max(0, total - (time - start - paused))
        }

        /// Whether a click on Allow would count at `time` (Freefall's own input
        /// aside): the pill is `approveSettle` old and the user's pointer has
        /// rested on it `pointerRest`. The pill dims Allow until then.
        public func armed(at time: Double) -> Bool {
            time - start >= BuddyModel.approveSettle && restStart.map { time - $0 >= BuddyModel.pointerRest } ?? false
        }
    }

    /// A drawing on the overlay. Shapes: circle, rect (inspect), highlight,
    /// arrow (from `rect.origin` to `end`), label (a bubble next to `rect`),
    /// text. Fades out over its last `fade` seconds.
    public struct Ink: Identifiable, Equatable {
        public var id = UUID()
        public var shape: String
        public var rect: CGRect  // global points
        public var color: Color
        public var until: Double
        public var text: String?
        /// Arrow head, global points.
        public var end: CGPoint?
        /// Draw only inside these rects (the target app's windows, global
        /// points); nil draws anywhere.
        public var clip: [CGRect]?
        public var fade: Double = 0.8

        public func opacity(at t: Double) -> Double {
            guard fade > 0 else { return t < until ? 1 : 0 }
            return max(0, min(1, (until - t) / fade))
        }
    }

    /// How long Guide ink and points stay up (seconds), fading at the end.
    public static let guideInkSeconds = 6.0

    @Published public var state: BuddyState = .idle
    @Published public var labelText: String = ""
    @Published public private(set) var pose = Pose()
    @Published public var bubble: Bubble?
    @Published public var confirm: Confirm?
    @Published public var micLevel: Double = 0
    @Published public var ink: [Ink] = []
    @Published public var visible = true
    /// True while the active session captures the whole screen (not Private mode).
    @Published public var sharingWholeScreen = false
    @Published public private(set) var burstStart: Double?
    @Published public private(set) var ripple: (point: CGPoint, time: Double)? {
        didSet {}
    }

    public var followPointer = true
    /// Global frame of the visible pill (for click routing), set by the view.
    public var pillRect: CGRect?
    /// Global frame of the Stop button on the shown label pill or capsule.
    public var stopRect: CGRect?
    /// With the companion off: where the fixed capsule sits (Quartz global
    /// top-left, ActivityIndicator.capsuleOrigin); nil while none is due.
    @Published public var capsuleOrigin: CGPoint?
    /// Global frame of the shown capsule, set by the view.
    public var capsuleRect: CGRect?
    /// While paused, the label pill keeps the width it had when it was
    /// acting, so Stop stays under the pointer. Moving onto Stop is a touch
    /// that pauses the task, and the shorter "Paused" pulled Stop away.
    public private(set) var holdWidth: CGFloat?

    var shownRect: CGRect? { visible ? pillRect : capsuleRect }

    /// The width to hold after a state change: the shown width when an
    /// acting pill pauses, the held one through Paused to Stopped, none
    /// once it leaves the paused state.
    static func holdWidth(entering s: BuddyState, from old: BuddyState, shown: CGFloat?, held: CGFloat?) -> CGFloat? {
        guard s == .paused else { return nil }
        if old == .paused { return held }
        return acts(old) ? shown : nil
    }

    static func acts(_ s: BuddyState) -> Bool { s != .idle && s != .listening && s != .paused }

    /// How long the buddy waits after a touch paused it, seconds; it keeps
    /// waiting while the pointer is over its pill.
    static let pausedHold = 4.0

    /// The pointer is over the paused pill (with a margin): hold the buddy still.
    func holdsOverPausedPill(pointer: CGPoint) -> Bool {
        guard state == .paused, visible, let r = pillRect else { return false }
        return r.insetBy(dx: -16, dy: -16).contains(pointer)
    }

    /// Whether the live pill currently displays the whole-screen sharing badge.
    public var showsWholeScreenBadge: Bool {
        ActivityIndicator.showsWholeScreenBadge(sharingWholeScreen: sharingWholeScreen, state: state)
    }

    /// What the indicator shows now (ActivityIndicator.kind).
    public var indicatorKind: ActivityIndicator.Kind {
        ActivityIndicator.kind(state: state, companionOn: visible, confirmPending: confirm != nil,
                               sharingWholeScreen: sharingWholeScreen)
    }

    /// True while something besides the idle breath is animating: flying,
    /// the mic, a countdown, a bubble, ink, an error shake or a landing
    /// callback. The overlay steps at 60 Hz then and breathes at 12 Hz
    /// otherwise (see `OverlayController.stepInterval`).
    public var wantsFastSteps: Bool {
        if flight != nil || tracePath != nil || !landing.isEmpty || errorStart != nil { return true }
        if rawLevel > 0 || ripple != nil { return true }
        // Wake just before a Guide hold ends so the first spring step back
        // to a still pointer doesn't span an entire 12 Hz idle tick.
        if let end = holdUntil, visible, followPointer, end - pose.time <= 0.1 { return true }
        let current = state
        if current != .idle && current != .listening && current != .paused { return true }
        return micLevel > Self.quietLevel || bubble != nil || confirm != nil || burstStart != nil || !ink.isEmpty
    }
    public var onStop: (() -> Void)?
    public var onConfirm: ((String, Bool) -> Void)?

    var flight: Flight?
    var landing: [(Double, () -> Void)] = []
    var velocity = CGPoint.zero
    var lastAdvance: Double = 0
    var lastStateChange: Double = 0
    var errorStart: Double?
    var stateReset: Double?
    private static let quietLevel = 0.001
    private var rawLevel: Double = 0

    public init() {
        let p = Displays.pointer
        pose.tip = CGPoint(x: p.x + Theme.Buddy.restOffset.width, y: p.y + Theme.Buddy.restOffset.height)
    }

    public static var now: Double { CACurrentMediaTime() }

    // MARK: - Commands from the session

    public func setLabel(_ label: String, detail: String? = nil) {
        let s = BuddyState(label: label)
        set(state: s, text: s == .working ? String((detail ?? label).prefix(28)) : (s == .idle ? "" : label))
    }

    public func set(state s: BuddyState, text: String? = nil) {
        let changed = s != state
        holdWidth = Self.holdWidth(entering: s, from: state, shown: changed && !labelText.isEmpty ? shownRect?.width : nil,
                                   held: holdWidth)
        if changed, visible, s == .paused, Self.acts(state) {
            // The move that paused it is on its way to Stop: the buddy and
            // its pill wait there instead of following the pointer.
            holdUntil = max(holdUntil ?? 0, Self.now + Self.pausedHold)
        }
        state = s
        labelText = text ?? s.word
        if changed {
            lastStateChange = Self.now
            Announcer.shared.announce("Freefall is \(labelText.isEmpty ? "idle" : labelText)")
        }
        errorStart = s == .error ? Self.now : nil
        if s == .done { burstStart = Self.now }
        stateReset = (s == .error || s == .done) ? Self.now + 4 : nil
        if s != .waiting, let c = confirm {
            // Never drop a pending confirmation silently: the brain is blocked
            // on the reply. Leaving the waiting state answers no.
            confirm = nil
            cancelPreview()  // the previewed line will not run
            onConfirm?(c.id, false)
        }
    }

    /// A few plain words on the pill: 40 characters at most, never cut mid-word.
    public func showError(_ text: String) { set(state: .error, text: CompanionNotice.fit(text)) }

    public func say(_ text: String, at now: Double = BuddyModel.now) {
        bubble = Bubble(text: text, style: .say, start: continued(text, at: now) ?? now)
    }

    /// The words so far of a say line still streaming: the same bubble, its
    /// type-on going on from where it is as more words (and then the complete
    /// line, `say`) arrive.
    public func sayPartial(_ text: String, at now: Double = BuddyModel.now) {
        bubble = Bubble(text: text, style: .say, start: continued(text, at: now) ?? now, partial: true)
    }

    /// The streamed words' line did not run: they go, as if never shown.
    public func withdrawPartialSay() { if bubble?.partial == true { bubble = nil } }

    /// The start that keeps a streaming bubble's typed-on characters where
    /// they are when `text` (which begins with them) replaces its text; nil
    /// when there is no such bubble and `text` starts a new one.
    func continued(_ text: String, at now: Double) -> Double? {
        guard let b = bubble, b.partial, b.style == .say, text.hasPrefix(b.text) else { return nil }
        // Half a character in, so rounding never takes one back.
        return now - (Double(b.visible(at: now)) + 0.5) * Bubble.perChar(text.count)
    }
    public func transcript(_ text: String) { bubble = Bubble(text: text, style: .transcript, start: Self.now) }

    /// Who answered the confirmation pill; logged with every approval.
    public enum ConfirmSource: String, Sendable {
        case click, key
        case accessibility = "accessibility action"
        case program  // Freefall itself: a time-out, a state change, a demo
    }

    /// No approval counts in the first `approveSettle` seconds of a pill: an
    /// input already on its way (a Return from the agent's typed line, a
    /// click near where the pill appears) cannot press it.
    public static let approveSettle = 1.0
    /// A click or key on Allow also needs the user's pointer resting on the
    /// pill this long first. The pill stops just below where the pointer
    /// was, so a click on its way to the window underneath can cross it;
    /// resting there pauses the countdown, so this costs no time. Pointer
    /// moves Freefall posts never count. Cancel, Esc and the time-out never
    /// wait on it.
    public static let pointerRest = 0.8
    var clock: () -> Double = { BuddyModel.now }
    /// Why the input being handled now cannot be the user's (it was posted
    /// by Freefall, or the executor is acting), or nil.
    var injectedReason: () -> String? = { BuddyModel.liveInjectedReason() }
    /// Local log lines (approvals and ignored approvals, with their source).
    public var onLog: ((LogLine) -> Void)?

    static func liveInjectedReason() -> String? {
        if let e = (NSApp as NSApplication?)?.currentEvent, InjectedInput.isOurs(e.cgEvent) {
            return "the event was posted by Freefall"
        }
        return InjectedInput.shared.posting ? "Freefall was posting input" : nil
    }

    /// Why this approval does not count, or nil. `rested` is how long the
    /// user's pointer has rested on the pill (nil: it is not resting there);
    /// a click or key needs `pointerRest` of it.
    static func approvalRefusal(sinceShown: Double, injected: String?, source: ConfirmSource = .program,
                                rested: Double? = nil) -> String?
    {
        if sinceShown < approveSettle { return "it came less than \(approveSettle) s after the pill appeared" }
        if let injected { return injected }
        guard source == .click || source == .key else { return nil }
        guard let rested else { return "the pointer was not resting on the pill" }
        if rested < pointerRest { return "the pointer rested on the pill less than \(pointerRest) s" }
        return nil
    }

    public func requestConfirm(id: String, summary: String, countdown: Double) {
        confirm = Confirm(id: id, summary: summary, total: max(1, countdown), start: clock())
        set(state: .waiting, text: "Waiting for you")
        Announcer.shared.announce("Freefall wants to \(summary.lowercased()). Cancels in \(Int(countdown)) seconds", high: true)
    }

    /// A "no" always counts, at once. A "yes" counts only from the user:
    /// never in the first `approveSettle` seconds, never from input Freefall
    /// posted, and a click or key only once the user's pointer has rested on
    /// the pill `pointerRest`.
    public func answerConfirm(_ approved: Bool, source: ConfirmSource = .program, from control: ConfirmControl? = nil) {
        guard let c = confirm else { return }
        if approved {
            let t = clock()
            if source == .click, let control, c.hoverControl != control {
                onLog?("confirmation \(id: c.id): approval by \(public: source.rawValue) ignored: the pointer was not resting on this control")
                return
            }
            if let why = Self.approvalRefusal(sinceShown: t - c.start, injected: injectedReason(), source: source,
                                              rested: c.restStart.map { t - $0 })
            {
                onLog?("confirmation \(id: c.id): approval by \(public: source.rawValue) ignored: \(public: why)")
                return
            }
            onLog?("confirmation \(id: c.id) approved (\(public: source.rawValue))")
        }
        confirm = nil
        if !approved { cancelPreview() }  // declined or timed out: the previewed line will not run
        onConfirm?(c.id, approved)
        set(state: approved ? .working : .idle)
    }

    /// The pointer is over `control` (`inside`, called on every move) or has
    /// left it. Any hover pauses the countdown. The rest a click needs starts
    /// only from a move Freefall did not post; a move it posts restarts it.
    /// Each control has its own rest: moving onto the other one starts over,
    /// and a late exit from a control the pointer already left is ignored.
    public func hoverConfirm(_ inside: Bool, on control: ConfirmControl = .pill) {
        guard var c = confirm else { return }
        let t = clock()
        if inside {
            if c.hoverControl != control {
                if c.hoverControl != nil {
                    if let h = c.hoverStart { c.pausedFor += t - h }
                    c.hoverStart = t
                    c.restStart = nil
                }
                c.hoverControl = control
            }
            if c.hoverStart == nil { c.hoverStart = t }
            if injectedReason() != nil { c.restStart = nil } else if c.restStart == nil { c.restStart = t }
        } else {
            guard c.hoverControl == nil || c.hoverControl == control else { return }
            Self.endHover(&c, at: t)
        }
        if c != confirm { confirm = c }
    }

    /// The overlay's 60 Hz poll: whether the pointer is over anything that
    /// takes clicks, and which confirmation controls it is on (`ConfirmControl`
    /// bits). Off the control that owns the rest, the rest ends even when
    /// AppKit never sent the hover exit (a fast move off the pill, or onto the
    /// other control), so a later click never counts at once.
    public func pointerPolled(overPill: Bool, overControls mask: UInt8? = nil) {
        guard var c = confirm else { return }
        var off = !overPill
        if let mask, let owner = c.hoverControl, mask & owner.rawValue == 0 { off = true }
        guard off else { return }
        Self.endHover(&c, at: clock())
        if c != confirm { confirm = c }
    }

    private static func endHover(_ c: inout Confirm, at t: Double) {
        if let h = c.hoverStart { c.pausedFor += t - h; c.hoverStart = nil }
        c.hoverControl = nil
        c.restStart = nil
    }

    // Flights and raw mic input start before the next published pose.
    let animationStarted = PassthroughSubject<Void, Never>()

    public func setMicLevel(_ level: Double) {
        // Use the same silence threshold for waking and finishing the
        // release. Tiny nonzero samples must not keep the meter running.
        let wasQuiet = rawLevel == 0
        rawLevel = level > Self.quietLevel ? min(1, level) : 0
        if wasQuiet && rawLevel > 0 { animationStarted.send() }
    }

    public func draw(_ i: Ink) {
        ink.append(i)
        if ink.count > 24 { ink.removeFirst(ink.count - 24) }
    }

    /// `clear`, and Esc: every drawing goes at once.
    public func clearInk() {
        if !ink.isEmpty { ink.removeAll() }
        holdUntil = nil
        tracePath = nil
    }

    /// While set and in the future, the companion stays where it landed
    /// instead of following the pointer (a Guide point).
    public private(set) var holdUntil: Double?

    /// Guide: fly to a target and stay there for `hold` seconds. The user's
    /// real pointer never moves: only the overlay does.
    public func point(to target: CGPoint, hold: Double = BuddyModel.guideInkSeconds) {
        fly(to: target)
        holdUntil = Self.now + hold + (flight?.duration ?? 0)
    }

    /// The current flight (or where it parked) is a gate preview: nothing was
    /// clicked, so it lands with no ripple and `cancelPreview` takes it back.
    public private(set) var previewing = false
    /// Whether the current flight ends with a click ripple.
    var flightRipples = true

    /// The gate is deciding a line that acts at `target`: fly there now, as
    /// feedback only. No ripple on landing; the line itself, if it comes,
    /// flies again with the normal `fly(to:)`.
    public func preview(to target: CGPoint) {
        fly(to: target)
        flightRipples = false
        previewing = true
    }

    /// The previewed line will not run (blocked, declined, timed out, stopped,
    /// or dropped by the brain): end the flight and go back to the pointer,
    /// instead of staying parked on a target nothing acts on. No ripple.
    public func cancelPreview(pointer: CGPoint = Displays.pointer) {
        guard previewing else { return }
        previewing = false
        holdUntil = nil
        let home = CGPoint(x: pointer.x + Theme.Buddy.restOffset.width, y: pointer.y + Theme.Buddy.restOffset.height)
        var p = pose
        p.trail = []
        p.tilt = 0
        p.scale = 1
        if Theme.Motion.reduce {
            p.tip = home
            flight = nil
        } else {
            flight = Flight.plan(from: p.tip, to: home, at: Self.now)
        }
        pose = p
        flightRipples = false
    }

    /// Drive: the pill was over a press point. The companion flies to
    /// `corner` and waits there, clear of it, until `endPark` (the command
    /// ended) or the next flight. No ripple: nothing is clicked there.
    public func park(at corner: CGPoint) {
        fly(to: corner)
        flightRipples = false
        holdUntil = Double.infinity
    }

    /// The command the companion parked for ended: it may follow again.
    public func endPark() {
        guard holdUntil == Double.infinity else { return }
        holdUntil = nil
    }

    /// Fly the tip to a global point; `then` runs 50 ms after landing (the click).
    public func fly(to target: CGPoint, then: (() -> Void)? = nil) {
        animationStarted.send()
        let t = Self.now
        holdUntil = nil
        previewing = false
        flightRipples = true
        if Theme.Motion.reduce {
            pose.tip = target
            flight = nil
            if let then { landing.append((t + 0.15, then)) }
            return
        }
        flight = Flight.plan(from: pose.tip, to: target, at: t)
        if let then, let f = flight { landing.append((f.startTime + f.duration + 0.05, then)) }
    }

    /// Ink: fly to the start of `points`, then move along them for `duration`
    /// seconds, like a hand holding the pen. Returns when the ink starts
    /// (seconds from now). Reduce Motion: no flight, no trace, 0.
    @discardableResult
    public func trace(_ points: [CGPoint], duration: Double) -> Double {
        guard let first = points.first, !Theme.Motion.reduce else { return 0 }
        fly(to: first)
        let t = Self.now
        let begin = (flight.map { $0.startTime + $0.duration } ?? t) + 0.05
        tracePath = (points, begin, duration)
        holdUntil = begin + duration + 1.5
        return begin - t
    }

    var tracePath: (points: [CGPoint], start: Double, duration: Double)?

    /// Async variant for the executor: returns once the Drop has landed.
    public func flyAndLand(to target: CGPoint) async {
        await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
            DispatchQueue.main.async { self.fly(to: target) { c.resume() } }
        }
    }

    public func clickRipple(at p: CGPoint) { ripple = (p, Self.now) }

    // MARK: - Frame step

    public func advance(pointer: CGPoint, now t: Double = BuddyModel.now) {
        let dt = lastAdvance == 0 ? 1.0 / 60 : min(0.05, t - lastAdvance)
        lastAdvance = t
        var p = pose
        p.time = t
        // mic level: 40 ms attack, 180 ms release
        let tau = rawLevel > micLevel ? 0.04 : 0.18
        let lv = micLevel + (rawLevel - micLevel) * (1 - exp(-dt / tau))
        if abs(lv - micLevel) > 0.002 {
            micLevel = lv
        } else if rawLevel == 0 && micLevel != 0 {
            // Finish the release even when the last step is too small to publish.
            micLevel = 0
        }

        if holdsOverPausedPill(pointer: pointer) { holdUntil = max(holdUntil ?? 0, t + 0.5) }
        if let tr = tracePath, t >= tr.start, flight.map({ $0.finished(at: t) }) ?? true {
            flight = nil  // landed on the pen's start
            let done = t >= tr.start + tr.duration
            p.tip = (done ? tr.points.last : Polyline.point(tr.points, at: (t - tr.start) / max(tr.duration, 0.01))) ?? p.tip
            p.trail = []
            p.tilt = 0
            p.scale = 1
            if done { tracePath = nil }
        } else if let f = flight {
            let pz = f.pose(at: t)
            p.tip = pz.point
            p.tilt = pz.tilt
            p.scale = pz.scale
            p.trail = f.trail(at: t).enumerated().map { TrailDot(id: $0.offset, point: $0.element.0, size: $0.element.1, alpha: $0.element.2) }
            if f.finished(at: t) {
                flight = nil
                p.trail = []
                p.tilt = 0
                p.scale = 1
                if flightRipples { clickRipple(at: f.end) }
            }
        } else if followPointer && state != .working && state != .waiting && !(holdUntil.map { t < $0 } ?? false) {
            // Critically-damped-ish spring toward pointer + rest offset.
            let target = CGPoint(x: pointer.x + Theme.Buddy.restOffset.width, y: pointer.y + Theme.Buddy.restOffset.height)
            let k = 120.0, damp = 2 * sqrt(k) * 0.72
            let ax = k * (target.x - p.tip.x) - damp * velocity.x
            let ay = k * (target.y - p.tip.y) - damp * velocity.y
            velocity = CGPoint(x: velocity.x + ax * dt, y: velocity.y + ay * dt)
            p.tip = CGPoint(x: p.tip.x + velocity.x * dt, y: p.tip.y + velocity.y * dt)
            p.trail = []
        }
        // landing callbacks
        if !landing.isEmpty {
            let due = landing.filter { $0.0 <= t }
            landing.removeAll { $0.0 <= t }
            due.forEach { $0.1() }
        }
        // idle breathing 2 s after the last state change
        if !Theme.Motion.reduce, flight == nil, t - lastStateChange > 2 {
            p.breath = (1 - cos(2 * .pi * (t - lastStateChange - 2) / Theme.Buddy.breathPeriod)) / 2
        } else {
            p.breath = 0
        }
        // error shake: 3 cycles, 6 pt, 0.4 s
        if let e = errorStart, t - e < 0.4, !Theme.Motion.reduce {
            p.shake = 6 * sin((t - e) / 0.4 * 3 * 2 * .pi) * (1 - (t - e) / 0.4)
        } else {
            p.shake = 0
        }
        if let r = stateReset, t > r { stateReset = nil; set(state: .idle, text: "") }
        if let b = bubble, b.expired(at: t) { bubble = nil }
        if let c = confirm, c.remaining(at: t) <= 0 {
            answerConfirm(false)
            showError("Timed out. Action cancelled.")
        }
        if ink.contains(where: { $0.until < t }) { ink.removeAll { $0.until < t } }
        if let h = holdUntil, t >= h { holdUntil = nil; velocity = .zero }
        if let r = ripple, t - r.time > 0.6 { ripple = nil }
        if let b = burstStart, t - b > 0.7 { burstStart = nil }
        pose = p
    }
}

/// VoiceOver announcements, throttled to one per 1.5 s (high priority skips the throttle).
public final class Announcer {
    public static let shared = Announcer()
    var last: Double = 0
    public func announce(_ text: String, high: Bool = false) {
        let t = CACurrentMediaTime()
        guard high || t - last > 1.5 else { return }
        last = t
        let priority: NSAccessibilityPriorityLevel = high ? .high : .medium
        NSAccessibility.post(element: NSApp as Any, notification: .announcementRequested,
                             userInfo: [.announcement: text, .priority: priority.rawValue])
    }
}
