import AppKit
import Carbon
import Foundation
import FreefallCore

public struct SessionConfig {
    public var brainURL = URL(string: Freefall.defaultBrainURL)!
    /// Background (acting, pointer untouched) by default; Dry-run on request.
    public var mode: InputMode = .background
    public var driveConsent = false
    /// The owner token of the brain the app started (BrainProcess), proved
    /// (never sent) in session.create so that brain honors the user's Drive
    /// consent, confirmations and Live provider, and required back from it
    /// before anything else leaves the app. nil for any other brain: there
    /// the brain's own settings decide and this client can only be stricter.
    public var ownerToken: String?
    public var targetApp: String?
    /// `screen` (default): stream the whole display. `app`: Private mode.
    public var captureMode: CaptureMode = .defaultMode
    /// Ask before sending, deleting, paying or entering credentials. Off: ask
    /// only before quitting an app or closing a window or tab.
    public var confirmations = true
    /// How long the confirmation pill waits before answering no. The brain's
    /// countdown is a backstop (it keeps the request open longer); Settings
    /// picks this shorter one. 10 matches the old hard cap.
    public var confirmCountdown: Double = 10
    public var capture = CaptureOptions()
    /// Private mode with a target app: frames, element tables, AX answers and
    /// the reported frontmost app stay limited to that app.
    public var isPrivate: Bool { captureMode.guardsFrames(targetApp: targetApp) }
    public var captureEnabled = true
    /// Without an overlay (freefall-client), confirmations are answered by this policy.
    public var autoConfirm: Bool? = nil
    public var staleMs: Double = 1500
    /// The companion flies to each pointer or element action. It flies
    /// alongside the action: the action never waits for it to land.
    public var flyToTargets = true
    /// Stop a running command when the user touches the mouse or keyboard.
    /// nil = by mode: on for drive and dry-run, off for background (the user
    /// keeps working while Freefall acts inside another app; Esc twice still
    /// stops everything).
    public var interruptOnUserInput: Bool? = nil
    /// Guide never acts, so the user's own clicks (following the pointer)
    /// never stop it.
    public var interruptsOnInput: Bool { interruptOnUserInput ?? (mode != .background && mode != .guide) }
    /// How much pointer motion counts as a takeover (Settings > Safety).
    /// Applies in Drive and Dry-run; Background keeps Standard.
    public var pointerTolerance: PointerTolerance = .standard
    public var takeoverTolerance: PointerTolerance { pointerTolerance.effective(for: mode) }
    /// Live mode: play the agent's voice (brain -> client PCM). Off for freefall-client.
    public var speakLive = false
    /// This client streams the microphone (the app). The command-line client
    /// streams none, so its overlay never shows Listening: Live sees the
    /// screen there but hears nothing (public #1182).
    public var sendsMicrophone = true
    /// Spoken `say` lines (Settings > Voice). nil = silent (freefall-client default).
    public var speech: SpeechSettings?
    /// The OpenAI key for the optional cloud voice, read only when it is picked.
    public var speechKey: () -> String? = { nil }
    /// Push to talk's last speech path (OnDeviceSpeech.swift): nil = none
    /// (freefall-client). The app passes Apple's on-device recognizer.
    public var onDeviceSpeech: OnDeviceRecognizer?
    /// The language Apple's on-device speech listens for.
    public var speechLocale: Locale = .current
    /// Install the listen-only takeover tap. Drive always installs it; only
    /// the app's `--self-test` (a dry run) turns it off, so the test never
    /// asks for Input Monitoring.
    public var inputTap = true
    /// With capture off: send a plain gray frame twice a second instead of
    /// the screen. Only the app's `--self-test` uses it, with the scripted
    /// Demo model (which never looks at the frame), so the test proves the
    /// brain and the session without recording anything.
    public var blankFrames = false
    /// The model sees its own drawings in the frames (Settings > Drawings,
    /// on by default). Full-screen capture only: Private mode frames never
    /// hold the drawing layer.
    public var drawingsVisible = true
    public init() {}
}

/// Where Guide showed something, in global points (for logs and tests).
public struct GuideMark: Equatable, Sendable {
    public var kind: String  // point | clear | a draw shape (box, circle, arrow, step, answer...)
    public var point: CGPoint?
    public var rect: CGRect?
    public var label: String?
    public init(kind: String, point: CGPoint? = nil, rect: CGRect? = nil, label: String? = nil) {
        self.kind = kind
        self.point = point
        self.rect = rect
        self.label = label
    }
}

/// What the UI (or freefall-client) hears about. All callbacks run on the main queue.
public struct SessionEvents {
    public var log: (LogLine) -> Void = { _ in }
    public var connected: (SessionCreated) -> Void = { _ in }
    public var disconnected: (String) -> Void = { _ in }
    public var label: (LabelUpdated) -> Void = { _ in }
    public var task: (TaskUpdated) -> Void = { _ in }
    public var clock: (ClockReport) -> Void = { _ in }
    public var say: (String) -> Void = { _ in }
    public var error: (ErrorEvent) -> Void = { _ in }
    public var commandDone: (WireCommand, ExecOutcome) -> Void = { _, _ in }
    public var safety: (SafetyEvent, Bool) -> Void = { _, _ in }  // (event, finished)
    public var frame: (CapturedFrame) -> Void = { _ in }
    /// A current, fixed-text capture problem ended; a safe real frame flowed.
    public var captureRecovered: (String) -> Void = { _ in }
    public var liveState: (LiveState) -> Void = { _ in }
    public var liveTranscript: (LiveTranscript) -> Void = { _ in }
    public var liveActivity: (LiveActivity) -> Void = { _ in }
    public var axQuery: (AXQuery, Int, Double) -> Void = { _, _, _ in }  // (query, elements, ms)
    /// A point or ink line was shown on the overlay.
    public var guide: (GuideMark) -> Void = { _ in }
    public init() {}
}

/// The client half of PROTOCOL.md: streams frames up, runs commands down,
/// acknowledges every line, NACKs on user input, releases held input on stop.
public final class ClientSession {
    public let config: SessionConfig
    /// Pill timeout, copied from `config` so Settings can change it on the
    /// session that is already open.
    public var confirmCountdown: Double
    /// Live voice playback, copied from `config` so turning spoken replies off
    /// in Settings silences the session that is already open.
    /// Always false while `Freefall.voiceOutput` is off: Live replies in text.
    public var speakLive: Bool {
        didSet {
            if !Freefall.voiceOutput { speakLive = false; return }  // never touches the lazy player
            if oldValue, !speakLive { voice?.flush() }
        }
    }
    public var events = SessionEvents()
    public let clock = SessionClock()
    public let executor: Executor
    public let connection: BrainConnection
    public let overlay: OverlayController?
    public private(set) var sessionID: String?
    public private(set) var busy = false
    public private(set) var stopped = false
    /// `close()` ran. Unlike `stopped`, which the user's Stop and Escape set
    /// too, it never clears.
    private(set) var closed = false
    private var planning = false
    private var takeoverPending = false
    var acceptsTakeover: Bool {
        config.interruptsOnInput && !takeoverPending && !stopped &&
            (planning || busy || !executor.held.isEmpty)
    }
    var capturer: ScreenCapturer?
    var tap: UserInputTap?
    /// Replaced in tests, so no real input tap is needed.
    var makeTap: (SessionClock) -> UserInputTap = { UserInputTap(clock: $0) }
    /// Drive's ask for post-event and Input Monitoring access (prompts at
    /// most once each, and only when the preflight says no). Replaceable in tests.
    var requestPostAccess: () -> Bool = { CGEventPoster.ensurePostAccess() }
    var requestListenAccess: () -> Bool = { UserInputTap.ensureListenAccess() }
    var history: FrameHistory
    var frames: [UInt32: Mapping] = [:]
    var latest: Mapping? {
        didSet { latestMappingLock.withLock { _latestMapping = latest } }
    }
    private let latestMappingLock = NSLock()
    private var _latestMapping: Mapping?
    func currentLatestMapping() -> Mapping? { latestMappingLock.withLock { _latestMapping } }
    /// Runs dry-run commands. Internal so tests can read what it recorded.
    let simulation = Executor(mode: .dryRun)
    /// Changes on every stop. A command checks it on the executor queue right
    /// before it runs, and `halt` changes it before it waits on that queue,
    /// so a command still queued when the user stops never posts input.
    private var generation: UUID {
        get { generationLock.withLock { _generation } }
        set { generationLock.withLock { _generation = newValue } }
    }
    private var _generation = UUID()
    /// Names the on-device transcription that may still finish. Stop, double
    /// Esc, closing, the brain's "Paused" and a new push to talk change it, so
    /// a transcript Apple hands back after any of them is dropped: it neither
    /// sends text nor resumes input nor shows an error. Read off the main
    /// thread while Apple's recognizer runs, so it shares the lock.
    private var speechTurn: UUID {
        get { generationLock.withLock { _speechTurn } }
        set { generationLock.withLock { _speechTurn = newValue } }
    }
    private var _speechTurn = UUID()
    private let generationLock = NSLock()

    /// Drop the on-device transcription in flight, if any.
    private func cancelOnDeviceSpeech() { speechTurn = UUID() }

    func backend(for command: WireCommand) -> Executor? {
        guard !stopped else { return nil }
        if command.mode == InputMode.dryRun.rawValue { return simulation }
        guard command.mode == config.mode.rawValue,
              config.mode != .drive || config.driveConsent else { return nil }
        return executor
    }

    var queue: [WireCommand] = []
    var inFlight: WireCommand?
    /// The `wait` line being waited on (its cmd_id), while it is `inFlight`.
    var waitingOn: String?
    /// A `wait` is the line in flight: the state timer reports, focus read
    /// included, though the session stays busy (public #3589).
    var waitInFlight: Bool { waitingOn != nil && inFlight?.cmd_id == waitingOn }
    /// Input this session started and has not finished: a command queued or
    /// running, or a key or mouse button still held. Stop clears all of it.
    public var inputUnfinished: Bool { inFlight != nil || !queue.isEmpty || !executor.held.isEmpty }
    let work = DispatchQueue(label: "freefall.exec")
    /// The task whose opens decide where web links go (Executor.openedApp).
    var openedForTask: String?

    /// Which task now owns Executor.openedApp after an update, and whether
    /// the remembered app must be forgotten. A new task starts empty. When
    /// the tracked task ends, a later direct link must not inherit its
    /// browser, also when the same id becomes active again. Another task
    /// ending changes nothing.
    static func linkBrowserOwner(tracked: String?, id: String, state: String) -> (owner: String?, forget: Bool) {
        if state == "active" { return id == tracked ? (tracked, false) : (id, true) }
        if id == tracked, state == "done" || state == "stopped" { return (nil, true) }
        return (tracked, false)
    }
    let axWork = DispatchQueue(label: "freefall.ax")
    /// The app an AX read looks at, and a target's process by name. Tests
    /// swap them to see which process would have been read.
    var appForAX: (String?, ProcessIdentity?) -> NSRunningApplication? = { AXSearch.app(target: $0, bound: $1) }
    var processByName: (String) -> pid_t? = { ScreenCapturer.targetProcess($0)?.processIdentifier }
    /// Private mode with no process bound yet (capture not started) or any
    /// more (it stopped): AX answers and state reports read no process at
    /// all, never the first one with the target's name (public #3209).
    var privateUnbound: Bool { config.isPrivate && capturer?.bound == nil }
    public private(set) var live: LiveState?
    /// Whether the app's microphone is capturing right now (push to talk
    /// held, or Live on). The app owns the microphone, so it answers; nil
    /// counts Live alone. Read on the main thread, where brain events land.
    public var microphoneOpen: (() -> Bool)?
    /// Live voice playback; nil, and never made, while `Freefall.voiceOutput` is off.
    lazy var voice: VoicePlayer? = Freefall.voiceOutput ? VoicePlayer() : nil
    var lastState: ClientState?
    var lastFocus: (role: String, title: String, context: String, chrome: Bool?)?
    var lastFocusAfter: String?  // the last command run when `lastFocus` was read
    var lastFocusBundle: String?  // the bundle id of the app `lastFocus` was read in
    var lastRanCmd: String?  // cmd_id of the last command this client finished
    var lastFinishedAt: Double?  // session clock, when `lastRanCmd` finished
    /// The companion parked in a corner for the command in flight (`moveOwnPill`).
    var pillParked = false
    /// Lets the parked companion follow again. Replaceable in tests.
    var endPillPark: () -> Void = {}

    /// The command the pill parked for ended (finished, or dropped by a stop
    /// or takeover): it may follow again.
    func releasePillPark() {
        guard pillParked else { return }
        pillParked = false
        endPillPark()
    }
    /// NSWorkspace.didActivateApplicationNotification: report state at once (ClientSession+Activation).
    var activationObserver: NSObjectProtocol?
    /// Event-driven macOS AXObserver watcher for the active/target app.
    let axWatcher = AXUIWatcher()
    var axRefreshWork: DispatchWorkItem?
    /// Bounded wait (seconds) when a focus read returns `nil` mid-transition
    /// right after an action or activation. 0 disables the retry.
    var focusNilRetryBudget: TimeInterval = AXFocusResolution.defaultNilRetryBudget
    var focusNilRetryStep: TimeInterval = AXFocusResolution.defaultRetryStep
    /// The report a Drive click or element press waits to send
    /// (`reportAfterPointer`); an activation in its quiet window drops it.
    var pointerReportTicket: UUID?
    /// How long that report waits with no activation (a click that brings
    /// another app forward does so up to about 100 ms later).
    var pointerQuiet: TimeInterval = 0.15
    /// Runs the pointer report after the quiet wait. Replaceable in tests.
    var pointerQuietAfter: (TimeInterval, @escaping () -> Void) -> Void = { delay, run in
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: run)
    }
    /// The container (sheet, dialog, menu, popover, window) of each focus
    /// read, so Return and Space are refused when focus moved into a new one
    /// after the gate read it (`FocusGuard`). The reader is replaced in tests.
    var focusGuard = FocusGuard<AXContainer>()
    var readFocusContainer: (NSRunningApplication?) -> AXContainer? = { AXSearch.focusContainer(of: $0) }
    /// Whether the state timer may read focus (the Accessibility grant).
    /// Replaceable in tests, where the test runner has no grant.
    var axTrusted: () -> Bool = { AXPermission.trusted }
    /// The focused pop-up button's container while keys go to its open menu
    /// (`FocusGuard.allows(opener:)`). Replaceable in tests.
    var readFocusOpener: (NSRunningApplication?) -> AXContainer? = { AXSearch.focusOpener(of: $0) }
    /// The open menu an item sits in, as a focus read's container would name
    /// it. Replaceable in tests.
    var menuOfItem: (AXNode) -> AXContainer? = { item in
        item.parent.flatMap { $0.role == "AXMenu" ? AXContainer($0.element) : nil }
    }
    /// A menu item's name now, as the stale check compares it. Replaceable in tests.
    var titleOfItem: (AXNode) -> String = { AXSearch.menuItemTitle($0) }
    /// The open menu read with each focus read (`AXSearch.menuSnapshot`).
    /// Replaceable in tests.
    var readMenuSnapshot: (NSRunningApplication?) -> MenuSnapshot? = { AXSearch.menuSnapshot(of: $0) }
    /// Recent open-menu reads, newest last, at most `menuSnapshotsKept`.
    var menuSnapshots: [(t: Double, snapshot: MenuSnapshot)] = []
    static let menuSnapshotsKept = 16
    /// The menu items each published element table listed, by the frame it
    /// was for: rects in that frame's pixels. At most `frameMenuItemsKept` frames.
    var frameMenuItems: [UInt32: [(rect: CGRect, title: String)]] = [:]
    static let frameMenuItemsKept = 8

    func recordMenu(_ m: MenuSnapshot, at t: Double) {
        menuSnapshots.append((t, m))
        if menuSnapshots.count > Self.menuSnapshotsKept { menuSnapshots.removeFirst(menuSnapshots.count - Self.menuSnapshotsKept) }
    }

    /// The containers (window, sheet, dialog, popover or menu) the element
    /// table read for a frame covered, by frame seq: the screen the gate
    /// judged a line planned on that frame on. A line judged on a focus read
    /// may be checked from that read when the read's container is one of
    /// them (real-237: the Quick Event popover was on the turn's table, and
    /// main-window reads from before it opened still refused the Return).
    /// At most `frameContainersKept` frames; a frame not here proves nothing.
    var frameContainers: [UInt32: [AXContainer]] = [:]
    static let frameContainersKept = 16
    /// The containers of a table's entries, read on the AX queue with the
    /// table (`AXSearch.tableContainers`). Injectable for tests.
    var readTableContainers: ([ElementEntry<AXNode>]) -> [AXContainer] = { AXSearch.tableContainers($0) }

    func recordFrameContainers(seq: UInt32, containers: [AXContainer]) {
        frameContainers[seq] = containers
        while frameContainers.count > Self.frameContainersKept, let oldest = frameContainers.keys.min() {
            frameContainers[oldest] = nil
        }
    }

    func recordFrameMenuItems(seq: UInt32, entries: [ElementEntry<AXNode>]) {
        let items = entries.filter { $0.info.role == "AXMenuItem" }.map {
            (rect: CGRect(x: $0.info.x, y: $0.info.y, width: $0.info.w, height: $0.info.h),
             title: ($0.info.title ?? "").isEmpty ? ($0.info.label ?? "") : ($0.info.title ?? ""))
        }
        frameMenuItems[seq] = items
        while frameMenuItems.count > Self.frameMenuItemsKept, let oldest = frameMenuItems.keys.min() { frameMenuItems[oldest] = nil }
    }

    /// The open-menu stale exemption's item check: the item under the point
    /// now has the name the item there had on the line's frame, by every
    /// record of that frame that knows one (the frame's element table, the
    /// last open-menu read at or before it). No record: not proven, so the
    /// click stays stale.
    static func menuItemUnchanged(now: String, atFrame: [String?]) -> Bool {
        let known = atFrame.compactMap { $0 }
        return !known.isEmpty && known.allSatisfy { $0 == now }
    }
    var seenCmds = SeenCommands()  // each cmd_id runs once per session
    var readingFocus = false
    var stateTimer: Timer?
    /// The brain answered session.created and, for the brain the app
    /// started, proved it holds the owner token. Until then nothing leaves
    /// this client but session.create, and nothing the brain sends runs.
    var brainVerified = false
    /// The owner proof the brain must send back (nil: no owner token, any brain).
    var expectedBrainProof: String?
    /// Events, frames, audio and state may go to the brain, and its events
    /// run. With an owner token only once the brain proved it; a brain the
    /// user chose (no token) as before, though capture still waits for
    /// session.created.
    var mayTalk: Bool { brainVerified || config.ownerToken == nil }

    /// Speaks `say` lines; nil = silent. Replaceable (tests use a fake).
    public var speaker: SpeechEngine?

    /// For a drawing at a point: the window under it (the drawing follows it)
    /// and the password fields of the app to check (frames only). Tests
    /// replace it so they never read the real screen.
    public var drawLookup: (_ at: CGPoint, _ pid: pid_t?, _ window: Bool) -> (window: (id: UInt32, origin: CGPoint, pid: pid_t)?, fields: [CGRect]) = { p, pid, window in
        let win = window ? DrawOverlayController.window(at: p) : nil
        let owner = pid ?? win?.pid
        return (win, owner.map { SecureFields.rects(pid: $0) } ?? [])
    }

    public init(config: SessionConfig, overlay: OverlayController? = nil) {
        self.config = config
        confirmCountdown = config.confirmCountdown
        speakLive = Freefall.voiceOutput && config.speakLive
        self.overlay = overlay
        executor = Executor(mode: config.mode, targetApp: config.targetApp, clock: clock)
        executor.axWatcher = axWatcher
        executor.restrictClicksToTarget = config.captureMode.restrictsClicks(targetApp: config.targetApp)
        simulation.targetApp = config.targetApp  // element commands check the target even in dry-run
        connection = BrainConnection(url: config.brainURL)
        history = FrameHistory(staleMs: config.staleMs)
        let browser: () -> URL? = { [weak self] in
            guard let self, let target = self.config.targetApp else { return nil }
            let bound = self.capturer?.bound
            guard !self.config.isPrivate || bound != nil,
                  let bundle = AXSearch.app(target: target, bound: bound)?.bundleURL?.standardizedFileURL else { return nil }
            // Only an app registered for both web schemes, never an arbitrary URL handler.
            for scheme in ["https", "http"] {
                guard let sample = URL(string: "\(scheme)://example.com"),
                      NSWorkspace.shared.urlsForApplications(toOpen: sample).contains(where: { Executor.sameBundle($0, bundle) })
                else { return nil }
            }
            return bundle
        }
        executor.targetBrowser = browser
        // Private Drive types only while the app capture is bound to is in front.
        executor.boundTarget = { [weak self] in
            guard let self, self.config.isPrivate else { return nil }
            return self.capturer?.bound
        }
        simulation.targetBrowser = browser
        endPillPark = { [weak self] in self?.overlay?.model.endPark() }
        // Drive: the companion pill over a press point moves to the screen
        // corner farthest from the target app's window (Executor.ownPointRefusal).
        // Called on the executor's queue; the move runs on the main thread.
        executor.moveOwnPill = { [weak self] point in
            guard let self, let overlay = self.overlay, let d = Displays.containing(point) else { return false }
            let window = Executor.targetWindow(at: point, pid: self.executor.frontmostPID())
            let corner = Executor.farthestCorner(display: CGRect(x: d.x, y: d.y, width: d.widthPt, height: d.heightPt),
                                                 from: window)
            let moved = PillMove()
            let done = DispatchSemaphore(value: 0)
            DispatchQueue.main.async {
                defer { done.signal() }
                let m = overlay.model
                guard Executor.pillMayMove(companionVisible: m.visible, confirmPending: m.confirm != nil) else { return }
                m.park(at: corner)
                self.pillParked = true
                moved.value = true
                self.events.log("the companion pill moved to a screen corner, clear of a press point")
            }
            // A stop on the main thread can wait on this queue: never wait long.
            _ = done.wait(timeout: .now() + 0.3)
            return moved.value
        }
        // Drive: a press refused at a Freefall window that does not move names
        // it in the client log (T8 mail-005 left no way to tell which one).
        executor.onOwnWindowRefusal = { [weak self] kind in
            DispatchQueue.main.async { self?.events.log("a press was refused: Freefall's \(public: kind) is at that point") }
        }
        if Freefall.voiceOutput, let s = config.speech { setSpeech(s, key: config.speechKey) }
    }

    /// Whether the main thread moved the pill (`moveOwnPill`).
    final class PillMove: @unchecked Sendable { var value = false }

    /// Swap the voice (Settings > Voice changed): stops the old one first.
    /// Makes no speaker, and reads no key, while `Freefall.voiceOutput` is off.
    public func setSpeech(_ settings: SpeechSettings?, key: () -> String?) {
        speaker?.stop()
        speaker = Freefall.voiceOutput ? settings.flatMap { Speech.make($0, openAIKey: key) } : nil
        if let cloud = speaker as? OpenAISpeech {
            cloud.onError = { [weak self] m in DispatchQueue.main.async { self?.events.log("\(m)") } }
        }
    }

    /// Silence now (talk shortcut, Esc). Queued lines are dropped too.
    public func stopSpeaking() { speaker?.stop() }

    /// One Esc: stop talking and wipe the drawings (the brain hears it).
    /// Esc twice still stops everything.
    func escapePressed() {
        stopSpeaking()
        overlay?.model.clearInk()
        overlay?.drawing.store.clear(byUser: true)
    }

    /// What this client tells the brain it can do.
    var capabilities: [String] {
        var c = Freefall.capabilities
        if overlay != nil {
            c.append("say.stream")  // the bubble shows a say line's words as they stream
            c.append("draw")
            if config.drawingsVisible && config.captureMode == .screen && !config.isPrivate { c.append("draw.visible") }
        }
        return c
    }

    // MARK: - Lifecycle

    public func start() {
        KeyboardLayout.shared.warmUp()
        connection.onOpen = { [weak self] in self?.opened() }
        connection.onEvent = { [weak self] in self?.handle($0) }
        connection.onMedia = { [weak self] m in
            guard let self, self.mayTalk, m.kind == .voice, Freefall.voiceOutput, self.speakLive, !self.stopped else { return }
            self.voice?.play(m.payload)
        }
        connection.onClose = { [weak self] why in
            self?.events.disconnected(why)
            self?.close()
        }
        // Drive posts to the HID stream: ask macOS for it, or it is never granted.
        if config.mode == .drive { _ = requestPostAccess() }
        // Connect only after the takeover tap is installed in drive mode.
        if config.inputTap || config.mode == .drive {
            let t = makeTap(clock)
            t.tolerance = config.takeoverTolerance
            t.agentBusy = { [weak self] in self?.acceptsTakeover ?? false }
            t.onDecision = { [weak self] d, _ in
                DispatchQueue.main.async { self?.userInput(d) }
            }
            t.onEscape = { [weak self] in
                DispatchQueue.main.async { self?.escapePressed() }
            }
            if !t.start() {
                if config.mode == .drive {
                    // So Freefall is listed under Input Monitoring to turn on.
                    _ = requestListenAccess()
                    events.disconnected(InputReadiness.driveNeedsInputMonitoring)
                    return
                }
                events.log("input tap unavailable; user takeover detection is off")
            }
            tap = t
        } else {
            events.log("input tap off for this session")
        }
        connection.connect()
        let wholeScreen = config.captureEnabled && config.captureMode == .screen && !config.isPrivate
        if Thread.isMainThread {
            overlay?.model.sharingWholeScreen = wholeScreen
        } else {
            DispatchQueue.main.async { [weak self] in self?.overlay?.model.sharingWholeScreen = wholeScreen }
        }
        overlay?.model.onStop = { [weak self] in self?.userStop() }
        overlay?.model.onLog = { [weak self] line in self?.events.log(line) }
        overlay?.model.onConfirm = { [weak self] id, ok in
            self?.send(EventType.confirmReply, ConfirmReply(confirmID: id, approved: ok))
        }
        overlay?.drawing.store.onEvent = { [weak self] e in
            guard let self, !self.stopped else { return }
            self.send(EventType.drawEvent, e)
        }
        installCrashRelease()
    }

    public func close() {
        stopped = true
        closed = true
        cancelOnDeviceSpeech()
        connection.onEvent = nil
        connection.onOpen = nil
        connection.onClose = nil
        halt(nack: nil)
        (appObservers + screenObservers).forEach { NSWorkspace.shared.notificationCenter.removeObserver($0) }
        appObservers.removeAll()
        screenObservers.removeAll()
        stopWatchingActivations()
        lockObservers.forEach { DistributedNotificationCenter.default().removeObserver($0) }
        lockObservers.removeAll()
        capturing = true  // no more retries
        cancelCaptureRestart()
        capturer?.stop()
        if Thread.isMainThread {
            overlay?.model.sharingWholeScreen = false
        } else {
            DispatchQueue.main.async { [weak self] in self?.overlay?.model.sharingWholeScreen = false }
        }
        // Electron apps and browsers asked for their accessibility tree go
        // back as they were: here, not on a capture restart inside the session.
        if capturer != nil { SecureFieldMask.restoreManualAccessibility() }
        tap?.stop()
        stateTimer?.invalidate()
        blankTimer?.invalidate()
        connection.close()
    }

    func opened() {
        let displays = Displays.all().map(Displays.info)
        let create = SessionCreate(displays: displays, mode: config.mode, inputBackend: executor.inputBackend, targetApp: config.targetApp,
                                   capture: config.captureMode, confirmations: config.confirmations, capabilities: capabilities)
        var data = (try? JSONValue.from(create)) ?? [:]
        if case .object(var o) = data {
            o["drive_consent"] = .bool(config.driveConsent)
            if let token = config.ownerToken {
                // Prove the token without sending it, and ask the brain to prove it too.
                let nonce = BrainLaunch.newOwnerToken()
                o["owner_nonce"] = .string(nonce)
                o["owner_proof"] = .string(BrainLaunch.ownerProof(token: token, role: .app, nonce: nonce))
                expectedBrainProof = BrainLaunch.ownerProof(token: token, role: .brain, nonce: nonce)
            }
            data = .object(o)
        }
        connection.send(Envelope(type: EventType.sessionCreate, ts: clock.now(), data: data))
        events.log("connected to brain, mode \(public: config.mode.rawValue)")
        // A listener that never answers session.created gets nothing either;
        // the session ends instead of waiting forever.
        DispatchQueue.main.asyncAfter(deadline: .now() + createdTimeout) { [weak self] in
            guard let self, !self.brainVerified, !self.stopped else { return }
            self.events.log("no session.created in time; closing")
            self.events.disconnected(Self.noAnswer)
            self.close()
        }
    }

    /// How long the brain has to answer session.create.
    var createdTimeout: Double = 10
    public static let noAnswer = "The brain did not answer in time, so nothing was sent to it."

    /// session.created arrived. The brain the app started must prove it holds
    /// the owner token first; anything else listening on its port gets no
    /// frame, no state and no input.
    func created(_ c: SessionCreated) -> Bool {
        if let expected = expectedBrainProof {
            guard let proof = c.owner_proof, BrainLaunch.proofsMatch(proof, expected) else {
                events.log("brain did not prove it is the one this app started; closing")
                overlay?.model.showError("Another program answered as the brain")
                events.disconnected(Self.unverifiedBrain)
                close()
                return false
            }
        }
        brainVerified = true
        if config.captureEnabled {
            startCapture()
        } else if config.blankFrames {
            startBlankFrames()
        }
        stateTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in self?.publishState() }
        watchActivations()
        return true
    }

    public static let unverifiedBrain = "Another program is answering on the brain's port and could not prove it is the brain Freefall started. Nothing was sent to it."

    /// A capturer for this session. A restart (Private mode retry) continues
    /// the numbering: the brain refuses a frame whose seq is not above the
    /// last one it has.
    func newCapturer() -> ScreenCapturer {
        let c = ScreenCapturer(options: configCapture(), clock: clock) { [weak self] f in
            DispatchQueue.main.async {
                self?.noteScreenFrame()
                self?.sendFrame(f)
            }
        }
        c.seq = max(c.seq, lastFrameSeq)
        return c
    }

    func startCapture() {
        guard !sharingStoppedByUser else { return }  // the user stopped sharing: only a new session shares again
        let c = newCapturer()
        follow(c)
        cancelCaptureRestart()  // this start replaces it (Private mode's own retry)
        capturer = c
        capturing = true
        Task {
            do { try await c.start() } catch {
                await MainActor.run {
                    self.captureStartFailed(c, error: error, permitted: ScreenCapturer.hasPermission)
                }
            }
        }
        watchTargetApp()
        watchScreens()
    }

    /// Restarts since the system stopped capture, until a frame gets through;
    /// sets the next one's delay.
    var captureRestarts = 0
    var captureRestart: DispatchWorkItem?
    /// The displays sleep: a capture cannot start until they wake.
    var screensAsleep = false
    var screenObservers: [NSObjectProtocol] = []
    var lockObservers: [NSObjectProtocol] = []

    /// One second after the first stop in a row, doubling up to 30 seconds.
    static func captureRestartDelay(after restarts: Int) -> TimeInterval {
        min(30, pow(2, Double(min(restarts, 5))))
    }

    /// The system stopped a running capture: its display went to sleep, was
    /// unplugged, or was replaced (a closed MacBook puts a stand-in display in
    /// place of a sleeping monitor). Without a restart the brain keeps the
    /// last frame for good and the model acts on a picture of the lock
    /// screen.
    ///
    /// The user stopping the share (the menu bar's screen sharing menu) is not
    /// a system stop: sharing ends for this session, with no restart, and
    /// sleep, lock or unlock do not start it again. Sharing again takes a
    /// reconnect.
    func captureStopped(_ source: ScreenCapturer, error: Error? = nil) {
        if let error, ScreenCapturer.stoppedByUser(error) {
            userStoppedSharing(source)
            return
        }
        guard restartsCapture(source), captureRestart == nil else { return }
        scheduleCaptureRestart(of: source, why: "capture: stopped by the system")
    }

    /// The user stopped this session's sharing. Never cleared: a new session
    /// shares again.
    private(set) var sharingStoppedByUser = false

    func userStoppedSharing(_ source: ScreenCapturer) {
        guard capturer === source, !closed, !sharingStoppedByUser else { return }
        sharingStoppedByUser = true
        cancelCaptureRestart()
        source.stop()
        events.log("capture: stopped by the user; not restarting")
        userStop()  // nothing runs on the last picture
        let message = "Screen capture stopped. Reconnect to share again."
        overlay?.model.showError(message)
        events.error(ErrorEvent(code: "capture_stopped", message: message))
    }

    /// A restart runs while the session is open and `source` is still its
    /// capture. The user's Stop pauses input, not capture: a restart goes
    /// ahead during it, so the user resumes onto the current screen. A
    /// capture that stopped itself (Private mode's shared app exited) stays
    /// stopped, even when a restart was already waiting.
    func restartsCapture(_ source: ScreenCapturer) -> Bool {
        !closed && !sharingStoppedByUser && capturer === source && !source.stopped
    }

    func cancelCaptureRestart() {
        captureRestart?.cancel()
        captureRestart = nil
    }

    /// A frame got through: the last interruption is over, and the next one
    /// starts from the shortest wait and may report its failure again. Not
    /// while a restart waits: that frame is the stopped stream's last one,
    /// and forgetting the stop would make a failed restart give up.
    func captureRecovered() {
        guard captureRestart == nil else { return }
        captureRestarts = 0
        if config.captureEnabled { recoverCaptureProblem() }
    }

    /// Start capture again once the display system has settled, on the display
    /// the user is on then. Each try in a row waits longer, unless `delay`
    /// says otherwise; a newer schedule replaces a waiting one.
    func scheduleCaptureRestart(of source: ScreenCapturer, after delay: TimeInterval? = nil, why: LogLine) {
        guard !closed, !sharingStoppedByUser else { return }
        cancelCaptureRestart()
        let wait = delay ?? Self.captureRestartDelay(after: captureRestarts)
        captureRestarts += 1
        events.log("\(why); restarting in \(public: Int(wait)) s")
        let work = DispatchWorkItem { [weak self, weak source] in
            guard let self else { return }
            self.captureRestart = nil
            guard let source, self.connection.isOpen, self.restartsCapture(source) else { return }
            source.stop()
            self.startCapture()
        }
        captureRestart = work
        DispatchQueue.main.asyncAfter(deadline: .now() + wait, execute: work)
    }

    /// A restart while the displays sleep fails (there is nothing to capture),
    /// and the system stops no stream when they wake. So: know when they
    /// sleep, and restart as soon as they wake.
    func watchScreens() {
        guard screenObservers.isEmpty else { return }
        let ws = NSWorkspace.shared.notificationCenter
        screenObservers = [
            ws.addObserver(forName: NSWorkspace.screensDidSleepNotification, object: nil, queue: .main) { [weak self] _ in
                DispatchQueue.main.async { self?.screensAsleep = true }
            },
            ws.addObserver(forName: NSWorkspace.screensDidWakeNotification, object: nil, queue: .main) { [weak self] _ in
                DispatchQueue.main.async { self?.screensWoke() }
            },
        ]
        // Locking the Mac can stop capture without the displays sleeping
        // (#2351). Unlocking counts as a wake, so the picture is fresh within
        // a second instead of after the next wait (up to 30 s).
        let dc = DistributedNotificationCenter.default()
        lockObservers = [
            dc.addObserver(forName: Self.screenLocked, object: nil, queue: .main) { [weak self] _ in
                DispatchQueue.main.async { self?.screensAsleep = true }
            },
            dc.addObserver(forName: Self.screenUnlocked, object: nil, queue: .main) { [weak self] _ in
                DispatchQueue.main.async { self?.screensWoke(why: "capture: the screen was unlocked") }
            },
        ]
    }

    static let screenLocked = Notification.Name("com.apple.screenIsLocked")
    static let screenUnlocked = Notification.Name("com.apple.screenIsUnlocked")

    /// The displays woke: a capture the system stopped, waiting or failed,
    /// starts again after a second, not after its next wait.
    func screensWoke(why: LogLine = "capture: the displays woke") {
        screensAsleep = false
        guard !sharingStoppedByUser, captureRestarts > 0, captureRestart != nil || !capturing, let c = capturer else { return }
        scheduleCaptureRestart(of: c, after: 1, why: why)
    }

    /// Holds and errors from `c` count only while it is this session's
    /// capturer: a replaced one may still have a callback on its way.
    func follow(_ c: ScreenCapturer) {
        c.onLog = { [weak self] m in DispatchQueue.main.async { self?.events.log(m) } }
        c.onHold = { [weak self, weak c] why, since in
            DispatchQueue.main.async {
                guard let self, let c, self.capturer === c, !c.stopped else { return }
                self.heldFrames(why, since: since)
            }
        }
        // A new capture starts unlifted: a lift the old one reported ends here.
        if pageUnreadable { mailFramesLifted(false) }
        c.liftHold = mailHoldLift()
        c.onLift = { [weak self, weak c] on in
            DispatchQueue.main.async {
                guard let self, let c, self.capturer === c, !c.stopped else { return }
                self.mailFramesLifted(on)
            }
        }
        c.onError = { [weak self, weak c] e in
            DispatchQueue.main.async {
                guard let self, let c, self.capturer === c else { return }
                self.events.log("\(e)")
                if e.contains("target app exited") {
                    self.capturing = false
                    self.showCaptureProblem("The shared app closed", code: "capture_start")
                }
                guard !c.stopped else { return }
                if e == ScreenCapturer.needsAccessibility {
                    let message = AXPermission.trusted ? ScreenCapturer.accessibilityProbeFailed : e
                    self.showCaptureProblem(message, code: "accessibility", short: "Cannot verify password masking")
                }
            }
        }
        c.onStop = { [weak self, weak c] error in
            DispatchQueue.main.async {
                guard let self, let c else { return }
                self.captureStopped(c, error: error)
            }
        }
    }

    private var lastCaptureFailure: String?

    /// Current capture state, not the historical answer card or the OS grant.
    public var captureProblem: String? { lastCaptureFailure ?? framesHeld?.why.overlayText }

    func showCaptureProblem(_ message: String, code: String, short: String? = nil) {
        guard lastCaptureFailure != message else { return }
        lastCaptureFailure = message
        overlay?.model.showError(short ?? message)
        events.error(ErrorEvent(code: code, message: message))
    }

    func recoverCaptureProblem() {
        guard let prior = lastCaptureFailure else { return }
        lastCaptureFailure = nil
        events.log("capture recovered: safe frame sent")
        events.captureRecovered(prior)
    }

    /// The socket can be healthy even when capture never produced a frame.
    /// Keep system error text and private app names out of the overlay.
    func captureStartFailed(_ source: ScreenCapturer, error: Error, permitted: Bool) {
        guard capturer === source, !source.stopped else { return }
        capturing = false
        let cause = error as NSError
        let message: String
        if !permitted {
            message = "Check Screen Recording permission"
        } else if cause.domain == "Freefall", cause.code == 2 {
            message = source.options.targetApp == nil ? "Choose an app to share" : "Show the shared app's window"
        } else {
            message = "Screen capture failed. Try reconnecting."
        }
        events.log("capture failed: \(public: cause.domain) (\(public: cause.code))")
        if captureRestarts > 0, permitted, !closed, !sharingStoppedByUser {
            // Restarting after a system stop: the display may sleep or not be
            // back yet. Try again instead of reporting what the user cannot
            // fix, and report only after about a minute of tries.
            if screensAsleep {
                events.log("capture: waiting for the displays to wake")
                return
            }
            scheduleCaptureRestart(of: source, why: "capture: restart failed")
            guard captureRestarts > 6 else { return }
        }
        // Launching any app can trigger a retry in Private mode.
        showCaptureProblem(message, code: "capture_start")
    }

    /// False when target-app capture refused (app not on screen yet) or the
    /// bound process exited.
    var capturing = false
    var appObservers: [NSObjectProtocol] = []

    /// Private mode: when the target app launches (or relaunches) after the
    /// session started, or the user switches Space, try capture again. Each
    /// start() binds to the new process instance (pid + start time) from scratch.
    func watchTargetApp() {
        guard config.isPrivate, appObservers.isEmpty else { return }
        let ws = NSWorkspace.shared.notificationCenter
        let retry: (Notification) -> Void = { [weak self] _ in
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                guard let self, self.connection.isOpen, !self.capturing, !self.sharingStoppedByUser else { return }
                self.capturer?.stop()
                self.events.log("capture: retrying target app")
                self.startCapture()
            }
        }
        appObservers = [
            ws.addObserver(forName: NSWorkspace.didLaunchApplicationNotification, object: nil, queue: .main, using: retry),
            ws.addObserver(forName: NSWorkspace.activeSpaceDidChangeNotification, object: nil, queue: .main, using: retry),
        ]
    }

    func configCapture() -> CaptureOptions {
        var o = config.capture
        if o.targetApp == nil { o.targetApp = config.targetApp }
        o.mode = config.captureMode
        // Screen mode: the display the user is working on (the pointer's).
        if o.mode == .screen, let d = Displays.containing(Displays.pointer) { o.displayID = d.id }
        return o
    }

    // MARK: - Outgoing

    func send<T: Encodable>(_ type: String, _ payload: T) {
        guard mayTalk, let data = try? JSONValue.from(payload) else { return }
        connection.send(Envelope(type: type, session: sessionID, ts: clock.now(), data: data))
    }

    public func resumeInput() {
        stopped = false
        tap?.resetKillSwitch()
    }

    /// `replay: true` (History's replay) asks the brain to start it as a
    /// model task: the title may be model text, so it is never remembered.
    public func sendText(_ text: String, replay: Bool = false) {
        resumeInput()
        send(EventType.inputTextAppend, InputTextAppend(text: text, replay: replay ? true : nil))
    }

    public func sendAudio(_ chunk: Data, seq: UInt32) {
        guard mayTalk else { return }
        talk.keep(chunk)
        connection.send(media: MediaFrame(kind: .pcm16, ts: clock.now(), seq: seq, payload: chunk))
    }

    /// This push to talk's audio, kept on this Mac only for the on-device
    /// fallback; replaced by the next push to talk. The microphone's thread
    /// appends while the main thread starts, ends and takes it: one lock.
    final class TalkAudio: @unchecked Sendable {
        private let lock = NSLock()
        private var pcm = Data()
        private var keeping = false

        func begin(keeping on: Bool) { lock.withLock { pcm = Data(); keeping = on } }
        func end() { lock.withLock { keeping = false } }
        func keep(_ chunk: Data) {
            lock.withLock {
                if keeping, pcm.count + chunk.count <= SpeechFallback.maxBytes { pcm.append(chunk) }
            }
        }
        /// The recording, emptied: used once.
        func take() -> Data { lock.withLock { defer { pcm = Data() }; return pcm } }
        var copy: Data { lock.withLock { pcm } }
    }

    let talk = TalkAudio()
    /// The kept recording (tests).
    var talkPCM: Data { talk.copy }
    var saidOnDeviceNotice = false

    /// The brain could not transcribe this recording (`speech_fallback`):
    /// Apple's on-device speech tries the copy kept on this Mac. The text goes
    /// to the brain like a typed request; when nothing on this Mac can
    /// transcribe it, the brain's message (which says what to set up) shows.
    /// `turn` is the `speechTurn` this recording started under; once it changed,
    /// the work stops where it is and nothing reaches the brain or the screen.
    func transcribeOnDevice(_ pcm: Data, after e: ErrorEvent, turn: UUID) async {
        guard speechTurn == turn else { return }
        let recognizer = config.onDeviceSpeech
        let locale = config.speechLocale
        let choice = await SpeechFallback.choose(brainAsked: e.speech_fallback == true, recognizer: recognizer,
                                                 locale: locale, hasAudio: !pcm.isEmpty)
        guard speechTurn == turn else { return }  // stopped while asking for permission: Apple never hears it
        var text: String?
        if choice == .appleOnDevice, let recognizer {
            text = try? await recognizer.transcribe(pcm, locale: locale)
        }
        let heard = text?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        await MainActor.run { self.finishOnDevice(heard, after: e, turn: turn) }
    }

    func finishOnDevice(_ text: String, after e: ErrorEvent, turn: UUID) {
        guard speechTurn == turn, !stopped else { return }
        guard !text.isEmpty else {
            overlay?.model.showError(CompanionNotice.error(code: e.code, message: e.message).short)
            events.error(e)
            return
        }
        events.log("push to talk: transcribed with Apple's on-device speech (\(e.message))")
        if saidOnDeviceNotice {
            overlay?.model.transcript(text)
        } else {
            saidOnDeviceNotice = true
            overlay?.model.say(SpeechFallback.notice)
        }
        resumeInput()
        send(EventType.inputTextAppend, InputTextAppend(text: text, spoken: true))
    }

    /// Push to talk pressed (not Live, which streams continuously).
    public func beginTalk() {
        cancelOnDeviceSpeech()  // the new recording replaces one still being transcribed
        talk.begin(keeping: config.onDeviceSpeech != nil)
    }

    /// Push to talk released. Carries the pointer at that moment, so a spoken
    /// "click" (an instant command) lands where the user points. Typed text
    /// carries none: the pointer is then on the popover, not on the app.
    public func endAudio() {
        talk.end()
        let p = Displays.pointer
        send(EventType.inputAudioEnd, ["pointer": ClientState.Point(x: Double(p.x).rounded(), y: Double(p.y).rounded())])
    }

    public func taskAction(_ type: String, id: String) { send(type, ["task_id": id]) }

    /// Planner context from the local memory ("" clears it on the brain).
    public func setMemory(_ text: String) {
        send(EventType.memorySet, ["text": text.prefixScalars(WireLimits.memoryChars)])  // the brain refuses longer
    }

    /// Esc twice and Stop, counted. An Insert waits for focus to go back to
    /// the user's app before it is sent; a stop in that wait drops it, even
    /// when something resumes input before the wait ends (public #3574).
    private(set) var stops = 0

    /// Take this at the Insert click and run it once focus is back: nil (and
    /// nothing sent) when the user stopped since or the session closed,
    /// otherwise `insertAnswer`. The brain's own "Paused" or "Listening"
    /// does not drop it: only the user's stop does.
    public func prepareInsert(_ text: String) -> () -> Bool? {
        let ticket = stops
        return { [weak self] in
            guard let self, !self.closed, self.stops == ticket else { return nil }
            return self.insertAnswer(text)
        }
    }

    /// Ask the brain to type `text` into the focused field. It runs as a
    /// `type` command through the safety gate in the session's mode, and
    /// comes back down as a normal command. False when there is nothing to type.
    @discardableResult
    public func insertAnswer(_ text: String) -> Bool {
        guard let t = AnswerText.forInsert(text) else { return false }
        resumeInput()
        insertPending = true
        send(EventType.answerInsert, ["text": t])
        return true
    }

    /// Set while an Insert waits for its `type` line (the brain refuses an
    /// Insert while anything else runs, so the next `type` is the Insert's).
    var insertPending = false

    /// Tests replace this; the app asks macOS which app is frontmost.
    var targetFrontmostCheck: (() -> Bool)?

    func targetFrontmost() -> Bool {
        if let check = targetFrontmostCheck { return check() }
        guard let t = config.targetApp, let pid = Apps.find(t)?.processIdentifier else { return false }
        return Apps.frontmost?.processIdentifier == pid
    }

    /// Private mode: Insert types only into the shared app. Background mode
    /// already types into that app's process alone; Drive types into the
    /// frontmost app, so there the shared app must be frontmost. Nil = allowed.
    static func insertRefusal(mode: InputMode, targetApp: String?, targetFrontmost: Bool) -> String? {
        guard let app = targetApp, !app.isEmpty, mode == .drive, !targetFrontmost else { return nil }
        return "off_target_app: Private mode inserts only into \(app); switch to it and try again"
    }

    /// Start the always-on live session (voice + screen). Audio then goes to
    /// the live model continuously via `sendAudio`; no `endAudio` needed.
    public func startLive(provider: String? = nil) {
        stopped = false
        tap?.resetKillSwitch()
        send(EventType.liveStart, LiveStart(provider: provider, speak: speakLive))
    }

    public func stopLive() {
        send(EventType.liveStop, [String: String]())
        voice?.flush()
    }

    /// What a click at a global point lands on in an app (AXSearch.hitElement).
    /// Replaceable in tests.
    var readHit: (NSRunningApplication, CGPoint, Mapping) -> AXElementInfo? = { app, p, m in
        AXSearch.hitElement(of: app, at: p, mapping: m)
    }
    /// The windows a hit test's front check reads (Apps.hitWindows: the menu
    /// bar, its status items and the Dock's tiles first, then the cover
    /// filter's windows), Freefall's own left out. Replaceable in tests.
    var hitWindows: () -> [ScreenTableFilter.Window] = {
        Apps.hitWindows(excluding: [ProcessInfo.processInfo.processIdentifier])
    }
    /// Hit tests run here, not behind the table reads on `axWork`: the brain
    /// waits for them before a click.
    let hitWork = DispatchQueue(label: "freefall.ax.hit")

    /// `ax.query` with a point (capability `ax.hit`): what a click at
    /// [x, y], pixels of frame `frame_seq`, would land on now, for the
    /// brain's unnamed-point check. Only with the whole screen shared
    /// (`screenTables`), only in the app a whole-screen table is read from
    /// (never a hidden password manager), and only where that app's own
    /// window is first in front at the point (ScreenTableFilter.frontPID
    /// over `hitWindows`). Otherwise, or when the app's hit
    /// test answers nothing there, the answer has no `hit`: the click asks.
    func answerHit(_ q: AXQuery, point: [Int]) {
        let mapping = q.frame_seq.flatMap { frames[$0] } ?? latest
        let size = mapping.map { [$0.shotW, $0.shotH] }
        guard screenTables, point.count == 2, let m = mapping else {
            send(EventType.axResult, AXResult(queryID: q.query_id, app: nil, elements: [], frame: size))
            return
        }
        let g = m.toGlobal(Double(point[0]), Double(point[1]))
        let p = CGPoint(x: g.x, y: g.y)
        let screenAppLookup = screenTableApp
        let hides = sourceHidden, windows = hitWindows, read = readHit
        hitWork.async { [weak self] in
            var hit: AXElementInfo?
            if let app = screenAppLookup(), !hides(app),
               ScreenTableFilter.frontPID(at: p, windows: windows()) == app.processIdentifier {
                hit = read(app, p, m)
            }
            DispatchQueue.main.async {
                self?.send(EventType.axResult, AXResult(queryID: q.query_id, app: nil, elements: [], frame: size, hit: hit))
            }
        }
    }

    /// On-demand focus reads run here, not behind the table reads on
    /// `axWork`: the brain waits for them (about 0.45 s at most) before a
    /// Space, Return or spaced typing line.
    let focusWork = DispatchQueue(label: "freefall.ax.focus")
    /// The focused element as `AXSearch.focus(of:)` reads it. Replaceable in tests.
    var readFocusNow: (NSRunningApplication?) -> (role: String, title: String, context: String, chrome: Bool?)? = { AXSearch.focus(of: $0) }
    /// A focus read on demand starts this long after the command it follows
    /// finished, so the app has handled the click or key, and is read twice
    /// this far apart: only two reads that agree are sent.
    var focusReadSettle = 0.15
    var focusReadGap = 0.08
    /// AX may be read (the Accessibility permission). Replaceable in tests.
    var focusReadTrusted: () -> Bool = { AXPermission.trusted }
    /// The bundle id of the app key lines go to now (`keys_bundle`), main
    /// thread. Replaceable in tests.
    lazy var keysBundleNow: () -> String? = { [unowned self] in
        Self.keysBundle(self.reportedKeysPID().flatMap { NSRunningApplication(processIdentifier: $0)?.bundleIdentifier })
    }

    /// `ax.query` with `focus` (capability `ax.focus`): the focused element
    /// of the app keys go to, read after the command `after_cmd` finished.
    /// The answer has `focus` only when this client finished that command
    /// and runs none now, AX may read the app, both reads agree, and the app
    /// keys go to did not change during the read. Otherwise no `focus`: the
    /// brain then asks as before. Each read used goes into `focusGuard`, as
    /// a state report's does, so a sheet that opens after it still stops
    /// the key.
    /// The last on-demand focus read sent to the brain: when it went into
    /// `focusGuard`, the element as read (role and title, as `expect_focus`
    /// names it), and the container it was read in.
    var lastFocusAnswer: (t: Double, role: String, title: String, container: AXContainer?)?

    /// Only a standard, nonmodal Finder window with no default button can
    /// distinguish toolbar controls from a dialog's Return target.
    static func standardNoDefault(_ read: (values: [CFTypeRef?], failed: [Bool])) -> Bool {
        !read.failed.contains(true) && read.values.count == 4 &&
            read.values[0] as? String == "AXWindow" && read.values[1] as? String == "AXStandardWindow" &&
            read.values[2] as? Bool == false && read.values[3] == nil
    }

    func answerFocus(_ q: AXQuery) {
        let size = latest.map { [$0.shotW, $0.shotH] }
        let none = AXResult(queryID: q.query_id, app: nil, elements: [], frame: size)
        guard let after = q.after_cmd, after == lastRanCmd, inFlight == nil, !privateUnbound, focusReadTrusted(),
              let finished = lastFinishedAt else {
            send(EventType.axResult, none)
            return
        }
        let app = appForAX(config.targetApp, capturer?.bound)
        let bundle = app?.bundleIdentifier
        let keys = keysBundleNow()
        let readFocus = readFocusNow, readContainer = readFocusContainer
        let wait = max(0, finished + focusReadSettle - clock.now()), gap = focusReadGap
        focusWork.asyncAfter(deadline: .now() + wait) { [weak self] in
            var first = readFocus(app)
            Thread.sleep(forTimeInterval: gap)
            var second = readFocus(app)
            // Focus arrived mid-transition between the first and second read:
            // take one more read to verify two consecutive agreeing non-nil
            // reads before giving up. Two non-nil reads that disagree still
            // fail closed immediately.
            if first == nil, let arrived = second {
                Thread.sleep(forTimeInterval: gap)
                first = arrived
                second = readFocus(app)
            }
            let container = readContainer(app)
            let standard = bundle == "com.apple.finder" && second?.chrome == true && container.map {
                Self.standardNoDefault(AXNode($0.element).reads([kAXRoleAttribute, kAXSubroleAttribute,
                                                                kAXModalAttribute, kAXDefaultButtonAttribute]))
            } == true
            DispatchQueue.main.async {
                guard let self else { return }
                let keysNow = self.keysBundleNow()
                guard let a = first, let b = second, a == b, after == self.lastRanCmd, self.inFlight == nil,
                      let keys, keysNow == keys, let bundle else {
                    self.send(EventType.axResult, none)
                    return
                }
                let readAt = self.clock.now()
                self.focusGuard.record(container, at: readAt)
                self.lastFocusAnswer = (readAt, b.role, b.title, container)
                let secure = b.role == "AXSecureTextField"
                let read = AXFocusRead(role: b.role, title: b.title, context: b.context.isEmpty ? nil : b.context,
                                       after_cmd: after, bundle: bundle, keys_bundle: keys, secure: secure ? true : nil,
                                       standard_no_default: standard ? true : nil)
                self.send(EventType.axResult, AXResult(queryID: q.query_id, app: nil, elements: [], frame: size, focus: read))
            }
        }
    }

    func answerAX(_ q: AXQuery) {
        if let point = q.point {
            answerHit(q, point: point)
            return
        }
        if q.focus == true {
            answerFocus(q)
            return
        }
        if let queryName = q.name, !queryName.isEmpty {
            answerNamed(q, name: queryName)
            return
        }
        // A session with a target app answers about that target only (in
        // Private mode, the process the capture is bound to); the query's own
        // `app` is ignored.
        let target = config.targetApp ?? q.app
        let bound = config.isPrivate ? capturer?.bound : nil
        let mapping = latest
        if privateUnbound {
            // Answered empty now, so the brain is not left waiting for it.
            send(EventType.axResult, AXResult(queryID: q.query_id, app: nil, elements: [], windows: [],
                                              frame: mapping.map { [$0.shotW, $0.shotH] }))
            events.axQuery(q, 0, 0)
            return
        }
        let t0 = Date()
        let read = appForAX
        // With no target app, an open menu bar panel (Control Center, a menu
        // extra) is the app on screen: the answer reads it, as the
        // whole-screen table does (Executor.elementApp), not the app in front.
        let drive = executor.mode != .background && executor.mode != .dryRun
        let panelPID = executor.screenPanelPID
        let panel: () -> NSRunningApplication? = target == nil && bound == nil && drive
            ? { panelPID().flatMap { NSRunningApplication(processIdentifier: $0) } } : { nil }
        // With no target app, a source whose table is hidden (a password
        // manager, the Passwords pane, Secure Input) is not read here either:
        // the answer names no app and lists nothing (screenTableSource).
        let hides: ((NSRunningApplication) -> Bool)? = config.targetApp == nil ? sourceHidden : nil
        axWork.async { [weak self] in
            let app = (panel() ?? read(target, bound)).flatMap { hides?($0) == true ? nil : $0 }
            // windows_only: the replan check wants window rects now, not the element walk.
            let (name, els) = q.windows_only == true ? (app?.localizedName, []) : AXSearch.elements(of: app, mapping: mapping)
            let wins = AXSearch.windowRects(of: app, mapping: mapping)
            let covers = AXSearch.coverRects(of: app, mapping: mapping)
            DispatchQueue.main.async {
                guard let self else { return }
                self.send(EventType.axResult, AXResult(queryID: q.query_id, app: name, elements: els, windows: wins,
                                                          frame: mapping.map { [$0.shotW, $0.shotH] }, covers: covers))
                self.events.axQuery(q, els.count, Date().timeIntervalSince(t0) * 1000)
            }
        }
    }

    /// Filter overflow named-lookup candidates on whole-screen sessions: drop
    /// any element covered by another app's window (even for a task target app,
    /// since `ax.result` carries no `covered` list and covered overflow controls
    /// must never be pressed blindly). Pure helper for tests.
    static func filterNamedEntries<Ref>(
        _ entries: [ElementEntry<Ref>], targetSet: Bool, appPID: Int32?, windows: [ScreenTableFilter.Window]
    ) -> [ElementEntry<Ref>] {
        guard !targetSet, let pid = appPID else { return entries }
        return entries.filter { ScreenTableFilter.uncovered($0.snapshot, layer: $0.info.layer, pid: pid, windows: windows) }
    }

    /// Enable Apple Vision OCR fallback when `AXSearch.findNamed` finds zero
    /// Accessibility matches. Strictly disabled on secure/password fields.
    var ocrFallbackEnabled = true
    /// Latest masked/redacted captured frame JPEG and its mapping, for local
    /// on-device Vision OCR fallback.
    var latestFrameJPEG: (data: Data, mapping: Mapping, seq: UInt32)?
    /// OCR-resolved target tables registered for `press #N`, bounded to 8.
    var ocrTables: [String: (appPID: pid_t?, mapping: Mapping, matches: [Int: VisionOCR.Match])] = [:]
    var ocrTableOrder: [String] = []
    var ocrTableSerial = 0
    static let maxOCRTables = 8

    /// Injectable Vision OCR lookup seam for tests. Defaults to on-device
    /// `VisionOCR.findNamed` bounded to the active window crop, excluding
    /// secure fields.
    var findNamedByOCR: (String, NSRunningApplication?, Mapping, Data) -> [VisionOCR.Match] = { query, app, mapping, jpeg in
        guard let image = VisionOCR.decodeCGImage(from: jpeg) else { return [] }
        let crop = VisionOCR.activeWindowShotRect(of: app, mapping: mapping)
        let excluded = app.map { VisionOCR.secureFieldShotRects(pid: $0.processIdentifier, mapping: mapping) } ?? []
        return VisionOCR.findNamed(query: query, in: image, mapping: mapping, cropRect: crop, excludingShotRects: excluded)
    }

    /// Injectable check for whether `app`'s current focus is a password field.
    var focusedIsSecureForOCR: (NSRunningApplication?) -> Bool = { app in
        guard let app else { return false }
        let root = AXNode.application(pid: app.processIdentifier)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        return AXFocusReader.focusedNode(pid: app.processIdentifier)?.isSecure == true
    }

    /// Injectable secure-field pixel rects for pre-click OCR verification.
    var secureShotRectsForOCR: (pid_t, Mapping) -> [CGRect] = { pid, mapping in
        VisionOCR.secureFieldShotRects(pid: pid, mapping: mapping)
    }

    func registerOCRTable(_ matches: [VisionOCR.Match], appPID: pid_t?, mapping: Mapping) -> (tableID: String, elements: [AXElementInfo]) {
        ocrTableSerial += 1
        let tableID = "ocr_\(ocrTableSerial)"
        var byNumber: [Int: VisionOCR.Match] = [:]
        var infos: [AXElementInfo] = []
        for (idx, m) in matches.enumerated() {
            let n = idx + 1
            byNumber[n] = m
            infos.append(VisionOCR.elementInfo(for: m, n: n))
        }
        ocrTables[tableID] = (appPID, mapping, byNumber)
        ocrTableOrder.append(tableID)
        while ocrTableOrder.count > Self.maxOCRTables {
            let oldest = ocrTableOrder.removeFirst()
            ocrTables[oldest] = nil
        }
        return (tableID, infos)
    }

    /// `ax.query` with `name`: search the app's full accessibility tree past
    /// the 150-row table cap for visible controls matching `name`, register
    /// the matches in `tables`, and reply with numbered `elements` + `table`.
    /// When AX finds zero matches and OCR is safe (no Secure Input, no
    /// password manager, no focused secure field), falls back to on-device
    /// Apple Vision OCR bounded to the active window crop.
    func answerNamed(_ q: AXQuery, name queryName: String) {
        let mapping = latest
        let size = mapping.map { [$0.shotW, $0.shotH] }
        if privateUnbound || mapping == nil {
            send(EventType.axResult, AXResult(queryID: q.query_id, app: nil, elements: [], frame: size))
            events.axQuery(q, 0, 0)
            return
        }
        let t0 = Date()
        let target = config.targetApp
        let bound = config.isPrivate ? capturer?.bound : nil
        let screenAppLookup = screenTableApp
        let hides = sourceHidden
        let windows = screenWindows
        let menuOpener = executor.openMenuOpener
        let ocrOn = ocrFallbackEnabled
        let frameSnap = latestFrameJPEG
        let runOCR = findNamedByOCR
        let secureInputCheck = secureInputOn
        let secureFocusCheck = focusedIsSecureForOCR
        let appLookup = appForAX
        axWork.async { [weak self] in
            let resolvedApp = target == nil ? screenAppLookup() : appLookup(target, bound)
            let isHidden = resolvedApp.map { hides($0) } ?? false
            let app = isHidden ? nil : resolvedApp
            let windowList = target == nil && app != nil ? windows() : []
            let (appName, found) = AXSearch.findNamed(of: app, name: queryName, mapping: mapping, menuOpener: menuOpener)
            let rawEntries: [ElementEntry<AXNode>] = found.compactMap { node, info in
                guard let snap = ElementReader.snapshot(node) else { return nil }
                return ElementEntry(info: info, actionable: ElementReader.actionable.contains(info.role),
                                    snapshot: snap, ref: node)
            }
            let entries = Self.filterNamedEntries(rawEntries, targetSet: target != nil,
                                                  appPID: app?.processIdentifier, windows: windowList)
            let (numbered, _) = ElementOrdering.numbered(entries, limit: 24)
            var ocrMatches: [VisionOCR.Match] = []
            if numbered.isEmpty, ocrOn, let app, let m = mapping,
               let snap = frameSnap, snap.mapping == m,
               VisionOCR.isSafeForOCR(secureInput: secureInputCheck(),
                                      focusedIsSecure: secureFocusCheck(app),
                                      sourceHidden: isHidden) {
                let rawOCR = runOCR(queryName, app, m, snap.data)
                if target == nil {
                    let pid = app.processIdentifier
                    ocrMatches = rawOCR.filter { match in
                        let r = match.globalRect
                        let s = ElementSnapshot(role: "AXButton", name: match.text,
                                                frame: [Double(r.minX), Double(r.minY), Double(r.width), Double(r.height)],
                                                enabled: true, pid: pid)
                        return ScreenTableFilter.uncovered(s, layer: nil, pid: pid, windows: windowList)
                    }
                } else {
                    ocrMatches = rawOCR
                }
            }
            let ms = Date().timeIntervalSince(t0) * 1000
            DispatchQueue.main.async {
                guard let self else { return }
                if !numbered.isEmpty {
                    let tableID = self.tables.add(numbered)
                    self.send(EventType.axResult, AXResult(queryID: q.query_id, app: appName,
                                                           elements: numbered.map(\.info), frame: size, table: tableID))
                    self.events.axQuery(q, numbered.count, ms)
                } else if !ocrMatches.isEmpty, let m = mapping {
                    let (tableID, elements) = self.registerOCRTable(ocrMatches, appPID: app?.processIdentifier, mapping: m)
                    self.send(EventType.axResult, AXResult(queryID: q.query_id, app: app?.localizedName,
                                                           elements: elements, frame: size, table: tableID))
                    self.events.axQuery(q, elements.count, ms)
                } else {
                    self.send(EventType.axResult, AXResult(queryID: q.query_id, app: appName,
                                                           elements: [], frame: size, table: nil))
                    self.events.axQuery(q, 0, ms)
                }
            }
        }
    }

    var blankTimer: Timer?

    /// Gray frames shaped like the main display (no pixels from the screen).
    /// With no active display (screen locked and asleep, or a headless
    /// machine) they take a fixed 1440 x 900 point shape instead.
    func startBlankFrames() {
        let display = Displays.all().first
            ?? DisplayGeometry(id: CGMainDisplayID(), x: 0, y: 0, widthPt: 1440, heightPt: 900, scale: 2)
        let map = Displays.mapping(for: display)
        guard let jpeg = Self.grayJPEG(width: map.shotW, height: map.shotH) else { return }
        var seq: UInt32 = 0
        let tick = { [weak self] in
            guard let self, !self.stopped else { return }
            seq &+= 1
            self.sendFrame(CapturedFrame(jpeg: jpeg, seq: seq, ts: self.clock.now(), width: map.shotW, height: map.shotH,
                                         display: display))
        }
        tick()
        blankTimer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { _ in tick() }
    }

    static func grayJPEG(width: Int, height: Int) -> Data? {
        guard width > 0, height > 0,
              let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        ctx.setFillColor(CGColor(gray: 0.85, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        guard let img = ctx.makeImage() else { return nil }
        return NSBitmapImageRep(cgImage: img).representation(using: .jpeg, properties: [.compressionFactor: 0.7])
    }

    func sendFrame(_ f: CapturedFrame) {
        guard connection.isOpen, mayTalk else { return }
        captureRecovered()
        lastFrameSeq = max(lastFrameSeq, f.seq)
        // A frame goes out: whatever held frames before (even a capture that
        // was restarted while holding) is over.
        if framesHeld != nil { heldFrames(nil, since: 0) }
        connection.send(media: MediaFrame(kind: .jpeg, ts: f.ts, seq: f.seq, payload: f.jpeg))
        // During a task, something on screen must say so (review-1 reads these lines).
        if IndicatorWatch.check(.frame) { events.log("indicator miss: frame \(public: f.seq), \(public: IndicatorWatch.counts)") }
        send(EventType.mediaFrameMeta, f.meta)
        history.record(seq: f.seq, ts: f.ts, changedRect: f.changedRect, changedRects: f.changedRects)
        frames[f.seq] = f.mapping
        if frames.count > 64, let oldest = frames.keys.min() { frames[oldest] = nil }
        latest = f.mapping
        latestFrameJPEG = (f.jpeg, f.mapping, f.seq)
        events.frame(f)
        refreshElements(seq: f.seq, mapping: f.mapping)
    }

    // MARK: element tables (ax.elements)

    var tables = ElementTableStore<AXNode>()
    var lastTable: (id: String, entries: [ElementEntry<AXNode>], size: [Int], app: String?, covered: [Int]?, menuBar: [String]?)?
    var readingElements = false
    var pendingElements: (seq: UInt32, mapping: Mapping)?
    public private(set) var elementReads: [Double] = []  // ms per table read, for logs and benches

    /// Tables come with the whole screen shared and no target app too: the
    /// table of the one app commands go to (Executor.elementApp), named in
    /// `app`. Private mode always has a target app, so it never gets here.
    var screenTables: Bool { config.targetApp == nil && config.captureMode == .screen && !config.isPrivate }
    /// The app a whole-screen table is read from (called off the main thread). Replaceable in tests.
    lazy var screenTableApp: () -> NSRunningApplication? = { [weak self] in
        self?.executor.elementApp().flatMap { NSRunningApplication(processIdentifier: $0) }
    }
    /// Every table as it is about to go out (tests).
    var tablePublished: ([AXElementInfo], String?, [Int]?) -> Void = { _, _, _ in }
    /// Asks for a fresh frame after a changed table went out. Replaceable in tests.
    lazy var wantFrame: () -> Void = { [weak self] in self?.capturer?.frameSoon() }
    /// The user accepted the disclosure that names covered-window text (its
    /// current scope). Until then even the task's target app lists only what
    /// is in view, as before. The app sets it from its consent.
    public var coveredTextAllowed: () -> Bool = { true }
    /// The reads behind a table, off the main thread: a page menu the last
    /// press opened is walked first (Executor.openMenuOpener). Replaceable in tests.
    lazy var readTable: (NSRunningApplication?, Mapping, ((ElementSnapshot, AXElementInfo) -> Bool)?)
        -> (entries: [ElementEntry<AXNode>], truncated: Bool) = { [weak self] app, mapping, keep in
            ElementReader.table(of: app, mapping: mapping, keep: keep, menuOpener: self?.executor.openMenuOpener)
        }
    /// Top-level menu bar titles of the table's app, read off the main thread. Replaceable in tests.
    var readMenuBar: (NSRunningApplication?) -> [String] = { AXSearch.menuBarTitles(of: $0) }
    /// Windows on screen now that can cover an element (normal ones and those
    /// above, such as a system prompt), front to back, Freefall's own left
    /// out (read off the main thread). Replaceable in tests.
    var screenWindows: () -> [ScreenTableFilter.Window] = {
        Apps.coveringWindows(excluding: [ProcessInfo.processInfo.processIdentifier])
    }

    /// The app a whole-screen table may list: none for a password manager
    /// while "Hide password managers" is on (its windows are blacked out of
    /// the frames, so its text never goes out in a table either), none for
    /// System Settings with its Passwords pane open, and none for the app in
    /// front while Secure Input is on (PasswordManagers.hidesTable).
    func screenTableSource() -> NSRunningApplication? {
        screenTableApp().flatMap { sourceHidden($0) ? nil : $0 }
    }

    /// `screenTableSource`'s check, as a value safe to run off the main thread.
    var sourceHidden: (NSRunningApplication) -> Bool {
        let hidePM = config.capture.hidePasswordManagers, showing = tableSourceShowing, bundle = tableSourceBundle
        return { app in
            PasswordManagers.hidesTable(bundleID: bundle(app), appName: app.localizedName,
                                        hidePasswordManagers: hidePM, showing: showing(app))
        }
    }

    /// The source app's bundle id. Replaceable in tests.
    var tableSourceBundle: (NSRunningApplication) -> String? = { $0.bundleIdentifier }

    /// What the source app shows now (window titles, its windows' top-level
    /// identifiers, Secure Input, in front). Replaceable in tests.
    var tableSourceShowing: (NSRunningApplication) -> PasswordManagers.Showing = { app in ClientSession.liveShowing(app) }

    static func liveShowing(_ app: NSRunningApplication) -> PasswordManagers.Showing {
        let pid = app.processIdentifier
        let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]] ?? []
        let titles = info.filter { ($0[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value == pid }
            .compactMap { $0[kCGWindowName as String] as? String }
        var ids: [String] = []
        if app.bundleIdentifier == PasswordManagers.settingsBundle {
            // Pane identity: the identifiers of each window and two levels
            // under it, bounded (a pane's extension names itself there).
            let root = AXNode.application(pid: pid)
            AXUIElementSetMessagingTimeout(root.element, 0.1)
            var level = Array(root.allWindows.prefix(4))
            for _ in 0..<3 where !level.isEmpty && ids.count < 60 {
                ids += level.compactMap { $0.string("AXIdentifier") }.filter { !$0.isEmpty }
                level = Array(level.flatMap { $0.children.prefix(12) }.prefix(48))
            }
        }
        return PasswordManagers.Showing(windowTitles: titles, identifiers: ids, secureInput: IsSecureEventInputEnabled(),
                                        front: NSWorkspace.shared.frontmostApplication?.processIdentifier == pid)
    }

    // MARK: the task's target app (whole-screen tables)

    /// The active task, and its words when the user started it: an app they
    /// name is a target app of the task. A model-added task's title is model
    /// text, so it names none.
    var activeTaskID: String?
    var userTaskTitle: String?

    func noteTask(_ t: TaskUpdated) {
        switch t.state {
        case "active":
            if t.task_id != activeTaskID {
                activeTaskID = t.task_id
                executor.resetOpenedApps()
            }
            userTaskTitle = t.origin == "model" ? nil : t.title
        case "done", "stopped":
            guard t.task_id == activeTaskID else { return }
            activeTaskID = nil
            userTaskTitle = nil
            executor.resetOpenedApps()
            mailLastMove.set(nil)  // a lifted Mail hold lasts only for the task that tried the move
        default:
            break
        }
    }

    /// The task's target app: the user named it in the task, or an `open`
    /// line opened it for this task. Only its covered elements are listed.
    static func isTaskTarget(appName: String?, bundlePath: String?, taskTitle: String?, opened: Set<String>) -> Bool {
        if let p = bundlePath, opened.contains(p) { return true }
        guard let name = appName, let title = taskTitle else { return false }
        func words(_ s: String) -> String {
            " " + s.lowercased().map { $0.isLetter || $0.isNumber ? $0 : " " }.split(separator: " ").joined(separator: " ") + " "
        }
        let n = words(name)
        return n != "  " && words(title).contains(n)
    }

    static func hidesTable(bundleID: String?, appName: String?, hidePasswordManagers: Bool,
                           showing: PasswordManagers.Showing = PasswordManagers.Showing()) -> Bool {
        PasswordManagers.hidesTable(bundleID: bundleID, appName: appName, hidePasswordManagers: hidePasswordManagers,
                                    showing: showing)
    }

    /// After each frame, read the element table for it and send it when it
    /// changed (else a short `unchanged` note, so the brain knows the table
    /// it has still holds for this frame). With a target app the table holds
    /// that app's elements and nothing else (in Private mode, of the process
    /// instance the capture is bound to). With the whole screen shared and
    /// none, the app commands go to (`screenTables`); with Freefall in front
    /// in Drive that is no app, and the table is empty. Password fields are
    /// listed by role and frame only in both (ElementReader). One read at a
    /// time; the newest frame waiting goes next.
    func refreshElements(seq: UInt32, mapping: Mapping) {
        guard config.targetApp != nil || screenTables, !stopped else { return }
        let bound = capturer?.bound
        if config.isPrivate && bound == nil { return }
        if readingElements {
            pendingElements = (seq, mapping)
            return
        }
        readingElements = true
        let target = config.targetApp
        let screenAppLookup = screenTableApp
        let hides = sourceHidden  // read with the table, off the main thread (window list, AX)
        // Whole screen: the covered elements of the task's target app are
        // listed (marked), those of any other app are not read out at all.
        // Only once the user accepted the disclosure that names it (its scope).
        let allowCoveredText = coveredTextAllowed()
        let taskTitle = userTaskTitle
        let opened = executor.openedApps
        let read = readTable
        let menuBarOf = readMenuBar
        let containersOf = readTableContainers
        let windows = screenWindows
        let clock = self.clock
        axWork.async { [weak self] in
            let t0 = Date()
            let screenApp = target == nil ? screenAppLookup() : nil
            let taskTarget = allowCoveredText && (screenApp.map {
                Self.isTaskTarget(appName: $0.localizedName, bundlePath: $0.bundleURL?.path, taskTitle: taskTitle,
                                  opened: opened)
            } ?? false)
            let app = target == nil ? screenApp.flatMap { hides($0) ? nil : $0 } : AXSearch.app(target: target, bound: bound)
            var keep: ((ElementSnapshot, AXElementInfo) -> Bool)?
            var isCovered: ((ElementSnapshot, AXElementInfo) -> Bool)?
            if target == nil, let pid = app?.processIdentifier {
                let list = windows()
                let covered = { (snap: ElementSnapshot, info: AXElementInfo) in
                    !ScreenTableFilter.uncovered(snap, layer: info.layer, pid: pid, windows: list)
                }
                if taskTarget { isCovered = covered } else { keep = { !covered($0, $1) } }
            }
            let (entries, truncated) = read(app, mapping, keep)
            let menuBar = menuBarOf(app)
            let readT = clock.now()  // the app may have moved on since the frame: the brain pairs by this time
            let containers = containersOf(entries)
            let coveredRows = isCovered.map { f in entries.filter { f($0.snapshot, $0.info) }.compactMap(\.info.n) }
            let name = target == nil ? app?.localizedName.map { String($0.prefix(80)) } : nil
            let ms = Date().timeIntervalSince(t0) * 1000
            DispatchQueue.main.async {
                guard let self else { return }
                self.readingElements = false
                self.recordFrameContainers(seq: seq, containers: containers)
                self.elementReads.append(ms)
                if self.elementReads.count > 200 { self.elementReads.removeFirst(100) }
                self.publishTable(seq: seq, mapping: mapping, entries: entries, truncated: truncated, app: name,
                                  covered: coveredRows.flatMap { $0.isEmpty ? nil : $0 }, readT: readT,
                                  menuBar: menuBar.isEmpty ? nil : menuBar)
                if let next = self.pendingElements {
                    self.pendingElements = nil
                    self.refreshElements(seq: next.seq, mapping: next.mapping)
                }
            }
        }
    }

    func publishTable(seq: UInt32, mapping: Mapping, entries read: [ElementEntry<AXNode>], truncated: Bool, app: String? = nil,
                      covered: [Int]? = nil, readT: Double? = nil, menuBar: [String]? = nil) {
        // Password fields carry no text at all, covered or in view, in a
        // target app's table or a whole-screen one (the reader lists them by
        // role and frame; this holds whatever a reader gives).
        let entries = read.map { e -> ElementEntry<AXNode> in
            var e = e
            if ElementContext.isSecure(role: e.info.role, subrole: e.snapshot.role) { e.info = ElementContext.textFree(e.info) }
            return e
        }
        tablePublished(entries.map(\.info), app, covered)
        guard connection.isOpen else { return }
        // This read's own menu items, for the open-menu stale check, also
        // when the table goes out as unchanged.
        recordFrameMenuItems(seq: seq, entries: entries)
        let size = [mapping.shotW, mapping.shotH]
        if let last = lastTable, last.size == size, last.app == app, last.covered == covered, last.menuBar == menuBar,
           ElementOrdering.sameTable(last.entries, entries) {
            // No read_t: the brain keeps the first read's time, as these
            // contents were already on screen then.
            send(EventType.axElements, AXElements(table: last.id, frameSeq: seq, frame: size, elements: nil, unchanged: true))
            return
        }
        let id = tables.add(entries)
        lastTable = (id, entries, size, app, covered, menuBar)
        send(EventType.axElements, AXElements(table: id, frameSeq: seq, frame: size, elements: entries.map(\.info),
                                              truncated: truncated ? true : nil, app: app, covered: covered, readT: readT,
                                              menuBar: menuBar))
        // The table changed after its frame was taken: a frame captured after
        // the read goes out now, so the brain's wait for one lasts about a
        // frame, not a heartbeat.
        if readT != nil { wantFrame() }
    }

    /// The label the overlay shows for the brain's `label`. "Listening" is
    /// the brain's resting label: it sends it between tasks whether or not
    /// anything is heard. It shows only while this client's microphone is
    /// capturing, and as idle otherwise (public #1242). A client that
    /// streams no microphone never shows it (public #1182).
    static func shownLabel(_ label: String, microphoneOpen: Bool) -> String {
        !microphoneOpen && label == AgentLabel.listening.rawValue ? AgentLabel.idle.rawValue : label
    }

    /// This client's microphone is capturing now: the app's answer
    /// (`microphoneOpen`) when it gives one, else whether Live is on.
    var microphoneCapturing: Bool {
        config.sendsMicrophone && (microphoneOpen?() ?? (live != nil))
    }

    /// The frontmost app name the brain may see (it goes into the planner's
    /// context): in Private mode only the target's own name, never another
    /// app's; on the whole screen, whichever app is in front.
    static func reportedFrontmost(name: String?, pid: pid_t?, hasTarget: Bool, targetPID: pid_t?) -> String? {
        guard hasTarget else { return name }
        guard let pid, let targetPID, pid == targetPID else { return nil }
        return name
    }

    /// The front app's bundle id for client.state, only while a key line
    /// would go to that same app (`keysPID`: `Executor.targetPID(at: nil)`).
    /// In Background mode keys go to the app last acted on, which need not be
    /// in front: a Return for a chat window behind must not borrow the
    /// exemption of the editor in front. Unknown or over 255 characters: nil.
    static func reportedBundle(_ bundle: String?, frontPID: pid_t?, keysPID: pid_t?) -> String? {
        guard let bundle, bundle.count <= 255, let frontPID, let keysPID, frontPID == keysPID else { return nil }
        return bundle
    }

    /// The bundle id of the app key lines go to (`keys_bundle`), for the
    /// brain to check that a focus report was read in that app. Over 255
    /// characters or unknown: nil, and the report counts as unknown focus.
    static func keysBundle(_ bundle: String?) -> String? {
        guard let bundle, !bundle.isEmpty, bundle.count <= 255 else { return nil }
        return bundle
    }

    /// The last answer of the launch lookup below (main thread only).
    var launchLookup: (path: String, pid: pid_t?)?
    /// A launch lookup is running; the next one starts after it answers.
    var lookingUpLaunch = false
    let launchLookupQueue = DispatchQueue(label: "freefall.launch-lookup", qos: .utility)

    /// The app key lines go to, for the state report (public #3444). Runs on
    /// the main thread and never waits: while an app a Background `open`
    /// launched is not in the running list yet, the report used to wait up to
    /// `launchWait` for it on every tick, and the running list only catches
    /// up on the main run loop, so the menu bar froze for 2 s each time. Now
    /// the running list is asked once on a background queue, and the answer
    /// comes back to the main thread for a later report. Until it names the
    /// app, keys go nowhere known: no app is reported. The key line itself
    /// still waits for the app on the executor's queue.
    func reportedKeysPID() -> pid_t? {
        let target = executor.keysTarget()
        guard case .launching(let path) = target else {
            launchLookup = nil
            if case .app(let pid) = target { return pid }
            return nil
        }
        if let done = launchLookup, done.path == path, let pid = done.pid, executor.isRunning(pid) { return pid }
        if !lookingUpLaunch {
            lookingUpLaunch = true
            let trip = LaunchLookupTrip(lookup: executor.runningPID, session: self)
            launchLookupQueue.async {
                let pid = trip.lookup(path)
                DispatchQueue.main.async {
                    guard let session = trip.session else { return }
                    session.lookingUpLaunch = false
                    session.launchLookup = (path, pid)
                }
            }
        }
        return nil
    }

    /// Takes the running-list check to its queue and the answer back to the
    /// main thread. `lookup` is the executor's check, which key lines already
    /// call off the main thread; `session` is read only on the main thread.
    final class LaunchLookupTrip: @unchecked Sendable {
        let lookup: (String) -> pid_t?
        weak var session: ClientSession?
        init(lookup: @escaping (String) -> pid_t?, session: ClientSession) {
            self.lookup = lookup
            self.session = session
        }
    }

    /// Frames held for a while (SecureFieldMask): the brain pauses until they
    /// flow again, and the user sees why.
    var framesHeld: (why: SecureFieldMask.Hold, since: Double)?
    /// The last frame seq sent this session, across capture restarts.
    var lastFrameSeq: UInt32 = 0

    /// When ScreenCaptureKit last delivered a real frame (never the gray
    /// self-test frames). Proof that Screen Recording works even when
    /// `CGPreflightScreenCaptureAccess()` says it does not.
    public private(set) var lastScreenFrameAt: Date?

    /// Called on the main queue for every captured screen frame.
    public func noteScreenFrame(at date: Date = Date()) {
        lastScreenFrameAt = date
    }

    func heldFrames(_ why: SecureFieldMask.Hold?, since: Double) {
        framesHeld = why.map { ($0, since) }
        if let why {
            events.log("frames held for \(public: Int(clock.now() - since)) s: \(public: why.rawValue)")
            overlay?.model.showError(why.overlayText)
            moveMailFocusIfHidden(why)
        } else {
            mailFocusTried = false
            // The page reads again (not a lifted hold): the next hold is new.
            if !pageUnreadable { mailLastMove.set(nil) }
            events.log("frames flow again")
        }
        lastState = nil  // report the change now
        publishState(force: true)
    }

    /// Moves Mail's focus from its message body to its message list, at
    /// most once per hold (`MailBodyFocus`). Off the main thread: an app
    /// that does not answer must not stall the session.
    var mailFocusMove: (pid_t) -> MailBodyFocus.Outcome = { MailBodyFocus.move(pid: $0) }
    /// The app whose focus is held, when Accessibility is granted: the
    /// shared app in Private mode, else the app in front (AXSearch.app, which
    /// never reads another app while a target is set).
    var mailFocusTarget: (String?, ProcessIdentity?) -> (bundle: String?, pid: pid_t)? = { target, bound in
        guard AXPermission.trusted, let app = AXSearch.app(target: target, bound: bound) else { return nil }
        return (app.bundleIdentifier, app.processIdentifier)
    }
    var mailFocusTried = false
    /// Runs the Mail focus retry after a delay. Replaceable in tests.
    var mailRetryAfter: (TimeInterval, @escaping () -> Void) -> Void = { delay, run in
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: run)
    }
    /// The hold (its start) a retry timer runs for, if one does.
    var mailRetryHold: Double?
    /// The refusals logged for the current hold, so each is logged once.
    var mailRefusalsLogged: (since: Double, reasons: Set<String>)?

    func logMailMoveRefusal(_ reason: String) {
        guard let since = framesHeld?.since else { return }
        if mailRefusalsLogged?.since != since { mailRefusalsLogged = (since, []) }
        guard mailRefusalsLogged?.reasons.insert(reason).inserted == true else { return }
        events.log("Mail: the focus move waits: \(public: reason)")
    }

    /// While frames are held for Mail's hidden message body during a task:
    /// try the focus move again every quietAfterCommand, skipping while a
    /// command runs, until it has been tried once for this hold, the hold
    /// ends or the task ends. One timer per hold.
    func scheduleMailFocusRetry() {
        guard let held = framesHeld, held.why == .webPageHidden, !mailFocusTried, activeTaskID != nil,
              mailRetryHold != held.since else { return }
        mailRetryHold = held.since
        mailRetryTick(since: held.since)
    }

    func mailRetryTick(since: Double) {
        mailRetryAfter(MailBodyFocus.quietAfterCommand + 0.05) { [weak self] in
            guard let self else { return }
            guard let held = self.framesHeld, held.since == since, held.why == .webPageHidden,
                  !self.mailFocusTried, self.activeTaskID != nil else {
                if self.mailRetryHold == since { self.mailRetryHold = nil }
                return
            }
            if !self.inputUnfinished { self.moveMailFocusIfHidden(.webPageHidden) }
            if !self.mailFocusTried { self.mailRetryTick(since: since) }
        }
    }

    func moveMailFocusIfHidden(_ why: SecureFieldMask.Hold) {
        guard why == .webPageHidden, !privateUnbound,
              let app = mailFocusTarget(config.targetApp, capturer?.bound)
        else { return }
        if let refusal = MailBodyFocus.moveRefusal(hold: why, bundle: app.bundle, taskActive: activeTaskID != nil,
                                                   commandRunning: inputUnfinished, lastFinishedAt: lastFinishedAt,
                                                   now: clock.now(), triedThisHold: mailFocusTried) {
            // In Mail only: say once per hold why the move waits, and try
            // again on a timer (a held screen brings no next command, so
            // the retry after a command alone could wait forever).
            if app.bundle == MailBodyFocus.bundleID, !mailFocusTried {
                logMailMoveRefusal(refusal)
                scheduleMailFocusRetry()
            }
            return
        }
        mailFocusTried = true
        let pid = app.pid
        let move = mailFocusMove
        let hold = framesHeld?.since
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let outcome = move(pid)
            DispatchQueue.main.async {
                guard let self else { return }
                self.events.log(outcome.line)
                // Only for the hold it was tried for: a hold that already
                // ended (the move lifted it) leaves no result for a later one.
                if let hold, self.framesHeld?.since == hold {
                    self.mailLastMove.set(.init(moved: outcome.moved, at: self.clock.now()))
                }
                // Focus is on the list now: report it at once, focus unknown
                // until it is read again, so a key planned on the old state
                // (focus in the body) cannot act on the list unseen.
                if outcome.moved {
                    self.lastFocus = nil
                    self.lastState = nil
                    self.publishState(force: true)
                    self.reportStateNow()
                }
            }
        }
    }

    /// The last focus move's result, for the capture's lift check.
    let mailLastMove = MailBodyFocus.LastMove()
    /// Frames go out under a lifted Mail hold: client.state says so.
    var pageUnreadable = false
    /// Read for every held frame (`MailBodyFocus.shouldLift`); replaceable in tests.
    var secureInputOn: @Sendable () -> Bool = { IsSecureEventInputEnabled() }
    var bundleOfPID: @Sendable (pid_t) -> String? = { NSRunningApplication(processIdentifier: $0)?.bundleIdentifier }
    /// The app Accessibility names as focused (the one the hold was read
    /// in), read for every held frame; nil when it cannot tell.
    var focusedAppPID: @Sendable () -> pid_t? = { MailBodyFocus.systemFocusedAppPID() }

    /// The capture's lift check: Mail in front and focused, full-screen
    /// mode, the hidden web page, no Secure Input, and a move that did not
    /// lift the hold (`MailBodyFocus.shouldLift`). The fields a scan of Mail
    /// finds are masked; password-manager windows are added by the capture.
    func mailHoldLift() -> (SecureFieldMask.Hold, SecureFieldMask.Scope) -> [CGRect]? {
        let lastMove = mailLastMove, isPrivate = config.isPrivate, clock = clock
        let secure = secureInputOn, bundleOf = bundleOfPID, focusedApp = focusedAppPID
        return { why, scope in
            guard case .screen(let front?) = scope, why == .webPageHidden, focusedApp() == front else { return nil }
            guard MailBodyFocus.shouldLift(hold: why, bundle: bundleOf(front), fullScreen: !isPrivate,
                                           secureInput: secure(), move: lastMove.value, now: clock.now())
            else { return nil }
            return SecureFieldMask.shared.knownFields(pid: front)
        }
    }

    func mailFramesLifted(_ on: Bool) {
        pageUnreadable = on  // the capture logged why
        if !on {
            mailLastMove.set(nil)  // the next hold tries the move again
            mailFocusTried = false
        }
        lastState = nil
        publishState(force: true)
    }

    /// The hold is reported once, 2 s after it starts: when a command was
    /// running or had just finished then, the move is tried again once the
    /// session is quiet after the next command.
    func retryMailFocusWhenQuiet() {
        guard framesHeld?.why == .webPageHidden, !mailFocusTried else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + MailBodyFocus.quietAfterCommand + 0.05) { [weak self] in
            guard let self, let why = self.framesHeld?.why else { return }
            self.moveMailFocusIfHidden(why)
        }
    }

    /// A client.state now, even if nothing changed, with focus read again in
    /// the app now in front: the app gave the keyboard back to that app
    /// before an ask, and the brain plans the ask's first line on this report.
    /// `then` runs on the main thread once it went out (the ask follows it).
    public func reportStateNow(then: @escaping () -> Void = {}) {
        guard mayTalk else { then(); return }
        if privateUnbound {
            lastFocus = nil  // no process to read focus from
            lastState = nil
            publishState(force: true)
            then()
            return
        }
        let trusted = AXPermission.trusted
        let app = appForAX(config.targetApp, capturer?.bound)
        let after = lastRanCmd
        let bundle = app?.bundleIdentifier
        let readContainer = readFocusContainer
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let f = trusted ? AXSearch.focus(of: app) : nil
            let container = trusted ? readContainer(app) : nil
            DispatchQueue.main.async {
                guard let self else { then(); return }
                if trusted {
                    self.lastFocus = f
                    self.lastFocusAfter = after
                    self.lastFocusBundle = bundle
                    self.focusGuard.record(container, at: self.clock.now())
                }
                self.lastState = nil
                self.publishState(force: true)
                then()
            }
        }
    }

    func publishState(force: Bool = false) {
        guard mayTalk else { return }
        let front = Apps.frontmost
        let p = Displays.pointer
        // Busy: no report, except during a `wait`. A new window that takes
        // focus then (press cmd+n, wait, type) is read and reported, so the
        // reads before the next frame name it (public #3589). Private mode
        // with no process bound still reads no focus, as below.
        guard !busy || force || waitInFlight else { return }
        let unbound = privateUnbound
        let byName = processByName
        let targetPID = unbound ? nil : config.targetApp.flatMap { t in capturer?.bound?.pid ?? byName(t) }
        let frontName = Self.reportedFrontmost(name: front?.localizedName, pid: front?.processIdentifier,
                                               hasTarget: config.isPrivate, targetPID: targetPID)
        // What Space or Return would press, for the brain's safety gate: read
        // only from the app AX may read (the target, else the frontmost app),
        // off the main thread so an app that hangs cannot stall the client;
        // the next report carries it.
        // Each read carries the last command that had run when it started
        // (`after_cmd`): the brain discards a read that a later focus-moving
        // command may have made stale, however late the read arrives. It also
        // names the app it was read in (`bundle`): the report that first names
        // a new front app still carries this read of the app before.
        if unbound {
            lastFocus = nil  // the focus of a process no longer (or not yet) shared
        } else if axTrusted(), !readingFocus {
            syncAXWatcherTarget()
            readingFocus = true
            let app = appForAX(config.targetApp, capturer?.bound)
            let after = lastRanCmd
            let bundle = app?.bundleIdentifier
            let readContainer = readFocusContainer
            let readMenu = readMenuSnapshot
            DispatchQueue.global(qos: .utility).async { [weak self] in
                let f = AXSearch.focus(of: app)
                let container = readContainer(app)
                let menu = readMenu(app)
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.lastFocus = f
                    self.lastFocusAfter = after
                    self.lastFocusBundle = bundle
                    let t = self.clock.now()
                    self.focusGuard.record(container, at: t)
                    if let menu { self.recordMenu(menu, at: t) }
                    self.readingFocus = false
                }
            }
        }
        let focus = lastFocus
        var s = ClientState(held: executor.held.names, frontmostApp: frontName, pointerX: p.x.rounded(), pointerY: p.y.rounded(),
                            axFocus: focus.map { ($0.role, $0.title) }, focusContext: focus?.context,
                            focusAfterCmd: lastFocusAfter, focusBundle: lastFocusBundle, focusChrome: focus?.chrome)
        // Its bundle id under the same rule, and only while keys go to it:
        // the safety gate lets Return in a text area run only in a short list
        // of editor apps it names.
        let keysPID = reportedKeysPID()
        s.frontmost_bundle = Self.reportedBundle(
            Self.reportedFrontmost(name: front?.bundleIdentifier, pid: front?.processIdentifier,
                                   hasTarget: config.isPrivate, targetPID: targetPID),
            frontPID: front?.processIdentifier, keysPID: keysPID)
        s.keys_bundle = Self.keysBundle(keysPID.flatMap { NSRunningApplication(processIdentifier: $0)?.bundleIdentifier })
        s.frames_held = framesHeld?.why.rawValue
        s.frames_held_since = framesHeld?.since
        s.page_unreadable = pageUnreadable ? true : nil
        // Only on change, and the pointer only coarsely, to keep traffic low.
        var coarse = s
        coarse.pointer = .init(x: (p.x / 50).rounded() * 50, y: (p.y / 50).rounded() * 50)
        guard coarse != lastState else { return }
        lastState = coarse
        var data = (try? JSONValue.from(s)) ?? [:]
        if case .object(var o) = data {
            o["drive_consent"] = .bool(config.driveConsent)
            data = .object(o)
        }
        connection.send(Envelope(type: EventType.clientState, session: sessionID, ts: clock.now(), data: data))
    }

    // MARK: - Incoming

    func handle(_ env: Envelope) {
        // Before the brain is verified only session.created counts: no
        // command, AX query or confirmation from it runs.
        guard mayTalk || env.type == EventType.sessionCreated else { return }
        switch env.type {
        case EventType.sessionCreated:
            guard !brainVerified else { return }  // one per session
            if let c = try? env.payload(SessionCreated.self), created(c) {
                sessionID = c.session
                seenCmds.reset()  // a new session numbers its commands from 1 again
                events.connected(c)
            }
        case EventType.labelUpdated:
            if let l = try? env.payload(LabelUpdated.self) {
                // The first response can take seconds. A confirmation
                // is waiting for the user to click or type.
                let interrupted = takeoverPending && l.label == "Paused"
                planning = l.label == "Thinking" || l.label == "Working"
                if l.label == "Paused" || l.label == "Listening" {
                    takeoverPending = false
                    halt(nack: nil)
                }
                // "Paused" ends the turn; "Listening" is only the resting label
                // and leaves a transcription in flight alone.
                // A stop from the previous turn can arrive after Talk went down.
                // Keep the new recording visible after releasing any held input.
                if l.label == "Paused", !stopped, live == nil, microphoneCapturing { return }
                if l.label == "Paused" { cancelOnDeviceSpeech() }
                // The brain's "Paused" answering the user's stop keeps "Stopped" on screen.
                if !(stopped && l.label == "Paused") {
                    overlay?.model.setLabel(Self.shownLabel(l.label, microphoneOpen: microphoneCapturing), detail: l.detail)
                }
                if interrupted && !stopped {
                    overlay?.model.say("Keyboard or pointer input stopped the task. Hold Talk to try again.")
                }
                events.label(l)
            }
        case EventType.commands:
            guard !takeoverPending else { return }  // old commands may still be in flight
            if let c = try? env.payload(CommandsEvent.self) {
                // A command delivered again never runs twice; the brain
                // already has (or will get) the first run's result.
                let fresh = c.cmds.filter { cmd in
                    if seenCmds.take(cmd.cmd_id) { return true }
                    events.log("cmd \(id: cmd.cmd_id): delivered again, not run")
                    return false
                }
                queue += fresh.map { var w = $0; if w.frame_seq == nil { w.frame_seq = c.frame_seq }; return w }
                pump()
            }
        case EventType.safetyStarted, EventType.safetyFinished:
            if let s = try? env.payload(SafetyEvent.self) {
                if env.type == EventType.safetyStarted { preview(s) }
                events.safety(s, env.type == EventType.safetyFinished)
                // Blocked, or allowed and then not sent after all (stale target,
                // repeat guard): no click comes, so the Drop goes back now.
                if s.outcome == "block" || s.withdrawn == true { overlay?.model.cancelPreview() }
                if s.outcome == "block" { overlay?.model.showError(s.reason ?? "Blocked for safety") }  // showError fits it in 40
            }
        case EventType.confirmRequest:
            guard !takeoverPending else { return }
            if let r = try? env.payload(ConfirmRequest.self) { confirm(r) }
        case EventType.inkDraw:
            if let i = try? env.payload(InkDraw.self) { ink(i) }
        case EventType.say:
            if let s = try? env.payload(SayEvent.self) { say(s.text) }
        case EventType.sayPartial:
            // Words of a say line still streaming: shown only, never spoken
            // or logged; the complete `say` does both, as before.
            if let p = try? env.payload(SayPartial.self) {
                if p.withdrawn == true { overlay?.model.withdrawPartialSay() } else { overlay?.model.sayPartial(p.text) }
            }
        case EventType.taskUpdated:
            if let t = try? env.payload(TaskUpdated.self) {
                let next = Self.linkBrowserOwner(tracked: openedForTask, id: t.task_id, state: t.state)
                openedForTask = next.owner
                if next.forget { work.async { [executor] in executor.openedApp = nil } }
                if t.state == "done", overlay?.model.state != .error { overlay?.model.set(state: .done) }
                noteTask(t)
                events.task(t)
            }
        case EventType.axQuery:
            if let q = try? env.payload(AXQuery.self) { answerAX(q) }
        case EventType.liveState:
            if let l = try? env.payload(LiveState.self) {
                live = l.on ? l : nil
                if !l.on { voice?.flush() }
                overlay?.model.set(state: l.on && config.sendsMicrophone ? .listening : .idle)
                if let e = l.error { overlay?.model.showError(e) }
                events.liveState(l)
            }
        case EventType.liveTranscript:
            if let t = try? env.payload(LiveTranscript.self) {
                if t.role == "user" { overlay?.model.transcript(t.text) } else { overlay?.model.say(t.text) }
                events.liveTranscript(t)
            }
        case EventType.liveActivity:
            if let a = try? env.payload(LiveActivity.self) {
                if a.interrupted == true { voice?.flush() }
                if a.who == "user", a.active, !busy { overlay?.model.set(state: .listening) }
                events.liveActivity(a)
            }
        case EventType.clockReport:
            if let c = try? env.payload(ClockReport.self) { events.clock(c) }
        case EventType.error:
            if let e = try? env.payload(ErrorEvent.self) {
                if e.code == "audio", e.speech_fallback == true, config.onDeviceSpeech != nil {
                    let pcm = talk.take()
                    // A failed recording the user has since stopped is stale,
                    // whether or not a copy was kept: it neither runs nor shows.
                    if stopped { return }
                    if !pcm.isEmpty {
                        let turn = UUID()
                        speechTurn = turn
                        Task { [weak self] in await self?.transcribeOnDevice(pcm, after: e, turn: turn) }
                        return
                    }
                }
                if e.code == "insert" || e.code == "bad_event" { insertPending = false }  // that Insert will not come down
                // A plain line that fits; the app puts the whole reason in the answer card.
                overlay?.model.showError(CompanionNotice.error(code: e.code, message: e.message).short)
                events.error(e)
            }
        default:
            events.log("unhandled event \(env.type)")
        }
    }

    /// The gate is deciding a line that acts at a point: fly the Drop there
    /// now, so the user sees where it will act before the decision lands.
    /// Feedback only: nothing is posted until the line itself arrives, and
    /// the preview lands with no click ripple. A block, a declined or timed
    /// out confirmation, a withdrawn line or Stop takes it back
    /// (`BuddyModel.cancelPreview`).
    func preview(_ s: SafetyEvent) {
        guard !takeoverPending, !stopped, config.flyToTargets, let o = overlay,
              let p = Self.previewPoint(s, mapping: s.frame_seq.flatMap { frames[$0] } ?? latest) else { return }
        o.model.preview(to: p)
    }

    /// The global point a `computer.safety.started` target names, or nil.
    static func previewPoint(_ s: SafetyEvent, mapping: Mapping?) -> CGPoint? {
        guard let t = s.target, let m = mapping, t.x.isFinite, t.y.isFinite else { return nil }
        let g = m.toGlobal(t.x, t.y)
        return CGPoint(x: g.x, y: g.y)
    }

    /// The pill waits the shorter of the brain's countdown and Settings.
    /// A missing or nonsense value falls back to the 10 s cap.
    static func confirmWait(requested: Double, limit: Double) -> Double {
        let cap = limit.isFinite && limit > 0 ? limit : 10
        let asked = requested.isFinite && requested > 0 ? requested : cap
        return min(asked, cap)
    }

    func confirm(_ r: ConfirmRequest) {
        if let o = overlay {
            o.model.requestConfirm(id: r.confirm_id, summary: r.summary,
                                   countdown: Self.confirmWait(requested: r.countdown_s, limit: confirmCountdown))
            o.presentConfirmation()
        } else {
            let ok = config.autoConfirm ?? false
            events.log("confirmation \(public: ok ? "approved" : "denied") by --confirm policy")
            send(EventType.confirmReply, ConfirmReply(confirmID: r.confirm_id, approved: ok))
        }
    }

    func ink(_ i: InkDraw) {
        guard let o = overlay, let m = latest else { return }
        let x = i.params["x"]?.double ?? 0, y = i.params["y"]?.double ?? 0
        let w = i.params["w"]?.double ?? i.params["r"].map { ($0.double ?? 10) * 2 } ?? 40
        let h = i.params["h"]?.double ?? w
        let a = m.toGlobal(x, y), b = m.toGlobal(x + w, y + h)
        let color = Theme.Palette.canopy
        o.model.draw(.init(shape: i.shape, rect: CGRect(x: a.x, y: a.y, width: b.x - a.x, height: b.y - a.y), color: color,
                           until: BuddyModel.now + Double(i.ttl_ms ?? 1200) / 1000, text: i.params["text"]?.string,
                           clip: inkClip(m)))
    }

    /// A `say` line: the bubble. Spoken too only with `Freefall.voiceOutput`
    /// on, and never while Live is talking itself.
    func say(_ text: String) {
        overlay?.model.say(text)
        if Freefall.voiceOutput, live == nil, !stopped { speaker?.speak(text) }
        events.say(text)
    }

    /// Where ink may land: the target app's windows (the process the capture
    /// is bound to), else the frame's area. Global points.
    func inkClip(_ m: Mapping?) -> [CGRect]? {
        if config.targetApp != nil {
            guard let pid = capturer?.bound?.pid else { return m.map { [Self.area($0)] } ?? [] }
            return ScreenCapturer.windowBounds(pid: pid).map { CGRect(x: $0.x, y: $0.y, width: $0.w, height: $0.h) }
        }
        return m.map { [Self.area($0)] }
    }

    static func area(_ m: Mapping) -> CGRect {
        CGRect(x: m.display.x, y: m.display.y, width: m.display.widthPt, height: m.display.heightPt)
    }

    /// Point and draw lines: what they show, in global points (pure, testable).
    /// `area`: the element's frame for `#N` lines; `bounds`: its display.
    static func mark(for c: Command, mapping m: Mapping?, area: CGRect? = nil, at center: CGPoint? = nil,
                     bounds: CGRect? = nil) -> GuideMark? {
        func g(_ x: Int, _ y: Int) -> CGPoint? { m.map { let p = $0.toGlobal(Double(x), Double(y)); return CGPoint(x: p.x, y: p.y) } }
        switch c {
        case .pointAt(let x, let y, let label):
            guard let p = g(x, y) else { return nil }
            return GuideMark(kind: "point", point: p, rect: CGRect(origin: p, size: .zero), label: label)
        case .pointElement(_, let label):
            guard let p = center else { return nil }
            return GuideMark(kind: "point", point: p, rect: area ?? CGRect(origin: p, size: .zero), label: label)
        case .draw(let d):
            guard let place = DrawGeometry.place(d, mapping: m, element: d.element != nil ? area : nil, bounds: bounds) else {
                return d.shape == .answer || d.shape == .erase ? GuideMark(kind: d.shape.rawValue, label: d.text ?? d.id) : nil
            }
            let point = d.shape == .arrow || d.shape == .line ? place.points.last : place.anchor
            return GuideMark(kind: d.shape.rawValue, point: point, rect: place.rect, label: d.text)
        case .clearInk:
            return GuideMark(kind: "clear")
        default:
            return nil
        }
    }

    /// Show a point or `clear`. The overlay flies, the real pointer never moves.
    /// Draw lines go through `runDraw`, which can refuse them.
    func show(_ c: Command, mapping: Mapping?, outcome out: ExecOutcome) {
        guard let mark = Self.mark(for: c, mapping: mapping, area: out.area, at: out.cursor) else { return }
        events.guide(mark)
        guard let o = overlay else { return }
        let store = o.drawing.store
        let now = BuddyModel.now
        switch mark.kind {
        case "clear":
            o.model.clearInk()
            store.clear(byUser: false)
        case "point":
            guard let p = mark.point else { return }
            o.model.point(to: p)
            var below = p.y + 34  // under the companion, which lands on the point
            if let r = mark.rect, r.width > 2, r.height > 2 {  // an element: outline it too
                try? store.add(DrawItem(spec: DrawSpec(shape: .box), place: DrawPlacement(rect: r.insetBy(dx: -4, dy: -4)), start: now))
                below = max(below, r.maxY + 8)
            }
            if let label = mark.label, !label.isEmpty {
                try? store.add(DrawItem(spec: DrawSpec(shape: .label, text: label),
                                        place: DrawPlacement(rect: CGRect(origin: p, size: .zero), anchor: CGPoint(x: p.x, y: below)),
                                        start: now))
            }
        default:
            break
        }
    }

    /// A draw line: place it, check it (drawing paused, password fields,
    /// limits), show it, then acknowledge. A refusal is an ordinary error
    /// (draw_secure_field, draw_limit, draw_paused); the brain only tells the
    /// model, the run goes on.
    func runDraw(_ cmd: WireCommand, _ spec: DrawSpec, mapping: Mapping?, element: (node: AXNode, frame: CGRect)?, ticket: UUID) {
        func done(_ out: ExecOutcome) { if generation == ticket { finish(cmd, out) } }
        guard let o = overlay else {
            done(ExecOutcome(ok: true, via: "overlay", postedAt: clock.now()))
            return
        }
        let store = o.drawing.store
        if spec.shape == .erase {
            if let name = spec.id {
                store.erase(name: name)
            } else if let place = DrawGeometry.place(spec, mapping: mapping) {
                store.erase(touching: place.rect)
            }
            events.guide(GuideMark(kind: "erase", label: spec.id))
            done(ExecOutcome(ok: true, via: "overlay", postedAt: clock.now()))
            return
        }
        let pointer = Displays.pointer
        let displays = Displays.all()
        var guess = pointer
        if let e = element {
            guess = CGPoint(x: e.frame.midX, y: e.frame.midY)
        } else if let m = mapping, spec.nums.count >= 2 {
            let g = m.toGlobal(Double(spec.nums[0]), Double(spec.nums[1]))
            guess = CGPoint(x: g.x, y: g.y)
        }
        let bounds = OverlayGeometry.display(for: guess, in: displays).map(OverlayGeometry.frame(of:))
        let placed = DrawGeometry.place(spec, mapping: mapping, element: element?.frame, bounds: bounds)
            ?? (spec.shape == .answer ? DrawPlacement(rect: CGRect(origin: pointer, size: .zero), anchor: pointer) : nil)
        guard let place = placed else {
            done(ExecOutcome(ok: false, error: "no_frame_mapping", via: "none"))
            return
        }
        if store.paused {
            done(ExecOutcome(ok: false, error: "draw_paused: the user turned drawing off", via: "none"))
            return
        }
        let target = config.targetApp
        let free = spec.shape == .answer && spec.nums.isEmpty && element == nil
        let center = CGPoint(x: place.rect.midX, y: place.rect.midY)
        axWork.async { [weak self] in
            // The window it sits on (it follows that window), and that app's
            // password fields: frames only, never values, never sent.
            guard let self else { return }
            let pid = target.flatMap { Apps.find($0)?.processIdentifier } ?? element?.node.pid
            let found = free ? (window: nil, fields: []) : self.drawLookup(center, pid, element == nil)
            let win = found.window
            let covers = SecureFields.covers(place, shape: spec.shape, fields: found.fields)
            DispatchQueue.main.async {
                guard self.generation == ticket else { return }
                if covers {
                    done(ExecOutcome(ok: false, error: "draw_secure_field: never drawn over a password field", via: "none"))
                    return
                }
                var start = BuddyModel.now
                var drawTime = 0.45
                if spec.shape.isInk || spec.shape == .stroke {
                    let speed = Double(spec.speed ?? (spec.shape == .marker ? 900 : spec.shape == .stroke ? 1400 : 700))
                    drawTime = Polyline.duration(place.points, speed: speed)
                    if spec.shape.isInk { start += o.model.trace(place.points, duration: drawTime) }
                }
                let item = DrawItem(spec: spec, place: place, start: start, drawTime: drawTime, window: win?.id,
                                    onElement: element != nil)
                do {
                    try store.add(item, element: element?.node)
                } catch DrawError.limit(let why) {
                    done(ExecOutcome(ok: false, error: why, via: "none"))
                    return
                } catch {
                    done(ExecOutcome(ok: false, error: "draw_limit", via: "none"))
                    return
                }
                if let w = win { o.drawing.anchor(window: w.id, origin: w.origin) }
                self.events.guide(GuideMark(kind: spec.shape.rawValue,
                                            point: spec.shape == .arrow || spec.shape == .line ? place.points.last : place.anchor,
                                            rect: place.rect, label: spec.text))
                done(ExecOutcome(ok: true, via: "overlay", postedAt: self.clock.now(), cursor: place.anchor))
            }
        }
    }

    // MARK: - Commands

    /// Run queued commands one at a time; acknowledge each.
    func pump() {
        guard inFlight == nil, !queue.isEmpty else { return }
        let cmd = queue.removeFirst()
        inFlight = cmd
        busy = true
        // The user can see that Freefall acts, and Stop it.
        if IndicatorWatch.check(.command) { events.log("indicator miss: cmd \(id: cmd.cmd_id), \(public: IndicatorWatch.counts)") }
        // An Insert's `type` line, checked before any backend is picked.
        if insertPending, case .type? = CommandParser.parse(cmd.line)?.command {
            insertPending = false
            let mode = cmd.mode.flatMap(InputMode.init(rawValue:)) ?? config.mode
            if let refusal = Self.insertRefusal(mode: mode, targetApp: config.targetApp, targetFrontmost: targetFrontmost()) {
                finish(cmd, ExecOutcome(ok: false, error: refusal, via: "none"))
                return
            }
        }
        guard let backend = backend(for: cmd) else {
            finish(cmd, ExecOutcome(ok: false, error: "mode_unavailable", via: "none"))
            return
        }
        let ticket = generation
        let mapping = cmd.frame_seq.flatMap { frames[$0] } ?? latest
        let parsed = CommandParser.parse(cmd.line, width: mapping?.shotW, height: mapping?.shotH)
        guard let p = parsed, let command = p.command else {
            var reason = "unparsed"
            if case .rejected(let r)? = parsed?.result { reason = r }
            finish(cmd, ExecOutcome(ok: false, error: "bad_command: \(reason)", via: "none"))
            return
        }
        // Drive with no shared app: Freefall in front would take this line's
        // keys or clicks. Give the keyboard back to the user's app first.
        if let back = freefallInFront(command, backend: backend) {
            giveBack(cmd, to: back, ticket: ticket)
            return
        }
        // The same with the command box holding the keyboard while the user's app is in front.
        if boxHoldsKeys(command, backend: backend) {
            releaseBox(cmd, ticket: ticket)
            return
        }
        if command.element != nil {
            runElement(cmd, command, backend: backend, ticket: ticket)
            return
        }
        if case .copyRegion = command {
            // No screen point to act on, so no stale check: the picture is the
            // frame region the model chose, cut by the brain.
            finish(cmd, backend.copyPicture(cmd.image.flatMap { Data(base64Encoded: $0.png) }))
            return
        }
        // inspect posts no input, and the brain cuts its zoom from the turn's
        // own frame: a screen that changed since is not a reason to fail it
        // (public #938).
        let readsItsFrame: Bool = { if case .inspect = command { return true } else { return false } }()
        if !readsItsFrame, let pt = command.point {
            let now = clock.now()
            var stale = history.isStale(seq: cmd.frame_seq, now: now, point: pt)
            // A drag picks up at command.point but releases at a second target.
            if case .drag(_, _, let x, let y) = command {
                stale = stale || history.isStale(seq: cmd.frame_seq, now: now, point: (x, y))
            }
            // An open menu changes the screen around its items as the pointer
            // moves over it: a click on one of its items is not stale for
            // that, when the menu was already open on the line's frame (the
            // last focus read before it was in that menu) and the item under
            // the point is still the one there on that frame. A menu that
            // opened after the frame was never seen: its items may sit
            // elsewhere (real-119 r119g: "click the select, click Dark" in one
            // batch pressed Automatic). And a long menu that scrolled, a
            // type-select or a rebuilt menu can put another item, say Move
            // to Trash, under the point. The item is read again through
            // Accessibility when it is pressed (Executor.openMenuItemAt).
            if stale, case .click = command, let seq = cmd.frame_seq, let m = frames[seq] ?? latest,
               let shown = history.entries.last(where: { $0.seq == seq })?.ts {
                let g = m.toGlobal(Double(pt.x), Double(pt.y))
                let at = CGPoint(x: g.x, y: g.y)
                if let item = backend.openMenuItemAt(at), let menu = menuOfItem(item),
                   let seen = focusGuard.lastRead(atOrBefore: shown), seen.container == menu,
                   Self.menuItemUnchanged(now: titleOfItem(item),
                                          atFrame: [frameMenuItems[seq]?.first(where: { $0.rect.contains(CGPoint(x: pt.x, y: pt.y)) })?.title,
                                                    menuSnapshots.last(where: { $0.t <= shown && $0.snapshot.menu == menu })?.snapshot.title(at: at)]) {
                    stale = false
                }
            }
            if stale {
                finish(cmd, ExecOutcome(ok: false, error: "stale_target", via: "none"))
                return
            }
        }
        // Never block the serial input queue (and therefore Stop) on a wait.
        if case .wait(let ms) = command {
            waitingOn = cmd.cmd_id
            DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(ms)) { [weak self] in
                guard let self, self.generation == ticket else { return }
                self.finish(cmd, ExecOutcome(ok: true, via: "noop", postedAt: self.clock.now()))
            }
            return
        }
        if command.isShow {
            // Point and ink: the executor checks the mode (and posts nothing),
            // then the overlay shows it; the ack does not wait for the flight.
            let out = backend.execute(command, mapping: mapping)
            if out.ok, case .draw(let d) = command {
                runDraw(cmd, d, mapping: mapping, element: nil, ticket: ticket)
                return
            }
            if out.ok { show(command, mapping: mapping, outcome: out) }
            finish(cmd, out)
            return
        }
        // The action runs now; the Drop flies to the target alongside it.
        if let pt = command.point, let m = mapping, let o = overlay, config.flyToTargets {
            let g = m.toGlobal(Double(pt.x), Double(pt.y))
            o.model.fly(to: CGPoint(x: g.x, y: g.y))
        }
        let recheck = focusCheck(cmd, command, backend: backend)
        work.async { [weak self] in
            // Stopped while this waited on the queue: post nothing.
            guard let self, self.generation == ticket else { return }
            // Return or Space: re-read focus right before posting. In a new
            // sheet, dialog or window since the gate's read: post nothing.
            if let check = recheck, let why = check.refusalNow() {
                let refused = Self.focusMoved(why)
                DispatchQueue.main.async {
                    guard self.generation == ticket else { return }
                    self.finish(cmd, refused)
                }
                return
            }
            let out = backend.execute(command, mapping: mapping, confirmed: cmd.confirmed == true,
                                      localMenu: cmd.local_menu == true, activate: cmd.activate == true)
            DispatchQueue.main.async {
                guard self.generation == ticket else { return }
                // The one Background line that changes what the keyboard reaches.
                if out.ok, cmd.activate == true, self.config.mode == .background,
                   ["app", "folder"].contains(out.observed["open"] ?? "") {
                    self.events.log("cmd \(cmd.cmd_id): background open brought it forward (activate)")
                }
                let current = self.inFlight?.cmd_id == cmd.cmd_id
                self.finish(cmd, out)
                self.reportAfterPointer(command, mode: backend.mode, out: out, current: current)
            }
        }
    }

    /// The focus check before a Return or Space line posts (`FocusGuard`),
    /// taken on the main thread: the app to re-read, and the focus reads the
    /// gate could have used, from the last one before the line's frame (else
    /// before the previous command finished). nil for other lines, and for
    /// dry-run, which posts nothing.
    struct FocusCheck {
        let app: NSRunningApplication?
        let guardReads: FocusGuard<AXContainer>
        let since: Double
        let read: (NSRunningApplication?) -> AXContainer?
        var readOpener: (NSRunningApplication?) -> AXContainer? = { _ in nil }
        /// The focused element the gate judged the line on (`expect_focus`),
        /// and how to read it now. A different role or title: refuse.
        var expected: WireCommand.ExpectFocus? = nil
        var readFocus: (NSRunningApplication?) -> (role: String, title: String, context: String)? = { _ in nil }
        /// When the gate judged the line on an on-demand focus read: that
        /// read's time. The container check then uses that read and later
        /// ones (`FocusGuard.allows(_:readsFrom:)`).
        var readSince: Double? = nil
        /// Reads focus now (call it on the executor queue) and compares.
        func allowsNow() -> Bool { refusalNow() == nil }

        /// Why the line is refused now, as fixed text the brain may see (it
        /// names no app or element), or nil when it may post.
        func refusalNow() -> String? {
            if let expected, !Self.same(expected, readFocus(app)) { return Self.fieldChanged }
            let fresh = read(app)
            if let readSince {
                if guardReads.allows(fresh, readsFrom: readSince) { return nil }
                if let opener = readOpener(app), guardReads.allows(fresh, readsFrom: readSince, opener: opener) { return nil }
                return Self.containerMoved
            }
            if guardReads.allows(fresh, since: since) { return nil }
            // Only when that failed: the open menu of the focused pop-up.
            if let opener = readOpener(app), guardReads.allows(fresh, since: since, opener: opener) { return nil }
            return Self.containerMoved
        }

        /// The element focused now is not the one the gate judged the line on.
        static let fieldChanged = "the focused element changed after the safety check; nothing pressed"
        /// The focus is in another sheet, dialog, menu or window than the
        /// gate's read (`FocusGuard`).
        static let containerMoved = "focus moved to a new sheet, dialog or window; nothing pressed"

        /// The element focused now is the one the gate judged: the same role
        /// and title, as AXSearch.focus names them. Nothing focused: not the same.
        static func same(_ e: WireCommand.ExpectFocus, _ now: (role: String, title: String, context: String)?) -> Bool {
            guard let now else { return false }
            return now.role == e.role && now.title == e.title
        }
    }

    func focusCheck(_ cmd: WireCommand, _ command: Command, backend: Executor) -> FocusCheck? {
        guard FocusGuard<AXContainer>.guards(command) || cmd.expect_focus != nil, backend !== simulation,
              backend.mode != .dryRun else { return nil }
        let frameTime = cmd.frame_seq.flatMap { seq in history.entries.last(where: { $0.seq == seq })?.ts }
        // FocusCheck compares role and title only; the chrome field is not part of it.
        let readNow = readFocusNow
        var check = FocusCheck(app: appForAX(config.targetApp, capturer?.bound), guardReads: focusGuard,
                               since: frameTime ?? lastFinishedAt ?? -Double.infinity, read: readFocusContainer,
                               readOpener: readFocusOpener, expected: cmd.expect_focus,
                               readFocus: { app in readNow(app).map { ($0.role, $0.title, $0.context) } })
        let tableTime = cmd.expect_focus?.table_seq.flatMap { seq in history.entries.last(where: { $0.seq == seq })?.ts }
        let ownTable = cmd.frame_seq.flatMap { frameContainers[$0] }
        check.readSince = Self.readSince(expected: cmd.expect_focus, answer: lastFocusAnswer, tableTime: tableTime,
                                         ownTable: ownTable)
        return check
    }

    /// The read a line was judged on: the last on-demand focus answer, when
    /// the line's `expect_focus` names the element it read and the gate
    /// judged it on a screen that showed the read's container: one from at
    /// or after the read (`table_seq`, a frame this client captured at
    /// `tableTime`), or the line's own table (`ownTable`, the containers the
    /// table read for the line's frame covered) when it covered the
    /// container the read was in. nil otherwise (no expectation, another
    /// element, a container neither table showed, a frame this client no
    /// longer knows): the frame-time check.
    static func readSince(expected: WireCommand.ExpectFocus?,
                          answer: (t: Double, role: String, title: String, container: AXContainer?)?,
                          tableTime: Double?, ownTable: [AXContainer]? = nil) -> Double? {
        guard let expected, let answer, answer.role == expected.role, answer.title == expected.title else { return nil }
        if let tableTime, tableTime >= answer.t { return answer.t }
        if let read = answer.container, let ownTable, ownTable.contains(read) { return answer.t }
        return nil
    }

    /// The Return or Space recheck refused the line. `why` is one of
    /// FocusCheck's fixed texts: it goes to the brain as the result's
    /// detail (the model and the run log see why), and to the pill.
    static func focusMoved(_ why: String = FocusCheck.containerMoved) -> ExecOutcome {
        var out = ExecOutcome(ok: false, error: "stale_target", via: "none", observed: ["detail": why])
        out.localNote = LogLine(stringLiteral: why)  // fixed text, not private
        return out
    }

    // MARK: - Drive: Freefall in front at an action

    /// The app Freefall should give the keyboard back to: the last app other
    /// than Freefall that became active (set by the app). Nil: none known.
    public var appToGiveBack: () -> pid_t? = { nil }
    var ownPID: pid_t = ProcessInfo.processInfo.processIdentifier
    var frontPID: () -> pid_t? = { Apps.frontmost?.processIdentifier }
    var activateApp: (pid_t) -> Bool = { NSRunningApplication(processIdentifier: $0)?.activate() ?? false }
    var giveBackWait: TimeInterval = 1.0
    var giveBackPoll: TimeInterval = 0.02
    var giveBackAfter: (TimeInterval, @escaping () -> Void) -> Void = { delay, run in
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: run)
    }
    /// Once per `giveBackEvery`: an app that will not come forward is not
    /// asked again for every line (the lines then run as before).
    var lastGiveBack: Double?
    static let giveBackEvery: Double = 10

    static let freefallWasInFront = ExecOutcome(
        ok: false, error: "stale_target", via: "none",
        observed: ["detail": "Freefall was in front; the app the user was in is in front again, nothing was posted"])

    /// Lines whose keys or pointer go to the app in front in Drive.
    static func postsToFront(_ c: Command) -> Bool {
        switch c {
        case .move, .click, .double, .drag, .scroll, .type, .press, .hold, .holdMouse,
             .pressElement, .typeElement, .focusElement:
            return true
        default:
            return false
        }
    }

    /// The app to bring back, when a Drive line with no shared app would go
    /// to Freefall itself: Freefall in front (its command box, or macOS
    /// activating it late after the box asked), a known other app, and no
    /// such attempt in the last `giveBackEvery` seconds.
    func freefallInFront(_ command: Command, backend: Executor) -> pid_t? {
        guard backend.mode == .drive, config.targetApp == nil, Self.postsToFront(command),
              frontPID() == ownPID, let back = appToGiveBack(), back != ownPID else { return nil }
        if let t = lastGiveBack, clock.now() - t < Self.giveBackEvery { return nil }
        return back
    }

    /// Bring `back` forward, wait until it is in front (or `giveBackWait`),
    /// send a fresh client.state, and refuse the line with `stale_target`:
    /// the brain planned it with Freefall in front, so it looks again.
    func giveBack(_ cmd: WireCommand, to back: pid_t, ticket: UUID) {
        lastGiveBack = clock.now()
        events.log("cmd \(id: cmd.cmd_id): Freefall was in front; giving the keyboard back")
        guard activateApp(back) else {
            reportStateNow { [weak self] in self?.finishIfCurrent(cmd, Self.freefallWasInFront, ticket: ticket) }
            return
        }
        let deadline = clock.now() + giveBackWait
        func poll() {
            guard generation == ticket else { return }
            if frontPID() == back || !(clock.now() < deadline) {
                reportStateNow { [weak self] in self?.finishIfCurrent(cmd, Self.freefallWasInFront, ticket: ticket) }
                return
            }
            giveBackAfter(giveBackPoll) { poll() }
        }
        poll()
    }

    // MARK: - Drive: the command box holds the keyboard at a key line

    /// The command box, a non-activating panel, is the key window (set by
    /// the app). Replaceable in tests.
    public var commandBoxHasKeyboard: () -> Bool = { CommandBoxKeyboard.shared.held }
    /// Closes the command box (set by the app); the app in front then has the keyboard again.
    public var closeCommandBox: () -> Void = {}

    static let commandBoxHadKeyboard = ExecOutcome(
        ok: false, error: "stale_target", via: "none",
        observed: ["detail": "the Freefall command box had the keyboard; it was closed, nothing was posted"])

    /// Lines whose keys go to the key window in Drive. Clicks are not among
    /// them: a click on another app's window takes the keyboard from the box
    /// by itself, and one on the box is refused by the executor.
    static func postsKeys(_ c: Command) -> Bool {
        switch c {
        case .type, .press, .hold, .typeElement:
            return true
        default:
            return false
        }
    }

    /// A Drive key line with no shared app while the command box has the
    /// keyboard (the user opened it during a task, Freefall not in front):
    /// its keys would type into the box. Once per `giveBackEvery`, as
    /// `freefallInFront`; after that the executor still refuses such keys.
    func boxHoldsKeys(_ command: Command, backend: Executor) -> Bool {
        guard backend.mode == .drive, config.targetApp == nil, Self.postsKeys(command),
              commandBoxHasKeyboard() else { return false }
        if let t = lastGiveBack, clock.now() - t < Self.giveBackEvery { return false }
        return true
    }

    /// Close the box, send a fresh client.state, and refuse the line with
    /// `stale_target`, so the brain plans it again with the user's app keyed.
    func releaseBox(_ cmd: WireCommand, ticket: UUID) {
        lastGiveBack = clock.now()
        events.log("cmd \(id: cmd.cmd_id): the command box had the keyboard; closing it")
        closeCommandBox()
        reportStateNow { [weak self] in self?.finishIfCurrent(cmd, Self.commandBoxHadKeyboard, ticket: ticket) }
    }

    func finishIfCurrent(_ cmd: WireCommand, _ out: ExecOutcome, ticket: UUID) {
        guard generation == ticket else { return }
        finish(cmd, out)
    }

    /// What the brain gets for one command: `error` and `observed` only,
    /// never `localNote`.
    /// `press #N` and friends: resolve N in the table the brain named, then
    /// re-read and act on the executor's queue (never on the main thread).
    func runElement(_ cmd: WireCommand, _ command: Command, backend: Executor, ticket: UUID) {
        guard let ref = cmd.element, ref.n == command.element else {
            finish(cmd, ExecOutcome(ok: false, error: "stale_target", via: "none"))
            return
        }
        if let entry = tables.lookup(table: ref.table, n: ref.n) {
            let mapping = latest
            if let o = overlay, let c = entry.snapshot.center, config.flyToTargets, !command.isShow {
                o.model.fly(to: CGPoint(x: c.x, y: c.y))
            }
            work.async { [weak self] in
                // Stopped while this waited on the queue: post nothing.
                guard let self, self.generation == ticket else { return }
                let out = backend.executeElement(command, node: entry.ref, expected: entry.snapshot, mapping: mapping,
                                                 axOnly: cmd.ax_only == true, confirmed: cmd.confirmed == true,
                                                 toggle: cmd.toggle == true)
                DispatchQueue.main.async {
                    guard self.generation == ticket else { return }
                    if out.ok, case .draw(let d) = command, let area = out.area {
                        self.runDraw(cmd, d, mapping: mapping, element: (entry.ref, area), ticket: ticket)
                        return
                    }
                    if out.ok, command.isShow { self.show(command, mapping: mapping, outcome: out) }
                    let current = self.inFlight?.cmd_id == cmd.cmd_id
                    self.finish(cmd, out)
                    self.reportAfterPointer(command, mode: backend.mode, out: out, current: current)
                }
            }
            return
        }
        if let ocrTable = ocrTables[ref.table], let match = ocrTable.matches[ref.n] {
            runOCRElement(cmd, command, match: match, appPID: ocrTable.appPID, mapping: ocrTable.mapping,
                          backend: backend, ticket: ticket)
            return
        }
        // An unknown or dropped table: the brain replans on a newer one.
        finish(cmd, ExecOutcome(ok: false, error: "stale_target", via: "none"))
    }

    /// Execute a Vision OCR fallback target registered by `answerNamed`.
    /// Never bypasses `ax_only`, mapping freshness, whole-screen frontmost /
    /// window-occlusion checks, or secure-field exclusion (even when confirmed).
    func runOCRElement(_ cmd: WireCommand, _ command: Command, match: VisionOCR.Match, appPID: pid_t?,
                       mapping: Mapping, backend: Executor, ticket: UUID) {
        guard case .pressElement = command else {
            finish(cmd, ExecOutcome(ok: false, error: "stale_target", via: "none"))
            return
        }
        if cmd.ax_only == true {
            finish(cmd, Executor.axFocusFailed)
            return
        }
        guard latest == mapping else {
            finish(cmd, ExecOutcome(ok: false, error: "stale_target", via: "none"))
            return
        }
        if let o = overlay, config.flyToTargets {
            o.model.fly(to: match.centerGlobal)
        }
        let wholeScreen = config.targetApp == nil
        let secureInputCheck = secureInputOn
        let secureRectsCheck = secureShotRectsForOCR
        let windowsCheck = screenWindows
        let frontCheck = frontPID
        work.async { [weak self] in
            guard let self, self.generation == ticket else { return }
            func refuse(_ out: ExecOutcome) {
                DispatchQueue.main.async {
                    guard self.generation == ticket else { return }
                    self.finish(cmd, out)
                }
            }
            // (a) Mapping freshness: frame geometry must not have changed since lookup.
            guard self.currentLatestMapping() == mapping else {
                refuse(ExecOutcome(ok: false, error: "stale_target", via: "none"))
                return
            }
            // (b) Whole-screen mode: target app must still be frontmost and the
            //     OCR target rect must still be uncovered by any other window.
            if wholeScreen {
                guard let pid = appPID, frontCheck() == pid else {
                    refuse(ExecOutcome(ok: false, error: "stale_target", via: "none"))
                    return
                }
                let r = match.globalRect
                let snap = ElementSnapshot(
                    role: "AXButton", name: match.text,
                    frame: [Double(r.minX), Double(r.minY), Double(r.width), Double(r.height)],
                    enabled: true, pid: pid
                )
                if !ScreenTableFilter.uncovered(snap, layer: nil, pid: pid, windows: windowsCheck()) {
                    refuse(ExecOutcome(ok: false, error: "stale_target", via: "none",
                                       observed: ["detail": "covered_by_window"]))
                    return
                }
            }
            // (c) ALWAYS enforce Secure Input and password-field exclusion on
            //     OCR clicks, even when `cmd.confirmed == true` (OCR never
            //     targets password fields).
            if secureInputCheck() {
                refuse(Executor.secureFieldRefusal)
                return
            }
            if let pid = appPID {
                let excluded = secureRectsCheck(pid, mapping)
                if VisionOCR.overlapsExcluded(match.shotRect, excluded: excluded) {
                    refuse(Executor.secureFieldRefusal)
                    return
                }
            }
            let pt = match.centerShot
            var out = backend.execute(.click(x: pt.x, y: pt.y, button: .left, count: 1),
                                      mapping: mapping, confirmed: cmd.confirmed == true)
            out.observed["ocr_source"] = "vision"
            out.observed["ocr_confidence"] = String(format: "%.2f", match.confidence)
            DispatchQueue.main.async {
                guard self.generation == ticket else { return }
                let current = self.inFlight?.cmd_id == cmd.cmd_id
                self.finish(cmd, out)
                self.reportAfterPointer(command, mode: backend.mode, out: out, current: current)
            }
        }
    }

    func commandResult(_ cmd: WireCommand, _ out: ExecOutcome) -> CommandResult {
        var obs = out.observedJSON
        if case .object(var o) = obs, !out.planned.isEmpty, config.mode == .dryRun {
            o["planned"] = .array(out.planned.prefix(12).map { .string($0.describe) })
            obs = .object(o)
        }
        return CommandResult(cmdID: cmd.cmd_id, ok: out.ok, at: out.postedAt ?? clock.now(), error: out.error, observed: obs)
    }

    func finish(_ cmd: WireCommand, _ out: ExecOutcome) {
        guard inFlight?.cmd_id == cmd.cmd_id else { return }  // NACKed meanwhile
        inFlight = nil
        waitingOn = nil
        busy = !queue.isEmpty
        lastRanCmd = cmd.cmd_id
        lastFinishedAt = clock.now()
        releasePillPark()  // the command it moved for ended
        retryMailFocusWhenQuiet()
        send(EventType.commandResults, CommandResults(results: [commandResult(cmd, out)]))
        // The local note may name another app: log and show it, never send it.
        // While the model may see Freefall the pill can land in a frame, so
        // it then shows the error without the name.
        if let note = out.localNote {
            events.log("cmd \(id: cmd.cmd_id): \(note)")
            if let o = overlay { o.model.showError(o.visibleToCapture ? "Blocked by another app" : note.text) }
        }
        events.commandDone(cmd, out)
        if !queue.isEmpty {
            DispatchQueue.main.async { [weak self] in self?.pump() }
        }
    }

    // MARK: - Stop paths

    func userInput(_ d: InputArbiter.Decision) {
        switch d {
        case .ignore: return
        case .interrupt: halt(nack: .userInput)
        case .killAll: userStop()
        }
    }

    /// Esc twice and the pill's Stop: the same stop, the same "Stopped" on
    /// screen. The brain answers the nack with "Paused", or with nothing when
    /// a touch already paused the task, so the client says it.
    public func userStop() {
        stops += 1
        halt(nack: .escape)
        stopped = true
        overlay?.model.set(state: .paused, text: Self.stoppedLabel)
    }

    static let stoppedLabel = "Stopped"

    /// Cancel pending work, release held input, tell the brain.
    func halt(nack scope: NackScope?) {
        let interruptPlan = scope == .userInput && config.interruptsOnInput && planning && !takeoverPending
        planning = false
        overlay?.model.cancelPreview()  // nothing previewed runs after a stop
        let ids = ([inFlight] + queue.map { Optional($0) }).compactMap { $0?.cmd_id }
        queue.removeAll()
        insertPending = false
        if scope == .escape {
            voice?.flush()
            escapePressed()
            cancelOnDeviceSpeech()
        }
        inFlight = nil
        waitingOn = nil
        busy = false
        // finish() is dropped once the generation changes: a pill parked for
        // the stopped command must not stay in its corner.
        releasePillPark()
        generation = UUID()
        let released = work.sync {
            simulation.releaseAll()
            return executor.releaseAll()
        }
        guard let scope else { return }
        if interruptPlan || !ids.isEmpty || scope == .escape || !released.isEmpty {
            if scope == .userInput { takeoverPending = true }
            send(EventType.inputNack, InputNack(scope: scope, cmdIDs: ids, released: released))
            events.log("nack \(public: scope.rawValue) cmds=\(ids: ids) released=\(released)")
        }
    }

    /// Release held keys and buttons if the process dies with them down.
    func installCrashRelease() {
        ClientSession.current = self
        atexit { ClientSession.current?.executor.releaseAll() }
        for sig in [SIGINT, SIGTERM, SIGHUP] {
            signal(sig) { s in
                ClientSession.current?.executor.releaseAll()
                signal(s, SIG_DFL)
                raise(s)
            }
        }
    }

    nonisolated(unsafe) static weak var current: ClientSession?
}
