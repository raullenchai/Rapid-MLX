import Foundation

/// Client <-> brain wire contract (protocol v1).
public enum EventType {
    // client -> brain
    public static let sessionCreate = "session.create"
    public static let inputTextAppend = "input.text.append"
    public static let inputAudioEnd = "input.audio.end"
    public static let commandResults = "computer.command.results"
    public static let inputNack = "computer.input.nack"
    public static let taskActivate = "task.activate"
    public static let taskDismiss = "task.dismiss"
    public static let taskFinish = "task.finish"
    public static let confirmReply = "confirm.reply"
    /// The answer to `drive.request` (docs/PROTOCOL.md).
    public static let driveReply = "drive.reply"
    public static let clientState = "client.state"
    public static let mediaFrameMeta = "media.frame.meta"
    public static let liveStart = "live.start"
    public static let liveStop = "live.stop"
    public static let axResult = "ax.result"
    public static let axElements = "ax.elements"
    /// The user's local memory as short planner context ("" = none).
    public static let memorySet = "memory.set"
    public static let routinesSet = "routines.set"
    /// Type an answer into the focused field (safety gate and mode apply).
    public static let answerInsert = "answer.insert"
    /// The user cleared, dismissed or paused drawings, or one moved (docs/draw.md).
    public static let drawEvent = "draw.event"
    // brain -> client
    public static let liveState = "live.state"
    public static let liveTranscript = "live.transcript"
    public static let liveActivity = "live.activity"
    public static let axQuery = "ax.query"
    public static let sessionCreated = "session.created"
    public static let labelUpdated = "computer.label.updated"
    public static let commands = "computer.commands"
    public static let safetyStarted = "computer.safety.started"
    public static let safetyFinished = "computer.safety.finished"
    public static let confirmRequest = "confirm.request"
    /// Background: may this one task run in Drive? A timeout is a no.
    public static let driveRequest = "drive.request"
    /// The brain heard a spoken or typed answer: close the card.
    public static let driveAnswered = "drive.answered"
    /// A task's Drive grant started (active true) or ended (active false).
    public static let driveTask = "drive.task"
    public static let inkDraw = "ink.draw"
    public static let say = "say"
    /// The words of a say line still streaming (to clients that send `say.stream`); the `say` that follows replaces them.
    public static let sayPartial = "say.partial"
    public static let taskUpdated = "task.updated"
    public static let clockReport = "clock.report"
    public static let modelCall = "model.call"
    public static let error = "error"
}

/// `{"type", "id", "session", "ts", "data"}`.
public struct Envelope: Codable, Equatable, Sendable {
    public var type: String
    public var id: String
    public var session: String?
    public var ts: Double
    public var data: JSONValue

    public init(type: String, id: String = Envelope.newID(), session: String? = nil, ts: Double, data: JSONValue = [:]) {
        self.type = type
        self.id = id
        self.session = session
        self.ts = ts
        self.data = data
    }

    public static func newID() -> String {
        "evt_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(20).lowercased()
    }

    public func encoded() throws -> String {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return String(decoding: try enc.encode(self), as: UTF8.self)
    }

    public static func decode(_ text: String) throws -> Envelope {
        try JSONDecoder().decode(Envelope.self, from: Data(text.utf8))
    }

    /// Decode `data` into a typed payload.
    public func payload<T: Decodable>(_ type: T.Type) throws -> T { try data.decode(type) }
}

// MARK: - Typed payloads (client -> brain)

public struct DisplayInfo: Codable, Equatable, Sendable {
    public var id: UInt32
    public var width_pt: Double
    public var height_pt: Double
    public var scale: Double
    public var origin: [Double]  // [x, y] in Quartz global points (top-left origin)

    public init(id: UInt32, widthPt: Double, heightPt: Double, scale: Double, originX: Double, originY: Double) {
        self.id = id
        self.width_pt = widthPt
        self.height_pt = heightPt
        self.scale = scale
        self.origin = [originX, originY]
    }
}

public enum InputMode: String, Codable, CaseIterable, Sendable {
    case dryRun = "dry-run"
    case background
    case drive
    /// Explain, point and draw; never act. The executor refuses every acting
    /// command in this mode (Command.isGuideSafe) and posts no OS event.
    case guide
}

public struct SessionCreate: Codable, Equatable, Sendable {
    public var client: String
    public var displays: [DisplayInfo]
    public var modes: [String]
    public var mode: String
    public var input_backend: String
    public var target_app: String?
    /// "screen" (whole display) or "app" (Private mode: only target_app's windows).
    public var capture: String?
    /// false: the user turned confirmations off; the brain asks only before
    /// quitting an app or closing a window or tab.
    public var confirmations: Bool?
    /// Optional features this client implements: "ax.query", "live", "voice.out",
    /// "draw" (shapes, ink and the answer card), "draw.visible" (drawings are in the frames).
    public var capabilities: [String]?
    /// Always "macos". Without it a brain takes its own OS, so a brain on a
    /// Windows PC would plan Windows shortcuts and check Windows key combos
    /// for this Mac (Cmd+Delete would not ask).
    public var platform: String?

    public init(client: String = Freefall.clientName, displays: [DisplayInfo], mode: InputMode, inputBackend: String, targetApp: String? = nil,
                capture: CaptureMode = .defaultMode, confirmations: Bool = true,
                capabilities: [String]? = Freefall.capabilities) {
        self.client = client
        self.displays = displays
        self.modes = mode == .dryRun ? ["dry-run"] : ["dry-run", mode.rawValue]
        self.mode = mode.rawValue
        self.input_backend = inputBackend
        self.target_app = targetApp
        self.capture = capture.rawValue
        self.confirmations = confirmations ? nil : false
        self.capabilities = capabilities
        self.platform = "macos"
    }
}

// MARK: - Live mode (README: Live mode)

/// Live backends the app may start. Untested ones (the Qwen Omni stub) and
/// the offline fake stay reachable from `freefall-client` for development only.
public enum LiveProviders {
    public static let appDefault = "gemini-live:gemini-live-1"
    public static let appVendors: Set<String> = ["gemini-live", "gemini", "gemini-duplex", "openai-realtime", "realtime", "openai"]

    /// `spec` when the app may use it, else the default.
    public static func forApp(_ spec: String?) -> String {
        guard let s = spec, let vendor = s.split(separator: ":").first.map(String.init),
              appVendors.contains(vendor.lowercased()) else { return appDefault }
        return s
    }
}

/// A speech model the brain can run on this Mac (src/freefall/audio/local_speech.py).
public struct LocalSpeechModel: Equatable, Sendable, Identifiable {
    public let id: String  // the brain's --stt spec
    public let name: String
    public let size: String
    public let note: String

    public static let all: [LocalSpeechModel] = [
        .init(id: "parakeet:v3", name: "Parakeet v3", size: "670 MB",
              note: "Recommended. Accurate and quick, 25 European languages."),
        .init(id: "canary:180m-flash", name: "Canary 180M Flash", size: "580 MB",
              note: "Fastest, but misses more words. English, French, German or Spanish. Uses your Mac's language by default."),
        .init(id: "whisper:small", name: "Whisper Small", size: "250 MB",
              note: "Smallest, 99 languages. About 2 s a sentence on an Intel Mac; weak on single words."),
        .init(id: "whisper:turbo", name: "Whisper Turbo", size: "1.1 GB",
              note: "Accurate, 99 languages. Slow without a recent Mac: about 10 s a sentence on Intel. Uses up to 4 GB of memory."),
    ]

    /// The saved choice, or nil (cloud) when it names no model here.
    public static func named(_ id: String?) -> LocalSpeechModel? { all.first { $0.id == id } }

    /// `speech-model status` lines: "<spec> ready" or "<spec> missing".
    public static func status(line: String) -> (id: String, state: SpeechModelState)? {
        let parts = line.split(separator: " ").map(String.init)
        guard parts.count == 2, named(parts[0]) != nil, let s = SpeechModelState(line: parts[1]) else { return nil }
        return (parts[0], s)
    }
}

/// One line of `freefall speech-model install` output.
public enum SpeechModelState: Equatable, Sendable {
    case checking, unavailable, missing, ready
    case downloading(Double)
    case failed(String)

    public init?(line: String) {
        let parts = line.split(separator: " ", maxSplits: 1).map(String.init)
        switch parts.first {
        case "unavailable": self = .unavailable
        case "missing": self = .missing
        case "ready": self = .ready
        case "progress":
            guard parts.count == 2, let p = Double(parts[1]) else { return nil }
            self = .downloading(min(1, max(0, p)))
        case "error": self = .failed(parts.count == 2 ? parts[1] : "The speech model could not be installed.")
        default: return nil
        }
    }

    /// Why `freefall speech-model remove` failed, or nil when it removed the
    /// model (exit status 0). The tool prints `error <reason>` and exits 1
    /// when files stay behind; without such a line the reason is a general one.
    public static func removalError(succeeded: Bool, output: [String]) -> String? {
        if succeeded { return nil }
        for line in output.reversed() where line.hasPrefix("error ") {
            if case .failed(let why)? = SpeechModelState(line: line), !why.isEmpty { return why }
        }
        return "The speech model could not be removed."
    }
}

public struct LiveStart: Codable, Equatable, Sendable {
    public var provider: String?
    /// Play the live model's voice. Spoken replies are opt-in: the brain sends
    /// no voice unless this is true.
    public var speak: Bool?
    public init(provider: String? = nil, speak: Bool? = nil) {
        self.provider = provider
        self.speak = speak
    }
}

public struct LiveState: Codable, Equatable, Sendable {
    public var on: Bool
    public var provider: String?
    public var fps: Double?
    public var error: String?
}

public struct LiveTranscript: Codable, Equatable, Sendable {
    public var role: String  // user | agent
    public var text: String
    public var final: Bool?
}

public struct LiveActivity: Codable, Equatable, Sendable {
    public var who: String  // user | agent
    public var active: Bool
    public var interrupted: Bool?
}

public struct AXQuery: Codable, Equatable, Sendable {
    public var query_id: String
    public var app: String?
    /// True: answer with window rects only, no element walk.
    public var windows_only: Bool?
    /// `ax.hit`: a hit test at [x, y], pixels of frame `frame_seq`, in the
    /// app commands go to; the answer's `hit`, no elements.
    public var point: [Int]?
    public var frame_seq: UInt32?
    /// `ax.focus`: read the keyboard focus of the app keys go to after
    /// command `after_cmd` finished; the answer's `focus`, no elements.
    public var focus: Bool?
    public var after_cmd: String?
    /// Search the app's full accessibility tree past the 150-row table cap for
    /// visible controls matching `name`; answered with numbered `elements` and
    /// their registered `table` id.
    public var name: String?
}

/// The answer to an `ax.query` with `focus` (capability `ax.focus`): the
/// focused element of the app keys go to, read after `after_cmd` finished.
/// Never a value; a password field is role AXSecureTextField, `secure` true.
public struct AXFocusRead: Codable, Equatable, Sendable {
    public var role: String
    public var title: String
    public var context: String?
    public var after_cmd: String
    public var bundle: String?
    public var keys_bundle: String?
    public var secure: Bool?
    public var standard_no_default: Bool?
    public init(role: String, title: String, context: String? = nil, after_cmd: String, bundle: String? = nil,
                keys_bundle: String? = nil, secure: Bool? = nil, standard_no_default: Bool? = nil) {
        self.role = role
        self.title = title
        self.context = context
        self.after_cmd = after_cmd
        self.bundle = bundle
        self.keys_bundle = keys_bundle
        self.secure = secure
        self.standard_no_default = standard_no_default
    }
}

/// One actionable element, frame in screenshot pixels of the latest frame.
public struct AXElementInfo: Codable, Equatable, Sendable {
    public var role: String
    public var title: String?
    public var label: String?
    public var placeholder: String?
    public var id: String?
    public var value: String?
    public var x: Int
    public var y: Int
    public var w: Int
    public var h: Int
    /// Element-table id (`ax.elements` only).
    public var n: Int?
    /// false when the element is disabled (`ax.elements` only; omitted when enabled).
    public var enabled: Bool?
    /// AX help text (tooltip): the name of many icon buttons.
    public var help: String?
    /// For an element with no name: its nearest named ancestor (not a window).
    public var ancestor: String?
    /// The title and text of the sheet, dialog or alert it sits in.
    public var dialog: String?
    /// The open menu, popover, sheet or dialog it sits in (`ElementContext.layer`), on top of the app.
    public var layer: String?
    /// true for a suggestion of a field's list in an open layer (a page
    /// combo box's "Where from?" list): static text that takes AXPress, right
    /// under a list. Omitted otherwise.
    public var suggestion: Bool?
    /// Focused browser bar or a hit on its canvas. No query or fragment.
    public var page_url: String?
    public var page_title: String?
    public var page_rect: [Int]?
    /// Only on the focused editor. A missing dirty flag means unknown.
    public var editor_file: String?
    public var editor_dirty: Bool?
    /// Finder preference read for its focused window. Absent when unknown.
    public var finder_shows_hidden: Bool?
    public init(role: String, title: String? = nil, label: String? = nil, placeholder: String? = nil, id: String? = nil, value: String? = nil,
                x: Int, y: Int, w: Int, h: Int, n: Int? = nil, enabled: Bool? = nil,
                help: String? = nil, ancestor: String? = nil, dialog: String? = nil, layer: String? = nil,
                suggestion: Bool? = nil) {
        self.n = n
        self.layer = layer
        self.suggestion = suggestion
        self.enabled = enabled
        self.help = help
        self.ancestor = ancestor
        self.dialog = dialog
        self.role = role
        self.title = title
        self.label = label
        self.placeholder = placeholder
        self.id = id
        self.value = value
        self.x = x
        self.y = y
        self.w = w
        self.h = h
    }
}

public struct AXResult: Codable, Equatable, Sendable {
    public var query_id: String
    public var app: String?
    public var elements: [AXElementInfo]
    /// The app's window rectangles [x, y, w, h] in frame pixels.
    public var windows: [[Int]]?
    /// [width, height] of the frame these pixel coordinates belong to.
    public var frame: [Int]?
    /// Rectangles [x, y, w, h] in frame pixels of every window that can put
    /// something in front of the app: its windows on every layer, alerts and
    /// system prompts; not the menu bar, the clock, the Dock or notifications.
    public var covers: [[Int]]?
    /// The answer to a query with `point`: what the hit test found there,
    /// as a table row lists it; nil when another app's window is in front.
    public var hit: AXElementInfo?
    /// The answer to a query with `focus`; nil when the client had not
    /// finished `after_cmd`, could not read focus or two reads disagreed.
    public var focus: AXFocusRead?
    /// The answer to a query with `name`: the element table id registered for
    /// the returned `elements` so `press #N` can act on them.
    public var table: String?
    public init(queryID: String, app: String?, elements: [AXElementInfo], windows: [[Int]]? = nil, frame: [Int]? = nil,
                covers: [[Int]]? = nil, hit: AXElementInfo? = nil, focus: AXFocusRead? = nil, table: String? = nil) {
        self.focus = focus
        self.table = table
        query_id = queryID
        self.app = app
        self.elements = elements
        self.windows = windows
        self.frame = frame
        self.covers = covers
        self.hit = hit
    }
}

/// `ax.elements`: the target app's numbered element table, pushed after the
/// frame it was read for. `unchanged: true` (no `elements`) says table
/// `table` still holds for frame `frame_seq`. `app`: the display name of the
/// app the table lists, sent when the whole screen is shared.
public struct AXElements: Codable, Equatable, Sendable {
    public var table: String
    public var frame_seq: UInt32
    public var frame: [Int]  // [w, h] of the frame the rects are in
    public var app: String?
    /// Whole-screen tables: the `n` of the task target app's elements under
    /// another app's window. Covered elements of other apps are not sent.
    public var covered: [Int]?
    public var elements: [AXElementInfo]?
    public var truncated: Bool?
    public var unchanged: Bool?
    /// When the read behind these elements finished (session clock, as a
    /// frame's `captured`). The read runs after its frame is sent, so the
    /// app can have moved on: the brain pairs the table with a frame
    /// captured at or after this time. Sent with elements only.
    public var read_t: Double?
    /// Top-level menu bar titles of the listed app (e.g. File, Edit, View,
    /// Format, Window, Help). Sent with elements; an unchanged table keeps them.
    public var menu_bar: [String]?
    public init(
        table: String, frameSeq: UInt32, frame: [Int], elements: [AXElementInfo]?, truncated: Bool? = nil,
        unchanged: Bool? = nil, app: String? = nil, covered: [Int]? = nil, readT: Double? = nil,
        menuBar: [String]? = nil
    ) {
        self.table = table
        frame_seq = frameSeq
        self.frame = frame
        self.app = app
        self.covered = covered
        self.elements = elements
        self.truncated = truncated
        self.unchanged = unchanged
        read_t = readT
        menu_bar = menuBar
    }
}

public struct CommandResult: Codable, Equatable, Sendable {
    public var cmd_id: String
    public var ok: Bool
    public var at: Double
    public var error: String?
    public var observed: JSONValue?

    public init(cmdID: String, ok: Bool, at: Double, error: String? = nil, observed: JSONValue? = nil) {
        self.cmd_id = cmdID
        self.ok = ok
        self.at = at
        self.error = error
        self.observed = observed
    }
}

public struct CommandResults: Codable, Equatable, Sendable {
    public var results: [CommandResult]
    public init(results: [CommandResult]) { self.results = results }
}

public enum NackScope: String, Codable, Sendable {
    case userInput = "user-input"
    case escape
    case permission
}

public struct InputNack: Codable, Equatable, Sendable {
    public var scope: NackScope
    public var cmd_ids: [String]
    public var released: [String]
    public init(scope: NackScope, cmdIDs: [String], released: [String]) {
        self.scope = scope
        self.cmd_ids = cmdIDs
        self.released = released
    }
}

/// A typed request. `replay: true` (History's "Replay in Dry-run") starts it
/// as a model task (origin "model"): a replayed title may be model text, so
/// it never becomes a remembered task or preference. Absent = typed by the user.
public struct InputTextAppend: Codable, Equatable, Sendable {
    public var text: String
    public var replay: Bool?
    public var routine_only: Bool? = nil
    /// The app's on-device transcript of a push to talk the brain could not
    /// transcribe: handled as speech (docs/PROTOCOL.md).
    public var spoken: Bool? = nil
    public init(text: String, replay: Bool? = nil, spoken: Bool? = nil) {
        self.text = text
        self.replay = replay
        self.spoken = spoken
    }
}

/// The user (or the client) changed the model's drawings: cleared, dismissed,
/// moved with a window, paused or resumed. One feedback line for the planner.
public struct DrawEvent: Codable, Equatable, Sendable {
    public enum Kind: String, Codable, Sendable { case cleared, dismissed, moved, paused, resumed }
    public var kind: String
    public var ids: [String]?
    public var by: String?
    public init(kind: Kind, ids: [String] = [], byUser: Bool = true) {
        self.kind = kind.rawValue
        self.ids = ids.isEmpty ? nil : Array(ids.prefix(32))
        self.by = byUser ? "user" : "client"
    }
}

public struct ConfirmReply: Codable, Equatable, Sendable {
    public var confirm_id: String
    public var approved: Bool
    public init(confirmID: String, approved: Bool) {
        self.confirm_id = confirmID
        self.approved = approved
    }
}

public struct DriveReply: Codable, Equatable, Sendable {
    public var request_id: String
    public var approved: Bool
    public init(requestID: String, approved: Bool) {
        self.request_id = requestID
        self.approved = approved
    }
}

public struct ClientState: Codable, Equatable, Sendable {
    public struct Point: Codable, Equatable, Sendable {
        public var x: Double
        public var y: Double
        public init(x: Double, y: Double) { self.x = x; self.y = y }
    }
    /// The element with keyboard focus in the target app (the frontmost app
    /// without a target): what Space or Return would press. `context` is the
    /// title and text of the dialog around it. Never a field's value.
    public struct Focus: Codable, Equatable, Sendable {
        public var role: String
        public var title: String
        public var context: String?
        /// cmd_id of the last command the client had run when it read this focus.
        public var after_cmd: String?
        /// The bundle id of the app this focus was read in (capability
        /// `focus.bundle`): a read from the app in front before a switch never
        /// counts for the app in front now.
        public var bundle: String?
        /// The focused element is the app's own chrome, not page content: the
        /// walk up its parents reached the window without meeting an
        /// AXWebArea (a page cannot put a field outside its web area). nil
        /// when the walk could not tell (too deep, or it stopped early).
        public var chrome: Bool? = nil
    }
    public var held: [String]
    public var frontmost_app: String?
    /// The bundle id of the app `frontmost_app` names, under the same rule.
    public var frontmost_bundle: String? = nil
    /// The bundle id of the app a key line would go to now (capability
    /// `focus.bundle`): in Background mode the app last acted on, which may
    /// be behind. The brain counts `ax_focus` only when its `bundle` is this.
    public var keys_bundle: String? = nil
    public var pointer: Point
    public var ax_focus: Focus?
    /// While the app holds every frame (a password field it cannot hide,
    /// or no Accessibility access): the reason, and since when (session clock).
    public var frames_held: String? = nil
    public var frames_held_since: Double? = nil
    /// True while frames go out from a page that shows its content to no
    /// Accessibility reader (a lifted Mail hold): the planner works from the
    /// pixels. Absent otherwise.
    public var page_unreadable: Bool? = nil
    public init(held: [String], frontmostApp: String?, pointerX: Double, pointerY: Double, axFocus: (role: String, title: String)? = nil,
                focusContext: String? = nil, focusAfterCmd: String? = nil, focusBundle: String? = nil,
                focusChrome: Bool? = nil) {
        self.held = held
        self.frontmost_app = frontmostApp
        self.pointer = Point(x: pointerX, y: pointerY)
        let context = focusContext.flatMap { $0.trimmingCharacters(in: .whitespaces).isEmpty ? nil : $0 }
        self.ax_focus = axFocus.map {
            Focus(role: $0.role, title: $0.title, context: context, after_cmd: focusAfterCmd, bundle: focusBundle,
                  chrome: focusChrome)
        }
    }
}

public struct FrameMeta: Codable, Equatable, Sendable {
    public var seq: UInt32
    public var width: Int
    public var height: Int
    public var display: UInt32
    public var scale: Double
    public var changed_rect: [Int]?  // [x, y, w, h] in frame pixels; [] = unchanged (heartbeat)
    /// Screen area the frame shows, `[x, y, w, h]` in global points, when it is
    /// a crop (the target app's windows) rather than the whole display.
    public var region: [Double]?
    /// Target-app capture: the number of the app's windows in the frame. A
    /// change (a dialog or sheet opened) always matters, however small.
    public var windows: Int?
    /// When the pixels were captured (session clock, never after the frame's
    /// ts). The brain counts a frame captured after a command's `at` as
    /// showing it, even when the frame arrives before the acknowledgement.
    public var captured: Double?
    public init(seq: UInt32, width: Int, height: Int, display: UInt32, scale: Double, changedRect: [Int]?, region: [Double]? = nil,
                windows: Int? = nil, captured: Double? = nil) {
        self.seq = seq
        self.width = width
        self.height = height
        self.display = display
        self.scale = scale
        self.changed_rect = changedRect
        self.region = region
        self.windows = windows
        self.captured = captured
    }
}

// MARK: - Typed payloads (brain -> client)

public struct SessionCreated: Codable, Equatable, Sendable {
    public var routines: Bool? = nil
    public var session: String
    public var brain: String?
    public var provider: String?
    public var decider: String?
    /// The brain's speech-to-text spec. Absent from older brains.
    public var stt: String? = nil
    /// The brain's speech-to-text runs on this Mac (whisper-local). Absent from older brains.
    public var voice_local: Bool?
    /// Outside Live, no frame or app text leaves this Mac (egress.py
    /// screen_stays_local). Absent from older brains.
    public var screen_local: Bool? = nil
    /// The brain's half of the owner proof (BrainLaunch.ownerProof), only
    /// to the app that started it. Absent from any other brain.
    public var owner_proof: String? = nil
    /// The brain may send drive.request (the client sent capability drive.ask).
    public var drive_ask: Bool? = nil
    /// The brain follows observed.retargeted (capability target.switch).
    public var target_switch: Bool? = nil
}

public enum AgentLabel: String, Codable, CaseIterable, Sendable {
    case listening = "Listening"
    case thinking = "Thinking"
    case working = "Working"
    case paused = "Paused"
    case waiting = "Waiting for you"
    case idle = "Idle"
}

public struct LabelUpdated: Codable, Equatable, Sendable {
    public var label: String
    public var detail: String?
    public init(label: String, detail: String? = nil) {
        self.label = label
        self.detail = detail
    }
    public var known: AgentLabel { AgentLabel(rawValue: label) ?? .working }
}

public struct WireCommand: Codable, Equatable, Sendable {
    public struct Target: Codable, Equatable, Sendable {
        public var x: Double
        public var y: Double
        public var display: UInt32?
    }
    /// Element commands: the table the id was taken from.
    public struct ElementRef: Codable, Equatable, Sendable {
        public var table: String
        public var n: Int
        public init(table: String, n: Int) {
            self.table = table
            self.n = n
        }
    }
    /// `copy X Y W H`: the picture the brain cut from the frame, as a base64 PNG.
    public struct Picture: Codable, Equatable, Sendable {
        public var png: String
        public var width: Int?
        public var height: Int?
        public init(png: String, width: Int? = nil, height: Int? = nil) {
            self.png = png
            self.width = width
            self.height = height
        }
    }
    public var cmd_id: String
    public var line: String
    /// The focused element the gate judged this line on (a focus read on
    /// demand): right before the keys the client reads focus again and
    /// refuses with `stale_target` when it is another element.
    public struct ExpectFocus: Codable, Equatable, Sendable {
        public var role: String
        public var title: String
        /// The frame seq of the element table the gate judged this line on,
        /// when the brain fetched it after the focus read (the read's sheet,
        /// dialog or window was not in the line's own table). Only then does
        /// the client check focus from the read on; without it, or when that
        /// frame is older than the read, from the line's frame as before.
        public var table_seq: UInt32?
        public init(role: String, title: String, table_seq: UInt32? = nil) {
            self.role = role
            self.title = title
            self.table_seq = table_seq
        }
    }
    public var expect_focus: ExpectFocus?
    public var target: Target?
    public var mode: String?
    public var image: Picture?
    /// Newest frame seq the model had seen when it wrote this line.
    public var frame_seq: UInt32?
    public var element: ElementRef?
    /// The line took the brain's fast safety path: act through AX only, and
    /// refuse with `ax_focus_failed` rather than click or type at the
    /// element's centre when AX focus fails.
    public var ax_only: Bool?
    /// The user said yes to this line. The client types into a password
    /// field only with it (`secure_field` otherwise).
    public var confirmed: Bool?
    public var local_menu: Bool? = nil
    /// The task whose Drive grant this line runs under (mode drive in Background).
    public var task_id: String? = nil
    /// Background `open` of an app or folder only: bring it forward. The
    /// brain sets it on the one line of an open-only task (docs/PROTOCOL.md).
    public var activate: Bool?
    /// `press #N` only: the task asks to complete or uncomplete a to-do, so
    /// a press on a reminder's row may change its done state. Without it the
    /// client selects such a row instead (docs/PROTOCOL.md).
    public var toggle: Bool? = nil
    public init(cmdID: String, line: String, frameSeq: UInt32? = nil, mode: String? = nil, element: ElementRef? = nil,
                axOnly: Bool? = nil, confirmed: Bool? = nil, activate: Bool? = nil) {
        self.cmd_id = cmdID
        self.line = line
        self.frame_seq = frameSeq
        self.mode = mode
        self.element = element
        self.ax_only = axOnly
        self.confirmed = confirmed
        self.activate = activate
    }
}

public struct CommandsEvent: Codable, Equatable, Sendable {
    public var cmds: [WireCommand]
    public var turn: String?
    public var frame_seq: UInt32?
    public init(cmds: [WireCommand], turn: String? = nil, frameSeq: UInt32? = nil) {
        self.cmds = cmds
        self.turn = turn
        self.frame_seq = frameSeq
    }
}

public struct SafetyEvent: Codable, Equatable, Sendable {
    public var cmd_id: String
    public var risk: Double?
    public var outcome: String?
    public var reason: String?
    /// `computer.safety.started` for a line that acts at a point: where, in
    /// pixels of frame `frame_seq`. Feedback only (the overlay flies there).
    public var target: WireCommand.Target?
    public var frame_seq: UInt32?
    /// A second `computer.safety.finished` for a line that showed a target
    /// but was not sent after all (stale target, repeat guard, declined).
    public var withdrawn: Bool?
}

public struct ConfirmRequest: Codable, Equatable, Sendable {
    public var confirm_id: String
    public var cmd_id: String?
    public var summary: String
    public var countdown_s: Double
    public init(confirmID: String, cmdID: String?, summary: String, countdown: Double) {
        self.confirm_id = confirmID
        self.cmd_id = cmdID
        self.summary = summary
        self.countdown_s = countdown
    }
}

/// Background asks once per task whether the task may run in Drive. A
/// permission, not a confirmation: risky lines still get confirm.request.
public struct DriveRequest: Codable, Equatable, Sendable {
    public var request_id: String
    public var task_id: String
    /// keys or pointer today, more may come; show `summary`, not this.
    public var reason: String
    public var summary: String
    public var countdown_s: Double
    public init(requestID: String, taskID: String, reason: String, summary: String, countdown: Double) {
        self.request_id = requestID
        self.task_id = taskID
        self.reason = reason
        self.summary = summary
        self.countdown_s = countdown
    }
}

public struct DriveAnswered: Codable, Equatable, Sendable {
    public var request_id: String
    public var approved: Bool
    /// voice | text
    public var by: String
    public init(requestID: String, approved: Bool, by: String) {
        self.request_id = requestID
        self.approved = approved
        self.by = by
    }
}

public struct DriveTask: Codable, Equatable, Sendable {
    public var task_id: String
    public var request_id: String
    public var active: Bool
    public init(taskID: String, requestID: String, active: Bool) {
        self.task_id = taskID
        self.request_id = requestID
        self.active = active
    }
}

public struct InkDraw: Codable, Equatable, Sendable {
    public var shape: String  // circle | rect | arrow | line | text | clear
    public var params: JSONValue
    public var color: String?
    public var ttl_ms: Int?
    public init(shape: String, params: JSONValue, color: String? = nil, ttlMs: Int? = nil) {
        self.shape = shape
        self.params = params
        self.color = color
        self.ttl_ms = ttlMs
    }
}

public struct SayEvent: Codable, Equatable, Sendable { public var text: String }

/// `say.partial`: the words so far of a say line the model is still writing,
/// or `withdrawn: true` when that line will not run.
public struct SayPartial: Codable, Equatable, Sendable {
    public var text: String
    public var withdrawn: Bool?
}

public struct RoutineStep: Codable, Equatable, Sendable {
    public var action: String
    public var role: String?
    public var label: String?
    public var word: Int?
}

public struct RoutinePlan: Codable, Equatable, Sendable {
    public var request: String
    public var target: String
    public var steps: [RoutineStep]
}

public struct NamedRoutine: Codable, Equatable, Sendable {
    public var name: String
    public var plan: RoutinePlan

    public init(name: String, plan: RoutinePlan) {
        self.name = name
        self.plan = plan
    }
}

public struct TaskUpdated: Codable, Equatable, Sendable {
    public var routine: RoutinePlan? = nil
    public var task_id: String
    public var state: String
    public var title: String
    public var notes: [String]?
    /// "user" when the user started it (typed, spoken, re-activated); "model"
    /// for a task the model added. Memory keeps only "user" tasks.
    public var origin: String?
    public init(taskID: String, state: String, title: String, notes: [String]? = nil, origin: String? = nil) {
        self.task_id = taskID
        self.state = state
        self.title = title
        self.notes = notes
        self.origin = origin
    }

    public var startedByUser: Bool { origin == "user" }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        // Task ids may arrive as numbers (the Python task store uses ints).
        if let s = try? c.decode(String.self, forKey: .task_id) {
            task_id = s
        } else {
            task_id = String(try c.decode(Int.self, forKey: .task_id))
        }
        state = try c.decode(String.self, forKey: .state)
        title = (try? c.decode(String.self, forKey: .title)) ?? ""
        if let list = try? c.decode([String].self, forKey: .notes) {
            notes = list
        } else if let one = try? c.decode(String.self, forKey: .notes) {
            notes = [one]
        } else {
            notes = nil
        }
        origin = try? c.decode(String.self, forKey: .origin)
        routine = try? c.decode(RoutinePlan.self, forKey: .routine)
    }
}

public struct ClockReport: Codable, Equatable, Sendable {
    public var cmd_id: String
    public var obs: Double?
    public var net: Double?
    public var inf: Double?
    public var line: Double?
    public var disp: Double?
    public var app: Double?
    public var fb: Double?
}

/// `model.call`: one model request is over, for the activity log (only with
/// the `activity.log` capability). Counts and names only. `usd` nil: the
/// price is unknown, never guessed; `billing` says why.
public struct ModelCall: Codable, Equatable, Sendable {
    public var task_id: String?
    public var source: String
    public var provider: String
    public var model: String
    public var turn: Int?
    public var images: Int
    public var input_tokens: Int?
    public var output_tokens: Int?
    public var usd: Double?
    public var billing: String
    public var cmd_ids: [String]
}

public struct ErrorEvent: Codable, Equatable, Sendable {
    public var code: String
    public var message: String
    /// Push to talk only: the brain could not transcribe the recording, so the
    /// app may transcribe its own copy on device (docs/PROTOCOL.md).
    public var speech_fallback: Bool?

    public init(code: String, message: String, speech_fallback: Bool? = nil) {
        self.code = code
        self.message = message
        self.speech_fallback = speech_fallback
    }
}

public enum Freefall {
    public static let version = "0.6.0"
    public static let clientName = "Freefall.app/0.6"
    /// Value put in kCGEventSourceUserData on every event Freefall posts, so the
    /// listen-only tap can tell agent input from user input. Same as the Python core.
    public static let eventTag: Int64 = 0x05C7_D1FE
    public static let defaultBrainURL = "ws://127.0.0.1:8765/v1/session"
    /// Freefall speaks back: spoken replies and Live's voice. Off in v0.6.0:
    /// answers are written on screen only. With it off the client never
    /// claims voice.out, never asks Live for its voice, and makes no speaker
    /// (no SystemSpeech, OpenAISpeech or VoicePlayer).
    public static let voiceOutput = false
    /// `focus.bundle`: every `ax_focus` names the app it was read in.
    /// `ax.hit`: an `ax.query` with a point gets a hit test there.
    /// `ax.focus`: an `ax.query` with `focus` gets the focus read after its `after_cmd`.
    /// `ax.ocr`: an `ax.query` with `name` falls back to local on-device Vision OCR when AX finds 0 matches.
    public static let capabilities = ["ax.query", "ax.elements", "ax.hit", "live", "focus.bundle", "ax.focus", "ax.ocr"] + (voiceOutput ? ["voice.out"] : [])
    /// Instant commands that need no model or key (src/freefall/instant.py).
    public static let instantExamples = ["scroll down", "next tab", "zoom in", "open Safari", "again"]
}
