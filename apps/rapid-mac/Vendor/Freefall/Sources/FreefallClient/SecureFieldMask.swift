import AppKit
import ApplicationServices
import Carbon
import Foundation
import FreefallCore

/// Password fields to black out of frames before they are encoded: their
/// bounds only, never their values.
///
/// - **The focused field fails closed.** Every frame asks Accessibility for
///   the focused element: of the focused application on the whole screen (so
///   a password prompt in another process's panel counts), of the shared app
///   in Private mode. The application element gets the short messaging
///   timeout before it is asked. When that element is a password field the
///   frame is masked there.
///   When it cannot tell (an AX error other than "no value", a timeout, an
///   unreadable role, bounds that are missing, empty or not finite) or
///   Accessibility is off, the frame is held: not sent at all.
/// - **Other password fields are best effort.** A scan of the front app's
///   (or the shared app's) windows, bounded by node count, a per-element
///   messaging timeout and a deadline, refreshes asynchronously at most
///   every `ttl` seconds; frames use the last scan of the same app.
///
/// Limits: apps that do not report their fields to Accessibility, custom
/// controls, a field past the scan's budget or moved since the last scan.
/// Electron apps and Chromium browsers are asked to expose their tree
/// (AXManualAccessibility) while capture runs, and set back afterwards.
/// When a browser reports the page (AXWebArea) as the focused element, the
/// page is asked for its own focused element, then for the element at the
/// caret (the start of its selected text marker range). Web pages fail
/// closed: the frame is held when the page shows no content to
/// Accessibility (its app is then asked for AXManualAccessibility, whatever
/// it is), when any read on the way fails, and when neither answers, until a
/// check of that page alone (`checkPage`, in the background, cached clean
/// for `pageTTL`) finds no password field in it.
///
/// Drive (the whole screen) only: when that check finds password fields, it
/// keeps every one's frame with the page's geometry (its window, its own
/// frame, its scroll bars). The frame is then sent with those fields, the
/// previous check's and the scan's blacked out, padded by `fieldPad`, while
/// the geometry read again at capture is the same as the check's. A field
/// without a valid frame, any failed read, or geometry that moved since the
/// check holds the frame. Private mode still holds on any password field.
public final class SecureFieldMask: @unchecked Sendable {
    public static let shared = SecureFieldMask()

    /// What to do with one frame.
    public enum Verdict: Equatable, Sendable {
        case mask([CGRect])  // black these out (Quartz global points), then send
        case hold(Hold)  // send nothing
    }

    public enum Hold: String, Equatable, Sendable {
        case focusedUnknown = "frame held: the focused element may be a password field and could not be checked"
        case noBounds = "frame held: focused password field has no bounds"
        case noAccess = "frame held: Accessibility is unavailable to the password-field check"
        case webFieldUnknown = "frame held: the focused field in a web page could not be checked"
        case webPageTooLarge = "frame held: the web page is too large to check for password fields"
        case webPageHidden = "frame held: the web page shows no content to Accessibility"
        case webPageMoved = "frame held: the web page moved since it was checked for password fields"

        /// What the overlay says: "a password field" only when one is focused.
        public var overlayText: String {
            switch self {
            case .noAccess: return "Cannot verify password masking"
            case .noBounds: return "Screen paused: a password field is focused"
            case .focusedUnknown: return "Freefall can't check the focused field for a password. Click into the app to continue."
            case .webFieldUnknown: return "Freefall can't check this page for password fields. Click into the page to continue."
            case .webPageTooLarge: return "This page is too large to check for password fields. Click into a field to continue."
            case .webPageHidden: return "Freefall can't see this page's content, so it can't check it for password fields."
            case .webPageMoved: return "Freefall is checking this page for password fields again after it moved."
            }
        }
    }

    /// Where the frame comes from.
    public enum Scope: Equatable, Sendable {
        case screen(front: pid_t?)  // the whole display; `front` is the app the scan covers
        case app(pid_t)  // Private mode: the shared app only
    }

    var trusted: () -> Bool = { AXPermission.trusted }
    var focused: (Scope) -> FocusedField = { SecureFieldMask.probeFocused($0) }
    var scan: (pid_t) -> Scan = { SecureFieldMask.scanSecure(pid: $0) }
    /// A check of one web page (by `identity`) for password fields.
    var checkPage: (Int) -> PageCheck = { SecureFieldMask.checkRememberedPage($0) }
    /// The geometry of one checked page (by `identity`) now, read at capture;
    /// nil when any read fails or times out.
    var pageGeometry: (Int) -> PageGeometry? = { SecureFieldMask.rememberedGeometry($0) }
    /// Points added on every side of each web password field blacked out
    /// (focus rings, borders, rounding), before the capture's own pixel pad.
    static let fieldPad: CGFloat = 4
    /// Local log lines (the client log, never the brain).
    public var onLog: ((LogLine) -> Void)?
    private var cappedLogged = Set<pid_t>()
    var now: () -> Double = { ProcessInfo.processInfo.systemUptime }
    /// Uptime nanoseconds (DispatchTime's), the clock of a frame's `pixelsAt`.
    var uptime: () -> UInt64 = { DispatchTime.now().uptimeNanoseconds }
    var background: (@escaping () -> Void) -> Void = { DispatchQueue.global(qos: .utility).async(execute: $0) }
    let ttl = 0.5
    /// A page check counts for `pageTTL` seconds and is redone after
    /// `pageRefresh`, so a clean page keeps flowing while it is checked again.
    let pageTTL = 1.0
    let pageRefresh = 0.5

    private let lock = NSLock()
    /// The last scan: its app, when, and the password fields found.
    private var last: (pid: pid_t, at: Double, rects: [CGRect])?
    private var scanning = false
    /// Each page's last check, when it was done (uptime nanoseconds: its
    /// geometry was read before then), and the fields of the check before it.
    private var pageChecks: [Int: (at: Double, result: PageCheck, done: UInt64, prior: [CGRect])] = [:]
    private var pageChecking = Set<Int>()
    private var trust: (at: Double, ok: Bool)?

    /// `pixelsAt`: when this frame's pixels were on screen (uptime
    /// nanoseconds), or the latest time they cannot be older than. A page
    /// with password fields passes only for pixels taken after its check.
    public func verdict(_ scope: Scope, pixelsAt: UInt64? = nil) -> Verdict {
        guard isTrusted() else { return .hold(.noAccess) }
        var out: [CGRect]
        var webPage: Int?
        switch focused(scope) {
        case .none: out = []
        case .webArea(let page):
            out = []
            webPage = page
        case .secure(let f): out = [f]
        case .noBounds: return .hold(.noBounds)
        case .unknown: return .hold(.focusedUnknown)
        case .hiddenPage: return .hold(.webPageHidden)
        case .noAccess: return .hold(.noAccess)
        }
        let pid: pid_t?
        let wholeScreen: Bool
        switch scope {
        case .screen(let front): (pid, wholeScreen) = (front, true)
        case .app(let p): (pid, wholeScreen) = (p, false)
        }
        // A page that would not say where its focus is: only once a check of
        // that page alone found no password field in it, or (Drive) found
        // every one with a frame and the page has not moved since.
        var pageHold: Hold?
        if let webPage {
            switch self.pageVerdict(webPage, wholeScreen: wholeScreen, pixelsAt: pixelsAt) {
            case .pass(let fields): out += fields
            case .hold(let why): pageHold = why
            }
        }
        guard let pid else { return pageHold.map { .hold($0) } ?? .mask(out) }
        let known = knownFields(pid: pid)
        if let pageHold { return .hold(pageHold) }
        out += known
        return .mask(out)
    }

    /// The password fields the last scan of `pid`'s windows found (none when
    /// the last scan was of another app), starting a new scan when one is
    /// due. Every sent frame uses it; a held frame sent anyway too.
    public func knownFields(pid: pid_t) -> [CGRect] {
        lock.lock()
        let known = last?.pid == pid ? last?.rects ?? [] : []
        let due = !scanning && (last?.pid != pid || now() - (last?.at ?? 0) >= ttl)
        if due { scanning = true }
        lock.unlock()
        if due {
            let refresh: @Sendable () -> Void = { [self] in
                let found = scan(pid)
                lock.lock()
                last = (pid, now(), found.rects)
                scanning = false
                let first = found.capped && cappedLogged.insert(pid).inserted
                lock.unlock()
                if first {
                    onLog?("""
                    password scan of pid \(public: pid) stopped at its limit (1500 elements or 0.3 s): \
                    password fields past it are not hidden
                    """)
                }
            }
            // Public #1280: walking our own SwiftUI children from a worker can
            // wait for main while holding the Accessibility lock the next focus
            // check needs, so capture stalled on "may be a password field".
            // Our own windows are scanned on main; other apps stay in the
            // background. The focus check, the mask and every hold are unchanged.
            if pid == getpid() {
                DispatchQueue.main.async(execute: refresh)
            } else {
                background(refresh)
            }
        }
        return known
    }

    /// What a page that would not say where its focus is lets through.
    enum PageVerdict: Equatable {
        case pass([CGRect])  // send, with these (padded) fields blacked out
        case hold(Hold)
    }

    /// Focus is somewhere in this page and the page would not say where. Held
    /// unless a check of the page under `pageTTL` old found no password field;
    /// a page check is started when none is under `pageRefresh` old. Held on
    /// the first frames of a page, while a check fails or times out, and
    /// with its own reason when even the page check stops at its limit.
    ///
    /// Drive (`wholeScreen`) only: a check that found password fields passes
    /// for pixels taken after that check was done, when the page's geometry
    /// read now (after the pixels) is the same as at that check: each part
    /// was the same before and after the pixels. Its fields and the previous
    /// check's are blacked out. Pixels of unknown time or from before the
    /// check, moved, or any read failed: held. Private mode holds on any
    /// password field, as before.
    private func pageVerdict(_ page: Int, wholeScreen: Bool, pixelsAt: UInt64?) -> PageVerdict {
        lock.lock()
        let cached = pageChecks[page]
        let age = cached.map { now() - $0.at } ?? .infinity
        let due = !pageChecking.contains(page) && age >= pageRefresh
        if due { pageChecking.insert(page) }
        lock.unlock()
        if due {
            background { [self] in
                let result = checkPage(page)
                let done = uptime()
                lock.lock()
                let t = now()
                let prior = pageChecks[page]?.result.fields ?? []
                pageChecks = pageChecks.filter { t - $0.value.at < 10 }
                pageChecks[page] = (t, result, done, prior)
                pageChecking.remove(page)
                lock.unlock()
            }
        }
        guard let cached, age < pageTTL else { return .hold(.webFieldUnknown) }
        switch cached.result {
        case .clean:
            return .pass(wholeScreen ? cached.prior.map(Self.padded) : [])
        case .capped: return .hold(.webPageTooLarge)
        case .failed: return .hold(.webFieldUnknown)
        case .found(let checked):
            guard wholeScreen else { return .hold(.webFieldUnknown) }
            // The fields are where the check saw them only while nothing
            // moved: the window, the page (its scroll offset), its scroll bars
            // and every field read again now, after this frame's pixels, and
            // the check's own read made before them.
            guard let pixelsAt, cached.done < pixelsAt else { return .hold(.webPageMoved) }
            guard let current = pageGeometry(page), current == checked else { return .hold(.webPageMoved) }
            return .pass((checked.fields + cached.prior).map(Self.padded))
        }
    }

    /// A web password field's frame grown by `fieldPad` on every side.
    static func padded(_ r: CGRect) -> CGRect { r.insetBy(dx: -fieldPad, dy: -fieldPad) }

    private func isTrusted() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        let t = now()
        if let trust, t - trust.at < 1 { return trust.ok }
        let ok = trusted()
        trust = (t, ok)
        return ok
    }

    // MARK: - The focused element

    /// What the focused element is, for masking.
    public enum FocusedField: Equatable, Sendable {
        case none  // nothing focused, or not a password field
        case webArea(page: Int)  // a web page (its identity) whose focused element could not be found
        case hiddenPage  // a web page with no children: its content is not shown to Accessibility
        case secure(CGRect)
        case noBounds  // a password field whose bounds are missing, empty or not finite
        case unknown  // an AX error, a timeout or an unreadable role: cannot tell
        case noAccess  // kAXErrorAPIDisabled: no Accessibility permission
    }

    /// One attribute read. `absent` is only kAXErrorNoValue or
    /// kAXErrorAttributeUnsupported; every other error is `failed`.
    public enum AXRead<T> {
        case value(T)
        case absent
        case failed(AXError)

        init(_ err: AXError, _ value: T?) {
            switch err {
            case .success: self = value.map { .value($0) } ?? .failed(.failure)
            case .noValue, .attributeUnsupported: self = .absent
            default: self = .failed(err)
            }
        }
    }

    /// The decision from the answers, kept pure so every error class is tested.
    public static func classify<E>(focus: AXRead<E>, role: (E) -> AXRead<String>, subrole: (E) -> AXRead<String>,
                                   frame: (E) -> AXRead<CGRect>) -> FocusedField {
        func failed(_ e: AXError) -> FocusedField { e == .apiDisabled ? .noAccess : .unknown }
        let element: E
        switch focus {
        case .value(let e): element = e
        case .absent: return .none
        case .failed(let e): return failed(e)
        }
        var names = [String]()
        for read in [role(element), subrole(element)] {
            switch read {
            case .value(let s): names.append(s)
            case .absent: names.append("")
            case .failed(let e): return failed(e)
            }
        }
        guard ElementContext.isSecure(role: names[0], subrole: names[1]) else { return .none }
        switch frame(element) {
        case .value(let f):
            let parts = [f.origin.x, f.origin.y, f.size.width, f.size.height]
            guard parts.allSatisfy(\.isFinite), f.size.width > 0, f.size.height > 0 else { return .noBounds }
            return .secure(f)
        case .absent: return .noBounds
        case .failed(let e): return e == .apiDisabled ? .noAccess : .noBounds
        }
    }

    /// AX messaging timeout for every element these checks touch, so a hung
    /// app cannot stall capture. Never set on the system-wide element: that
    /// would change it for every AX call in the app.
    static let messagingTimeout: Float = 0.08
    /// The longest a frame waits for the focused-element answer.
    static let focusWait = 0.1
    private static let prober = Prober()

    /// The Accessibility reads the probe makes, as closures so every answer
    /// (and every error) can be stubbed in tests.
    struct AXOps<E> {
        var focusedApp: () -> AXRead<E>  // the system-wide element's focused application
        /// Whether `front` owns the frontmost on-screen window at any level,
        /// apart from windows that never take focus (`frontIsOnTop`), for the
        /// fallback below. False (hold) unless stubbed or live.
        var frontOnTop: (pid_t) -> Bool = { _ in false }
        /// Secure Input is on (`IsSecureEventInputEnabled`): some process is
        /// taking a password or other secret right now.
        var secureInput: () -> Bool = { false }
        var app: (pid_t) -> E
        var setTimeout: (E) -> Void
        var focused: (E) -> AXRead<E>  // kAXFocusedUIElementAttribute
        var role: (E) -> AXRead<String>
        var subrole: (E) -> AXRead<String>
        var frame: (E) -> AXRead<CGRect>
        var caret: (E) -> AXRead<E>  // a web area's element at the start of its selection
        var parent: (E) -> AXRead<E>
        var childCount: (E) -> AXRead<Int>
        var same: (E, E) -> Bool
        var identity: (E) -> Int  // the same for the same element across reads (page ids)
        var onPage: (E) -> Void  // a page that would not say where its focus is (kept for `checkPage`)
        var emptyPage: (E) -> Void  // the app element, when its focused page shows no content
        var children: (E) -> AXRead<[E]>
        var search: (E) -> AXRead<[E]>  // text fields under a page; absent when the browser does not support it
        var now: () -> Double
        /// kAXWindowAttribute: an element's window. Fails (holds) unless stubbed or live.
        var window: (E) -> AXRead<E> = { _ in .failed(.failure) }
        /// kAXValueAttribute as a number (a scroll bar's position). Fails (holds) unless stubbed or live.
        var number: (E) -> AXRead<Double> = { _ in .failed(.failure) }
    }

    /// The focused field for `scope`. The whole screen asks the focused
    /// application, never the system-wide element for the focused element:
    /// the application element gets the messaging timeout first, so a hung
    /// app answers within it (the system-wide element keeps the default).
    ///
    /// Fallback (public #1217): on some Macs the system-wide focused-application
    /// read fails with kAXErrorCannotComplete every time while each app answers
    /// for itself. Then the frontmost app is asked instead, but only when no
    /// other process has a window above that app's top window, at any level
    /// (`frontIsOnTop`): a password manager's quick panel, a launcher or an
    /// authentication dialog can take focus without its app becoming
    /// frontmost, and keeps the frame held. In the fallback the frame is also
    /// held when the frontmost app names no focused element (the focus may be
    /// in another process) and, unless a password field was found, while
    /// Secure Input is on (some process is taking a secret; this also holds
    /// under Terminal's Secure Keyboard Entry). Every other failure still holds.
    static func focusedField<E>(_ scope: Scope, _ ax: AXOps<E>) -> FocusedField {
        var app: AXRead<E>
        var fallback = false
        switch scope {
        case .screen(let front):
            app = ax.focusedApp()
            if case .failed(.cannotComplete) = app, let front, ax.frontOnTop(front) {
                app = .value(ax.app(front))
                fallback = true
            }
        case .app(let pid): app = .value(ax.app(pid))
        }
        let focus: AXRead<E>
        switch app {
        case .value(let a):
            ax.setTimeout(a)
            focus = ax.focused(a)
        case .absent: focus = .absent
        case .failed(let e): focus = .failed(e)
        }
        if fallback, case .absent = focus { return .unknown }
        if case .value(let e) = focus { ax.setTimeout(e) }
        let field: FocusedField
        switch webFocus(focus, ax) {
        case .element(let resolved): field = classify(focus: resolved, role: ax.role, subrole: ax.subrole, frame: ax.frame)
        case .page(let page):
            ax.onPage(page)
            field = .webArea(page: ax.identity(page))
        case .emptyPage:
            // Its web content is not exposed: ask that app for its tree,
            // whatever it is (a browser this app does not list).
            if case .value(let a) = app { ax.emptyPage(a) }
            field = .hiddenPage
        case .failed(let e): field = e == .apiDisabled ? .noAccess : .unknown
        }
        // Fallback under Secure Input: a secret is being typed somewhere, and
        // the frontmost app found no password field, so it may be elsewhere.
        if fallback, ax.secureInput() {
            switch field {
            case .none, .webArea: return .unknown
            default: break
            }
        }
        return field
    }

    /// What the web path found: an element to classify, a page that would
    /// not say where its focus is, a page with no children, or a failure
    /// (both held as unknown).
    enum WebFocus<E> {
        case element(AXRead<E>)
        case page(E)
        case emptyPage
        case failed(AXError)
    }
    struct WebReadFailed: Error { let error: AXError }

    /// A browser may report the page (AXWebArea) as the focused element. Ask
    /// the page for its focused element (a frame's page is asked in turn), then
    /// for the element at the caret. A caret element inside a password field
    /// counts as that field. Fails closed: a page with no children (its web
    /// content is not exposed, or not built yet), any read that fails (not
    /// merely absent) and frames nested past four levels are `failed`.
    static func webFocus<E>(_ focus: AXRead<E>, _ ax: AXOps<E>) -> WebFocus<E> {
        func get<T>(_ r: AXRead<T>) throws -> T? {
            switch r {
            case .value(let v): return v
            case .absent: return nil
            case .failed(let e): throw WebReadFailed(error: e)
            }
        }
        func isWebArea(_ e: E) throws -> Bool { try get(ax.role(e)) == "AXWebArea" }
        func isSecure(_ e: E) throws -> Bool {
            ElementContext.isSecure(role: try get(ax.role(e)) ?? "", subrole: try get(ax.subrole(e)) ?? "")
        }
        // The caret may sit in a part of the field (its text): up to three parents.
        func field(_ e: E) throws -> E {
            var cur = e
            for _ in 0..<3 {
                guard let p = try get(ax.parent(cur)) else { break }
                ax.setTimeout(p)
                if try isWebArea(p) { break }
                if try isSecure(p) { return p }
                cur = p
            }
            return e
        }
        guard case .value(let top) = focus, case .value("AXWebArea") = ax.role(top) else { return .element(focus) }
        do {
            var area = top
            for _ in 0..<4 {  // nested frames
                guard let n = try get(ax.childCount(area)), n > 0 else { return .emptyPage }
                var inner: E?
                if let f = try get(ax.focused(area)), !ax.same(f, area) {
                    ax.setTimeout(f)
                    if try !isWebArea(f) { return .element(.value(try field(f))) }
                    inner = f
                }
                if let c = try get(ax.caret(area)), !ax.same(c, area) {
                    ax.setTimeout(c)
                    if try !isWebArea(c) { return .element(.value(try field(c))) }
                }
                guard let next = inner else { return .page(area) }
                area = next
            }
            return .failed(.failure)
        } catch let f as WebReadFailed {
            return .failed(f.error)
        } catch {
            return .failed(.failure)
        }
    }

    /// System processes whose windows never take keyboard focus: the Dock,
    /// the menu bar and its system items. Any other process's window above
    /// the frontmost app's keeps the fallback off.
    /// Each name with the exact executables it may run from: the sealed
    /// system volume, never /System/Volumes/ (the writable data volume).
    static let nonFocusOwners: [String: Set<String>] = {
        let windowServer: Set<String> = [
            "/System/Library/PrivateFrameworks/SkyLight.framework/Versions/A/Resources/WindowServer",
            "/System/Library/PrivateFrameworks/SkyLight.framework/Resources/WindowServer",
        ]
        return [
            "Dock": ["/System/Library/CoreServices/Dock.app/Contents/MacOS/Dock"],
            "SystemUIServer": ["/System/Library/CoreServices/SystemUIServer.app/Contents/MacOS/SystemUIServer"],
            "Control Center": ["/System/Library/CoreServices/ControlCenter.app/Contents/MacOS/ControlCenter"],
            "Window Server": windowServer,
            "WindowServer": windowServer,
        ]
    }()

    /// The executable of a process (proc_pidpath); nil when it cannot be read.
    static func processPath(_ pid: pid_t) -> String? {
        var buf = [CChar](repeating: 0, count: 4 * Int(MAXPATHLEN))
        guard proc_pidpath(pid, &buf, UInt32(buf.count)) > 0 else { return nil }
        return String(cString: buf)
    }

    /// One of `nonFocusOwners`, checked by its executable too: any app can
    /// give itself one of those names, so only that name's exact system
    /// binary counts. A path that cannot be read, any other path, and anything
    /// under /System/Volumes/ do not count (the window then holds).
    static func isSystemNonFocusOwner(name: String?, pid: pid_t, path: (pid_t) -> String?) -> Bool {
        guard let name, let allowed = nonFocusOwners[name], let p = path(pid) else { return false }
        return !p.hasPrefix("/System/Volumes/") && allowed.contains(p)
    }

    /// True when `front` owns the frontmost on-screen window, at any level
    /// (CGWindowList order, front to back): no window of another process sits
    /// above that app's top window. Skipped: our own windows (the overlay),
    /// invisible or empty windows, `nonFocusOwners` running from their exact
    /// system binary, and any app's menu bar item (`isStatusItem`). False when
    /// `front` has no window on screen. `menuBars`: each screen's menu bar
    /// strip, Quartz global points. `path`: a process's executable.
    static func frontIsOnTop(_ windows: [[String: Any]], front: pid_t, excluding own: pid_t,
                             menuBars: [CGRect] = [], path: (pid_t) -> String? = processPath) -> Bool {
        for w in windows {
            guard let pid = w[kCGWindowOwnerPID as String] as? pid_t, pid != own else { continue }
            if let alpha = w[kCGWindowAlpha as String] as? Double, alpha <= 0 { continue }
            guard let b = w[kCGWindowBounds as String] as? [String: CGFloat],
                  (b["Width"] ?? 0) > 1, (b["Height"] ?? 0) > 1 else { continue }
            if pid == front { return true }
            if isSystemNonFocusOwner(name: w[kCGWindowOwnerName as String] as? String, pid: pid, path: path) { continue }
            let rect = CGRect(x: b["X"] ?? 0, y: b["Y"] ?? 0, width: b["Width"] ?? 0, height: b["Height"] ?? 0)
            if isStatusItem(layer: w[kCGWindowLayer as String] as? Int, rect: rect, menuBars: menuBars) { continue }
            return false
        }
        return false
    }

    /// A menu bar item of any app: a window at exactly the status-item level,
    /// at the top of a screen and no taller than that screen's menu bar. It
    /// does not take keyboard focus. Its dropdown or popover, and any taller
    /// or lower window at that level, is not one.
    static func isStatusItem(layer: Int?, rect: CGRect, menuBars: [CGRect]) -> Bool {
        guard layer == Int(CGWindowLevelForKey(.statusWindow)) else { return false }
        let slack: CGFloat = 0.5
        return menuBars.contains { bar in
            bar.height > 0 && rect.height <= bar.height + slack && abs(rect.minY - bar.minY) <= slack
                && rect.minX >= bar.minX - slack && rect.maxX <= bar.maxX + slack
        }
    }

    /// Each screen's menu bar strip in Quartz global points (origin at the
    /// top left of the main screen): the band between the screen's top and
    /// its visible frame. A hidden menu bar has none.
    @MainActor static func menuBarStrips() -> [CGRect] {
        guard let main = NSScreen.screens.first else { return [] }
        let top = main.frame.maxY
        return NSScreen.screens.compactMap { s in
            let height = s.frame.maxY - s.visibleFrame.maxY
            guard height > 0 else { return nil }
            return CGRect(x: s.frame.minX, y: top - s.frame.maxY, width: s.frame.width, height: height)
        }
    }

    /// `menuBarStrips()` read on the main thread and kept, so the capture
    /// thread never touches NSScreen. Refreshed when the screens change.
    /// Before the first read it is empty, so no menu bar item is skipped yet
    /// (the frame holds).
    final class MenuBars: @unchecked Sendable {
        static let shared = MenuBars()
        private let lock = NSLock()
        private var strips: [CGRect] = []
        private var watching = false

        var current: [CGRect] {
            lock.lock()
            defer { lock.unlock() }
            if !watching {
                watching = true
                Task { @MainActor in self.watch() }
            }
            return strips
        }

        @MainActor private func watch() {
            refresh()
            NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification,
                                                   object: nil, queue: .main) { _ in
                MainActor.assumeIsolated { self.refresh() }
            }
        }

        @MainActor private func refresh() {
            let read = SecureFieldMask.menuBarStrips()
            lock.lock()
            strips = read
            lock.unlock()
        }
    }

    static let liveAX = AXOps<AXUIElement>(
        focusedApp: { element(AXUIElementCreateSystemWide(), kAXFocusedApplicationAttribute) },
        frontOnTop: { front in
            let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            return frontIsOnTop(info as? [[String: Any]] ?? [], front: front,
                                excluding: ProcessInfo.processInfo.processIdentifier, menuBars: MenuBars.shared.current)
        },
        secureInput: { IsSecureEventInputEnabled() },
        app: { AXUIElementCreateApplication($0) },
        setTimeout: { AXUIElementSetMessagingTimeout($0, messagingTimeout) },
        focused: { element($0, kAXFocusedUIElementAttribute) },
        role: { string($0, kAXRoleAttribute) },
        subrole: { string($0, kAXSubroleAttribute) },
        frame: { frame($0) },
        caret: { caretElement($0) },
        parent: { element($0, kAXParentAttribute) },
        childCount: { el in
            var n: CFIndex = 0
            let err = AXUIElementGetAttributeValueCount(el, kAXChildrenAttribute as CFString, &n)
            return AXRead(err, err == .success ? Int(n) : nil)
        },
        same: { CFEqual($0, $1) },
        identity: { identity($0) },
        onPage: { rememberPage($0) },
        emptyPage: { app in
            var pid: pid_t = 0
            if AXUIElementGetPid(app, &pid) == .success { enableManualAccessibility(pid: pid, force: true) }
        },
        children: { el in
            var v: CFTypeRef?
            let err = AXUIElementCopyAttributeValue(el, kAXChildrenAttribute as CFString, &v)
            guard err == .success else { return AXRead(err, nil) }
            guard let arr = v as? [AXUIElement] else { return .failed(.illegalArgument) }
            return .value(arr)
        },
        search: { searchTextFields($0) },
        now: { ProcessInfo.processInfo.systemUptime },
        window: { element($0, kAXWindowAttribute) },
        number: { el in
            var v: CFTypeRef?
            let err = AXUIElementCopyAttributeValue(el, kAXValueAttribute as CFString, &v)
            guard err == .success else { return AXRead(err, nil) }
            guard let n = v as? NSNumber else { return .failed(.illegalArgument) }
            return .value(n.doubleValue)
        })

    // MARK: - One web page

    /// What a check of one page found.
    public enum PageCheck: Equatable, Sendable {
        case clean  // no password field in the page
        case found(PageGeometry)  // password fields in the page, every one with a valid frame
        case capped  // stopped at its limit: fields past it are not known
        case failed  // a read failed or timed out, or a password field has no valid frame

        /// The password fields found (none unless `found`).
        var fields: [CGRect] {
            if case .found(let g) = self { return g.fields }
            return []
        }
    }

    /// Where a checked page and its password fields were, Quartz global
    /// points: what must be the same at capture for the fields to be masked
    /// where the check saw them.
    public struct PageGeometry: Equatable, Sendable {
        public var window: CGRect  // the page's window
        public var page: CGRect  // the page's own frame: moves (and grows) as it scrolls or lays out
        public var scroll: [Double]  // its scroll area's scroll bars' values (none when it has none)
        public var fields: [CGRect]  // every password field in the page, in check order
    }

    /// A frame that can be used: finite, with a positive size.
    static func valid(_ f: CGRect) -> Bool {
        [f.origin.x, f.origin.y, f.size.width, f.size.height].allSatisfy(\.isFinite) && f.size.width > 0 && f.size.height > 0
    }

    /// The geometry of `page` with its password fields `fields`, read now.
    /// Fails closed: nil when any read fails, when the page has no window,
    /// and when the window, the page or any field has no valid frame. A
    /// page outside a scroll area has no scroll bars to read.
    static func geometry<E>(page: E, fields: [E], _ ax: AXOps<E>) -> PageGeometry? {
        func rect(_ e: E) -> CGRect? {
            ax.setTimeout(e)
            guard case .value(let f) = ax.frame(e), valid(f) else { return nil }
            return f
        }
        guard case .value(let win) = ax.window(page), let window = rect(win), let frame = rect(page) else { return nil }
        var scroll: [Double] = []
        switch ax.parent(page) {
        case .value(let area):
            ax.setTimeout(area)
            switch ax.role(area) {
            case .value("AXScrollArea"):
                guard case .value(let kids) = ax.children(area) else { return nil }
                for k in kids {
                    ax.setTimeout(k)
                    switch ax.role(k) {
                    case .value("AXScrollBar"):
                        guard case .value(let v) = ax.number(k), v.isFinite else { return nil }
                        scroll.append(v)
                    case .value, .absent: continue
                    case .failed: return nil
                    }
                }
            case .value, .absent: break
            case .failed: return nil
            }
        case .absent: break
        case .failed: return nil
        }
        var rects: [CGRect] = []
        for f in fields {
            guard let r = rect(f) else { return nil }
            rects.append(r)
        }
        return PageGeometry(window: window, page: frame, scroll: scroll, fields: rects)
    }

    /// Text fields at most: a search that returns this many may have more.
    static let searchLimit = 1000

    /// Password fields in one page: one AXUIElementsForSearchPredicate call
    /// for its text fields, then each one's role and subrole. When the
    /// browser does not support the search, only that page's subtree is
    /// walked, with its own budget. A failed read or a timeout is `failed`:
    /// it never lets frames through. Every password field is found, and the
    /// page's geometry read with their frames (`geometry`); a field without
    /// a valid frame is `failed`. `keep` gets the fields found.
    static func checkPage<E>(_ page: E, _ ax: AXOps<E>, maxNodes: Int = 3000, deadline: Double = 0.3,
                             keep: ([E]) -> Void = { _ in }) -> PageCheck {
        ax.setTimeout(page)
        // nil: a read failed.
        func secure(_ e: E) -> Bool? {
            ax.setTimeout(e)
            let r: String
            switch ax.role(e) {
            case .value(let v): r = v
            case .absent: return false
            case .failed: return nil
            }
            switch ax.subrole(e) {
            case .value(let sr): return ElementContext.isSecure(role: r, subrole: sr)
            case .absent: return ElementContext.isSecure(role: r, subrole: "")
            case .failed: return nil
            }
        }
        var found: [E] = []
        func done() -> PageCheck {
            guard !found.isEmpty else { return .clean }
            guard let g = geometry(page: page, fields: found, ax) else { return .failed }
            keep(found)
            return .found(g)
        }
        switch ax.search(page) {
        case .value(let fields):
            if fields.count >= searchLimit { return .capped }
            for f in fields {
                guard let s = secure(f) else { return .failed }
                if s { found.append(f) }
            }
            return done()
        case .failed:
            return .failed
        case .absent:
            break  // not supported: walk the page
        }
        let end = ax.now() + deadline
        var stack = [page]
        var seen = 0
        while let el = stack.popLast() {
            guard seen < maxNodes, ax.now() < end else { return .capped }
            seen += 1
            guard let s = secure(el) else { return .failed }
            if s {
                found.append(el)
                continue  // nothing under a password field is read
            }
            switch ax.children(el) {
            case .value(let kids): stack += kids
            case .absent: break
            case .failed: return .failed
            }
        }
        return done()
    }

    /// AXUIElementsForSearchPredicate with the text-field search key, from
    /// the start of the page. Absent when the browser does not support it.
    static func searchTextFields(_ page: AXUIElement) -> AXRead<[AXUIElement]> {
        let predicate: [String: Any] = [
            "AXSearchKey": "AXTextFieldSearchKey", "AXResultsLimit": searchLimit, "AXDirection": "AXDirectionNext",
            "AXVisibleOnly": false, "AXImmediateDescendantsOnly": false,
        ]
        var v: CFTypeRef?
        let err = AXUIElementCopyParameterizedAttributeValue(page, "AXUIElementsForSearchPredicate" as CFString,
                                                             predicate as CFDictionary, &v)
        switch err {
        case .success:
            guard let arr = v as? [AXUIElement] else { return .absent }  // an answer it cannot give: walk
            return .value(arr)
        case .parameterizedAttributeUnsupported, .attributeUnsupported, .illegalArgument, .noValue:
            return .absent
        default:
            return .failed(err)
        }
    }

    // The pages the probe could not see into, for `checkPage` by identity.
    private static let pagesLock = NSLock()
    nonisolated(unsafe) private static var pages: [Int: AXUIElement] = [:]
    /// The password fields each page's last check found, for `rememberedGeometry`.
    nonisolated(unsafe) private static var pageFields: [Int: [AXUIElement]] = [:]
    private static let geometryProber = Prober()

    static func rememberPage(_ page: AXUIElement) {
        pagesLock.lock()
        defer { pagesLock.unlock() }
        if pages.count >= 16 {
            pages.removeAll()
            pageFields.removeAll()
        }
        pages[identity(page)] = page
    }

    static func checkRememberedPage(_ id: Int) -> PageCheck {
        pagesLock.lock()
        let page = pages[id]
        pagesLock.unlock()
        guard let page else { return .failed }
        var kept: [AXUIElement] = []
        let result = checkPage(page, liveAX, keep: { kept = $0 })
        pagesLock.lock()
        pageFields[id] = kept
        pagesLock.unlock()
        return result
    }

    /// The geometry of a checked page and the fields its last check found,
    /// read now in at most `focusWait` seconds; nil on a timeout, a failed
    /// read, or a page that is no longer remembered.
    static func rememberedGeometry(_ id: Int) -> PageGeometry? {
        pagesLock.lock()
        let page = pages[id]
        let fields = pageFields[id] ?? []
        pagesLock.unlock()
        guard let page, !fields.isEmpty else { return nil }
        return geometryProber.run(limit: focusWait, fallback: nil) { geometry(page: page, fields: fields, liveAX) }
    }

    /// An element's identity across reads: CFHash agrees with CFEqual.
    static func identity(_ el: AXUIElement) -> Int { Int(truncatingIfNeeded: CFHash(el)) }

    /// The live probe: the focused application's focus on the whole screen,
    /// the shared app's focus in Private mode, at most `focusWait` seconds.
    static func probeFocused(_ scope: Scope) -> FocusedField {
        prober.run(limit: focusWait) {
            switch scope {
            case .screen(let front): if let front { enableManualAccessibility(pid: front) }
            case .app(let pid): enableManualAccessibility(pid: pid)
            }
            return focusedField(scope, liveAX)
        }
    }

    /// The element at the start of a web area's selection (the caret):
    /// AXSelectedTextMarkerRange, then AXUIElementForTextMarker on its start.
    static func caretElement(_ area: AXUIElement) -> AXRead<AXUIElement> {
        var range: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(area, "AXSelectedTextMarkerRange" as CFString, &range)
        guard err == .success, let range else { return AXRead(err, nil) }
        guard CFGetTypeID(range) == AXTextMarkerRangeGetTypeID() else { return .failed(.illegalArgument) }
        let start = AXTextMarkerRangeCopyStartMarker(range as! AXTextMarkerRange)
        var el: CFTypeRef?
        let e2 = AXUIElementCopyParameterizedAttributeValue(area, "AXUIElementForTextMarker" as CFString, start, &el)
        guard e2 == .success, let el else { return AXRead(e2, nil) }
        guard CFGetTypeID(el) == AXUIElementGetTypeID() else { return .failed(.illegalArgument) }
        return .value(el as! AXUIElement)
    }

    static func element(_ el: AXUIElement, _ name: String) -> AXRead<AXUIElement> {
        var v: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(el, name as CFString, &v)
        guard err == .success, let v else { return AXRead(err, nil) }
        guard CFGetTypeID(v) == AXUIElementGetTypeID() else { return .failed(.illegalArgument) }
        return .value(v as! AXUIElement)
    }

    static func string(_ el: AXUIElement, _ name: String) -> AXRead<String> {
        var v: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(el, name as CFString, &v)
        guard err == .success else { return AXRead(err, nil) }
        guard let s = v as? String else { return .failed(.illegalArgument) }  // an unreadable role
        return .value(s)
    }

    static func frame(_ el: AXUIElement) -> AXRead<CGRect> {
        var p: CFTypeRef?, s: CFTypeRef?
        let pe = AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &p)
        guard pe == .success else { return AXRead(pe, nil) }
        let se = AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &s)
        guard se == .success else { return AXRead(se, nil) }
        guard let p, let s, CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID() else {
            return .failed(.illegalArgument)
        }
        var point = CGPoint.zero, size = CGSize.zero
        guard AXValueGetValue(p as! AXValue, .cgPoint, &point), AXValueGetValue(s as! AXValue, .cgSize, &size) else {
            return .failed(.illegalArgument)
        }
        return .value(CGRect(origin: point, size: size))
    }

    // MARK: - The scan (best effort)

    /// Secure fields in `pid`'s windows: bounds only, never values. Every
    /// element gets the messaging timeout, and the walk stops at `maxNodes`
    /// or after `deadline` seconds, so a hung app cannot stall later scans.
    public struct Scan: Equatable, Sendable {
        public var rects: [CGRect]
        public var capped = false  // stopped at maxNodes or the deadline: fields past it are not found
    }

    static func scanSecure(pid: pid_t, maxNodes: Int = 1500, deadline: Double = 0.3) -> Scan {
        // Our native windows need no Chromium flag, and main (where our own
        // scan runs, #1280) stays off the lock held while setting it.
        if pid != getpid() { enableManualAccessibility(pid: pid) }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, messagingTimeout)
        let end = ProcessInfo.processInfo.systemUptime + deadline
        func late() -> Bool { ProcessInfo.processInfo.systemUptime >= end }
        func text(_ r: AXRead<String>) -> String { if case .value(let s) = r { return s }; return "" }
        var out = Scan(rects: [])
        // (element, role): the role is read when an element is pushed, so web
        // areas can go on top and be walked before their siblings.
        func tagged(_ els: [AXUIElement]) -> [(AXUIElement, String)] {
            var tagged: [(AXUIElement, String)] = []
            for el in els {
                if late() { out.capped = true; break }
                AXUIElementSetMessagingTimeout(el, messagingTimeout)
                tagged.append((el, text(string(el, kAXRoleAttribute))))
            }
            return tagged.filter { $0.1 != "AXWebArea" } + tagged.filter { $0.1 == "AXWebArea" }
        }
        var stack = tagged(elements(app, kAXWindowsAttribute))
        var seen = 0
        while let (el, role) = stack.popLast() {
            guard seen < maxNodes, !late() else { out.capped = true; break }
            seen += 1
            if ElementContext.isSecure(role: role, subrole: text(string(el, kAXSubroleAttribute))) {
                if case .value(let f) = frame(el), [f.origin.x, f.origin.y, f.size.width, f.size.height].allSatisfy(\.isFinite),
                   f.size.width > 0, f.size.height > 0 { out.rects.append(f) }
                continue  // nothing under a password field is read
            }
            stack += tagged(elements(el, kAXChildrenAttribute))
        }
        return out
    }

    static func elements(_ el: AXUIElement, _ name: String) -> [AXUIElement] {
        var v: CFTypeRef?
        guard AXUIElementCopyAttributeValue(el, name as CFString, &v) == .success, let arr = v as? [AXUIElement] else { return [] }
        return arr
    }

    // MARK: - Electron apps and Chromium browsers

    private static let manualLock = NSLock()
    nonisolated(unsafe) private static var manual = ManualLedger()
    /// Writes the flipped list in order, off the probe's lock.
    private static let saveQueue = DispatchQueue(label: "freefall.manual-accessibility-save")
    /// Where the flipped list is kept, so a crash or a forced quit cannot
    /// leave apps changed: set back at the next launch. Set by the app; nil
    /// (tests, tools) keeps the list in memory only.
    nonisolated(unsafe) public static var manualStateFile: URL?

    /// What became of asking one process for the flag.
    enum FlagOutcome: Equatable {
        case flipped  // it was off and this app turned it on: ours to set back
        case alreadyOn  // another assistive app, or the user: not ours to turn off
        case failed  // the set failed: asked again later
    }

    /// Which processes (by process instance, not pid: a process that reuses a
    /// pid is asked again) were asked, skipped, refused the flag, or had it
    /// turned on by this app. Kept apart from AX so its rules are tested.
    struct ManualLedger {
        var asked = Set<ProcessIdentity>()
        /// Checked and not listed (not Electron, not a known Chromium browser).
        var skipped = Set<ProcessIdentity>()
        var failedAt: [ProcessIdentity: Double] = [:]
        /// Turned on by this app: set back when capture stops and when the app quits.
        var flipped: [ProcessIdentity] = []
        /// A process whose set failed is asked again after this many seconds.
        static let retryAfter = 2.0

        func due(_ id: ProcessIdentity, now: Double) -> Bool {
            guard !asked.contains(id) else { return false }
            return failedAt[id].map { now - $0 >= Self.retryAfter } ?? true
        }

        /// Record an answer. True when the flipped list changed.
        mutating func record(_ id: ProcessIdentity, _ outcome: FlagOutcome, now: Double) -> Bool {
            switch outcome {
            case .flipped, .alreadyOn:
                asked.insert(id)
                failedAt[id] = nil
                guard outcome == .flipped else { return false }
                flipped.append(id)
                return true
            case .failed:
                failedAt[id] = now
                return false
            }
        }
    }

    /// Chromium browsers by bundle id: like Electron apps, they build the
    /// accessibility tree of their web content only when asked.
    static let chromiumBrowsers: Set<String> = [
        "com.google.Chrome", "com.google.Chrome.beta", "com.google.Chrome.dev", "com.google.Chrome.canary",
        "org.chromium.Chromium",
        "com.microsoft.edgemac", "com.microsoft.edgemac.Beta", "com.microsoft.edgemac.Dev", "com.microsoft.edgemac.Canary",
        "com.brave.Browser", "com.brave.Browser.beta", "com.brave.Browser.nightly",
        "company.thebrowser.Browser",  // Arc
        "com.vivaldi.Vivaldi",
        "com.operasoftware.Opera", "com.operasoftware.OperaGX",
    ]

    /// Is this app asked for AXManualAccessibility: a Chromium browser, or an
    /// app built on Electron.
    static func wantsManualAccessibility(bundleID: String?, electron: Bool) -> Bool {
        electron || bundleID.map(chromiumBrowsers.contains) ?? false
    }

    /// Turn the flag on unless it already is.
    static func turnOn<E>(_ app: E, read: (E) -> AXRead<Bool>, set: (E) -> Bool) -> FlagOutcome {
        if case .value(true) = read(app) { return .alreadyOn }
        return set(app) ? .flipped : .failed
    }

    /// Electron apps and Chromium browsers build their accessibility tree only
    /// when asked, through AXManualAccessibility. That costs the app some
    /// memory and CPU while on, so the value is read first, set only when off,
    /// and set back afterwards (`restoreManualAccessibility`). Once per
    /// process, or again after `ManualLedger.retryAfter` when the set failed.
    /// (AXEnhancedUserInterface is never set: it changes window behaviour.)
    /// `force`: whatever the app (its focused page showed no content).
    static func enableManualAccessibility(pid: pid_t, force: Bool = false) {
        manualLock.lock()
        defer { manualLock.unlock() }
        let now = ProcessInfo.processInfo.systemUptime
        guard let id = ProcessIdentity.of(pid), manual.due(id, now: now) else { return }
        if !force {
            guard !manual.skipped.contains(id) else { return }
            let running = NSRunningApplication(processIdentifier: pid)
            let framework = running?.bundleURL?.appendingPathComponent("Contents/Frameworks/Electron Framework.framework")
            guard wantsManualAccessibility(bundleID: running?.bundleIdentifier,
                                           electron: framework.map { FileManager.default.fileExists(atPath: $0.path) } ?? false)
            else {
                manual.skipped.insert(id)
                return
            }
        }
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, messagingTimeout)
        let outcome = turnOn(app, read: { el in
            var current: CFTypeRef?
            let err = AXUIElementCopyAttributeValue(el, manualAccessibility, &current)
            return AXRead(err, current as? Bool)
        }, set: { AXUIElementSetAttributeValue($0, manualAccessibility, kCFBooleanTrue) == .success })
        if manual.record(id, outcome, now: now), let file = manualStateFile {
            let list = manual.flipped
            saveQueue.async { saveFlipped(list, to: file) }  // enqueued in order; written off the lock
        }
    }

    /// Turn AXManualAccessibility back off in every process this app turned
    /// it on for, and forget them. Called when the session closes and when
    /// the app quits, never on a capture restart inside a session (a restart
    /// would race the next capture's check). Synchronous and under the lock,
    /// so no check interleaves. A process that restarted under the same pid
    /// is left alone. After a crash or SIGKILL of Freefall the saved list is
    /// set back at the next launch (`restoreAfterCrash`).
    public static func restoreManualAccessibility() {
        manualLock.lock()
        for id in manual.flipped where ProcessIdentity.stillBound(id, current: ProcessIdentity.of(id.pid)) {
            let app = AXUIElementCreateApplication(id.pid)
            AXUIElementSetMessagingTimeout(app, messagingTimeout)
            AXUIElementSetAttributeValue(app, manualAccessibility, kCFBooleanFalse)
        }
        manual = ManualLedger()
        manualLock.unlock()
        // After any write still queued, and before returning: the app may be quitting.
        if let file = manualStateFile { saveQueue.sync { saveFlipped([], to: file) } }
    }

    /// The most rows the file keeps (the newest): enough for every app a
    /// session touches, small enough to read at launch.
    static let maxSavedRows = 64

    /// The flipped list on disk: [pid, start seconds, start microseconds]
    /// rows, the newest `maxSavedRows`; no file when empty.
    static func saveFlipped(_ ids: [ProcessIdentity], to file: URL) {
        guard !ids.isEmpty else {
            try? FileManager.default.removeItem(at: file)
            return
        }
        let rows = ids.suffix(maxSavedRows).map { [Int($0.pid), $0.startSec, $0.startUsec] }
        if let data = try? JSONEncoder().encode(rows) { try? data.write(to: file, options: .atomic) }
    }

    static func loadFlipped(from file: URL) -> [ProcessIdentity] {
        guard let data = try? Data(contentsOf: file), let rows = try? JSONDecoder().decode([[Int]].self, from: data) else { return [] }
        return rows.compactMap { r in
            r.count == 3 ? ProcessIdentity(pid: Int32(truncatingIfNeeded: r[0]), startSec: r[1], startUsec: r[2]) : nil
        }
    }

    /// At launch, before any capture: a previous run that crashed or was
    /// killed left these processes with AXManualAccessibility on. Each one
    /// still running as the same process instance is set back; the list is
    /// then forgotten.
    public static func restoreAfterCrash() {
        guard let file = manualStateFile else { return }
        restoreAfterCrash(file: file, current: { ProcessIdentity.of($0) }, setOff: { pid in
            let app = AXUIElementCreateApplication(pid)
            AXUIElementSetMessagingTimeout(app, messagingTimeout)
            AXUIElementSetAttributeValue(app, manualAccessibility, kCFBooleanFalse)
        })
    }

    static func restoreAfterCrash(file: URL, current: (pid_t) -> ProcessIdentity?, setOff: (pid_t) -> Void) {
        for id in loadFlipped(from: file) where ProcessIdentity.stillBound(id, current: current(id.pid)) {
            setOff(id.pid)
        }
        try? FileManager.default.removeItem(at: file)
    }

    static let manualAccessibility = "AXManualAccessibility" as CFString
}

/// Runs one focused-element probe at a time on its own queue and waits at
/// most `limit` seconds. A probe still running (a hung app) means the next
/// frames get `unknown` until it returns, so they are held, never sent blind.
final class Prober: @unchecked Sendable {
    private let queue = DispatchQueue(label: "freefall.secure-focus")
    private let lock = NSLock()
    private var busy = false

    final class Box<T>: @unchecked Sendable {
        var value: T
        init(_ value: T) { self.value = value }
    }

    func run(limit: Double, _ work: @escaping () -> SecureFieldMask.FocusedField) -> SecureFieldMask.FocusedField {
        run(limit: limit, fallback: .unknown, work)
    }

    /// `work`'s answer, or `fallback` after `limit` seconds or while an
    /// earlier run is still busy.
    func run<T>(limit: Double, fallback: T, _ work: @escaping () -> T) -> T {
        lock.lock()
        if busy {
            lock.unlock()
            return fallback
        }
        busy = true
        lock.unlock()
        let done = DispatchSemaphore(value: 0)
        let box = Box(fallback)
        queue.async { [self] in
            let r = work()
            lock.lock()
            box.value = r
            busy = false
            lock.unlock()
            done.signal()
        }
        guard done.wait(timeout: .now() + limit) == .success else { return fallback }
        lock.lock()
        defer { lock.unlock() }
        return box.value
    }
}
