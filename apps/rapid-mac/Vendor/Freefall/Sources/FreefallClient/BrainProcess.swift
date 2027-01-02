import Darwin
import Foundation
import FreefallCore

/// Starts the local brain when nothing listens on the brain port, and stops it
/// when the app quits. Keys come in as environment variables for the child
/// only (never arguments, files, logs or the WebSocket), and are read from the
/// Keychain only when this class starts or checks its own brain: a brain
/// someone else runs never gets them. Output goes to
/// ~/Library/Logs/Freefall/brain.log; the three logs before it stay as
/// brain.1.log to brain.3.log (`BrainLogs`). The child exits when the app goes away
/// (its stdin closes), so a crash never leaves a brain with stale keys behind.
public final class BrainProcess {
    public enum Outcome: Equatable {
        case alreadyRunning  // someone else's brain answered; we use it as is
        case started
        case failed(String)  // plain words for the UI
    }

    public private(set) var process: Process?
    public private(set) var spec: String?
    public private(set) var args: [String] = []
    /// The command of the brain this object started last (nil before the first start).
    public private(set) var lastCommand: BrainLaunch.Command?
    private(set) var keysPrint: Int?
    private var stdinPipe: Pipe?
    /// The owner token of the brain this object started, and where it
    /// listens (public #958). Behind a lock: start() runs on `queue` and can
    /// take seconds, while sessions read the token on the main thread.
    private let tokenLock = NSLock()
    /// `port`: where the brain listens. `requested`: the port of the brain
    /// URL; they differ when another program held it (public #1048).
    private var owner: (token: String, host: String, port: Int, requested: Int)?
    /// Is the program on host:port a Freefall brain? Replaced in tests.
    public var isFreefallBrain: (String, Int) -> Bool = { BrainProcess.probe(host: $0, port: $1) }
    /// How many ports after the brain URL's port are tried when another
    /// program holds it (8766 to 8775 for the default 8765).
    public static let fallbackPorts = 10
    public var startTimeout: TimeInterval = 25
    /// Overrides for tests; the app uses the defaults.
    public var install: BrainLaunch.Install? = BrainProcess.readInstall()
    public var bundlePath = Bundle.main.bundlePath
    public var logURL = BrainProcess.defaultLogURL
    public var baseEnvironment = ProcessInfo.processInfo.environment
    let queue = DispatchQueue(label: "ai.freefall.brain")

    public static var defaultLogURL: URL {
        let dir = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Logs/Freefall")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("brain.log")
    }

    /// ~/Library/Application Support/Freefall/brain.json, written by `make app`.
    public static var installURL: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Freefall/brain.json")
    }

    public static func readInstall() -> BrainLaunch.Install? {
        guard let d = try? Data(contentsOf: installURL) else { return nil }
        return try? JSONDecoder().decode(BrainLaunch.Install.self, from: d)
    }

    public static var uvCandidates: [String] {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return [home + "/.local/bin/uv", "/opt/homebrew/bin/uv", "/usr/local/bin/uv", home + "/.cargo/bin/uv"]
    }

    /// A `freefall` subcommand run with the installed brain's Python.
    public static func tool(_ arguments: [String]) throws -> BrainLaunch.Command {
        try BrainLaunch.tool(install: readInstall(), bundlePath: Bundle.main.bundlePath, uvCandidates: uvCandidates,
                             arguments: arguments, exists: { FileManager.default.fileExists(atPath: $0) })
    }

    public init() {}

    public var running: Bool { process?.isRunning == true }

    /// The owner token for a session to `brainURL`, only when that is the
    /// brain this object started and it still runs; never for a remote brain
    /// or one someone else started.
    public func ownerToken(for brainURL: URL) -> String? {
        guard running, let ep = BrainLaunch.localEndpoint(brainURL.absoluteString) else { return nil }
        tokenLock.lock()
        defer { tokenLock.unlock() }
        guard let o = owner, o.host == ep.host, o.port == ep.port || o.requested == ep.port else { return nil }
        return o.token
    }

    /// The session URL and owner token for the brain this object started:
    /// the URL names the literal address that brain bound (127.0.0.1, not
    /// "localhost"), so the name cannot resolve to another listener such
    /// as one on [::1] that would relay the proof. nil for any other brain.
    public func ownerConnection(for brainURL: URL) -> (url: URL, token: String)? {
        guard let token = ownerToken(for: brainURL), let ep = BrainLaunch.localEndpoint(brainURL.absoluteString),
              var c = URLComponents(url: brainURL, resolvingAgainstBaseURL: false) else { return nil }
        c.percentEncodedHost = ep.host.contains(":") ? "[\(ep.host)]" : ep.host
        c.port = listeningPort ?? ep.port
        guard let url = c.url else { return nil }
        return (url, token)
    }

    /// Where the brain this object started listens, while it runs.
    public var listeningPort: Int? {
        tokenLock.lock()
        defer { tokenLock.unlock() }
        return running ? owner?.port : nil
    }

    /// The brain URL's port is held by another program and our brain listens
    /// on the next free one: one sentence for Settings > Brain, else nil.
    public var movedNote: String? {
        tokenLock.lock()
        defer { tokenLock.unlock() }
        guard running, let o = owner, o.port != o.requested else { return nil }
        return "Port \(o.requested) is used by another program (not a Freefall brain), so Freefall's brain "
            + "listens on \(o.port) this time."
    }

    private func setOwner(_ value: (token: String, host: String, port: Int, requested: Int)?) {
        tokenLock.lock()
        owner = value
        tokenLock.unlock()
    }

    /// True when something accepts TCP connections on host:port.
    public static func listening(host: String, port: Int) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(port).bigEndian)
        addr.sin_addr.s_addr = inet_addr(host == "::1" ? "127.0.0.1" : host)
        let r = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        return r == 0
    }

    /// Make sure a brain answers at `brainURL`. Starts one with `providerSpec`
    /// when the URL is local and nothing listens; restarts our own child when
    /// the spec or a key changed. `keys` (the Keychain read) is called only for
    /// a brain this object starts or already owns. Calls `done` on the main queue.
    /// `arguments`: extra `serve` flags (voice settings); a change restarts our child too.
    public func ensure(brainURL: String, providerSpec: String, arguments: [String] = [],
                       keys: @escaping () -> [String: String], done: @escaping (Outcome) -> Void) {
        guard let ep = BrainLaunch.localEndpoint(brainURL) else {
            DispatchQueue.main.async { done(.alreadyRunning) }  // remote brain: not ours to start
            return
        }
        queue.async { [self] in
            var current: [String: String]?
            if running {
                let k = keys()
                current = k
                if spec != providerSpec || args != arguments || keysPrint != BrainLaunch.fingerprint(k) { stopNow() }
            }
            // The brain URL changed (another port) while our brain runs, maybe
            // on the port it moved to: it is not the brain for this URL, and a
            // session there would get no owner token. Stop it; one starts below.
            if running, let u = URL(string: brainURL), ownerToken(for: u) == nil { stopNow() }
            // Our brain for this URL, on its port or the one it moved to.
            if running, let port = listeningPort, Self.listening(host: ep.host, port: port) {
                DispatchQueue.main.async { done(.started) }
                return
            }
            var port = ep.port
            if Self.listening(host: ep.host, port: ep.port) {
                if isFreefallBrain(ep.host, ep.port) {
                    // A Freefall brain someone else runs: never given our keys.
                    DispatchQueue.main.async { done(.alreadyRunning) }
                    return
                }
                // Another program holds the port (Docker Desktop, public #1048):
                // never used as the brain. Ours starts on the next free port.
                let next = Self.nextFreePort(after: ep.port, count: Self.fallbackPorts) {
                    !Self.listening(host: ep.host, port: $0)
                }
                guard let next else {
                    let why = BrainLaunch.portsTakenMessage(port: ep.port, count: Self.fallbackPorts)
                    DispatchQueue.main.async { done(.failed(why)) }
                    return
                }
                port = next
            }
            let outcome = start(host: ep.host, port: port, requested: ep.port, providerSpec: providerSpec,
                                arguments: arguments, keys: current ?? keys())
            DispatchQueue.main.async { done(outcome) }
        }
    }

    /// The first port after `port` (up to `count` of them) that `isFree` accepts.
    static func nextFreePort(after port: Int, count: Int, isFree: (Int) -> Bool) -> Int? {
        guard port < 65535, count > 0 else { return nil }
        return (port + 1...min(port + count, 65535)).first(where: isFree)
    }

    /// A Freefall brain upgrades a WebSocket on any path and closes one on a
    /// path other than /v1/session with 1008 "expected /v1/session"
    /// (server/__init__.py `websocket`), before any session exists. So a
    /// request to another path tells it apart from Docker Desktop, a web
    /// server or any other program, without a session, keys or a frame.
    /// Never through a proxy; `timeout` caps the whole check.
    public static func probe(host: String, port: Int, timeout: TimeInterval = 1) -> Bool {
        let h = host.contains(":") ? "[\(host)]" : host
        guard let url = URL(string: "ws://\(h):\(port)/v1/freefall-probe") else { return false }
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = timeout
        config.connectionProxyDictionary = [:]
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }
        let task = session.webSocketTask(with: url)
        let lock = NSLock()
        var answer = false
        let finished = DispatchSemaphore(value: 0)
        task.receive { _ in
            let reason = task.closeReason.map { String(decoding: $0, as: UTF8.self) }
            let isBrain = task.closeCode.rawValue == 1008 && reason == "expected /v1/session"
            lock.withLock { answer = isBrain }
            finished.signal()
        }
        task.resume()
        _ = finished.wait(timeout: .now() + timeout)
        task.cancel()
        return lock.withLock { answer }
    }

    func start(host: String, port: Int, requested: Int? = nil, providerSpec: String, arguments: [String] = [],
               keys: [String: String]) -> Outcome {
        let cmd: BrainLaunch.Command
        do {
            cmd = try BrainLaunch.command(
                install: install ?? Self.readInstall(), bundlePath: bundlePath, uvCandidates: Self.uvCandidates,
                host: host, port: port, providerSpec: providerSpec, extraArguments: arguments,
                exists: { FileManager.default.fileExists(atPath: $0) })
        } catch {
            return .failed(BrainLaunch.notInstalledMessage)
        }
        lastCommand = cmd
        let p = Process()
        p.executableURL = URL(fileURLWithPath: cmd.executable)
        p.arguments = cmd.arguments
        let token = BrainLaunch.newOwnerToken()
        p.environment = BrainLaunch.childEnvironment(base: baseEnvironment, keys: keys, ownerToken: token)
        let log = logURL
        // Owner-only log (0600): it never holds keys, but it holds what the brain said.
        // The last run's log moves to brain.1.log first, so a restart after the
        // brain stopped keeps the error that stopped it.
        BrainLogs.rotate(log)
        if let h = try? FileHandle(forWritingTo: log) {
            p.standardOutput = h
            p.standardError = h
        }
        let pipe = Pipe()  // we keep the write end; it closes when this app exits
        p.standardInput = pipe
        do {
            try p.run()
        } catch {
            return .failed("Could not start the brain (\(cmd.executable)): \(error.localizedDescription)")
        }
        process = p
        setOwner((token, host, port, requested ?? port))
        spec = providerSpec
        args = arguments
        keysPrint = BrainLaunch.fingerprint(keys)
        stdinPipe = pipe
        let deadline = Date().addingTimeInterval(startTimeout)
        while Date() < deadline {
            if Self.listening(host: host, port: port) { return .started }
            if !p.isRunning { break }
            Thread.sleep(forTimeInterval: 0.2)
        }
        let tail = BrainLaunch.redact(logTail(), secrets: Array(keys.values))
        stopNow()
        return .failed(BrainLaunch.explain(logTail: tail, port: port, bundled: cmd.bundled))
    }

    /// The app went away without quitting cleanly (tests only): close the
    /// brain's stdin as a crash would, and forget the child.
    func simulateAppExit() {
        try? stdinPipe?.fileHandleForWriting.close()
        stdinPipe = nil
    }

    func logTail(bytes: Int = 4000) -> String {
        guard let d = try? Data(contentsOf: logURL) else { return "" }
        return String(decoding: d.suffix(bytes), as: UTF8.self)
    }

    func stopNow() {
        guard let p = process else { return }
        if p.isRunning {
            p.terminate()
            let deadline = Date().addingTimeInterval(3)
            while p.isRunning, Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
            if p.isRunning { kill(p.processIdentifier, SIGKILL) }
        }
        try? stdinPipe?.fileHandleForWriting.close()
        stdinPipe = nil
        process = nil
        setOwner(nil)
        spec = nil
        args = []
        keysPrint = nil
    }

    /// Stop the brain we started (no-op for a brain someone else runs).
    public func stop() { queue.sync { stopNow() } }
}
