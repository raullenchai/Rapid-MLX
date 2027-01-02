import Foundation

/// Built-in updates, the app's half of the check (design: src/freefall/update.py). The
/// network, the signed manifest and the SHA-256 live in the brain
/// (`freefall/update.py`); the app runs it as
/// `python -I -m freefall.cli update check|download --json` and reads one
/// JSON object. Everything here except `Runner` is pure and unit tested.
public enum UpdateCheck {
    // MARK: - Versions

    /// MAJOR.MINOR.PATCH, nothing else (no "v", no suffix).
    public struct Version: Comparable, Equatable, Sendable, CustomStringConvertible {
        public let major: Int, minor: Int, patch: Int

        public init?(_ text: String) {
            let parts = text.trimmingCharacters(in: .whitespaces).split(separator: ".", omittingEmptySubsequences: false)
            guard parts.count == 3 else { return nil }
            var nums: [Int] = []
            for p in parts {
                guard !p.isEmpty, p.count <= 6, p.allSatisfy(\.isASCII), p.allSatisfy(\.isNumber),
                      p == "0" || !p.hasPrefix("0"), let n = Int(p) else { return nil }
                nums.append(n)
            }
            (major, minor, patch) = (nums[0], nums[1], nums[2])
        }

        public static func < (a: Version, b: Version) -> Bool {
            (a.major, a.minor, a.patch) < (b.major, b.minor, b.patch)
        }

        public var description: String { "\(major).\(minor).\(patch)" }
    }

    /// True only for a strictly newer, well-formed version: never a downgrade
    /// or a reinstall of the same one.
    public static func isNewer(_ candidate: String, than current: String) -> Bool {
        guard let c = Version(candidate), let cur = Version(current) else { return false }
        return c > cur
    }

    // MARK: - The brain's answer

    public struct Asset: Codable, Equatable, Sendable {
        public var name: String
        public var size: Int64
        public var sha256: String
        public var teamID: String?
        enum CodingKeys: String, CodingKey { case name, size, sha256, teamID = "team_id" }
    }

    /// A verified newer release (from `check`), or a verified file on disk (from `download`).
    public struct Offer: Equatable, Sendable {
        public var current: String
        public var version: String
        public var tag: String
        public var notesURL: URL?
        public var releasesURL: URL?
        public var asset: Asset
        public var path: String?
    }

    public enum Outcome: Equatable, Sendable {
        case available(Offer)
        case downloaded(Offer)
        case upToDate(String)
        /// This build ships no update key: nothing can be verified, nothing was asked.
        case noKey(String, releasesURL: URL?)
        case noBuild(String)
        case failed(String, releases: URL?)
    }

    struct Raw: Decodable {
        var status: String
        var current: String?
        var version: String?
        var tag: String?
        var notes_url: String?
        var releases_url: String?
        var asset: Asset?
        var path: String?
        var message: String?
        var error: String?
    }

    public static let unreadable = "Freefall could not read the update check's answer. Try again later."

    /// Parse the one JSON object `update check|download --json` prints. Any
    /// surprise is a plain failure, and an offer that is not strictly newer
    /// than `current` is refused here too.
    public static func parse(_ data: Data, current: String) -> Outcome {
        let line = String(decoding: data, as: UTF8.self).split(separator: "\n").last { $0.hasPrefix("{") }
        guard let line, let raw = try? JSONDecoder().decode(Raw.self, from: Data(line.utf8)) else {
            return .failed(unreadable, releases: nil)
        }
        let releases = raw.releases_url.flatMap(URL.init(string:))
        switch raw.status {
        case "up_to_date": return .upToDate(raw.message ?? "Freefall is up to date.")
        case "no_key": return .noKey(raw.message ?? "This build cannot verify updates.", releasesURL: releases)
        case "no_build": return .noBuild(raw.message ?? "There is no build for this Mac.")
        case "error": return .failed(raw.error ?? unreadable, releases: releases)
        case "available", "downloaded":
            guard let v = raw.version, let tag = raw.tag, let asset = raw.asset, tag == "v" + v,
                  asset.size > 0, asset.sha256.count == 64 else { return .failed(unreadable, releases: releases) }
            guard isNewer(v, than: current) else {
                return .failed("The update would not be newer than \(current), so it was refused.", releases: releases)
            }
            let offer = Offer(current: current, version: v, tag: tag, notesURL: raw.notes_url.flatMap(URL.init(string:)),
                              releasesURL: releases, asset: asset, path: raw.path)
            if raw.status == "available" { return .available(offer) }
            guard let p = raw.path, p.hasPrefix("/") else { return .failed(unreadable, releases: releases) }
            return .downloaded(offer)
        default:
            return .failed(unreadable, releases: releases)
        }
    }

    /// Download progress line on stderr: {"progress": N, "total": M}.
    public static func progress(_ line: String) -> (done: Int64, total: Int64)? {
        struct P: Decodable { var progress: Int64; var total: Int64 }
        guard let p = try? JSONDecoder().decode(P.self, from: Data(line.utf8)), p.total > 0 else { return nil }
        return (p.progress, p.total)
    }

    // MARK: - Commands

    public static let module = ["-m", "freefall.cli", "update"]

    public static func checkArguments(current: String) -> [String] {
        module + ["check", "--json", "--current", current, "--platform", "macos-arm64"]
    }

    public static func downloadArguments(current: String, to dir: String) -> [String] {
        module + ["download", "--json", "--progress", "--current", current, "--platform", "macos-arm64", "--to", dir]
    }

    // MARK: - When to check and when to install

    public enum Trigger: Equatable, Sendable {
        case user  // "Check for Updates..."
        case daily  // Settings > Startup, off by default
    }

    /// Whether the daily check should ask GitHub now. Off (the default):
    /// never. On: at most once a day. A user click always checks.
    public static func shouldCheck(_ trigger: Trigger, dailyOptIn: Bool, lastCheck: Date?, now: Date = Date()) -> Bool {
        switch trigger {
        case .user: return true
        case .daily:
            guard dailyOptIn else { return false }
            guard let last = lastCheck else { return true }
            return now.timeIntervalSince(last) >= 24 * 3600 || now < last
        }
    }

    /// What the app does with a check's answer. The daily check only tells
    /// the user; it never downloads on its own.
    public enum Next: Equatable, Sendable {
        case askToDownload
        case notifyOnly
        case tellUser(String)
        case stayQuiet
    }

    public static func next(after outcome: Outcome, trigger: Trigger) -> Next {
        switch (outcome, trigger) {
        case (.available, .user): return .askToDownload
        case (.available, .daily): return .notifyOnly
        case (.upToDate(let m), .user), (.noBuild(let m), .user), (.failed(let m, _), .user), (.noKey(let m, _), .user):
            return .tellUser(m)
        case (.downloaded, _): return .askToDownload
        default: return .stayQuiet
        }
    }

    public enum InstallGate: Equatable, Sendable {
        case ready
        case waitForTask(String)
    }

    public static let stopTaskFirst = "Stop the current task first. Freefall restarts to install the update."

    /// Restarting stops the brain and the session: never while a task runs.
    public static func installGate(taskRunning: Bool) -> InstallGate {
        taskRunning ? .waitForTask(stopTaskFirst) : .ready
    }

    // MARK: - Running the brain

    /// Runs the updater command and returns its stdout. Progress lines on
    /// stderr go to `progress`. Kills it after `timeout`.
    public struct Runner {
        public var executable: String
        public var prefix: [String]  // interpreter flags or `uv run ... python`
        public var environment: [String: String]
        public init(executable: String, prefix: [String], environment: [String: String] = ProcessInfo.processInfo.environment) {
            self.executable = executable
            self.prefix = prefix
            self.environment = environment
        }

        /// From BrainLaunch's interpreter search: `-I` keeps the user's Python setup out.
        public init(command: BrainLaunch.Command, environment: [String: String] = ProcessInfo.processInfo.environment) {
            let python = command.arguments.prefix { $0 != "-m" }
            var flags = Array(python)
            if !flags.contains("-I") && command.arguments.first != "run" { flags.insert("-I", at: 0) }
            self.init(executable: command.executable, prefix: flags, environment: environment)
        }

        public func run(_ arguments: [String], timeout: TimeInterval,
                        progress: @escaping (Int64, Int64) -> Void = { _, _ in }) -> Data? {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: executable)
            p.arguments = prefix + arguments
            var env = environment
            env["PYTHONUNBUFFERED"] = "1"
            p.environment = env
            let out = Pipe(), err = Pipe()
            p.standardOutput = out
            p.standardError = err
            p.standardInput = FileHandle.nullDevice
            var collected = Data()
            let lock = NSLock()
            out.fileHandleForReading.readabilityHandler = { h in
                let d = PipeRead.available(h)  // never availableData: it raises on EAGAIN (#591)
                lock.lock(); collected.append(d); lock.unlock()
            }
            var pending = ""
            func lines(_ d: Data, flush: Bool) {
                lock.lock()
                pending += String(decoding: d, as: UTF8.self)
                if flush { pending += "\n" }
                var found: [(Int64, Int64)] = []
                while let nl = pending.firstIndex(of: "\n") {
                    let line = String(pending[..<nl])
                    pending = String(pending[pending.index(after: nl)...])
                    if let pr = UpdateCheck.progress(line) { found.append((pr.done, pr.total)) }
                }
                lock.unlock()
                for (d, t) in found { progress(d, t) }
            }
            err.fileHandleForReading.readabilityHandler = { h in lines(PipeRead.available(h), flush: false) }
            do { try p.run() } catch { return nil }
            let deadline = Date().addingTimeInterval(timeout)
            while p.isRunning && Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
            if p.isRunning { p.terminate(); p.waitUntilExit(); return nil }
            p.waitUntilExit()
            out.fileHandleForReading.readabilityHandler = nil
            err.fileHandleForReading.readabilityHandler = nil
            let rest = out.fileHandleForReading.readDataToEndOfFile()
            lines(err.fileHandleForReading.readDataToEndOfFile(), flush: true)
            lock.lock(); defer { lock.unlock() }
            return collected + rest
        }

        public func check(current: String, timeout: TimeInterval = 60) -> Outcome {
            guard let d = run(UpdateCheck.checkArguments(current: current), timeout: timeout) else {
                return .failed("The update check did not finish. Try again later.", releases: nil)
            }
            return UpdateCheck.parse(d, current: current)
        }

        public func download(current: String, to dir: String, timeout: TimeInterval = 1800,
                             progress: @escaping (Int64, Int64) -> Void = { _, _ in }) -> Outcome {
            guard let d = run(UpdateCheck.downloadArguments(current: current, to: dir), timeout: timeout,
                              progress: progress) else {
                return .failed("The download did not finish. Try again later.", releases: nil)
            }
            return UpdateCheck.parse(d, current: current)
        }
    }
}
