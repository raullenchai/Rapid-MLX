import Darwin
import Foundation
import FreefallClient
import FreefallCore

/// Target model endpoint routed into the vendored MIT Freefall visual Brain.
enum FreefallBrainTarget: Equatable, Sendable {
    /// Rapid Cloud (`quicksilverpro.io`), default fast & high-accuracy visual brain.
    case rapidCloud(modelID: String, baseURL: URL, apiKey: String, reasoningEffort: String? = nil)
    /// Local Rapid-MLX resident VLM on loopback (`127.0.0.1`), 100% private on this Mac.
    case localMLX(modelAlias: String, port: Int, bearer: String, coordinateSpace: String? = nil)
    /// Scripted offline dry-run demo model (tests / diagnostics).
    case demo

    var providerSpec: String {
        switch self {
        case .rapidCloud(let modelID, _, _, _):
            return "openai-compatible:\(modelID)"
        case .localMLX(let alias, _, _, _):
            return "openai-compatible:\(alias)"
        case .demo:
            return "fake:demo"
        }
    }

    /// Hybrid Freefall decider: 0 ms offline `local` safety gate on every action
    /// (paying, sending, deleting, passwords) paired with `structured:<provider>`
    /// vision verification for final `step_done` checks so finished tasks never
    /// end in a false "unverified" error.
    var deciderSpec: String {
        switch self {
        case .rapidCloud, .localMLX:
            return "split:structured:\(providerSpec)|local"
        case .demo:
            return "local"
        }
    }

    /// Infers Freefall's coordinate space (`norm1000` vs `auto`) from both the
    /// local alias and its underlying Hugging Face repo so custom aliases like
    /// `local-9b` -> `mlx-community/Qwen3.5-9B-8bit` and Gemma-4 VLMs ground on
    /// the exact 0–1000 grid they emit.
    static func inferredCoordinateSpace(alias: String, hfRepo: String?) -> String? {
        let candidates = [alias, hfRepo ?? ""].map { $0.lowercased() }
        for text in candidates where !text.isEmpty {
            let leaf = text.split(separator: "/").last.map(String.init) ?? text
            if leaf.contains("qwen3-vl")
                || leaf.contains("qwen3.5")
                || leaf.contains("qwen3.6")
                || leaf.contains("gemma-4")
                || leaf.contains("gemma4")
                || leaf.contains("holo3")
                || leaf.contains("holo-3")
                || text.contains("gemini") {
                return "norm1000"
            }
        }
        return nil
    }

    var isLocalPrivate: Bool {
        switch self {
        case .rapidCloud: return false
        case .localMLX, .demo: return true
        }
    }

    /// Keychain / ephemeral secrets & provider overrides passed exclusively in
    /// the child process environment (never CLI arguments, logs, or disk).
    func childKeys() -> [String: String] {
        switch self {
        case .rapidCloud(_, let baseURL, let apiKey, let reasoningEffort):
            let cleanBase = baseURL.absoluteString.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
            var env = [
                "FREEFALL_OPENAI_COMPATIBLE_BASE_URL": cleanBase,
                "OPENAI_COMPATIBLE_API_KEY": apiKey,
                "FREEFALL_DECIDER": deciderSpec,
                "FREEFALL_GATE_PROFILE": "floor",
                "FREEFALL_STT": "off",
                // Default-reasoning Rapid Cloud models (e.g. GPT-6 Luna, Claude 5.6,
                // Gemini 4, Qwen4) share max_tokens between reasoning and visible
                // commands. Match Freefall's native providers (600 + 2048 headroom)
                // so turns never truncate inside thinking; unused tokens cost $0.
                "FREEFALL_MAX_TOKENS": "2648",
            ]
            if let reasoningEffort, !reasoningEffort.isEmpty {
                env["FREEFALL_REASONING_EFFORT"] = reasoningEffort
            }
            return env
        case .localMLX(_, let port, let bearer, let coordinateSpace):
            var env = [
                "FREEFALL_OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:\(port)/v1",
                // Disable thinking tokens on local Qwen3.5 / hybrid VLMs so
                // commands stream immediately instead of burning hundreds of
                // <think> tokens per frame.
                "FREEFALL_REASONING_EFFORT": "none",
                "FREEFALL_DECIDER": deciderSpec,
                "FREEFALL_GATE_PROFILE": "floor",
                "FREEFALL_STT": "off",
                // Local single-GPU MLX optimizations (benchmarked on Studio):
                // 1024px cuts vision prefill ~30% with equal/better grounding,
                // and skipping concurrent per-turn early_done prevents GPU
                // contention & KV prefix cache eviction while keeping final
                // visual step_done verification intact.
                "FREEFALL_MAX_EDGE": "1024",
                "FREEFALL_EARLY_DONE": "0",
            ]
            if let coordinateSpace, !coordinateSpace.isEmpty {
                env["FREEFALL_COORDINATE_SPACE"] = coordinateSpace
            }
            if !bearer.isEmpty {
                env["OPENAI_COMPATIBLE_API_KEY"] = bearer
            }
            return env
        case .demo:
            return [
                "FREEFALL_DECIDER": deciderSpec,
                "FREEFALL_GATE_PROFILE": "floor",
                "FREEFALL_STT": "off",
            ]
        }
    }

    /// Sensitive credential strings only (for log redaction without masking config numbers/flags).
    var secretValues: [String] {
        switch self {
        case .rapidCloud(_, _, let apiKey, _):
            return apiKey.isEmpty ? [] : [apiKey]
        case .localMLX(_, _, let bearer, _):
            return bearer.isEmpty ? [] : [bearer]
        case .demo:
            return []
        }
    }

    /// In-memory identity fingerprint used to decide when the running brain
    /// process must restart for a changed model, endpoint, or credential.
    var launchFingerprint: Int {
        var hasher = Hasher()
        hasher.combine(providerSpec)
        hasher.combine(BrainLaunch.fingerprint(childKeys()))
        return hasher.finalize()
    }
}

/// Errors raised when Rapid cannot start the embedded Freefall Brain sidecar.
enum FreefallBrainError: LocalizedError, Equatable, Sendable {
    case runtimeMissing
    case portsExhausted(Int)
    case failedToStart(String)

    var errorDescription: String? {
        switch self {
        case .runtimeMissing:
            return String(localized: "Rapid's embedded Python runtime for Computer Use could not be found. Reinstall or rebuild Rapid-MLX Desktop.")
        case .portsExhausted(let port):
            return String(localized: "Could not find a free local port near \(port) for the Computer Use brain.")
        case .failedToStart(let detail):
            return detail
        }
    }
}

/// Owns the embedded Freefall Python Brain child process (`rapid_mlx.cua.freefall_brain`).
///
/// The brain runs purely on loopback (`127.0.0.1`) with an ephemeral HMAC
/// `FREEFALL_OWNER_TOKEN` proved mutually during `session.create` so no other
/// local process can use the user's cloud/local credentials or steer the Mac.
/// Keeping the stdin pipe open (`FREEFALL_EXIT_WITH_APP=1`) guarantees the
/// child exits automatically if Rapid crashes or quits.
@MainActor
final class FreefallBrainManager {
    struct Endpoint: Equatable, Sendable {
        let url: URL
        let port: Int
        let ownerToken: String
    }

    struct RuntimePaths: Equatable, Sendable {
        let pythonExecutable: URL
        let pythonHome: URL?
        let sitePackages: [URL]
    }

    static let defaultBasePort = 18765
    static let fallbackPortSpan = 20

    private var process: Process?
    private var stdinPipe: Pipe?
    private var activeEndpoint: Endpoint?
    private var activeFingerprint: Int?
    private var activeSecrets: [String] = []
    private let runtimeResolver: () -> RuntimePaths?
    private let logURL: URL

    init(
        runtimeResolver: @escaping () -> RuntimePaths? = { FreefallBrainManager.locateRuntime() },
        logURL: URL = FreefallBrainManager.defaultLogURL
    ) {
        self.runtimeResolver = runtimeResolver
        self.logURL = logURL
    }

    var isRunning: Bool {
        process?.isRunning == true
    }

    static var defaultLogURL: URL {
        let dir = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Logs/Rapid-MLX", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir.appendingPathComponent("freefall-brain.log")
    }

    /// Resolves Rapid's bundled Python 3.12 runtime inside `Rapid-MLX Desktop.app`,
    /// falling back cleanly to `RAPID_MLX_PYTHON` or a source-tree `.venv` for
    /// `swift run` / developer testing.
    static func locateRuntime(
        bundleURL: URL = Bundle.main.bundleURL,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> RuntimePaths? {
        let fm = FileManager.default
        let bundledRoot = bundleURL
            .appendingPathComponent("Contents/Resources/rapid-mlx", isDirectory: true)
        let bundledPython = bundledRoot
            .appendingPathComponent("python/bin/python3.12", isDirectory: false)
        let bundledSite = bundledRoot
            .appendingPathComponent("site-packages", isDirectory: true)
        if fm.isExecutableFile(atPath: bundledPython.path),
           fm.fileExists(atPath: bundledSite.path) {
            return RuntimePaths(
                pythonExecutable: bundledPython,
                pythonHome: bundledRoot.appendingPathComponent("python", isDirectory: true),
                sitePackages: [bundledSite]
            )
        }

        if let explicit = environment["RAPID_MLX_PYTHON"],
           !explicit.isEmpty,
           fm.isExecutableFile(atPath: explicit) {
            let repoPaths = environment["RAPID_MLX_REPO_ROOT"].map { [URL(fileURLWithPath: $0)] } ?? []
            return RuntimePaths(
                pythonExecutable: URL(fileURLWithPath: explicit),
                pythonHome: nil,
                sitePackages: repoPaths
            )
        }

        return nil
    }

    /// Builds exact launch arguments for `rapid_mlx.cua.freefall_brain`.
    nonisolated static func launchArguments(
        host: String = "127.0.0.1",
        port: Int,
        target: FreefallBrainTarget,
        usesBundledPython: Bool
    ) -> [String] {
        var args: [String] = []
        if usesBundledPython {
            args += ["-P", "-u", "-s"]
        } else {
            args += ["-u"]
        }
        args += [
            "-m", "rapid_mlx.cua.freefall_brain",
            "serve",
            "--host", host,
            "--port", String(port),
            "--provider", target.providerSpec,
            "--decider", target.deciderSpec,
            "--stt", "off",
        ]
        return args
    }

    /// Builds the child environment, stripping inherited API keys and passing
    /// only the active target's ephemeral credentials plus HMAC owner token.
    nonisolated static func childEnvironment(
        runtime: RuntimePaths,
        target: FreefallBrainTarget,
        ownerToken: String,
        baseEnvironment: [String: String] = ProcessInfo.processInfo.environment
    ) -> [String: String] {
        var env = BrainLaunch.childEnvironment(
            base: baseEnvironment,
            keys: target.childKeys(),
            ownerToken: ownerToken
        )
        if let pythonHome = runtime.pythonHome {
            env["PYTHONHOME"] = pythonHome.path
            env["PYTHONNOUSERSITE"] = "1"
            env["PYTHONSAFEPATH"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONSTARTUP"] = ""
        }
        if !runtime.sitePackages.isEmpty {
            let joined = runtime.sitePackages.map(\.path).joined(separator: ":")
            if let existing = env["PYTHONPATH"], !existing.isEmpty, runtime.pythonHome == nil {
                env["PYTHONPATH"] = "\(joined):\(existing)"
            } else {
                env["PYTHONPATH"] = joined
            }
        }
        // Keep Freefall's local state isolated inside Rapid's HOME-aware Application Support.
        let dataDir = ApplicationSupportLocator.applicationSupportRoot(environment: baseEnvironment)
            .appendingPathComponent("freefall", isDirectory: true)
        try? FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
        env["FREEFALL_DATA_DIR"] = dataDir.path
        return env
    }

    /// Ensures a brain serving `target` is listening on loopback, restarting
    /// cleanly whenever the selected model, provider, or credential changes.
    func ensureRunning(for target: FreefallBrainTarget) async throws -> Endpoint {
        let fingerprint = target.launchFingerprint
        if let endpoint = activeEndpoint,
           activeFingerprint == fingerprint,
           isRunning,
           BrainProcess.listening(host: "127.0.0.1", port: endpoint.port) {
            return endpoint
        }

        stopSync()

        guard let runtime = runtimeResolver() else {
            throw FreefallBrainError.runtimeMissing
        }
        guard let port = pickFreePort() else {
            throw FreefallBrainError.portsExhausted(Self.defaultBasePort)
        }

        let token = BrainLaunch.newOwnerToken()
        let args = Self.launchArguments(
            port: port,
            target: target,
            usesBundledPython: runtime.pythonHome != nil
        )
        let env = Self.childEnvironment(runtime: runtime, target: target, ownerToken: token)

        BrainLogs.rotate(logURL)
        let proc = Process()
        proc.executableURL = runtime.pythonExecutable
        proc.arguments = args
        proc.environment = env
        if let handle = try? FileHandle(forWritingTo: logURL) {
            proc.standardOutput = handle
            proc.standardError = handle
        }
        let pipe = Pipe()
        proc.standardInput = pipe

        do {
            try proc.run()
        } catch {
            throw FreefallBrainError.failedToStart(
                String(localized: "Could not start the Computer Use brain: \(error.localizedDescription)")
            )
        }

        self.process = proc
        self.stdinPipe = pipe
        self.activeFingerprint = fingerprint
        self.activeSecrets = target.secretValues

        let deadline = Date().addingTimeInterval(15)
        while Date() < deadline {
            if BrainProcess.listening(host: "127.0.0.1", port: port) {
                let wsURL = URL(string: "ws://127.0.0.1:\(port)/v1/session")!
                let endpoint = Endpoint(url: wsURL, port: port, ownerToken: token)
                self.activeEndpoint = endpoint
                return endpoint
            }
            if !proc.isRunning {
                break
            }
            try await Task.sleep(for: .milliseconds(100))
        }

        let tail = redactedLogTail()
        stopSync()
        let message = tail.isEmpty
            ? String(localized: "The Computer Use brain exited before becoming ready on port \(port).")
            : String(localized: "The Computer Use brain failed to start: \(tail)")
        throw FreefallBrainError.failedToStart(message)
    }

    func beginShutdown() {
        guard let proc = process, proc.isRunning else { return }
        proc.terminate()
    }

    func stopSync() {
        defer {
            try? stdinPipe?.fileHandleForWriting.close()
            stdinPipe = nil
            process = nil
            activeEndpoint = nil
            activeFingerprint = nil
            activeSecrets = []
        }
        guard let proc = process else { return }
        if proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(2.5)
            while proc.isRunning, Date() < deadline {
                Thread.sleep(forTimeInterval: 0.05)
            }
            if proc.isRunning {
                kill(proc.processIdentifier, SIGKILL)
            }
        }
    }

    private func pickFreePort() -> Int? {
        for offset in 0..<Self.fallbackPortSpan {
            let candidate = Self.defaultBasePort + offset
            if !BrainProcess.listening(host: "127.0.0.1", port: candidate) {
                return candidate
            }
        }
        return nil
    }

    private func redactedLogTail(bytes: Int = 600) -> String {
        guard let data = try? Data(contentsOf: logURL) else { return "" }
        let raw = String(decoding: data.suffix(bytes), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else { return "" }
        return BrainLaunch.redact(raw, secrets: activeSecrets)
    }
}
