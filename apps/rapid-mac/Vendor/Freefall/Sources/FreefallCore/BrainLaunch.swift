import CryptoKit
import Foundation

/// Pure logic for starting the local brain from the app: which provider spec,
/// which keys, which command, and what to tell the user when it fails.
/// The process itself lives in FreefallClient/BrainProcess.swift.
public enum BrainLaunch {
    /// A provider the app offers, with the brain's vendor prefix and key name.
    public struct Provider: Equatable, Sendable {
        public let name: String  // shown in the UI and stored in UserDefaults
        public let vendor: String  // brain spec prefix
        public let keyAccount: String?  // Keychain account = env var name
        public let defaultModel: String
        public let keyHint: String  // where to get a key, plain words
        /// Replays a fixed script without looking at the screen: dry run only.
        public var scripted: Bool { vendor == "fake" }
        /// The model the brain runs for `value`: trimmed, or the default when blank.
        public func resolvedModel(_ value: String?) -> String {
            let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return trimmed.isEmpty ? defaultModel : trimmed
        }
    }

    /// What a change of provider, model or key does to a running setup.
    public enum SettingsChange: Equatable, Sendable {
        /// Nothing is connected (first run): the next connect uses the new settings.
        case nothing
        /// A brain someone else started: reopen the session (re-applies the mode; Demo = dry run).
        case reconnect
        /// The brain the app started: stop it and start it again with the new model and keys.
        case restart
    }

    public static func settingsChange(brainRunning: Bool, sessionOpen: Bool) -> SettingsChange {
        if brainRunning { return .restart }
        return sessionOpen ? .reconnect : .nothing
    }

    /// The mode a session really gets. The Demo model is always a dry run (its
    /// script would click and type blindly) or Guide (which never acts), and
    /// Drive needs consent.
    public static func effectiveMode(requested: InputMode, provider name: String, driveConsent: Bool) -> InputMode {
        if provider(named: name).scripted { return requested == .guide ? .guide : .dryRun }
        if requested == .drive && !driveConsent { return .background }
        return requested
    }

    public static let providers: [Provider] = [
        Provider(name: "OpenRouter", vendor: "openrouter", keyAccount: "OPENROUTER_API_KEY",
                 defaultModel: "openai/gpt-6.1-terra", keyHint: "One key for many models: openrouter.ai/keys"),
        Provider(name: "OpenAI", vendor: "openai", keyAccount: "OPENAI_API_KEY",
                 defaultModel: "gpt-6.1-terra", keyHint: "platform.openai.com/api-keys"),
        Provider(name: "Anthropic", vendor: "anthropic", keyAccount: "ANTHROPIC_API_KEY",
                 defaultModel: "claude-haiku-5-5", keyHint: "console.anthropic.com/settings/keys"),
        Provider(name: "Gemini", vendor: "gemini", keyAccount: "GEMINI_API_KEY",
                 defaultModel: "gemini-3.1-flash-lite", keyHint: "aistudio.google.com/apikey"),
        Provider(name: "DeepSeek", vendor: "deepseek", keyAccount: "DEEPSEEK_API_KEY",
                 defaultModel: "deepseek-flash", keyHint: "platform.deepseek.com/api_keys"),
        Provider(name: "Local", vendor: "ollama", keyAccount: nil,
                 defaultModel: "qwen3-vl:4b-instruct", keyHint: "Runs on this Mac with Ollama, no key needed"),
        Provider(name: ChatGPTPlan.providerName, vendor: "chatgpt", keyAccount: nil,
                 defaultModel: "default", keyHint: "Uses your own Codex CLI (codex login), no API key"),
        Provider(name: "Demo", vendor: "fake", keyAccount: nil,
                 defaultModel: "demo", keyHint: "A scripted model for a first look: no key, no network"),
    ]

    /// Every Keychain account the app can store (Settings > Models > API keys).
    public static var keyAccounts: [String] { providers.compactMap(\.keyAccount) }

    /// The accounts handed to the brain the app starts: the selected
    /// provider's key, the Live model's key, and the OpenAI key, which the
    /// brain uses for push-to-talk speech-to-text and the safety checker (it
    /// falls back to an offline checker without one). Other saved keys stay
    /// in the Keychain.
    public static func brainKeyAccounts(provider name: String, liveProvider: String) -> [String] {
        let liveVendor = liveProvider.split(separator: ":").first.map { $0.lowercased() } ?? ""
        let liveKey = ["gemini-live": "GEMINI_API_KEY", "gemini": "GEMINI_API_KEY", "gemini-duplex": "GEMINI_API_KEY",
                       "openai-realtime": "OPENAI_API_KEY", "realtime": "OPENAI_API_KEY",
                       "openai": "OPENAI_API_KEY"][liveVendor]
        var out: [String] = []
        for a in [provider(named: name).keyAccount, liveKey, "OPENAI_API_KEY"].compactMap({ $0 }) where !out.contains(a) {
            out.append(a)
        }
        return out
    }

    /// A model API key the app's own environment may carry (exported in a
    /// shell the app was opened from, or set with launchctl): any `*_API_KEY`
    /// and every Keychain account name, in any case (public #1220).
    static func isInheritedAPIKeyEnv(_ name: String) -> Bool {
        let upper = name.uppercased()
        return upper.hasSuffix("_API_KEY") || keyAccounts.contains(upper)
    }

    /// Environment for the brain the app starts: the app's own environment
    /// without inherited model API keys (public #1220: the app names only the
    /// companies whose key is saved in it, so only those keys may reach its
    /// brain), plus the Keychain keys (child process only; never arguments,
    /// files or the WebSocket), plus the key names (never values) so the brain
    /// can say where its key came from, plus the exit-with-app switch: the
    /// brain quits when the app closes its stdin, so a crashed app never
    /// leaves a brain with stale keys behind. A brain started by hand keeps
    /// its own environment; this is only the app's launch.
    public static func childEnvironment(base: [String: String], keys: [String: String],
                                        ownerToken: String? = nil) -> [String: String] {
        var env = base.filter { !isInheritedAPIKeyEnv($0.key) }
        env.removeValue(forKey: ownerTokenEnv)  // only the token made for this launch
        let given = keys.filter { !$0.value.isEmpty }
        for (k, v) in given { env[k] = v }
        if let ownerToken { env[ownerTokenEnv] = ownerToken }
        env["FREEFALL_APP_KEYS"] = given.keys.sorted().joined(separator: ",")
        env["FREEFALL_EXIT_WITH_APP"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        return env
    }

    /// The brain reads its owner token from here once at start and removes
    /// it from its environment (public #958).
    public static let ownerTokenEnv = "FREEFALL_OWNER_TOKEN"

    /// A fresh owner token for each brain the app starts: 32 random bytes
    /// as hex. The app sends it in session.create so the brain knows the
    /// session is the app that started it, the only client whose Drive
    /// consent, confirmations and Live provider count as the user's
    /// settings. Kept in memory only: never in arguments, files or logs.
    public static func newOwnerToken() -> String {
        var rng = SystemRandomNumberGenerator()  // the system CSPRNG
        return (0..<32).map { _ in String(format: "%02x", UInt8.random(in: 0...255, using: &rng)) }.joined()
    }

    /// Who signs an owner proof. The two labels keep the app's proof from
    /// being replayed as the brain's (src/freefall/server/__init__.py).
    public enum OwnerRole: String, Sendable {
        case app = "freefall owner app\n"
        case brain = "freefall owner brain\n"
    }

    /// hex HMAC-SHA256(token, role + nonce). The token never crosses the
    /// socket: the app sends a fresh nonce and its proof in session.create,
    /// and opens nothing to a brain whose session.created lacks the brain's.
    public static func ownerProof(token: String, role: OwnerRole, nonce: String) -> String {
        let mac = HMAC<SHA256>.authenticationCode(for: Data((role.rawValue + nonce).utf8),
                                                  using: SymmetricKey(data: Data(token.utf8)))
        return mac.map { String(format: "%02x", $0) }.joined()
    }

    /// What the app says when another program holds the port of the brain it
    /// would start. That program gets no session.
    public static func foreignListenerNote(url: String) -> String {
        let place = localEndpoint(url).map { "port \($0.port)" } ?? "the brain's port"
        return "A Freefall brain this app did not start is using \(place), so Freefall did not connect to it. "
            + "Quit that brain, or to use a brain you started yourself, turn off Start the brain automatically "
            + "in Settings > Brain."
    }

    /// The brain URL's port and the next `count` are all held by other programs.
    public static func portsTakenMessage(port: Int, count: Int) -> String {
        "Port \(port) and the next \(count) are used by other programs (not a Freefall brain), so Freefall's brain "
            + "could not start. Quit one of them (to see which: lsof -nP -iTCP:\(port) -sTCP:LISTEN), "
            + "or set another port in Settings > Brain."
    }

    /// What the app says when auto-start is on but the brain it started is
    /// not there to prove itself; it opens no session then.
    public static let ownBrainMissingNote = "The brain Freefall started is not running, so Freefall did not connect. Retry, "
        + "or to use a brain you started yourself, turn off Start the brain automatically in Settings > Brain."

    /// The brain's 1008 close when it refuses Drive from a client that did not
    /// start it (`server/session.py` `DRIVE_REFUSED`): a brain started by hand
    /// takes Drive only with `drive_allowed = true` in its own config. The
    /// brain is there; the popover says this instead of "Not reachable" (public #2862).
    public static func isDriveRefusal(_ reason: String) -> Bool {
        reason.hasPrefix("closed by the brain (1008): drive refused:")
            || reason.hasPrefix("closed (1008): drive refused:")
    }

    public static let driveRefusedNote = "This brain was started outside Freefall, so it does not take Drive from the app. "
        + "Background and Dry Run still work. For Drive, quit that brain and turn on Start the brain automatically "
        + "in Settings > Brain, or set drive_allowed = true in that brain's config and start it again."

    /// Constant-time comparison of two proofs.
    public static func proofsMatch(_ a: String, _ b: String) -> Bool {
        let x = Array(a.utf8), y = Array(b.utf8)
        guard x.count == y.count else { return false }
        return zip(x, y).reduce(UInt8(0)) { $0 | ($1.0 ^ $1.1) } == 0
    }

    /// In-memory fingerprint of the keys a brain was started with, so a
    /// changed key restarts it. Hasher is seeded per process; never persisted.
    public static func fingerprint(_ keys: [String: String]) -> Int {
        var h = Hasher()
        for (k, v) in keys.filter({ !$0.value.isEmpty }).sorted(by: { $0.key < $1.key }) {
            h.combine(k)
            h.combine(v)
        }
        return h.finalize()
    }

    /// Plain words when the app talks to a brain it did not start: keys saved
    /// in the app are not pushed to it.
    /// The URL is shown in its display form (`displayURL`): no user name,
    /// password, query or fragment, so a token in it never reaches the UI.
    /// A brain on another machine gets `remoteNote` first.
    public static func externalBrainNote(brainURL: String, provider name: String, keySaved: Bool) -> String {
        let p = provider(named: name)
        let url = URLComponents(string: brainURL.trimmingCharacters(in: .whitespacesAndNewlines))?.url
        var note = url.flatMap(remoteNote).map { $0 + " " } ?? ""
        note += "Using the brain already running at \(url.map(displayURL) ?? "the address in Settings > Brain")."
        if let account = p.keyAccount, keySaved {
            note += " Your \(p.name) key is saved in Freefall, but this brain was started outside the app and uses its own environment (\(account))."
        }
        return note
    }

    /// Auth schemes beyond Bearer and Basic (src/freefall/redact.py
    /// `_AUTH_SCHEMES`): after `Authorization:` the token is the word after
    /// the scheme.
    static let authSchemes = #"(?:Token|ApiKey|API-Key|OAuth|Digest|Negotiate|Hawk|Mutual|HOBA|MAC|HMAC|AWS4-HMAC-SHA256|SCRAM-SHA-[0-9]+)"#

    /// The same shapes as the brain's `redact.py` `_PATTERNS`, plus Groq
    /// (`gsk_`) and xAI (`xai-`) keys: (pattern, template, case-insensitive).
    static let redactPatterns: [(String, String, Bool)] = [
        (#"\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=\-]{6,}"#, "$1 [redacted]", true),
        (#"(authorization"?\s*[:=]\s*"?"# + authSchemes + #"\s+)[^\s"',;&}]{6,}"#, "$1[redacted]", true),
        (#"(authorization"?\s*[:=]\s*"?)(?!\s*(?:(?:Bearer|Basic)|"# + authSchemes + #")\b)[^\r\n"']+"#,
         "$1[redacted]", true),
        (#"([?&;](?:key|api[_-]?key|apikey|access[_-]?token|token|secret|sig|signature"#
            + #"|x-amz-signature|x-amz-security-token|x-amz-credential|x-goog-signature|x-goog-credential)=)"#
            + #"[^&\s"'<>]+"#, "$1[redacted]", true),
        (#"((?:x-goog-api-key|x-api-key|api[_-]?key|access[_-]?token|authorization)"?\s*[:=]\s*"?)"#
            + #"(?!Bearer\b|Basic\b|"# + authSchemes + #"\b)[^\s"',;&}]{6,}"#, "$1[redacted]", true),
        (#"(\b(?:signature|accountkey|sharedaccesskey|sharedaccesssignature)"?\s*=\s*"?)[^\s"',;&}]{6,}"#,
         "$1[redacted]", true),
        (#"\bsk-[A-Za-z0-9_\-]{8,}"#, "[redacted]", false),
        (#"\bgsk_[A-Za-z0-9]{16,}"#, "[redacted]", false),
        (#"\bxai-[A-Za-z0-9]{16,}"#, "[redacted]", false),
        (#"\bxox[abposr]-[A-Za-z0-9\-]{8,}"#, "[redacted]", false),
        (#"\bvck_[A-Za-z0-9_\-]{16,}"#, "[redacted]", false),
        (#"\bAIza[0-9A-Za-z_\-]{30,}"#, "[redacted]", false),
        (#"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}"#, "[redacted]", false),
    ]

    /// user:password@ in a URL (a proxy URL in a connection error): from the
    /// first "://" to the last "@" of the whitespace-free token, as the
    /// brain does (the password may hold "/" or "@"). The host stays.
    static func scrubURLCredentials(_ text: String) -> String {
        guard text.contains("://") else { return text }
        var out = ""
        var token = ""
        func flush() {
            if let scheme = token.range(of: "://"), let at = token.range(of: "@", options: .backwards),
               at.lowerBound > scheme.upperBound {
                out += token[..<scheme.upperBound] + "[redacted]" + token[at.lowerBound...]
            } else {
                out += token
            }
            token = ""
        }
        for ch in text {
            if ch.isWhitespace {
                flush()
                out.append(ch)
            } else {
                token.append(ch)
            }
        }
        flush()
        return out
    }

    /// Scrub key values and common token shapes from text shown in the UI or
    /// copied into a report. `secrets` are replaced longest first, so a key
    /// that starts with a shorter one never leaves its tail visible.
    public static func redact(_ text: String, secrets: [String]) -> String {
        var t = text
        for s in Set(secrets).filter({ $0.count >= 8 }).sorted(by: { $0.count > $1.count }) {
            t = t.replacingOccurrences(of: s, with: "[redacted]")
        }
        t = scrubURLCredentials(t)
        for (p, r, ci) in redactPatterns {
            t = t.replacingOccurrences(of: p, with: r, options: ci ? [.regularExpression, .caseInsensitive] : .regularExpression)
        }
        return t
    }

    /// Every Keychain account a key may be saved under: each provider's, the
    /// Live models' and any other the app stored (`stored`, read from the
    /// Keychain). A report scrubs them all: an older brain log may come from
    /// another provider than the one selected now.
    public static func everyKeyAccount(stored: [String]) -> [String] {
        var out: [String] = []
        let known = providers.compactMap(\.keyAccount) + ["GEMINI_API_KEY", "OPENAI_API_KEY"]
        for a in known + stored where !a.isEmpty && !out.contains(a) { out.append(a) }
        return out
    }

    public static func provider(named name: String) -> Provider {
        providers.first { $0.name.lowercased() == name.lowercased() } ?? providers[0]
    }

    /// What to run once before the Local model works: the exact `ollama pull`
    /// for the model that will be used (the default when the field is empty).
    /// Freefall never downloads it, so the onboarding names the command. A
    /// cloud tag is not on this Mac, and the hint says where it runs.
    public static func localPullHint(model: String) -> String {
        let m = model.trimmingCharacters(in: .whitespacesAndNewlines)
        let local = provider(named: "Local")
        let name = m.isEmpty ? local.defaultModel : m
        if Disclosure.isOllamaCloud(name) {
            // A cloud tag: Ollama on this Mac passes the requests on to its own servers.
            return "Ollama's cloud: \(name) runs on Ollama's servers, not on this Mac, so your screen goes there. "
                + "Install Ollama and sign in to it, then run ollama pull \(name) once in Terminal."
        }
        let size = name == local.defaultModel ? " (a 3.3 GB download)" : ""
        return "Ollama on this Mac. No key, no cloud. Install Ollama, then run ollama pull \(name) once in "
            + "Terminal\(size). Freefall never downloads it for you."
    }

    /// "OpenRouter" + "google/gemini-3.1-flash-lite" -> "openrouter:google/gemini-3.1-flash-lite".
    public static func spec(provider name: String, model: String) -> String {
        let p = provider(named: name)
        return "\(p.vendor):\(p.resolvedModel(model))"
    }

    /// Where a brain URL points. Screen frames go to that machine.
    public enum HostKind: Equatable, Sendable {
        /// This Mac: 127.0.0.0/8, ::1, localhost.
        case loopback
        /// A private address on the local network, typed as an IP literal
        /// (10/8, 172.16/12, 192.168/16, 169.254/16, fc00::/7, fe80::/10) or
        /// an mDNS name ending in `.local`. Any other name could resolve
        /// anywhere, so it counts as remote.
        case lan
        /// Anything else, including names that only look local.
        case remote
    }

    public static func hostKind(_ rawHost: String) -> HostKind {
        var host = rawHost.lowercased()
        if host.hasPrefix("[") && host.hasSuffix("]") { host = String(host.dropFirst().dropLast()) }
        if host.hasSuffix(".") { host = String(host.dropLast()) }
        if host == "localhost" || host == "::1" || host == "0:0:0:0:0:0:0:1" { return .loopback }
        if let o = ipv4Octets(host) {
            switch (o[0], o[1]) {
            case (127, _): return .loopback
            case (10, _), (192, 168), (169, 254): return .lan
            case (172, 16...31): return .lan
            default: return .remote
            }
        }
        if host.contains(":") {  // IPv6 literal (scope id allowed: fe80::1%en0)
            let head = host.split(separator: ":", omittingEmptySubsequences: false).first.map(String.init) ?? ""
            guard let first = UInt16(head.isEmpty ? "0" : head, radix: 16) else { return .remote }
            if first & 0xFE00 == 0xFC00 || first & 0xFFC0 == 0xFE80 { return .lan }
            return .remote
        }
        if host.hasSuffix(".local"), host.count > ".local".count,
           host.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "-" || $0 == "." }) { return .lan }
        return .remote
    }

    /// Strict dotted-quad only: shorthand forms such as `127.1` or
    /// `0x7f.0.0.1` are not read as addresses (they count as remote).
    static func ipv4Octets(_ host: String) -> [Int]? {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 4 else { return nil }
        var out: [Int] = []
        for p in parts {
            guard (1...3).contains(p.count), p.allSatisfy(\.isASCII), p.allSatisfy(\.isNumber),
                  let n = Int(p), n <= 255, p.count == 1 || p.first != "0" else { return nil }
            out.append(n)
        }
        return out
    }

    /// The outcome of checking a brain URL from Settings > Brain.
    public enum URLCheck: Equatable, Sendable {
        case ok(URL)
        /// Not an absolute ws:// or wss:// URL with a host.
        case invalid
        /// Plain ws:// to a LAN address the user has not allowed yet.
        case plainLANNotAllowed(host: String)
        /// Plain ws:// to an address outside this Mac and the local network.
        case plainRemote
    }

    /// Plain `ws` only to this Mac, or to the one LAN host the user allowed
    /// in Settings > Brain (`allowedLANHost`, compared case-insensitively).
    /// Everything else needs `wss`.
    public static func checkSessionURL(_ value: String, allowedLANHost: String? = nil) -> URLCheck {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let components = URLComponents(string: trimmed),
              let scheme = components.scheme?.lowercased(), ["ws", "wss"].contains(scheme),
              let host = components.host, !host.isEmpty,
              components.fragment == nil,
              components.port.map({ (1...65535).contains($0) }) ?? true,
              let url = components.url
        else { return .invalid }
        guard scheme == "ws" else { return .ok(url) }
        switch hostKind(host) {
        case .loopback:
            return .ok(url)
        case .lan:
            let allowed = allowedLANHost.map { $0.lowercased() == host.lowercased() } ?? false
            return allowed ? .ok(url) : .plainLANNotAllowed(host: host)
        case .remote:
            return .plainRemote
        }
    }

    /// An absolute WebSocket endpoint from the app's Brain settings, or nil
    /// when `checkSessionURL` refuses it.
    public static func sessionURL(_ value: String, allowedLANHost: String? = nil) -> URL? {
        if case .ok(let url) = checkSessionURL(value, allowedLANHost: allowedLANHost) { return url }
        return nil
    }

    /// Plain words for a refused brain URL. Never repeats the URL.
    public static func refusal(_ check: URLCheck) -> String? {
        switch check {
        case .ok: return nil
        case .invalid: return "Enter a valid ws:// or wss:// address in Settings > Brain."
        case .plainLANNotAllowed(let host):
            return "Plain ws:// sends your screen unencrypted. To use the brain at \(host) on your network, "
                + "allow it in Settings > Brain, or use wss://."
        case .plainRemote:
            return "Plain ws:// works only for this Mac or a local network address you allow. "
                + "Use wss:// for a brain on another machine."
        }
    }

    /// The URL as Freefall shows it: scheme, host, port and path only. User
    /// name, password, query (where tokens and keys usually go) and fragment
    /// are dropped.
    public static func displayURL(_ url: URL) -> String {
        guard var c = URLComponents(url: url, resolvingAgainstBaseURL: false) else { return "the brain" }
        c.user = nil
        c.password = nil
        c.query = nil
        c.fragment = nil
        return c.string ?? "the brain"
    }

    /// A visible note when frames leave this Mac; nil for loopback.
    public static func remoteNote(_ url: URL) -> String? {
        guard let host = url.host else { return nil }
        let place = url.port.map { "\(host):\($0)" } ?? host
        switch hostKind(host) {
        case .loopback:
            return nil
        case .lan:
            return "Your screen frames go to another machine on your network (\(place))."
        case .remote:
            return "Your screen frames go to another machine (\(place))."
        }
    }

    /// The parts of a brain URL that may hold a credential: user name,
    /// password, every query value, the fragment.
    public static func urlSecrets(_ url: URL) -> [String] {
        guard let c = URLComponents(url: url, resolvingAgainstBaseURL: false) else { return [] }
        var out = [c.user, c.password, c.fragment].compactMap { $0 }
        out += (c.queryItems ?? []).compactMap(\.value)
        out += [c.percentEncodedUser, c.percentEncodedPassword].compactMap { $0 }
        out += (c.percentEncodedQueryItems ?? []).compactMap(\.value)
        return out.filter { !$0.isEmpty }
    }

    /// Text about a connection (a close reason, an error) with the brain URL
    /// in its display form and every credential in it removed. Credential
    /// values of 4 or more characters are replaced wherever they appear; the
    /// usual token shapes go through `redact` as well.
    public static func scrub(_ text: String, url: URL) -> String {
        var t = text.replacingOccurrences(of: url.absoluteString, with: displayURL(url))
        for s in Set(urlSecrets(url)).sorted(by: { $0.count > $1.count }) where s.count >= 4 {
            t = t.replacingOccurrences(of: s, with: "[redacted]")
        }
        return redact(t, secrets: [])
    }

    /// Host and port when the brain URL points at this Mac (the only case the app starts a brain).
    public static func localEndpoint(_ urlString: String) -> (host: String, port: Int)? {
        guard let u = URL(string: urlString), let host = u.host?.lowercased(),
              ["127.0.0.1", "localhost", "::1"].contains(host) else { return nil }
        return (host == "localhost" ? "127.0.0.1" : host, u.port ?? 8765)
    }

    /// Where `make app` / `scripts/install.sh` recorded the brain.
    public struct Install: Codable, Equatable, Sendable {
        public var python: String?
        public var root: String?
        public init(python: String? = nil, root: String? = nil) {
            self.python = python
            self.root = root
        }
    }

    public struct Command: Equatable, Sendable {
        public var executable: String
        public var arguments: [String]
        /// True for the brain shipped inside Freefall.app (the DMG build).
        public var bundled = false
    }

    /// The brain shipped inside Freefall.app by scripts/build_dmg.sh: a
    /// relocatable CPython with the pinned brain in its site-packages.
    public static let bundledBrainDir = "Contents/Resources/brain"
    public static func bundledPython(bundlePath: String) -> String {
        bundlePath + "/" + bundledBrainDir + "/python/bin/python3"
    }

    /// Flags for the bundled interpreter: -I isolates it from the user's
    /// Python (no PYTHON* variables, user site-packages or current folder on
    /// the path), -B never writes bytecode into the signed bundle (it ships
    /// compiled), -u keeps the log unbuffered (-I ignores PYTHONUNBUFFERED).
    public static let bundledFlags = ["-I", "-B", "-u"]

    public enum LaunchError: Error, Equatable {
        case notInstalled
    }

    /// The repo root when the app runs from `<root>/app/build/Freefall.app`.
    public static func rootNextTo(bundlePath: String) -> String {
        URL(fileURLWithPath: bundlePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().path
    }

    /// Voice settings for the brain the app starts. `local` keeps the audio on
    /// this Mac: speech-to-text goes to a Whisper server on 127.0.0.1 (the
    /// brain refuses any other host). `language` is an ISO 639-1 code, "" =
    /// detect. Command and setting names stay English whatever it is.
    public struct Voice: Equatable, Sendable {
        public var local: Bool
        public var language: String
        /// A speech model the brain runs on this Mac (LocalSpeechModel id),
        /// "" = none. When set it is the speech-to-text, whatever `local` says.
        public var model: String
        public init(local: Bool = false, language: String = "", model: String = "") {
            self.local = local
            self.language = language
            self.model = model
        }

        public static let localSTT = "whisper-local"
        public static let localURL = "http://127.0.0.1:8178/v1"

        /// Shown in Settings > Voice; English names, codes as Whisper takes them.
        public static let languages: [(code: String, name: String)] = [
            ("", "Detect automatically"), ("en", "English"), ("es", "Spanish"), ("fr", "French"),
            ("de", "German"), ("pt", "Portuguese (Brazil)"), ("ar", "Arabic"), ("hi", "Hindi"),
            ("zh", "Chinese"), ("ja", "Japanese"), ("ko", "Korean"), ("ru", "Russian"),
        ]

        /// Extra `serve` arguments. Only known codes pass, so a stored value
        /// can never inject another flag.
        public var serveArguments: [String] {
            var out: [String] = []
            if let m = LocalSpeechModel.named(model) {
                out += ["--stt", m.id]  // a speech model the brain runs itself
            } else if local {
                out += ["--stt", Self.localSTT]
            }
            if Self.languages.contains(where: { $0.code == language && !$0.code.isEmpty }) {
                out += ["--stt-language", language]
            }
            return out
        }

        /// Whether the disclosure may say "your voice stays on this Mac" and
        /// leave out the Live model's company. The setting alone is not
        /// enough (a brain someone else started ignores it, and our own may
        /// not have restarted yet): true only when the connected brain
        /// reported local speech-to-text (`session.created.voice_local`).
        /// Before it reports, or for an older brain, false.
        public static func staysLocal(brainReported: Bool?) -> Bool { brainReported == true }
    }

    /// Pick the command: the brain bundled in the app (DMG build), then the
    /// recorded venv Python, then the venv next to the app, then `uv run` in
    /// the repo. `exists` is injected for tests. The model goes as
    /// `--app-provider`: a model the user's config file names for the same
    /// service wins over the app's default (public #1276).
    public static func command(install: Install?, bundlePath: String, uvCandidates: [String],
                               host: String, port: Int, providerSpec: String, extraArguments: [String] = [],
                               exists: (String) -> Bool) throws -> Command {
        let serve = ["-m", "freefall.cli", "serve", "--host", host, "--port", String(port), "--app-provider", providerSpec]
            + extraArguments
        return try pythonCommand(serve, install: install, bundlePath: bundlePath, uvCandidates: uvCandidates,
                                 exists: exists)
    }

    /// Any `freefall-client` subcommand (Settings > Voice runs `speech-model`), with the
    /// same Python as the brain: the one bundled in the app first.
    public static func tool(install: Install?, bundlePath: String, uvCandidates: [String], arguments: [String],
                            exists: (String) -> Bool) throws -> Command {
        try pythonCommand(["-m", "freefall.cli"] + arguments, install: install, bundlePath: bundlePath,
                          uvCandidates: uvCandidates, exists: exists)
    }

    /// The same interpreter search for any `python ARGS` (the updater runs
    /// `-m freefall.cli update ...` with it).
    public static func pythonCommand(_ pythonArguments: [String], install: Install?, bundlePath: String,
                                     uvCandidates: [String], exists: (String) -> Bool) throws -> Command {
        let cli = pythonArguments
        let bundled = bundledPython(bundlePath: bundlePath)
        if exists(bundled) {
            return Command(executable: bundled, arguments: bundledFlags + cli, bundled: true)
        }
        let nearRoot = rootNextTo(bundlePath: bundlePath)
        let roots = [install?.root, nearRoot].compactMap { $0 }.filter { exists($0 + "/pyproject.toml") }
        let pythons = [install?.python] + roots.map { $0 + "/.venv/bin/python" }
        if let py = pythons.compactMap({ $0 }).first(where: exists) {
            return Command(executable: py, arguments: cli)
        }
        if let root = roots.first, let uv = uvCandidates.first(where: exists) {
            return Command(executable: uv, arguments: ["run", "--quiet", "--project", root, "python"] + cli)
        }
        throw LaunchError.notInstalled
    }

    public static let notInstalledMessage =
        "Freefall could not find its brain. In the Freefall folder, run: make app"

    /// Turn the tail of the brain's log into one plain sentence. `bundled`:
    /// the brain shipped inside the app, so the fix is a fresh download, not
    /// `make app`.
    public static func explain(logTail: String, port: Int, bundled: Bool = false) -> String {
        let t = logTail
        if bundled && (t.contains("No module named") || t.contains("ModuleNotFoundError")
            || t.contains("Library not loaded") || t.contains("code signature")) {
            return "Freefall's built-in brain is damaged. Download Freefall again and replace the app."
        }
        if t.contains("No module named") || t.contains("ModuleNotFoundError") {
            return "The brain's Python setup is incomplete. In the Freefall folder, run: make app"
        }
        if t.contains("already in use") || t.contains("Address already in use") || t.contains("Errno 48") {
            return "Port \(port) is taken by another program. Quit it, or change the brain URL in Settings."
        }
        if t.contains("must be private") {
            return "The folder ~/.freefall is shared with other users. Run: chmod 700 ~/.freefall"
        }
        if t.contains("requires a different Python") || t.contains("SyntaxError") {
            return "The brain needs Python 3.11 or newer. Run: make app"
        }
        let last = t.split(separator: "\n").map { $0.trimmingCharacters(in: .whitespaces) }.last { !$0.isEmpty }
        if let last, !last.isEmpty {
            return "The brain stopped: \(last.prefix(160))"
        }
        return "The brain did not start. See ~/Library/Logs/Freefall/brain.log"
    }
}
