import Foundation

/// What Freefall tells people about the data it sends, and to whom. Pure, so
/// the wording is tested and the same in onboarding, the popover and the
/// menu bar.
public enum Disclosure {
    /// The company that receives data for a brain vendor prefix; nil when
    /// nothing leaves the Mac (a local model, the scripted Demo).
    public static func company(vendor: String) -> String? {
        switch vendor.lowercased() {
        case "openrouter": return "OpenRouter"
        case "openai", "openai-responses", "openai-realtime", "realtime": return "OpenAI"
        case "openai-decisions", "decisions": return "OpenAI"  // the safety check's Decisions API
        case "chatgpt", "codex": return "OpenAI"  // ChatGPT plan: screenshots go to OpenAI through the Codex CLI
        case "anthropic", "claude": return "Anthropic"
        case "gemini", "google", "gemini-live", "gemini-duplex", "gemini-computer-use": return "Google"
        case "deepseek": return "DeepSeek"
        case "dashscope", "qwen", "qwen-omni": return "Alibaba Cloud"
        case "vercel": return "Vercel"
        case "groq": return "Groq"  // speech-to-text
        case "jev", "typesafe": return "TypeSafe"  // the Jev safety check
        case "liquid": return "Liquid AI"  // the Liquid done check (decide/liquid.py)
        default: return nil
        }
    }

    /// The company behind a routed model id (`google/gemini-3.1-flash-lite`
    /// on OpenRouter -> Google); nil when the prefix is unknown.
    public static func modelCompany(_ model: String) -> String? {
        guard let prefix = model.split(separator: "/").first, model.contains("/") else { return nil }
        switch prefix.lowercased() {
        case "google": return "Google"
        case "openai": return "OpenAI"
        case "anthropic": return "Anthropic"
        case "meta-llama", "meta": return "Meta"
        case "mistralai", "mistral": return "Mistral"
        case "qwen": return "Alibaba Cloud"
        case "x-ai", "xai": return "xAI"
        case "deepseek": return "DeepSeek"
        case "moonshotai": return "Moonshot AI"
        case "z-ai": return "Zhipu AI"
        case "amazon": return "Amazon"
        case "microsoft": return "Microsoft"
        case "cohere": return "Cohere"
        default: return nil
        }
    }

    /// The planner's recipient as people read it: "OpenAI", or for a router
    /// that passes the request on, "OpenRouter (Google model)".
    public static func plannerName(provider: String, model: String?) -> String? {
        guard let company = company(vendor: BrainLaunch.provider(named: provider).vendor) else { return nil }
        guard let model, let routed = modelCompany(model), routed != company else { return company }
        return "\(company) (\(routed) model)"
    }

    /// Plain-language planner line for the first-run consent sheet so users
    /// see the active model (GPT-6.1 Terra by default) before agreeing.
    public static func plannerModelLine(provider: String, model: String?) -> String {
        let p = BrainLaunch.provider(named: provider)
        let resolved = p.resolvedModel(model)
        if p.scripted {
            return "Model: Demo (scripted on this Mac; no frames are sent)."
        }
        let short = (resolved.split(separator: "/").last.map(String.init) ?? resolved).lowercased()
        let label = short == "gpt-6.1-terra" ? "GPT-6.1 Terra (\(resolved))" : resolved
        return "Model: \(label) via \(p.name)."
    }

    /// Brain specs that send nothing anywhere: the offline safety checks, the
    /// scripted fakes, push to talk turned off, the loopback Whisper server and
    /// the speech models the brain runs itself (audio/local_speech.py).
    private static let offlineSpecs: Set<String> = [
        "local", "heuristic", "none", "fake", "off", "whisper-local", "parakeet", "canary", "whisper",
    ]
    /// Servers the user runs: named only when their address is not loopback.
    private static let selfHosted: [String: String] = [
        "ollama": "Ollama", "lmstudio": "LM Studio", "vllm": "vLLM", "nemotron": "Nemotron", "openai-compatible": "model",
    ]

    /// Stands in for the speech-to-text of an older brain that reports its
    /// planner and checker but not `stt`: named, since it may leave the Mac.
    public static let unknownSpeechSpec = "unknown-speech-to-text"

    /// Who a brain spec sends data to (`session.created.provider`, `decider`
    /// or `stt`): "OpenAI", "OpenRouter (Google model)", "the vLLM server at
    /// gpu-box.lan". nil when it runs on this Mac (an offline check, a speech
    /// model the brain runs, a server at a loopback address). A vendor this
    /// list does not know is named by its own id, never left out.
    /// `baseURL`: a self-hosted vendor's address as the brain reads it.
    /// The specs a brain spec stands for: the two halves of a split decider
    /// (`split:<done-check spec>|<other spec>`, decide/split.py), else the
    /// spec itself. Each half is a decider of its own and gets the screen.
    public static func halves(_ spec: String?) -> [String] {
        guard let raw = spec?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return [] }
        let parts = raw.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
        guard parts.count == 2, parts[0].trimmingCharacters(in: .whitespaces).lowercased() == "split" else { return [raw] }
        return parts[1].split(separator: "|", omittingEmptySubsequences: false)
            .map { $0.trimmingCharacters(in: .whitespaces) }
    }

    public static func recipient(spec: String?, baseURL: (String) -> String? = { _ in nil }) -> String? {
        screenRecipient(spec: spec, baseURL: baseURL, screenLocal: true)
    }

    /// `recipient` for a job that gets the screen (the planner, the safety
    /// check). `screenLocal`: the brain's `session.created.screen_local`. A
    /// server the user runs counts as this Mac only when the brain says the
    /// screen stays on it and the address the app knows, if any, is loopback:
    /// the brain may read another address than the app (its own environment
    /// or config file). Anything else, unknown or unreadable, is named.
    public static func screenRecipient(spec: String?, baseURL: (String) -> String? = { _ in nil },
                                       screenLocal: Bool?) -> String? {
        guard let raw = spec?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
        if raw == unknownSpeechSpec { return "an unknown speech-to-text service" }
        let parts = raw.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
        let vendor = parts[0].trimmingCharacters(in: .whitespaces).lowercased()
        let rest = parts.count > 1 ? parts[1].trimmingCharacters(in: .whitespaces) : ""
        if offlineSpecs.contains(vendor) { return nil }
        if vendor == "structured" {  // structured:<provider spec>
            return screenRecipient(spec: rest, baseURL: baseURL, screenLocal: screenLocal)
        }
        if vendor == "jev" || vendor == "typesafe", rest.lowercased().hasPrefix("openrouter:") { return "OpenRouter" }
        if let label = selfHosted[vendor] {
            if isOllamaCloud(rest) { return ollamaCloud(rest) }
            if let named = remoteServer(baseURL: baseURL(vendor), label: label) { return named }
            // No address here, or a loopback one: the brain's word decides.
            return screenLocal == true ? nil : "the \(label) server set in the brain's config"
        }
        guard let company = company(vendor: vendor) else { return vendor }
        if let routed = modelCompany(rest), routed != company { return "\(company) (\(routed) model)" }
        return company
    }

    /// Who receives data while Freefall runs: the planner's company (with the
    /// model's company when a router forwards it), the Live model's (pass it
    /// only while Live is on), and OpenAI when its key is saved
    /// (push-to-talk speech-to-text and the safety check).
    /// `localBaseURL`: where the Local (Ollama) model runs. Only a loopback
    /// address keeps frames on this Mac; any other host is named.
    /// `voiceLocal`: the connected brain reported that speech-to-text runs on
    /// this Mac (`session.created.voice_local`). It refuses Live, so no voice
    /// goes to the Live model's company and it is not named. OpenAI stays
    /// named with its key saved: the safety check still uses it.
    /// `decider`: the brain's safety checker spec (`gemini-decision:...`),
    /// named by its company (`deciderCompany`).
    /// `brainSpecs`: the planner, safety check and speech-to-text the
    /// connected brain reported (`session.created`), named with `recipient`.
    /// A brain the app did not start can use other companies than the app's
    /// settings say (a key in the shell it was started from).
    /// `screenSpecs`: the planner and safety check among `brainSpecs`, the
    /// jobs that get the screen; a server of theirs counts as this Mac only
    /// when the brain also reported `screenLocal` true (`screenRecipient`).
    /// `brainURL`: where the brain itself runs, named with `brainRecipient`.
    public static func recipients(provider: String, model: String? = nil, liveProvider: String?, openAIKey: Bool,
                                  localBaseURL: String? = nil, voiceLocal: Bool = false,
                                  decider: String? = nil,
                                  brainSpecs: [String] = [], baseURL: (String) -> String? = { _ in nil },
                                  screenSpecs: [String] = [], screenLocal: Bool? = nil,
                                  brainURL: URL? = nil) -> [String] {
        var out: [String] = []
        func add(_ name: String?) { if let name, !out.contains(name) { out.append(name) } }
        add(plannerName(provider: provider, model: model))
        if BrainLaunch.provider(named: provider).vendor == "ollama" {
            add(localModelRecipient(model: model, baseURL: localBaseURL))
        }
        if !voiceLocal, let live = liveProvider, let vendor = live.split(separator: ":").first {
            add(company(vendor: String(vendor)))
        }
        halves(decider).forEach { add(deciderCompany($0)) }
        if openAIKey { add("OpenAI") }
        brainSpecs.flatMap { halves($0) }.forEach { add(recipient(spec: $0, baseURL: baseURL)) }
        // A split decider gets the screen in both halves: each is named, never "split".
        screenSpecs.flatMap { halves($0) }.forEach { add(screenRecipient(spec: $0, baseURL: baseURL, screenLocal: screenLocal)) }
        add(brainRecipient(brainURL))
        return out
    }

    /// The brain itself, when its address (Settings > Brain) is not on this
    /// Mac: the screen, voice and app text go to that computer before any
    /// model sees them, even when the model runs there too. The same words as
    /// the Windows and Linux clients (`brain_recipient`). nil for a loopback
    /// address; pass nil for one the app refuses to connect to.
    public static func brainRecipient(_ url: URL?) -> String? {
        guard let host = url?.host, !host.isEmpty, BrainLaunch.hostKind(host) != .loopback else { return nil }
        return "the brain at \(host)"
    }

    /// An Ollama cloud model (`gemma4:cloud`, `qwen3-vl:235b-cloud`): the
    /// Ollama server on this Mac passes its requests on to Ollama's servers,
    /// whatever its address. The brain's rule (safety/egress.py `_ollama_cloud`).
    public static func isOllamaCloud(_ model: String?) -> Bool {
        let m = (model ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return m.hasSuffix(":cloud") || m.hasSuffix("-cloud")
    }

    /// How a cloud model is named: "Ollama's cloud (gemma4:cloud)".
    static func ollamaCloud(_ model: String) -> String {
        "Ollama's cloud (\(model.trimmingCharacters(in: .whitespacesAndNewlines)))"
    }

    /// Who the Local model sends to: Ollama's cloud for a cloud model, its
    /// server when that is not on this Mac, else nil.
    public static func localModelRecipient(model: String?, baseURL: String?) -> String? {
        if let model, isOllamaCloud(model) { return ollamaCloud(model) }
        return localServer(baseURL: baseURL)
    }

    /// A self-hosted server off this Mac ("the vLLM server at gpu-box.lan");
    /// nil for no address (the brain's default, on this Mac) or a loopback one.
    static func remoteServer(baseURL: String?, label: String) -> String? {
        guard let raw = baseURL?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
        guard let host = URL(string: raw)?.host, !host.isEmpty else { return "the \(label) server at \(raw)" }
        return isLoopback(host: host) ? nil : "the \(label) server at \(host)"
    }

    /// The company a decider (the safety check, `decider` in the brain's
    /// config) sends the proposed action, the task and the newest frame to.
    /// nil for the offline and self-hosted checkers, and for OpenAI Decisions
    /// (the default): it runs only with the OpenAI key, which already names
    /// OpenAI. `structured:<provider>` is named by that provider's company.
    public static func deciderCompany(_ spec: String?) -> String? {
        guard let spec = spec?.trimmingCharacters(in: .whitespacesAndNewlines), !spec.isEmpty else { return nil }
        let parts = spec.split(separator: ":", maxSplits: 1).map(String.init)
        let vendor = parts[0].lowercased()
        let rest = parts.count > 1 ? parts[1] : ""
        switch vendor {
        case "gemini-decision", "gemini": return "Google"  // gemini:gemini-decision-2 too
        case "jev", "typesafe": return rest.hasPrefix("openrouter:") ? "OpenRouter" : "TypeSafe"
        case "liquid": return "Liquid AI"
        case "structured":
            guard let inner = rest.split(separator: ":").first else { return nil }
            return inner.lowercased() == "openai" ? nil : company(vendor: String(inner))
        default: return nil  // local, heuristic, none, fake, nemotron, openai and its aliases
        }
    }

    /// The decider the brain the app starts will use: FREEFALL_DECIDER,
    /// else the top-level `decider` in the brain's config file. nil when
    /// neither is set (the brain's default, OpenAI Decisions).
    public static func deciderSpec(env: [String: String], configText: String?) -> String? {
        if let v = env["FREEFALL_DECIDER"], !v.isEmpty { return v }
        return configValue(section: "", key: "decider", configText: configText)
    }

    /// One `key = "value"` of the brain's TOML config, in `section` ("" is the
    /// top level); a dotted `section.key` at the top level counts too.
    static func configValue(section wanted: String, key wantedKey: String, configText: String?) -> String? {
        guard let text = configText else { return nil }
        var section = ""
        for raw in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let line = raw.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false).first.map(String.init) ?? ""
            let t = line.trimmingCharacters(in: .whitespaces)
            if t.hasPrefix("[") { section = t.trimmingCharacters(in: CharacterSet(charactersIn: "[] ")); continue }
            guard let eq = t.firstIndex(of: "=") else { continue }
            let key = t[..<eq].trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "\"", with: "")
            let value = t[t.index(after: eq)...].trimmingCharacters(in: .whitespaces)
                .trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
            let dotted = wanted.isEmpty ? wantedKey : "\(wanted).\(wantedKey)"
            if (section == wanted && key == wantedKey) || (section.isEmpty && key == dotted) {
                return value.isEmpty ? nil : value
            }
        }
        return nil
    }

    /// True for localhost and loopback addresses (127.0.0.0/8, ::1), the same
    /// rule the brain uses; any other name may resolve off this Mac.
    public static func isLoopback(host: String) -> Bool {
        let h = host.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
        if h == "localhost" || h == "::1" || h == "0:0:0:0:0:0:0:1" { return true }
        let parts = h.split(separator: ".", omittingEmptySubsequences: false)
        return parts.count == 4 && parts[0] == "127" && parts.allSatisfy { UInt8($0) != nil }
    }

    /// The Local model's server when it is not on this Mac ("the Ollama
    /// server at gpu-box.lan"); nil for the default or a loopback address.
    public static func localServer(baseURL: String?) -> String? {
        remoteServer(baseURL: baseURL, label: "Ollama")
    }

    /// The Ollama base URL the brain the app starts will use: the
    /// FREEFALL_OLLAMA_BASE_URL variable, else `ollama` under
    /// `[base_urls]` (or `base_urls.ollama`) in the brain's config file.
    public static func ollamaBaseURL(env: [String: String], configText: String?) -> String? {
        baseURL(vendor: "ollama", env: env, configText: configText)
    }

    /// A vendor's base URL as the brain the app starts will read it
    /// (`Config.base_url_unchecked`): FREEFALL_<VENDOR>_BASE_URL, else
    /// `<vendor>` under `[base_urls]` (or `base_urls.<vendor>`) in the config
    /// file. nil when neither is set (the brain's default).
    public static func baseURL(vendor: String, env: [String: String], configText: String?) -> String? {
        let name = "FREEFALL_\(vendor.uppercased().replacingOccurrences(of: "-", with: "_"))_BASE_URL"
        if let v = env[name], !v.isEmpty { return v }
        return configValue(section: "base_urls", key: vendor, configText: configText)
    }

    /// "OpenAI", "OpenAI and Google", "OpenRouter, Google and OpenAI".
    public static func list(_ names: [String]) -> String {
        switch names.count {
        case 0: return ""
        case 1: return names[0]
        default: return names.dropLast().joined(separator: ", ") + " and " + names[names.count - 1]
        }
    }

    /// Formats the provider/model destination for the whole-screen disclosure.
    /// Keeps every recipient company named while surfacing the active model
    /// when a non-scripted provider is passed.
    public static func wholeScreenDestination(recipients: [String], provider: String? = nil, model: String? = nil) -> String {
        guard !recipients.isEmpty else { return "" }
        guard let provider else { return list(recipients) }
        let p = BrainLaunch.provider(named: provider)
        guard !p.scripted else { return list(recipients) }
        let resolved = p.resolvedModel(model)
        guard !resolved.isEmpty else { return list(recipients) }
        let planner = plannerName(provider: provider, model: model)
        var labeled = recipients
        if let planner, let idx = labeled.firstIndex(of: planner) {
            if let open = planner.firstIndex(of: "("), planner.hasSuffix(")") {
                let prefix = planner[..<open].trimmingCharacters(in: .whitespaces)
                let inner = planner[planner.index(after: open)..<planner.index(before: planner.endIndex)]
                labeled[idx] = "\(prefix) (\(inner), \(resolved))"
            } else {
                labeled[idx] = "\(planner) (\(resolved))"
            }
        }
        return list(labeled)
    }

    /// Explicit primary confirmation button label for the consent sheet and
    /// onboarding share step.
    public static func confirmButtonTitle(capture: CaptureMode) -> String {
        switch capture {
        case .screen: return "Share whole screen & keep going"
        case .app: return "Share this app & keep going"
        }
    }

    /// Secondary mode-switch button label on the consent sheet.
    public static func switchModeButtonTitle(capture: CaptureMode) -> String {
        switch capture {
        case .screen: return "Use Private mode (one app only)"
        case .app: return "Share whole screen instead"
        }
    }

    /// Plain note shown when Private mode is selected so users know multi-app
    /// tasks need whole-screen sharing.
    public static let privateModeMultiAppNote =
        "Private mode shares one app only — multi-app tasks need whole screen."

    /// The first-run screen, shown once before any frame is sent. With
    /// `voiceLocal`, speech becomes text on this Mac and the voice is not sent.
    /// With memory on (the default) it also says what memory sends.
    public static func firstRun(recipients: [String], voiceLocal: Bool = false, memoryOn: Bool = false,
                                provider: String? = nil, model: String? = nil) -> String {
        guard !recipients.isEmpty else {
            let base = "Freefall sees your whole screen — not just one page or window — on this Mac only so it can work across apps. It also reads the text and controls of the app you ask Freefall to use, even when another window covers it, and your voice, on this Mac only, while it is running."
            return memoryOn ? base + " " + memoryLocal : base
        }
        let dest = wholeScreenDestination(recipients: recipients, provider: provider, model: model)
        let base = voiceLocal
            ? "Freefall sees your whole screen — not just one page or window — and sends screenshots to \(dest) so it can work across apps. It also sends the text and controls of the app you ask Freefall to use, even when another window covers it, while it is running. Your voice stays on this Mac."
            : "Freefall sees your whole screen — not just one page or window — and sends screenshots to \(dest) so it can work across apps. It also sends the text and controls of the app you ask Freefall to use, even when another window covers it, and your voice, while it is running."
        return memoryOn ? base + " " + memorySent : base
    }

    static let voiceStays = "; your voice stays on this Mac"

    /// Push to talk's last speech path (FreefallClient/OnDeviceSpeech.swift),
    /// shown under the first-run text: it sends nothing, so it adds no company.
    public static let onDeviceSpeech =
        "If your speech setting cannot turn a push to talk into text, Apple's speech recognition does it on this Mac. Nothing is sent for that."

    /// Who receives per-app notes: the planner only (they go into its prompt),
    /// named as in `recipients`; for the Local model, its server when that is
    /// not on this Mac. nil: they stay on this Mac.
    public static func notesRecipient(provider: String, model: String?, localBaseURL: String?) -> String? {
        if BrainLaunch.provider(named: provider).vendor == "ollama" {
            return localModelRecipient(model: model, baseURL: localBaseURL)
        }
        return plannerName(provider: provider, model: model)
    }

    /// Per-app notes (Settings > Privacy), in "What leaves your Mac" and the notes section.
    public static func appNotesLine(recipient: String?) -> String {
        guard let recipient else {
            return "Notes for one app stay on this Mac: the model you picked runs here."
        }
        return "Notes for one app go to \(recipient) with requests while that app is the one Freefall works in or the one in front."
    }

    /// Memory (Settings > Privacy), when the model is remote.
    public static let memorySent = "Memory is on: your requests also carry a short list of your recent tasks and stated preferences, kept only on this Mac in ~/.freefall."
    /// Memory with a model on this Mac: nothing leaves it.
    public static let memoryLocal = "Memory is on: your recent tasks and stated preferences stay on this Mac in ~/.freefall."

    /// The first-run screen for the current setup. The Live model's company
    /// is named only while Live is on: with Live off nothing goes to it, so
    /// the Demo model with Live off and no OpenAI key stays on this Mac.
    /// Turning Live on later asks again with it named (`Consent`).
    public static func firstRun(provider: String, model: String?, liveProvider: String, liveOn: Bool,
                                openAIKey: Bool, localBaseURL: String? = nil, voiceLocal: Bool = false,
                                memoryOn: Bool = false, decider: String? = nil) -> String {
        firstRun(recipients: recipients(provider: provider, model: model, liveProvider: liveOn ? liveProvider : nil,
                                        openAIKey: openAIKey, localBaseURL: localBaseURL, voiceLocal: voiceLocal,
                                        decider: decider),
                 voiceLocal: voiceLocal, memoryOn: memoryOn, provider: provider, model: model)
    }

    /// What the user agreed to: the set of companies named in the disclosure
    /// they accepted (nil before the first acceptance). Turning Live on or
    /// switching the model can add a company; nothing goes to it until the
    /// user accepts a disclosure that names it.
    /// What the disclosure's text covers, as a version. 1: the screen and the
    /// voice. 2: also the text and controls of the app you ask Freefall to
    /// use, even when another window covers it (whole-screen element tables).
    /// An acceptance of an older scope is asked once more; until the new one
    /// is accepted no covered-window text is sent.
    public static let consentScope = 2

    public struct Consent: Equatable, Sendable {
        public private(set) var accepted: Set<String>?
        /// The disclosure scope the user accepted (`consentScope` for an acceptance made now).
        public private(set) var scope: Int

        public init(accepted: Set<String>? = nil, scope: Int = Disclosure.consentScope) {
            self.accepted = accepted
            self.scope = scope
        }

        /// Accepted, and the acceptance covers what the disclosure says now.
        public var coversScope: Bool { accepted != nil && scope >= Disclosure.consentScope }

        /// Accepted before the disclosure's scope widened: asked once more.
        public var acceptedNarrowerScope: Bool { accepted != nil && scope < Disclosure.consentScope }

        /// Companies in `recipients` not accepted yet (all of them before the
        /// first acceptance), in the order given.
        public func unaccepted(_ recipients: [String]) -> [String] {
            recipients.filter { !(accepted ?? []).contains($0) }
        }

        /// True when the disclosure was accepted once and covers everyone in
        /// `recipients`. An empty list (everything stays on this Mac) still
        /// needs the first acceptance.
        public func covers(_ recipients: [String]) -> Bool {
            accepted != nil && unaccepted(recipients).isEmpty
        }

        /// "I understand": the accepted set grows to include `recipients`.
        public mutating func accept(_ recipients: [String]) {
            accepted = (accepted ?? []).union(recipients)
            scope = Disclosure.consentScope  // the text shown now
        }

        /// The stored form (sorted names), nil before the first acceptance.
        public var stored: [String]? { accepted.map { $0.sorted() } }

        /// From UserDefaults. `legacyAccepted` is the old plain flag: an
        /// install that accepted before the set existed agreed to what that
        /// screen named, `legacyRecipients`. `scope` is the stored scope; an
        /// acceptance stored before scopes existed is scope 1.
        public static func load(stored: [String]?, legacyAccepted: Bool, legacyRecipients: () -> [String],
                                scope: Int? = nil) -> Consent {
            if let stored { return Consent(accepted: Set(stored), scope: scope ?? 1) }
            return legacyAccepted ? Consent(accepted: Set(legacyRecipients()), scope: 1) : Consent()
        }
    }

    /// The extra line when the disclosure is shown again: who is new.
    public static func newRecipientsLine(_ new: [String]) -> String? {
        new.isEmpty ? nil : "New since you last agreed: \(list(new))."
    }

    /// The line under it, next to the Private mode switch: plain disclosure of
    /// full-screen default with a live indicator and Private mode as opt-in.
    public static let privateModeHint =
        "Full screen is shared by default with a live menu-bar indicator. Private mode (opt-in) sends only the windows of one app you pick — multi-app tasks need full screen."

    /// Only the voice leaves this Mac: the brain reported that frames and app
    /// text do not (`session.created.screen_local`), and the one name listed is
    /// the speech-to-text company. False whenever anything else could go out or
    /// is not known: Live, replies read by the cloud voice, an older brain, or
    /// another company in the settings (public #2045).
    public static func onlyVoiceLeaves(recipients: [String], stt: String?, screenLocal: Bool?, live: Bool, cloudReplies: Bool,
                                       baseURL: (String) -> String? = { _ in nil }) -> Bool {
        guard screenLocal == true, !live, !cloudReplies, let speech = recipient(spec: stt, baseURL: baseURL) else { return false }
        return recipients == [speech]
    }

    /// The menu-bar line. While Freefall works on something (a task, push to
    /// talk, Live): "Whole screen → OpenAI", "Safari → OpenAI, Google". While idle
    /// frames stay with the brain on this Mac until you ask: "Shared with
    /// OpenAI when you ask". `voiceOnly` (`onlyVoiceLeaves`): "Voice → OpenAI".
    public static func menuBarTitle(capture: CaptureMode, targetApp: String?, recipients: [String], active: Bool = true,
                                    voiceOnly: Bool = false) -> String {
        let app = targetApp.flatMap { $0.isEmpty ? nil : $0 }
        if capture == .app && app == nil { return "Private: no app picked" }
        if recipients.isEmpty { return "Stays on this Mac" }
        if voiceOnly {
            return active ? "Voice → \(recipients.joined(separator: ", "))" : "Voice shared with \(list(recipients)) when you talk"
        }
        guard active else { return "Shared with \(list(recipients)) when you ask" }
        return "\(capture == .screen ? "Whole screen" : app ?? "") → \(recipients.joined(separator: ", "))"
    }

    /// The indicator sentence (tooltip, popover, Settings): what is sent, and
    /// to whom; while idle, that it is shared only when you ask.
    public static func indicator(capture: CaptureMode, targetApp: String?, recipients: [String], active: Bool = true,
                                 voiceLocal: Bool = false, voiceOnly: Bool = false) -> String {
        let stays = voiceLocal ? voiceStays : ""
        switch capture {
        case .screen:
            if recipients.isEmpty { return "Your whole screen, voice and app text stay on this Mac" }
            if voiceOnly {
                return active ? "Sending your voice to \(list(recipients)); your screen and app text stay on this Mac"
                    : "Your voice is shared with \(list(recipients)) when you talk; your screen and app text stay on this Mac"
            }
            if voiceLocal {
                return active ? "Freefall is sharing your whole screen and app text with \(list(recipients))\(stays)"
                    : "Shared with \(list(recipients)) when you ask: your whole screen and app text\(stays)"
            }
            return active ? "Freefall is sharing your whole screen, voice and app text with \(list(recipients))"
                : "Shared with \(list(recipients)) when you ask: your whole screen, voice and app text"
        case .app:
            guard let app = targetApp, !app.isEmpty else { return "Private mode: pick an app to share in Settings" }
            if recipients.isEmpty { return "Private: only \(app), and it stays on this Mac" }
            if voiceOnly {
                return active ? "Private: only \(app), and it stays on this Mac; sending your voice to \(list(recipients))"
                    : "Private: only \(app), and it stays on this Mac; your voice is shared with \(list(recipients)) when you talk"
            }
            return active ? "Private: sending only \(app) to \(list(recipients))\(stays)"
                : "Private: \(app) only, shared with \(list(recipients)) when you ask\(stays)"
        }
    }
}
