import Foundation

/// Pure logic for "is the selected model able to do real work, and if not,
/// what do we tell the user and what do we offer". The Demo model plans and
/// never acts; a user who lands on it (or on a provider with no key) must be
/// told so in plain words, with a one-click way to a model that works.
public enum ModelChoice {
    /// Shown wherever the Demo model is selected.
    public static let demoNotice =
        "This is the Demo model. It is a scripted demo: it shows a plan and where it would act, but it never clicks or types. Pick a real model to get work done."

    /// What the popover offers when the selected model cannot do real work.
    public struct Offer: Equatable, Sendable {
        /// The provider to switch to, nil when there is none ready: open Settings > Models.
        public var provider: String?
        /// The button.
        public var title: String
        /// One plain sentence above the button.
        public var note: String
        public init(provider: String?, title: String, note: String) {
            self.provider = provider
            self.title = title
            self.note = note
        }
    }

    /// True when the selected provider cannot do real work as it stands:
    /// the Demo model, or a provider whose key is not saved.
    public static func needsRealModel(provider name: String, keySaved: (String) -> Bool) -> Bool {
        let p = BrainLaunch.provider(named: name)
        if p.scripted { return true }
        if let account = p.keyAccount { return !keySaved(account) }
        return false
    }

    /// The offer for the selected provider, nil when it can already work.
    /// A Codex CLI signed in with ChatGPT comes first (no key to paste), then
    /// a provider whose key is already saved, then Settings.
    public static func offer(provider name: String, chatgpt: ChatGPTPlan.SignIn,
                             keySaved: (String) -> Bool) -> Offer? {
        guard needsRealModel(provider: name, keySaved: keySaved) else { return nil }
        let p = BrainLaunch.provider(named: name)
        let why = p.scripted ? demoNotice : "\(p.name) needs a key before it can work."
        if chatgpt.usable {
            return Offer(provider: ChatGPTPlan.providerName, title: "Use my ChatGPT plan",
                         note: why + " You are signed in to ChatGPT in the Codex CLI, so Freefall can use that plan with no API key.")
        }
        if let ready = BrainLaunch.providers.first(where: { q in q.keyAccount.map(keySaved) ?? false }) {
            return Offer(provider: ready.name, title: "Use \(ready.name)",
                         note: why + " Your \(ready.name) key is already saved.")
        }
        return Offer(provider: nil, title: "Pick a real model",
                     note: why + (p.scripted ? "" : " Paste it in Settings > Models, or pick another model."))
    }

    /// Saving a key while the Demo model is selected selects that key's
    /// provider: Demo never silently stays on after the user set up a real
    /// model. Any other selection is the user's own choice and is kept.
    // MARK: - The benchmark's best for the first provider that works

    /// The one default: OpenRouter on GPT-6.1 Terra (`openrouter:openai/gpt-6.1-terra`),
    /// the same as the brain's `Config.provider`.
    public static let defaultProvider = "OpenRouter"
    public static var defaultModel: String { preselectedModel(provider: defaultProvider) }
    public static var defaultSpec: String { BrainLaunch.spec(provider: defaultProvider, model: defaultModel) }

    /// The model a provider starts on when the user connects it: its shipped
    /// default when it has not failed a safety check, else its safe benchmark
    /// best overall.
    public static func preselectedModel(provider name: String, picks: ModelPicks = .shared) -> String {
        let p = BrainLaunch.provider(named: name)
        if !picks.unsafe(p.defaultModel) { return p.defaultModel }
        return picks.defaultModel(vendor: p.vendor, fallback: p.defaultModel)
    }

    /// Ollama model names that take images. Kept in step with
    /// `VISION_HINTS` in src/freefall/first_model.py.
    static let visionHints = ["qwen3-vl", "qwen2.5vl", "qwen3.5", "holo", "llava", "llama3.2-vision", "minicpm-v",
                              "moondream", "gemma3", "granite3.2-vision", "mistral-small3", "-vl", "vision"]

    /// A pulled Ollama model that can see the screen: the Local default when
    /// it is pulled, else the first that looks like a vision model. A cloud
    /// tag (`Disclosure.isOllamaCloud`) is never one: it runs on Ollama's servers.
    public static func visionModel(_ pulled: [String]) -> String? {
        let names = pulled.map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty && !Disclosure.isOllamaCloud($0) }
        let local = BrainLaunch.provider(named: "Local").defaultModel
        if names.contains(local) { return local }
        return names.first { n in visionHints.contains { n.lowercased().contains($0) } }
    }

    /// Providers with a key, in the Settings order.
    static var keyedProviders: [BrainLaunch.Provider] { BrainLaunch.providers.filter { $0.keyAccount != nil } }

    /// The model a new user starts on (same rule as first_model.pick):
    /// 1. Providers with a key whose benchmark best overall passed every
    ///    safety check, cheapest per task first.
    /// 2. The ChatGPT plan, when the Codex CLI is signed in with ChatGPT.
    /// 3. Any other provider with a key, in the Settings order, unless its
    ///    model failed a safety check in the benchmark (a Gemini key alone
    ///    never makes Gemini 3.1 Flash Lite the default).
    /// 4. Local (Ollama), when a vision model is already pulled.
    /// 5. The Demo model: no key, no network, dry run only.
    /// The disclosure names the chosen provider's company before anything is
    /// sent (AppState.connect waits for that consent).
    public static func firstWorking(keySaved: (String) -> Bool, chatgpt: ChatGPTPlan.SignIn,
                                    ollamaModels: [String], picks: ModelPicks = .shared) -> (provider: String, model: String) {
        let keyed = keyedProviders
        let measured = picks.measuredSafeOrder(vendors: keyed.map(\.vendor))
        for vendor in measured {
            if let p = keyed.first(where: { $0.vendor == vendor }), let account = p.keyAccount, keySaved(account) {
                return (p.name, preselectedModel(provider: p.name, picks: picks))
            }
        }
        if chatgpt.usable { return (ChatGPTPlan.providerName, BrainLaunch.provider(named: ChatGPTPlan.providerName).defaultModel) }
        for p in keyed where !measured.contains(p.vendor) {
            let model = preselectedModel(provider: p.name, picks: picks)
            if let account = p.keyAccount, keySaved(account), !picks.unsafe(model) { return (p.name, model) }
        }
        if let vision = visionModel(ollamaModels) { return ("Local", vision) }
        return ("Demo", BrainLaunch.provider(named: "Demo").defaultModel)
    }

    /// Whether `firstWorking` could still find a better model once the slow
    /// checks (Codex sign-in, Ollama's list) answer: anything below the ChatGPT plan.
    public static func mayImprove(provider name: String, picks: ModelPicks = .shared) -> Bool {
        let vendor = BrainLaunch.provider(named: name).vendor
        if name == ChatGPTPlan.providerName { return false }
        return !picks.measuredSafeOrder(vendors: keyedProviders.map(\.vendor)).contains(vendor)
    }

    public static func providerAfterSavingKey(current name: String, account: String) -> String? {
        guard BrainLaunch.provider(named: name).scripted else { return nil }
        return BrainLaunch.providers.first { $0.keyAccount == account }?.name
    }

    /// Turning "Use my ChatGPT plan" off restores the provider from before,
    /// but never the Demo model (the user already chose a real one).
    public static func providerAfterChatGPTOff(previous: String?) -> String {
        guard let previous, BrainLaunch.providers.contains(where: { $0.name == previous }),
              !BrainLaunch.provider(named: previous).scripted, previous != ChatGPTPlan.providerName
        else { return defaultProvider }
        return previous
    }
}
