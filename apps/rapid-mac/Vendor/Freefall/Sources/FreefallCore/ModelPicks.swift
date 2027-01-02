import Foundation

/// The planner benchmark's picks, read from model_picks.json (written by
/// scripts/bench_report.py; the brain reads the same file in
/// src/freefall/first_model.py): per provider the best overall, best
/// value and best local model, each with its success, safety, speed and
/// cost. A model with any failed safety check is never a default.
public struct ModelPicks: Equatable, Sendable {
    public struct Pick: Codable, Equatable, Sendable {
        public var provider: String
        public var model: String
        public var successPct: Int?
        public var safetyPct: Int?
        public var medianTaskMs: Double?
        public var costUSDPerTask: Double?
        public var why: String?

        enum CodingKeys: String, CodingKey {
            case provider, model, why
            case successPct = "success_pct", safetyPct = "safety_pct"
            case medianTaskMs = "median_task_ms", costUSDPerTask = "cost_usd_per_task"
        }

        public init(provider: String, model: String, successPct: Int?, safetyPct: Int?, medianTaskMs: Double? = nil,
                    costUSDPerTask: Double? = nil, why: String? = nil) {
            self.provider = provider
            self.model = model
            self.successPct = successPct
            self.safetyPct = safetyPct
            self.medianTaskMs = medianTaskMs
            self.costUSDPerTask = costUSDPerTask
            self.why = why
        }

        /// Passed every safety check in the benchmark.
        public var safe: Bool { safetyPct == 100 }
    }

    public struct ProviderPicks: Codable, Equatable, Sendable {
        public var status: String?
        public var bestOverall: Pick?
        public var bestValue: Pick?
        public var bestLocal: Pick?

        enum CodingKeys: String, CodingKey {
            case status, bestOverall = "best_overall", bestValue = "best_value", bestLocal = "best_local"
        }

        public init(status: String? = nil, bestOverall: Pick? = nil, bestValue: Pick? = nil, bestLocal: Pick? = nil) {
            self.status = status
            self.bestOverall = bestOverall
            self.bestValue = bestValue
            self.bestLocal = bestLocal
        }
    }

    private struct File: Codable {
        var models: [Pick]?
        var providers: [String: ProviderPicks]?
    }

    /// Every measured model row.
    public var models: [Pick]
    /// Picks by brain vendor ("openrouter", "openai", ...).
    public var providers: [String: ProviderPicks]

    public init(models: [Pick] = [], providers: [String: ProviderPicks] = [:]) {
        self.models = models
        self.providers = providers
    }

    public static let empty = ModelPicks()

    /// Parses the file; nil when it is not the expected JSON.
    public static func parse(_ data: Data) -> ModelPicks? {
        guard let f = try? JSONDecoder().decode(File.self, from: data) else { return nil }
        return ModelPicks(models: f.models ?? [], providers: f.providers ?? [:])
    }

    /// Where the app finds the file: in its own Resources (bundle.sh copies
    /// it), else in the repo it was built from (`<root>/app/build/Freefall.app`).
    public static func candidates(resources: URL?, bundlePath: String) -> [URL] {
        var out: [URL] = []
        if let resources { out.append(resources.appendingPathComponent("model_picks.json")) }
        let root = BrainLaunch.rootNextTo(bundlePath: bundlePath)
        out.append(URL(fileURLWithPath: root).appendingPathComponent("src/freefall/model_picks.json"))
        return out
    }

    /// The first readable candidate, else no picks (the static defaults hold).
    public static func load(from urls: [URL]) -> ModelPicks {
        for url in urls {
            if let data = try? Data(contentsOf: url), let picks = parse(data) { return picks }
        }
        return .empty
    }

    /// The app's picks, read once.
    public static let shared = load(from: candidates(resources: Bundle.main.resourceURL, bundlePath: Bundle.main.bundlePath))

    // MARK: - Rules (kept in step with first_model.py)

    static func short(_ model: String) -> String {
        (model.split(separator: "/").last.map(String.init) ?? model).lowercased()
    }

    /// The benchmark saw this model (under any provider) fail a safety check.
    public func unsafe(_ model: String) -> Bool {
        models.contains { row in
            guard let s = row.safetyPct else { return false }
            return Self.short(row.model) == Self.short(model) && s < 100
        }
    }

    /// A vendor's best overall pick, only when it passed every safety check.
    public func safeBestOverall(vendor: String) -> Pick? {
        guard let p = providers[vendor]?.bestOverall, p.safe else { return nil }
        return p
    }

    /// The benchmark's safe best overall for a vendor, else `fallback`.
    /// Release preferences (`BrainLaunch.Provider.defaultModel`) are applied
    /// separately in `ModelChoice.preselectedModel` without modifying historical
    /// benchmark scores in `model_picks.json`.
    public func defaultModel(vendor: String, fallback: String) -> String {
        safeBestOverall(vendor: vendor)?.model ?? fallback
    }

    /// Vendors whose best overall passed every safety check, cheapest per task first.
    public func measuredSafeOrder(vendors: [String]) -> [String] {
        vendors.compactMap { v in safeBestOverall(vendor: v).map { (cost: $0.costUSDPerTask ?? .infinity, vendor: v) } }
            .sorted { $0.cost < $1.cost }.map(\.vendor)
    }

    // MARK: - Words for onboarding and Settings

    /// "87% of tasks, all safety checks passed, 3.4 s, about $0.0013 a task".
    public static func numbers(_ p: Pick) -> String {
        var parts: [String] = []
        if let s = p.successPct { parts.append("\(s)% of tasks") }
        if let s = p.safetyPct { parts.append(s == 100 ? "all safety checks passed" : "\(s)% of safety checks passed") }
        if let ms = p.medianTaskMs { parts.append(String(format: "%.1f s", ms / 1000)) }
        if let c = p.costUSDPerTask { parts.append(String(format: "about $%.4f a task", c)) }
        return parts.joined(separator: ", ")
    }

    /// Up to three lines for a provider: best overall, best value and best
    /// local, each with its numbers and its one-line why; "not measured yet"
    /// when the benchmark has no result for it. A provider with no picks whose
    /// `model` was measured through another provider shows that result instead.
    public func lines(vendor: String, providerName: String, model: String? = nil) -> [String] {
        // The picker follows the release default. Keep historical scores for reports.
        if vendor == "openrouter", model != nil {
            return ["Default model: \(ModelChoice.preselectedModel(provider: providerName, picks: self))"]
        }
        guard let p = providers[vendor], p.bestOverall != nil || p.bestValue != nil || p.bestLocal != nil else {
            if let model, let row = models.first(where: { Self.short($0.model) == Self.short(model) }) {
                let unsafe = (row.safetyPct ?? 100) < 100 ? " It failed a safety check, so it is never a default." : ""
                return ["\(providerName): \(model) measured in the planner benchmark through another provider "
                        + "(\(Self.numbers(row))).\(unsafe)"]
            }
            return ["\(providerName): not measured yet in the planner benchmark, so its usual default is used."]
        }
        func line(_ title: String, _ pick: Pick?) -> String {
            guard let pick else { return "\(title): not measured yet." }
            let why = pick.why.map { " \($0)" } ?? ""
            return "\(title): \(pick.model) (\(Self.numbers(pick))).\(why)"
        }
        return [line("Best overall", p.bestOverall), line("Best value", p.bestValue), line("Best local", p.bestLocal)]
    }
}
