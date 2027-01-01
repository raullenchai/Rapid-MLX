import Foundation

/// The ``web_search`` tool. Dispatches to the configured
/// ``WebSearchProvider`` (Keenable keyless by default; Parallel /
/// Tavily / Brave with a key) and returns the top N results as a plain-text bulleted list the model
/// can quote from. No raw HTML, no link tracking — just title + URL
/// + snippet per result, identically shaped whatever backend
/// answered.
enum WebSearchTool {
    typealias KeenableTransport = @Sendable (URLRequest) async throws -> (Data, URLResponse)

    static let definition = ToolDefinition(
        name: "web_search",
        description: "Search the web and get the top results (title + URL + snippet). Use this for current events, recent news, or facts that may have changed since training. Do not use it for current weather or weather forecasts up to 7 days ahead when the weather tool is available.",
        parameters: .object([
            "type": .string("object"),
            "properties": .object([
                "query": .object([
                    "type": .string("string"),
                    "description": .string("Search query in natural language.")
                ])
            ]),
            "required": .array([.string("query")])
        ])
    )

    static let resultCap: Int = 6
    static let snippetCharCap: Int = 240
    static let totalOutputCharCap: Int = 4096

    struct Args: Decodable {
        let query: String
    }

    /// Provider-aware entry point. Dispatches on the configured
    /// ``WebSearchProvider``:
    ///
    ///   * ``.keenable`` — keyless JSON-RPC POST (default), or keyed
    ///     REST when a key is stored
    ///   * ``.parallel`` — JSON API, ``x-api-key`` header
    ///   * ``.tavily`` — JSON API, key in body
    ///   * ``.brave`` — JSON API, ``X-Subscription-Token`` header
    ///
    /// When a key-requiring provider is configured but the user
    /// hasn't pasted a key yet, we silently fall back to the keyless
    /// Keenable pool with a one-line hint appended to the
    /// model-visible result so the assistant can tell the user
    /// what's going on (and so the fallback isn't completely
    /// invisible). This matches the "no broken state" promise the
    /// rest of the app makes — the search keeps working even if the
    /// API key slot is empty. If Keenable itself is unreachable, the
    /// search reports that plainly.
    static func run(
        arguments: String,
        provider: WebSearchProvider,
        apiKey: String?
    ) async -> ToolCallResult {
        let toolName = "web_search"
        guard let data = arguments.data(using: .utf8),
              let args = try? JSONDecoder().decode(Args.self, from: data) else {
            return ToolCallResult(toolCallID: "", content: "\(toolName) error: could not parse arguments JSON", isError: true)
        }
        let rawQuery = args.query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !rawQuery.isEmpty else {
            return ToolCallResult(toolCallID: "", content: "\(toolName) error: empty query", isError: true)
        }
        let q = preparedQuery(rawQuery)
        // Deterministic GUI integration fixture. This is deliberately an
        // explicit test-only environment switch (the golden-flow launcher
        // already replaces RAPID_BIN); normal app launches never set it.
        if ProcessInfo.processInfo.environment["RAPID_GUI_WEB_SEARCH_FIXTURE"] == "1" {
            return formatOutput(query: q, provider: .keenable, results: [
                Result(
                    title: "Golden technology story",
                    url: "https://example.com/golden-tech",
                    snippet: "A concrete dated technology result used by the restored-thread GUI integration test."
                )
            ])
        }
        let plan = dispatchPlan(provider: provider, hasKey: apiKey != nil)
        switch plan.effective {
        case .keenable:
            // ``apiKey`` belongs to the SELECTED provider. It only
            // reaches the Keenable runner when Keenable is the
            // selected provider — on a no-key fallback from a keyed
            // backend it is nil by construction.
            return await runKeenable(
                query: q,
                apiKey: plan.effective == provider ? apiKey : nil,
                fallbackNote: plan.fallbackNote
            )
        case .parallel:
            return await runParallel(query: q, apiKey: apiKey ?? "")
        case .brave:
            return await runBrave(query: q, apiKey: apiKey ?? "")
        case .tavily:
            return await runTavily(query: q, apiKey: apiKey ?? "")
        }
    }

    /// Pure dispatch decision, extracted so the fallback contract is
    /// unit-testable without touching the network: a key-REQUIRING
    /// provider with no stored key degrades to the keyless Keenable
    /// pool, with a model-visible note naming both the situation and
    /// the remedy.
    static func dispatchPlan(
        provider: WebSearchProvider,
        hasKey: Bool
    ) -> (effective: WebSearchProvider, fallbackNote: String?) {
        guard provider.requiresKey, !hasKey else {
            return (provider, nil)
        }
        return (
            .keenable,
            "Note: \(provider.displayName) is selected but no API key is set — falling back to Keenable. Open Settings → Tools → Web search to paste a key."
        )
    }

    /// Turn relative "last week" language into the previous complete
    /// calendar week's concrete dates. Search backends otherwise tend to rank
    /// evergreen news homepages (or stale popular stories) above articles in
    /// the period the user actually requested.
    static func preparedQuery(
        _ query: String,
        now: Date = Date(),
        calendar inputCalendar: Calendar = .autoupdatingCurrent
    ) -> String {
        let currentYear = inputCalendar.component(.year, from: now)
        // Search engines frequently rank local-language pre-tournament
        // predictions above the completed event. Add neutral English entities
        // and outcome terms when the user asks in Chinese about this year's
        // World Cup; this is query expansion, not an assumed answer.
        if query.contains("今年世界杯") {
            var expansion = "\(currentYear) FIFA World Cup"
            if query.localizedCaseInsensitiveContains("spain") || query.contains("西班牙") {
                expansion += " Spain"
            }
            let assertsCompletedOutcome = query.contains("夺冠了")
                || query.contains("获得了冠军")
                || query.localizedCaseInsensitiveContains(" won ")
            if assertsCompletedOutcome {
                expansion += " completed final result winner champion"
            }
            if query.contains("为什么") || query.contains("为何") {
                expansion += " why tactical analysis"
            }
            return "\(query) (\(expansion))"
        }
        let folded = query.folding(
            options: [.caseInsensitive, .diacriticInsensitive],
            locale: Locale(identifier: "en_US_POSIX")
        )
        // An explicit year makes "last week" historical, not relative to
        // today. Likewise, "last week in/of July" supplies its own calendar
        // anchor even when the year is omitted.
        if folded.range(
                of: #"\blast week\s+(?:in|of)\s+(?:(?:january|february|march|april|may|june|july|august|september|october|november|december)(?:\s+(?:19|20)\d{2})?|(?:19|20)\d{2})\b"#,
                options: .regularExpression
            ) != nil
        {
            return query
        }
        let english = folded.range(
            of: #"\blast week\b(?!\s+(?:of|in)\b)"#,
            options: .regularExpression
        ) != nil
        let chinese = query.range(
            of: #"(?<!上)(?:上周|上一周)(?!末)"#,
            options: .regularExpression
        ) != nil
        guard english || chinese else { return query }

        let calendar = inputCalendar
        let today = calendar.startOfDay(for: now)
        guard let currentWeek = calendar.dateInterval(of: .weekOfYear, for: today),
              let start = calendar.date(byAdding: .weekOfYear, value: -1, to: currentWeek.start),
              let end = calendar.date(byAdding: .day, value: -1, to: currentWeek.start)
        else { return query }

        let formatter = DateFormatter()
        var gregorian = Calendar(identifier: .gregorian)
        gregorian.timeZone = calendar.timeZone
        formatter.calendar = gregorian
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = calendar.timeZone
        formatter.dateFormat = "yyyy-MM-dd"
        return "\(query) (date range: \(formatter.string(from: start)) through \(formatter.string(from: end)))"
    }

    /// Shared formatting: takes a list of provider-agnostic
    /// ``Result`` rows and renders the model-visible bulleted
    /// payload. Lifted out so every backend produces an
    /// identical wire shape, which keeps the tool description
    /// honest regardless of which provider answered.
    static func formatOutput(
        query: String,
        provider: WebSearchProvider,
        results: [Result],
        fallbackNote: String? = nil
    ) -> ToolCallResult {
        if results.isEmpty {
            var content = "web_search: no results found for \"\(query)\""
            if let note = fallbackNote { content += "\n\n" + note }
            return ToolCallResult(toolCallID: "", content: content, isError: false)
        }
        let bullets = results.enumerated().map { i, r -> String in
            let t = r.title.isEmpty ? r.url : r.title
            var snippet = r.snippet
            if snippet.count > snippetCharCap {
                snippet = String(snippet.prefix(snippetCharCap)) + "…"
            }
            return "\(i + 1). \(t)\n   \(r.url)\n   \(snippet)"
        }
        var content = "Web search via \(provider.displayName): \"\(query)\" — \(results.count) results\n\n" + bullets.joined(separator: "\n\n")
        if let note = fallbackNote {
            content += "\n\n" + note
        }
        if content.count > totalOutputCharCap {
            content = String(content.prefix(totalOutputCharCap)) + "\n…(truncated)"
        }
        return ToolCallResult(toolCallID: "", content: content, isError: false)
    }

    // MARK: - Per-provider runners

    /// Keenable runner (#2041). Keyless by default (public JSON-RPC
    /// pool); keyed REST when the user stored a key. An outage or the
    /// shared pool's limit is reported as what it is: poor results from
    /// another service would look like an answer. Key problems
    /// (401/402/403/429 on the keyed path) name the key, so the user
    /// hears about its rejection or quota state rather than silently
    /// burning the keyless pool.
    static func runKeenable(
        query q: String,
        apiKey: String?,
        fallbackNote: String?,
        transport: KeenableTransport = { request in
            try await cappedData(for: request)
        }
    ) async -> ToolCallResult {
        let toolName = "web_search"
        let request: URLRequest?
        if let apiKey {
            request = KeenableSearchClient.buildKeyedRequest(
                query: q, apiKey: apiKey, snippetMaxLength: snippetCharCap
            )
        } else {
            request = KeenableSearchClient.buildKeylessRequest(
                query: q, snippetMaxLength: snippetCharCap
            )
        }
        guard let request else {
            // Only reachable with a malformed (control-byte) key —
            // an account-level problem, not an availability one.
            return ToolCallResult(
                toolCallID: "",
                content: "\(toolName) error: could not build Keenable request — re-paste the API key in Settings → Tools → Web search.",
                isError: true,
                failureKind: .webSearchKeyRejected
            )
        }
        do {
            let (data, response) = try await transport(request)
            guard let http = response as? HTTPURLResponse else {
                return keenableFailure("Keenable returned no HTTP response", fallbackNote: fallbackNote)
            }
            switch http.statusCode {
            case 200..<300:
                let parsed = apiKey != nil
                    ? KeenableSearchClient.parseKeyedResults(data, cap: resultCap)
                    : KeenableSearchClient.parseKeylessResults(data, cap: resultCap)
                guard let results = parsed else {
                    // Schema drift / error envelope, never "no results".
                    return keenableFailure("Keenable returned an invalid response", fallbackNote: fallbackNote)
                }
                return formatOutput(query: q, provider: .keenable, results: results, fallbackNote: fallbackNote)
            // NB: ``where`` binds per-pattern in Swift, so it must be
            // repeated — ``case 401, 403 where …`` would guard only
            // the 403 arm and let a keyless 401 surface as a key
            // error for a key that doesn't exist.
            case 401 where apiKey != nil, 403 where apiKey != nil:
                return ToolCallResult(
                    toolCallID: "",
                    content: "\(toolName) error: Keenable rejected the API key (HTTP \(http.statusCode)). Re-paste it in Settings → Tools → Web search.",
                    isError: true,
                    failureKind: .webSearchKeyRejected
                )
            case 402 where apiKey != nil:
                return ToolCallResult(
                    toolCallID: "",
                    content: "\(toolName) error: the Keenable key's monthly credit allowance is used up (HTTP 402). Searches continue on the keyless pool if you clear the key.",
                    isError: true,
                    failureKind: .webSearchKeyQuotaExceeded
                )
            case 429 where apiKey != nil:
                // Codex r1 MAJOR: a keyed 429 is an account problem
                // (the org's rate cap), not "Keenable was unavailable"
                // — a generic failure would hide and mislabel the quota
                // state the user's own key is in. Same loud-surface
                // contract as 401/402.
                return ToolCallResult(
                    toolCallID: "",
                    content: "\(toolName) error: Keenable rate limit hit for this API key (HTTP 429). Wait a moment or check the plan's limits.",
                    isError: true,
                    failureKind: .webSearchKeyRateLimited
                )
            case 429:
                return keenableFailure(
                    "the free search limit for this network is used up for now (HTTP 429). "
                        + "The web_search tool is enabled and working; searches resume within the hour, "
                        + "or sooner with a free Keenable key in Settings → Tools → Web search",
                    fallbackNote: fallbackNote,
                    kind: .webSearchRateLimited
                )
            default:
                return keenableFailure("Keenable returned HTTP \(http.statusCode)", fallbackNote: fallbackNote)
            }
        } catch {
            return keenableFailure(error.localizedDescription, fallbackNote: fallbackNote)
        }
    }

    private static func keenableFailure(
        _ reason: String,
        fallbackNote: String?,
        kind: FailureDiagnosis.Kind? = nil
    ) -> ToolCallResult {
        let content = ["web_search error: \(reason)", fallbackNote].compactMap { $0 }.joined(separator: "\n\n")
        return ToolCallResult(toolCallID: "", content: content, isError: true, failureKind: kind)
    }

    /// Parallel runner (#2042). Standard keyed backend: account
    /// problems surface with the remedy, everything else is a plain
    /// error the model can relay.
    static func runParallel(query q: String, apiKey: String) async -> ToolCallResult {
        let toolName = "web_search"
        guard let req = ParallelSearchClient.buildRequest(
            query: q,
            apiKey: apiKey,
            maxResults: resultCap,
            maxCharsPerResult: snippetCharCap
        ) else {
            return ToolCallResult(toolCallID: "", content: "\(toolName) error: could not build Parallel request", isError: true)
        }
        do {
            let (data, response) = try await cappedData(for: req)
            guard let http = response as? HTTPURLResponse else {
                return ToolCallResult(toolCallID: "", content: "\(toolName) error: Parallel returned no HTTP response", isError: true)
            }
            switch http.statusCode {
            case 200..<300:
                guard let results = ParallelSearchClient.parseResults(data, cap: resultCap) else {
                    return ToolCallResult(
                        toolCallID: "",
                        content: "\(toolName) error: Parallel returned an invalid response",
                        isError: true
                    )
                }
                return formatOutput(query: q, provider: .parallel, results: results)
            case 401, 403:
                return ToolCallResult(
                    toolCallID: "",
                    content: "\(toolName) error: Parallel rejected the API key (HTTP \(http.statusCode)). Re-paste it in Settings → Tools → Web search.",
                    isError: true
                )
            case 429:
                return ToolCallResult(
                    toolCallID: "",
                    content: "\(toolName) error: Parallel rate limit hit (HTTP 429). Wait a few minutes or check your plan's monthly credit.",
                    isError: true
                )
            default:
                return ToolCallResult(toolCallID: "", content: "\(toolName) error: Parallel returned HTTP \(http.statusCode)", isError: true)
            }
        } catch {
            return ToolCallResult(toolCallID: "", content: "\(toolName) error: \(error.localizedDescription)", isError: true)
        }
    }

    static func runBrave(query q: String, apiKey: String) async -> ToolCallResult {
        let toolName = "web_search"
        guard let req = BraveSearchClient.buildRequest(query: q, apiKey: apiKey, count: resultCap) else {
            return ToolCallResult(toolCallID: "", content: "\(toolName) error: could not build Brave request", isError: true)
        }
        do {
            let (data, response) = try await cappedData(for: req)
            guard let http = response as? HTTPURLResponse else {
                return ToolCallResult(toolCallID: "", content: "\(toolName) error: Brave returned no HTTP response", isError: true)
            }
            switch http.statusCode {
            case 200..<300:
                guard let results = BraveSearchClient.parseResults(data, cap: resultCap) else {
                    return ToolCallResult(
                        toolCallID: "",
                        content: "\(toolName) error: Brave returned an invalid response",
                        isError: true
                    )
                }
                return formatOutput(query: q, provider: .brave, results: results)
            case 401, 403:
                // Account-level error — surface clearly so the
                // user knows to revisit their key.
                return ToolCallResult(
                    toolCallID: "",
                    content: "\(toolName) error: Brave rejected the API key (HTTP \(http.statusCode)). Re-paste it in Settings → Tools → Web search.",
                    isError: true
                )
            case 429:
                return ToolCallResult(
                    toolCallID: "",
                    content: "\(toolName) error: Brave free-tier limit hit (HTTP 429). Wait a few minutes or upgrade your plan.",
                    isError: true
                )
            default:
                return ToolCallResult(toolCallID: "", content: "\(toolName) error: Brave returned HTTP \(http.statusCode)", isError: true)
            }
        } catch {
            return ToolCallResult(toolCallID: "", content: "\(toolName) error: \(error.localizedDescription)", isError: true)
        }
    }

    static func runTavily(query q: String, apiKey: String) async -> ToolCallResult {
        let toolName = "web_search"
        guard let req = TavilySearchClient.buildRequest(query: q, apiKey: apiKey, maxResults: resultCap) else {
            return ToolCallResult(toolCallID: "", content: "\(toolName) error: could not build Tavily request", isError: true)
        }
        do {
            let (data, response) = try await cappedData(for: req)
            guard let http = response as? HTTPURLResponse else {
                return ToolCallResult(toolCallID: "", content: "\(toolName) error: Tavily returned no HTTP response", isError: true)
            }
            switch http.statusCode {
            case 200..<300:
                guard let results = TavilySearchClient.parseResults(data, cap: resultCap) else {
                    return ToolCallResult(
                        toolCallID: "",
                        content: "\(toolName) error: Tavily returned an invalid response",
                        isError: true
                    )
                }
                return formatOutput(query: q, provider: .tavily, results: results)
            case 401, 403:
                return ToolCallResult(
                    toolCallID: "",
                    content: "\(toolName) error: Tavily rejected the API key (HTTP \(http.statusCode)). Re-paste it in Settings → Tools → Web search.",
                    isError: true
                )
            case 429:
                return ToolCallResult(
                    toolCallID: "",
                    content: "\(toolName) error: Tavily free-tier limit hit (HTTP 429). Wait a few minutes or upgrade your plan.",
                    isError: true
                )
            default:
                return ToolCallResult(toolCallID: "", content: "\(toolName) error: Tavily returned HTTP \(http.statusCode)", isError: true)
            }
        } catch {
            return ToolCallResult(toolCallID: "", content: "\(toolName) error: \(error.localizedDescription)", isError: true)
        }
    }

    struct Result: Equatable, Sendable {
        let title: String
        let url: String
        let snippet: String
    }

    /// True only when ``raw`` parses as an http or https URL, so a
    /// ``javascript:``/``data:``/``file:`` result is never shown.
    static func isSafeHttpURL(_ raw: String) -> Bool {
        guard let scheme = URLComponents(string: raw)?.scheme?.lowercased() else { return false }
        return scheme == "http" || scheme == "https"
    }
}
