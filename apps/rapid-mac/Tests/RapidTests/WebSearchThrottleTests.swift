import Foundation
import Testing
@testable import Rapid

/// What a person reads when a web search fails: a used-up free pool, a key
/// problem and a missing connection each name their own remedy.
@Suite("Web search throttle")
struct WebSearchThrottleTests {
    // MARK: - User-visible diagnosis

    @Test("The user-visible message names the limit and the real remedy")
    func diagnosisCopyIsActionable() {
        let diagnosis = FailureDiagnoser.diagnosis(for: .webSearchRateLimited)
        #expect(diagnosis.message.contains("limit"))
        #expect(diagnosis.message.contains("Keenable"))
        #expect(diagnosis.message.contains("Parallel"))
        #expect(diagnosis.message.contains("Settings → Tools"))
        // #2043: no longer steer throttled users toward Brave — its
        // "free" key now requires a card and auto-bills overage.
        #expect(!diagnosis.message.contains("Brave"))
        // The dead end this replaced. Settings are not the problem when the
        // free backend throttles, so the copy must not send the user there to
        // "check" anything.
        #expect(!diagnosis.message.contains("Check its settings"))
    }

    @Test("The rate-limited diagnosis offers the Settings deep-link, not Retry")
    func diagnosisActionOpensWebSearchSettings() {
        // Retry re-runs straight into the same limit.
        #expect(FailureDiagnoser.diagnosis(for: .webSearchRateLimited).action == .openWebSearchSettings)
    }

    // MARK: - Inline tool-card button

    @Test("The rate-limited card offers its button when Settings is reachable")
    func inlineActionOfferedWhenRoutable() {
        let diagnosis = FailureDiagnoser.diagnosis(for: .webSearchRateLimited)
        #expect(FailureDiagnosis.inlineToolCardAction(
            for: diagnosis,
            canRouteToSettings: true
        ) == .openWebSearchSettings)
    }

    @Test("No router, no button — an inert button is the bug being fixed")
    func inlineActionSuppressedWithoutRouter() {
        // The card resolves ``SettingsRouter`` optionally so it renders in
        // hosts that never injected one. Those hosts also have no Settings
        // window to open, so the button must be ABSENT, not merely harmless.
        let diagnosis = FailureDiagnoser.diagnosis(for: .webSearchRateLimited)
        #expect(FailureDiagnosis.inlineToolCardAction(
            for: diagnosis,
            canRouteToSettings: false
        ) == nil)
    }

    @Test("Retry-shaped diagnoses get no inline button")
    func inlineActionIgnoresRetry() {
        // Retry has to rewind the chat turn; the assistant row above the card
        // owns that. Rendering it here would be a second, weaker Retry.
        for kind in [FailureDiagnosis.Kind.webSearchUnavailable, .webSearchOffline, .toolFailed] {
            #expect(FailureDiagnosis.inlineToolCardAction(
                for: FailureDiagnoser.diagnosis(for: kind),
                canRouteToSettings: true
            ) == nil)
        }
    }

    @Test("A still-running or successful tool call gets no inline button")
    func inlineActionNilWithoutDiagnosis() {
        #expect(FailureDiagnosis.inlineToolCardAction(for: nil, canRouteToSettings: true) == nil)
    }

    @Test("Other web_search failures keep their existing copy")
    func unrelatedWebSearchCopyUnchanged() {
        let unavailable = FailureDiagnoser.diagnosis(for: .webSearchUnavailable)
        #expect(unavailable.message == "Web search couldn't finish. Check its settings, then try again.")
        #expect(unavailable.action == .retry)
    }

    @Test("Keenable keyed failures retain their exact cause and settings remedy")
    func keenableKeyedFailureDiagnosis() {
        let cases: [(String, FailureDiagnosis.Kind, String)] = [
            (
                "web_search error: Keenable rejected the API key (HTTP 401). Re-paste it in Settings → Tools → Web search.",
                .webSearchKeyRejected,
                "rejected this API key"
            ),
            (
                "web_search error: the Keenable key's monthly credit allowance is used up (HTTP 402). Searches continue on the keyless pool if you clear the key.",
                .webSearchKeyQuotaExceeded,
                "monthly credits"
            ),
            (
                "web_search error: Keenable rate limit hit for this API key (HTTP 429). Wait a moment or check the plan's limits.",
                .webSearchKeyRateLimited,
                "rate-limited"
            ),
        ]

        for (content, expectedKind, messageFragment) in cases {
            let kind = FailureDiagnoser.toolFailureKind(
                toolName: "web_search",
                content: content,
                isError: true
            )
            #expect(kind == expectedKind)
            let diagnosis = FailureDiagnoser.diagnosis(for: expectedKind)
            #expect(diagnosis.message.contains(messageFragment))
            #expect(diagnosis.action == .openWebSearchSettings)
            #expect(FailureDiagnosis.inlineToolCardAction(
                for: diagnosis,
                canRouteToSettings: true
            ) == .openWebSearchSettings)
        }
    }

    // MARK: - Fallback classification (restored transcripts)

    @Test("A restored throttle row without a stored kind still classifies")
    func classifierRecognisesThrottleContent() {
        let kind = FailureDiagnoser.toolFailureKind(
            toolName: "web_search",
            content: "web_search error: the DuckDuckGo backend rate-limited this Mac, so this query returned no results.",
            isError: true
        )
        #expect(kind == .webSearchRateLimited)
    }

    @Test("The legacy anti-bot wording classifies as rate-limited too")
    func classifierRecognisesLegacyAntiBotContent() {
        let kind = FailureDiagnoser.toolFailureKind(
            toolName: "web_search",
            content: "web_search error: DuckDuckGo blocked this request (anti-bot rate limit).",
            isError: true
        )
        #expect(kind == .webSearchRateLimited)
    }

    @Test("A Brave quota error is NOT relabelled as a DuckDuckGo throttle")
    func classifierLeavesKeyedBackendQuotaAlone() {
        // Telling a Brave user to switch to Brave would be the same dead end
        // in a different costume.
        let kind = FailureDiagnoser.toolFailureKind(
            toolName: "web_search",
            content: "web_search error: Brave free-tier limit hit (HTTP 429). Wait a few minutes or upgrade your plan.",
            isError: true
        )
        #expect(kind == .webSearchUnavailable)
    }

    @Test("An offline web_search failure still classifies as offline")
    func classifierKeepsOfflineBranch() {
        let kind = FailureDiagnoser.toolFailureKind(
            toolName: "web_search",
            content: "web_search error: The Internet connection appears to be offline.",
            isError: true
        )
        #expect(kind == .webSearchOffline)
    }

    // MARK: - Settings copy

    @Test("The keyed backends keep their signup-cost captions")
    func keyedSubtitlesUnchanged() {
        #expect(WebSearchProvider.brave.subtitle.contains("Brave Search API key"))
        #expect(WebSearchProvider.tavily.subtitle.contains("Tavily API key"))
    }

    @Test("Key links use each provider's live dashboard host")
    func keyDashboardLinksAreCurrent() {
        #expect(
            WebSearchProvider.brave.keyDashboardURL?.absoluteString
                == "https://api-dashboard.search.brave.com/app/keys"
        )
        #expect(
            WebSearchProvider.tavily.keyDashboardURL?.absoluteString
                == "https://app.tavily.com/home"
        )
    }
}
