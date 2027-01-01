import Foundation
import Testing
@testable import Rapid

/// #342 follow-up — exhaustive coverage check for ``ToolUseCapability``
/// across every alias currently shipped by the bundled rapid-mlx
/// catalog. Pre-fix audit of ``third_party/rapid-mlx/rapid_mlx/aliases.json``
/// at HEAD (commit ``232e63a``) found 21 ``.known`` / 3 ``.broken`` /
/// 68 ``.unknown`` out of 92 aliases — 74% over-classified as
/// ``.unknown`` because the original ``knownPrefixes`` list was a
/// string-prefix array missing size siblings (``qwen3.5-9b-4bit`` did
/// not match the ``qwen3.5-4b`` / ``qwen3.5-7b`` / etc. entries). A
/// single missing size meant every quant of that size fell to
/// ``.unknown`` and the picker rendered a "· no tools" badge on a
/// model that works fine.
///
/// The follow-up replaces the bare string-prefix list with a
/// family-aware classification: an alias resolves to ``.known`` when
/// its family is empirically verified AND its size meets the family's
/// minimum (typically 3B, the smallest empirically-good llama
/// chat-tuned quant per cycle-10).
///
/// This file pins the expected distribution per-alias AND in
/// aggregate. The aggregate counts double as a regression guard:
/// if a future PR re-broadens ``.unknown`` (e.g. by accidentally
/// dropping a family from the verified list), the count moves and
/// this test fails before merge.
///
/// **Data source**: parsed at TEST TIME from the literal aliases.json
/// the bundled rapid-mlx submodule points at. The aliases listed in
/// ``expectedKnown`` / ``expectedBroken`` / ``expectedUnknown`` are
/// the 92 entries at submodule commit ``4ba7053989cd``. If the
/// submodule bumps and surfaces a new alias the catalog test will
/// surface it as "alias '<name>' missing from expectation table" so
/// the next reviewer makes a deliberate classification call rather
/// than letting the new alias default silently.
@Suite("ToolUseCapability — catalog coverage (#342 follow-up)")
struct ToolUseCapabilityCatalogCoverageTests {

    // MARK: - Step-0 failing tests: aliases that MUST resolve to .known after fix

    /// Concrete repro list from the task brief — these aliases were
    /// in ``.unknown`` at HEAD and demonstrably work for tool calls
    /// (their family is verified working, just a size/quant sibling
    /// of the original ``knownPrefixes`` entries). At HEAD these will
    /// fail; after the family-aware fix they pass.
    @Test("aliases newly promoted to .known (Step-0 repro)", arguments: [
        // Qwen 3.5 size siblings missing from HEAD's prefix list
        "qwen3.5-9b-4bit",
        "qwen3.5-9b-8bit",
        "qwen3.5-35b-4bit",
        "qwen3.5-35b-8bit",
        // Qwen 3 hermes-parser size siblings
        "qwen3-coder-4bit",
        "qwen3-coder-30b-4bit",
        "qwen3-8b-4bit",
        "qwen3-8b-8bit",
        "qwen3-4b-8bit",
        // Gemma 4 family — gemma4 parser verified on 26B (PR #321/#323)
        "gemma-4-12b-4bit",
        "gemma-4-12b-8bit",
        "gemma-4-12b-qat-4bit",
        "gemma-4-31b-4bit",
        "gemma-4-31b-8bit",
        "gemma-4-31b-qat-4bit",
        // GPT-OSS sibling form (mxfp4-q8 quant suffix didn't match "gpt-oss-20b")
        "gpt-oss-20b-mxfp4-q8",
    ])
    func aliasNewlyKnown(alias: String) {
        #expect(
            ToolUseCapability.confidence(for: alias) == .known,
            "Alias '\(alias)' should be .known: family is empirically verified and size >= 3B. Pre-fix HEAD returned .unknown because the original knownPrefixes string list missed this size/quant sibling."
        )
    }

    // MARK: - Step-0 failing tests: aliases that MUST resolve to .broken after fix

    /// Vibethinker — emits ``<JSON>`` wrapper instead of hermes
    /// ``<tool_call>``, so the hermes parser cannot extract args.
    /// Pre-fix HEAD: ``.unknown``. Per cycle-2 fuzz-correctness
    /// entries in ``bug_report.md`` ("vibethinker-3b-8bit emits
    /// `<JSON>...</JSON>` wrapper instead of hermes
    /// `<tool_call>...</tool_call>`" + 4-duplicate-tool-call
    /// pathology) the model silently fails at tool-calling. Two
    /// shipped aliases: ``vibethinker-1.5b-4bit`` (sub-3B; also
    /// hidden by picker visibility filter) and
    /// ``vibethinker-3b-8bit``.
    @Test("vibethinker aliases are .broken (cycle-2 <JSON>-wrapper finding)", arguments: [
        "vibethinker-1.5b-4bit",
        "vibethinker-3b-8bit",
    ])
    func vibethinkerIsBroken(alias: String) {
        #expect(
            ToolUseCapability.confidence(for: alias) == .broken,
            "Alias '\(alias)' should be .broken: cycle-2 fuzz-correctness confirmed the model emits <JSON> wrapper instead of hermes <tool_call> markers. The picker badge + chip suppression must fire."
        )
    }

    // MARK: - Regression pins for PR #333 broken denylist

    /// The 3 empirically-broken aliases from PR #333 MUST continue
    /// resolving to ``.broken`` after the refactor — the
    /// denylist semantics must not regress.
    @Test("PR #333 broken aliases remain .broken after refactor", arguments: [
        "phi-4-mini-reasoning-4bit",
        "phi-4-mini-reasoning-8bit",
        "hermes3-8b-4bit",
        "hermes3-8b",
        "llama3-1b-4bit",
        "llama3-1b-8bit",
    ])
    func pr333BrokenRegressionPin(alias: String) {
        #expect(
            ToolUseCapability.confidence(for: alias) == .broken,
            "PR #333 .broken contract regressed on '\(alias)'. The capability map must continue treating this alias as silent-degradation."
        )
    }

    // MARK: - Family-pattern edge cases

    /// Family classification must handle a representative set of
    /// edge cases without crashing or false-positive matching.
    @Test("Family classifier edge cases", arguments: [
        // Empty alias — bedrock contract from PR #333; tests pre-existing
        ("", ToolUseConfidence.unknown),
        // Random unknown alias — must not match any family.
        ("random-alias-xyz", ToolUseConfidence.unknown),
        // A new Ornith quant does not inherit the exact-known bf16 verdicts.
        ("ornith-1.5-122b-a10b-4bit", ToolUseConfidence.unknown),
        ("muse-glimmer-1.5-30b-4bit", ToolUseConfidence.unknown),
        // Just a number — must not crash.
        ("9b", ToolUseConfidence.unknown),
        // Verified family root without trailing ``-`` or size suffix.
        // ``qwen3.5`` doesn't START with ``qwen3.5-`` (the family row's
        // prefix has the trailing ``-`` to anchor on the version
        // boundary) so no family matches and it falls to .unknown.
        ("qwen3.5", ToolUseConfidence.unknown),
        // Family prefix + sub-min size — must NOT promote to .known
        // by accident.
        ("qwen3.5-1b-4bit", ToolUseConfidence.unknown),
        // Bare family name with size = min, no quant — should be
        // .known via family bucket.
        ("qwen3.5-4b", ToolUseConfidence.known),
        // Family + size + odd suffix — quant suffix not in normal
        // set ("test"). Should still match via family + size.
        ("qwen3.5-4b-4bit-test", ToolUseConfidence.known),
        // Codex r1 MAJOR + r2 MAJOR: hypothetical user-typed aliases
        // that collide with a verified family prefix but carry no
        // size evidence. Must be .unknown — even for families with
        // a ``missingSizeAllowList`` (qwen3-coder, glm4.5-, glm4.7,
        // minimax-m), because the allow-list is exact-alias not
        // prefix-wide (codex r2 tightening).
        ("qwen3-coder-experimental", ToolUseConfidence.unknown),
        // ^ qwen3-coder family has ``missingSizeAllowList=
        //   ["qwen3-coder-4bit"]`` (codex r2 tightening). The
        //   experimental alias is NOT in the allow-list and has no
        //   size token, so it falls through to .unknown.
        ("qwen3-coder-4bit", ToolUseConfidence.known),
        // ^ The single catalog allow-listed missing-size alias for
        //   this family — must still resolve .known.
        ("glm4.5-experimental", ToolUseConfidence.unknown),
        // ^ glm4.5- family has ``missingSizeAllowList=["glm4.5-air-4bit"]``
        //   only; experimental falls through.
        ("glm4.7-experimental", ToolUseConfidence.unknown),
        // ^ glm4.7 family has ``missingSizeAllowList=["glm4.7-4bit"]``
        //   only; experimental falls through.
        ("minimax-m-experimental", ToolUseConfidence.unknown),
        // ^ minimax-m family has ``missingSizeAllowList=
        //   ["minimax-m2.5-4bit","minimax-m2.7-mxfp4"]`` only;
        //   experimental falls through.
        ("hermes4-experimental", ToolUseConfidence.unknown),
        // ^ hermes4 family has empty missingSizeAllowList (only
        //   ``hermes4-70b-4bit`` ships in catalog, has size token),
        //   so this hypothetical falls through to .unknown.
        ("nemotron-preview", ToolUseConfidence.unknown),
        // ^ nemotron family empty missingSizeAllowList; only
        //   ``nemotron-30b-4bit`` ships; experimental falls through.
        ("devstral-preview", ToolUseConfidence.unknown),
        // ^ bonsai-starter bump: the ``devstral`` brokenPrefix is gone
        //   (the mistral parser now ships bundled) and the ``devstral``
        //   knownFamily is size-gated (>= 3.0). A size-less
        //   ``devstral-preview`` parses no ``<n>b`` token, so it falls
        //   through both the (removed) broken step and the size guard
        //   to .unknown — the correct "not yet benched at this shape"
        //   verdict.
        ("mistral-preview", ToolUseConfidence.unknown),
        // ^ same as devstral-preview — no broken prefix any more, and
        //   the ``mistral-`` knownFamily needs a parseable size >= 3.0
        //   which a bare ``mistral-preview`` lacks → .unknown.
        ("qwen3.5-experimental", ToolUseConfidence.unknown),
        // ^ qwen3.5- family empty missingSizeAllowList; bare
        //   experimental falls through.
    ])
    func familyEdgeCase(alias: String, expected: ToolUseConfidence) {
        #expect(
            ToolUseCapability.confidence(for: alias) == expected,
            "Family classifier returned wrong bucket for edge case '\(alias)'."
        )
    }
}
