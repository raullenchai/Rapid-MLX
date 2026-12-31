"""Auto-detect optimal configuration for a model family.

This is the **per-model profile registry**. When users don't specify a
parser, throttle, or optimization flag explicitly, this module infers
the best configuration from the model name/path pattern, with optional
runtime enrichment from the loaded model object.

Three stages:

1. ``detect_model_config(model_path)`` — resolves an explicit alias, then
   known model families, then an offline checkpoint-metadata fallback.  It
   returns ``ModelConfig`` with parser defaults and capability gates (e.g.
   whether spec decoding is safe for this arch).

2. ``enrich_model_config(cfg, model)`` — runtime probe of the loaded
   model. Used as a safety net for unrecognized hybrid models — if the
   regex misses a new family, the ``ArraysCache`` probe still flags it
   as hybrid and disables spec decoding.

Add a new field here when you have an optimization that's safe for
some arches but not others. Keep regex entries small and ordered: most
specific first.
"""

import logging
import re
from dataclasses import replace
from typing import Any

from .model_aliases import resolve_profile
from .model_metadata import read_model_metadata
from .model_profile import ModelProfile

logger = logging.getLogger(__name__)


# ``ModelConfig`` is a DEPRECATED alias of the unified ``ModelProfile``
# (defined in the import-light ``model_profile`` module). The regex table
# below constructs ``ModelConfig(...)`` by keyword; since it is the SAME
# class as ``ModelProfile`` (frozen; ``hf_path`` defaults to "" so a
# regex-detected profile needs no owning alias), those constructions are
# unchanged. ``detect_model_config`` now returns the resolved
# ``ModelProfile`` directly for aliases — no field-by-field copy that
# could silently drop a field. A follow-up rename PR migrates the ~20
# call sites to ``ModelProfile`` and drops this shim.
ModelConfig = ModelProfile


# The name-regex map below is the ONLY fall-back when a serve target lacks
# an explicit alias entry in ``aliases.json``. Every entry in this map is
# a per-model regex used to dispatch parser implementations; the user has
# called this pattern out as the antipattern to avoid in PRs after #715
# (which added the ``vibethinker`` + Qwen3 non-thinking entries).
#
# Migration target: aliases declare capability booleans
# (``can_emit_think``, ``has_native_tool_format``, …) and the engine
# picks parser implementations through model configuration and tool-format
# probing. Do NOT add new regex entries here — extend
# ``aliases.json`` instead, which is the source of truth for any model
# the project officially supports. Existing entries stay in place until
# the migration completes (tracked separately so PRs stay tight on a
# single issue).
#
# Sentinel config: when a pattern maps to this exact object, the loop
# delegates the final decision to the segment-scoped
# ``_detect_mistral_family_config`` resolver (#1071). Used for the Mistral
# family so its ORIGINAL precedence position in this list is preserved
# (higher-priority families like DeepSeek / Qwen still win first, e.g.
# ``DeepSeek-R1-Distill-Mistral-7B`` → deepseek), while classification
# still happens on the model-name SEGMENT rather than the full path (so a
# family-named parent dir / org does not steal an unrelated model).
_MISTRAL_FAMILY_SENTINEL = ModelConfig()
_R1_DISTILL_FAMILY_SENTINEL = ModelConfig()

# Model family patterns → optimal config.
# Order matters: first match wins. More specific patterns go first.
_MODEL_PATTERNS: list[tuple[re.Pattern, ModelConfig]] = [
    # NOTE: Liquid LFM routing intentionally lives ONLY in aliases.json
    # (the lfm2*/lfm2.5* entries carry ``tool_call_parser="lfm"``), per
    # the "do NOT add new regex entries here" migration rule above. New
    # LFM variants should be added to aliases.json, not this table.
    # DeepSeek V4 Flash 0731 ships a dedicated DSML tool wire format and
    # pre-fills ``<think>`` in its Python chat encoder.  Keep this before the
    # generic V4 rule so direct HF paths and local snapshot directories get
    # the same parsers/capability gates as the named alias.
    (
        re.compile(r"deepseek.*v4.*flash.*0731", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="deepseek_v4_0731",
            reasoning_parser="deepseek_v4",
            is_hybrid=False,
            supports_spec_decode=False,
        ),
    ),
    # DeepSeek V4.1 keeps its previous parser; the original V4 DSML parser
    # below is verified only for V4 checkpoints.
    (
        re.compile(r"deepseek.*v4[._-]?1(?!\d)", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="deepseek",
            reasoning_parser="deepseek_v4",
        ),
    ),
    # DeepSeek V4 / V4-Flash — sparse MoE with sliding-window attention
    # (RotatingKVCache). Pure-attention so spec decode is safe; tool
    # parser uses the original V4 DSML wire format.
    (
        re.compile(r"deepseek.*v4", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="deepseek_v4_flash",
            reasoning_parser="deepseek_v4",
        ),
    ),
    # DeepSeek V3.1 (thinking-channel wire shape: NAME<sep>{json}).
    # Matched before V3 / R1-0528 so the more specific pattern wins.
    (
        re.compile(r"deepseek.*v3\.1", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="deepseek_v31",
            reasoning_parser="deepseek_r1",
        ),
    ),
    # DeepSeek-R1-0528 (V3 chat template — function-typed fenced JSON).
    # R12-5: split off the V3.1 parser to its own DeepSeekV3ToolParser.
    (
        re.compile(r"deepseek.*r1[-_]?0528", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="deepseek_v3",
            reasoning_parser="deepseek_r1",
        ),
    ),
    # DeepSeek R1 (non-0528) — has reasoning
    (
        re.compile(r"deepseek.*r1.*distill", re.IGNORECASE),
        _R1_DISTILL_FAMILY_SENTINEL,
    ),
    (
        re.compile(r"deepseek.*r1", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="deepseek",
            reasoning_parser="deepseek_r1",
        ),
    ),
    # DeepSeek V3 (vanilla checkpoints: V3-0324 etc.) — same
    # function-typed fenced JSON wire shape as R1-0528. R12-5: route
    # to the dedicated V3 parser so vanilla V3 users get the same
    # forced-tool prefix injection as R1-0528 (codex r3 P2 — without
    # this, a direct serve of ``deepseek-ai/DeepSeek-V3-0324`` falls
    # through to the generic ``deepseek`` parser, which has neither
    # the block-wise scanner hardening nor a forced-prefix branch).
    # Matched AFTER V3.1 (above) so the more specific pattern wins.
    (
        re.compile(r"deepseek.*v3(?![._\d])", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="deepseek_v3",
            reasoning_parser=None,
        ),
    ),
    # NOTE: DeepSeek-Coder-V2 / V2-Lite is NOT matched here. Despite the
    # ``V2`` version tag those checkpoints ship the DeepSeek-V3 chat
    # template and emit the V3 fenced-JSON tool-call body, so they must
    # route to ``deepseek_v3`` — but the decision has to be scoped to the
    # extracted MODEL-NAME segment (like ``_classify_deepseek_template_name``),
    # not the full path, or a plain-``deepseek`` regex here would also fire
    # on a non-Coder-V2 checkpoint stored beneath a ``…/DeepSeek-Coder-V2/``
    # parent directory. A full-path regex in this table cannot express
    # "canonical model-name segment only" without diverging from the
    # classifier's segment scope (codex rounds 4-5). Coder-V2 detection is
    # therefore handled in ``detect_model_config`` via the shared
    # ``_is_deepseek_coder_v2_name`` helper, BEFORE this generic
    # ``deepseek`` fallback runs. The classifier reuses the same helper, so
    # routing and misbind-validation stay in lock-step.
    #
    # DeepSeek (V2.5 and older) — no reasoning parser
    (
        re.compile(r"deepseek", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="deepseek",
            reasoning_parser=None,
        ),
    ),
    # UI-TARS (ByteDance) — Qwen2-VL / Qwen2.5-VL based GUI-agent VLM.
    # Wire format is the literal ``Action: verb(kwargs)`` Computer-Use
    # shape (see rapid_mlx.tool_parsers.ui_tars_tool_parser). MUST come
    # BEFORE any generic Qwen2/Qwen2.5 pattern would otherwise match —
    # full HF paths like ``mlx-community/UI-TARS-7B-DPO-4bit`` should
    # resolve here, not to the generic Qwen3 fallback.
    (
        re.compile(r"ui[-_]?tars", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="ui_tars",
            reasoning_parser="ui_tars",
            is_hybrid=False,
            # UI-TARS uses Qwen2-VL/Qwen2.5-VL mrope; spec decode hasn't
            # been benched on the VLM variant. Keep off until verified
            # to avoid silent quality regressions (mirrors the gemma 3n
            # / phi-3.5 conservative defaults).
            supports_spec_decode=False,
        ),
    ),
    # Qwopus (Qwen3.5 distilled with Claude Opus reasoning) — hybrid base
    (
        re.compile(r"qwopus", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="qwen3",
            is_hybrid=True,
            supports_spec_decode=False,
        ),
    ),
    # VibeThinker (Weibo AI reasoning derivative, base = Qwen2.5-Coder-3B).
    # Pure-attention Qwen2 architecture; chat template does NOT inject
    # ``<think>`` — the model emits ``<think>...</think>`` autonomously on
    # every response. ``deepseek_r1`` parser handles that "model decides"
    # contract (same as DeepSeek-R1 distill on Qwen base).
    #
    # 2026-06-17 VibeThinker live test (PR for #708 follow-up): although
    # the upstream model card disowns tool calling, the inherited Qwen2
    # vocab carries the ``<tool_call>`` / ``</tool_call>`` and
    # ``<function=...>`` tokens AND the live test confirmed the 3B-8bit
    # weights emit BOTH shapes when prompted with tools (Test 4 of the
    # live-test report). Wire ``hermes`` parser so the bare
    # ``<function=name>...</function>`` shape (which the OutputRouter
    # token-fallback misses) lands in ``tool_calls`` instead of leaking
    # as raw text into ``content``.
    #
    # Placed before the generic ``qwen`` regex would have been (there is
    # none today) — this pattern is the only signal for full-HF-path
    # serves of ``WeiboAI/VibeThinker-3B`` or
    # ``mlx-community/VibeThinker-3B-*`` that miss the alias lookup.
    (
        re.compile(r"vibethinker", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            # ``vibethinker`` parser — DeepSeek-R1 variant with a 1024-char
            # no-tag threshold for the preamble-before-``<think>`` shape
            # (codex r2 P2 — keeps the base ``deepseek_r1`` threshold at 64
            # for distilled-on-Qwen aliases that DO open with ``<think>``
            # immediately).
            reasoning_parser="vibethinker",
        ),
    ),
    # Qwen3-Coder-Next / Qwen3-Next — hybrid linear attention, BEFORE
    # the generic Qwen3-Coder regex (which would otherwise win and tag
    # this as pure-attention by mistake).
    (
        re.compile(r"qwen3[-_]?(coder[-_]?next|next)", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="qwen3_coder_xml",
            reasoning_parser=None,
            is_hybrid=True,
            supports_spec_decode=False,
            # Coder-Next is hybrid Gated-DeltaNet + MoE: DFlash draft-model
            # decoding is unsupported. This mirrors the alias profiles so a
            # user serving the raw HF path (no alias) gets the same safe
            # gate. ``is_moe`` is not a ModelConfig field (it lives only on
            # AliasProfile), so the MoE fact is carried by the aliases; the
            # direct-path only needs the hybrid + capability gates.
            supports_dflash=False,
        ),
    ),
    # Qwen3.6 MoE (A3B / A10B / generic MoE markers) — hybrid
    # GatedDeltaNet + sparse experts, XML tool format. r6-A R6-C1: the
    # earlier bare ``qwen3\.6`` regex also fired on the DENSE 27B variant
    # (mlx-community/Qwen3.6-27B-4bit, model_type=qwen3_5), which carries
    # GatedDeltaNet layers but wedges on metal::malloc when the engine
    # opts into the hybrid throttle + prefix-boundary snapshot path. The
    # MoE-marker gate keeps the hybrid stamp ON for the A3B (35B) MoE
    # variants that actually need it, while the dense 27B falls through
    # to the generic Qwen3 fallback (pure-attention contract).
    (
        re.compile(r"qwen3\.6.*(a3b|a10b|moe)", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="qwen3_coder_xml",
            reasoning_parser="qwen3",
            is_hybrid=True,
            supports_spec_decode=False,
        ),
    ),
    # Qwen3.6 dense (non-MoE) — same XML tool format, but NOT hybrid for
    # routing purposes (see the MoE branch above for the r6-A R6-C1
    # rationale: dense GatedDeltaNet variants wedge under the hybrid
    # scheduler path on Metal).
    (
        re.compile(r"qwen3\.6", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="qwen3_coder_xml",
            reasoning_parser="qwen3",
        ),
    ),
    # MiniCPM-V 4.7 uses Qwen3.5 backbones and parameterized XML tools.
    # Match before older MiniCPM text families; retain the dense/MoE serving
    # policy used by the corresponding Qwen3.5 backbones.
    (
        re.compile(r"minicpm[-_]v[-_]?4[._]7[-_].*(?:a3b|moe)", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="qwen3_coder_xml",
            reasoning_parser="qwen3",
            is_hybrid=True,
            is_hybrid_explicit=True,
            is_moe=True,
            supports_spec_decode=False,
        ),
    ),
    (
        re.compile(r"minicpm[-_]v[-_]?4[._]7(?:[-_]|$)", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="qwen3_coder_xml",
            reasoning_parser="qwen3",
            is_hybrid=False,
            is_hybrid_explicit=True,
            supports_spec_decode=False,
        ),
    ),
    # MiniCPM5 text models: any build of them (such as an 8-bit mirror) writes
    # the same tool calls as the three with an alias.
    (
        re.compile(r"minicpm[-_]?5[-_].*a\d+(?:\.\d+)?b", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="minicpm",
            reasoning_parser="qwen3",
            is_moe=True,
            supports_spec_decode=False,
        ),
    ),
    (
        re.compile(r"minicpm[-_]?5(?:[-_]|$)", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="minicpm",
            reasoning_parser="qwen3",
            supports_spec_decode=False,
        ),
    ),
    # Qwen3.5 MoE (A3B / A10B / generic MoE markers) — hybrid
    # GatedDeltaNet + sparse experts (model_type=qwen3_5_moe). Must come
    # before the generic Qwen3 regex. r6-A R6-C1: the prior bare
    # ``qwen3\.5`` regex also stamped DENSE variants
    # (mlx-community/Qwen3.5-4B-MLX-4bit, model_type=qwen3_5) as hybrid,
    # which surfaces as a ``metal::malloc`` Resource-limit (499000) wedge
    # on every generation step — the hybrid scheduler's allocation
    # pattern is incompatible with the dense GatedDeltaNet cache layout
    # at the 4B/9B/27B sizes. Restricting the hybrid stamp to MoE markers
    # keeps the A3B (35B) / A10B (122B) variants on the correct path
    # while dense siblings fall through to the generic Qwen3 fallback.
    (
        re.compile(r"qwen3\.5.*(a3b|a10b|moe)", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="qwen3",
            is_hybrid=True,
            supports_spec_decode=False,
        ),
    ),
    # Qwen3.5 dense (non-MoE) — same hermes tool format, but NOT hybrid
    # for routing purposes (see the MoE branch above for the r6-A R6-C1
    # rationale).
    (
        re.compile(r"qwen3\.5", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="qwen3",
        ),
    ),
    # Bonsai 2 (prism-ml/Ternary-Bonsai-2-*) — a Qwen3.5-class checkpoint
    # shipped as a rotated 2-bit Hadamard pack (model_type=prism_hadamard_qwen35,
    # base_model_type=qwen3_5). The custom top-level model_type means the
    # qwen3.5 regexes above never fire on the raw HF path, so a user who serves
    # the repo id directly (#3547) would otherwise get no parsers and see the
    # bare <think> scratchpad in the answer. The pack decodes to the standard
    # Qwen3 hermes-tool + <think> reasoning contract, so stamp those here. Left
    # is_hybrid unset on purpose: the GatedDeltaNet ArraysCache is auto-detected
    # as hybrid (serialized MLLM lane) from the checkpoint, which is correct for
    # this pack. The trailing separator in the regex keeps it off the v1
    # ``Ternary-Bonsai-27B`` sibling ("bonsai-2" vs "bonsai-27").
    (
        re.compile(r"ternary[-_.]bonsai[-_.]2(?=[-_.])", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="qwen3",
        ),
    ),
    # Ornith-1.5 (NVIDIA-adjacent open LLM family, MIT) — Qwen3.5 hybrid
    # arch (model_type=qwen3_5 / qwen3_5_moe). The MLX checkpoints are
    # unquantized bf16; the family splits on MoE marker the same way the
    # qwen3.5 family does. 35B-A3B is sparse expert + GatedDeltaNet hybrid
    # (needs the hybrid scheduler); 9B is the dense GatedDeltaNet sibling
    # that wedges on metal::malloc under the hybrid path, so it is pinned
    # non-hybrid via ``is_hybrid_explicit``. Both ship the Qwen3 XML
    # tool/thinking contract (Qwen2Tokenizer with ``<|im_end|>``), so they
    # use hermes tool + qwen3 reasoning parsers. ``supports_spec_decode``
    # is False family-wide (GatedDeltaNet rules out self-spec).
    (
        re.compile(
            r"(?:^|[/\\])ornith[-_.]1[-_.]5[^/\\]*"
            r"[-_.](35b|a3b|moe)(?=[-_.]|$)[^/\\]*$",
            re.IGNORECASE,
        ),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="qwen3",
            is_hybrid=True,
            is_moe=True,
            supports_spec_decode=False,
        ),
    ),
    (
        re.compile(
            r"(?:^|[/\\])ornith[-_.]1[-_.]5[^/\\]*"
            r"[-_.](9b|dense)(?=[-_.]|$)[^/\\]*$",
            re.IGNORECASE,
        ),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="qwen3",
            is_hybrid=False,
            is_hybrid_explicit=True,
            supports_spec_decode=False,
        ),
    ),
    # Qwen3-Coder (older, pure-attention) — not Coder-Next
    (
        re.compile(r"qwen3[-_]?coder", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser=None,
        ),
    ),
    # Qwen3 non-thinking variants — these explicitly DO NOT emit
    # ``<think>...</think>`` and the qwen3 reasoning parser's Case-4
    # fallback ("no tags + ``enable_thinking=True`` → all output is
    # reasoning", #575) duplicates the entire response into BOTH
    # ``content`` and ``reasoning_content`` when the client passes
    # ``enable_thinking=True``. The 2026-06-18 fuzz battery against PR
    # #714 caught this on the Qwen3-VL-2B-Instruct and
    # Qwen3-4B-Instruct-2507 4-bit MLX repacks.
    #
    # MUST come BEFORE the generic ``qwen3`` regex below. The Thinking
    # sibling (Qwen3-4B-Thinking-2507) takes the family default since
    # ``thinking`` won't match either of these.
    (
        re.compile(
            r"qwen3[-_]?(?:vl[-_]?2b|4b[-_]?instruct)",
            re.IGNORECASE,
        ),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser=None,
        ),
    ),
    # Qwen3 (pure attention, the original Qwen3 line)
    (
        re.compile(r"qwen3", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="qwen3",
        ),
    ),
    # GLM family (GLM-4.5, GLM-4.7)
    (
        re.compile(r"glm[-_]?4", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="glm47",
            reasoning_parser=None,
        ),
    ),
    # Cohere Command typed-channel protocol used by North Mini Code.
    (
        re.compile(r"north[-_]?mini", re.IGNORECASE),
        ModelConfig(
            tool_call_parser=None,
            reasoning_parser="cohere_command4",
        ),
    ),
    # MiniMax M2.5
    (
        re.compile(r"minimax", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="minimax",
            reasoning_parser="minimax",
        ),
    ),
    # GPT-OSS
    (
        re.compile(r"gpt[-_]?oss", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="harmony",
            reasoning_parser="harmony",
        ),
    ),
    # Kimi
    (
        re.compile(r"kimi", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="kimi",
            reasoning_parser=None,
        ),
    ),
    # Mistral family — Hermes-on-Mistral SFTs, Magistral, Ministral,
    # Mistral, Devstral (#1071). This entry keeps the family at its
    # ORIGINAL precedence (after DeepSeek/Qwen/GLM/Kimi, before Gemma/
    # Hermes/Llama), so a compound name like ``DeepSeek-R1-Distill-Mistral``
    # still resolves to its higher-priority family. The regex is only a
    # cheap full-path pre-filter; the ``_MISTRAL_FAMILY_SENTINEL`` marker
    # makes ``detect_model_config`` delegate the real decision to the
    # model-name-SEGMENT-scoped ``_detect_mistral_family_config`` resolver.
    # If that resolver returns ``None`` (the family token is only in a
    # parent dir / org, not the model name), the loop simply continues —
    # so a family-named parent directory cannot steal an unrelated model.
    (
        re.compile(r"ministral|mistral|devstral|magistral", re.IGNORECASE),
        _MISTRAL_FAMILY_SENTINEL,
    ),
    # Meta Muse Glimmer — ATEM function-calls blocks on recipient-routed
    # channels; reasoning on the ``to=self`` channel.
    (
        re.compile(r"muse[-_]?glimmer", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="muse",
            reasoning_parser="muse",
        ),
    ),
    # inclusionAI Ling 3.0 / 2.6 (bailing_hybrid — vendored KDA+MLA MoE
    # backbone, PR pending). Wire: GLM-4.7-style <arg_key>/<arg_value>
    # tool envelope (verified against the chat template rendering) and
    # standard <think> reasoning with the template pre-injecting the
    # opener on the generation prompt ("detailed thinking on").
    # KDA linear-attention layers produce ArraysCache -> hybrid lane.
    (
        re.compile(r"(?:^|/)ling[-_.]?(?:3[._-]0|2[._-]6)(?![0-9])", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="glm47",
            reasoning_parser="qwen3",
            is_hybrid=True,
            supports_spec_decode=False,
        ),
    ),
    # Gemma 4 (native tool format)
    (
        re.compile(r"gemma[-_]?4", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="gemma4",
            reasoning_parser="gemma4",
        ),
    ),
    # Gemma 3n — on-device multimodal (text+image+audio). The chat
    # template does NOT define tool-call special tokens, and the 2026-
    # 06-18 fuzz battery against PR #714 confirmed the model ignores
    # tool prompts entirely (returns prose, not a parseable envelope).
    # ``tool_call_parser=hermes`` advertised tool capability the model
    # cannot honour. Match BEFORE the generic ``gemma`` regex so the
    # 3n variants resolve to ``tool_call_parser=None``.
    (
        re.compile(r"gemma[-_]?3n", re.IGNORECASE),
        ModelConfig(
            tool_call_parser=None,
            reasoning_parser=None,
        ),
    ),
    # Gemma 2/3 (hermes format)
    (
        re.compile(r"gemma", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser=None,
        ),
    ),
    # Hermes (fine-tuned Llama etc.)
    (
        re.compile(r"hermes", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser=None,
        ),
    ),
    # Nanbeige 4.x (Nanbeige LLM Lab) — model_type=llama under the hood
    # at the 3B preview, but the model is NOT a vanilla LLaMA-3 chat
    # checkpoint: its chat template + tool format are upstream-Nanbeige,
    # not Meta-Llama. Letting the bare HF path fall through to the
    # generic ``llama`` regex below would mis-tag ``tool_call_parser=llama``
    # and silently break tool calls. Pin to the safer ``hermes`` fallback.
    # Smoke test (PR #715 batch): Nanbeige4.1-3B emits autonomous
    # ``<think>...</think>`` blocks on every response — verified by a
    # local ``rapid-mlx serve nanbeige4.1-3b-4bit`` + chat completion
    # where the assistant content opened with ``<think>\n...`` despite
    # no template-level injection. Use ``deepseek_r1`` reasoning parser
    # (same "model decides" contract as VibeThinker / DeepSeek-R1
    # distill on a Qwen base) so the block lands in
    # ``reasoning_content`` instead of leaking into ``content``.
    # MUST come BEFORE the ``llama`` regex below — first-match-wins.
    (
        re.compile(r"nanbeige", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="deepseek_r1",
        ),
    ),
    # Llama (Llama 3.x and earlier)
    # Note: Llama 4 Scout/Maverick (109B/400B params) deliberately NOT added —
    # too large to run on the typical Mac the project targets, so the
    # validation burden (pr_validate × all agents) is not justified.
    (
        re.compile(r"llama", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="llama",
            reasoning_parser=None,
        ),
    ),
    # Phi-4-mini-reasoning — Microsoft's math-tuned 3.8B reasoning
    # variant of Phi-4-mini. The chat template does NOT inject any
    # ``<think>`` tag (the only special tokens are ``<|user|>`` /
    # ``<|assistant|>`` / ``<|end|>`` / ``<|tool_call|>`` — verified
    # via tokenizer_config.json), but the model emits
    # ``<think>...</think>`` autonomously on every response (smoke-
    # verified: ``Say hi`` returned ``<think>\nOkay, I need to say hi
    # in three words...`` as the assistant content with the deepseek_r1
    # parser disabled). Use ``deepseek_r1`` — same "model decides"
    # contract as VibeThinker / R1-distill / Nanbeige4.1 — so the block
    # lands in ``reasoning_content`` instead of leaking into ``content``.
    # MUST come BEFORE the generic ``phi[-_]?[34]`` regex below.
    (
        re.compile(r"phi[-_]?4[-_]?mini[-_]?reasoning", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="deepseek_r1",
        ),
    ),
    # Phi-3.5-mini — the chat template only defines ``<|user|>`` /
    # ``<|assistant|>`` / ``<|end|>`` (no ``<tool_call>`` special token);
    # the 2026-06-18 fuzz battery against PR #714 confirmed the model
    # ignores tool prompts. Pin ``tool_call_parser=None`` BEFORE the
    # generic ``phi`` regex so the bare-HF-path serves don't advertise
    # tool capability the model cannot honour. The Phi-4 family (which
    # CAN tool-call) and Phi-4-mini-reasoning (handled above) are
    # unaffected.
    (
        re.compile(r"phi[-_]?3\.?5", re.IGNORECASE),
        ModelConfig(
            tool_call_parser=None,
            reasoning_parser=None,
        ),
    ),
    # Phi
    (
        re.compile(r"phi[-_]?[34]", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser=None,
        ),
    ),
    # ---------- 2026 model families ----------
    # IBM Granite 4 (model_type=granitemoehybrid) — Mamba2 + Transformer
    # MoE with NoPE. Hybrid arch → spec decode disabled. Tool format is
    # IBM-custom; hermes is the closest existing parser as a fallback.
    # Granite 4 does NOT emit ``<think>...</think>`` reasoning blocks
    # (verified via SSE inspection: every content delta is plain text).
    # Setting ``reasoning_parser=qwen3`` here would route ALL output
    # into ``reasoning_content`` because the qwen3 parser stays in the
    # reasoning state until it sees a ``</think>`` close tag.
    (
        re.compile(r"granite[-_]?4", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser=None,
            is_hybrid=True,
            supports_spec_decode=False,
        ),
    ),
    # SmolLM3 (HuggingFace, model_type=smollm3) — pure-attention dense
    # with /think /no_think dual modes. Best-in-class at 3B.
    (
        re.compile(r"smollm3", re.IGNORECASE),
        ModelConfig(
            tool_call_parser="hermes",
            reasoning_parser="qwen3",
        ),
    ),
    # Tencent Hy3 / Hunyuan 3 (295B/21B active MoE, 166 GB at 4-bit) is
    # served via the vendored ``rapid_mlx/models/hy_v3.py`` shim (PR
    # #1069) — Ultra-only launch, gated by the ``min_memory_gb: 192``
    # metadata on the ``hy3-preview-4bit`` alias. PR-2 (#1069 follow-up)
    # wires the suffix-tolerant ``hy_v3`` tool + reasoning parsers so a
    # direct HF path serve (``mlx-community/Hy3-preview-4bit``, or any
    # future Hy3 quant re-upload) auto-configures without requiring the
    # alias-profile lookup path.
    #
    # Codex round-4 BLOCKING #1 (PR #1070): the earlier form was
    # unanchored (``hy3|hy-v3|hunyuan.?3``), matching substrings inside
    # unrelated HF paths (``mymodelhy3embedded``, ``not-hunyuanx3-test``)
    # and auto-wiring them to the Hy3 parsers. Tighten to a family-boundary
    # form: start-of-string OR a path/name separator (``/`` ``_`` ``.`` ``-``)
    # precedes the family root.
    #
    # codex R11 BLOCKING: the TRAILING class must NOT include ``/`` — else a
    # non-Hy3 model living under an HF org / local parent directory named
    # ``hy3`` (``hy3/qwen-model``, ``some/hy3/nested-qwen``) was auto-wired to
    # the Hy3 parsers because the ``hy3`` PARENT segment matched. The family
    # root must sit in the FINAL path segment (the repo/alias name), so the
    # root is followed by end-of-string OR an in-segment continuation
    # (``_`` ``.`` ``-``), never a ``/`` path boundary. This still matches
    # ``mlx-community/Hy3-preview-4bit``, bare ``hy3``, and ``org/hy3`` while
    # rejecting a mere parent/namespace segment.
    (
        re.compile(
            r"(?:^|[/_.\-])(?:hy3|hy-v3|hunyuan[-_]?3)(?:$|[_.\-])",
            re.IGNORECASE,
        ),
        ModelConfig(
            tool_call_parser="hy_v3",
            reasoning_parser="hy_v3",
        ),
    ),
    (
        re.compile(r"(?:^|/)flint(?:$|[-_.][^/]*)$", re.IGNORECASE),
        ModelConfig(
            is_moe=True,
            is_hybrid_explicit=True,
            tool_call_parser="glm47",
            reasoning_parser="qwen3",
            is_hybrid=False,
            supports_spec_decode=False,
        ),
    ),
    # Pure recurrent / linear-attention families (Mamba, Jamba, RWKV).
    # Tool/reasoning parsers unknown → leave defaults; capability flags
    # block batched-verify-style optimizations.
    (
        re.compile(r"mamba|jamba|rwkv", re.IGNORECASE),
        ModelConfig(
            is_hybrid=True,
            supports_spec_decode=False,
        ),
    ),
]


# Resolution log de-dup. detect_model_config() is called from cli.py,
# server.py, engine_core.py, and pflash.py during a single ``serve`` boot;
# without this gate the user sees the same multi-line INFO 2-4 times
# back-to-back. Keyed on model_path so distinct models still each log
# once. Process-local — a fresh worker process logs anew, which is what
# we want.
_logged_resolutions: set[str] = set()


def _reset_resolution_log_cache() -> None:
    """Test hook: clear the de-dup set between cases."""
    _logged_resolutions.clear()


def _log_resolution_once(model_path: str, message: str) -> None:
    if model_path in _logged_resolutions:
        return
    _logged_resolutions.add(model_path)
    logger.info(message)


def _detect_mistral_family_config(model_path: str) -> ModelConfig | None:
    """Segment-scoped resolver for the whole Mistral family (#1071).

    Classifies on the MODEL-NAME SEGMENT (via ``_extract_model_name_segment``
    so HF cache layouts like ``models--<org>--<name>/snapshots/<sha>``
    resolve to the canonical name), NOT the full path. This is deliberate:
    the generic ``_MODEL_PATTERNS`` loop searches ``<parent>/<name>``,
    which would mis-route a model that merely lives under a family-named
    PARENT directory / org (``/cache/mistral/models/Llama-…``,
    ``ministral-labs/Llama-…``). Doing the Mistral-family classification on
    the segment avoids that collision class entirely.

    Priority order (first match wins):

    1. **Hermes-on-Mistral SFTs** (``Hermes-2-Pro-Mistral-7B``,
       ``OpenHermes-2.5-Mistral-7B``) — carry ``mistral`` in the name but
       emit ``<tool_call>`` XML, so → ``hermes``. Order-independent (both
       ``Hermes-…-Mistral`` and ``Mistral-…-Hermes`` count).
    2. **Magistral** (Mistral reasoning variant) — emits ``<think>…</think>``
       so keeps ``reasoning_parser="qwen3"``; tool calls are the native
       ``[TOOL_CALLS]`` envelope → ``mistral``.
    3. **Ministral** — Mistral AI's small family; bare ``mistral`` does not
       substring-match "Ministral", hence the explicit token → ``mistral``.
    4. **Mistral / Devstral** (model_type=mistral3) — native
       ``[TOOL_CALLS]name[ARGS]{json}`` envelope → ``mistral``.

    Returns ``None`` when the segment is not a Mistral-family model, so the
    caller falls through to the ``_MODEL_PATTERNS`` loop.

    Family tokens are matched on separator/word boundaries within the
    segment (not bare substrings) so incidental substrings like
    ``NotMistral-7B``, ``Llama-Mistralized-70B``, or ``Administral`` do NOT
    classify as Mistral family.
    """
    segment = _extract_model_name_segment(model_path).lower()

    def _has_token(token: str) -> bool:
        # Family token on BOTH-side boundaries: preceded by start-of-segment
        # or a name separator (``-`` ``_`` ``.`` ``/`` whitespace), and
        # followed by end-of-segment, a separator, or a digit
        # (``mistral7b``). Prevents both leading overmatch (``notmistral``)
        # and trailing overrun (``mistralized`` / ``administral``).
        return (
            re.search(rf"(?:^|[/_.\-\s]){token}(?:$|[/_.\-\s\d])", segment) is not None
        )

    # ``hermes`` is a distinctive brand that legitimately appears as a word
    # SUFFIX (``OpenHermes``), so only its TRAILING boundary is enforced —
    # a leading letter run is allowed. Incidental-substring risk is
    # negligible for this token.
    has_hermes = re.search(r"hermes(?:$|[/_.\-\s\d])", segment) is not None

    has_mistral = _has_token("mistral")
    has_ministral = _has_token("ministral")
    has_devstral = _has_token("devstral")
    has_magistral = _has_token("magistral")

    # (1) Hermes-on-Mistral SFTs — emit <tool_call> XML, stay on hermes.
    if has_hermes and (has_mistral or has_ministral):
        return ModelConfig(tool_call_parser="hermes", reasoning_parser=None)

    # (2) Magistral — mistral tool envelope + qwen3 reasoning wrapper.
    if has_magistral:
        return ModelConfig(tool_call_parser="mistral", reasoning_parser="qwen3")

    # (3) Ministral, and (4) Mistral / Devstral — all native [TOOL_CALLS].
    if has_ministral or has_mistral or has_devstral:
        return ModelConfig(tool_call_parser="mistral", reasoning_parser=None)

    return None


def _metadata_model_types(config: dict[str, Any]) -> frozenset[str]:
    """Return top-level and text-backbone model types from a config."""
    types: set[str] = set()
    for candidate in (config, config.get("text_config")):
        if not isinstance(candidate, dict):
            continue
        model_type = candidate.get("model_type")
        if isinstance(model_type, str):
            types.add(model_type.lower())
    return frozenset(types)


def config_declares_linear_attention(config: dict | None) -> bool:
    """Whether the language backbone declares recurrent/linear attention.

    This architecture signal is shared by model auto-detection and prefix-cache
    admission. Keeping it beside checkpoint metadata resolution prevents those
    consumers from independently classifying the same config.
    """
    if not isinstance(config, dict):
        return False

    text_config = config.get("text_config")
    language_config = text_config if isinstance(text_config, dict) else config
    if language_config.get("model_type") == "nemotron_h_puzzle":
        return True
    layer_types = (
        language_config.get("layer_types")
        or (
            language_config.get("block_types")
            if language_config.get("model_type") == "dory2"
            else None
        )
        or (
            language_config.get("layers_block_type")
            if language_config.get("rapid_mlx_nemotron_h") is True
            else None
        )
        or []
    )
    if any(
        isinstance(layer_type, str)
        and any(
            marker in layer_type.lower() for marker in ("linear", "mamba", "recurrent")
        )
        for layer_type in layer_types
    ):
        return True
    return any(
        isinstance(model_type, str)
        and any(
            marker in model_type.lower()
            for marker in ("mamba", "recurrent", "qwen3_next")
        )
        for model_type in (language_config.get("model_type"), config.get("model_type"))
    )


def _chat_template_environment():
    """Build a Jinja environment that PARSES Transformers chat templates.

    Transformers compiles chat templates with a specific environment (see
    ``transformers.utils.chat_template_utils._cached_compile_jinja_template``):
    an ``ImmutableSandboxedEnvironment`` with ``trim_blocks``/``lstrip_blocks``
    and ``extensions=[AssistantTracker, jinja2.ext.loopcontrols]``. Valid
    templates therefore use constructs a bare ``jinja2.Environment`` rejects at
    parse time — the ``{% generation %}...{% endgeneration %}`` block (a custom
    ``generation`` tag registered by ``AssistantTracker``) and loop-control
    statements (``{% break %}`` / ``{% continue %}``). We only ever ``.parse()``
    the template (to extract ``TemplateData`` literals and undeclared
    variables); we never render it. So we mirror the SAME extension set that
    makes those constructs parse, but need not replicate the sandbox or the
    runtime rendering hooks.

    The ``_GenerationExtension`` below ports the parse behaviour of
    Transformers' ``AssistantTracker`` (``tags = {"generation"}``; consumes the
    block up to ``endgeneration``) so ``{% generation %}`` parses identically.
    """
    import jinja2
    import jinja2.ext

    class _GenerationExtension(jinja2.ext.Extension):
        # Mirror transformers.utils.chat_template_utils.AssistantTracker: the
        # ``generation`` tag brackets assistant-generated spans. We only need
        # its PARSE behaviour (consume the body up to ``endgeneration``) so a
        # template that uses it does not raise TemplateSyntaxError; the tracked
        # output is a rendering concern we never reach.
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return jinja2.nodes.CallBlock(
                self.call_method("_noop"), [], [], body
            ).set_lineno(lineno)

        def _noop(self, caller):  # pragma: no cover - never rendered
            return caller()

    return jinja2.Environment(
        extensions=[_GenerationExtension, jinja2.ext.loopcontrols]
    )


# Cap on the number of distinct output paths enumerated per template.  Real
# chat templates emit a tool contract inside a single ``if``/``for`` block, so
# a small handful of paths cover every legitimate case.  If a pathological
# template exceeds this, path enumeration stops growing: the effect is a
# conservative "no native-tool contract detected" (safe text fallback), never a
# fabricated cross-branch match.
_MAX_TEMPLATE_OUTPUT_PATHS = 256

# Cumulative byte budget for path enumeration (codex #5).  The path-COUNT cap
# above bounds the number of alternatives but NOT the total work: a large
# template could retain up to ``_MAX_TEMPLATE_OUTPUT_PATHS`` paths each many KiB
# long, so the concatenated material is O(paths × template_size).  Once the
# summed length of all accumulated paths crosses this budget, enumeration
# aborts and fails SAFE (an empty path set → "no native-tool contract
# detected" → text fallback).  8 MiB is far above any real chat template
# (largest observed ≈ tens of KiB) yet caps a pathological input's work.  This
# is defensive against trusted load-time input only.
_MAX_TEMPLATE_OUTPUT_BYTES = 8 * 1024 * 1024

# Bound on macro-call resolution (FIX #3).  Reachable ``{{ macro() }}`` calls to
# locally-defined macros are expanded so tool XML defined in a macro body and
# CALLED on a render path is still detected — but recursion is capped to avoid
# blowups from deep or (mutually) recursive macro chains.
_MAX_MACRO_RESOLUTION_DEPTH = 8


class _MacroCtx:
    """Resolution context threaded through path analysis (FIX #3).

    ``macros`` maps a locally-defined macro name to its body node list.
    ``active`` is the set of macro names currently being expanded on this call
    stack (cycle guard).  ``depth`` bounds total expansion nesting.  A default
    (empty-``macros``) context makes macro resolution a no-op, so callers that
    do not pre-collect macros keep the pre-FIX-#3 behaviour.
    """

    __slots__ = ("macros", "active", "depth")

    def __init__(self, macros=None, active=None, depth=0):
        self.macros = macros or {}
        self.active = active or frozenset()
        self.depth = depth


_EMPTY_MACRO_CTX = _MacroCtx()


def _collect_macro_bodies(node) -> dict:
    """Map every locally-defined ``{% macro name %}`` to its body node list.

    Walks the WHOLE parsed AST (macros may be defined anywhere, including inside
    blocks) via ``find_all`` so a call reachable on a render path can be
    resolved regardless of where the macro was declared.
    """
    from jinja2 import nodes

    macros: dict = {}
    for macro in node.find_all(nodes.Macro):
        # Last definition wins, mirroring jinja2's runtime rebinding semantics.
        macros[macro.name] = macro.body
    return macros


def _resolve_macro_call(node, ctx: "_MacroCtx"):
    """If ``node`` is a bare call to a locally-defined macro, return its body's
    output paths (bounded); otherwise return ``None``.

    Recognises the reachable-call shape ``{{ emit(...) }}`` → jinja2 ``Call``
    whose ``.node`` is a ``Name`` (``ctx='load'``) bound to a collected macro.
    Attribute/dynamic callees (``{{ x.emit() }}``) are intentionally NOT
    resolved — they are not locally-defined macros in the template namespace.
    """
    from jinja2 import nodes

    if not isinstance(node, nodes.Call):
        return None
    callee = node.node
    if not isinstance(callee, nodes.Name):
        return None
    name = callee.name
    body = ctx.macros.get(name)
    if body is None:
        return None
    # Cycle / depth guard: a macro that (transitively) calls itself, or a chain
    # deeper than the cap, contributes an empty path rather than looping.
    if name in ctx.active or ctx.depth >= _MAX_MACRO_RESOLUTION_DEPTH:
        return [""]
    child_ctx = _MacroCtx(
        macros=ctx.macros,
        active=ctx.active | {name},
        depth=ctx.depth + 1,
    )
    return _sequence_output_paths(body, child_ctx)


def _node_output_paths(node, ctx: "_MacroCtx" = _EMPTY_MACRO_CTX) -> list[str]:
    """Return the possible literal-output strings a single AST node can emit.

    Each returned string is the concatenation of literals along ONE reachable
    control-flow path through ``node``.  Mutually exclusive ``{% if %}`` /
    ``{% elif %}`` / ``{% else %}`` branches become SEPARATE alternatives — the
    opening fragment from one branch is never concatenated with the closing
    fragment of a sibling branch.

    ``ctx`` carries the macro-resolution state (FIX #3); the default empty
    context makes macro-call resolution a no-op.
    """
    from jinja2 import nodes

    if isinstance(node, nodes.TemplateData):
        return [node.data]
    if isinstance(node, nodes.Output):
        # ``Output.nodes`` interleaves literal ``TemplateData`` with printed
        # expressions ``{{ ... }}``; only the literals are known statically.
        return _sequence_output_paths(node.nodes, ctx)
    # A reachable ``{{ macro() }}`` call to a locally-defined macro renders that
    # macro's body INTO the output stream at this site (FIX #3).  Resolve it to
    # the macro body's output paths so tool XML defined in a called macro is
    # still detected.  (Uncalled macro DEFINITIONS remain empty — see the
    # ``Macro`` branch below.)
    resolved = _resolve_macro_call(node, ctx)
    if resolved is not None:
        return resolved
    if isinstance(node, nodes.If):
        alternatives: list[str] = []
        alternatives.extend(_sequence_output_paths(node.body, ctx))
        # ``elif`` chains parse as nested ``If`` nodes hanging off ``elif_``.
        for elif_node in node.elif_:
            alternatives.extend(_node_output_paths(elif_node, ctx))
        if node.else_:
            alternatives.extend(_sequence_output_paths(node.else_, ctx))
        else:
            # No ``else`` → the "condition false, emit nothing" path is real.
            alternatives.append("")
        return alternatives or [""]
    if isinstance(node, nodes.For):
        # A loop body may execute (emit its contract) or the loop may be empty
        # (emit only the ``else`` block, if any).  Both are reachable paths.
        paths = list(_sequence_output_paths(node.body, ctx))
        paths.extend(_sequence_output_paths(node.else_, ctx) if node.else_ else [""])
        return paths or [""]
    if isinstance(node, (nodes.Macro, nodes.AssignBlock)):
        # A ``{% macro %}...{% endmacro %}`` definition and a capture-only
        # ``{% set x %}...{% endset %}`` (jinja2 ``AssignBlock``) BOTH carry a
        # ``body`` list, but NEITHER renders that body into the output stream at
        # this site — a ``Macro`` emits nothing until it is *called*, and an
        # ``AssignBlock`` captures its body into a variable rather than printing
        # it (verified: ``env.from_string("{% macro m() %}X{% endmacro %}")
        # .render() == ""`` and the same for ``{% set x %}X{% endset %}``).
        # Recursing into their body (as the generic ``body`` fallthrough below
        # would) falsely enables the Hermes tool parser whenever helper macros /
        # captures contain tool XML — a common real-template shape.  So these
        # emit an EMPTY output path at their definition site (codex #3).  A
        # macro's body IS accounted for when the macro is CALLED on a render
        # path (``_resolve_macro_call`` above, FIX #3); the exclusion here only
        # suppresses the UNCALLED definition site.
        return [""]
    # Transparent wrapper blocks that DO render their body into the output
    # stream at this site: ``{% generation %}`` → ``CallBlock`` (our extension's
    # ``_noop`` caller returns ``caller()``), ``{% filter %}`` → ``FilterBlock``,
    # ``{% with %}`` → ``With``, ``{% block %}`` → ``Block``, plus ``Scope`` /
    # ``OverlayScope`` / ``ScopedEvalContextModifier``.  Recurse into their body
    # and pass the path structure through.  (``Macro`` / ``AssignBlock`` are
    # handled above precisely because they do NOT render-through.)
    body = getattr(node, "body", None)
    if isinstance(body, list):
        return _sequence_output_paths(body, ctx)
    # Statements with no literal output (Assign, Break, Continue, bare
    # expressions, …) contribute the empty string on every path.
    return [""]


def _sequence_output_paths(node_list, ctx: "_MacroCtx" = _EMPTY_MACRO_CTX) -> list[str]:
    """Cartesian concatenation of the per-node path sets for a node sequence.

    Sequential nodes are concatenated; a branching node multiplies the number
    of accumulated paths.  Growth is bounded by ``_MAX_TEMPLATE_OUTPUT_PATHS``
    (path count) AND ``_MAX_TEMPLATE_OUTPUT_BYTES`` (cumulative length, codex
    #5) to keep pathological templates cheap; either cap can only DROP a
    would-be match, never fabricate one.

    The Cartesian enumeration here is intentionally STRUCTURAL — it models
    per-node reachability (each ``If``/``For`` alternative is a real path) but
    does NOT track branch *predicates*.  In principle two independent top-level
    ``{% if tools %}`` / ``{% if not tools %}`` blocks could Cartesian-combine a
    tool-call opening fragment from one with a closing fragment from the other
    into a spuriously "reachable" contract (codex #4).  We deliberately do NOT
    thread correlated-predicate tracking through here: no real chat template
    splits a single tool-call wire contract across two mutually exclusive
    top-level conditionals, and either carrying predicates or conservatively
    rejecting cross-conditional contracts would risk FALSE NEGATIVES on genuine
    templates that legitimately span sequential blocks.  The realistic
    false-positive vector — tool XML in an uncalled ``{% macro %}`` or a
    ``{% set x %}...{% endset %}`` capture — is already removed at the node
    level in ``_node_output_paths`` (FIX A).  Predicate correlation is treated
    as over-engineering for a template shape that does not occur in practice.
    """
    paths = [""]
    for child in node_list:
        child_paths = _node_output_paths(child, ctx)
        if not child_paths:
            continue
        combined: list[str] = []
        total_bytes = 0
        capped = False
        for prefix in paths:
            for suffix in child_paths:
                combined_path = prefix + suffix
                combined.append(combined_path)
                total_bytes += len(combined_path)
                # codex #5: abort on cumulative byte budget as well as count.
                if (
                    len(combined) >= _MAX_TEMPLATE_OUTPUT_PATHS
                    or total_bytes >= _MAX_TEMPLATE_OUTPUT_BYTES
                ):
                    capped = True
                    break
            if capped:
                break
        paths = combined
        if capped:
            break
    return paths


def _template_output_paths(
    template: str | None,
) -> tuple[list[str], frozenset[str]] | None:
    """Return per-reachable-path literal outputs and declared variables.

    Unlike :func:`_template_output_contract` (which flattens every
    ``TemplateData`` node across the whole AST), this walks the parsed AST and
    keeps each ``{% if %}``/``{% else %}`` branch as a separate output path, so
    a contract that only appears when fragments from mutually exclusive
    branches are concatenated is NOT reported as present on any single path.
    """
    if template is None:
        return None
    try:
        from jinja2 import meta

        parsed = _chat_template_environment().parse(template)
        # Pre-collect locally-defined macros so reachable ``{{ macro() }}`` calls
        # can be resolved to their bodies during path analysis (FIX #3).
        ctx = _MacroCtx(macros=_collect_macro_bodies(parsed))
        paths = _sequence_output_paths(parsed.body, ctx)
        variables = frozenset(meta.find_undeclared_variables(parsed))
    except Exception:
        return None
    return paths, variables


def _template_output_contract(
    template: str | None,
) -> tuple[str, frozenset[str]] | None:
    """Return literal output text and declared variables from a Jinja template.

    Uses a Transformers-compatible parsing environment so valid chat templates
    (``{% generation %}``, ``{% break %}``/``{% continue %}``) do not silently
    disable inference by raising ``TemplateSyntaxError``.  The returned text is
    the flattened concatenation of ALL literals (used for single-token presence
    checks such as ``<think>``); branch-sensitive contract detection uses
    :func:`_template_output_paths` instead.
    """
    if template is None:
        return None
    try:
        from jinja2 import meta, nodes

        parsed = _chat_template_environment().parse(template)
        output = "".join(node.data for node in parsed.find_all(nodes.TemplateData))
        variables = frozenset(meta.find_undeclared_variables(parsed))
    except Exception:
        return None
    return output, variables


def _path_has_nested_xml_tool_contract(source: str) -> bool:
    """Return whether ONE output path contains the full nested XML tool contract.

    The tags must appear in the exact opening→closing nesting order
    ``<tool_call>`` → ``<function=`` → ``<parameter=`` → ``</parameter>`` →
    ``</function>`` → ``</tool_call>`` within this single reachable path.
    """
    tool_start = source.find("<tool_call>")
    function_start = source.find("<function=", tool_start + 1)
    parameter_start = source.find("<parameter=", function_start + 1)
    parameter_end = source.find("</parameter>", parameter_start + 1)
    function_end = source.find("</function>", parameter_end + 1)
    tool_end = source.find("</tool_call>", function_end + 1)
    return (
        tool_start != -1
        and function_start != -1
        and parameter_start != -1
        and parameter_end != -1
        and function_end != -1
        and tool_end != -1
    )


def _template_uses_parameterized_xml_tools(template: str | None) -> bool:
    """Recognise one complete, nested XML tool contract for Hermes parsing.

    The complete nested contract must appear on ONE reachable output path.  A
    template that splits the contract across mutually exclusive
    ``{% if %}``/``{% else %}`` branches (so no single path emits the whole
    thing) is rejected — flattening the whole AST would fabricate a match that
    the model never actually renders.
    """
    result = _template_output_paths(template)
    if result is None:
        return False
    paths, variables = result
    return "tools" in variables and any(
        _path_has_nested_xml_tool_contract(path) for path in paths
    )


def _template_injects_qwen_thinking(template: str | None) -> bool:
    """Recognise Qwen's ``enable_thinking`` / ``<think>`` template contract."""
    contract = _template_output_contract(template)
    if contract is None:
        return False
    source, variables = contract
    return "enable_thinking" in variables and "<think>" in source


def _detect_metadata_config(
    model_path: str, *, log_resolution: bool = True
) -> ModelConfig | None:
    """Infer a safe fallback profile from an already-downloaded checkpoint.

    This is deliberately lower priority than an alias or a dedicated family
    parser: those encode implementation-specific behavior that a generic
    template cannot know.  For an otherwise unknown repackage, however, its
    own template is the authoritative tool wire contract.  The probe is
    offline-only, so detecting a profile never adds a Hub request to startup.
    """
    metadata = read_model_metadata(model_path)
    if metadata is None:
        return None

    config = metadata.config or {}
    model_types = _metadata_model_types(config)
    settings: dict[str, Any] = {}
    reasons: list[str] = []

    # Qwen3.8 currently publishes through the qwen3_5 implementation class,
    # so ``model_type`` alone cannot distinguish it from the older dense
    # aliases whose *serving policy* is deliberately pinned non-hybrid to
    # avoid the legacy scheduler wedge.  Qwen3.8's official aliases and MTP
    # path use the SSM-safe engine and must retain the truthful architecture
    # classification even when served from a local snapshot path.
    is_qwen38 = bool(
        re.search(
            r"qwen[._-]?3[._]8(?=$|[^0-9])",
            _extract_model_name_segment(model_path),
            re.IGNORECASE,
        )
    )

    if "hy_v4_flash" in model_types:
        settings.update(
            tool_call_parser="hy_v4",
            reasoning_parser="hy_v4",
            is_moe=True,
            supports_spec_decode=False,
            is_text_only=True,
        )
        reasons.append("Hy4 Flash text runtime")
    elif "inkling2_loop" in model_types:
        settings.update(
            tool_call_parser="inkling",
            reasoning_parser="inkling",
            is_hybrid=True,
            is_hybrid_explicit=True,
            is_moe=True,
            is_text_only=True,
            supports_spec_decode=False,
        )
        reasons.append("Inkling 2 looped text architecture with convolution state")
    elif "raon1_nano" in model_types:
        settings.update(
            tool_call_parser="raon_1",
            reasoning_parser="raon_1",
            is_hybrid=True,
            is_hybrid_explicit=True,
            is_moe=False,
            is_text_only=True,
            supports_spec_decode=False,
            recommended_sampling=(("presence_penalty", 1.5), ("temperature", 0.1)),
        )
        reasons.append("Raon-1 nano hybrid text architecture")
    elif model_types & {"nemochonk", "mistral_large5"}:
        settings.update(
            tool_call_parser="mistral",
            reasoning_parser="mistral",
            is_hybrid=True,
            is_hybrid_explicit=True,
            is_moe=True,
            is_text_only=True,
            supports_spec_decode=False,
        )
        reasons.append("NemoChonk text architecture with recurrent state")
    elif "flint" in model_types:
        settings.update(
            tool_call_parser="glm47",
            reasoning_parser="qwen3",
            is_moe=True,
            is_hybrid=False,
            is_hybrid_explicit=True,
            supports_spec_decode=False,
        )
        reasons.append("Flint text architecture")
    elif "nemotron_h" in model_types and config.get("rapid_mlx_nemotron_h") is True:
        settings.update(
            is_hybrid=True,
            is_hybrid_explicit=True,
            is_moe=True,
            is_text_only=True,
            supports_spec_decode=False,
            tool_call_parser="nemotron",
            reasoning_parser="qwen3",
        )
        reasons.append("Nemotron-H precision-adapted text architecture")
    elif "dory2" in model_types:
        settings.update(
            is_hybrid=True,
            is_hybrid_explicit=True,
            is_text_only=True,
            supports_spec_decode=False,
            tool_call_parser="qwen3_coder_xml",
            reasoning_parser="qwen3",
        )
        reasons.append("Dory2 text architecture")
    elif "nemotron_h_puzzle" in model_types:
        settings.update(
            is_hybrid=True,
            is_hybrid_explicit=True,
            is_moe=True,
            supports_spec_decode=False,
            tool_call_parser="nemotron",
            reasoning_parser="qwen3",
        )
        reasons.append("Nemotron Puzzle text architecture")
    elif model_types & {"qwen4_exp", "qwen4_moe", "qwen4_moe_text"}:
        settings.update(
            is_hybrid=True,
            is_hybrid_explicit=True,
            is_moe=True,
            supports_spec_decode=False,
            experimental=True,
        )
        reasons.append("experimental Qwen4-Exp hybrid MoE architecture")
    elif "minicpmv4_7" in model_types:
        is_moe = (config.get("text_config") or {}).get("model_type") == (
            "qwen3_5_moe_text"
        )
        settings.update(
            is_hybrid=is_moe,
            is_hybrid_explicit=True,
            is_moe=is_moe,
            supports_spec_decode=False,
            tool_call_parser="qwen3_coder_xml",
            reasoning_parser="qwen3",
        )
        reasons.append("MiniCPM-V 4.7 architecture")
    elif "qwen3_5_moe" in model_types:
        settings.update(
            is_hybrid=True,
            is_hybrid_explicit=True,
            is_moe=True,
            supports_spec_decode=False,
        )
        reasons.append("Qwen3.5 MoE architecture")
    elif "qwen3_5" in model_types and is_qwen38:
        settings.update(
            is_hybrid=True,
            is_hybrid_explicit=True,
            supports_spec_decode=False,
        )
        reasons.append("Qwen3.8 hybrid GatedDeltaNet architecture")
    elif "qwen3_5" in model_types:
        # Dense Qwen3.5 caches contain linear-attention layers, but their
        # hybrid scheduler path is known to wedge on Metal.  Pinning this
        # from config matches the existing dense-Qwen aliases and prevents
        # the runtime cache probe from silently promoting it back to hybrid.
        settings.update(
            is_hybrid=False,
            is_hybrid_explicit=True,
            supports_spec_decode=False,
        )
        reasons.append("dense Qwen3.5 architecture")
    elif config_declares_linear_attention(config):
        settings.update(
            is_hybrid=True,
            is_hybrid_explicit=True,
            supports_spec_decode=False,
        )
        reasons.append("linear/recurrent attention architecture")

    if not settings.get("tool_call_parser") and _template_uses_parameterized_xml_tools(
        metadata.chat_template
    ):
        settings["tool_call_parser"] = "hermes"
        reasons.append("parameterized XML tool template")
        if any(
            model_type.startswith("qwen3") for model_type in model_types
        ) and _template_injects_qwen_thinking(metadata.chat_template):
            settings["reasoning_parser"] = "qwen3"
            reasons.append("Qwen thinking template")

    if not settings:
        return None
    profile = ModelConfig(**settings)
    if log_resolution:
        _log_resolution_once(
            model_path,
            "Auto-detected checkpoint metadata for "
            f"'{model_path}' → tool_call_parser={profile.tool_call_parser}, "
            f"reasoning_parser={profile.reasoning_parser}, "
            f"is_hybrid={profile.is_hybrid} ({', '.join(reasons)})",
        )
    return profile


def _with_checkpoint_architecture(
    family_config: ModelConfig, metadata_config: ModelConfig | None
) -> ModelConfig:
    """Overlay authoritative checkpoint architecture onto a family fallback.

    Name-family fallbacks still own parser and reasoning defaults. When the
    checkpoint itself explicitly establishes recurrent/hybrid routing,
    however, that architecture truth must reach every downstream consumer
    even when the path also happens to match a known family name.
    """
    if metadata_config is None or not metadata_config.is_hybrid_explicit:
        return family_config
    return replace(
        family_config,
        is_hybrid=metadata_config.is_hybrid,
        is_hybrid_explicit=True,
        is_moe=family_config.is_moe or metadata_config.is_moe,
        supports_spec_decode=(
            family_config.supports_spec_decode and metadata_config.supports_spec_decode
        ),
    )


def detect_model_config(model_path: str) -> ModelConfig | None:
    """Detect optimal parser config from model name/path.

    Lookup precedence:
    1. **Alias profile** (single source of truth) — if ``model_path`` is a
       known alias name (``qwen3.5-4b-4bit``) or maps to one's HF path
       (``mlx-community/Qwen3.5-4B-MLX-4bit``), return that profile's
       config directly. This guarantees per-alias granularity for any
       optimization that varies by size/quant within a family.
    Flint and Inkling checkpoint metadata precede name-family fallbacks;
    alias profiles above remain authoritative. Other architectures retain
    the existing family-first precedence.

    2. **Known-family fallback** (``_MODEL_PATTERNS``) — for non-aliased HF
       paths the user serves directly. Coarser-grained: one pattern
       covers a whole family.
    3. **Checkpoint metadata fallback** — for an otherwise unknown local
       directory or already-cached HF path, infer only documented template
       contracts and architecture safety gates.  The probe is offline-only.

    Args:
        model_path: Model name or path (e.g. "mlx-community/Qwen3.5-9B-4bit")

    Returns:
        ModelConfig if an alias profile or regex pattern matches, None
        otherwise.
    """
    profile = resolve_profile(model_path)
    if profile is not None:
        _log_resolution_once(
            model_path,
            f"Resolved alias profile for '{model_path}' → modality={profile.modality}"
            if profile.modality in ("image-gen", "video-gen")
            else f"Resolved alias profile for '{model_path}' → "
            f"tool_call_parser={profile.tool_call_parser}, "
            f"reasoning_parser={profile.reasoning_parser}, "
            f"is_hybrid={profile.is_hybrid}, "
            f"supports_spec_decode={profile.supports_spec_decode}, "
            f"suffix_tier={profile.suffix_decoding_tier}, "
            f"pflash_tier={profile.pflash_tier}, "
            f"turboquant_tier={profile.turboquant_tier}",
        )
        # The resolved profile IS a ModelProfile with every field already
        # populated — return it directly. The former field-by-field copy
        # into a fresh ModelConfig is exactly the drift surface this
        # unification removes: any AliasProfile field omitted from that
        # copy (is_moe, dflash_draft_model, recommended_sampling, modality,
        # ddtree_*, min_memory_gb) silently never reached callers of
        # detect_model_config. ``suffix_bench_speedup`` stays a tuple here;
        # consumers that index by workload key use ``.speedup_dict``.
        return profile

    # Read offline checkpoint metadata once. Family-name fallbacks still own
    # parser defaults, while explicit architecture fields from this profile
    # enrich those fallbacks before they reach serving policy.
    metadata_cfg = _detect_metadata_config(model_path, log_resolution=False)
    if metadata_cfg is not None:
        metadata = read_model_metadata(model_path)
        if metadata is not None and _metadata_model_types(metadata.config or {}) & {
            "flint",
            "hy_v4_flash",
            "inkling2_loop",
            "mistral_large5",
            "nemochonk",
        }:
            # These wire contracts belong to the checkpoint, even when a
            # renamed directory or parent matches another parser family.
            return metadata_cfg

    # DeepSeek-Coder-V2 / V2-Lite routing — handled here (not in the
    # ``_MODEL_PATTERNS`` regex table) because the decision MUST be scoped
    # to the extracted model-name SEGMENT, exactly like the misbind
    # classifier ``_classify_deepseek_template_name``. A full-path regex in
    # the table would also fire on a non-Coder-V2 checkpoint stored beneath
    # a ``…/DeepSeek-Coder-V2/`` parent directory (codex round-5 finding),
    # diverging from the classifier. Reusing ``_extract_model_name_segment``
    # + the shared ``_is_deepseek_coder_v2_name`` helper (and the same
    # ``distill`` reject the classifier applies) guarantees the two layers
    # agree for every path shape — HF repo names, local dirs, and HF-cache
    # ``models--…`` layouts. Despite the ``V2`` version tag these ship the
    # DeepSeek-V3 chat template and emit the V3 fenced-JSON tool-call body,
    # so they route to the dedicated hardened ``deepseek_v3`` parser (the
    # pre-fix alias pinned ``tool_call_parser=null``, so the raw envelope
    # leaked into ``content`` with ``tool_calls=null``). This check runs
    # BEFORE the loop so it wins over the generic ``deepseek`` fallback.
    #
    # Residual model-capability limitation (out of scope for parser
    # routing): at temperature the model sometimes invents a wrong tool
    # name/schema — a model quality issue, not parser-fixable.
    name_segment = _extract_model_name_segment(model_path.lower())
    # Qwen3.8 reuses the upstream qwen3_5 model_type but has an explicit
    # hybrid GatedDeltaNet layout and native MTP head.  Resolve it before the
    # legacy generic Qwen3 regex can classify a local snapshot as a plain
    # attention Qwen3 model.  Known aliases returned above remain the SSOT;
    # this is only the direct-HF/local-path fallback.
    if re.search(r"qwen[._-]?3[._]8(?=$|[^0-9])", name_segment, re.I):
        if metadata_cfg is not None:
            # Metadata is authoritative for hybrid/MoE safety, but the
            # architecture-only result can have no parsers even when the
            # checkpoint's Qwen template emits <think> and nested XML calls.
            # Keep experimental non-Qwen architectures on their own metadata
            # policy (for example Flash-Next's qwen4_exp checkpoint).
            if metadata_cfg.experimental:
                return metadata_cfg
            resolved = replace(
                metadata_cfg,
                tool_call_parser="qwen3_coder_xml",
                reasoning_parser="qwen3",
            )
            _log_resolution_once(
                model_path,
                "Auto-detected checkpoint metadata for "
                f"'{model_path}' → tool_call_parser={resolved.tool_call_parser}, "
                f"reasoning_parser={resolved.reasoning_parser}, "
                f"is_hybrid={resolved.is_hybrid}",
            )
            return resolved
        return ModelConfig(
            tool_call_parser="qwen3_coder_xml",
            reasoning_parser="qwen3",
            is_hybrid=True,
            is_hybrid_explicit=True,
            supports_spec_decode=False,
        )
    if _is_deepseek_coder_v2_name(name_segment):
        # The Coder-V2 marker is in the canonical model-name segment, so
        # this IS a Coder-V2 checkpoint regardless of what parent
        # directories the path carries. Resolve the parser deterministically
        # FROM THE SEGMENT here (rather than letting a ``distill`` variant
        # fall through to the ``_MODEL_PATTERNS`` loop, where a
        # ``…/DeepSeek-V3/…`` PARENT dir could hijack it to a V3-family
        # parser and diverge from the classifier). A Coder-V2 *distill* is a
        # Qwen2/Llama-arch SFT — NOT a V3-template checkpoint — so it takes
        # the legacy ``deepseek`` parser, matching the classifier's
        # ``distill`` reject. A non-distill Coder-V2 takes the hardened
        # ``deepseek_v3`` parser.
        if "distill" in name_segment:
            cfg = ModelConfig(tool_call_parser="deepseek", reasoning_parser=None)
            note = "distill SFT — legacy deepseek parser"
        else:
            cfg = ModelConfig(tool_call_parser="deepseek_v3", reasoning_parser=None)
            note = "V3 chat-template lineage — deepseek_v3 parser"
        _log_resolution_once(
            model_path,
            f"Auto-detected DeepSeek-Coder-V2 family for '{model_path}' → "
            f"tool_call_parser={cfg.tool_call_parser}, "
            f"reasoning_parser={cfg.reasoning_parser} ({note})",
        )
        cfg = _with_checkpoint_architecture(cfg, metadata_cfg)
        return cfg

    family_path = _family_match_path(model_path)
    for pattern, config in _MODEL_PATTERNS:
        # Qwen family markers belong to the checkpoint name; an organization
        # or storage parent can mention Qwen without changing the checkpoint.
        match_path = name_segment if pattern.pattern.startswith("qwen") else family_path
        if not pattern.search(match_path):
            continue
        if config is _R1_DISTILL_FAMILY_SENTINEL:
            if not re.search(r"deepseek.*r1.*distill", name_segment, re.I):
                continue
            cfg = ModelConfig(
                # R1-Distill checkpoints do not reliably emit either
                # supported DeepSeek tool wire format. Binding a parser
                # advertises tools to agents, which then accept plausible
                # fabricated prose as a tool result (#1569).
                tool_call_parser=None,
                reasoning_parser="deepseek_r1_distill",
            )
            _log_resolution_once(
                model_path,
                f"Auto-detected R1-Distill family for '{model_path}' → "
                "tool_call_parser=None, "
                "reasoning_parser=deepseek_r1_distill",
            )
            return _with_checkpoint_architecture(cfg, metadata_cfg)
        # #1071: the Mistral-family entry is a full-path pre-filter that
        # delegates to a MODEL-NAME-SEGMENT-scoped resolver. This keeps the
        # family at its original precedence (so a compound name like
        # ``DeepSeek-R1-Distill-Mistral`` still resolves to its
        # higher-priority family, which matched earlier in this loop) while
        # avoiding the parent-dir / org collision a full-path match has. If
        # the segment isn't actually a Mistral-family model NAME, the
        # resolver returns None and we keep scanning later patterns.
        if config is _MISTRAL_FAMILY_SENTINEL:
            mistral_cfg = _detect_mistral_family_config(model_path)
            if mistral_cfg is None:
                continue
            _log_resolution_once(
                model_path,
                f"Auto-detected Mistral-family model '{model_path}' → "
                f"tool_call_parser={mistral_cfg.tool_call_parser}, "
                f"reasoning_parser={mistral_cfg.reasoning_parser}",
            )
            return _with_checkpoint_architecture(mistral_cfg, metadata_cfg)
        resolved = _with_checkpoint_architecture(config, metadata_cfg)
        _log_resolution_once(
            model_path,
            f"Auto-detected model family '{pattern.pattern}' → "
            f"tool_call_parser={resolved.tool_call_parser}, "
            f"reasoning_parser={resolved.reasoning_parser}, "
            f"is_hybrid={resolved.is_hybrid}, "
            f"supports_spec_decode={resolved.supports_spec_decode}",
        )
        return resolved
    catalog_parsers = _catalog_parsers_for_checkpoint(model_path)
    if catalog_parsers is not None and (
        metadata_cfg is None
        or not (metadata_cfg.tool_call_parser or metadata_cfg.reasoning_parser)
    ):
        # No name family and no metadata parser: a local directory whose
        # config.json names a catalog architecture gets the parsers every
        # catalog alias of that architecture already shares (#6117).
        tool_parser, reasoning_parser = catalog_parsers
        metadata_cfg = (
            ModelConfig(tool_call_parser=tool_parser, reasoning_parser=reasoning_parser)
            if metadata_cfg is None
            else replace(
                metadata_cfg,
                tool_call_parser=tool_parser,
                reasoning_parser=reasoning_parser,
            )
        )
    if metadata_cfg is not None:
        _log_resolution_once(
            model_path,
            "Auto-detected checkpoint metadata for "
            f"'{model_path}' → tool_call_parser={metadata_cfg.tool_call_parser}, "
            f"reasoning_parser={metadata_cfg.reasoning_parser}, "
            f"is_hybrid={metadata_cfg.is_hybrid}",
        )
    return metadata_cfg


def _catalog_parsers_by_model_type() -> dict[str, tuple[str | None, str | None]]:
    """``model_type`` -> (tool, reasoning) parsers, only where every catalog
    alias recording that ``model_type`` agrees and at least one parser is set."""
    from .model_aliases import _load

    seen: dict[str, set[tuple[str | None, str | None]]] = {}
    for profile in _load().values():
        if profile.model_type:
            seen.setdefault(profile.model_type.lower(), set()).add(
                (profile.tool_call_parser, profile.reasoning_parser)
            )
    return {
        model_type: next(iter(pairs))
        for model_type, pairs in seen.items()
        if len(pairs) == 1 and any(next(iter(pairs)))
    }


def _catalog_parsers_for_checkpoint(
    model_path: str,
) -> tuple[str | None, str | None] | None:
    """Catalog parsers for a local checkpoint's top-level ``model_type``."""
    metadata = read_model_metadata(model_path)
    model_type = (metadata.config or {}).get("model_type") if metadata else None
    if not isinstance(model_type, str):
        return None
    return _catalog_parsers_by_model_type().get(model_type.lower())


# DeepSeek V3-template wire-shape parsers, by the sub-family each one
# OWNS. The V3 chat template and the V3.1 chat template emit DIFFERENT
# tool-call bodies inside the same outer envelope:
#
#   * ``deepseek_v3`` / ``deepseek_r1_0528`` (DeepSeekV3ToolParser):
#       body = ``function<｜tool▁sep｜>NAME\n``\`json\n{…}\n``\```
#       emitted by V3-line checkpoints whose ``chat_template.jinja`` is
#       the V3 template — vanilla V3-0324, R1-0528 (R1 retrained on V3),
#       and Coder-V2 / V2-Lite (which inherit the V3 template despite the
#       ``V2`` tag). NOT V4 / V5: an earlier "forward-cover" for those was
#       removed (#893) — their wire shape is the legacy V2.x envelope
#       today (see the note in ``_classify_deepseek_template_name``).
#
#   * ``deepseek_v31`` (DeepSeekV31ToolParser):
#       body = ``NAME<｜tool▁sep｜>{…json…}``
#       emitted by V3.1-line checkpoints — DeepSeek-V3.1-0324 etc.
#
# The two parsers were intentionally split in PR #874 (R12-5) so each
# one owns exactly one wire shape, removing the cross-shape blast radius
# the unified V3.1 parser carried. Crossing the streams — binding
# ``deepseek_v3`` to a V3.1 checkpoint, or ``deepseek_v31`` to a V3
# checkpoint — IS the same class of silent-empty-args failure this
# warning is meant to surface, even though both ends of the misbind sit
# inside the V3-template lineage (codex round 1 follow-up). Track the
# sub-family ownership explicitly so cross-family misbinds warn too.
#
# Keep in sync with the ``@ToolParserManager.register_module(...)``
# aliases on the two parser classes.
_DEEPSEEK_V3_BODY_PARSERS = frozenset({"deepseek_v3", "deepseek_r1_0528"})
_DEEPSEEK_V31_BODY_PARSERS = frozenset({"deepseek_v31"})
_DEEPSEEK_V3_FAMILY_PARSERS = _DEEPSEEK_V3_BODY_PARSERS | _DEEPSEEK_V31_BODY_PARSERS


# HF cache layout components that must be stripped before the
# tail-segment classifier runs. Real layouts:
#   ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<sha>/...
# A bare ``parts[-1]`` would resolve to ``<sha>`` or ``blobs`` and
# completely miss the model name. Strip these intermediate segments
# so the classifier sees the canonical model name component.
_HF_CACHE_INTERMEDIATE_SEGMENTS = frozenset({"snapshots", "blobs", "refs"})


def _extract_model_name_segment(path: str) -> str:
    """Pick the canonical model-name segment from a path that may include
    HF cache layout intermediates.

    Real-world inputs covered:
      * ``mlx-community/DeepSeek-R1-0528-Qwen3-8B-4bit`` → tail = name
      * ``/abs/path/mlx-community/DeepSeek-V3-0324`` → tail = name
      * ``models--mlx-community--DeepSeek-R1-0528-Qwen3-8B-4bit/snapshots/<sha>``
        → must skip the SHA segment AND the ``snapshots`` marker, then
        unpack the ``models--<org>--<name>`` form to recover the name.
      * ``alias-name`` (single token) → tail = name
    """
    parts = [p for p in path.rstrip("/").split("/") if p]
    if not parts:
        return path
    # SHA-skipping is gated on the path actually being an HF cache
    # layout (codex r8 BLOCKING). Without this gate, a legitimate
    # local-model directory whose final name happens to be all-hex
    # (e.g. ``/models/abcdef1234``) would have its name silently
    # dropped and the parent classified instead — false-misbind on a
    # perfectly valid checkpoint. We look for any HF cache
    # intermediate marker (``snapshots`` / ``blobs`` / ``refs``)
    # anywhere in the path; if present, the path IS HF cache and
    # SHA-shaped segments below the marker can be safely skipped.
    in_hf_cache_layout = any(p in _HF_CACHE_INTERMEDIATE_SEGMENTS for p in parts)
    candidate = None
    for seg in reversed(parts):
        if seg in _HF_CACHE_INTERMEDIATE_SEGMENTS:
            continue
        # Only skip SHA-shaped segments when we KNOW the path is an HF
        # cache layout. ``len(seg) >= 7`` is the conventional minimum
        # abbreviated-SHA width; ``all hex`` keeps the heuristic
        # narrow enough to not eat real model names.
        if (
            in_hf_cache_layout
            and len(seg) >= 7
            and all(c in "0123456789abcdef" for c in seg.lower())
        ):
            continue
        candidate = seg
        break
    if candidate is None:
        candidate = parts[-1]
    # HF cache flattens ``<org>/<name>`` into ``models--<org>--<name>``.
    # Pull the original name out so the classifier sees the same string
    # it would see on a direct HF-path serve.
    if candidate.startswith("models--") and "--" in candidate[len("models--") :]:
        candidate = candidate.rsplit("--", 1)[-1]
    return candidate


def _family_match_path(model_path: str) -> str:
    """Return the string the generic family patterns should search.

    A repo id or alias name is searched whole. For a filesystem path only
    ``<parent>/<name>`` is searched, so a distant ancestor directory such as
    ``/Users/x/.hermes/models/Foo`` cannot choose the model family. The
    parent is the org for an HF-cache layout, else the directory directly
    above the name; this keeps the ``org/name`` shape of a repo id. A family
    word that appears only two or more levels above the last segment (an org
    above ``<name>/<variant>``) is deliberately not searched.
    """
    parts = [p for p in model_path.rstrip("/").split("/") if p]
    is_fs_path = model_path.startswith(("/", "~", "./", "../")) or any(
        p in _HF_CACHE_INTERMEDIATE_SEGMENTS or p.startswith("models--") for p in parts
    )
    if not is_fs_path:
        return model_path
    name = _extract_model_name_segment(model_path)
    for seg in parts:
        if seg.startswith("models--") and seg.count("--") >= 2:
            # The cache directory names the repo wherever it sits in the
            # path; a variant subfolder below the snapshot stays attached.
            org, repo = seg[len("models--") :].rsplit("--", 1)
            return f"{org}/{repo}" if name == repo else f"{org}/{repo}/{name}"
    for i in range(len(parts) - 1, 0, -1):
        if parts[i] == name:
            return f"{parts[i - 1]}/{name}"
    return name


# DeepSeek-Coder-V2 / V2-Lite name test — operates on an already-extracted
# MODEL-NAME segment (see ``_extract_model_name_segment``), so both the
# parser router (``detect_model_config``) and the misbind classifier
# (``_classify_deepseek_template_name``) can share ONE source of truth and
# never diverge. ``[-_]*`` matches the ``DeepSeek-Coder-V2`` /
# ``DeepSeek_Coder_V2`` / ``DeepSeekCoderV2`` separator variants. The
# trailing ``(?![a-z0-9.])`` boundary rejects the unrelated
# ``V20``/``V2.5``/``V2Beta`` version tags (bare ``V2`` at end-of-segment
# still matches). Callers apply the ``distill`` reject separately so the
# same rule that excludes R1-Distill from the V3 sub-families also keeps a
# hypothetical Coder-V2 distill (Qwen2/Llama-arch SFT) off ``deepseek_v3``.
_CODER_V2_NAME_RE = re.compile(r"deepseek[-_]*coder[-_]*v2(?![a-z0-9.])")


def _is_deepseek_coder_v2_name(name_segment: str) -> bool:
    """True if ``name_segment`` (a lowercased model-name segment) is a
    DeepSeek-Coder-V2 / V2-Lite checkpoint that inherits the V3 chat
    template. ``distill`` variants are excluded by the caller (they are
    Qwen2/Llama-arch SFTs, not V3-template checkpoints)."""
    return _CODER_V2_NAME_RE.search(name_segment) is not None


def _classify_deepseek_template_name(s: str) -> str | None:
    """Inner name-pattern classifier — see ``_deepseek_template_family``
    for the public contract. Pulled out so the public helper can run the
    classifier on BOTH the user-supplied path AND the alias-resolved HF
    path without duplicating the pattern logic.

    All pattern matches are scoped to the model-name component
    (extracted via ``_extract_model_name_segment`` so HF cache layouts
    like ``models--<org>--<name>/snapshots/<sha>`` resolve to the
    canonical name and not the SHA), so:

    * The R1-Distill reject (codex r3 P3) is not tripped by a
      ``distillations`` parent dir.
    * The V3 / V3.1 / R1-0528 / V4-V5 positive classifiers do not fire
      on a parent dir like ``/models/DeepSeek-V3/qwen-model`` whose
      checkpoint is actually a Qwen variant (codex r4 BLOCKING).
    * HF cache snapshot layouts don't get false-negative classified
      because the tail segment is a SHA (pr-validate codex r6 BLOCKING).

    Single-segment scoping works for genuine HF paths because every
    DeepSeek checkpoint's MODEL NAME carries its own family marker:
    ``DeepSeek-V3-0324``, ``DeepSeek-V3.1-0324``,
    ``DeepSeek-R1-0528-Qwen3-8B``, ``DeepSeek-R1-Distill-Qwen-1.5B-4bit``.
    The ``deepseek-ai`` / ``mlx-community`` org segment is informational
    and never load-bearing for sub-family identification.
    """
    s = s.lower()
    name = _extract_model_name_segment(s)
    # R1-Distill family is V2 / Qwen2-arch, NOT V3. Explicit reject for
    # BOTH sub-families.
    if "distill" in name:
        return None
    # V3.1 — distinct chat template, ordered BEFORE the bare V3 check
    # so the more specific pattern wins (V3.1 contains "v3" as a
    # substring after the dot is stripped by the loose regex).
    if re.search(r"deepseek[-_]*v3\.\d", name):
        return "v31"
    # V3 vanilla — V3-0324 etc. Require ``v3`` to be terminated by
    # end-of-string or a separator so ``V30``, ``V31`` (which would have
    # matched V3.1 above anyway), ``V3Beta``, and ``V300`` don't get
    # mis-classified. ``V3-0324`` matches via the ``-`` boundary.
    if re.search(r"deepseek[-_]*v3(?=[-_/.\s]|$)", name):
        return "v3"
    # R1-0528 — the R1 retrain on the V3 chat template.
    if re.search(r"deepseek.*r1[-_]?0528", name):
        return "v3"
    # DeepSeek-Coder-V2 / V2-Lite — the ``V2`` tag is misleading: these
    # checkpoints inherit the DeepSeek-V3 chat template and emit the V3
    # fenced-JSON body shape (live-verified). Classify as ``"v3"`` so an
    # explicit ``--tool-call-parser deepseek_v3`` on this model is treated
    # as in-spec (no false misbind warning). Uses the SAME
    # ``_is_deepseek_coder_v2_name`` helper the parser router calls, so the
    # two layers can never diverge. The ``distill`` early-return above
    # already excludes any hypothetical Coder-V2 distill (Qwen2/Llama-arch
    # SFT). The helper's boundary anchor keeps ``V2.5``/``V20``/``V2Beta``
    # on the unrelated chat lineages that use the legacy ``deepseek`` parser.
    if _is_deepseek_coder_v2_name(name):
        return "v3"
    # NOTE on V4 / V5: an earlier revision of this classifier returned
    # ``"v3"`` for ``DeepSeek-V[45]*`` as a "forward-cover" — the V4
    # upstream model card mentioned the V3 chat template lineage, and
    # the intent was to make the misbind warning suggest ``deepseek_v3``
    # for users who pinned the wrong parser.
    #
    # That forward-cover was wrong in practice (#893 codex MED). The
    # actual ``_MODEL_PATTERNS`` entry for V4 routes V4 / V4-Flash to
    # the legacy ``deepseek`` parser (chat-only, no tools today — see
    # the deepseek-ai discussion #16 referenced inline above), and the
    # ``aliases.json`` entries for the MLX V4-Flash quants pin the same
    # legacy parser. With the classifier returning ``"v3"`` but auto-
    # detect picking ``"deepseek"``, the two layers contradicted:
    #
    #   * ``rapid-mlx serve deepseek-ai/DeepSeek-V4`` would silently bind
    #     the legacy parser even though the classifier "knew" V4 should
    #     be V3-family. The two answers disagreed and there was no
    #     warning surface.
    #   * ``--tool-call-parser=deepseek_v3`` on a V4 path returned no
    #     misbind warning either — the in-spec gate at
    #     ``warn_misbound_deepseek_v3_parser`` saw ``template == "v3"``
    #     and the parser inside ``_DEEPSEEK_V3_BODY_PARSERS`` and
    #     concluded "matching", even though the V4 wire shape is the
    #     legacy V2.x envelope today.
    #
    # The honest minimal fix is to NOT speculate about V4 / V5 here at
    # all. When V4 / V5 ship a tool-emitting chat template that does
    # match the V3 fenced-JSON body shape, update BOTH layers
    # simultaneously: the ``_MODEL_PATTERNS`` registry entry above, and
    # this classifier. The misbind warning gate keys off the actual
    # auto-detect parser, so the two stay aligned when they move
    # together.
    return None


def _deepseek_template_family(model_path: str) -> str | None:
    """Identify which DeepSeek chat-template sub-family a checkpoint
    belongs to, by name pattern.

    Returns one of:
      * ``"v3"``     — V3 chat template (vanilla V3, R1-0528, and
                       Coder-V2 / V2-Lite, which inherit the V3 template
                       despite the ``V2`` tag)
                       → emits the V3 fenced-JSON body shape.
                       NOTE: V4 / V5 are deliberately NOT classified here
                       (see the inline note in
                       ``_classify_deepseek_template_name``) — their wire
                       shape is the legacy V2.x envelope today.
      * ``"v31"``    — V3.1 chat template (DeepSeek-V3.1-*)
                       → emits the V3.1 plain-JSON body shape
      * ``None``     — not a V3-template checkpoint (R1-Distill family,
                       V2.x, Qwen2/Llama-arch SFTs, unknowns).

    The R1-distill family (``DeepSeek-R1-Distill-Qwen-*``,
    ``-Llama-*``) is EXCLUDED from both V3 sub-families because those
    are SFTs on Qwen2 / Llama2 base tokenizers that do not carry the V3
    fullwidth-pipe special tokens, and binding either V3-family parser
    to them lands ``arguments="{}"`` (Sven r12 HIGH-1).

    Codex r2 P2 fix: also classify by the alias-resolved HF path when
    the user-supplied name is an alias whose textual form alone doesn't
    encode the family (e.g. ``deepseek-r1-8b-4bit`` resolves to
    ``mlx-community/DeepSeek-R1-0528-Qwen3-8B-4bit`` — the alias name
    contains no ``0528`` marker, so the bare-text classifier would
    return ``None`` and the misbind warning would fire falsely on a
    perfectly correct default serve).
    """
    # First pass: classify by the user-supplied string itself. This
    # covers HF paths and any alias whose name already carries a family
    # marker.
    family = _classify_deepseek_template_name(model_path)
    if family is not None:
        return family
    # Second pass: resolve as an alias and classify the canonical HF
    # path. Pulled in lazily so a degraded ``model_aliases`` import
    # cannot kill the warning path (the helper falls back to the
    # name-only classification, which is the previous behaviour).
    try:
        profile = resolve_profile(model_path)
    except Exception:  # noqa: BLE001
        return None
    if profile is None:
        return None
    return _classify_deepseek_template_name(profile.hf_path)


def warn_misbound_deepseek_v3_parser(
    model_path: str, tool_call_parser: str | None
) -> str | None:
    """If the user explicitly bound a DeepSeek V3-template-family parser
    to a model that cannot emit the matching wire shape, return a
    single-line warning string. Return ``None`` for in-spec cases.

    Two failure classes are covered:
      1. **Out-of-lineage** — V3-family parser bound to a model that
         isn't a V3-template checkpoint at all (R1-Distill, V2.x,
         Qwen/Llama-arch SFTs). Emits the V2-style envelope or prose;
         the V3-family parser refuses → ``arguments="{}"``. This is the
         Sven r12 HIGH-1 case.
      2. **Cross-sub-family** — V3 parser bound to a V3.1 checkpoint, or
         V3.1 parser bound to a V3-line checkpoint. Both ends sit inside
         the V3-template lineage so the outer envelope matches, but the
         per-block body shape differs (V3 wraps the args in a fenced
         JSON code block, V3.1 emits raw ``NAME<sep>{json}``). The
         parser whose body regex doesn't match drops the block silently
         → same empty-args failure (codex r1 P2 on this PR).

    Caller (cli.py / serve entrypoint) decides whether to logger.warning
    or stderr.print; this helper is pure so the boundary is unit-
    testable without an active logger.

    Why warn instead of reject: the parser-flag override is the user's
    declared intent. The historical D-DSV31 hotfix exists *because* a
    user knew their checkpoint emitted the V3 shape under a non-obvious
    HF path. Hard-rejecting would lock that door. The warning surfaces
    the mismatch loudly (so agent SDKs / dogfood reports stop blaming
    the parser when the model is the wrong target) without blocking
    the explicit override.
    """
    if tool_call_parser not in _DEEPSEEK_V3_FAMILY_PARSERS:
        return None
    template = _deepseek_template_family(model_path)
    # In-spec cases — parser matches the model's chat-template sub-family.
    if tool_call_parser in _DEEPSEEK_V3_BODY_PARSERS and template == "v3":
        return None
    if tool_call_parser in _DEEPSEEK_V31_BODY_PARSERS and template == "v31":
        return None

    # Suggest the auto-detected parser if one would have applied — that's
    # the most actionable nudge for the typical user who picked the wrong
    # parser by mistake. Critically, this also lights up the
    # cross-sub-family case: ``deepseek_v31`` parser on R1-0528 will see
    # auto suggest ``deepseek_v3`` here, which is the correct fix.
    #
    # Codex r5 + r5-followup P2: ``detect_model_config`` runs its
    # regexes against the FULL path, so a non-V3 checkpoint under a
    # V3-marker parent dir (e.g. ``/models/DeepSeek-V3/qwen-model``)
    # would have auto-detect ALSO pick a V3-family parser — fooled by
    # the same parent dir the tail-segment classifier above correctly
    # ignored. Surfacing that fooled auto-detect as a suggestion is
    # actively harmful: it nudges the user toward the same wrong family
    # the warning is about. Suppress the suggestion whenever the model
    # is out-of-lineage (template is None) AND auto-detect would pick
    # any V3-family parser — including a DIFFERENT one than the one
    # the user bound, because the suggestion's framing
    # ("auto-detect would pick X for this model") implies endorsement
    # that doesn't hold when auto-detect itself is fooled. The
    # cross-sub-family case (template in {"v3","v31"}) is unaffected
    # — there the model genuinely is V3-template and auto-detect's
    # other-V3 suggestion is the actually-correct fix.
    auto = detect_model_config(model_path)
    auto_parser = auto.tool_call_parser if auto is not None else None
    suppress_suggestion = (
        not auto_parser
        # Same parser the user bound — contradiction.
        or auto_parser == tool_call_parser
        # Out-of-lineage + auto also fooled into V3 family — endorses
        # the same wrong-family class.
        or (template is None and auto_parser in _DEEPSEEK_V3_FAMILY_PARSERS)
    )
    suggestion = (
        ""
        if suppress_suggestion
        else f" Auto-detect would pick '{auto_parser}' for this model."
    )

    # Tailor the diagnosis to the failure class so the message is
    # actionable instead of generic.
    if template in {"v3", "v31"}:
        # Cross-sub-family inside the V3 template lineage. Use single
        # backticks around the V3.1 body but plain quotes around the V3
        # body example because the latter contains literal backticks
        # (the JSON fence) — wrapping it in another backtick produced a
        # confusing four-backtick tail (codex r8 NIT). Plain quotes
        # render cleanly in every log sink.
        expected_body = (
            "`NAME<｜tool▁sep｜>{…json…}`"
            if template == "v31"
            else "function<｜tool▁sep｜>NAME\\n```json\\n{…}\\n```"
        )
        return (
            f"--tool-call-parser={tool_call_parser!r} is bound to "
            f"{model_path!r}, which inherits the DeepSeek-V3.{('1' if template == 'v31' else '0')}"
            f" chat template (body shape {expected_body}). The bound "
            "parser expects a DIFFERENT body shape — tool-call blocks "
            f"will be dropped and arguments will be empty.{suggestion} "
            "Drop the explicit --tool-call-parser flag to let "
            "auto-detect pick the matching V3-family parser."
        )

    # Out-of-lineage (Sven r12 HIGH-1 case). The remediation depends on
    # what auto-detect would do for this same path. Three cases:
    #
    #   1. ``auto_parser`` is a V3-family parser (codex r5): a parent
    #      dir like ``/models/DeepSeek-V3/qwen-model`` fools the
    #      full-path regex even though the checkpoint name itself is
    #      non-V3. "Drop the flag" is actively bad advice — pin to
    #      ``hermes`` directly.
    #   2. R1-Distill: auto-detect intentionally has no parser because the
    #      checkpoint cannot reliably emit calls (#1569). Tell the user to
    #      remove the override, not to swap parser families.
    #   3. ``auto_parser is None`` for an unknown model: pin explicitly to
    #      ``hermes`` for the typical Qwen/Llama-arch case.
    #   4. ``auto_parser`` is a non-V3 family parser: auto-detect knows the
    #      right answer, so dropping the flag is the right call.
    distill_name = _extract_model_name_segment(model_path).lower()
    is_r1_distill = bool(re.search(r"deepseek.*r1.*distill", distill_name))
    if not is_r1_distill:
        try:
            profile = resolve_profile(model_path)
        except Exception:  # noqa: BLE001
            profile = None
        if profile is not None:
            canonical_name = _extract_model_name_segment(profile.hf_path).lower()
            is_r1_distill = bool(re.search(r"deepseek.*r1.*distill", canonical_name))
    if is_r1_distill:
        remediation = (
            "Remove the explicit --tool-call-parser flag; R1-Distill "
            "checkpoints do not reliably emit tool calls (#1569)."
        )
    elif auto_parser in _DEEPSEEK_V3_FAMILY_PARSERS:
        remediation = "Pass --tool-call-parser hermes for this Qwen/Llama-arch model."
    elif auto_parser is None:
        remediation = (
            "Pass --tool-call-parser hermes for this Qwen/Llama-arch model "
            "(auto-detect has no fallback for unknown checkpoints)."
        )
    else:
        remediation = (
            "Drop the explicit --tool-call-parser flag to let auto-detect "
            "choose, or use --tool-call-parser hermes for Qwen/Llama-arch "
            "distills."
        )
    return (
        f"--tool-call-parser={tool_call_parser!r} is bound to "
        f"{model_path!r}, which is NOT a DeepSeek-V3 chat-template "
        "checkpoint. The V3-family parsers expect the "
        "<｜tool▁calls▁begin｜>function<｜tool▁sep｜>NAME\\n```json\\n{…}\\n``` "
        "envelope; non-V3 checkpoints (R1-Distill-Qwen/-Llama, V2.x, "
        "Qwen2/Llama-arch SFTs) cannot emit it and tool calls will "
        f"have empty arguments.{suggestion} {remediation}"
    )


def enrich_model_config(cfg: ModelConfig | None, model: Any) -> ModelConfig:
    """Runtime-enrich a ``ModelConfig`` from a loaded mlx-lm model.

    This is the safety net for capability gates: if regex didn't tag a
    model as hybrid (e.g. a brand-new arch we haven't added to
    ``_MODEL_PATTERNS`` yet), the ``ArraysCache`` probe still catches
    it. Always conservative — only flips capability flags **off**, never on.

    Args:
        cfg: Initial config from ``detect_model_config``, or None when
            no name pattern matched.
        model: The loaded mlx-lm model object.

    Returns:
        Updated ``ModelConfig`` (a fresh dataclass; never mutates input).
    """
    if cfg is None:
        cfg = ModelConfig()

    # Probe for ArraysCache (used by linear-attention layers — Qwen3.5
    # GatedDeltaNet, Qwen3-Next, Mamba). Same pattern that engine_core
    # has been using; consolidate it here.
    #
    # r6-A R6-C1: when the alias profile (or an explicit caller) pinned
    # ``is_hybrid_explicit=True``, the probe's hybrid promotion is
    # suppressed — the JSON/CLI is the authoritative source of truth and
    # the boot path must not silently override it. ``supports_spec_decode``
    # is still forced off when ArraysCache is present so the drafter
    # never wires up against a linear-attention model regardless of the
    # routing decision (which is a separate safety contract). Without
    # this gate, dense Qwen3.5 / Qwen3.6 aliases that declared
    # ``is_hybrid=false`` were silently re-promoted to hybrid at boot,
    # which is the path that wedges metal::malloc on the 4B variant.
    try:
        if hasattr(model, "make_cache"):
            from mlx_lm.models.cache import ArraysCache

            test_cache = model.make_cache()
            if any(isinstance(c, ArraysCache) for c in test_cache):
                if cfg.is_hybrid_explicit:
                    if cfg.supports_spec_decode:
                        logger.info(
                            "Runtime probe: model has ArraysCache layers — "
                            "honouring is_hybrid_explicit=True (keeping "
                            "is_hybrid=%s), forcing supports_spec_decode=False",
                            cfg.is_hybrid,
                        )
                        cfg = replace(cfg, supports_spec_decode=False)
                else:
                    if not cfg.is_hybrid or cfg.supports_spec_decode:
                        logger.info(
                            "Runtime probe: model has ArraysCache layers — "
                            "marking as hybrid, disabling spec decode"
                        )
                    cfg = replace(cfg, is_hybrid=True, supports_spec_decode=False)
    except Exception as e:  # noqa: BLE001
        logger.debug(f"ArraysCache probe failed (non-fatal): {e!r}")

    return cfg


# --- Visibility helpers ----------------------------------------------------
#
# Three levels of profile visibility for users:
#
#   Level 1 — ``format_profile_summary(model_path, cfg)`` returns a one-line
#             string suitable for a startup log: "Model profile:
#             qwen3.5 (hybrid GatedDeltaNet) → throttle ON, spec decode OFF".
#             Always emitted on engine init.
#
#   Level 2 — ``format_profile_table(model_path, cfg)`` returns a
#             multi-line ASCII table. Emitted only when verbose logging is
#             on (server --verbose, or RAPID_MLX_PROFILE=1 env var).
#
#   Level 3 — ``rapid-mlx info <model>`` CLI subcommand wraps
#             ``detect_model_config`` + ``format_profile_table`` so a user
#             can see capabilities without launching a server.


# --- SuffixDecoding tier classification (#269) ----------------------------
#
# Pure function so the boundary logic is unit-testable in isolation. Bench
# numbers come from ``scripts/bench_suffix_decoding_integrated.py``;
# thresholds are tuned to match the qualitative recommendation we'd give
# a user looking at the same table by eye:
#
#   - AGENT     — tool calling specifically wins big AND nothing regresses
#                 (we'd tell the user "try the explicit flag if your traffic
#                 matches").
#   - STRUCTURED — some workload wins meaningfully AND nothing meaningfully
#                  regresses (we'd say "try it for that workload").
#   - NEUTRAL   — within noise across the board (silent — no point
#                 suggesting either direction).
#   - AVOID     — anything regresses past 0.85x, or signal is too mixed
#                 to recommend (warn at startup).


def classify_suffix_decoding_tier(speedup: dict[str, float]) -> str:
    """Map a per-workload speedup dict to a tier string.

    Empty dict → "unknown". Single-workload dicts use the special-case
    rule that an empty ``min(others)`` is treated as +∞ (the AGENT gate
    is satisfied vacuously). See ``tests/test_suffix_decoding_tier.py``
    for boundary cases.
    """
    if not speedup:
        return "unknown"

    lo = min(speedup.values())
    hi = max(speedup.values())

    # AVOID first: any individual workload regressing past 0.85x means
    # we don't know the user's traffic mix well enough to recommend.
    if lo < 0.85:
        return "avoid"

    # AGENT — tool_loop must be the workload winning big, AND no other
    # workload regresses past 0.95x. Tool_loop missing from the dict
    # means the bench didn't measure it; we can't claim agent then.
    tool_loop = speedup.get("tool_loop")
    if tool_loop is not None and tool_loop >= 1.8:
        others = [v for k, v in speedup.items() if k != "tool_loop"]
        if not others or min(others) >= 0.95:
            return "agent"

    # STRUCTURED — some workload wins meaningfully (≥1.5x) AND the
    # weakest workload still clears 0.90x (small regression tolerated
    # because the user is opting in for the structured win).
    if hi >= 1.5 and lo >= 0.90:
        return "structured"

    # NEUTRAL — flat across the board. Tighter than STRUCTURED's 0.90
    # floor: we want true noise here, not a near-miss STRUCTURED.
    if lo >= 0.95 and hi >= 1.0 and hi < 1.5:
        return "neutral"

    # Mixed signal that didn't fit any positive bucket — recommend AVOID
    # rather than silently shipping ambiguous data.
    return "avoid"


def suffix_decoding_hint(cfg: "ModelConfig | None") -> str | None:
    """Startup hint for the SuffixDecoding flag, or ``None`` for silent tiers.

    The hint surfaces only AGENT / STRUCTURED / AVOID tiers. UNKNOWN and
    NEUTRAL stay silent — no user-visible nudge until bench data exists
    or there's a real regression to warn about.

    Hybrid arches (``supports_spec_decode=False``) always return ``None``
    even if the tier was somehow set: spec decoding is gated off at the
    engine level, and a "recommended" hint there would just confuse.
    """
    if cfg is None:
        return None
    if not cfg.supports_spec_decode:
        return None
    tier = cfg.suffix_decoding_tier
    speedup = cfg.speedup_dict
    if tier == "agent":
        peak = speedup.get("tool_loop") or (max(speedup.values()) if speedup else 0)
        return (
            f"SuffixDecoding: recommended for tool/agent traffic "
            f"(tool_loop {peak:.1f}x). Explicitly pass "
            '--speculative-config \'{"method":"suffix"}\' only if your '
            "traffic matches."
        )
    if tier == "structured":
        peak_key = max(speedup, key=speedup.get) if speedup else "structured"
        peak_val = speedup.get(peak_key, 0)
        return (
            f"SuffixDecoding: may help on {peak_key} ({peak_val:.2f}x). "
            'Explicitly pass --speculative-config \'{"method":"suffix"}\' '
            "only if your traffic matches."
        )
    if tier == "avoid":
        worst_key = min(speedup, key=speedup.get) if speedup else "some workloads"
        worst_val = speedup.get(worst_key, 0)
        return (
            f"SuffixDecoding: NOT recommended for this model — {worst_key} "
            f"regresses to {worst_val:.2f}x. Leave SuffixDecoding off."
        )
    return None


def _arch_label(model_path: str, cfg: "ModelConfig") -> str:
    """Architecture label for human display.

    Truth-in-labeling (0.13.5 dogfood): the dense Qwen3.5 / Qwen3.6 /
    Ornith-1.5 checkpoints SHIP GatedDeltaNet linear-attention layers,
    but r6-A R6-C1 routes them through the standard scheduler (the
    hybrid scheduler wedges on Metal at those sizes), so their profiles
    carry ``is_hybrid=False``. Rendering that routing fact as ``pure
    attention`` denies layers the checkpoint actually has — and the
    serve log's own ``Hybrid model: running full request warmup``
    line contradicts it. Name the family instead; ``(standard
    scheduler)`` keeps the routing fact the user actually needs.
    """
    if cfg.is_hybrid:
        return "hybrid (linear-attention/Mamba)"
    name_seg = _extract_model_name_segment((cfg.hf_path or model_path).lower())
    if _DENSE_GATED_DELTANET_NAME_RE.search(name_seg):
        return "dense GatedDeltaNet (standard scheduler)"
    return "pure attention"


def _suffix_tier_cell(cfg: "ModelConfig", max_width: int | None = None) -> str:
    """Format the ``Suffix tier`` row for ``rapid-mlx info``.

    AGENT/STRUCTURED — surface the peak workload speedup (the reason the
    tier was assigned). AVOID — surface the worst-regressing workload so
    the user understands the warning. UNKNOWN — point them at the bench
    script. Hybrid arches always render ``n/a`` regardless of tier
    because ``supports_spec_decode=False`` gates the flag off anyway.

    When ``max_width`` is set and the produced string would exceed it,
    the parenthetical note after the tier word (``avoid``/``prefer``/
    ``neutral``/…) is truncated so the value fits inside the caller's
    box column without breaking alignment. The tier word itself is kept
    intact because it's the load-bearing signal. Truncated notes end
    with ``…)`` instead of ``)``.
    """
    if not cfg.supports_spec_decode:
        # ``supports_spec_decode=False`` covers two cases: hybrid arches
        # (Mamba / linear-attention — the runtime gates spec decode off)
        # and dense models where no MTP/drafter checkpoint is registered.
        # Surfacing the right reason is load-bearing for ``rapid-mlx info``
        # — 0.9.0 dogfood found we were reporting ``hybrid arch`` for
        # pure-attention Qwen3.5/3.6 dense aliases, which contradicts the
        # ``Architecture: pure attention`` row two lines above.
        if cfg.is_hybrid:
            if (getattr(cfg, "mtp_draft_model", None) or "").strip():
                # Suffix uses the standard lane; a registered sidecar remains
                # available through the separate MTP lane.
                text = "n/a (hybrid; sidecar lane is MTP-only)"
            else:
                text = "n/a (hybrid arch — suffix unsupported)"
        elif (getattr(cfg, "mtp_draft_model", None) or "").strip():
            # 0.13.5: a dense alias with a registered MTP sidecar does
            # have a drafter — the ``no MTP/drafter`` claim would repeat
            # the contradiction this same table just fixed in the
            # Spec-decode row. Suffix needs the standard lane, not the
            # sidecar lane, hence the different reason.
            text = "n/a (suffix uses the standard spec lane)"
        else:
            # Tight enough to fit the 41-char ``info`` value column
            # (``inner=60 − 17-char key − 2-char ": "``) so the row
            # renders without ``_truncate_tier_note`` clipping.
            text = "n/a (no MTP/drafter — spec decode off)"
    else:
        tier = cfg.suffix_decoding_tier
        speedup = cfg.speedup_dict
        if tier == "unknown":
            text = "unknown — run scripts/bench_suffix_decoding_integrated"
        elif tier == "agent" and speedup:
            peak_key = (
                "tool_loop" if "tool_loop" in speedup else max(speedup, key=speedup.get)
            )
            text = (
                f"agent ({peak_key} {speedup[peak_key]:.2f}x — recommend suffix config)"
            )
        elif tier == "structured" and speedup:
            peak_key = max(speedup, key=speedup.get)
            text = (
                f"structured ({peak_key} {speedup[peak_key]:.2f}x"
                " — try if traffic matches)"
            )
        elif tier == "neutral":
            text = "neutral (within noise — leave off)"
        elif tier == "avoid" and speedup:
            worst_key = min(speedup, key=speedup.get)
            text = (
                f"avoid ({worst_key} {speedup[worst_key]:.2f}x regression — leave off)"
            )
        else:
            text = tier
    return _truncate_tier_note(text, max_width)


def _truncate_tier_note(text: str, max_width: int | None) -> str:
    """Shorten a ``tier (note)`` string to fit within ``max_width`` chars.

    Only the parenthetical note is trimmed; the leading tier word stays
    whole. If the tier word alone already overflows (shouldn't happen
    with current tiers but kept defensive), the full text is returned
    unchanged — the caller's column will visibly break, surfacing the
    bug instead of silently dropping load-bearing data.

    The ``tier — note`` (em-dash) form used by the ``unknown`` tier is
    handled as a fallback so that variant also fits inside the box.
    """
    if max_width is None or len(text) <= max_width:
        return text
    open_paren = text.find("(")
    if open_paren != -1 and text.endswith(")"):
        # ``prefix`` = ``tier (`` — keep verbatim. Available room for
        # note body = max_width − len(prefix) − len("…)").
        prefix = text[: open_paren + 1]
        available = max_width - len(prefix) - len("…)")
        if available < 1:
            return text
        note_body = text[open_paren + 1 : -1]
        return prefix + note_body[:available].rstrip() + "…)"
    em_dash = text.find(" — ")
    if em_dash != -1:
        prefix = text[: em_dash + 3]  # include the `` — `` separator
        available = max_width - len(prefix) - len("…")
        if available < 1:
            return text
        note_body = text[em_dash + 3 :]
        return prefix + note_body[:available].rstrip() + "…"
    return text


# Families whose checkpoints ship a NATIVE multi-token-prediction (MTP)
# head baked into the model class — the engine drives it directly, no
# separate drafter model. This mirrors the authoritative
# ``rapid_mlx.spec_decode.mtp.detect._SUPPORTED_MODEL_TYPES`` allowlist
# (``qwen3_5`` / ``qwen3_5_moe`` / ``hy_v3``) but is derived from the
# already-resolved profile rather than a loaded ``config.json`` so the
# ``rapid-mlx info`` fast path stays weight-free. Kept as a small local
# regex (not an import from the operator-owned ``spec_decode`` package)
# so this display helper has no coupling into that lane. Qwen3.5 and the
# dense/MoE Qwen3.6 release share the ``qwen3_5`` model_type upstream, so
# one ``qwen3\.[56]`` regex covers both; HY3 (Tencent Hunyuan 3) carries
# a DeepSeek-V3-style native MTP head.
#
# codex #1112 [BLOCKING]: these regexes are matched ONLY against the
# extracted model-NAME segment (``_extract_model_name_segment`` — the
# canonical basename, org/parent dirs and HF-cache intermediates
# stripped), never the full unanchored path. Matching the raw path let an
# org or parent directory named e.g. ``qwen3.5-org/…`` mislabel an
# unrelated checkpoint, and (when both a Qwen and a Gemma marker appeared
# in the path) the native branch stole Gemma's sidecar branch.
#
# codex #1112 [BLOCKING] round 5: the family token must be at the
# architecture-position slot of the model-NAME segment. HF names lead
# with the architecture family (``gemma-4-12b-it``, ``Qwen3.5-4B``,
# ``Hy3-preview``); a family token appearing LATER is provenance, not the
# architecture (``Llama-3-Distilled-from-Gemma-4`` is a Llama,
# ``Mistral-merge-of-Qwen3.5`` is a Mistral). The trailing
# ``(?=$|[^0-9a-z])`` boundary rejects substrings that merely begin with
# the token (``gemma-40b``, ``qwen3.55``, ``megemma4x``, ``diffusiongemma``).
#
# codex #1112 [BLOCKING] round 9: a renamed/repackaged checkpoint may
# prepend a quantization/format prefix before the architecture token
# (``quantized-gemma-4-12b``, ``mlx-hy3-preview``, ``4bit-gemma-4-12b``).
# ``_NAME_PREFIX`` allows a run of known repackaging prefixes before the
# family token, so those resolve correctly — while a MID-name provenance
# token (which is NOT one of these prefixes, e.g. ``distilled-from-`` /
# ``merge-of-`` / ``based-on-``) is still rejected. Verified against the
# whole alias registry: zero real Gemma 4 / HY3 / Qwen3.5 / Qwen3.6 alias
# regresses.
#
# [NIT round 4] the family core still allows an internal separator
# (``qwen3.5`` / ``qwen3-5``, ``hy-v3`` / ``hyv3``).
_NAME_PREFIX = (
    r"(?:(?:quantized|quant|mlx|gguf|awq|gptq|int4|int8|fp16|bf16|4bit|8bit|"
    r"6bit|3bit|2bit|mxfp4|nvfp4|dwq|ud|optiq|turbo|q4|q8)[-_.])*"
)
_NATIVE_MTP_NAME_RE = re.compile(
    r"^"
    + _NAME_PREFIX
    + r"(?:qwen3[._-]?[56]|hy[-_]?v?3|hunyuan[-_]?3)(?=$|[^0-9a-z])",
    re.IGNORECASE,
)

# Gemma 4 uses an assistant/sidecar drafter (``gemma4_assistant`` /
# ``gemma4_unified_assistant`` — see
# ``rapid_mlx.spec_decode.mtp.gemma4_inject``), NOT a native head baked
# into the checkpoint. ``_resolve_family`` identifies the family from this
# name marker on the extracted NAME segment — a name-only discriminator
# (the parser stamp is deliberately NOT consulted: it can be spoofed by an
# org/parent dir on the full path — see ``_resolve_family``). Anchored to
# the architecture-position slot (optional ``_NAME_PREFIX`` allowed) for
# the same reason as the native-MTP regex above.
_GEMMA4_NAME_RE = re.compile(
    r"^" + _NAME_PREFIX + r"gemma[-_]?4(?=$|[^0-9a-z])", re.IGNORECASE
)

# Dense GatedDeltaNet families (0.13.5): non-hybrid profiles whose
# checkpoints still ship linear-attention layers. qwen3.5/qwen3.6 are
# the documented dense GatedDeltaNet siblings (r6-A R6-C1); ornith-1.5
# is the same arch family per its profile-table comment. HY3 is
# deliberately NOT listed — its dense-layer composition is unverified.
_DENSE_GATED_DELTANET_NAME_RE = re.compile(
    r"^" + _NAME_PREFIX + r"(?:qwen3[._-]?[56]|ornith[-_.]?1[._-]?5)(?=$|[^0-9a-z])",
    re.IGNORECASE,
)


def _resolve_family(model_path: str, cfg: "ModelConfig") -> str:
    """Single authoritative family discriminator for the info rows.

    Returns exactly one of:

    * ``"gemma4"``     — Gemma 4 (sidecar MTP drafter + cross-layer
      KV-share).
    * ``"native_mtp"`` — a native-MTP-head family (Qwen3.5 / Qwen3.6 /
      HY3).
    * ``"other"``      — anything else, including ambiguous names.

    Both callers (``_mtp_path_label`` / ``_kv_share_label``) consume this
    single function so their family view can never disagree.

    The load-bearing signal is the **architecture-position family marker
    on the extracted model-NAME segment** — the canonical basename
    (``_extract_model_name_segment``: org/parent dirs and HF-cache
    intermediates stripped). The marker must lead the name segment
    (``^``-anchored), so a substring (``Llama-3-hy3per-8B``) and a later
    provenance token (``Llama-3-Distilled-from-Gemma-4`` is a Llama, not a
    Gemma) are both rejected. The name segment is REQUIRED (codex #1112
    [BLOCKING] round 4): the parser stamp alone is not trusted because
    ``detect_model_config``'s regex table matches the FULL path, so an
    org/parent dir like ``gemma4-labs/Llama-3-8B`` yields a ``gemma4``
    stamp on a non-Gemma model. Every real Gemma 4 /
    HY3 / Qwen3.5 / Qwen3.6 checkpoint carries its family marker in the
    name segment, so requiring it costs nothing and closes the spoof.
    (It also correctly excludes ``diffusiongemma`` — a text-diffusion
    variant that carries the ``gemma4`` parser stamp but is not a
    canonical Gemma 4 KV-share checkpoint.)

    Because both name regexes are anchored to the architecture-position
    slot (segment start, after an optional ``_NAME_PREFIX`` run of
    quant/format prefixes) and their family tokens are disjoint, at most
    ONE can match — the leading architecture token alone decides the
    family, so no tie-break is needed. A merge name resolves to whichever
    family it leads with (``Qwen3.5-gemma-4-merge`` → native;
    ``gemma-4-qwen3.5-merge`` → gemma4); a repackaged name resolves
    through its quant prefix (``quantized-gemma-4-12b`` → gemma4). A name
    that leads with neither is ``other``.
    """
    name_seg = _extract_model_name_segment((cfg.hf_path or model_path).lower())
    if _GEMMA4_NAME_RE.search(name_seg):
        return "gemma4"
    if _NATIVE_MTP_NAME_RE.search(name_seg):
        return "native_mtp"
    return "other"


def _serve_mtp_default_on(model_path: str) -> bool:
    """Whether ``rapid_mlx serve`` enables MTP for this alias unasked.

    Mirrors the serve-side decision (``cli._alias_continuous_mtp_tier``
    + ``cli._alias_mtp_default_enabled``, the same helpers behind the
    ``raw_config = '{"method":"mtp"}'`` default in
    ``_normalize_speculative_config_or_exit``): verified-qualified
    artifacts whose catalog entry ships ``mtp_default_enabled`` boot
    with their declared MTP preset without any flag. The cli helpers
    are imported lazily (cli already sits upstream of this module in
    every real entry point) so the info path cannot drift from serve
    again — one decision, one source. Registry or import failure fails
    closed to *off*, same as serve.
    """
    try:
        from .cli import (
            _alias_continuous_mtp_tier,
            _alias_mtp_default_enabled,
            _alias_native_mtp_capable,
        )
    except Exception:  # noqa: BLE001 - degraded import must fail closed
        return False
    if not _alias_native_mtp_capable(model_path):
        if _alias_continuous_mtp_tier(model_path) != "verified":
            return False
    return _alias_mtp_default_enabled(model_path)


def _mtp_path_label(model_path: str, cfg: "ModelConfig") -> str:
    """Truth-in-labeling for the MTP spec-decode path of a model.

    Returns one of ``native`` /
    ``native (opt-in: --speculative-config)`` /
    ``native (default; --no-spec-decode off)`` / ``sidecar`` /
    ``sidecar (opt-in: --speculative-config)`` /
    ``sidecar (default; --no-spec-decode off)`` / ``disabled``:

    * ``native``   — the family ships a native MTP head in the checkpoint
      (Qwen3.5 / Qwen3.6 / HY3) AND the resolved profile enables spec
      decode (``supports_spec_decode=True``). This is the path
      ``rapid_mlx.spec_decode.mtp`` drives directly.
    * ``native (opt-in: --speculative-config)`` — method-specific profile
      metadata declares a validated native head while serve leaves MTP
      off until the user opts in.
    * ``native (default; --no-spec-decode off)`` — validated native head
      whose alias is ``mtp_continuous_batching_tier=verified`` +
      ``mtp_default_enabled=True``: serve enables it unasked, and
      ``--no-spec-decode`` is the escape hatch.
    * ``sidecar``  — Gemma 4: MTP is provided by an assistant drafter
      loaded alongside the base weights (no head baked in), and the
      profile enables spec decode.
    * ``sidecar (opt-in: --speculative-config)`` — the alias declares an MTP
      sidecar, but Rapid leaves it disabled until the user explicitly opts in.
    * ``sidecar (default; --no-spec-decode off)`` — the alias declares an
      MTP sidecar AND serve enables it unasked (verified + default-on);
      ``--no-spec-decode`` is the escape hatch.
    * ``disabled`` — no native/sidecar MTP capability is declared and spec
      decode is off for this profile
      (``supports_spec_decode=False`` — hybrid arch, or no MTP head /
      drafter registered for this alias), the family has no MTP mechanism
      at all (SuffixDecoding / DFlash are separate lanes surfaced by the
      ``Spec decode`` / ``Suffix tier`` rows), or the family is ambiguous
      (see ``_resolve_family``).

    Derivation is from the resolved profile only (no ``config.json``
    read), keeping the ``rapid-mlx info`` path weight-free. The
    default-on vs opt-in split consults the same registry helpers serve
    consults, so a flag-less serve never reports opt-in for a model it
    decodes with MTP by default (0.13.4 dogfood P1). The registry view
    is runtime-blind, though: callers that KNOW the runtime state pass
    ``runtime_spec_decode`` (below) so the rows can't contradict what
    the server is actually doing.
    """
    if getattr(cfg, "supports_native_mtp", False):
        # Method-specific capability metadata is authoritative here. A hybrid
        # checkpoint can disable the generic speculative lane while its
        # native MTP injector remains verified.
        if _serve_mtp_default_on(model_path):
            return "native (default; --no-spec-decode off)"
        return "native (opt-in: --speculative-config)"
    if (getattr(cfg, "mtp_draft_model", None) or "").strip():
        # #1998: the alias DECLARES its own MTP sidecar, and that declaration
        # now drives the serve path, so MTP genuinely runs for this checkpoint
        # — including on a hybrid one, where ``supports_spec_decode`` is False.
        # That flag gates the STANDARD spec-decode lane (hybrids cannot use
        # it); the MTP sidecar lane is separate and was verified end-to-end on
        # Qwen3.8-27B. Checked BEFORE the flag, because reporting "disabled"
        # for a model that decodes with MTP is exactly the registry-vs-reality
        # mismatch #1998 was about. Report default-on vs opt-in from the same
        # helpers serve consults (0.13.4 dogfood P1), mirroring the DFlash row.
        if _serve_mtp_default_on(model_path):
            return "sidecar (default; --no-spec-decode off)"
        return "sidecar (opt-in: --speculative-config)"
    if not cfg.supports_spec_decode:
        # Honest: the profile has spec decode gated off (hybrid arch, or
        # no MTP head/drafter registered for this alias). Even for a
        # native-MTP family the head isn't wired for this checkpoint.
        return "disabled"
    family = _resolve_family(model_path, cfg)
    if family == "gemma4":
        return "sidecar"
    if family == "native_mtp":
        return "native"
    # Spec decode is on but via a non-MTP mechanism (SuffixDecoding), or
    # the family could not be disambiguated.
    return "disabled"


def _kv_share_label(model_path: str, cfg: "ModelConfig") -> str:
    """Truth-in-labeling for cross-layer KV-sharing.

    Returns ``yes (default)`` for Gemma 4, ``no`` for every other family.

    Scope is deliberately Gemma 4 only: it is the sole family with a
    cross-layer KV-share code path in this engine (the vendored
    ``gemma4_vendored`` decoder, guard + 5-size test verify-locked in
    #1104). Gemma 3n has no model implementation here (its aliases carry
    ``tool_call_parser=None`` and route through the generic lane), so this
    row makes no claim about it — reporting ``no`` for a family the engine
    does not drive with KV-sharing is the honest answer, not a false
    negative (codex #1112 [BLOCKING] round 3).

    The ``(default)`` qualifier is load-bearing for honesty: the
    ``rapid-mlx info`` fast path does NOT read ``config.json``, so the
    true per-checkpoint ``num_kv_shared_layers`` is not inspected here.
    Every shipped Gemma 4 checkpoint ships cross-layer KV-sharing on
    (``num_kv_shared_layers > 0`` — the last N decoder layers borrow an
    earlier layer's K/V; default 20 on the vendored ``TextConfig``), so
    ``yes (default)`` reports the family default rather than claiming a
    verified read. On the rare non-canonical unshared checkpoint
    (``num_kv_shared_layers=0``) the load-time guard
    (``gemma4_text._check_kv_share_config``) logs the real state at serve.
    """
    return "yes (default)" if _resolve_family(model_path, cfg) == "gemma4" else "no"


def format_profile_summary(
    model_path: str,
    cfg: "ModelConfig | None",
    *,
    runtime_spec_decode: str | None = None,
) -> str:
    """Single-line profile summary for startup logs (Level 1).

    Empty/no-match models return a generic line so the log is consistent
    across known and unknown models.
    """
    # "(active)" not "(explicit)": the engine can't tell a user-passed
    # --speculative-config from the alias default-on path — cli normalizes
    # both to the same scheduler spec_decode — so claiming provenance here
    # would be wrong for default-on boots.
    runtime_status = (
        f"spec decode {runtime_spec_decode.upper()} (active)"
        if runtime_spec_decode
        else None
    )
    if cfg is None:
        summary = f"Model profile: {model_path} (unknown family — using defaults)"
        return f"{summary}, {runtime_status}" if runtime_status else summary
    parts = [_arch_label(model_path, cfg)]
    if cfg.experimental:
        parts.append("experimental")
    parts.append(f"throttle {'ON' if cfg.is_hybrid else 'OFF'}")
    parts.append(
        runtime_status
        or f"spec decode {'OFF' if not cfg.supports_spec_decode else 'OK'}"
    )
    if cfg.tool_call_parser:
        parts.append(f"tool={cfg.tool_call_parser}")
    if cfg.reasoning_parser:
        parts.append(f"reasoning={cfg.reasoning_parser}")
    return f"Model profile: {model_path} → " + ", ".join(parts)


def format_profile_table(
    model_path: str,
    cfg: "ModelConfig | None",
    *,
    runtime_spec_decode: str | None = None,
) -> str:
    """Multi-line ASCII capability table for verbose startup output and
    the ``rapid-mlx info`` CLI command (Level 2 + Level 3).

    ``runtime_spec_decode`` reconciles the registry view with what the
    server is actually doing (adversarial review round 1 on #3266): the
    engine passes ``"off"`` when ``--no-spec-decode`` forced plain decode,
    or the active method name (``"mtp"`` / ``"dflash"`` / ``"dspark"``);
    ``None`` — the ``rapid-mlx info`` default — keeps the pure registry
    view. Without this, ``serve … --no-spec-decode RAPID_MLX_PROFILE_VERBOSE=1``
    rendered ``✓ default-on (MTP)`` next to ``Suffix tier: … spec decode
    off`` in one box.

    Width is fixed at 64 cols so it renders cleanly in terminal logs.
    Note: Unicode check/cross marks count as 1 char each (no double-width).
    """
    inner = 60  # printable width between ``│ `` and `` │`` markers
    # Value column = ``inner`` minus the 17-char key field and the
    # 2-char ``": "`` separator. Used by ``_suffix_tier_cell`` to keep
    # long parenthetical notes inside the box.
    value_width = inner - 17 - 2
    sep = "─" * inner

    def _row(text: str) -> str:
        return f"│ {text:<{inner}} │"

    rows: list[tuple[str, str]]
    header = f"Model: {model_path}"
    if len(header) > inner:
        header = header[: inner - 1] + "…"

    if cfg is None:
        # Runtime reconciliation for the unmatched-profile branch too:
        # the generic "✓ default-on" line must yield to what the server
        # is actually doing (round 2 on #3266).
        if runtime_spec_decode == "off":
            unknown_spec = "✗ off (--no-spec-decode)"
        elif runtime_spec_decode:
            unknown_spec = f"✓ active ({runtime_spec_decode.upper()})"
        else:
            unknown_spec = "✓ default-on"
        rows = [
            ("Profile", "(no pattern matched — using defaults)"),
            ("Tool format", "(none)"),
            ("Reasoning parser", "(none)"),
            ("Architecture", "unknown"),
            ("Spec decode", unknown_spec),
            # Truth-in-labeling: no regex/alias matched, so the
            # architecture is genuinely UNKNOWN here — an opaquely named
            # Qwen3.5 or Gemma 4 checkpoint would land in this branch too.
            # Reporting a definite ``disabled`` / ``no`` would falsely
            # claim the model lacks MTP / KV-sharing (codex #1112
            # [BLOCKING] round 7). Report ``unknown`` until the model loads
            # and the runtime probe / load-time guard reports the real
            # config. ``unknown`` is the ONLY branch that emits this value;
            # a matched profile always resolves to a definite token via
            # ``_mtp_path_label`` / ``_kv_share_label``.
            ("MTP path", "unknown (unmatched profile)"),
            ("KV-share", "unknown (unmatched profile)"),
            ("Throttle", "✗ default-off"),
            (
                "Suffix tier",
                _truncate_tier_note(
                    "unknown — run scripts/bench_suffix_decoding_integrated",
                    value_width,
                ),
            ),
        ]
    else:
        throttle = "✓ 200ms gap" if cfg.is_hybrid else "✗ not needed"
        mtp_label = _mtp_path_label(model_path, cfg)
        if mtp_label.endswith("(default; --no-spec-decode off)"):
            # Serve enables MTP for this alias unasked (verified tier +
            # catalog default-on) — say so instead of the generic
            # ``supported``/``disabled (hybrid arch)`` copy, which read
            # as the opposite of what the server does (0.13.4 dogfood
            # P1). Derived FROM the MTP-path label so the two rows can
            # never disagree.
            spec = "✓ default-on (MTP)"
        elif cfg.supports_spec_decode:
            spec = "✓ supported"
        elif mtp_label.startswith(("sidecar (opt-in", "native (opt-in")):
            # Derive the capability copy from the same path label used in the
            # next row so native/sidecar and registry-default changes cannot
            # make the table contradict itself.
            spec = "✗ off (MTP opt-in: --speculative-config)"
        elif cfg.is_hybrid:
            spec = "✗ disabled (hybrid arch)"
        elif cfg.supports_dflash:
            # 0.9.1 dogfood follow-up: ``qwen3.5-27b-8bit`` is THE
            # flagship DFlash alias (code median 1.85× per 0.9.0 release
            # notes), but its alias has ``supports_spec_decode=False``
            # because no MTP head is trained. Pre-0.9.2 the row claimed
            # ``(no MTP/drafter trained)`` — half-true but actively
            # misleading because the DFlash drafter IS registered.
            # Surface the actionable opt-in instead.
            spec = '✗ try --speculative-config {"method":"dflash"}'
        else:
            # 0.9.0 dogfood: non-hybrid + spec-off was rendering
            # ``hybrid arch`` next to ``Architecture: pure attention``.
            spec = "✗ disabled (no MTP/drafter trained)"
        # Runtime reconciliation (adversarial review round 1 on #3266).
        # ``spec_decode == "none"`` at the scheduler is NOT proof of plain
        # decode — the Suffix/DDTree lanes leave it "none" — so the engine
        # passes "off" only for the explicit --no-spec-decode override and
        # None otherwise. Only default-on claims are overridden: capability
        # rows ("supported", "opt-in") stay truthful under plain decode.
        if runtime_spec_decode == "off":
            if spec == "✓ default-on (MTP)":
                spec = "✗ off (--no-spec-decode)"
                mtp_label = "off (--no-spec-decode)"
        elif runtime_spec_decode and not (
            runtime_spec_decode == "mtp" and spec == "✓ default-on (MTP)"
        ):
            # An active lane that disagrees with the registry copy:
            # explicit --speculative-config mtp on a default-off alias,
            # or dflash/dspark/suffix on any alias (including one whose
            # MTP would be default-on — the server is decoding via that
            # lane, and MTP is not loaded; round 2 on #3266 caught the
            # Suffix variant rendering "✓ default-on (MTP)" under an
            # active SuffixDecoding boot).
            spec = f"✓ active ({runtime_spec_decode.upper()})"
            if runtime_spec_decode != "mtp":
                mtp_label = f"off (decoding via {runtime_spec_decode.upper()})"
        rows = [
            ("Tool format", cfg.tool_call_parser or "(none)"),
            ("Reasoning parser", cfg.reasoning_parser or "(none)"),
            ("Architecture", _arch_label(model_path, cfg)),
            ("Spec decode", spec),
            # Truth-in-labeling for the MTP spec-decode path and Gemma 4
            # cross-layer KV-share, derived from the resolved profile (no
            # weight load). For a MATCHED profile: ``MTP path`` = native |
            # sidecar | disabled; ``KV-share`` = "yes (default)" | no (the
            # ``(default)`` qualifier is honest — the fast path reports the
            # Gemma 4 family default, not a per-checkpoint config.json
            # read). The unmatched-profile (``cfg is None``) branch above
            # reports ``unknown`` for both instead of a definite value.
            ("MTP path", mtp_label),
            ("KV-share", _kv_share_label(model_path, cfg)),
            ("Throttle", throttle),
            ("Suffix tier", _suffix_tier_cell(cfg, max_width=value_width)),
        ]
        if cfg.experimental:
            rows.insert(0, ("Status", "⚠ experimental"))

    body = [_row(header), _row(sep)]
    for k, v in rows:
        body.append(_row(f"{k:<17}: {v}"))

    top = "┌" + "─" * (inner + 2) + "┐"
    bot = "└" + "─" * (inner + 2) + "┘"
    return "\n".join([top, *body, bot])


def get_profile(model_path: str, model: object | None = None) -> "ModelConfig":
    """One-shot profile lookup combining both stages.

    This is the public API for code that wants the final ModelConfig in
    one call: regex pattern match → optional runtime ArraysCache probe.
    Always returns a ``ModelConfig`` (never None) — falls back to defaults
    when nothing matches so downstream code doesn't need null checks.

    Args:
        model_path: Model name or HF repo path.
        model: Optional loaded mlx-lm model object. When provided, runtime
            probe runs as a safety net for unknown hybrid arches.

    Returns:
        Final merged ``ModelConfig``.
    """
    cfg = detect_model_config(model_path) or ModelConfig()
    if model is not None:
        cfg = enrich_model_config(cfg, model)
    return cfg
