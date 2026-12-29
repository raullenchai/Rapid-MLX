## Why

Users serving Apple Silicon models on Rapid-MLX (especially sparse global-only models like Gemma 4 / Bolt E4B `fa_5_11_17_23` and hybrid recurrent MoEs like Qwen4-35B-A3B and Cascade 3 / Nemotron-H 30B-A3B) need a way to inject precomputed **MongrelKV** (`https://github.com/VisorCraft/MongrelKV`) binary memory pages directly into MLX prompt caches at request time without re-prefilling megabytes of context or polluting shared prefix/response caches.

## Scope

Adds opt-in, fail-closed **MongrelKV** integration (`feat/mongrelkv-v2-sparse-kv`) to Rapid-MLX consuming the canonical `mongrelkv` and `mongrelkv-mlx` packages directly (zero duplicated wire codec or MLX hydration code):

- **Canonical codec & hydration wiring (`rapid_mlx/mongrelkv.py`, `pyproject.toml`):**
  - Delegates `.mkkv` v1/v2, `MHSP` v1/v2 (Qwen4 QSA/GDN/PLE), and `CHSP` v1/v2 (Cascade 3 / Nemotron-H Mamba-2 + NoPE) parsing, CRC32/SHA-256/HMAC-SHA256 verification, `O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC` bounded regular-file reads, component-wise symlink rejection, FP64 RoPE rebasing, and MLX cache hydration directly to `mongrelkv` and `mongrelkv-mlx` (`pip install rapid-mlx[mongrelkv]`).
  - Handles `captured_token_origin` (`P_orig`) single-pass FP64 RoPE rebasing (`delta_pos = pos_offset - P_orig`, zero rotation when `delta_pos == 0`), `k_norm_after_rope` rejection, flat `rope_parameters`/`rope_scaling` (`yarn` etc.) checks, non-global `MKKV` `delta_pos != 0` rejection, and partial-presence `MHSP`/`CHSP` fail-closed validation.
- **CLI & config (`rapid_mlx/cli_parser.py`, `rapid_mlx/cli.py`, `rapid_mlx/config/server_config.py`, `rapid_mlx/server.py`):**
  - Adds opt-in `--enable-mongrel-kv-dir` (disabled by default; validated as an existing directory) and in-memory `--mongrel-kv-hmac-key`.
- **OpenAI & Anthropic route integration (`rapid_mlx/api/models.py`, `rapid_mlx/api/anthropic_models.py`, `rapid_mlx/routes/chat.py`, `rapid_mlx/routes/completions.py`, `rapid_mlx/routes/anthropic.py`, `rapid_mlx/routes/responses.py`):**
  - Adds optional `mongrel_kv` (`MongrelKVRequestOptions`) and flat `mongrel_kv_page` / `mongrel_kv_pos_offset` fields to `/v1/chat/completions`, `/v1/completions`, and `/v1/messages` with O(1) early bypass when unset.
  - Validates allowlist, symlinks, FIFOs, CRC32/SHA-256/HMAC, `system_prompt_sha256` (strictly rejecting non-text system blocks), local `mindfall_base_fingerprint.json`, `enable_thinking == false` (rejecting explicit `true` and Anthropic `enabled`/`adaptive` while forcing `enable_thinking=False` on chat MongrelKV requests), multimodal media rejection, live KV quant / speculative decoding runtime compatibility, and model/layer geometry before SSE streaming begins (HTTP 400).
  - Disables HTTP `ResponseCache` lookup/store for MongrelKV requests, rejects `mongrel_kv*` fields fail-closed on `/v1/responses`, and escapes caller-supplied `prompt_cache_key` values starting with `mongrelkv:`.
- **Scheduler & prefix-cache isolation (`rapid_mlx/request.py`, `rapid_mlx/engine_core.py`, `rapid_mlx/engine/batched.py`, `rapid_mlx/scheduler.py`):**
  - Hydrates verified pages on the scheduler worker thread (`add_request`), skips PFlash and all RAM/radix/paged/disk prefix caches (`_skip_prefix_cache`, `cache_persist=False`, `_resolve_snapshot_boundary=0`, `_snapshot_promoted_prompts` skip, `_seed_hybrid_checkpoints` skip), validates empty `RotatingKVCache` entries in `_validate_cache`, keeps MongrelKV requests strictly solo in `_schedule_waiting`, and fails closed instead of silently falling back to cold prefill on cache validation/insert errors.
- **Test suite (`tests/test_mongrelkv.py`):**
  - Covers official 45-vector conformance parity, live `mlx-cpu` `gemma4_text` / `qwen4_exp` / `nemotron_h` hydration & continuation parity, live `Scheduler` + `MemoryAwarePrefixCache` zero-leak & solo-batch isolation, FastAPI streaming/non-streaming & adversarial HTTP 400 checks across all four routes, `ResponseCache` isolation, and CLI parsing.

## Non-goals

- Does not duplicate binary `.mkkv`/`MHSP`/`CHSP` parsers, dequantizers, or MLX hydration code inside Rapid-MLX (consumes `mongrelkv` and `mongrelkv-mlx` directly).
- Does not enable MongrelKV disk loading by default or accept arbitrary client file paths outside `--enable-mongrel-kv-dir`.
- Does not support combining MongrelKV pages with multimodal media (MLLM), live KV cache quantization, speculative decoding (MTP/DSpark/Suffix), or `/v1/responses` (all fail closed with HTTP 400).

## Acceptance

- Standard requests without `mongrel_kv*` fields take an O(1) fast-path with unchanged behavior, prefix caching, and `ResponseCache` behavior.
- Requests with `mongrel_kv*` fail closed with HTTP 400 when `--enable-mongrel-kv-dir` is unset or on any security/provenance/geometry/architecture/runtime violation (including `stream=true` before SSE starts).
- Verified `.mkkv` v1/v2, `MHSP` v1/v2, and `CHSP` v1/v2 pages hydrate accurately into `gemma4_text`, `qwen4_exp`, and `nemotron_h` caches with zero prefix-cache or response-cache leakage and strict solo batch isolation.

## Verification

**Host validation scope (Linux x86_64 CPU, `mlx==0.33.0`, `mlx-cpu==0.33.0`, stock `mlx-lm==0.31.3`, `mongrelkv==0.1.0`, `mongrelkv-mlx==0.1.0`):**

- `ruff check` across all 17 touched files and `ruff format --check rapid_mlx/mongrelkv.py tests/test_mongrelkv.py`: 0 errors.
- `pytest -q tests/test_mongrelkv.py tests/test_anthropic_models.py tests/test_anthropic_route_thinking_gate.py tests/test_cache_persist_request.py tests/test_response_cache.py tests/test_anthropic_thinking_controls.py`: **142 passed** (0 failures):
  - `tests/test_mongrelkv.py` (`5/5` passed): `45/45` official `conformance/vectors.json`, real `mlx-cpu` `gemma4_text` sparse 4L + `Scheduler` + `MemoryAwarePrefixCache` + live solo-batch isolation, real `mlx-cpu` `qwen4_exp` `MHSP` v1/v2 continuation parity, real `mlx-cpu` `nemotron_h` `CHSP` v1/v2 continuation parity, FastAPI OpenAI/Anthropic/Responses streaming/non-streaming + `ResponseCache` isolation + adversarial HTTP 400s, and CLI parser checks.
  - Existing Rapid-MLX Anthropic, `cache_persist`, and `ResponseCache` regression tests (`137/137` passed) pass unchanged.

**Apple Silicon Metal runtime note:** Live macOS Metal GPU execution, Metal custom kernels, and Apple Silicon throughput benchmarks require an Apple Silicon Mac and were not executed on this Linux x86_64 host.

## Behaviour delta

No default behavior changes. MongrelKV page loading is disabled by default (`--enable-mongrel-kv-dir` unset), and standard requests without `mongrel_kv*` fields follow the unchanged prefill/cache/response-cache path.

## Checklist

- [ ] Tests pass locally (`python3 -m pytest tests/ -x`)
- [ ] Lint passes (`ruff check && ruff format --check`)
- [ ] Self-validated with `python3 -m scripts.pr_validate.pr_validate <PR#>`
- [ ] If new tests touch a critical code path (parser / scheduler / security), I've spot-checked that they fail when the corresponding production line is broken
- [ ] Updated README/docs if applicable
- [ ] No breaking changes to existing API
