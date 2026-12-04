# Qwen4 MTP fast-path dispatch investigation

## Evidence and limits

The reported M3 Ultra server runs used one request, a short prompt, and 512
output tokens. At `d5158a411`, ordinary decode improved from approximately
47 to 56 tok/s, while MTP with all switches enabled fell from 57.9 to
35–43 tok/s. Disabling individual switches restored approximately 58 tok/s.
These are operator-provided results, not measurements from this investigation.

The source establishes dispatch and numerical inconsistencies. It does **not**
establish the Metal cause of the all-on slowdown. In particular, attributing
it to per-layer eager submission during verification contradicts the old gate:

- `spec_decode/mtp/generator.py:1000` always requests `return_hidden=True`
  from the target. K=1 verification passes two tokens and `n_confirmed=1`
  (`generator.py:1873`); singleton parked steps also request hidden states.
- At `d5158a411`, `models/qwen4_exp.py:2254` excludes hidden-state capture
  and rollback from eager submission. Thus switching Qwen4 eager dispatch
  off should not directly change submission inside those MTP target calls.
  The Qwen4 draft head also had no eager submission hook.
- At that commit, `models/qwen4_exp.py:824` excludes projection fusion during
  rollback. The server also skips ordinary GDN enrollment for MTP
  (`engine/batched.py`, the block following `install_lane_matmul`), while
  `lattice/mtp.py:gdn_fusion_enabled` has measured Qwen3.5 cells, not Qwen4
  cells. Removing only the runtime rollback gate would therefore be insufficient.
- The old affine4 wrapper (`patches/qwen35_affine4.py:376`) rejects
  `target_verify=True`, but a singleton target call previously passed False.
  Affine4's install probe admits up to 2% relative RMS error (old line 435).
  Mixing this approximate target path with stock verification can change
  logits and the hidden state supplied to the drafter. Reduced acceptance
  is a hypothesis to measure, not a demonstrated explanation of these timings.
- The ordinary MoE installers (`engine/batched.py:2468`, `:2483`) run before
  the native MTP head is built by `spec_decode/mtp/qwen4_exp_inject.py`.
  Class patches alone do not enroll a new instance. The head was consequently
  missing packed gate/up weights and router/affine4 instance tags. Newly
  constructed MLX modules also start in training mode; the head did not inherit
  the already-loaded target's eval state, independently excluding inference
  fast paths. Attachment now propagates that state recursively before enrollment.
- Packed gate/up weights are explicitly handled in the native verify body
  (`models/qwen4_exp.py:SparseMoeBlock._routed_output`). Packing is performed
  at load time, not in the draft/verify loop. There is no source evidence of
  per-step repacking or shared target/head weight mutation.

This session cannot initialize Metal: importing the installed MLX aborts in
Metal device construction. Host contracts run in a separate Python 3.12
environment without MLX. Numerical tests are provided for a Metal rerun;
passing host tests does not qualify inference or throughput.

## Implemented behavior

| Path | MTP target / verify | MTP head | Eligibility and fallback |
| --- | --- | --- | --- |
| GDN input projections | Fused, including width 2 and rollback | Head uses full attention, so no GDN | Per-layer byte probe across widths 1–8 and FP16/BF16; actual row limit and admitted dtype required. Other shapes use split matmuls. Split attributes remain available as views of one packed allocation. |
| MoE router | Fused for eligible slabs, preserving verify's unsorted expert gathers | Enrolled after head weights load | Tagged compatible block, at most 8 flattened rows, FP16/BF16, supported expert/top-k geometry, no sharding or training; byte probe against native routing at every width 1–8. Otherwise native routing. |
| Affine4 experts | Excluded from both hidden-capture singleton targets and verify, keeping target expert math consistent | Enrolled after packing and router qualification | Existing fixed 2048/512/256-expert, top-8, affine4/group-64, BF16 layout checks and numerical probe; batch 1, widths 1–9. Approximate accumulation is retained only on ordinary decode/draft paths. |
| Eager submission | Enabled for hidden capture and rollback | Submit the one decoder layer | Inference, batch 1, widths 1–8, existing Qwen4 kill switch enabled. Submission schedules lazy work; it does not evaluate a host scalar. |
| Fused singleton GDN recurrence | Still excluded during rollback | Not applicable | Its admission requires a singleton and no rollback. Verification continues to use `qwen4_gdn_verify` and records every rollback boundary. Projection fusion is independent of recurrence fusion. |

Head enrollment occurs once, after strict tensor validation/load, in dependency
order: pack gate/up, qualify router, qualify affine4. The Qwen4 injection path
also enrolls the base GDN projections explicitly. Existing kill switches and
probe-decline fallbacks remain active.

## Metal rerun

For a short diagnostic run:

```bash
RAPID_MLX_QWEN4_FASTPATH_STATS=1 rapid-mlx serve qwen4-35b
```

Each `[qwen4_fastpaths]` line reports phase (`target`, `verify`, or `draft`),
batch, width, and hit/fallback counts for that forward. With K=1 and eligible
weights, expect width-2 verify calls with `gdn_projection.hit`, `router.hit`,
and `eager.hit`; affine4 reports `fallback.target_verify`. Draft width-1 calls
should report `affine4.hit` plus `router.hit` if enrollment succeeds, or the
corresponding fallback. GDN counters are absent on the full-attention head.
Ordinary prefill, parked steps, and head-history rebuilds also produce lines;
do not assume every forward corresponds to a successfully accepted draft.
Counts describe host dispatch construction, not GPU completion or timing.

Turn diagnostics **off** for throughput measurement. Repeat the original
512-token server workload, same prompt, sampling settings, K=1, cache state,
and competing workloads. Warm up each fresh server, then collect at least five
runs of all-on and the same individual ablations, plus MTP-off decode. Record
median/range, generated token count, draft attempts/accepts, and acceptance
ratio. Use per-run deltas of `rapid_mlx_spec_decode_attempts_total` and
`rapid_mlx_spec_decode_accepts_total` from `/metrics`; the exported ratio is
cumulative. Keep model revision, MLX/macOS versions, actual environment
switches, and startup enrollment logs with the results. Also compare a fixed
greedy prompt across repeated runs to detect unstable output.

Restoring at least the main MTP throughput without reducing acceptance is the
performance acceptance criterion. If the all-on regression persists, capture
these dispatch logs alongside a Metal trace; the old eager-dispatch ablation
alone cannot identify its cause.

## Local verification

Python 3.12, without MLX installed:

```bash
python -m pytest tests/test_qwen4* tests/test_*mtp* tests/test_native_mtp.py \
  tests/test_qwen35_affine4.py tests/test_qwen35_moe_router.py \
  tests/test_gdn_in_proj_fusion.py tests/test_no_out_of_band_routing.py -q
python -m pytest tests/headless_mlx/test_qwen4_fastpath_contracts.py \
  tests/headless_mlx/test_mtp* -q
ruff check .
ruff format --check .
```

The first suite passes with MLX-dependent tests skipped; the second covers
host dispatch, enrollment order, target numerical-path consistency, opt-outs,
and rollback wiring using inert array seams. The Metal suite additionally
tests width-2 router parity, affine4 small-width kernels, projection/cache
snapshot parity, eager capture/rollback parity, and head inference mode.
Those numerical tests require a separate Metal run.
