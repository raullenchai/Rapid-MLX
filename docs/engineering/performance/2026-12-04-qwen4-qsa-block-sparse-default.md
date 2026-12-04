# Qwen4 QSA block-sparse prefill default-on qualification (2026-12-04)

## Summary

Promoted `rapid_mlx/kernels/qsa_block_sparse.py` from opt-in (`env_truthy`) to
default-on (`env_falsey`, opt-out via `RAPID_MLX_QSA_BLOCK_SPARSE=0`) and
updated the built-in lattice crossover in
`rapid_mlx/lattice/profiles/builtin.json` (`qsa-block-sparse-crossovers`) to:

- `qsa_block_sparse_min_query`: `64` (unchanged; decode `q=1` and MTP verify
  `q=2..8` stay declined with `"query below crossover"`).
- `qsa_block_sparse_min_kv`: `10240` (was `16384`), chosen from per-chunk
  end-to-end medians where block-sparse flips from break-even at `8192`
  (+0.8%) to reliably faster at `10240` (+7.3%, worst sample faster than best
  dense sample).

## Environment

- Base commit: `724bd0856` (`perf/qwen4-qsa-block-sparse-default`)
- Hardware: Apple M3 Ultra, 256 GiB unified memory (`applegpu_g15d`)
- OS: macOS 26.5.2 (arm64)
- Python / MLX / mlx-lm: `3.12.13` / `0.32.5` / `0.31.3`
- Model: `mlx-community/Qwen4-35B-A3B-4bit-text` (4-bit affine quantization,
  group size 64, bf16 activations, 40 layers, 10 QSA layers,
  `indexer_budget=2048`, `indexer_compress_ratio=4`)
- Workload: batch 1, 2048-token prefill chunks, 1 warmup (`run(2048)`) per
  process, one process per configuration, serialized GPU runs.

## Precedence investigation

In `rapid_mlx/models/qwen4_exp.py`:

- `indexed_splitk_decline_reason` only admits query lengths `{1, 3}` (decode
  and narrow verify), so it always declines during 2048-token prefill
  (`"query length is not qualified"`) and cannot preempt `block_sparse`.
- `qsa_stage1` is the stage-1 block selector in `QSAIndexer.__call__`, which
  is orthogonal to stage-2 attention in `QSAAttention.__call__` (and declines
  on MLX `0.32.5` / physical KV `< 65024`).

Inspecting the prior combined run (48k = 42.20 s) showed
`RAPID_MLX_QSA_BLOCK_SPARSE` had been set to the single literal string
`"1 RAPID_MLX_QSA_STAGE1=1 RAPID_MLX_QSA_INDEXED_SPLITK=1"`, which failed
`env_truthy` and fell back to dense attention. Re-running with properly
separated environment variables preserved the block-sparse speedup
(49,152 tokens in `32.82 s`).

## Crossover measurements

### Per-chunk end-to-end latency (2048-token chunks, 3-repeat medians after 1 warmup)

| Physical KV | Stock dense (s) | Block-sparse `min_kv=0` (s) | Speedup | Decision |
| ---: | ---: | ---: | ---: | --- |
| 2048 | 1.1427 | 1.1229 | — (QSA inactive) | dense |
| 4096 | 1.0938 | 1.1583 | 0.944x (-5.9%) | declined |
| 6144 | 1.1881 | 1.2701 | 0.935x (-6.9%) | declined |
| 8192 | 1.2712 | 1.2615 | 1.008x (+0.8%) | declined |
| 10240 | 1.3643 | 1.2716 | 1.073x (+7.3%) | **admitted** |
| 12288 | 1.4124 | 1.2616 | 1.119x (+11.9%) | admitted |
| 14336 | 1.5178 | 1.3185 | 1.151x (+15.1%) | admitted |
| 16384 | 1.6231 | 1.2960 | 1.252x (+25.2%) | admitted |
| 18432 | 1.6130 | 1.2641 | 1.276x (+27.6%) | admitted |
| 20480 | 1.8239 | 1.4858 | 1.228x (+22.8%) | admitted |

Isolated Stage-2 probes (dense mask + SDPA vs sort + `block_sparse_attention`)
confirmed `query_length=64` is already `1.22x` faster at `kv=10240`
(`2.473 ms` vs `2.034 ms`) and `1.37x` faster at `kv=16384`
(`3.240 ms` vs `2.357 ms`).

### End-to-end prefill (`simple_prefill.py`, back-to-back quiet-GPU runs)

| Prompt length | Opt-out `=0` (s) | Opt-out tok/s | Default on (s) | Default tok/s | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4096 | 2.31 | 1775 | 2.23 | 1840 | 1.036x (both dense; GPU jitter) |
| 8192 | 4.75 | 1726 | 4.70 | 1744 | 1.010x (both dense) |
| 16384 | 10.23 | 1602 | 9.51 | 1724 | **1.076x (+7.6%)** |
| 32768 | 24.05 | 1362 | 20.17 | 1625 | **1.193x (+19.3%)** |
| 49152 | 41.30 | 1190 | 30.80 | 1596 | **1.341x (+34.1%)** |

Initial exploratory runs on the same host (before the edit, during slightly
higher shared-GPU load) measured:

| Prompt length | Stock `=0` (s) | `=1, min_kv=0` (s) | `=1, min_kv=16384` (s) | `=1, min_kv=10240` (s) |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 2.30 | 2.41 | 2.32 | 2.37 |
| 8192 | 4.84 | 5.14 | 4.88 | 4.90 |
| 16384 | 10.74 | 9.90 | 10.49 | 10.11 |
| 32768 | 24.74 | 21.90 | 21.14 | 21.00 |
| 49152 | 42.43 | 32.16 | 32.39 | 31.99 |

## End-to-end parity (stock `=0` vs default unset)

| Check | Result |
| --- | --- |
| 16,384 last-token logits max abs diff (fp32 cast of bf16) | `1.2500` (mean `0.2229`) |
| 16,384 top-1 token match | **Yes** (`18100 == 18100`) |
| 49,152 last-token logits max abs diff (fp32 cast of bf16) | `1.5781` (mean `0.2527`) |
| 49,152 top-1 token match | **Yes** (`6326 == 6326`) |
| 49,152 greedy 32-token continuation identity | **32 / 32 identical** |
| Default route constructions (16k / 48k / decode / verify w=2,3,4,8) | `40` / `200` / `0` / `0` |

## Commands

```bash
# Default-on prefill timing (env unset)
env -u RAPID_MLX_QSA_BLOCK_SPARSE -u RAPID_MLX_BENCHMARK_KNOBS \
  PYTHONPATH=. \
  python \
  simple_prefill.py \
  --lengths 4096 8192 16384 32768 49152

# Opt-out dense control
env -u RAPID_MLX_BENCHMARK_KNOBS RAPID_MLX_QSA_BLOCK_SPARSE=0 \
  PYTHONPATH=. \
  python \
  simple_prefill.py \
  --lengths 4096 8192 16384 32768 49152

# Properly separated three-flag check
RAPID_MLX_QSA_BLOCK_SPARSE=1 RAPID_MLX_QSA_STAGE1=1 RAPID_MLX_QSA_INDEXED_SPLITK=1 \
  PYTHONPATH=. \
  python \
  simple_prefill.py \
  --lengths 49152

# Regression tests
PYTHONPATH=. \
  python -m pytest \
  $(rg -l "block_sparse|qsa" tests/) tests/test_no_out_of_band_routing.py -v
```

## Limitations and risks

- **Numerical reduction order:** Block-sparse online softmax accumulates in
  physical block order rather than dense SDPA tile order. Over 40 bf16 MoE
  layers this yields up to `1.58` max absolute logit drift at 48k even though
  top-1 and 32-token greedy continuations matched identically on the tested
  prompt; borderline sampling or ties can still differ from dense attention.
- **Hardware coverage:** Measured only on M3 Ultra (`applegpu_g15d`, MLX
  `0.32.5`). Smaller Apple Silicon tiers (e.g., M2/M3/M4 Pro/Max) may have a
  slightly different KV crossover around 8k–16k, though `RAPID_MLX_QSA_BLOCK_SPARSE=0`
  and lattice overlays provide immediate override controls.
- **Shared-host timing noise:** Host GPU runs shared hardware with background
  services; absolute timings varied ~3–4% across intervals, so back-to-back
  default vs opt-out runs were collected for the final comparison.

`simple_prefill.py` is a minimal timer: it loads the model with
`load_model_with_fallback`, feeds a repeated English sentence in 2048-token
chunks through `make_prompt_cache`, evaluates the cache state after each chunk,
and reports the best wall time per prompt length after one 2048-token warmup.
