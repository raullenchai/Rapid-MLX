# Latent sparse attention for long prompts

## Result

Not adopted. Latent sparse attention (LSA) made reading a 128k prompt 31% faster
on an M3 Ultra, but missed the 15% target at 64k and was 10–19% slower on an
M5 Max. It is worth another look only under the conditions at the end.

LSA replaces full attention in the model's 16 full-attention layers: an index,
built with a pre-trained map, picks which earlier tokens to read. Two variants were tested against dense attention:

- **Hybrid:** LSA while reading the prompt, then the normal dense path with
  native MTP for the answer. This is the variant that could have shipped.
- **Everywhere:** LSA for the prompt and the answer, without MTP.

## Environment

- Dates: 2026-11-03 and 2026-11-04
- Model: Qwen3.8-27B 4-bit with MTP; no other model was tested
- Machines: M3 Ultra 256 GB, M4 Pro 48 GB, M5 Max
- One request at a time, greedy, MTP depth up to 3, prompt chunks of 2048
- A context of 64k means 65,536 tokens

## Targets set before the test

| Target | Outcome |
| --- | --- |
| First token at least 15% sooner at 64k and above, on two machines | Missed |
| Decode speed within 3% of dense with MTP | Missed |
| Correct answers on long-document questions, close token probabilities | Met by the samples tested with the hybrid variant |

## Hybrid variant

Median of two runs. Lower is better for first token, higher for decode.

| Machine | Context | First token, dense → LSA (s) | Change | Decode, dense → LSA (tok/s) | Change | Peak memory, dense → LSA (GB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M3 Ultra | 32k | 108.82 → 105.65 | 2.9% sooner | 41.82 → 42.18 | +0.9% | 24.4 → 21.5 |
| M3 Ultra | 64k | 248.14 → 215.34 | 13.2% sooner | 37.36 → 32.14 | −14.0% | 29.8 → 23.9 |
| M3 Ultra | 128k | 640.02 → 440.47 | 31.2% sooner | 23.71 → 24.51 | +3.4% | 40.7 → 28.8 |
| M4 Pro | 32k | 348.26 → 338.41 | 2.8% sooner | 18.49 → 17.11 | −7.5% | 24.4 → 21.6 |
| M4 Pro | 64k | 795.57 → 682.62 | 14.2% sooner | 13.67 → 14.63 | +7.0% | not summarized |

The decode change comes mostly from the answer itself: a slightly different
prompt state leads to a different greedy continuation, which changes how many
draft tokens are accepted. Other prompts at 64k gave −13.5% and +4.4%. At least
five prompts on an idle machine are needed to bound the average.

## LSA everywhere

One run each. The M5 Max was only tested with this variant, and its first-token
times are the reason the idea stopped.

| Machine | Context | First token, dense → LSA (s) | Change | Decode, dense → LSA (tok/s) |
| --- | --- | ---: | ---: | ---: |
| M3 Ultra | 32k | 109.18 → 106.43 | 2.5% sooner | 31.08 → 18.49 |
| M3 Ultra | 64k | 249.59 → 215.93 | 13.5% sooner | 27.95 → 14.90 |
| M3 Ultra | 128k | 639.18 → 454.39 | 28.9% sooner | 23.64 → 8.73 |
| M4 Pro | 32k | 349.36 → 336.88 | 3.6% sooner | 13.06 → 8.60 |
| M4 Pro | 64k | 785.66 → 680.23 | 13.4% sooner | 10.03 → 6.45 |
| M5 Max | 8k | 10.33 → 12.01 | 16.2% later | 24.35 → 19.24 |
| M5 Max | 32k | 45.40 → 54.06 | 19.1% later | 22.22 → 15.69 |
| M5 Max | 64k | 102.31 → 112.35 | 9.8% later | 19.60 → 12.23 |

LSA must not be used while writing the answer: decode is 14–63% slower and
token probabilities drift.

## Quality

The hybrid variant answered every long-document sample correctly, with the same
most likely token as dense at every compared position. Mean KL divergence was at
most 4.7e-4; the largest single value was 8.4e-3. This is a small sample, not a
general long-context evaluation. It was not run on the M5 Max, and the M4 Pro
was checked at 32k only.

## Why it is slower on the M5 Max

This is an inference from the timings, not a profile. Reading a prompt is
limited by compute. The M5 Max has matrix hardware that makes dense reading
about 2.4 times as fast as on the M3 Ultra, and the LSA kernel does not use it.

## Limitations

- One model and few prompts.
- The M4 Pro ran out of memory at 128k with dense attention.
- Some M3 Ultra runs were disturbed by other GPU work and are left out.

## When to reopen

- An LSA kernel that uses the M5 matrix hardware gives a first token at least
  15% sooner at 64k and above on an M5 Max, or
- the product needs a low-memory mode for very long prompts. The saving at 128k
  was 29%, or 11.9 GB.
