# First-token latency after an idle unload (2026-12-09)

## Question

`serve --idle-unload-seconds N` frees the primary model's weights after N idle
seconds and reloads them on the next request. The background agent already
runs with 900 seconds. Before making an idle unload the default for foreground
`serve`, we needed the cost: how long does the first request after an unload
wait for its first token?

## Result

Time to first token, seconds. Three runs per cell, all shown.

| Model | Weights on disk | Warm | After idle unload |
| --- | --- | --- | --- |
| `lfm3-1.7b-4bit` | 1.0 GB | 0.02, 0.02, 0.02 | 0.99, 0.98, 0.99 |
| `qwen3.5-9b-4bit` | about 6 GB | 0.02, 0.02, 0.02 | 3.43, 3.35, 3.35 |
| `qwen4-35b` | 31.8 GB | 0.02, 0.03, 0.02 | 9.41, 9.31, 9.13 |

The reload cost grows with the size of the weights: about 1 second for a 1 GB
model and about 9 seconds for a 32 GB model on this machine. The endpoint
stays up while the model is unloaded, and no request failed.

## Method

- Commit `173669221` (`main`), Apple M3 Ultra, 256 GB, macOS 26.5.2.
- Server: `rapid-mlx serve <alias> --port 8791 --idle-unload-seconds 20`, with
  `RAPID_MLX_TELEMETRY=0 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1`. Other settings are
  the defaults. One model at a time, under the large-model lock.
- Request: streaming `/v1/chat/completions`, one short user message,
  `max_tokens=16`. Time is from sending the request to the first content or
  reasoning delta.
- Warm: one request discarded, then three back to back.
- After idle unload: wait 40 seconds, then one request; three times. The
  server log shows "unloading primary model" before and "reloading primary
  model … on demand" at each of these requests.

## Limitations

- **The weights were still in the operating system's file cache.** The wait
  was 40 seconds on a 256 GB machine, so the reload read from memory, not from
  disk. After 15 idle minutes on a Mac under memory pressure the files may
  have been evicted, and the reload then pays a disk read too. Not measured.
- One machine, at the fast end of the range. Slower chips will take longer.
- Short prompt. A long prompt also loses its prefix cache on unload unless the
  disk snapshot restores it; that cost is not in these numbers.
- The machine was shared (load average about 7 on 28 cores) during the run.

## Reading

The cost is a one-time wait of seconds after a long idle period, in exchange
for returning the model's memory to the system. For a 15-minute threshold that
is an acceptable trade for interactive use on this hardware. It is not
acceptable for benchmarks or latency-sensitive callers, so a default must keep
`--idle-unload-seconds 0` as an explicit way to turn it off, and the reload
must be visible in the log (it is). Measure a 16 GB Mac with a cold file cache
before choosing the default threshold.
