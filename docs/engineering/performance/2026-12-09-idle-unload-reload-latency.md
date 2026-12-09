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
stays up while the model is unloaded.

Only the time to the first token is reported. On `qwen4-35b` some streams then
ended with `engine_aborted` ("MTP head cache cannot restore the committed
boundary"), warm and after a reload alike. That is a separate 1.1.6 regression
on this alias, not an effect of the idle unload: it reproduces with no idle
unload configured, and `lfm3-1.7b-4bit` and `qwen3.5-9b-4bit` logged none.

## Method

- Commit `173669221` (`main`, editable install), `mlx` 0.32.5, `mlx-lm`
  0.31.3, Apple M3 Ultra, 256 GB, macOS 26.5.2.
- Models: the 4-bit aliases above at their pinned revisions; `qwen4-35b` runs
  with MTP speculative decode, which the server enables for it by default.
  One request at a time, default context settings.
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

- **These reloads read the weights from disk.** After every load the server
  drops the weight files from the file cache (`ubc_evict`; the log shows it at
  startup and at each reload, for example 30.3 GB for `qwen4-35b`), so a
  reload does not find them in memory. The disk here is the internal SSD of a
  Mac Studio. A slower disk, or a Mac that is swapping, will take longer.
- One machine, at the fast end of the range. Slower chips will take longer.
- Short prompt, repeated, so each timed request reuses the cached prompt
  prefix (the log shows 28 of 29 prompt tokens cached). The server saves the
  prefix cache to disk at unload; whether a long conversation gets it back
  after a reload was not tested.
- The machine was shared (load average about 7 on 28 cores) during the run.

## Reading

The cost is a one-time wait of seconds after a long idle period, in exchange
for returning the model's memory to the system. For a 15-minute threshold that
is an acceptable trade for interactive use on this hardware. It is not
acceptable for benchmarks or latency-sensitive callers, so a default must keep
`--idle-unload-seconds 0` as an explicit way to turn it off, and the reload
must be visible in the log (it is). Measure a 16 GB Mac before choosing the default threshold: this machine is at
the fast end.
