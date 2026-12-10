# Telemetry v2 inference-path overhead

Measured on 2026-09-21 on macOS 26.5.2, Apple M3 Ultra, arm64, with Python
3.12.14 from the validation environment.

The worker benchmark timed 500 sequential calls to the real worker half of
`emit_completed_request()` after 50 warmups. Each sample included model,
endpoint, caller and result normalization; one real SQLite `store.record()`;
the real registry/envelope `track()` path at bucket crossings with an injected
in-memory sender; and the successful request's real `emit_active_day()` claim.
The database lived under an isolated explicit temporary `HOME`. The
official-build stamp, consent result, version (`0.15.1`), and Apple Silicon
platform facts were injected exactly as in the loopback emitter test.

Worker result after the per-process active-day memo was added:
`n=500 p50_ms=0.5171 p95_ms=0.6275 max_ms=2.0481`.

The response-path benchmark timed 1,000 calls to the public
`emit_completed_request()` while the then-current dedicated telemetry worker performed
the corresponding SQLite update. Each iteration timed only the public call,
then waited outside the timed region for that real worker item to finish before
starting the next sample. No latch or replacement worker was used. The test
suite separately holds the real SQLite write lock in a second process and
requires both the request-side call and an unrelated `asyncio.to_thread()` call
to return within 50 ms.

On-loop result: `n=1000 p50_us=4.29 p95_us=5.50 max_us=8.42`. This historical
measurement used executor admission/submission with an idle queue; review round
3 replaced that executor with a lazy daemon thread so interpreter shutdown can
never join a SQLite-blocked telemetry worker. SQLite, active-day, registry, and
PostHog work still run outside asyncio's shared default executor. At most 64
items wait in the queue in addition to the item currently running; further
items are dropped immediately. At process exit queued items are dropped without
draining or joining, and `fork()` resets the child to a fresh queue and worker
state.

The worker p50 remains below the T8 1 ms budget, while the request coroutine
pays the live consent gate plus bounded queue admission.
Successful emits remain after response
serialization or the streaming terminal marker; generation errors use the
separate `failed` counter and client disconnects emit nothing.

## Surface and audio-model attribution

The Python emitter attributes every event from a process declared as
`RAPID_MLX_PROCESS_ROLE=desktop-sidecar` to `surface=desktop`. Sidecars do not
emit `app_opened`; that lifecycle event remains owned by the Desktop app.
Standalone `serve` processes report `server`, and other CLI commands report
`cli`. Role detection is also the fallback when a sidecar emitter is reached
without passing through either Python entry point.

The Desktop dictation client sends its selected audio catalog alias (normally
`whisper-small`) to `/v1/audio/transcriptions`. The route resolves that alias to
the checkpoint repo before applying the privacy-safe telemetry model-id rule.
Resolved repos from the shipped audio catalog now map back to a catalog alias,
just like text/image catalog repos; non-catalog, local, private, and unproven
repos retain the existing redaction rules.

Reproduce the worker measurement by timing this body with
`time.perf_counter_ns()` under an explicit temporary `HOME` and the injected
official-build/consent/context fixtures described above:

```python
inference._record_completed_request(
    model="<custom>",
    endpoint="/v1/chat/completions",
    caller_agent="cursor/1.0",
    caller_client=None,
    result="ok",
)
```

## Counter cardinality

The closed registry currently has 10 endpoint values (including `other`), 39
caller values (27 before the #4041 harness labels — codex, opencode, pi,
qwen-code, deepseek-harness — joined; 32 before the seven runtime-family
labels — ai-sdk, electron, apple-app, bun, deno, dart, browser), and one `ok`
key plus one `failed` key per `inference_error_class` value (10):
10 × 39 × 11 = 4,290 worst-case counter keys per model.
`store.MAX_KEYS = 121_000` therefore holds every combination for
28 complete models (`28 × 4,290 = 120,120`); the 29th model is where a fully
saturated worst-case installation begins exhausting new keys. The cap was
raised from 2,000 to 12,000 when that allowed only 5 complete models, from
12,000 to 67,000 when failures started being counted per class (which would
otherwise have left 5), from 67,000 to 80,000 when #4041 added the five
harness caller labels, from 80,000 to 90,000 when `/v1/rerank` became the
ninth endpoint value, from 90,000 to 110,000 when the runtime-family caller
labels split the `other` bucket, and from 110,000 to 121,000 when `/v1/videos`
became the tenth endpoint value. Even 121,000 short rows remain a small local SQLite
database, and existing keys continue counting at the cap. The longest key
the registry permits (its 128-character `model_id` cap on a failed request) is
204 characters, under `store.MAX_KEY_LENGTH = 256`; `telemetry_model_id()`
itself caps ids at 96 characters, so real keys stay at or under 172. `tests/test_telemetry_inference.py`
derives both numbers from the registry, and `tests/test_telemetry_store.py`
fills a real database to the unpatched cap.

### Desktop foreground use

Desktop owns `app_opened`: after persisted consent, it invokes the model-free
`rapid-mlx telemetry desktop-opened --trigger launch|day_rollover` helper with
the Desktop sidecar role and app version. The helper uses the existing release
build gate, live consent checks, shared install ID, common props and PostHog
`/batch/` sender. It does not start a server or emit `active_day`.

A process claims one launch attempt and records the UTC date locally. Subsequent
foreground activation or keyboard/mouse/scroll input claims at most one rollover
attempt per newer UTC date. Relaunches can each emit launch, including on the
same date; the daily variant cannot also fire that date. Claims precede delivery
(no retries); opt-out leaves claims untouched. Background uptime alone emits
nothing. `active_day` retains its first-successful-inference semantics.
