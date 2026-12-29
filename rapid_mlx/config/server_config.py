# SPDX-License-Identifier: Apache-2.0
"""
Server configuration — replaces 30+ global variables in server.py.

All server-wide state lives here in a single ServerConfig instance,
accessible from routes and middleware via `get_config()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# A real runtime import, deliberately. It used to drag the whole engine in
# — ``rapid_mlx.engine`` eagerly imported ``engine_core``, which does
# ``import mlx.core`` at module scope — so naming ``BaseEngine`` here made
# ``rapid_mlx.config`` unimportable anywhere MLX is absent, and a wire
# adapter that consults ``get_config()`` died on Linux CI.
#
# The fix is in ``rapid_mlx/engine/__init__.py``, which now imports only the
# stdlib-pure ``base`` eagerly and defers the MLX-dependent members to PEP
# 562. Hiding this behind ``TYPE_CHECKING`` instead would have left
# ``typing.get_type_hints(ServerConfig)`` unable to resolve the name, and a
# runtime stand-in would have made it answer with the wrong type; keeping
# the import real and cheap is correct for the runtime and the type checker
# at once.
from ..engine.base import BaseEngine


@dataclass
class ServerConfig:
    """All server-wide mutable state in one place.

    Instead of 30+ module-level globals scattered across server.py,
    all state is accessed through this config object. Routes and
    middleware import ``get_config()`` to access it.
    """

    # --- Engine ---
    engine: BaseEngine | None = None
    model_name: str | None = None
    model_alias: str | None = None
    model_path: str | None = None
    # Immutable, provenance-carrying values used to construct the active
    # engine. Exposed read-only by /v1/runtime/config for Desktop and operators.
    effective_runtime_config: Any = None
    effective_runtime_model: str | None = None
    # Runtime owner for additional engines loaded into this process. The
    # legacy ``engine`` fields remain the protected startup/default model;
    # request routes consult this manager for residency, eviction, and status.
    residency_manager: Any = None
    # Optional demand-driven lifecycle for the configured startup model.
    # Its registry entry remains published while the weights are in standby.
    primary_model_lifecycle: Any = None
    # True only after lifespan has finished engine.start(), warmup,
    # prefix-cache load_from_disk, and MCP init. Used by /health/ready
    # so callers (e.g. validation pipelines) can wait for a real
    # readiness signal rather than racing the first inference against
    # in-progress warmup. Reset to False during lifespan shutdown.
    ready: bool = False

    # R15 Sven B2 (task #306): True once the server has received a
    # graceful drain signal (SIGTERM in the lifespan shutdown window,
    # or test/operator-driven flip via ``mark_draining()``). In-flight
    # requests continue to completion, but ``/healthz`` flips to 503
    # so a load balancer / k8s readiness probe stops sending new
    # traffic to the draining instance. Pre-fix the route returned
    # 200 OK right up until the process exited, so any new request
    # admitted in the drain window was dropped at TCP close — an
    # operator-visible request-loss class the R15 dogfood pass caught.
    draining: bool = False

    # Bind address and port stashed before Uvicorn starts so the shared
    # startup seam can print the "Ready:" banner only after warmup completes
    # and the listener is actually created.
    #
    # In the ``--listen-fd`` socket-activation branch, the supervisor owns
    # the bound address; the CLI populates ``bind_listen_fd`` instead, and
    # the post-bind startup seam prints the fd form. Mutually exclusive with the
    # host/port pair — see ``cli._run_uvicorn``.
    bind_host: str | None = None
    bind_port: int | None = None
    bind_listen_fd: int | None = None
    # Permission prompts are enabled only by the CUA-only startup path when it
    # owns an explicit loopback listener. Request metadata can be rewritten by
    # proxy middleware, so routes must not infer this property from client.host.
    cua_permission_requests_enabled: bool = False

    # --- Defaults ---
    default_max_tokens: int = 4096
    # True when ``default_max_tokens`` came from an explicit operator
    # setting such as ``serve --max-tokens``. In that case it is a hard
    # output cap even for thinking models; only implicit server defaults
    # may receive reasoning headroom.
    default_max_tokens_is_explicit: bool = False
    thinking_token_budget: int = 2048
    # 1800s (30 min) matches vLLM and most OpenAI-compat proxy
    # defaults. The old 300s default silently truncated reasoning
    # generations (DeepSeek-R1, Qwen-thinking) and 30B+ greedy
    # completions that needed >5 min of decode. Override via
    # CLI ``--timeout`` or per-request ``timeout`` field.
    default_timeout: float = 1800.0
    default_temperature: float | None = None
    default_top_p: float | None = None
    default_top_k: int | None = None
    default_min_p: float | None = None
    default_repetition_penalty: float | None = None
    default_presence_penalty: float | None = None
    default_frequency_penalty: float | None = None

    # Optional operational ceiling for prompt admission, independent of the
    # checkpoint's positional limit. Pool operators use this to bound prefill
    # memory and first-token latency. ``None`` keeps model-derived behavior.
    max_prompt_tokens: int | None = None
    # Operator-selected prompt + completion window. None uses the model's
    # declared window; the separate Metal admission gate still protects RAM.
    context_length: int | None = None

    # --- Sampling overlay (layers 3 & 4 of the resolve chain) ---
    # Resolve order for every sampling param:
    #   1. request body
    #   2. CLI --default-* flag (``default_temperature``, etc.)
    #   3. AliasProfile.recommended_sampling   (this dict)
    #   4. generation_config.json from model snapshot   (this dict)
    #   5. hard-coded fallback (only temperature + top_p)
    # Both overlays are populated by ``server.load_model()`` once the
    # model path is known. Empty dicts when unset.
    alias_recommended_sampling: dict[str, float | int] | None = None
    generation_config_sampling: dict[str, float | int] | None = None

    # --- Tool calling ---
    enable_auto_tool_choice: bool = False
    tool_call_parser: str | None = None
    tool_parser_instance: Any = None
    enable_tool_logits_bias: bool = False

    # --- Reasoning ---
    reasoning_parser: Any = None
    reasoning_parser_name: str | None = None
    # ``serve --default-reasoning-effort``: OpenAI ``reasoning_effort`` value
    # applied to requests that carry no reasoning knob of their own (#3714).
    default_reasoning_effort: str | None = None

    # --- MCP ---
    mcp_manager: Any = None
    mcp_executor: Any = None
    # Issue #1716: why MCP is not up, when it is not. Non-None means init or
    # reload failed; the server itself is unaffected.
    mcp_init_error: str | None = None
    # Server entries the tolerant config load dropped, as MCPRejectedServer.
    mcp_rejected: list = field(default_factory=list)
    # Path the config was loaded from, so a reload can re-read the same file.
    mcp_config_path: str | None = None

    # --- Embeddings ---
    embedding_max_inputs: int = 2048
    embedding_engine: Any = None
    embedding_model_locked: str | None = None

    # --- Reranking ---
    rerank_engine: Any = None
    rerank_model_locked: str | None = None
    # ``--rerank-max-documents``; 0 or negative disables the limit.
    rerank_max_documents: int = 1000

    # --- Auth ---
    api_key: str | None = None

    # --- Request-body size cap (DoS defense, #463 / rapid-desktop#273) ---
    # Hard cap on the wire-level request body size (bytes). Enforced at
    # the ASGI layer by ``RequestBodyLimitMiddleware`` BEFORE FastAPI
    # JSON parsing or tokenization runs, so an attacker who sends a
    # multi-MB body (10 MB → ~60 s hang, 100 MB → ~90 s hang were
    # observed pre-fix on a 27B alias) is bounced with 413 in
    # microseconds instead of starving a worker through full prefill.
    #
    # Default 8 MiB comfortably fits a 128k-token Qwen prompt
    # (≈ 500 KB JSON) plus tool schemas and a small inline image_url,
    # while still rejecting the 10–100 MB DoS payloads documented in
    # rapid-desktop#273. Overridable via ``--max-request-bytes`` or
    # ``RAPID_MLX_MAX_REQUEST_BYTES``; ``0`` disables the cap.
    max_request_bytes: int = 8 * 1024 * 1024

    # --- SSE keepalive (DoS / proxy idle-timeout defense, F-070) ---
    # Interval (seconds) at which ``_disconnect_guard`` emits an SSE
    # comment line (``: keepalive\n\n``) when the upstream generator
    # is silent. Prefill on long prompts (e.g. 64k-token Qwen) can
    # produce >60 s of pure TCP silence between the HTTP headers and
    # the first content delta — that silently kills EventSource clients
    # (browser ~45 s), nginx (``proxy_read_timeout 60``), Cloudflare
    # (100 s), and most reverse proxies. Emitting a comment line at a
    # fixed cadence keeps the connection alive without polluting the
    # parsed event stream (SSE comments start with ``:`` and are
    # ignored by every conforming consumer).
    #
    # Default 20 s sits comfortably below the tightest common idle
    # timeout (30 s — some SaaS gateways) while staying invisible to
    # short generations. Set to 0 via ``RAPID_MLX_SSE_KEEPALIVE_SECONDS=0``
    # to disable the heartbeat entirely (escape hatch for operators
    # whose upstream proxies are configured with generous timeouts).
    sse_keepalive_seconds: float = 20.0

    # --- Body-receive idle timeout (slow-DoS defense, F-072) ---
    # Maximum allowed idle time (seconds) between consecutive
    # ``http.request`` ASGI messages for a body-carrying request. When
    # exceeded, ``RequestBodyLimitMiddleware`` emits HTTP 408 and tears
    # down the connection. Defends against the slowloris-class attack
    # documented in F-072: send POST headers advertising
    # ``Content-Length: 1000000`` but then hold the socket open
    # forever without sending body bytes — pre-fix, the worker stayed
    # pinned indefinitely (≥30 s observed). With a fleet of such
    # sockets an attacker can starve the worker pool.
    #
    # Default 15 s is generous enough for honest slow clients on
    # mobile / satellite links (a 1 MB body at 64 kbps takes ~130 s
    # but ships ≥1 KB chunks every ~125 ms, well under the per-chunk
    # deadline) while bouncing connections that ship nothing. Set to 0
    # via ``RAPID_MLX_BODY_RECEIVE_TIMEOUT_SECONDS=0`` to disable.
    body_receive_timeout_seconds: float = 15.0

    # --- Behavior flags ---
    gc_control: bool = True
    no_thinking: bool = False
    pin_system_prompt: bool = False
    pinned_system_prompt_hash: str | None = None
    # Opt-in allowlisted directory for MongrelKV binary memory pages.
    # None disables disk page loading (fail closed).
    mongrel_kv_dir: str | None = None
    # Optional in-memory HMAC-SHA256 verification key for MongrelKV manifests.
    mongrel_kv_hmac_key: bytes | None = None

    # Keep a mid-conversation ``role="system"`` message at its original
    # position (folded into the following user turn) instead of hoisting
    # it into the leading system block. OFF by default — see
    # ``anthropic_adapter._relocate_mid_system_enabled`` for the trade.
    relocate_mid_conversation_system: bool = False

    # --- Audio lane (task #292) ---
    # Operator opt-in for ``/v1/audio/*`` routes on a TEXT-only server.
    # Pre-fix the audio router was unconditionally attached even when
    # the loaded model couldn't service the routes — Bo R13/R14 fuzz
    # wave caught the 500 / misleading-404 leak. The audio-mode boot
    # path (:func:`rapid_mlx.cli._serve_audio_mode`) sets this to True
    # automatically; the text-mode boot path leaves it False unless the
    # operator explicitly passes ``--enable-audio``.
    #
    # The routes/audio module also flips True implicitly when the
    # loaded model alias / HF id resolves through the audio registry,
    # so audio-mode servers don't need the flag — the gate is
    # `enable_audio_lane OR is_audio_name(model_name/alias)`.
    enable_audio_lane: bool = False

    # --- Multi-model ---
    model_registry: Any = None

    # --- KV cache dtype (R15 #300) ---
    # Stashed by the CLI right after :func:`resolve_kv_cache_dtype` so
    # ``/metrics`` can surface the effective dtype as a labeled gauge
    # even during the early window before the engine has finished
    # loading. The engine's own ``SchedulerConfig.kv_cache_dtype`` is
    # the canonical source post-load; this attribute is the fallback
    # for the pre-load metrics scrape (operators' uptime tooling
    # frequently scrapes within milliseconds of server start).
    kv_cache_dtype: str | None = None

    @property
    def retrieval_only(self) -> bool:
        # ``serve --embedding-model``/``--rerank-model`` without a primary model.
        return self.model_name is None and (
            self.embedding_engine is not None or self.rerank_engine is not None
        )

    @property
    def model_loaded(self) -> bool:
        if self.primary_model_lifecycle is not None:
            return bool(self.primary_model_lifecycle.model_loaded)
        return self.engine is not None or self.retrieval_only


# Singleton instance
_config = ServerConfig()


def get_config() -> ServerConfig:
    """Get the server config singleton."""
    return _config


def reset_config() -> ServerConfig:
    """Reset config to defaults (for testing)."""
    global _config
    _config = ServerConfig()
    return _config
