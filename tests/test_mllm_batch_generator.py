# SPDX-License-Identifier: Apache-2.0
"""Regression tests for MLLMBatchGenerator model-call kwargs.

Some mlx-vlm model classes (notably ``Gemma3ForConditionalGeneration``)
declare ``pixel_values`` as a *required* positional kwarg in ``__call__``,
even though the inner ``get_input_embeddings`` already handles ``None`` for
the text-only path. Omitting the kwarg raises ``TypeError`` for every
text-only request to those models, so ``_run_vision_encoding`` must always
pass it through — including when it's ``None``.
"""

import pytest

pytest.importorskip("mlx")
pytestmark = [
    pytest.mark.requires_mlx,
    pytest.mark.usefixtures("deterministic_apc_host_memory"),
]


import base64
import concurrent.futures
import io
import threading
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn

from rapid_mlx.mllm_batch_generator import (
    MLLMBatch,
    MLLMBatchGenerator,
    MLLMBatchRequest,
    _enforce_preprocessed_context_window,
    _model_supports_vision_feature_cache,
)
from rapid_mlx.request import ClientRequestError


def test_explicit_context_counts_expanded_media_tokens():
    from types import SimpleNamespace

    request = MLLMBatchRequest(
        uid=1, request_id="ctx-test", prompt="hi", max_tokens=100
    )
    request.input_ids = SimpleNamespace(size=120)
    _enforce_preprocessed_context_window([request], 160)
    assert request.max_tokens == 40

    request.input_ids = SimpleNamespace(size=160)
    with pytest.raises(ClientRequestError, match="context_length_exceeded"):
        _enforce_preprocessed_context_window([request], 160)


@pytest.mark.parametrize("prompt_tokens, budget", [(120, 40), (159, 1)])
def test_preprocessed_context_reserves_only_remaining_decode_tokens(
    prompt_tokens, budget
):
    from types import SimpleNamespace

    request = MLLMBatchRequest(uid=1, request_id="decode-budget", prompt="hi")
    request.input_ids = SimpleNamespace(size=prompt_tokens)
    request.max_tokens = 100
    _enforce_preprocessed_context_window([request], 160)
    assert request.max_tokens == budget
    request.max_tokens = 1
    _enforce_preprocessed_context_window([request], 160)
    assert request.max_tokens == 1


@pytest.mark.parametrize("configured_context", [None, 100, 200])
@pytest.mark.parametrize("prompt_tokens", [100, 120])
def test_process_prompts_checks_expanded_tokens_before_vision(
    monkeypatch, configured_context, prompt_tokens
):
    from types import SimpleNamespace

    from rapid_mlx.config import get_config

    generator = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    generator.model = SimpleNamespace(
        args=SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=100))
    )
    generator.processor = SimpleNamespace(tokenizer=object())
    generator._media_mrope_restore = lambda: None
    generator._preprocess_request = lambda req: setattr(
        req, "input_ids", SimpleNamespace(size=prompt_tokens)
    )
    request = MLLMBatchRequest(uid=1, request_id="media-overflow", prompt="hi")
    monkeypatch.setattr(get_config(), "context_length", configured_context)

    with pytest.raises(ClientRequestError, match="context_length_exceeded"):
        generator._process_prompts([request])


class _RecordingModel:
    """VLM model stub that captures kwargs from its ``__call__``."""

    def __init__(self):
        self.last_call_kwargs = None
        self.last_input_ids = None
        # Provide a language_model attribute so the generator's
        # is_vlm branch picks it up without warnings.
        self.language_model = object()

    def __call__(self, input_ids, cache=None, **kwargs):
        self.last_input_ids = input_ids
        self.last_call_kwargs = kwargs
        # Return a dummy logits tensor — generator only inspects shape via
        # ``hasattr(output, "logits")``; the value is irrelevant for this test.
        return mx.zeros((1, 1, 8))


def _make_generator(model: _RecordingModel) -> MLLMBatchGenerator:
    """Construct a generator without booting Metal / vision cache plumbing."""
    return MLLMBatchGenerator(
        model=model,
        processor=object(),
        mm_processor=None,
        enable_vision_cache=False,
    )


def _make_request(*, pixel_values, extra_kwargs=None) -> MLLMBatchRequest:
    return MLLMBatchRequest(
        uid=0,
        request_id="r0",
        prompt="hello",
        max_tokens=8,
        input_ids=mx.array([1, 2, 3], dtype=mx.int32),
        pixel_values=pixel_values,
        extra_kwargs=extra_kwargs or {},
    )


@pytest.mark.parametrize(
    "batch_request",
    [
        MLLMBatchRequest(uid=1, request_id="media", prompt=[1], images=["image.png"]),
        MLLMBatchRequest(uid=2, request_id="empty", prompt=[]),
        MLLMBatchRequest(uid=3, request_id="non-int", prompt=[1, "2"]),
    ],
)
def test_pretokenized_prompt_rejects_ambiguous_inputs(batch_request):
    generator = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    with pytest.raises(ClientRequestError):
        generator._preprocess_request(batch_request)


def test_run_vision_encoding_passes_pixel_values_none_for_text_only_request():
    """Text-only request still includes pixel_values=None in kwargs.

    Gemma3ForConditionalGeneration's ``__call__`` declares ``pixel_values``
    as a required kwarg, so we must always forward it — even when None.
    """
    model = _RecordingModel()
    gen = _make_generator(model)
    request = _make_request(pixel_values=None)

    gen._run_vision_encoding(request, cache=None)

    assert "pixel_values" in model.last_call_kwargs
    assert model.last_call_kwargs["pixel_values"] is None


def test_run_vision_encoding_forwards_pixel_values_when_set():
    """Multimodal request keeps forwarding the real pixel tensor."""
    model = _RecordingModel()
    gen = _make_generator(model)
    pixels = mx.zeros((1, 3, 4, 4))
    request = _make_request(pixel_values=pixels)

    gen._run_vision_encoding(request, cache=None)

    assert "pixel_values" in model.last_call_kwargs
    # Must be the same object we put in — generator should not silently copy
    # or downcast pixel_values before the forward pass.
    assert model.last_call_kwargs["pixel_values"] is pixels


def test_run_vision_encoding_preserves_extra_kwargs_alongside_pixel_values():
    """Extra processor kwargs (e.g. token_type_ids) survive alongside pixel_values."""
    model = _RecordingModel()
    gen = _make_generator(model)
    request = _make_request(
        pixel_values=None,
        extra_kwargs={"token_type_ids": mx.array([0, 0, 1])},
    )

    gen._run_vision_encoding(request, cache=None)

    assert "pixel_values" in model.last_call_kwargs
    assert model.last_call_kwargs["pixel_values"] is None
    assert "token_type_ids" in model.last_call_kwargs


# ---------------------------------------------------------------------------
# Chunked text-only prefill — issue #1187, Problem B
# ---------------------------------------------------------------------------
#
# A VLM served on the MLLM path prefills a text-only prompt (e.g. a "test"
# message expanded to ~20k tokens by a large Hermes tool schema) through the
# language model. Doing that in a single forward materializes activations for
# every position AND projects logits over every position
# (``[1, seqlen, vocab]``, vocab 262144) — ~20 GB transient on gemma-4-26b,
# enough to max out a 48 GB M4 Max. The fix prefills the prompt prefix in
# bounded chunks (``min(prefill_step_size, 2048)``), evaluating only the KV
# cache state per chunk (mlx prunes the unused lm_head projection), then runs
# a single last-token forward for the ``[1, 1, vocab]`` logits actually
# sampled. Measured end-to-end on gemma-4-26b: 35.2 GB → 18.4 GB peak, ~2x
# faster, identical sampled token. Images are excluded (pixel features must
# stay aligned with placeholder tokens in one vision-merge forward).


class _ChunkRecordingModel:
    """VLM stub recording every forward's (seqlen, kwargs). Returns
    full-sequence ``LanguageModelOutput``-shaped logits so the generator's
    ``hasattr(output, "logits")`` branch and last-token slice are exercised."""

    def __init__(self, vocab: int = 8):
        self.calls: list[tuple[int, dict]] = []
        self.vocab = vocab
        self.language_model = object()

    def __call__(self, input_ids, cache=None, **kwargs):
        seqlen = input_ids.shape[1]
        self.calls.append((seqlen, kwargs))
        for entry in cache or ():
            if hasattr(entry, "tokens_seen"):
                entry.tokens_seen += seqlen

        class _Out:
            pass

        out = _Out()
        out.logits = mx.zeros((1, seqlen, self.vocab))
        return out


class _FakeCache:
    """Minimal KV-cache stand-in exposing an evaluable ``.state`` and
    counting how many times the chunk barrier reads it."""

    def __init__(self):
        self.state_reads = 0
        self.tokens_seen = 0

    @property
    def state(self):
        self.state_reads += 1
        return mx.zeros((1,))


def _make_bare_generator(prefill_step_size: int, model) -> MLLMBatchGenerator:
    """Construct just enough of a generator for ``_run_vision_encoding``
    (reads ``self.model`` / ``self.prefill_step_size`` only)."""
    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.model = model
    gen.language_model = getattr(model, "language_model", model)
    gen.prefill_step_size = prefill_step_size
    return gen


def _make_ids_request(n_tokens: int, *, pixel_values=None, image_grid_thw=None):
    return MLLMBatchRequest(
        uid=0,
        request_id="r0",
        prompt="x",
        max_tokens=8,
        input_ids=mx.arange(n_tokens, dtype=mx.int32),
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        extra_kwargs={},
    )


def test_run_vision_encoding_chunks_text_only_prefill():
    """A long text-only prompt is prefilled in ``min(step, 2048)`` chunks
    plus a final single-token forward; nothing is projected over the whole
    prompt."""
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(prefill_step_size=22000, model=model)
    cache = [_FakeCache()]

    logits = gen._run_vision_encoding(_make_ids_request(5000), cache=cache)

    prefix_seqlens = [c[0] for c in model.calls[:-1]]
    last_seqlen, last_kwargs = model.calls[-1]
    # prefix = 4999 tokens, chunk = min(22000, 2048) = 2048 → 2048, 2048, 903
    assert prefix_seqlens == [2048, 2048, 903]
    # Every chunk is text-only (pixel_values explicitly None for the strict
    # Gemma signatures) — never the full prompt in one shot.
    assert all(c[1].get("pixel_values", "MISSING") is None for c in model.calls[:-1])
    # Final forward is a single token that carries no image.
    assert last_seqlen == 1
    assert last_kwargs.get("pixel_values", "MISSING") is None
    # Returned logits are the last position only, so callers never touch a
    # ``[1, seqlen, vocab]`` tensor.
    assert logits.shape == (1, 1, model.vocab)
    # The per-chunk barrier read the cache state at least once per chunk.
    assert cache[0].state_reads >= len(prefix_seqlens)


def test_run_vision_encoding_chunk_respects_smaller_prefill_step_size():
    """An operator who set a *smaller* ``--prefill-step-size`` (memory-tight
    box) gets chunks no larger than they asked for."""
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(prefill_step_size=512, model=model)
    cache = [_FakeCache()]

    gen._run_vision_encoding(_make_ids_request(1500), cache=cache)

    # prefix = 1499, chunk = min(512, 2048) = 512 → 512, 512, 475
    assert [c[0] for c in model.calls[:-1]] == [512, 512, 475]
    assert model.calls[-1][0] == 1


def test_run_vision_encoding_image_request_is_not_chunked():
    """Image requests keep the single vision-merge forward (pixel features
    must stay aligned with their placeholder tokens)."""
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(prefill_step_size=22000, model=model)
    pixels = mx.zeros((1, 3, 4, 4))
    cache = [_FakeCache()]

    gen._run_vision_encoding(_make_ids_request(5000, pixel_values=pixels), cache=cache)

    # Exactly one forward over the whole prompt, pixel_values passed through.
    assert len(model.calls) == 1
    assert model.calls[0][0] == 5000
    assert model.calls[0][1].get("pixel_values") is pixels


def test_run_vision_encoding_no_cache_keeps_single_forward_for_long_text():
    """Without a cache the split is impossible (no KV to carry prefix state),
    so even a long text-only prompt stays a single forward."""
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(prefill_step_size=2048, model=model)

    gen._run_vision_encoding(_make_ids_request(5000), cache=None)

    assert len(model.calls) == 1
    assert model.calls[0][0] == 5000


def test_run_vision_encoding_chunks_with_all_valid_attention_mask():
    """A processor-shaped text-only request — the realistic case where
    ``mlx_vlm.prepare_inputs`` returns a one-row, all-valid ``attention_mask``
    — still takes the chunked path. ``attention_mask`` is a *separate* request
    field (``_preprocess_request`` excludes it from ``extra_kwargs``), so it
    does NOT trip the ``no_extra_kwargs`` gate; it is simply dropped from the
    chunked forwards, which is lossless for an all-valid, single-request mask
    (mlx-lm's own text prefill likewise passes no mask and relies on the
    causal mask). Regression guard: without this, a reviewer might assume the
    mask disables the memory fix — it must not."""
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(prefill_step_size=22000, model=model)
    req = _make_ids_request(5000)
    # Processor supplies a one-row, all-valid mask (a separate field, not in
    # extra_kwargs). extra_kwargs stays empty, exactly as _preprocess_request
    # builds it for a text-only prompt.
    req.attention_mask = mx.ones((1, 5000), dtype=mx.int32)
    assert req.extra_kwargs == {}
    cache = [_FakeCache()]

    logits = gen._run_vision_encoding(req, cache=cache)

    # Still chunked (prompt > one chunk), NOT a single full-prompt forward.
    prefix_seqlens = [c[0] for c in model.calls[:-1]]
    assert prefix_seqlens == [2048, 2048, 903]
    assert model.calls[-1][0] == 1
    assert logits.shape == (1, 1, model.vocab)
    # The all-valid mask is dropped on the chunked path (no per-chunk mask).
    assert all("attention_mask" not in c[1] for c in model.calls)


def test_chunking_falls_back_to_single_forward_with_partial_attention_mask():
    """A NON-all-valid mask (e.g. left-padding, or a reused cache entry with a
    shorter valid span) must NOT be dropped — dropping it on the chunked path
    would silently change attention semantics and corrupt the logits. Such a
    request keeps the single forward, which passes the mask through intact."""
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(prefill_step_size=22000, model=model)
    req = _make_ids_request(5000)
    # First 3 positions masked out (0 = do-not-attend) → carries information.
    mask = mx.concatenate(
        [mx.zeros((1, 3), dtype=mx.int32), mx.ones((1, 4997), dtype=mx.int32)],
        axis=1,
    )
    req.attention_mask = mask
    cache = [_FakeCache()]

    gen._run_vision_encoding(req, cache=cache)

    # One forward over the whole prompt, the partial mask forwarded intact.
    # (``_run_vision_encoding`` nulls ``request.attention_mask`` afterwards, so
    # compare against the captured object, not the reset field.)
    assert len(model.calls) == 1
    assert model.calls[0][0] == 5000
    assert model.calls[0][1].get("attention_mask") is mask


def test_chunking_falls_back_to_single_forward_with_extra_kwargs():
    """If a processor ever emits sequence-aligned extra kwargs (e.g.
    ``token_type_ids``) for a text-only request, we must NOT chunk (we would
    silently drop or mis-slice them) — fall back to the single forward that
    forwards ``kwargs`` intact."""
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(prefill_step_size=22000, model=model)
    req = _make_ids_request(5000)
    req.extra_kwargs = {"token_type_ids": mx.zeros((1, 5000), dtype=mx.int32)}
    cache = [_FakeCache()]

    gen._run_vision_encoding(req, cache=cache)

    # One forward over the whole prompt, extra kwargs preserved.
    assert len(model.calls) == 1
    assert model.calls[0][0] == 5000
    assert "token_type_ids" in model.calls[0][1]


def test_run_vision_encoding_single_token_uses_single_forward():
    """A 1-token prompt has no prefix to chunk; it stays on the single
    forward (no empty-prefix forward is ever submitted)."""
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(prefill_step_size=2048, model=model)

    gen._run_vision_encoding(_make_ids_request(1), cache=[_FakeCache()])

    assert len(model.calls) == 1
    assert model.calls[0][0] == 1


def test_run_vision_encoding_short_text_prompt_uses_single_forward():
    """A prompt that fits inside one chunk keeps the *original* single
    forward — no second forward, no per-chunk ``mx.eval``/``mx.clear_cache``
    barrier on the hot path. Chunking only engages once the prompt is longer
    than one chunk, where the un-chunked activations + full-sequence logits
    would actually spike memory (#1187 B). This guards the latency of the
    common short-prompt case against the chunking added for long prompts."""
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(prefill_step_size=22000, model=model)
    cache = [_FakeCache()]

    # 100 tokens << chunk = min(22000, 2048) = 2048 → single forward.
    gen._run_vision_encoding(_make_ids_request(100), cache=cache)

    assert len(model.calls) == 1
    assert model.calls[0][0] == 100
    # No barrier ran, so the cache state was never force-evaluated.
    assert cache[0].state_reads == 0


# ---------------------------------------------------------------------------
# Numerical equivalence — chunked prefill must match the single forward.
#
# `_TinyCausalLM` is a real (tiny) causal transformer using mlx-lm's own
# `KVCache` / `RotatingKVCache` + causal-mask helper, so the chunked path
# actually computes and retains prefix K/V. We compare the last-position
# logits, the cache offset, the sampled token, AND a following decode step
# against a single-forward reference — including a `RotatingKVCache` whose
# window is smaller than the prompt, which forces sliding-window rotation
# across chunk boundaries (the case #1187's gemma-4 mix relies on).
# ---------------------------------------------------------------------------


class _TinyCausalLM:
    """Minimal real causal LM (embedding + N attention layers + tied-free
    output) driven by mlx-lm caches, for chunk-vs-single equivalence checks."""

    def __init__(
        self, vocab: int = 48, dim: int = 32, n_heads: int = 4, n_layers: int = 2
    ):
        mx.random.seed(0)
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim**-0.5
        self.n_layers = n_layers
        self.embed = nn.Embedding(vocab, dim)
        self.wq = [nn.Linear(dim, dim, bias=False) for _ in range(n_layers)]
        self.wk = [nn.Linear(dim, dim, bias=False) for _ in range(n_layers)]
        self.wv = [nn.Linear(dim, dim, bias=False) for _ in range(n_layers)]
        self.wo = [nn.Linear(dim, dim, bias=False) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(dim)
        self.out = nn.Linear(dim, vocab, bias=False)
        self.language_model = self
        for m in [
            self.embed,
            self.norm,
            self.out,
            *self.wq,
            *self.wk,
            *self.wv,
            *self.wo,
        ]:
            mx.eval(m.parameters())

    def __call__(self, input_ids, cache=None, **kwargs):
        from mlx_lm.models.base import create_attention_mask

        B, L = input_ids.shape
        h = self.embed(input_ids)
        mask = create_attention_mask(h, cache[0] if cache else None)
        for i in range(self.n_layers):
            c = cache[i] if cache is not None else None
            q = (
                self.wq[i](h)
                .reshape(B, L, self.n_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            k = (
                self.wk[i](h)
                .reshape(B, L, self.n_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            v = (
                self.wv[i](h)
                .reshape(B, L, self.n_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            if c is not None:
                k, v = c.update_and_fetch(k, v)
            o = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=mask
            )
            o = o.transpose(0, 2, 1, 3).reshape(B, L, -1)
            h = h + self.wo[i](o)

        class _Out:
            pass

        out = _Out()
        out.logits = self.out(self.norm(h))
        return out


def _make_caches(kind: str, n_layers: int):
    from mlx_lm.models.cache import KVCache, RotatingKVCache

    if kind == "kv":
        return [KVCache() for _ in range(n_layers)]
    max_size = int(kind.split(":")[1])
    return [RotatingKVCache(max_size=max_size) for _ in range(n_layers)]


@pytest.mark.parametrize(
    "kind",
    [
        "kv",  # plain growing cache
        "rot:64",  # rotating window larger than prompt → no rotation
        "rot:16",  # rotating window < prompt → forces sliding-window rotation
    ],
)
def test_chunked_prefill_matches_single_forward_numerically(kind):
    """Chunked prefill (via the real `_run_vision_encoding`) produces the same
    last-token logits, cache offset, sampled token, and next-decode logits as
    a single forward — for plain and rotating KV caches (#1187 B)."""
    n_layers = 2
    model = _TinyCausalLM(n_layers=n_layers)
    # Small chunk to force multiple prefix chunks (prefix=39 → 8,8,8,8,7).
    gen = _make_bare_generator(prefill_step_size=8, model=model)
    n = 40  # < vocab (48) so every token id is valid
    # Same ids the chunked request uses (``_make_ids_request`` → ``arange(n)``),
    # so both paths run on identical input.
    ids = mx.arange(n, dtype=mx.int32)

    # Single-forward reference. Materialize the logits BEFORE the decode step
    # below mutates the cache in place (rotating caches write K/V in place, so
    # a still-lazy logits graph would otherwise read post-decode state).
    single_cache = _make_caches(kind, n_layers)
    single_last = model(ids[None, :], cache=single_cache).logits[:, -1, :]
    mx.eval(single_last)

    # Chunked prefill through the production method.
    chunked_cache = _make_caches(kind, n_layers)
    chunked_last = gen._run_vision_encoding(_make_ids_request(n), cache=chunked_cache)[
        :, -1, :
    ]
    mx.eval(chunked_last)

    def _offset(c):
        o = c.offset
        return o.item() if hasattr(o, "item") else o

    # Cache filled to the same absolute length by both paths (captured BEFORE
    # the decode step below advances it).
    assert _offset(single_cache[0]) == _offset(chunked_cache[0]) == n

    # One decode step on top of each post-prefill cache.
    next_tok = mx.argmax(single_last, axis=-1).reshape(1, 1)
    dec_single = model(next_tok, cache=single_cache).logits[:, -1, :]
    dec_chunked = model(next_tok, cache=chunked_cache).logits[:, -1, :]
    mx.eval(dec_single, dec_chunked)

    # Last-token logits agree within fp32 attention-reduction noise.
    assert mx.allclose(single_last, chunked_last, atol=1e-4, rtol=1e-4)
    # Sampled token is identical.
    assert mx.argmax(single_last, -1).item() == mx.argmax(chunked_last, -1).item()
    # And decoding continues identically from the chunk-built cache.
    assert mx.allclose(dec_single, dec_chunked, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Memory — the chunked path must not materialize `[1, seqlen, vocab]` logits,
# while still genuinely computing (and retaining) the prefix K/V.
# ---------------------------------------------------------------------------


class _KVWritingProjModel:
    """Big-vocab stub that (a) writes input-dependent K/V into a real cache so
    `mx.eval(cache.state)` forces the prefix computation, and (b) projects
    `[1, seqlen, vocab]` logits so peak memory reflects whether the caller
    projected the whole prompt or just the last token."""

    def __init__(self, hidden: int, vocab: int, n_heads: int = 4):
        self.embed = nn.QuantizedEmbedding(vocab, hidden, group_size=64, bits=4)
        self.wkv = nn.Linear(hidden, hidden, bias=False)
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.vocab = vocab
        self.language_model = self
        mx.eval(self.embed.parameters(), self.wkv.parameters())

    def __call__(self, input_ids, cache=None, **kwargs):
        B, L = input_ids.shape
        h = self.embed(input_ids)  # input-dependent hidden
        if cache is not None:
            kv = (
                self.wkv(h)
                .reshape(B, L, self.n_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            for c in cache:
                c.update_and_fetch(kv, kv)  # store input-dependent K/V

        class _Out:
            pass

        out = _Out()
        out.logits = self.embed.as_linear(h)  # [1, seqlen, vocab]
        return out


def test_chunked_prefill_avoids_full_sequence_logits_materialization():
    """The chunked path must not materialize a `[1, seqlen, vocab]` logits
    tensor, while still computing the prefix K/V (a real `KVCache` whose
    `.state` `mx.eval` forces). Peak is compared against the single-forward
    (no-cache) path on the SAME method (#1187 B)."""
    from mlx_lm.models.cache import KVCache

    hidden, vocab, n = 128, 32768, 4096
    model = _KVWritingProjModel(hidden, vocab)
    gen = _make_bare_generator(prefill_step_size=2048, model=model)

    # Chunked (real KVCache) FIRST → prefix K/V computed per chunk, prefix
    # logits pruned, only `[1, 1, vocab]` evaled. Measured first so no residual
    # from the single path pollutes it.
    cache = [KVCache()]
    mx.clear_cache()
    mx.reset_peak_memory()
    l_chunked = gen._run_vision_encoding(_make_ids_request(n), cache=cache)
    chunked_shape = l_chunked.shape
    mx.eval(l_chunked[:, -1, :])
    # The prefix K/V really was materialized (offset advanced to n-1 over the
    # prefix chunks + 1 for the last-token forward = n).
    off = cache[0].offset
    assert (off.item() if hasattr(off, "item") else off) == n
    peak_chunked = mx.get_peak_memory()
    del l_chunked
    mx.clear_cache()

    # Single forward (cache=None) → full `[1, n, vocab]` logits materialized
    # because slicing `[:, -1, :]` does not prune the lm_head matmul.
    mx.reset_peak_memory()
    l_single = gen._run_vision_encoding(_make_ids_request(n), cache=None)
    single_shape = l_single.shape
    mx.eval(l_single[:, -1, :])
    peak_single = mx.get_peak_memory()

    assert single_shape == (1, n, vocab)
    assert chunked_shape == (1, 1, vocab)
    # The single path's transient is dominated by the `[1, n, vocab]` fp32
    # matmul output (~0.5 GB here); the chunked path never allocates it.
    full_logits_bytes = n * vocab * 4
    assert peak_single - peak_chunked > full_logits_bytes * 0.4, (
        f"chunked peak {peak_chunked} not meaningfully below single "
        f"{peak_single} (expected ≥{full_logits_bytes * 0.4:.0f} B lower)"
    )


# ---------------------------------------------------------------------------
# Shutdown — mx.synchronize must not propagate cross-thread errors
# ---------------------------------------------------------------------------


def test_close_swallows_synchronize_thread_error(monkeypatch):
    """`close()` must not propagate RuntimeError from mx.synchronize.

    mlx-lm 0.31.3+ streams are thread-local. When the engine is torn down
    from a thread that isn't the one that owns the generator's stream,
    mx.synchronize raises `There is no Stream(gpu, N) in current thread`.
    Pre-fix this propagated out of the lifespan shutdown and produced a
    scary traceback (Persona E v0.6.51 onboarding finding). The sync is
    best-effort on shutdown; the wired-limit reset is what matters.
    """
    import mlx.core as mx

    # Construct a generator and force the wired-limit branch to execute.
    gen = _make_generator(_RecordingModel())
    gen._old_wired_limit = 1234  # any sentinel triggers the close path

    sync_calls: list[object] = []
    set_limit_calls: list[int] = []

    def _raising_sync(stream):
        sync_calls.append(stream)
        raise RuntimeError("There is no Stream(gpu, 2) in current thread")

    def _record_set_limit(value):
        set_limit_calls.append(value)
        return value

    monkeypatch.setattr(mx, "synchronize", _raising_sync)
    monkeypatch.setattr(mx, "set_wired_limit", _record_set_limit)

    # Must not raise.
    gen.close()

    # Best-effort sync attempted exactly once.
    assert len(sync_calls) == 1
    # Wired limit was still reset to the original value — the important
    # cleanup is not skipped just because the cross-thread sync failed.
    assert set_limit_calls == [1234]
    # State is cleared so __del__ is a no-op afterward.
    assert gen._old_wired_limit is None


def test_close_propagates_non_runtime_errors_from_set_wired_limit(monkeypatch):
    """Errors from set_wired_limit are unrelated to the thread bug — keep
    propagating them so a real OS-level failure isn't silently swallowed.
    """
    import mlx.core as mx

    gen = _make_generator(_RecordingModel())
    gen._old_wired_limit = 999

    monkeypatch.setattr(mx, "synchronize", lambda _s: None)

    def _boom(value):
        raise OSError("metal API call failed")

    monkeypatch.setattr(mx, "set_wired_limit", _boom)

    with pytest.raises(OSError, match="metal API call failed"):
        gen.close()


# ---------------------------------------------------------------------------
# Batched-sampler fast path
# ---------------------------------------------------------------------------
#
# When every request in the batch shares (temperature, top_p), _step calls
# a single batched sampler on [B, vocab] instead of looping B times over
# per-row slices. The mlx-lm sampler chain vectorizes along axis=-1, so one
# call produces [B] tokens via one MLX kernel chain. Profiling on Gemma 3
# 12B 4bit (M3 Ultra) at B=8 showed step time drops from 73ms to 52ms,
# concurrent HTTP throughput from 95 to 119 tok/s (+26%). Heterogeneous
# sampling params fall back to the legacy per-row loop and keep the
# pre-existing per-request _cached_sampler attribute.


def _make_step_stub_generator():
    """Minimal MLLMBatchGenerator that returns a deterministic 1x1xV logit."""
    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen._shared_batch_sampler = None

    def _language_model(input_tokens, cache=None):
        B = input_tokens.shape[0]
        # Tiny vocab (4) so logit math is cheap; row r prefers token r%4.
        return mx.zeros((B, 1, 4))

    gen.language_model = _language_model
    gen.sampler = lambda x: mx.zeros((x.shape[0],), dtype=mx.uint32)
    return gen


def _make_sampling_request(uid: int, temperature: float, top_p: float):
    return MLLMBatchRequest(
        uid=uid,
        request_id=f"r{uid}",
        prompt="hi",
        max_tokens=8,
        temperature=temperature,
        top_p=top_p,
    )


def test_step_homogeneous_requests_call_shared_sampler_once(monkeypatch):
    """All requests share (temp, top_p) → one batched sampler call on [B, vocab]."""
    make_sampler_calls = []
    shared_sampler_invocations = []

    def shared_sampler(logprobs):
        shared_sampler_invocations.append(logprobs.shape)
        return mx.zeros((logprobs.shape[0],), dtype=mx.uint32)

    def fake_make_sampler(**kwargs):
        make_sampler_calls.append(kwargs)
        return shared_sampler

    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler", fake_make_sampler
    )

    gen = _make_step_stub_generator()
    requests = [
        _make_sampling_request(0, 0.7, 0.95),
        _make_sampling_request(1, 0.7, 0.95),
        _make_sampling_request(2, 0.7, 0.95),
        _make_sampling_request(3, 0.7, 0.95),
    ]

    input_tokens = mx.array([[1], [2], [3], [4]], dtype=mx.uint32)
    sampled, _ = MLLMBatchGenerator._step(
        gen, input_tokens, cache=[], requests=requests
    )

    # Exactly one make_sampler + one sampler invocation on the full batch.
    assert len(make_sampler_calls) == 1
    assert make_sampler_calls[0] == {"temp": 0.7, "top_p": 0.95}
    assert len(shared_sampler_invocations) == 1
    assert shared_sampler_invocations[0] == (4, 4)
    assert sampled.shape == (4,)


def test_step_homogeneous_requests_forward_min_p_and_top_k(monkeypatch):
    calls = []

    def fake_make_sampler(**kwargs):
        calls.append(kwargs)
        return lambda x: mx.zeros((x.shape[0],), dtype=mx.uint32)

    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler", fake_make_sampler
    )
    gen = _make_step_stub_generator()
    requests = [
        MLLMBatchRequest(
            uid=i,
            request_id=f"r{i}",
            prompt="hi",
            temperature=0.5,
            top_p=0.8,
            min_p=0.1,
            top_k=3,
        )
        for i in range(2)
    ]

    MLLMBatchGenerator._step(
        gen, mx.array([[1], [2]], dtype=mx.uint32), cache=[], requests=requests
    )

    assert calls == [{"temp": 0.5, "top_p": 0.8, "min_p": 0.1, "top_k": 3}]


def test_next_applies_ignore_eos_per_request() -> None:
    from types import SimpleNamespace

    normal = MLLMBatchRequest(uid=1, request_id="normal", prompt="hi", max_tokens=8)
    benchmark = MLLMBatchRequest(
        uid=2, request_id="benchmark", prompt=[1], max_tokens=1, ignore_eos=True
    )
    batch = MLLMBatch(
        uids=[1, 2],
        request_ids=["normal", "benchmark"],
        y=mx.array([7, 7]),
        logprobs=[mx.zeros((8,)), mx.zeros((8,))],
        max_tokens=[8, 1],
        num_tokens=[0, 0],
        cache=[],
        requests=[normal, benchmark],
    )
    generator = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    generator.active_batch = batch
    generator.stop_tokens = {7}
    generator.unprocessed_requests = []
    generator.completion_batch_size = 2
    generator._stats = SimpleNamespace(
        prompt_time=0.0, generation_time=0.0, generation_tokens=0
    )
    generator._step = lambda *_args, **_kwargs: (
        mx.array([8, 8]),
        [mx.zeros((8,)), mx.zeros((8,))],
    )

    responses = generator._next()

    assert [response.finish_reason for response in responses] == ["stop", "length"]
    assert [response.token_is_stop_token for response in responses] == [True, False]


def test_step_request_processor_sees_compute_ahead_token(monkeypatch):
    """Constraints see the token already fed into the decode step.

    ``request.output_tokens`` trails ``input_tokens`` by one token in the
    MLLM compute-ahead pipeline.  Omitting that current token desynchronizes an
    incremental grammar after its first generated token and makes it fail open.
    """
    histories = []

    def constraint(token_ids, logits):
        histories.append(list(token_ids))
        constrained = mx.full(logits.shape, -float("inf"), dtype=logits.dtype)
        constrained[..., 2] = 0
        return constrained

    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler",
        lambda **_kwargs: lambda logprobs: mx.argmax(logprobs, axis=-1),
    )
    gen = _make_step_stub_generator()
    request = _make_sampling_request(0, 0.0, 1.0)
    request.logits_processors = [constraint]

    sampled, _ = MLLMBatchGenerator._step(
        gen,
        mx.array([[3]], dtype=mx.uint32),
        cache=[],
        requests=[request],
    )
    history_id = id(request.logits_processor_tokens)
    MLLMBatchGenerator._step(
        gen,
        mx.array([[4]], dtype=mx.uint32),
        cache=[],
        requests=[request],
    )

    assert histories == [[3], [3, 4]]
    assert request.logits_processor_tokens == [3, 4]
    assert id(request.logits_processor_tokens) == history_id
    assert int(sampled.item()) == 2


def test_prefill_first_token_uses_request_logits_processor(monkeypatch):
    """A request constraint owns token zero, not only steady-state decode."""
    from mlx_lm.models import cache as cache_module

    class _Cache:
        def merge(self, _caches):
            return self

    monkeypatch.setattr(cache_module, "make_prompt_cache", lambda _model: [_Cache()])
    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.first_incompatible_mllm_cache_type",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler",
        lambda **_kwargs: lambda logprobs: mx.argmax(logprobs, axis=-1),
    )

    model = _RecordingModel()
    gen = _make_generator(model)
    gen._preprocess_request = lambda _request: None
    gen._run_vision_encoding = lambda _request, cache: mx.zeros((1, 1, 4))
    request = _make_request(pixel_values=None)

    def _force_token_two(_token_ids, logits):
        constrained = mx.full(logits.shape, -float("inf"), dtype=logits.dtype)
        constrained[..., 2] = 0
        return constrained

    request.logits_processors = [_force_token_two]

    batch = gen._process_prompts([request])

    assert int(batch.y.item()) == 2


def test_step_caches_shared_sampler_across_calls(monkeypatch):
    """Repeated steps with the same (temp, top_p) reuse the cached sampler."""
    make_sampler_calls = []

    def fake_make_sampler(**kwargs):
        make_sampler_calls.append(kwargs)
        return lambda x: mx.zeros((x.shape[0],), dtype=mx.uint32)

    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler", fake_make_sampler
    )

    gen = _make_step_stub_generator()
    requests = [
        _make_sampling_request(0, 0.7, 0.95),
        _make_sampling_request(1, 0.7, 0.95),
    ]

    for _ in range(5):
        MLLMBatchGenerator._step(
            gen,
            mx.array([[1], [2]], dtype=mx.uint32),
            cache=[],
            requests=requests,
        )

    # Cache key is stable, so make_sampler is invoked exactly once across
    # five decode steps — this is the per-token amortization we shipped for.
    assert len(make_sampler_calls) == 1


def test_step_param_change_invalidates_cached_sampler(monkeypatch):
    """When (temp, top_p) flips, _shared_batch_sampler is rebuilt."""
    make_sampler_calls = []

    def fake_make_sampler(**kwargs):
        make_sampler_calls.append(kwargs)
        return lambda x: mx.zeros((x.shape[0],), dtype=mx.uint32)

    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler", fake_make_sampler
    )

    gen = _make_step_stub_generator()

    MLLMBatchGenerator._step(
        gen,
        mx.array([[1], [2]], dtype=mx.uint32),
        cache=[],
        requests=[
            _make_sampling_request(0, 0.7, 0.95),
            _make_sampling_request(1, 0.7, 0.95),
        ],
    )
    MLLMBatchGenerator._step(
        gen,
        mx.array([[1], [2]], dtype=mx.uint32),
        cache=[],
        requests=[
            _make_sampling_request(0, 0.3, 0.95),
            _make_sampling_request(1, 0.3, 0.95),
        ],
    )

    assert make_sampler_calls == [
        {"temp": 0.7, "top_p": 0.95},
        {"temp": 0.3, "top_p": 0.95},
    ]


def test_step_heterogeneous_requests_use_per_row_loop(monkeypatch):
    """Mixed (temp, top_p) falls back to the per-row loop; each request's
    sampler is built once and cached on the request via _cached_sampler."""
    make_sampler_calls = []

    def fake_make_sampler(**kwargs):
        make_sampler_calls.append(kwargs)
        return lambda x: mx.zeros((x.shape[0],), dtype=mx.uint32)

    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler", fake_make_sampler
    )

    gen = _make_step_stub_generator()
    req_a = _make_sampling_request(0, 0.7, 0.95)
    req_b = _make_sampling_request(1, 0.3, 0.80)

    MLLMBatchGenerator._step(
        gen,
        mx.array([[1], [2]], dtype=mx.uint32),
        cache=[],
        requests=[req_a, req_b],
    )
    # Two distinct samplers, one per request.
    assert make_sampler_calls == [
        {"temp": 0.7, "top_p": 0.95},
        {"temp": 0.3, "top_p": 0.80},
    ]
    # Both got their per-request cache populated for future reuse.
    assert req_a._cached_sampler[0] == (0.7, 0.95, 0.0, 0, None, 4)
    assert req_b._cached_sampler[0] == (0.3, 0.80, 0.0, 0, None, 4)
    # Shared batch sampler must NOT have been populated for the mixed batch
    # (homogeneous fast path is the only writer).
    assert gen._shared_batch_sampler is None


def test_step_b1_homogeneous_still_uses_shared_sampler(monkeypatch):
    """B=1 still routes through the homogeneous fast path. Trivially equal
    to the legacy loop semantically, but proves the perf claim's B=1
    "unchanged" baseline isn't actually a sneaky regression."""
    make_sampler_calls = []

    def fake_make_sampler(**kwargs):
        make_sampler_calls.append(kwargs)
        return lambda x: mx.zeros((x.shape[0],), dtype=mx.uint32)

    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler", fake_make_sampler
    )

    gen = _make_step_stub_generator()
    MLLMBatchGenerator._step(
        gen,
        mx.array([[1]], dtype=mx.uint32),
        cache=[],
        requests=[_make_sampling_request(0, 0.7, 0.95)],
    )

    assert len(make_sampler_calls) == 1
    assert gen._shared_batch_sampler is not None
    assert gen._shared_batch_sampler[0] == (0.7, 0.95, 0.0, 0, 4)


def test_step_batch_uses_dataclass_defaults(monkeypatch):
    """A batch of requests using only the MLLMBatchRequest dataclass
    defaults (temperature=0.7, top_p=0.9) — the canonical concurrent
    benchmark shape — must hit the fast path."""
    make_sampler_calls = []

    def fake_make_sampler(**kwargs):
        make_sampler_calls.append(kwargs)
        return lambda x: mx.zeros((x.shape[0],), dtype=mx.uint32)

    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler", fake_make_sampler
    )

    gen = _make_step_stub_generator()
    # Build via positional defaults only — never overriding temp/top_p.
    requests = [
        MLLMBatchRequest(uid=i, request_id=f"d{i}", prompt="hi") for i in range(4)
    ]

    MLLMBatchGenerator._step(
        gen,
        mx.array([[1], [2], [3], [4]], dtype=mx.uint32),
        cache=[],
        requests=requests,
    )

    assert len(make_sampler_calls) == 1
    assert make_sampler_calls[0] == {"temp": 0.7, "top_p": 0.9}


def test_step_heterogeneous_then_homogeneous_populates_shared(monkeypatch):
    """A mixed batch leaves ``_shared_batch_sampler`` at None; the next
    homogeneous batch must then populate it. Guards against a regression
    where the het path could leak state that suppressed the fast path."""
    make_sampler_calls = []

    def fake_make_sampler(**kwargs):
        make_sampler_calls.append(kwargs)
        return lambda x: mx.zeros((x.shape[0],), dtype=mx.uint32)

    monkeypatch.setattr(
        "rapid_mlx.mllm_batch_generator.make_sampler", fake_make_sampler
    )

    gen = _make_step_stub_generator()

    # First batch: mixed params → legacy loop, shared cache untouched.
    MLLMBatchGenerator._step(
        gen,
        mx.array([[1], [2]], dtype=mx.uint32),
        cache=[],
        requests=[
            _make_sampling_request(0, 0.7, 0.95),
            _make_sampling_request(1, 0.3, 0.80),
        ],
    )
    assert gen._shared_batch_sampler is None
    assert len(make_sampler_calls) == 2

    # Second batch: homogeneous → fast path fires + populates cache.
    MLLMBatchGenerator._step(
        gen,
        mx.array([[3], [4]], dtype=mx.uint32),
        cache=[],
        requests=[
            _make_sampling_request(2, 0.5, 0.85),
            _make_sampling_request(3, 0.5, 0.85),
        ],
    )
    assert gen._shared_batch_sampler is not None
    assert gen._shared_batch_sampler[0] == (0.5, 0.85, 0.0, 0, 4)
    # 3 total: 2 from the het batch + 1 fresh for the new homogeneous key.
    assert len(make_sampler_calls) == 3


# ---------------------------------------------------------------------------
# Per-batch cap regression — issue #682
# ---------------------------------------------------------------------------
#
# A high-resolution image (e.g. a 1920×1080 desktop screenshot) decodes to
# ~2200 vision tokens with Qwen3-VL's preprocessor. The original
# ``MLLMSchedulerConfig.prefill_step_size=1024`` default + the
# ``BatchedEngine._start_mllm`` fallback of 2048 (from SchedulerConfig)
# were both too low for typical VLM workloads. With ``prefill_step_size=
# 2048`` a single-request 2292-token batch failed the cap and the
# MLLMScheduler swallowed the ValueError as a soft truncation — the
# route returned 200 OK with empty content + finish_reason=length and
# Desktop rendered the misleading "Reached max_tokens before any output"
# error.
#
# The fix bumps the MLLM-side prefill_step_size to 8192 in two places:
#   - ``MLLMSchedulerConfig.prefill_step_size`` default (for direct
#     scheduler construction, e.g. programmatic use).
#   - ``BatchedEngine._start_mllm`` reads the SchedulerConfig value and
#     applies ``_resolve_mllm_prefill_step_size`` (a bump-policy, NOT a
#     floor) so a server started with the text-LLM default
#     (--prefill-step-size 2048) gets the VLM-tuned 8192. Explicit
#     operator-set values are honored as-is — including smaller ones
#     for memory-constrained deployments (codex r2 MAJOR contract).
#
# The cap arithmetic itself is unchanged — it still bounds aggregate
# merge-time memory; the bump-policy only raises the per-request budget
# for image-heavy prompts on the default code path.


def _make_cap_request(uid: int, token_count: int) -> MLLMBatchRequest:
    """Build a request whose ``input_ids.size`` is ``token_count``."""
    return MLLMBatchRequest(
        uid=uid,
        request_id=f"r{uid}",
        prompt="x",
        max_tokens=8,
        input_ids=mx.zeros((token_count,), dtype=mx.int32),
    )


def _gen_with_prefill_cap(
    prefill_step_size: int, *, vision_prefill_token_budget: int | None = None
) -> MLLMBatchGenerator:
    """Generator with a tunable cap, no real model/processor needed.

    ``_process_prompts`` only reads ``self.prefill_step_size`` /
    ``self._stats`` / ``self.vision_cache`` before raising the cap error,
    so a bare construction is enough to exercise the check.
    """
    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.prefill_step_size = prefill_step_size
    gen.vision_prefill_token_budget = (
        prefill_step_size
        if vision_prefill_token_budget is None
        else vision_prefill_token_budget
    )
    gen.vision_cache = None
    gen.model = object()
    gen.language_model = object()
    gen.processor = object()
    gen.mm_processor = None

    class _Stats:
        prompt_tokens = 0
        prompt_time = 0.0
        num_images_processed = 0
        vision_encoding_time = 0.0

    gen._stats = _Stats()
    return gen


def test_mllm_scheduler_config_default_vision_budget_covers_screenshot():
    """The independent vision budget must cover a typical screenshot.

    Pre-fix the default was 1024 — even an 800×600 image would have
    failed the cap on a direct ``MLLMSchedulerConfig()`` construction.
    Post-fix the default is 8192, comfortably above the ~2200-token
    Qwen3-VL output for 1920×1080.
    """
    from rapid_mlx.mllm_scheduler import MLLMSchedulerConfig

    cfg = MLLMSchedulerConfig()
    # 1920×1080 Qwen3-VL: ~2200 vision tokens + chat-template + text.
    # Default must be high enough that a single such request never
    # trips the cap on its own size (#682).
    assert cfg.vision_prefill_token_budget >= 8192, (
        "MLLMSchedulerConfig.vision_prefill_token_budget default "
        f"({cfg.vision_prefill_token_budget}) "
        f"must be at least 8192 to cover 1920×1080 screenshots without "
        f"tripping the per-batch cap (#682)."
    )


def test_vision_admission_budget_is_independent_from_prefill_chunk():
    """A profile-tuned 512 chunk must still admit a normal screenshot."""
    from rapid_mlx.mllm_batch_generator import _prefill_cap_violation
    from rapid_mlx.mllm_scheduler import MLLMSchedulerConfig

    cfg = MLLMSchedulerConfig(
        prefill_step_size=512,
        vision_prefill_token_budget=8192,
    )
    req = _make_vision_cap_request(uid=0, token_count=2292)

    assert cfg.prefill_step_size == 512
    assert _prefill_cap_violation([req], cfg.vision_prefill_token_budget) is None
    assert _prefill_cap_violation([req], cfg.prefill_step_size) is not None


def test_vision_budget_keeps_safe_floor_and_larger_operator_value():
    from rapid_mlx.engine.batched import _resolve_mllm_vision_prefill_token_budget

    assert (
        _resolve_mllm_vision_prefill_token_budget(
            512, configured=None, mllm_default=8192
        )
        == 8192
    )
    assert (
        _resolve_mllm_vision_prefill_token_budget(
            16384, configured=None, mllm_default=8192
        )
        == 16384
    )
    assert (
        _resolve_mllm_vision_prefill_token_budget(
            512, configured=256, mllm_default=8192
        )
        == 256
    )


def test_resolve_mllm_prefill_step_size_bumps_text_default_to_mllm_default():
    """Pin the MLLM ``prefill_step_size`` bump-policy (#682).

    The CLI ships ``--prefill-step-size 2048`` (text-LLM tuned). Without
    the bump, every Desktop sidecar serving a VLM would inherit 2048
    and trip the per-batch cap on a 1920×1080 screenshot.

    Codex r2 MAJOR: an earlier draft used ``max(value, 8192)`` which
    silently overrode memory-constrained operators who explicitly set
    a smaller value. The fix bumps only when the value matches the
    SchedulerConfig dataclass default — any explicit value is honored.

    Codex r3 NIT: the bump-policy is extracted as
    ``_resolve_mllm_prefill_step_size`` so this test exercises the
    production helper directly (not a copied mirror expression) and
    is robust to refactors of ``_start_mllm``.
    """
    from types import SimpleNamespace

    from rapid_mlx.engine.batched import _resolve_mllm_prefill_step_size
    from rapid_mlx.mllm_scheduler import MLLMSchedulerConfig
    from rapid_mlx.scheduler import SchedulerConfig

    text_default = SchedulerConfig.__dataclass_fields__["prefill_step_size"].default
    mllm_default = MLLMSchedulerConfig.__dataclass_fields__["prefill_step_size"].default

    # The MLLM default must exceed the text default — otherwise the
    # bump is a no-op — and must cover a typical 1920×1080 screenshot.
    assert mllm_default > text_default, (
        f"MLLM default ({mllm_default}) must exceed text default "
        f"({text_default}); otherwise the #682 bump is inert."
    )
    assert mllm_default >= 8192, (
        f"MLLM default ({mllm_default}) must cover 1920×1080 Qwen3-VL "
        f"(~2200 tokens) with headroom for multi-image messages (#682)."
    )

    def _resolved(user_value):
        return _resolve_mllm_prefill_step_size(
            user_value,
            text_default=text_default,
            mllm_default=mllm_default,
        )

    # Default → bumped (the Desktop sidecar case).
    assert _resolved(text_default) == mllm_default, (
        f"text-LLM default ({text_default}) must bump to MLLM default "
        f"({mllm_default}) — this is the #682 fix for Desktop sidecars."
    )

    # Explicit smaller value → honored. This is the codex r2 MAJOR
    # contract: the engine must NOT silently override a user's
    # explicit smaller choice.
    for explicit_smaller in [256, 512, 1024, 1500]:
        assert _resolved(explicit_smaller) == explicit_smaller, (
            f"explicit prefill_step_size={explicit_smaller} must be "
            f"honored as-is (codex r2 MAJOR); got {_resolved(explicit_smaller)}"
        )

    # Explicit larger value → honored (high-end deployment).
    for explicit_larger in [4096, 8192, 16384, 65536]:
        assert _resolved(explicit_larger) == explicit_larger, (
            f"explicit prefill_step_size={explicit_larger} must be "
            f"honored as-is; got {_resolved(explicit_larger)}"
        )

    # ``None`` covers BOTH the "no scheduler_config" path AND the
    # "config object without the attribute" path — the latter via
    # ``getattr(cfg, "prefill_step_size", None)`` in ``_start_mllm``
    # returning ``None`` when the attribute is missing (codex r3 NIT).
    assert _resolved(None) == mllm_default, (
        "missing attribute / no scheduler_config must default to MLLM-tuned"
    )

    # And the getattr path: an object that genuinely lacks the attribute
    # also resolves to the MLLM default. Pins the "config attribute
    # absent" contract that codex r3 NIT called out as untested.
    cfg_without_attr = SimpleNamespace()  # no prefill_step_size attribute
    resolved_missing = _resolve_mllm_prefill_step_size(
        getattr(cfg_without_attr, "prefill_step_size", None),
        text_default=text_default,
        mllm_default=mllm_default,
    )
    assert resolved_missing == mllm_default

    # Explicit value EXACTLY equal to text_default is treated as
    # "took the default" — documented trade-off, #682 outweighs the
    # rare operator who explicitly wants 2048 on VLM. Pinned here so
    # a future refactor that flips the equality direction is caught.
    assert _resolved(text_default) == mllm_default


def test_per_batch_cap_fires_on_oversized_batch_with_actionable_message(
    monkeypatch,
):
    """The cap is still a real guard — it MUST fire when prompts truly
    exceed the budget, with an actionable error message.

    Codex r1 BLOCKING: an earlier draft made the cap tautological by
    deriving ``per_request_cap`` from the batch's own max. That removed
    the memory guard entirely. This test pins the cap as a real check
    and pins the error message wording so the MLLMScheduler client-error
    classifier and the routes/chat.py 400-mapping continue to match.
    """
    # Tiny cap to force the check to fire with a small request size.
    gen = _gen_with_prefill_cap(prefill_step_size=100)
    monkeypatch.setattr(gen, "_preprocess_request", lambda req: None)

    # 500-token VISION request, cap = 100 × 1 = 100 ⇒ 500 > 100 ⇒ raises.
    # (Text-only requests are exempt from the cap since #1848, so the cap
    #  guard is pinned against a vision-bearing request.)
    request = _make_vision_cap_request(uid=0, token_count=500)

    with pytest.raises(ValueError) as excinfo:
        MLLMBatchGenerator._process_prompts(gen, [request])

    msg = str(excinfo.value)
    # Must keep this exact substring — MLLMScheduler's client-error
    # classifier matches on it (#682). If the phrase drifts the
    # soft-truncation regression comes back.
    assert "exceeds the per-batch cap" in msg, (
        f"cap error must keep the marker substring; got: {msg}"
    )
    # Recommend image downscaling and the vision budget, not the unsafe
    # prefill-step-size advice.
    assert "downscale the image" in msg, (
        f"cap error must suggest image downscale; got: {msg}"
    )
    assert "--prefill-step-size" not in msg
    assert "--vision-prefill-token-budget" in msg


def test_per_batch_cap_does_not_fail_at_default_on_typical_screenshot(
    monkeypatch,
):
    """End-to-end pin: with the production MLLM default
    ``prefill_step_size=8192``, a single 2292-token request (Qwen3-VL
    on a 1920×1080 screenshot) must NOT trip the cap.

    Pre-fix with default 2048 this raised ValueError("exceeds the
    per-batch cap") which the scheduler swallowed as
    ``finish_reason="length"`` + empty content (#682).
    """
    gen = _gen_with_prefill_cap(prefill_step_size=8192)
    monkeypatch.setattr(gen, "_preprocess_request", lambda req: None)

    # 2292 tokens — typical Qwen3-VL token count for a 1920×1080 image,
    # carried on a vision-bearing request (this is an image prompt).
    request = _make_vision_cap_request(uid=0, token_count=2292)

    # The function will still raise SOMETHING downstream (we handed it
    # bare ``object()`` for model / language_model so the real prefill
    # path can't run), but it must NOT be the per-batch-cap error.
    with pytest.raises(Exception) as excinfo:  # noqa: BLE001 — see below
        MLLMBatchGenerator._process_prompts(gen, [request])

    err_msg = str(excinfo.value)
    assert "exceeds the per-batch cap" not in err_msg, (
        f"with the production MLLM default (8192), a 2292-token "
        f"single-request batch must pass the cap; got: {err_msg}"
    )


def test_profile_chunk_uses_independent_vision_budget_in_process_prompts(
    monkeypatch,
):
    """Exercise the production admission call site for the Gemma profile."""
    gen = _gen_with_prefill_cap(
        prefill_step_size=512,
        vision_prefill_token_budget=8192,
    )
    monkeypatch.setattr(gen, "_preprocess_request", lambda req: None)
    request = _make_vision_cap_request(uid=0, token_count=2292)

    with pytest.raises(Exception) as excinfo:  # noqa: BLE001 — bare model stub
        MLLMBatchGenerator._process_prompts(gen, [request])

    assert "exceeds the per-batch cap" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# Vision-feature cache — issue #1854
# ---------------------------------------------------------------------------
#
# rapid's MLLM continuous-batching prefill re-ran the vision encoder on every
# request, so a *repeated* image (the common multi-turn "ask again about the
# same screenshot" case) paid the full ~0.3-0.4s vision cost each time — making
# vision TTFT ~2.4x stock mlx-vlm, whose server caches projected image features
# across requests. The fix forwards mlx-vlm's own ``vision_cache`` / ``_image_key``
# contract into the model forward so ``get_input_embeddings`` reuses the cached
# ``vision_tower + embed_vision`` output. It is gated to model families that
# actually honour the contract (gemma-4 today) and only engages when the
# request carries images.


class _VisionCacheModel(_RecordingModel):
    """Supported-model stub whose ``get_input_embeddings`` honours the mlx-vlm
    ``vision_cache`` / ``_image_key`` contract (detected by source inspection).
    ``__call__`` is inherited from ``_RecordingModel`` so tests can read the
    kwargs the generator forwarded."""

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        # The literal ``vision_cache`` in the body is the marker
        # ``_model_supports_vision_feature_cache`` inspects for.
        vision_cache = kwargs.get("vision_cache")  # noqa: F841
        image_key = kwargs.get("_image_key")  # noqa: F841
        return None


def _make_vision_request(*, pixel_values, vision_feature_key):
    return MLLMBatchRequest(
        uid=0,
        request_id="r0",
        prompt="describe",
        max_tokens=8,
        input_ids=mx.array([1, 2, 3], dtype=mx.int32),
        pixel_values=pixel_values,
        vision_feature_key=vision_feature_key,
        extra_kwargs={},
    )


def test_model_supports_vision_feature_cache_detects_contract():
    """Detection is by ``get_input_embeddings`` source: a model that reads
    ``vision_cache`` is supported; a plain VLM stub is not."""
    assert _model_supports_vision_feature_cache(_VisionCacheModel()) is True
    assert _model_supports_vision_feature_cache(_RecordingModel()) is False


def test_model_supports_vision_feature_cache_false_without_get_input_embeddings():
    class _NoEmbed:
        def __call__(self, *a, **k):
            return None

    assert _model_supports_vision_feature_cache(_NoEmbed()) is False


def test_mllm_batch_request_vision_feature_key_defaults_none():
    req = MLLMBatchRequest(uid=0, request_id="r", prompt="p")
    assert req.vision_feature_key is None


def test_supported_model_enables_feature_cache():
    """A supported model + ``enable_vision_cache=True`` wires a live feature
    cache; an unsupported model leaves it off (no behaviour change)."""
    pytest.importorskip("mlx_vlm.vision_cache")

    supported = MLLMBatchGenerator(
        model=_VisionCacheModel(),
        processor=object(),
        mm_processor=None,
        enable_vision_cache=True,
    )
    assert supported._supports_vision_feature_cache is True
    assert supported._vision_feature_cache is not None

    unsupported = MLLMBatchGenerator(
        model=_RecordingModel(),
        processor=object(),
        mm_processor=None,
        enable_vision_cache=True,
    )
    assert unsupported._supports_vision_feature_cache is False
    assert unsupported._vision_feature_cache is None


def test_feature_cache_disabled_when_vision_cache_off():
    """``enable_vision_cache=False`` disables the feature cache even for a
    supported model."""
    gen = MLLMBatchGenerator(
        model=_VisionCacheModel(),
        processor=object(),
        mm_processor=None,
        enable_vision_cache=False,
    )
    assert gen._supports_vision_feature_cache is False
    assert gen._vision_feature_cache is None


def test_run_vision_encoding_injects_vision_cache_for_image_request():
    """A supported model with an image request forwards ``vision_cache`` +
    ``_image_key`` so ``get_input_embeddings`` can reuse projected features."""
    pytest.importorskip("mlx_vlm.vision_cache")
    model = _VisionCacheModel()
    gen = MLLMBatchGenerator(
        model=model,
        processor=object(),
        mm_processor=None,
        enable_vision_cache=True,
    )
    request = _make_vision_request(
        pixel_values=mx.zeros((1, 3, 4, 4)), vision_feature_key="deadbeef"
    )

    gen._run_vision_encoding(request, cache=None)

    assert model.last_call_kwargs.get("_image_key").startswith("deadbeef#")
    assert model.last_call_kwargs.get("vision_cache") is gen._vision_feature_cache


def test_vision_feature_key_tracks_effective_geometry():
    model = _VisionCacheModel()
    gen = MLLMBatchGenerator(model=model, processor=object())
    gen._vision_feature_cache = object()

    def run(cap, grid, shape):
        request = _make_vision_request(
            pixel_values=mx.zeros(shape), vision_feature_key="same-frames"
        )
        request.media_pixel_cap = cap
        request.image_grid_thw = mx.array([grid])
        gen._run_vision_encoding(request, cache=None)
        return model.last_call_kwargs["_image_key"]

    large = run(1024 * 28 * 28, [1, 32, 32], (1, 3, 32, 32))
    assert large == run(1024 * 28 * 28, [1, 32, 32], (1, 3, 32, 32))
    assert large != run(512 * 28 * 28, [1, 22, 22], (1, 3, 22, 22))


def test_vision_feature_key_geometry_fields_and_invalid_keys():
    gen = MLLMBatchGenerator(model=_VisionCacheModel(), processor=object())
    request = _make_vision_request(
        pixel_values=mx.zeros((1, 3, 4, 4)), vision_feature_key="image"
    )
    original = gen._vision_feature_cache_key(request)
    gen.vision_min_pixels = 128
    assert gen._vision_feature_cache_key(request) != original
    gen.vision_min_pixels = 0
    request.image_grid_thw = [[1, 2, 3]]
    assert gen._vision_feature_cache_key(request) != original
    request.image_grid_thw = None
    for name in ("video_grid_thw", "spatial_shapes", "image_sizes"):
        request.extra_kwargs = {name: [[1, 2]]}
        assert gen._vision_feature_cache_key(request) != original
        first = gen._vision_feature_cache_key(request)
        request.extra_kwargs = {name: [[1, 3]]}
        assert gen._vision_feature_cache_key(request) != first
        request.extra_kwargs = {name: mx.array([[1, 22, 22]])}
        first = gen._vision_feature_cache_key(request)
        request.extra_kwargs = {name: mx.array([[1, 32, 32]])}
        assert gen._vision_feature_cache_key(request) != first
    for key in (None, "", 123):
        request.vision_feature_key = key
        assert gen._vision_feature_cache_key(request) is None


def test_vision_feature_key_geometry_fallbacks():
    gen = MLLMBatchGenerator(model=_VisionCacheModel(), processor=object())
    request = _make_vision_request(
        pixel_values=mx.zeros((1, 3, 4, 4)), vision_feature_key="image"
    )
    original = gen._vision_feature_cache_key(request)

    class InvalidGeometry:
        shape = (2, 3)

        def tolist(self):
            return ["x"]

    for value, expected in (("abc", repr("abc")), (InvalidGeometry(), (2, 3))):
        request.extra_kwargs = {"image_sizes": value}
        key = gen._vision_feature_cache_key(request)
        assert isinstance(key, str)
        assert key.startswith(request.vision_feature_key + "#")
        assert key != original
        assert repr(("image_sizes", expected)) in key


def test_run_vision_encoding_no_vision_cache_for_text_only():
    """A text-only request (no pixel_values, no key) never carries the cache
    kwargs even on a supported model."""
    pytest.importorskip("mlx_vlm.vision_cache")
    model = _VisionCacheModel()
    gen = MLLMBatchGenerator(
        model=model,
        processor=object(),
        mm_processor=None,
        enable_vision_cache=True,
    )
    request = _make_vision_request(pixel_values=None, vision_feature_key=None)

    gen._run_vision_encoding(request, cache=None)

    assert "vision_cache" not in model.last_call_kwargs
    assert "_image_key" not in model.last_call_kwargs


def test_run_vision_encoding_no_vision_cache_for_unsupported_model():
    """An unsupported model keeps the unchanged full-forward path — the cache
    kwargs are never injected even when the request carries images."""
    model = _RecordingModel()
    gen = MLLMBatchGenerator(
        model=model,
        processor=object(),
        mm_processor=None,
        enable_vision_cache=True,
    )
    request = _make_vision_request(
        pixel_values=mx.zeros((1, 3, 4, 4)), vision_feature_key="deadbeef"
    )

    gen._run_vision_encoding(request, cache=None)

    assert "vision_cache" not in model.last_call_kwargs
    assert "_image_key" not in model.last_call_kwargs


class _CachingBehaviorModel:
    """Model stub that mirrors mlx-vlm's real forward contract: ``__call__``
    binds ``pixel_values`` as a named arg (as rapid passes it via kwargs) and
    delegates to ``get_input_embeddings``, forwarding the remaining kwargs —
    exactly like gemma-4. The cache lookup + "encode" (``encode_count`` bump)
    happens INSIDE ``get_input_embeddings`` on a miss, so the test proves the
    real forwarding path, not a shortcut in ``__call__``."""

    def __init__(self):
        self.encode_count = 0
        self.language_model = object()

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        # Mirror gemma-4: read the quoted contract keys "vision_cache" /
        # "_image_key" from kwargs; on a miss, "encode" (count) and store.
        vision_cache = kwargs.get("vision_cache")
        image_key = kwargs.get("_image_key")
        if pixel_values is None:
            return None
        if vision_cache is not None and image_key is not None:
            if vision_cache.get(image_key) is None:
                self.encode_count += 1
                vision_cache.put(image_key, mx.zeros((1, 4)))
        else:
            # No cache forwarded → the encoder always runs (pre-fix behaviour).
            self.encode_count += 1
        return None

    def __call__(self, input_ids, pixel_values=None, cache=None, **kwargs):
        # ``pixel_values`` is bound from rapid's kwargs; forward the rest
        # (incl. vision_cache/_image_key) into get_input_embeddings.
        self.get_input_embeddings(input_ids, pixel_values, **kwargs)
        return mx.zeros((1, 1, 8))


def test_repeated_image_skips_encoder_distinct_image_reencodes():
    """The wiring dedups the vision encoder: a repeated image reuses cached
    features (no re-encode); a distinct image encodes again."""
    pytest.importorskip("mlx_vlm.vision_cache")
    model = _CachingBehaviorModel()
    gen = MLLMBatchGenerator(
        model=model,
        processor=object(),
        mm_processor=None,
        enable_vision_cache=True,
    )
    assert gen._supports_vision_feature_cache is True

    def run(key):
        gen._run_vision_encoding(
            _make_vision_request(
                pixel_values=mx.zeros((1, 3, 4, 4)), vision_feature_key=key
            ),
            cache=None,
        )

    run("image-A")  # miss → encode
    run("image-A")  # hit  → skip
    assert model.encode_count == 1, "repeated image must not re-run the encoder"

    run("image-B")  # distinct → encode
    assert model.encode_count == 2, "a distinct image must encode again"


class _NoContractCachingModel(_CachingBehaviorModel):
    """Same delegating ``__call__`` as ``_CachingBehaviorModel`` but its
    ``get_input_embeddings`` omits the quoted contract markers, so the gate
    does NOT detect it as cache-capable. It still counts an encode per call
    (there is no cache to consult), which is exactly the pre-fix behaviour the
    negative control asserts."""

    def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
        if pixel_values is not None:
            self.encode_count += 1
        return None


def test_unsupported_model_always_encodes_repeated_image():
    """Negative control: a model that does not honour the contract keeps the
    unchanged path — the (stubbed) encoder runs on every request even for a
    repeated image, because no cache kwargs are forwarded."""
    model = _NoContractCachingModel()
    gen = MLLMBatchGenerator(
        model=model,
        processor=object(),
        mm_processor=None,
        enable_vision_cache=True,
    )
    assert gen._supports_vision_feature_cache is False

    for _ in range(3):
        gen._run_vision_encoding(
            _make_vision_request(
                pixel_values=mx.zeros((1, 3, 4, 4)), vision_feature_key="image-A"
            ),
            cache=None,
        )
    assert model.encode_count == 3


def _png_data_uri(color):
    """A tiny deterministic PNG data-URI (16x16, solid ``color``)."""
    from PIL import Image

    im = Image.new("RGB", (16, 16), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_preprocess_request_derives_stable_content_key(monkeypatch):
    """``_preprocess_request`` derives ``vision_feature_key`` from image
    *content* (not the temp-file path): the same image yields the same key
    across requests so the cache hits, and different content yields a
    different key. This exercises the real request path (not a manually
    supplied key)."""
    pytest.importorskip("mlx_vlm.vision_cache")
    import rapid_mlx.models.mlx_vlm_vendored.inputs as _vlm_inputs

    # Stub only the heavy processor call — we test key derivation, not
    # tokenization. ``_preprocess_request`` imports it as
    # ``from rapid_mlx.models.mlx_vlm_vendored.inputs import prepare_inputs``
    # at call time, so patching the module attribute takes effect.
    monkeypatch.setattr(
        _vlm_inputs,
        "prepare_inputs",
        lambda *a, **k: {
            "input_ids": mx.array([1, 2, 3]),
            "pixel_values": mx.zeros((1, 3, 4, 4)),
        },
    )

    gen = MLLMBatchGenerator(
        model=_VisionCacheModel(),
        processor=object(),
        mm_processor=None,
        enable_vision_cache=True,
    )
    assert gen._supports_vision_feature_cache is True

    def key_for(uri):
        req = MLLMBatchRequest(
            uid=0, request_id="r", prompt="p", images=[uri], max_tokens=8
        )
        gen._preprocess_request(req)
        return req.vision_feature_key

    uri_a = _png_data_uri((10, 20, 30))
    key_a1 = key_for(uri_a)
    key_a2 = key_for(_png_data_uri((10, 20, 30)))  # identical content
    key_b = key_for(_png_data_uri((200, 100, 50)))  # different content

    assert key_a1, "a request with an image must get a vision_feature_key"
    assert key_a1 == key_a2, "same image content must yield the same key"
    assert key_a1 != key_b, "different image content must yield a different key"


def test_preprocess_request_no_key_for_unsupported_model(monkeypatch):
    """An unsupported model leaves ``vision_feature_key`` None (the key is only
    computed when the feature is actually wired in)."""
    import rapid_mlx.models.mlx_vlm_vendored.inputs as _vlm_inputs

    monkeypatch.setattr(
        _vlm_inputs,
        "prepare_inputs",
        lambda *a, **k: {
            "input_ids": mx.array([1, 2, 3]),
            "pixel_values": mx.zeros((1, 3, 4, 4)),
        },
    )
    gen = MLLMBatchGenerator(
        model=_RecordingModel(),
        processor=object(),
        mm_processor=None,
        enable_vision_cache=True,
    )
    assert gen._supports_vision_feature_cache is False

    req = MLLMBatchRequest(
        uid=0,
        request_id="r",
        prompt="p",
        images=[_png_data_uri((10, 20, 30))],
        max_tokens=8,
    )
    gen._preprocess_request(req)
    assert req.vision_feature_key is None


def test_pixel_cache_hit_restores_media_digest_cap(monkeypatch):
    import rapid_mlx.models.mlx_vlm_vendored.inputs as vlm_inputs

    prepare = MagicMock(
        return_value={
            "input_ids": mx.array([1, 2, 3]),
            "pixel_values": mx.zeros((1, 3, 4, 4)),
        }
    )
    monkeypatch.setattr(vlm_inputs, "prepare_inputs", prepare)
    gen = MLLMBatchGenerator(
        model=_RecordingModel(), processor=object(), enable_vision_cache=True
    )
    gen.vision_max_pixels = 4096
    monkeypatch.setattr(gen, "_should_stamp_media_content_key", lambda: True)
    image = _png_data_uri((10, 20, 30))
    cold = MLLMBatchRequest(uid=0, request_id="cold", prompt="p", images=[image])
    warm = MLLMBatchRequest(uid=1, request_id="warm", prompt="p", images=[image])

    gen._preprocess_request(cold)
    gen._preprocess_request(warm)

    assert prepare.call_count == 1
    assert cold.media_pixel_cap == warm.media_pixel_cap == 4096
    assert gen._media_identity_digest(cold) == gen._media_identity_digest(warm)


def test_pixel_cache_round_trips_media_pixel_cap(tmp_path):
    from rapid_mlx.vision_embedding_cache import VisionEmbeddingCache

    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    cache = VisionEmbeddingCache()
    pixels = mx.ones((1, 2, 4))
    cache.set_pixel_cache(
        [str(image)], "prompt", pixels, mx.array([1, 2]), media_pixel_cap=4096
    )

    assert cache.get_pixel_cache([str(image)], "prompt").media_pixel_cap == 4096


# --------------------------------------------------------------------------- #
# #1848 — a text-only prompt larger than ``prefill_step_size`` must not trip
# the per-batch cap. The cap exists to bound vision-merge memory (#682);
# text-only prompts are prefilled in chunks on the vision-encoding path and
# contribute no vision tokens, so they are exempt.
# --------------------------------------------------------------------------- #
def _make_vision_cap_request(uid: int, token_count: int) -> MLLMBatchRequest:
    """Like ``_make_cap_request`` but with a non-None ``pixel_values`` so it
    counts as a vision-bearing request for the per-batch cap."""
    req = _make_cap_request(uid=uid, token_count=token_count)
    req.pixel_values = mx.zeros((1, 3, 32, 32), dtype=mx.float32)
    req.image_grid_thw = mx.array([[2, 2, 1]], dtype=mx.int32)
    return req


def _text_request(uid: int, token_count: int) -> MLLMBatchRequest:
    """A plain text-only request (no pixel values / grid)."""
    return _make_cap_request(uid=uid, token_count=token_count)


def test_prefill_cap_exempts_large_text_only_prompt():
    """A >8k text-only prompt must NOT trip the per-batch cap (#1848).

    Pre-fix the inline check used ``prefill_step_size * len(requests)`` and
    rejected any single prompt longer than ``prefill_step_size`` (default
    8192), even though the chunked text-only prefill path could handle it.
    This is the regression the issue's DNF reported.
    """
    from rapid_mlx.mllm_batch_generator import _prefill_cap_violation

    req = _text_request(uid=0, token_count=20000)
    assert _prefill_cap_violation([req], prefill_step_size=8192) is None, (
        "a 20k-token text-only prompt must be exempt from the per-batch cap "
        "(it is prefilled in chunks and contributes no vision tokens)"
    )


def test_prefill_cap_still_fires_on_large_vision_request():
    """The cap must STILL bound vision-merge memory: an image request whose
    (text + vision) token count exceeds ``prefill_step_size × n_vision`` is
    rejected with the actionable message (#682 preserved).
    """
    from rapid_mlx.mllm_batch_generator import _prefill_cap_violation

    req = _make_vision_cap_request(uid=0, token_count=20000)
    msg = _prefill_cap_violation([req], prefill_step_size=8192)
    assert msg is not None, "a 20k-token vision request must trip the cap"
    assert "exceeds the per-batch cap" in msg
    assert "downscale the image" in msg


def test_prefill_cap_counts_only_vision_requests_in_budget():
    """In a mixed batch the cap budget scales with the number of *vision*
    requests; text-only requests are exempt and do not inflate the multiplier
    (#1848).
    """
    from rapid_mlx.mllm_batch_generator import _prefill_cap_violation

    # 1 vision request + 1 huge text-only request, cap = 8192 × 1 vision.
    batch = [
        _make_vision_cap_request(uid=0, token_count=8000),  # under vision cap
        _text_request(uid=1, token_count=9000),  # exempt, > 8192
    ]
    assert _prefill_cap_violation(batch, prefill_step_size=8192) is None, (
        "the text-only request must not push the vision budget over the cap"
    )

    # Same batch but now the vision request itself exceeds the cap.
    batch = [
        _make_vision_cap_request(uid=0, token_count=10000),  # exceeds 8192
        _text_request(uid=1, token_count=9000),
    ]
    assert _prefill_cap_violation(batch, prefill_step_size=8192) is not None, (
        "a vision request over the cap must still trip the cap in a mixed batch"
    )


def test_process_prompts_does_not_cap_large_text_only_prompt(monkeypatch):
    """End-to-end pin of the #1848 DNF through ``_process_prompts``.

    With the production MLLM default ``prefill_step_size=8192``, a single
    20000-token TEXT-ONLY prompt must NOT trip the per-batch cap. Pre-fix
    this raised ValueError("exceeds the per-batch cap") and the request
    DNF'd. It will still fail downstream (bare ``object()`` model cannot
    actually prefill), but that failure must NOT be the cap error.
    """
    gen = _gen_with_prefill_cap(prefill_step_size=8192)
    monkeypatch.setattr(gen, "_preprocess_request", lambda req: None)

    request = _text_request(uid=0, token_count=20000)

    with pytest.raises(Exception) as excinfo:  # noqa: BLE001 — see below
        MLLMBatchGenerator._process_prompts(gen, [request])

    err_msg = str(excinfo.value)
    assert "exceeds the per-batch cap" not in err_msg, (
        f"a 20k-token text-only prompt must pass the cap (then fail on the "
        f"bare-model prefill), but got the cap error: {err_msg}"
    )


def test_prefill_cap_exempts_batch_of_long_text_only_prompts():
    """A batch of MANY long text-only prompts must not trip the cap (#1848).

    Concurrency concern raised in review: with text-only now exempt, several
    >8k text prompts can batch together. Even though each is prefilled in
    chunks, they all still need full KV at cache-merge time, so we must not
    accidentally re-introduce a rejection for multi-long-text batches. The
    cap is vision-only by design; an all-text-only batch (any count, any
    length) must never violate it (#1848 / #682 contract preserved).
    """
    from rapid_mlx.mllm_batch_generator import _prefill_cap_violation

    # 4 concurrent long text-only prompts, all > prefill_step_size.
    batch = [_text_request(uid=i, token_count=20000) for i in range(4)]
    assert _prefill_cap_violation(batch, prefill_step_size=8192) is None, (
        "a batch of multiple 20k-token text-only prompts must stay exempt "
        "from the vision-only per-batch cap (no DNF / no cap rejection)"
    )

    # And when one long VISION request joins them, the cap correctly fires
    # only because of the vision request, not the text ones.
    mixed = [_text_request(uid=i, token_count=20000) for i in range(3)]
    mixed.append(_make_vision_cap_request(uid=3, token_count=10000))
    assert _prefill_cap_violation(mixed, prefill_step_size=8192) is not None, (
        "a 10k-token vision request among long text-only peers must still "
        "trip the cap (#682 preserved)"
    )


# --------------------------------------------------------------------------- #
# #2524 — text-only warm turns on a hybrid model served through the MLLM lane
# reuse mlx-vlm's conservative exact-cache snapshots. Image requests bypass
# this path because token IDs alone do not identify their media content.
# --------------------------------------------------------------------------- #


class _ExactPrefixCache:
    def __init__(self, warm_cache=None, prefix_len: int = 0):
        self.warm_cache = warm_cache
        self.prefix_len = prefix_len
        self.lookups = []
        self.stores = []
        self.store_state_at_call = []
        self.clears = 0
        self.evictions = 3

    def lookup_exact_cache(self, token_ids, *, extra_hash):
        self.lookups.append((list(token_ids), extra_hash))
        return self.warm_cache, self.prefix_len

    def store_exact_cache(self, token_ids, prompt_cache, *, extra_hash):
        self.stores.append((list(token_ids), prompt_cache, extra_hash))
        # The production APC manager synchronously deep-clones cache state.
        # Record that state now so later mutations of the live cache cannot
        # make this test accidentally validate the final prompt boundary.
        self.store_state_at_call.append(
            tuple(getattr(entry, "tokens_seen", None) for entry in prompt_cache)
        )
        return True

    def stats_snapshot(self):
        return {"evictions": self.evictions}

    def clear(self):
        self.clears += 1
        self.evictions = 0


def _make_prefix_cache_generator(manager) -> MLLMBatchGenerator:
    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen._prefix_cache = manager
    gen._prefix_cache_mode = "exact"
    gen._prefix_cache_extra_hash = 17
    gen._prefix_cache_hits = 0
    gen._prefix_cache_misses = 0
    gen._prefix_cache_evictions_offset = 0
    gen._prefix_cache_tokens_saved = 0
    return gen


def test_exact_prefix_cache_restores_text_prefix_and_slices_only_suffix():
    warm_cache = [object()]
    manager = _ExactPrefixCache(warm_cache=warm_cache, prefix_len=3)
    gen = _make_prefix_cache_generator(manager)
    request = _make_ids_request(5)

    restored = gen._lookup_exact_text_prefix(request)

    assert restored is warm_cache
    assert manager.lookups == [([0, 1, 2, 3, 4], 17)]
    assert request.full_prompt_token_ids == [0, 1, 2, 3, 4]
    assert request.cached_tokens == 3
    assert request.input_ids.tolist() == [3, 4]
    assert gen.get_prefix_cache_stats() == {
        "hits": 1,
        "misses": 0,
        "evictions": 3,
        "tokens_saved": 3,
    }


def test_exact_prefix_cache_restores_two_dimensional_input():
    manager = _ExactPrefixCache(warm_cache=[object()], prefix_len=3)
    gen = _make_prefix_cache_generator(manager)
    request = _make_ids_request(5)
    request.input_ids = mx.array([[0, 1, 2, 3, 4]])

    assert gen._lookup_exact_text_prefix(request) is manager.warm_cache
    assert request.input_ids.tolist() == [[3, 4]]


def test_exact_prefix_cache_drops_all_valid_mask_after_restore():
    manager = _ExactPrefixCache(warm_cache=[object()], prefix_len=3)
    gen = _make_prefix_cache_generator(manager)
    request = _make_ids_request(5)
    request.attention_mask = mx.ones((1, 5), dtype=mx.int32)

    assert gen._lookup_exact_text_prefix(request) is manager.warm_cache
    assert request.input_ids.tolist() == [3, 4]
    assert request.attention_mask is None


@pytest.mark.parametrize(
    "auxiliary_inputs",
    [
        {"attention_mask": mx.array([[0, 1, 1, 1, 1]], dtype=mx.int32)},
        {"extra_kwargs": {"position_ids": mx.arange(5)[None, :]}},
    ],
)
def test_exact_prefix_cache_bypasses_sequence_aligned_auxiliary_inputs(
    auxiliary_inputs,
):
    manager = _ExactPrefixCache(warm_cache=[object()], prefix_len=3)
    gen = _make_prefix_cache_generator(manager)
    request = _make_ids_request(5)
    for name, value in auxiliary_inputs.items():
        setattr(request, name, value)

    assert gen._lookup_exact_text_prefix(request) is None
    assert manager.lookups == []
    assert request.input_ids.tolist() == [0, 1, 2, 3, 4]


def test_exact_prefix_cache_short_prompt_counts_miss_without_lookup():
    manager = _ExactPrefixCache()
    gen = _make_prefix_cache_generator(manager)
    request = _make_ids_request(1)

    assert gen._lookup_exact_text_prefix(request) is None
    assert manager.lookups == []
    assert gen.get_prefix_cache_stats()["misses"] == 1


def test_generator_enables_exact_apc_from_pinned_runtime(monkeypatch):
    from rapid_mlx.models.mlx_vlm_vendored import apc

    manager = _ExactPrefixCache()
    seen_overrides = None

    def _from_env(*, overrides):
        nonlocal seen_overrides
        seen_overrides = overrides
        return manager

    monkeypatch.delenv("APC_DISK_ENABLED", raising=False)
    monkeypatch.setattr(apc, "model_apc_mode", lambda _model: "exact")
    monkeypatch.setattr(apc, "from_env", _from_env)
    monkeypatch.setattr(apc, "semantic_extra_hash", lambda **_kwargs: 41)

    gen = _make_generator(_RecordingModel())
    try:
        assert gen._prefix_cache is manager
        assert gen._prefix_cache_mode == "exact"
        assert gen._prefix_cache_extra_hash == 41
        assert seen_overrides == {
            "enabled": True,
            "num_blocks": 0,
            "disk_enabled": False,
        }
    finally:
        gen.close()


def test_generator_preserves_explicit_apc_disk_setting(monkeypatch):
    from rapid_mlx.models.mlx_vlm_vendored import apc

    manager = _ExactPrefixCache()
    seen_overrides = None

    def _from_env(*, overrides):
        nonlocal seen_overrides
        seen_overrides = overrides
        return manager

    monkeypatch.setenv("APC_DISK_ENABLED", "1")
    monkeypatch.setattr(apc, "model_apc_mode", lambda _model: "exact")
    monkeypatch.setattr(apc, "from_env", _from_env)
    monkeypatch.setattr(apc, "semantic_extra_hash", lambda **_kwargs: 41)

    gen = _make_generator(_RecordingModel())
    try:
        assert gen._prefix_cache is manager
        assert seen_overrides == {"enabled": True, "num_blocks": 0}
    finally:
        gen.close()


def test_generator_disable_disk_caches_overrules_apc_disk_setting(monkeypatch):
    from rapid_mlx import disk_caches
    from rapid_mlx.models.mlx_vlm_vendored import apc

    manager = _ExactPrefixCache()
    seen_overrides = None

    def _from_env(*, overrides):
        nonlocal seen_overrides
        seen_overrides = overrides
        return manager

    monkeypatch.setenv("APC_DISK_ENABLED", "1")
    monkeypatch.setattr(apc, "model_apc_mode", lambda _model: "exact")
    monkeypatch.setattr(apc, "from_env", _from_env)
    monkeypatch.setattr(apc, "semantic_extra_hash", lambda **_kwargs: 41)
    monkeypatch.setattr(disk_caches, "_cli_disabled", True)

    gen = _make_generator(_RecordingModel())
    try:
        assert gen._prefix_cache is manager
        assert seen_overrides == {
            "enabled": True,
            "num_blocks": 0,
            "disk_enabled": False,
        }
    finally:
        gen.close()


def test_generator_keeps_mllm_available_when_exact_apc_init_fails(monkeypatch):
    from rapid_mlx.models.mlx_vlm_vendored import apc

    monkeypatch.setattr(
        apc,
        "model_apc_mode",
        lambda _model: (_ for _ in ()).throw(ValueError("unsupported cache layout")),
    )

    gen = _make_generator(_RecordingModel())
    try:
        assert gen._prefix_cache is None
        assert gen._prefix_cache_mode is None
    finally:
        gen.close()


def test_exact_prefix_cache_miss_keeps_full_prompt_then_stores_boundary():
    manager = _ExactPrefixCache()
    gen = _make_prefix_cache_generator(manager)
    request = _make_ids_request(5)

    assert gen._lookup_exact_text_prefix(request) is None
    assert request.input_ids.tolist() == [0, 1, 2, 3, 4]
    prompt_cache = [object()]
    gen._store_exact_text_prefix(request, prompt_cache, prefix_len=3)

    assert manager.stores == [([0, 1, 2], prompt_cache, 17)]
    assert gen.get_prefix_cache_stats()["misses"] == 1


def test_text_prefill_captures_exact_cache_at_stable_template_boundary():
    model = _ChunkRecordingModel()
    manager = _ExactPrefixCache()
    gen = _make_bare_generator(prefill_step_size=512, model=model)
    prefix_gen = _make_prefix_cache_generator(manager)
    for name in (
        "_prefix_cache",
        "_prefix_cache_mode",
        "_prefix_cache_extra_hash",
        "_prefix_cache_hits",
        "_prefix_cache_misses",
        "_prefix_cache_evictions_offset",
        "_prefix_cache_tokens_saved",
    ):
        setattr(gen, name, getattr(prefix_gen, name))
    request = _make_ids_request(20)
    request.full_prompt_token_ids = list(range(20))
    request.prefix_boundary = 14
    cache = [_FakeCache()]

    gen._run_vision_encoding(request, cache=cache)

    # Even though this prompt is shorter than the ordinary 512-token chunk,
    # the stable boundary forces an exact split: stable history, remaining
    # generation suffix, then the one-token logits forward.
    assert [seqlen for seqlen, _kwargs in model.calls] == [14, 5, 1]
    assert manager.stores == [(list(range(14)), cache, 17)]
    assert manager.store_state_at_call == [(14,)]
    assert cache[0].tokens_seen == 20


def test_exact_prefix_cache_never_looks_up_or_stores_image_request():
    manager = _ExactPrefixCache(warm_cache=[object()], prefix_len=3)
    gen = _make_prefix_cache_generator(manager)
    request = _make_ids_request(5, pixel_values=mx.zeros((1, 3, 4, 4)))

    assert gen._lookup_exact_text_prefix(request) is None
    gen._store_exact_text_prefix(request, [object()], prefix_len=3)

    assert manager.lookups == []
    assert manager.stores == []
    assert request.full_prompt_token_ids == []
    assert request.input_ids.tolist() == [0, 1, 2, 3, 4]


def test_exact_prefix_cache_clear_preserves_or_resets_local_counters():
    manager = _ExactPrefixCache()
    gen = _make_prefix_cache_generator(manager)
    gen._prefix_cache_hits = 2
    gen._prefix_cache_misses = 4
    gen._prefix_cache_tokens_saved = 123

    assert gen.clear_prefix_cache(reset_stats=False) is True
    assert manager.clears == 1
    assert gen.get_prefix_cache_stats() == {
        "hits": 2,
        "misses": 4,
        "evictions": 3,
        "tokens_saved": 123,
    }

    assert gen.clear_prefix_cache(reset_stats=True) is True
    assert manager.clears == 2
    assert gen.get_prefix_cache_stats() == {
        "hits": 0,
        "misses": 0,
        "evictions": 0,
        "tokens_saved": 0,
    }


def test_bare_generator_without_prefix_cache_keeps_legacy_cold_path():
    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    request = _make_ids_request(5)

    assert gen._lookup_exact_text_prefix(request) is None
    assert gen.get_prefix_cache_stats() is None
    assert gen.clear_prefix_cache() is False


def _make_cache_scheduler(*, batch_generator):
    from rapid_mlx.mllm_scheduler import MLLMScheduler
    from rapid_mlx.runtime.model_performance import ModelPerformanceLedger

    scheduler = MLLMScheduler.__new__(MLLMScheduler)
    scheduler._step_executor = None
    scheduler._injected_step_executor = None
    scheduler.waiting = []
    scheduler.running = {}
    scheduler._aborted_queue_ids = set()
    scheduler.finished_req_ids = set()
    scheduler.num_requests_processed = 2
    scheduler.total_prompt_tokens = 3
    scheduler.total_completion_tokens = 4
    scheduler.num_requests_cancelled = 0
    scheduler.num_requests_cancelled_via_disconnect = 0
    scheduler.performance = ModelPerformanceLedger(None)
    scheduler.batch_generator = batch_generator
    scheduler.vision_cache = None
    return scheduler


def test_scheduler_prefix_cache_stats_and_empty_paths():
    batch_generator = MagicMock()
    batch_generator.stats.return_value.to_dict.return_value = {"active": 0}
    batch_generator.get_vision_cache_stats.return_value = {"entries": 0}
    batch_generator.get_prefix_cache_stats.return_value = {"hits": 2}
    scheduler = _make_cache_scheduler(batch_generator=batch_generator)

    assert scheduler.get_stats()["prefix_cache"] == {"hits": 2}
    assert scheduler.get_cache_stats() == {"hits": 2}

    scheduler.batch_generator = None
    assert scheduler.get_cache_stats() is None
    assert scheduler.clear_prefix_cache() is False


def test_scheduler_prefix_cache_clear_waits_behind_inflight_step():
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="mllm-step-clear-test"
    )
    events: list[tuple[str, str]] = []
    step_started = threading.Event()
    release_step = threading.Event()

    class _Generator:
        def clear_prefix_cache(self, *, reset_stats):
            events.append(("clear", threading.current_thread().name))
            return True

    scheduler = _make_cache_scheduler(batch_generator=_Generator())
    scheduler._step_executor = executor
    scheduler._injected_step_executor = executor

    def inflight_step():
        events.append(("step-start", threading.current_thread().name))
        step_started.set()
        assert release_step.wait(timeout=5)
        events.append(("step-store", threading.current_thread().name))

    try:
        step_future = executor.submit(inflight_step)
        assert step_started.wait(timeout=5)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as caller:
            clear_future = caller.submit(
                scheduler.clear_prefix_cache, reset_stats=False
            )
            assert not clear_future.done()
            release_step.set()
            step_future.result(timeout=5)
            assert clear_future.result(timeout=5) is True

        assert [event for event, _thread in events] == [
            "step-start",
            "step-store",
            "clear",
        ]
        assert all(
            thread.startswith("mllm-step-clear-test") for _event, thread in events
        )
    finally:
        executor.shutdown(wait=True)


def test_scheduler_prefix_cache_clear_rejects_active_requests():
    batch_generator = MagicMock()
    scheduler = _make_cache_scheduler(batch_generator=batch_generator)
    scheduler.waiting = [object()]

    with pytest.raises(
        RuntimeError, match="cannot clear prefix cache while requests are active"
    ):
        scheduler.clear_prefix_cache(reset_stats=False)

    batch_generator.clear_prefix_cache.assert_not_called()


# ---------------------------------------------------------------------------
# Recurrent-state checkpoints on exact APC snapshots (MLLM lane)
# ---------------------------------------------------------------------------


def _make_real_apc_generator(monkeypatch, *, entries: int | None = None):
    """A bare generator wired to the vendored ``APCManager`` in exact mode
    (no disk, no block pool), the way ``__init__`` builds it."""
    from rapid_mlx.models.mlx_vlm_vendored import apc

    if entries is None:
        monkeypatch.delenv("APC_EXACT_CACHE_ENTRIES", raising=False)
    else:
        monkeypatch.setenv("APC_EXACT_CACHE_ENTRIES", str(entries))
    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen._prefix_cache = apc.from_env(
        overrides={"enabled": True, "num_blocks": 0, "disk_enabled": False}
    )
    gen._prefix_cache_mode = "exact"
    gen._prefix_cache_extra_hash = 17
    gen._prefix_cache_hits = 0
    gen._prefix_cache_misses = 0
    gen._prefix_cache_evictions_offset = 0
    gen._prefix_cache_tokens_saved = 0
    gen._prefix_cache_max_bytes = 0
    gen._prefix_cache_budget_evictions = 0
    gen._configure_exact_cache_capacity(gen._prefix_cache)
    return gen


def _hybrid_cache(n_tokens: int, *, state_tag: float):
    """One mlx-vlm KV layer holding ``n_tokens`` positions (keys encode the
    position so a rewind is checkable) and one recurrent layer whose state
    carries ``state_tag``."""
    from mlx_vlm.models.cache import ArraysCache, KVCache

    kv = KVCache()
    positions = mx.arange(n_tokens, dtype=mx.float32).reshape(1, 1, n_tokens, 1)
    kv.update_and_fetch(
        mx.broadcast_to(positions, (1, 1, n_tokens, 4)), mx.zeros((1, 1, n_tokens, 4))
    )
    recurrent = ArraysCache(2)
    recurrent.cache = [mx.full((1, 2), state_tag), mx.full((1, 3), state_tag)]
    return [kv, recurrent]


def _store_entry_with_checkpoints(gen, token_ids, checkpoint_positions):
    """Store ``token_ids`` as an exact snapshot whose recurrent layer carries a
    checkpoint (state tagged with the position) at each requested position."""
    from rapid_mlx.hybrid_state_checkpoints import record_checkpoints

    cache = _hybrid_cache(len(token_ids), state_tag=float(len(token_ids)))
    holders = [None, None]
    for position in checkpoint_positions:
        cache[1].cache = [
            mx.full((1, 2), float(position)),
            mx.full((1, 3), float(position)),
        ]
        assert record_checkpoints(cache, holders, position, max_count=8, stride=1)
    cache[1].cache = [
        mx.full((1, 2), float(len(token_ids))),
        mx.full((1, 3), float(len(token_ids))),
    ]
    request = _make_ids_request(len(token_ids))
    request.full_prompt_token_ids = list(token_ids)
    request.hybrid_checkpoints = holders if checkpoint_positions else None
    gen._store_exact_text_prefix(request, cache, prefix_len=len(token_ids))
    return cache


def _stored_entries(gen):
    return list(gen._prefix_cache._exact_cache.values())


def test_exact_prefix_snap_resumes_at_checkpoint_below_divergence(monkeypatch, caplog):
    from rapid_mlx.hybrid_state_checkpoints import collect_checkpoints

    gen = _make_real_apc_generator(monkeypatch)
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80])
    (entry,) = _stored_entries(gen)
    assert collect_checkpoints(entry.prompt_cache)[1].positions == (40, 80)

    # Shares tokens 0..89 with the snapshot, then diverges: no exact prefix
    # match, but the checkpoint at 80 is below the divergence.
    request = _make_ids_request(100)
    request.input_ids = mx.array(list(range(90)) + [999] * 10, dtype=mx.int32)
    with caplog.at_level("INFO", logger="rapid_mlx.mllm_batch_generator"):
        warm = gen._lookup_exact_text_prefix(request)

    assert warm is not None
    assert request.cached_tokens == 80
    assert request.input_ids.tolist() == list(range(80, 90)) + [999] * 10
    assert warm[0].offset == 80
    assert warm[0].keys[0, 0, :, 0].tolist()[:80] == [float(i) for i in range(80)]
    assert warm[1].cache[0].tolist() == [[80.0, 80.0]]
    assert [h.positions if h else None for h in request.hybrid_checkpoints] == [
        None,
        (40, 80),
    ]
    assert gen.get_prefix_cache_stats()["hits"] == 1
    assert gen.get_prefix_cache_stats()["tokens_saved"] == 80
    assert "SNAP prompt_tokens=100 cached=80 remaining=20" in caplog.text
    # The stored snapshot itself is untouched by the rewind.
    assert entry.prompt_cache[0].offset == 100
    assert entry.prompt_cache[1].cache[0].tolist() == [[100.0, 100.0]]


def test_exact_prefix_snap_prefers_the_furthest_checkpoint_over_a_shorter_exact_hit(
    monkeypatch,
):
    gen = _make_real_apc_generator(monkeypatch)
    _store_entry_with_checkpoints(gen, list(range(30)), [])
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80])

    request = _make_ids_request(100)
    request.input_ids = mx.array(list(range(90)) + [999] * 10, dtype=mx.int32)
    assert gen._lookup_exact_text_prefix(request) is not None
    assert request.cached_tokens == 80

    # Without a checkpoint below the divergence the exact 30-token hit stands.
    gen.clear_prefix_cache()
    _store_entry_with_checkpoints(gen, list(range(30)), [])
    _store_entry_with_checkpoints(gen, list(range(100)), [95])
    request = _make_ids_request(100)
    request.input_ids = mx.array(list(range(90)) + [999] * 10, dtype=mx.int32)
    assert gen._lookup_exact_text_prefix(request) is not None
    assert request.cached_tokens == 30
    assert request.hybrid_checkpoints is None


def test_exact_prefix_hit_seeds_the_snapshot_checkpoints(monkeypatch):
    gen = _make_real_apc_generator(monkeypatch)
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80])
    request = _make_ids_request(105)
    assert gen._lookup_exact_text_prefix(request) is not None
    assert request.cached_tokens == 100
    assert [h.positions if h else None for h in request.hybrid_checkpoints] == [
        None,
        (40, 80),
    ]


def test_exact_prefix_snap_drops_checkpoints_past_the_resume_position(monkeypatch):
    """Checkpoints recorded beyond the divergence carry the *old* prompt's
    recurrent state; the resumed request must not inherit them."""
    gen = _make_real_apc_generator(monkeypatch)
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80, 95])
    request = _make_ids_request(100)
    request.input_ids = mx.array(list(range(90)) + [999] * 10, dtype=mx.int32)
    warm = gen._lookup_exact_text_prefix(request)
    assert warm is not None
    assert request.cached_tokens == 80
    assert [h.positions if h else None for h in request.hybrid_checkpoints] == [
        None,
        (40, 80),
    ]
    # Storing the resumed prompt keeps only checkpoints the new prompt owns.
    request.full_prompt_token_ids = list(range(90)) + [999] * 10
    gen._store_exact_text_prefix(request, warm, prefix_len=100)
    from rapid_mlx.hybrid_state_checkpoints import collect_checkpoints

    stored = [e for e in _stored_entries(gen) if e.token_ids[-1] == 999]
    assert len(stored) == 1
    assert collect_checkpoints(stored[0].prompt_cache)[1].positions == (40, 80)


def test_exact_prefix_snap_refuses_without_a_common_checkpoint(monkeypatch):
    gen = _make_real_apc_generator(monkeypatch)
    _store_entry_with_checkpoints(gen, list(range(100)), [95])
    request = _make_ids_request(100)
    request.input_ids = mx.array(list(range(90)) + [999] * 10, dtype=mx.int32)
    assert gen._lookup_exact_text_prefix(request) is None
    assert request.cached_tokens == 0
    assert gen.get_prefix_cache_stats()["misses"] == 1


def test_exact_cache_capacity_defaults_to_eight_and_honours_env(monkeypatch):
    gen = _make_real_apc_generator(monkeypatch)
    assert gen._prefix_cache._exact_cache_max == 8
    assert gen._prefix_cache_max_bytes > 0
    gen = _make_real_apc_generator(monkeypatch, entries=3)
    assert gen._prefix_cache._exact_cache_max == 3
    monkeypatch.setenv("APC_EXACT_CACHE_ENTRIES", "lots")
    assert MLLMBatchGenerator._resolve_exact_cache_entries() == 8


def test_exact_cache_capacity_stays_at_mlx_vlm_default_without_a_byte_budget(
    monkeypatch, caplog
):
    """Eight unbudgeted 375 MB snapshots would be a memory-pressure bug, so a
    failed budget computation keeps mlx-vlm's own capacity (unless the
    operator asked for a count explicitly)."""
    from rapid_mlx import memory_cache
    from rapid_mlx.models.mlx_vlm_vendored import apc

    default = apc.from_env(
        overrides={"enabled": True, "num_blocks": 0, "disk_enabled": False}
    )._exact_cache_max

    def _boom(self):
        raise RuntimeError("no device memory info")

    monkeypatch.setattr(memory_cache.MemoryCacheConfig, "compute_memory_limit", _boom)
    with caplog.at_level("WARNING", logger="rapid_mlx.mllm_batch_generator"):
        gen = _make_real_apc_generator(monkeypatch)
    assert gen._prefix_cache_max_bytes == 0
    assert gen._prefix_cache._exact_cache_max == default
    assert "no byte budget for exact entries" in caplog.text

    gen = _make_real_apc_generator(monkeypatch, entries=5)
    assert gen._prefix_cache._exact_cache_max == 5

    # A manager without the expected store layout is called out loudly.
    class _Foreign:
        _exact_cache_max = 2

    foreign = _Foreign()
    with caplog.at_level("WARNING", logger="rapid_mlx.mllm_batch_generator"):
        gen._configure_exact_cache_capacity(foreign)
    assert "does not expose mlx-vlm's exact entry store" in caplog.text
    gen._configure_exact_cache_capacity(object())


def test_exact_cache_byte_budget_evicts_oldest_entries_first(monkeypatch):
    gen = _make_real_apc_generator(monkeypatch)
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80])
    (entry,) = _stored_entries(gen)
    one_entry = gen._exact_entry_bytes(entry.prompt_cache)
    assert one_entry > 0
    gen._prefix_cache_max_bytes = int(one_entry * 2.5)

    _store_entry_with_checkpoints(gen, list(range(100, 200)), [])
    _store_entry_with_checkpoints(gen, list(range(200, 300)), [])
    _store_entry_with_checkpoints(gen, list(range(300, 400)), [])
    survivors = [e.token_ids[0] for e in _stored_entries(gen)]
    assert survivors == [200, 300]
    assert gen._prefix_cache_budget_evictions == 2
    assert gen.get_prefix_cache_stats()["evictions"] == 2

    # The newest snapshot always survives, even when it alone exceeds the budget.
    gen._prefix_cache_max_bytes = 1
    _store_entry_with_checkpoints(gen, list(range(400, 500)), [])
    assert [e.token_ids[0] for e in _stored_entries(gen)] == [400]


class _RecurrentRecordingModel(_ChunkRecordingModel):
    """Chunk-recording stub that also advances an ``ArraysCache`` state per
    forward, tagged with the number of tokens seen, like a GDN layer would."""

    def __call__(self, input_ids, cache=None, **kwargs):
        out = super().__call__(input_ids, cache=cache, **kwargs)
        seqlen = input_ids.shape[1]
        for entry in cache or ():
            if hasattr(entry, "cache") and isinstance(entry.cache, list):
                # Advance from whatever state the cache already holds so a
                # resumed snapshot keeps absolute positions.
                prior = (
                    entry.cache[0]
                    if entry.cache and entry.cache[0] is not None
                    else None
                )
                seen = (
                    float(prior[0, 0].item()) if prior is not None else 0.0
                ) + seqlen
                entry.cache = [mx.full((1, 2), seen)]
        return out


def test_text_prefill_records_stride_checkpoints_onto_the_boundary_snapshot(
    monkeypatch,
):
    from mlx_vlm.models.cache import ArraysCache

    from rapid_mlx.hybrid_state_checkpoints import collect_checkpoints

    monkeypatch.setenv("RAPID_MLX_HYBRID_CHECKPOINT_STRIDE", "10")
    monkeypatch.setenv("RAPID_MLX_HYBRID_CHECKPOINT_MAX", "4")
    gen = _make_real_apc_generator(monkeypatch)
    model = _RecurrentRecordingModel()
    gen.model = model
    gen.language_model = model.language_model
    gen.prefill_step_size = 10
    request = _make_ids_request(40)
    request.full_prompt_token_ids = list(range(40))
    request.prefix_boundary = 30
    cache = [ArraysCache(1)]

    gen._run_vision_encoding(request, cache=cache)

    assert [seqlen for seqlen, _ in model.calls] == [10, 10, 10, 9, 1]
    # Chunk ends at 10/20/30/39: stride 10 records 10, 20, 30 (39 is too close).
    assert request.hybrid_checkpoints[0].positions == (10, 20, 30)
    (entry,) = _stored_entries(gen)
    assert entry.token_ids == tuple(range(30))
    holder = collect_checkpoints(entry.prompt_cache)[0]
    assert holder.positions == (10, 20, 30)
    assert holder.arrays_at(20)[0].tolist() == [[20.0, 20.0]]


def test_text_prefill_checkpoints_continue_from_a_resumed_snapshot(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache

    monkeypatch.setenv("RAPID_MLX_HYBRID_CHECKPOINT_STRIDE", "5")
    gen = _make_real_apc_generator(monkeypatch)
    model = _RecurrentRecordingModel()
    gen.model = model
    gen.language_model = model.language_model
    gen.prefill_step_size = 5
    request = _make_ids_request(20)
    request.full_prompt_token_ids = list(range(20))
    request.cached_tokens = 10
    request.input_ids = request.input_ids[10:]
    request.hybrid_checkpoints = None
    cache = [ArraysCache(1)]
    cache[0].cache = [mx.full((1, 2), 10.0)]

    gen._run_vision_encoding(request, cache=cache)

    # Positions are absolute prompt offsets: 10 (resumed) + 5 + 4 tokens, and
    # the recorded state is the one the model held at that position.
    holder = request.hybrid_checkpoints[0]
    assert holder.positions == (15,)
    assert holder.arrays_at(15)[0].tolist() == [[15.0, 15.0]]
    assert cache[0].cache[0].tolist() == [[20.0, 20.0]]


def test_exact_prefix_helpers_refuse_foreign_or_unmatched_entries(monkeypatch):
    """Every early exit the snapshot helpers take when mlx-vlm's exact store
    is absent, holds no matching entry, or the store itself declines."""
    gen = _make_real_apc_generator(monkeypatch)
    cache = gen._prefix_cache
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80])

    # A manager without an in-memory exact store is left alone.
    assert gen._exact_entries(object()) is None
    assert gen._stored_entry_checkpoints(object(), list(range(100)), 17) is None
    holders = [None, object()]
    gen._attach_stored_checkpoints(
        object(), list(range(100)), holders, extra_hash=17, prefix_len=100
    )

    # No entry for these tokens / this extra hash.
    lock, entries = gen._exact_entries(cache)
    assert gen._find_exact_entry(entries, list(range(50)), 17) is None
    assert gen._find_exact_entry(entries, list(range(100)), 18) is None
    assert gen._stored_entry_checkpoints(cache, list(range(50)), 17) is None
    gen._attach_stored_checkpoints(
        cache, list(range(50)), holders, extra_hash=17, prefix_len=50
    )
    assert (
        gen._snap_exact_text_prefix(cache, list(range(101)), 18, min_position=0) is None
    )
    (entry,) = _stored_entries(gen)
    assert len(entries) == 1

    # A store refusal (too short for mlx-vlm's minimum) attaches nothing.
    request = _make_ids_request(4)
    request.full_prompt_token_ids = [1, 2, 3, 4]
    request.hybrid_checkpoints = holders
    gen._store_exact_text_prefix(request, _hybrid_cache(4, state_tag=4.0), prefix_len=4)
    assert len(entries) == 1


def test_exact_prefix_snap_scans_whole_prefix_and_honours_min_position(monkeypatch):
    gen = _make_real_apc_generator(monkeypatch)
    cache = gen._prefix_cache
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80])

    # The stored entry is a strict prefix of the prompt: the fast full-slice
    # comparison finds the common prefix without a token walk.
    snapped = gen._snap_exact_text_prefix(cache, list(range(120)), 17, min_position=0)
    assert snapped is not None
    assert snapped[1] == 80
    # Nothing beyond min_position to gain: refused.
    assert (
        gen._snap_exact_text_prefix(cache, list(range(120)), 17, min_position=80)
        is None
    )
    assert (
        gen._snap_exact_text_prefix(cache, list(range(120)), 17, min_position=99)
        is None
    )
    # Diverges at 50: the common prefix itself is below min_position.
    diverged = list(range(50)) + [999] * 70
    assert gen._snap_exact_text_prefix(cache, diverged, 17, min_position=60) is None


def test_exact_prefix_snap_refuses_when_rewind_or_clone_fails(monkeypatch):
    import rapid_mlx.models.mlx_vlm_vendored.apc_adapters as adapters

    gen = _make_real_apc_generator(monkeypatch)
    cache = gen._prefix_cache
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80])
    full_ids = list(range(90)) + [999] * 10

    real_clone = adapters.clone_cache_entry
    monkeypatch.setattr(adapters, "clone_cache_entry", lambda *a, **k: None)
    assert gen._snap_exact_text_prefix(cache, full_ids, 17, min_position=0) is None
    monkeypatch.setattr(adapters, "clone_cache_entry", real_clone)

    monkeypatch.setattr(
        MLLMBatchGenerator, "_rewind_exact_entry", staticmethod(lambda *_: None)
    )
    assert gen._snap_exact_text_prefix(cache, full_ids, 17, min_position=0) is None


def test_exact_prefix_snap_uses_cache_owned_clone_without_upstream_apc(monkeypatch):
    """mlx-vlm 0.7.2 cache-owned snapshots remove the lazy APC helper."""
    import builtins

    gen = _make_real_apc_generator(monkeypatch)
    cache = gen._prefix_cache
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80])
    full_ids = list(range(90)) + [999] * 10
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "mlx_vlm.apc":
            raise ModuleNotFoundError(name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert gen._snap_exact_text_prefix(cache, full_ids, 17, min_position=0) is not None


def test_exact_prefix_snap_promotes_only_a_snapshot_that_served(monkeypatch):
    """LRU order must not move for a candidate whose rewind or clone failed."""
    import rapid_mlx.models.mlx_vlm_vendored.apc_adapters as adapters

    gen = _make_real_apc_generator(monkeypatch)
    cache = gen._prefix_cache
    _store_entry_with_checkpoints(gen, list(range(100)), [40, 80])
    _store_entry_with_checkpoints(gen, list(range(100, 200)), [])
    order_before = [e.token_ids[0] for e in _stored_entries(gen)]
    assert order_before == [0, 100]
    full_ids = list(range(90)) + [999] * 10

    real_clone = adapters.clone_cache_entry
    monkeypatch.setattr(adapters, "clone_cache_entry", lambda *a, **k: None)
    assert gen._snap_exact_text_prefix(cache, full_ids, 17, min_position=0) is None
    assert [e.token_ids[0] for e in _stored_entries(gen)] == [0, 100]
    monkeypatch.setattr(adapters, "clone_cache_entry", real_clone)

    snapped = gen._snap_exact_text_prefix(cache, full_ids, 17, min_position=0)
    assert snapped is not None and snapped[1] == 80
    assert [e.token_ids[0] for e in _stored_entries(gen)] == [100, 0]


def test_rewind_exact_entry_refuses_layers_it_cannot_rewind():
    from mlx_vlm.models.cache import KVCache

    rewind = MLLMBatchGenerator._rewind_exact_entry

    # Recurrent layer without a checkpoint at the position.
    cache = _hybrid_cache(100, state_tag=100.0)
    assert rewind(cache, 50) is None

    # Unknown / non-pageable layer.
    assert rewind([object()], 0) is None

    # A KV layer that is shorter than the requested position.
    assert rewind([cache[0]], 150) is None

    # A KV layer whose trim gives back fewer tokens than asked.
    stubborn = KVCache()
    stubborn.update_and_fetch(mx.zeros((1, 1, 100, 4)), mx.zeros((1, 1, 100, 4)))
    stubborn.trim = lambda n: 0
    assert rewind([stubborn], 50) is None


def test_lookup_marks_the_end_of_a_long_shared_prefix(monkeypatch):
    """A prompt that shares a long span with a stored entry it cannot resume
    from records where the shared span ends; a short one does not."""
    from rapid_mlx import mllm_batch_generator as module

    monkeypatch.setattr(module, "_SHARED_PREFIX_STORE_MIN_TOKENS", 50)
    gen = _make_real_apc_generator(monkeypatch)
    # Recurrent state without a checkpoint: the entry cannot be rewound.
    _store_entry_with_checkpoints(gen, list(range(100)), [])

    request = _make_ids_request(100)
    request.input_ids = mx.array(list(range(90)) + [999] * 10, dtype=mx.int32)
    assert gen._lookup_exact_text_prefix(request) is None
    assert request.shared_prefix_store_at == 90

    short = _make_ids_request(100)
    short.input_ids = mx.array(list(range(40)) + [999] * 60, dtype=mx.int32)
    assert gen._lookup_exact_text_prefix(short) is None
    assert short.shared_prefix_store_at == 0

    # A prompt wholly contained in the stored entry keeps a suffix to prefill.
    contained = _make_ids_request(80)
    assert gen._lookup_exact_text_prefix(contained) is None
    assert contained.shared_prefix_store_at == 79


def test_lookup_counts_only_what_a_restore_leaves_uncovered(monkeypatch):
    from rapid_mlx import mllm_batch_generator as module

    monkeypatch.setattr(module, "_SHARED_PREFIX_STORE_MIN_TOKENS", 50)
    gen = _make_real_apc_generator(monkeypatch)
    _store_entry_with_checkpoints(gen, list(range(100)), [80])

    # Resumes at the checkpoint at 80; the 10 tokens beyond it are too few.
    request = _make_ids_request(100)
    request.input_ids = mx.array(list(range(90)) + [999] * 10, dtype=mx.int32)
    assert gen._lookup_exact_text_prefix(request) is not None
    assert request.cached_tokens == 80
    assert request.shared_prefix_store_at == 0

    # An entry stored under other request semantics is not a shared prefix.
    gen._prefix_cache_extra_hash = 12345
    other = _make_ids_request(100)
    other.input_ids = mx.array(list(range(90)) + [999] * 10, dtype=mx.int32)
    assert gen._lookup_exact_text_prefix(other) is None
    assert other.shared_prefix_store_at == 0
    assert gen._longest_shared_prefix(object(), list(range(9)), 0) == 0


def test_text_prefill_stores_a_snapshot_where_the_shared_prefix_ends(monkeypatch):
    from mlx_vlm.models.cache import ArraysCache

    gen = _make_real_apc_generator(monkeypatch)
    model = _RecurrentRecordingModel()
    gen.model = model
    gen.language_model = model.language_model
    gen.prefill_step_size = 10
    request = _make_ids_request(60)
    request.full_prompt_token_ids = list(range(60))
    request.prefix_boundary = 50
    request.shared_prefix_store_at = 24
    cache = [ArraysCache(1)]

    gen._run_vision_encoding(request, cache=cache)

    # The chunk that would cross position 24 ends there; the rest is unchanged.
    assert [seqlen for seqlen, _ in model.calls] == [10, 10, 4, 10, 10, 6, 9, 1]
    stored = {entry.token_ids for entry in _stored_entries(gen)}
    assert stored == {tuple(range(24)), tuple(range(50))}

    # The next prompt with that shared span resumes from the new snapshot.
    follow = _make_ids_request(60)
    follow.input_ids = mx.array(list(range(24)) + [777] * 36, dtype=mx.int32)
    assert gen._lookup_exact_text_prefix(follow) is not None
    assert follow.cached_tokens == 24
    assert follow.shared_prefix_store_at == 0


def test_text_prefill_shared_prefix_position_alone_selects_the_chunked_path(
    monkeypatch,
):
    from mlx_vlm.models.cache import ArraysCache

    gen = _make_real_apc_generator(monkeypatch)
    model = _RecurrentRecordingModel()
    gen.model = model
    gen.language_model = model.language_model
    gen.prefill_step_size = 100
    # Resumed at 10 of 40 tokens; the shared span ends at 24, and the position
    # that coincides with the conversation boundary is stored once.
    request = _make_ids_request(40)
    request.full_prompt_token_ids = list(range(40))
    request.cached_tokens = 10
    request.input_ids = request.input_ids[10:]
    request.shared_prefix_store_at = 24
    cache = [ArraysCache(1)]
    cache[0].cache = [mx.full((1, 2), 10.0)]

    gen._run_vision_encoding(request, cache=cache)

    assert [seqlen for seqlen, _ in model.calls] == [14, 15, 1]
    # No caller boundary, so the prompt's own N-1 snapshot is stored as well.
    assert {e.token_ids for e in _stored_entries(gen)} == {
        tuple(range(24)),
        tuple(range(39)),
    }

    same = _make_ids_request(40)
    same.full_prompt_token_ids = list(range(40))
    same.prefix_boundary = 24
    same.shared_prefix_store_at = 24
    model.calls.clear()
    gen._run_vision_encoding(same, cache=[ArraysCache(1)])
    assert [seqlen for seqlen, _ in model.calls] == [24, 15, 1]


def _raw_prompt_prefill(gen, token_ids, *, hybrid=True, **fields):
    """Run one request with no message boundary through lookup + prefill, the
    way ``_process_prompts`` does, and return it with its forward shapes."""
    from mlx_vlm.models.cache import ArraysCache, KVCache

    request = _make_ids_request(len(token_ids))
    request.input_ids = mx.array(list(token_ids), dtype=mx.int32)
    for name, value in fields.items():
        # Prefill consumes ``extra_kwargs``; never share one dict across runs.
        setattr(request, name, dict(value) if isinstance(value, dict) else value)
    cache = gen._lookup_exact_text_prefix(request)
    if cache is None:
        cache = [ArraysCache(1)] if hybrid else [KVCache()]
    gen.model.calls.clear()
    gen._run_vision_encoding(request, cache=cache)
    return request, [seqlen for seqlen, _ in gen.model.calls]


def _raw_prompt_generator(monkeypatch):
    gen = _make_real_apc_generator(monkeypatch)
    gen.model = _RecurrentRecordingModel()
    gen.language_model = gen.model.language_model
    gen.prefill_step_size = 512
    return gen


def test_raw_prompt_repeat_reuses_an_n_minus_one_snapshot(monkeypatch):
    """#6115: a raw prompt carries no message boundary, so a non-trimmable
    cache snapshots it at N-1; an identical repeat and an extension both hit."""
    gen = _raw_prompt_generator(monkeypatch)
    prompt = list(range(60))

    first, shapes = _raw_prompt_prefill(gen, prompt)
    assert (first.cached_tokens, shapes) == (0, [59, 1])
    assert {e.token_ids for e in _stored_entries(gen)} == {tuple(range(59))}

    # Identical repeat: only the last token is forwarded, nothing new stored.
    repeat, shapes = _raw_prompt_prefill(gen, prompt)
    assert (repeat.cached_tokens, shapes) == (59, [1])
    assert len(_stored_entries(gen)) == 1

    # An extension resumes there and leaves its own N-1 snapshot behind.
    longer, shapes = _raw_prompt_prefill(gen, prompt + [900] * 20)
    assert (longer.cached_tokens, shapes) == (59, [20, 1])
    again, shapes = _raw_prompt_prefill(gen, prompt + [900] * 20)
    assert (again.cached_tokens, shapes) == (79, [1])

    # A prompt that merely shares a prefix is not an exact-prefix match.
    other, _ = _raw_prompt_prefill(gen, prompt[:30] + [7] * 30)
    assert other.cached_tokens == 0


@pytest.mark.parametrize(
    "hybrid,fields,stored",
    [
        # A caller-provided (chat) boundary is used as is.
        (True, {"prefix_boundary": 40}, [40]),
        (True, {"cache_persist": False}, []),
        (True, {"extra_kwargs": {"token_type_ids": mx.zeros((1, 60))}}, []),
        # Trimmable caches keep the single forward.
        (False, {}, []),
    ],
)
def test_raw_prompt_snapshot_keeps_existing_boundaries_and_opt_outs(
    monkeypatch, hybrid, fields, stored
):
    gen = _raw_prompt_generator(monkeypatch)
    for _ in range(2):
        request, shapes = _raw_prompt_prefill(
            gen, list(range(60)), hybrid=hybrid, **fields
        )
        assert sorted(len(e.token_ids) for e in _stored_entries(gen)) == stored
    assert request.cached_tokens == (stored[0] if stored else 0)
    assert shapes == ([20] if stored else [60])


def test_raw_prompt_snapshot_never_covers_an_image_request(monkeypatch):
    gen = _raw_prompt_generator(monkeypatch)
    for _ in range(2):
        request, shapes = _raw_prompt_prefill(
            gen, list(range(60)), pixel_values=mx.zeros((1, 3, 4, 4))
        )
        assert (request.cached_tokens, shapes) == (0, [60])
    assert _stored_entries(gen) == []


@pytest.mark.parametrize("metadata_key", ["mm_token_type_ids", "token_type_ids"])
@pytest.mark.parametrize("with_cache", [False, True])
def test_gemma4_unified_image_prefill_preserves_modality_metadata(
    metadata_key, with_cache
):
    """The unified wrapper drops token types; prefill must reach the LM directly."""
    from types import SimpleNamespace

    model = _RecordingModel()
    model.config = SimpleNamespace(model_type="gemma4_unified")
    embeds = mx.ones((1, 3, 4))
    per_layer = mx.ones((1, 3, 2, 4))
    model.get_input_embeddings = MagicMock(
        return_value=SimpleNamespace(
            to_dict=lambda: {
                "inputs_embeds": embeds,
                "per_layer_inputs": per_layer,
                "mask": None,
            }
        )
    )
    model.language_model = MagicMock(return_value=mx.zeros((1, 3, 8)))
    gen = _make_generator(model)
    gen.prefill_step_size = 1  # Must not split a bidirectional image span.
    metadata = mx.array([[0, 1, 1]])
    positions = mx.array([[[0, 0], [0, 1]]])
    pixels = mx.ones((1, 2, 4))
    request = _make_request(
        pixel_values=pixels,
        extra_kwargs={metadata_key: metadata, "image_position_ids": positions},
    )
    cache = [] if with_cache else None
    logits = gen._run_vision_encoding(request, cache=cache)

    assert logits.shape == (1, 3, 8)
    assert model.last_call_kwargs is None  # The lossy wrapper was bypassed.
    model.get_input_embeddings.assert_called_once()
    merge = model.get_input_embeddings.call_args.kwargs
    assert merge["pixel_values"] is pixels
    assert merge["image_position_ids"] is positions
    model.language_model.assert_called_once()
    call = model.language_model.call_args
    assert call.args[0].shape == (1, 3)
    assert call.kwargs[metadata_key] is metadata
    assert call.kwargs["inputs_embeds"] is embeds
    assert call.kwargs["per_layer_inputs"] is per_layer
    assert call.kwargs["cache"] is cache
    assert "pixel_values" not in call.kwargs
    assert "image_position_ids" not in call.kwargs
    assert request.vision_encoded and request.pixel_values is None
    assert request.extra_kwargs == {}


def test_gemma4_unified_text_keeps_wrapper_path():
    from types import SimpleNamespace

    model = _RecordingModel()
    model.config = SimpleNamespace(model_type="gemma4_unified")
    model.get_input_embeddings = MagicMock()
    gen = _make_generator(model)
    gen._run_vision_encoding(_make_request(pixel_values=None))
    assert model.last_call_kwargs == {"pixel_values": None}
    model.get_input_embeddings.assert_not_called()


@pytest.mark.parametrize("metadata_key", ["mm_token_type_ids", "token_type_ids"])
def test_gemma4_unified_prefill_uses_bidirectional_image_attention(
    monkeypatch, metadata_key
):
    """Exercise real attention masks: future pixels attend, future text does not."""
    from types import SimpleNamespace

    from rapid_mlx.models.gemma4_vendored.config import TextConfig
    from rapid_mlx.models.gemma4_vendored.language import LanguageModel

    config = TextConfig(
        hidden_size=16,
        num_hidden_layers=2,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        global_head_dim=8,
        vocab_size=16,
        vocab_size_per_layer_input=16,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        use_bidirectional_attention="vision",
        layer_types=["sliding_attention", "full_attention"],
    )
    lm = LanguageModel(config)
    ids = mx.array([[2, 3, 4, 5, 6]])
    types = mx.array([[0, 1, 1, 0, 0]])
    embeddings = lm.model.embed_tokens(ids) * lm.model.embed_scale
    observed = []
    original = type(lm.model)._make_masks

    def record_masks(self, h, cache, mm_token_type_ids=None):
        masks = original(self, h, cache, mm_token_type_ids)
        observed.extend(masks)
        return masks

    monkeypatch.setattr(type(lm.model), "_make_masks", record_masks)
    wrapper = _RecordingModel()
    wrapper.config = SimpleNamespace(model_type="gemma4_unified")
    wrapper.language_model = lm
    wrapper.get_input_embeddings = MagicMock(
        return_value=SimpleNamespace(
            to_dict=lambda: {"inputs_embeds": embeddings, "per_layer_inputs": None}
        )
    )
    generator = _make_generator(wrapper)
    generator.prefill_step_size = 1
    request = _make_request(
        pixel_values=mx.ones((1, 2, 4)),
        extra_kwargs={metadata_key: types},
    )
    request.input_ids = ids
    output = generator._run_vision_encoding(request, cache=lm.make_cache())
    mx.eval(output)

    assert output.shape == (1, 5, 16)
    assert len(observed) == 2
    for mask in observed:
        assert bool(mask[..., 1, 2].item())  # Same-image future token.
        assert not bool(mask[..., 0, 1].item())  # Text stays causal.
        assert not bool(mask[..., 1, 3].item())  # No access to future text.
    assert wrapper.last_call_kwargs is None


def test_image_prefill_cleanup_preserves_cached_modality_metadata(tmp_path):
    from types import SimpleNamespace

    from rapid_mlx.vision_embedding_cache import VisionEmbeddingCache

    model = _RecordingModel()
    model.config = SimpleNamespace(model_type="gemma4_unified")
    model.get_input_embeddings = MagicMock(
        return_value=SimpleNamespace(
            to_dict=lambda: {"inputs_embeds": mx.ones((1, 3, 4))}
        )
    )
    model.language_model = MagicMock(return_value=mx.zeros((1, 3, 8)))
    generator = _make_generator(model)
    pixels = mx.ones((1, 2, 4))
    types = mx.array([[0, 1, 1]])
    positions = mx.array([[[0, 0], [0, 1]]])
    cold = _make_request(
        pixel_values=pixels,
        extra_kwargs={"mm_token_type_ids": types, "image_position_ids": positions},
    )
    image = tmp_path / "image.png"
    image.write_bytes(b"cache-key-image-content")
    images = [str(image)]
    cache = VisionEmbeddingCache()
    cache.set_pixel_cache(
        images, cold.prompt, pixels, cold.input_ids, extra_kwargs=cold.extra_kwargs
    )
    generator._run_vision_encoding(cold)
    assert cold.extra_kwargs == {}
    cached = cache.get_pixel_cache(images, cold.prompt)
    assert cached.extra_kwargs["mm_token_type_ids"] is types
    assert cached.extra_kwargs["image_position_ids"] is positions
    warm = _make_request(
        pixel_values=cached.pixel_values, extra_kwargs=dict(cached.extra_kwargs)
    )
    generator._run_vision_encoding(warm)
    assert model.language_model.call_count == 2
    assert model.language_model.call_args.kwargs["mm_token_type_ids"] is types
    assert cached.extra_kwargs["mm_token_type_ids"] is types


def test_text_prefill_returns_executor_between_materialized_chunks():
    """A queued model peer runs before the long prompt's second chunk."""
    from concurrent.futures import ThreadPoolExecutor

    model = _ChunkRecordingModel()
    gen = _make_bare_generator(512, model)
    cache = [_FakeCache()]
    request = _make_ids_request(1500)
    steps = gen._vision_encoding_steps(request, cache)
    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(next, steps).result() is None
        assert executor.submit(lambda: cache[0].tokens_seen).result() == 512
        assert cache[0].state_reads == 1
        assert not request.vision_encoded
        executor.submit(next, steps).result()
        assert cache[0].tokens_seen == 1024
        executor.submit(next, steps).result()
        with pytest.raises(StopIteration) as done:
            executor.submit(next, steps).result()
    assert done.value.value.shape == (1, 1, model.vocab)
    assert [n for n, _ in model.calls] == [512, 512, 475, 1]
    assert cache[0].tokens_seen == 1500
    assert request.vision_encoded


@pytest.mark.parametrize("kind", ["media", "partial_mask", "extra_kwargs", "short"])
def test_cooperative_encoding_keeps_indivisible_inputs(kind):
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(512, model)
    request = _make_ids_request(100 if kind == "short" else 1500)
    if kind == "media":
        request.pixel_values = mx.zeros((1, 2))
    elif kind == "partial_mask":
        request.attention_mask = mx.concatenate([mx.ones((1499,)), mx.zeros((1,))])
    elif kind == "extra_kwargs":
        request.extra_kwargs = {"token_type_ids": mx.zeros((1, 1500))}
    with pytest.raises(StopIteration):
        next(gen._vision_encoding_steps(request, [_FakeCache()]))
    assert len(model.calls) == 1
    assert model.calls[0][0] == (100 if kind == "short" else 1500)


def test_suspended_text_prefill_keeps_checkpoint_boundaries():
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(512, model)
    request = _make_ids_request(1500)
    request.prefix_boundary = 600
    request.shared_prefix_store_at = 900
    checkpoints, stores = [], []
    gen._record_text_prefill_checkpoint = lambda req, cache, pos: checkpoints.append(
        pos
    )
    gen._store_exact_text_prefix = lambda req, cache, prefix_len: stores.append(
        prefix_len
    )
    steps = gen._vision_encoding_steps(request, [_FakeCache()])
    for expected in (512, 600, 900, 1412, 1499):
        next(steps)
        assert checkpoints[-1] == expected
    with pytest.raises(StopIteration):
        next(steps)
    assert stores == [600, 900]
    assert [n for n, _ in model.calls] == [512, 88, 300, 512, 87, 1]


def _suspended_generator():
    gen = MLLMBatchGenerator.__new__(MLLMBatchGenerator)
    gen.active_batch = None
    gen.completion_batch_size = 1
    gen.cooperative_prefill = True
    gen._prefill_step_lock = threading.RLock()
    gen._prefill_close_requested = threading.Event()
    from rapid_mlx.mllm_batch_generator import MLLMBatchStats

    gen._stats = MLLMBatchStats()
    gen.unprocessed_requests = [_make_ids_request(1500)]
    gen._pending_prefill = None
    return gen


def test_remove_closes_suspended_prefill_without_finishing_prompt():
    gen = _suspended_generator()
    model = _ChunkRecordingModel()
    gen.model, gen.language_model, gen.prefill_step_size = (
        model,
        model.language_model,
        512,
    )
    request = gen.unprocessed_requests[0]
    steps = gen._vision_encoding_steps(request, [_FakeCache()])
    gen._process_prompt_steps = lambda requests, cooperative: steps
    assert gen._next() == []
    gen.remove([999])
    assert gen._pending_prefill is not None
    gen.remove([request.uid])
    assert gen._pending_prefill is None
    assert not gen.has_pending()
    assert not request.vision_encoded
    with pytest.raises(StopIteration):
        next(steps)
    assert len(model.calls) == 1


def test_prefill_exception_drops_suspended_state():
    gen = _suspended_generator()
    released = []

    def fail(requests, cooperative):
        try:
            yield
            raise RuntimeError("chunk failed")
        finally:
            released.append(True)

    gen._process_prompt_steps = fail
    assert gen._next() == []
    with pytest.raises(RuntimeError, match="chunk failed"):
        gen._next()
    assert gen._pending_prefill is None
    assert released == [True]
    gen.remove([0])
    assert not gen.has_pending()


def test_close_releases_suspended_prefill():
    gen = _suspended_generator()
    released = []

    def pending(requests, cooperative):
        try:
            yield
        finally:
            released.append(True)

    gen._process_prompt_steps = pending
    gen._old_wired_limit = None
    gen._next()
    gen.close()
    assert gen._pending_prefill is None
    assert released == [True]


def test_close_request_during_step_lock_release_is_not_lost():
    before_unlock, release, cleaned = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    class ExitBarrier:
        def __init__(self):
            self.lock = threading.RLock()

        def acquire(self, **kwargs):
            return self.lock.acquire(**kwargs)

        def release(self):
            self.lock.release()

        def __enter__(self):
            self.lock.acquire()

        def __exit__(self, *args):
            try:
                before_unlock.set()
                assert release.wait(timeout=5)
            finally:
                self.lock.release()

    gen = _suspended_generator()
    gen._old_wired_limit = None
    gen._prefill_step_lock = ExitBarrier()

    def pending(requests, cooperative):
        try:
            yield
        finally:
            cleaned.set()

    gen._process_prompt_steps = pending
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        step = executor.submit(gen._next)
        try:
            assert before_unlock.wait(timeout=2)
            gen.close()
            assert not cleaned.is_set()
        finally:
            release.set()
        assert step.result(timeout=2) == []
    assert cleaned.is_set()
    assert gen._pending_prefill is None


def test_public_next_enters_and_exits_stream_on_every_prefill_resume(monkeypatch):
    from contextlib import contextmanager

    gen = _suspended_generator()
    gen._old_wired_limit = None
    gen._stream = object()
    events = []
    in_stream = False

    @contextmanager
    def stream(selected):
        nonlocal in_stream
        assert selected is gen._stream
        assert not in_stream
        in_stream = True
        events.append("enter")
        try:
            yield
        finally:
            in_stream = False
            events.append("exit")

    def pending(requests, cooperative):
        for _ in range(2):
            assert in_stream
            events.append("forward")
            yield

    monkeypatch.setattr(mx, "stream", stream)
    gen._process_prompt_steps = pending
    for _ in range(2):
        assert gen.next() == []
        assert not in_stream
    assert events == ["enter", "forward", "exit"] * 2
    gen.close()


def test_scheduler_abort_defers_removal_until_executing_chunk_returns(monkeypatch):
    from types import SimpleNamespace

    from rapid_mlx.mllm_scheduler import MLLMScheduler

    started, release, cleaned = threading.Event(), threading.Event(), threading.Event()
    gen = _suspended_generator()
    gen._old_wired_limit = None
    request = gen.unprocessed_requests[0]
    worker_threads, removal_threads = [], []

    def pending(requests, cooperative):
        try:
            worker_threads.append(threading.get_ident())
            started.set()
            assert release.wait(timeout=5)
            yield
            raise AssertionError("cancelled prompt must not resume")
        finally:
            cleaned.set()

    gen._process_prompt_steps = pending
    original_remove = gen.remove

    def remove(uids):
        removal_threads.append(threading.get_ident())
        return original_remove(uids)

    monkeypatch.setattr(gen, "remove", remove)
    monkeypatch.setattr(mx, "clear_cache", lambda: None)
    scheduler = MLLMScheduler(
        SimpleNamespace(config=SimpleNamespace(eos_token_id=2)),
        SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2)),
    )
    scheduler.batch_generator = gen
    scheduler.request_id_to_uid[request.request_id] = request.uid
    scheduler.uid_to_request_id[request.uid] = request.request_id
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        step = executor.submit(gen._next)
        try:
            assert started.wait(timeout=2)
            # Event-loop cancellation uses the thread-safe scheduler API;
            # generator.remove() is a step-thread operation, unlike close().
            assert scheduler.abort_request(request.request_id)
            assert removal_threads == []
            assert not cleaned.is_set()
        finally:
            release.set()
        assert step.result(timeout=2) == []
        executor.submit(scheduler._process_pending_aborts).result(timeout=2)
    assert removal_threads == worker_threads
    assert cleaned.is_set()
    assert gen._pending_prefill is None
    assert not gen.has_pending()
    assert not scheduler._pending_abort_ids
    gen.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_chunk", [False, True])
async def test_stop_defers_executing_prefill_cleanup_on_borrowed_executor(
    monkeypatch, fail_chunk
):
    import asyncio
    from types import SimpleNamespace

    from rapid_mlx.mllm_scheduler import MLLMScheduler

    started, release, cleaned = threading.Event(), threading.Event(), threading.Event()
    gen = _suspended_generator()
    gen._old_wired_limit = 1234
    gen._stream = object()
    resets, worker_threads = [], []
    monkeypatch.setattr(mx, "synchronize", lambda stream: None)
    monkeypatch.setattr(
        mx,
        "set_wired_limit",
        lambda value: resets.append((value, threading.get_ident())),
    )

    def held_prefill(requests, cooperative):
        try:
            worker_threads.append(threading.get_ident())
            started.set()
            assert release.wait(timeout=5)
            if fail_chunk:
                raise RuntimeError("held chunk failed")
            yield
        finally:
            cleaned.set()

    gen._process_prompt_steps = held_prefill
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        scheduler = MLLMScheduler(
            SimpleNamespace(config=SimpleNamespace(eos_token_id=2)),
            SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=2)),
            step_executor=executor,
        )
        scheduler.batch_generator = gen
        scheduler.has_requests = lambda: True
        scheduler._step_no_queue = gen._next
        try:
            await scheduler.start()
            assert await asyncio.to_thread(started.wait, 2)
            # The worker stays blocked: stop must neither wait for it nor
            # close an executing generator/reset its wired limit.
            await asyncio.wait_for(scheduler.stop(), timeout=1)
            assert scheduler.batch_generator is None
            assert gen._pending_prefill is not None
            assert not cleaned.is_set()
            assert resets == []
        finally:
            release.set()
            await scheduler.stop()
        # A barrier on the borrowed executor proves cleanup completed on its
        # owner thread before subsequent work, including when the chunk raises.
        assert (
            executor.submit(lambda: "still usable").result(timeout=2) == "still usable"
        )
    assert cleaned.is_set()
    assert gen._pending_prefill is None
    assert gen._old_wired_limit is None
    assert resets == [(1234, worker_threads[0])]
    gen.close()
    assert gen._next() == []
    assert resets == [(1234, worker_threads[0])]


def test_short_cache_boundary_split_does_not_yield_executor():
    model = _ChunkRecordingModel()
    gen = _make_bare_generator(512, model)
    request = _make_ids_request(100)
    request.prefix_boundary = 50
    request.shared_prefix_store_at = 75
    stores = []
    gen._store_exact_text_prefix = lambda req, cache, prefix_len: stores.append(
        prefix_len
    )
    cache = [_FakeCache()]
    with pytest.raises(StopIteration) as done:
        next(gen._vision_encoding_steps(request, cache))
    assert done.value.value.shape == (1, 1, model.vocab)
    assert [n for n, _ in model.calls] == [50, 25, 24, 1]
    assert stores == [50, 75]
    assert cache[0].tokens_seen == 100
    assert request.vision_encoded


@pytest.mark.parametrize(
    "threshold,length,cached,recurrent,shapes,stores_expected",
    [
        (0, 73, 0, True, [58, 14, 1], [58]),
        (128, 73, 0, True, [73], []),
        (128, 128, 0, True, [58, 69, 1], [58]),
        (128, 200, 150, True, [50], []),
        (128, 73, 0, False, [58, 14, 1], [58]),
    ],
)
def test_mllm_text_prefix_boundary_threshold(
    monkeypatch, threshold, length, cached, recurrent, shapes, stores_expected
):
    from mlx_vlm.models.cache import ArraysCache, KVCache

    monkeypatch.setenv("RAPID_MLX_PREFIX_BOUNDARY_MIN_TOKENS", str(threshold))
    model = _RecurrentRecordingModel()
    gen = _make_bare_generator(512, model)
    request = _make_ids_request(length)
    request.cached_tokens = cached
    request.input_ids = request.input_ids[cached:]
    request.prefix_boundary = 58 if not cached else 175
    stores = []
    gen._store_exact_text_prefix = lambda req, cache, prefix_len: stores.append(
        prefix_len
    )
    cache = [ArraysCache(1)] if recurrent else [KVCache()]
    gen._run_vision_encoding(request, cache=cache)
    assert [n for n, _ in model.calls] == shapes
    assert stores == stores_expected
    assert request.prefix_boundary == (58 if not cached else 175)


def test_storing_a_turn_drops_older_turns_of_the_same_conversation(monkeypatch):
    gen = _make_real_apc_generator(monkeypatch)
    for turn in range(1, 7):
        _store_entry_with_checkpoints(gen, list(range(turn * 20)), [])

    # The first turn (new chats with the same system prompt), the two turns
    # before the newest (edits and retries), and the newest.
    assert [len(e.token_ids) for e in _stored_entries(gen)] == [20, 80, 100, 120]


def test_superseded_cleanup_keeps_shared_prefixes_and_other_conversations(monkeypatch):
    gen = _make_real_apc_generator(monkeypatch)
    shared = list(range(30))
    chat_a = shared + list(range(1000, 1050))
    chat_b = shared + list(range(2000, 2020))
    _store_entry_with_checkpoints(gen, shared[:20], [])
    _store_entry_with_checkpoints(gen, shared, [])
    _store_entry_with_checkpoints(gen, chat_b, [])
    for length in (40, 50, 60, 80):
        _store_entry_with_checkpoints(gen, chat_a[:length], [])

    stored = [list(e.token_ids) for e in _stored_entries(gen)]
    assert shared in stored
    assert chat_b in stored
    assert chat_a[:40] not in stored
    assert [chat_a[:n] in stored for n in (50, 60, 80)] == [True] * 3
