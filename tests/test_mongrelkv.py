# SPDX-License-Identifier: Apache-2.0
"""Integration and fail-closed security tests for MongrelKV in Rapid-MLX."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytestmark = pytest.mark.requires_mlx

mx = pytest.importorskip("mlx.core")
_mlx_lm_models = pytest.importorskip("mlx_lm.models")
gemma4_text = pytest.importorskip("mlx_lm.models.gemma4_text")
nemotron_h = pytest.importorskip("mlx_lm.models.nemotron_h")
qwen4_exp = pytest.importorskip("mlx_lm.models.qwen4_exp")
_mlx_cache = pytest.importorskip("mlx_lm.models.cache")
ArraysCache = _mlx_cache.ArraysCache
CacheList = _mlx_cache.CacheList
KVCache = _mlx_cache.KVCache
RotatingKVCache = _mlx_cache.RotatingKVCache
_mk = pytest.importorskip("mongrelkv")
canonical_mlx_hydrate = pytest.importorskip("mongrelkv_mlx.hydrate")

from mongrelkv import (
    BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V2,
    CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    CascadeAttnLayer,
    CascadeHeader,
    CascadeKvType,
    CascadeMambaLayer,
    CascadeStatePage,
    HybridEnvelope,
    HybridRecurrentQuant,
    KvQuantKind,
    MongrelKVCompatibilityError,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4KvType,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    compute_crc32,
    compute_sha256_hex,
    compute_system_prompt_sha256,
    encode_chsp,
    encode_hybrid_kv_tensor,
    encode_mhsp,
    encode_mkkv_v1,
    encode_mkkv_v2,
    load_mongrelkv_page,
    parse_chsp,
    parse_mhsp,
    parse_mkkv,
    rebase_partial_rope_keys,
    run_conformance_suite,
    sign_manifest_hmac,
)

import rapid_mlx.mongrelkv as rapid_mk
from rapid_mlx.api.models import MongrelKVRequestOptions
from rapid_mlx.cli_parser import build_parser
from rapid_mlx.config import reset_config
from rapid_mlx.engine.base import GenerationOutput
from rapid_mlx.request import Request, SamplingParams
from rapid_mlx.response_cache import (
    configure_response_cache,
    reset_response_cache_for_tests,
)
from rapid_mlx.routes.anthropic import router as anthropic_router
from rapid_mlx.routes.chat import router as chat_router
from rapid_mlx.routes.completions import router as completions_router
from rapid_mlx.routes.responses import router as responses_router
from rapid_mlx.scheduler import Scheduler, SchedulerConfig


def _fp(seed: int) -> bytes:
    return bytes([seed & 0xFF]) * 32


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _resolve_conformance_dir() -> Path | None:
    env_dir = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.append(repo_root.parent / "mongrelkv" / "conformance")
    for cand in candidates:
        if (cand / "vectors.json").is_file():
            return cand
    return None


def _make_bolt_gemma4_model() -> gemma4_text.Model:
    mx.random.seed(17)
    layer_types = [
        "full_attention" if i in (5, 11, 17, 23) else "sliding_attention"
        for i in range(24)
    ]
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=64,
        num_hidden_layers=24,
        intermediate_size=128,
        num_attention_heads=4,
        head_dim=32,
        global_head_dim=64,
        global_partial_rotary_factor=0.25,
        rms_norm_eps=1e-6,
        vocab_size=128,
        vocab_size_per_layer_input=128,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        num_kv_shared_layers=0,
        pad_token_id=0,
        hidden_size_per_layer_input=0,
        rope_traditional=False,
        partial_rotary_factor=1.0,
        rope_parameters={
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
            },
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
        sliding_window=8,
        sliding_window_pattern=6,
        max_position_embeddings=256,
        attention_k_eq_v=False,
        final_logit_softcapping=30.0,
        use_double_wide_mlp=False,
        enable_moe_block=False,
        num_experts=0,
        top_k_experts=0,
        moe_intermediate_size=0,
        layer_types=layer_types,
        tie_word_embeddings=True,
    )
    model = gemma4_text.Model(args)
    mx.eval(model.parameters())
    return model


def _capture_bolt_mkkv_v2(model: gemma4_text.Model, tokens: list[int]) -> bytes:
    cache = model.make_cache()
    _ = model(mx.array([tokens], dtype=mx.int32), cache=cache)
    layers_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    layer_quants: dict[int, KvQuantKind] = {}
    for lid in (5, 11, 17, 23):
        k_mx = cache[lid].keys[:, :, : len(tokens), :]
        v_mx = cache[lid].values[:, :, : len(tokens), :]
        mx.eval(k_mx, v_mx)
        k_np = np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2))
        v_np = np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2))
        layers_kv[lid] = (k_np, v_np)
        layer_quants[lid] = KvQuantKind.INT8_G32 if lid == 23 else KvQuantKind.INT4_G32
    return encode_mkkv_v2(
        scope="fa_5_11_17_23",
        n_tokens=len(tokens),
        layers_kv=layers_kv,
        layer_quants=layer_quants,
        n_kv_heads=2,
    )


def _make_cascade_nemotron_model() -> nemotron_h.Model:
    mx.random.seed(23)
    args = nemotron_h.ModelArgs(
        model_type="nemotron_h",
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        max_position_embeddings=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=False,
        mamba_num_heads=4,
        mamba_head_dim=16,
        mamba_proj_bias=False,
        ssm_state_size=16,
        conv_kernel=4,
        n_groups=2,
        mlp_bias=False,
        layer_norm_epsilon=1e-5,
        use_bias=False,
        use_conv_bias=True,
        hybrid_override_pattern="MM*",
        num_hidden_layers=3,
        head_dim=16,
    )
    model = nemotron_h.Model(args)
    mx.eval(model.parameters())
    return model


def _capture_cascade_chsp(
    model: nemotron_h.Model,
    tokens: list[int],
    rq: HybridRecurrentQuant = HybridRecurrentQuant.FP32,
) -> bytes:
    cache = model.make_cache()
    _ = model(mx.array([tokens], dtype=mx.int32), cache=cache)
    mamba_layers: list[CascadeMambaLayer] = []
    attn_layers: list[CascadeAttnLayer] = []
    for entry in cache:
        if isinstance(entry, ArraysCache):
            mx.eval(entry[0], entry[1])
            mamba_layers.append(
                CascadeMambaLayer(
                    conv_state=np.asarray(entry[0][0], dtype=np.float32),
                    ssm_state=np.asarray(entry[1][0], dtype=np.float32),
                )
            )
        elif isinstance(entry, KVCache):
            k_mx = entry.keys[:, :, : len(tokens), :]
            v_mx = entry.values[:, :, : len(tokens), :]
            mx.eval(k_mx, v_mx)
            k_np = np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2))
            v_np = np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2))
            attn_layers.append(
                CascadeAttnLayer(
                    k_bytes=encode_hybrid_kv_tensor(k_np, CascadeKvType.F16),
                    v_bytes=encode_hybrid_kv_tensor(v_np, CascadeKvType.F16),
                )
            )
    hdr = CascadeHeader(
        hidden=64,
        n_mamba=2,
        n_attn=1,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        rope_dim=0,
        ssm_conv_kernel=4,
        ssm_inner_size=64,
        ssm_n_groups=2,
        ssm_state_size=16,
        ssm_n_heads=4,
        ssm_head_dim=16,
        kv_type=CascadeKvType.F16,
        last_hidden_valid=1,
        position_contract=b"pure_nope_v1",
        layer_pattern=b"MM*",
    )
    page = CascadeStatePage(
        envelope=HybridEnvelope(
            magic=CHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES + 128,
            payload_bytes=0,
            n_pos=len(tokens),
            tmax=64,
            model_fingerprint=_fp(0x11),
            tokenizer_fingerprint=_fp(0x22),
            adapter_fingerprint=_fp(0x33),
            prefix_token_sha256=hashlib.sha256(
                np.asarray(tokens, dtype="<i4").tobytes()
            ).digest(),
        ),
        header=hdr,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=np.zeros((64,), dtype=np.float32),
    )
    return encode_chsp(page, quant=rq)


def _make_qwen4_model() -> qwen4_exp.Model:
    mx.random.seed(29)
    args = qwen4_exp.ModelArgs(
        model_type="qwen4_exp",
        text_config={
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5,
                "rope_type": "default",
            },
            "eos_token_id": 63,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "hc_count": 2,
            "hc_lowrank": 8,
            "indexer_n_heads": 2,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 16,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 2,
            "ngram_vocab_size_base": 64,
            "ple_embed_dim": 16,
            "ple_layer_ids": [0],
            "ple_conv_kernel_size": 3,
            "seed": 7,
            "layer_types": ["linear_attention", "full_attention"],
            "full_attention_interval": 2,
            "output_gate_type": "scalar",
            "hidden_act": "silu",
            "tie_word_embeddings": True,
            "sparse_attention": False,
        },
    )
    model = qwen4_exp.Model(args)
    mx.eval(model.parameters())
    return model


def _capture_qwen4_mhsp(
    model: qwen4_exp.Model,
    tokens: list[int],
    rq: HybridRecurrentQuant = HybridRecurrentQuant.FP32,
) -> bytes:
    cache = model.make_cache()
    _ = model(mx.array([tokens], dtype=mx.int32), cache=cache)
    n_pos = len(tokens)
    tcfg = model.args.text
    layers: list[Qwen4LayerState] = []
    ple_conv_np = np.zeros(
        (
            tcfg.ple_conv_kernel_size - 1,
            tcfg.ngram_size,
            tcfg.hc_count,
            tcfg.hidden_size,
        ),
        dtype=np.float32,
    )

    for lid, entry in enumerate(cache):
        if isinstance(entry, ArraysCache):
            mx.eval(*[a for a in entry.cache if a is not None])
            conv_np = np.asarray(entry[0][0], dtype=np.float32)
            gdn_np = np.asarray(entry[1][0], dtype=np.float32)
            if len(entry.cache) >= 4 and entry[2] is not None:
                ple_conv_np = np.asarray(entry[2][0], dtype=np.float32).reshape(
                    tcfg.ple_conv_kernel_size - 1,
                    tcfg.ngram_size,
                    tcfg.hc_count,
                    tcfg.hidden_size,
                )
            layers.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=1,
                        presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                        pool_stride=1,
                        n_pool=n_pos,
                    ),
                    gdn=Qwen4GdnState(conv_state=conv_np, state=gdn_np),
                )
            )
        elif isinstance(entry, CacheList):
            kv_c = entry[0]
            idx_c = entry[1]
            k_mx = kv_c.keys[:, :, :n_pos, :]
            v_mx = kv_c.values[:, :, :n_pos, :]
            ik_mx = idx_c.keys[:, :, :n_pos, :]
            iv_mx = idx_c.values[:, :, :n_pos, :]
            mx.eval(k_mx, v_mx, ik_mx, iv_mx)
            k_np = np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2))
            v_np = np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2))
            raw_ik = np.asarray(ik_mx, dtype=np.float32)[0, 0]
            raw_iv = np.asarray(iv_mx, dtype=np.float32)[0, 0]
            ring = np.zeros(
                (MHSP_INDEXER_RING_ENTRIES, tcfg.indexer_head_dim), dtype=np.float32
            )
            for p in range(max(0, n_pos - MHSP_INDEXER_RING_ENTRIES), n_pos):
                ring[p & (MHSP_INDEXER_RING_ENTRIES - 1)] = raw_ik[p]
            stride = tcfg.indexer_compress_ratio
            n_pool = n_pos // stride
            pooled = np.zeros((n_pool, tcfg.indexer_head_dim), dtype=np.float32)
            for b in range(n_pool):
                pooled[b] = raw_iv[(b + 1) * stride - 1]
            layers.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=2,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=stride,
                        n_pool=n_pool,
                    ),
                    k_bytes=encode_hybrid_kv_tensor(k_np, Qwen4KvType.F16),
                    v_bytes=encode_hybrid_kv_tensor(v_np, Qwen4KvType.F16),
                    indexer=Qwen4IndexerState(ring=ring, pooled_keys=pooled),
                )
            )

    hdr = Qwen4Header(
        hidden=tcfg.hidden_size,
        n_layers=tcfg.num_hidden_layers,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=tcfg.num_key_value_heads,
        head_dim=tcfg.head_dim,
        idx_hd=tcfg.indexer_head_dim,
        idx_kpool=tcfg.indexer_compress_ratio,
        ple_index=0,
        hc=tcfg.hc_count,
        gdn_nk=tcfg.linear_num_key_heads,
        gdn_nv=tcfg.linear_num_value_heads,
        gdn_dk=tcfg.linear_key_head_dim,
        gdn_dv=tcfg.linear_value_head_dim,
        gdn_dconv=tcfg.linear_conv_kernel_dim,
        ple_conv_k=tcfg.ple_conv_kernel_size,
        ple_ngram=tcfg.ngram_size,
        vocab=tcfg.vocab_size,
        kv_type=Qwen4KvType.F16,
        has_mtp=0,
    )
    page = Qwen4StatePage(
        envelope=HybridEnvelope(
            magic=MHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES + 76,
            payload_bytes=0,
            n_pos=n_pos,
            tmax=64,
            model_fingerprint=_fp(0x11),
            tokenizer_fingerprint=_fp(0x22),
            adapter_fingerprint=_fp(0x33),
            prefix_token_sha256=hashlib.sha256(
                np.asarray(tokens, dtype="<i4").tobytes()
            ).digest(),
        ),
        header=hdr,
        layers=tuple(layers),
        ple_conv=ple_conv_np,
        tok_hist=np.asarray(tokens, dtype=np.int32),
        last_h_nextn=np.zeros((tcfg.hc_count, tcfg.hidden_size), dtype=np.float32),
    )
    return encode_mhsp(page, quant=rq)


class _FakeTokenizer:
    eos_token_ids = {127}
    eos_token_id = 127
    eos_token = "</s>"
    has_tool_calling = False
    detokenizer = None

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        words = text.split() or ["x"]
        return [10 + (abs(hash(w)) % 40) for w in words]

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"tok{t}" for t in tokens)


class _RecordingEngine:
    preserve_native_tool_format = False
    is_mllm = False
    supports_guided_generation = False
    supports_tool_calls = True
    model_type = "gemma4_text"

    def __init__(self, model: Any, model_dir: Path, scheduler: Any = None):
        self.model = model
        self._model = model
        self.model_name = str(model_dir)
        self._model_name = str(model_dir)
        self.tokenizer = _FakeTokenizer()
        self.scheduler = scheduler
        self.calls: list[dict[str, Any]] = []
        self._counter = 0

    def build_prompt(
        self,
        messages: list[dict[str, Any]],
        tools=None,
        enable_thinking=None,
        chat_template_kwargs=None,
        **kwargs,
    ) -> str:
        return " ".join(str(m.get("content", "")) for m in messages)

    async def chat(self, messages, **kwargs) -> GenerationOutput:
        self._counter += 1
        self.calls.append(
            {"kind": "chat", "messages": messages, "kwargs": dict(kwargs)}
        )
        txt = f"reply-{self._counter}"
        return GenerationOutput(
            text=txt,
            raw_text=txt,
            tokens=[1, 2],
            prompt_tokens=6,
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
        )

    async def stream_chat(self, messages, **kwargs):
        self._counter += 1
        self.calls.append(
            {"kind": "stream_chat", "messages": messages, "kwargs": dict(kwargs)}
        )
        txt = f"stream-{self._counter}"
        yield GenerationOutput(
            text=txt,
            new_text=txt,
            raw_text=txt,
            tokens=[1],
            prompt_tokens=6,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    async def generate(self, prompt, **kwargs) -> GenerationOutput:
        self._counter += 1
        self.calls.append(
            {"kind": "generate", "prompt": prompt, "kwargs": dict(kwargs)}
        )
        txt = f"comp-{self._counter}"
        return GenerationOutput(
            text=txt,
            raw_text=txt,
            tokens=[1, 2],
            prompt_tokens=6,
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
        )

    async def stream_generate(self, prompt, **kwargs):
        self._counter += 1
        self.calls.append(
            {"kind": "stream_generate", "prompt": prompt, "kwargs": dict(kwargs)}
        )
        txt = f"scomp-{self._counter}"
        yield GenerationOutput(
            text=txt,
            new_text=txt,
            raw_text=txt,
            tokens=[1],
            prompt_tokens=6,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )


class TestRapidMLXMongrelKV(unittest.TestCase):
    def tearDown(self) -> None:
        reset_response_cache_for_tests()
        reset_config()

    def test_consumes_canonical_mongrelkv_and_passes_conformance(self) -> None:
        self.assertTrue(rapid_mk.HAS_MONGRELKV)
        self.assertIs(rapid_mk.load_mongrelkv_page, load_mongrelkv_page)
        self.assertIs(rapid_mk.rebase_partial_rope_keys, rebase_partial_rope_keys)
        self.assertIs(
            rapid_mk.prepare_and_hydrate_prompt_cache,
            canonical_mlx_hydrate.prepare_and_hydrate_prompt_cache,
        )

        conf_dir = _resolve_conformance_dir()
        if conf_dir is None:
            self.skipTest(
                "MongrelKV conformance directory not found; set MONGRELKV_CONFORMANCE_DIR"
            )
        report = run_conformance_suite(conf_dir)
        self.assertGreaterEqual(len(report.results), 45)
        failures = [r for r in report.results if not r.passed]
        self.assertEqual(failures, [], f"Conformance failures: {failures}")

    def test_bolt_sparse_4layer_pos_offset_and_scheduler_isolation(self) -> None:
        model = _make_bolt_gemma4_model()
        page_tokens = [10, 11, 12]
        mkkv_blob = _capture_bolt_mkkv_v2(model, page_tokens)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_dir = root / "pages"
            page_dir.mkdir()
            (page_dir / "bolt.mkkv").write_bytes(mkkv_blob)

            # 1. pos_offset=0 leaves all 20 SWA RotatingKVCache layers clean/empty.
            prep0 = rapid_mk.prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=0),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )
            cache0, rem0, cached0, summary0 = rapid_mk.hydrate_rapid_prompt_cache(
                model, [1, 2, 3, 4, 5, 6], prep0
            )
            self.assertEqual(rem0, [1, 2, 3, 4, 5, 6])
            self.assertEqual(cached0, len(page_tokens))
            self.assertEqual(summary0.populated_layers, (5, 11, 17, 23))
            self.assertEqual(len(summary0.untouched_swa_layers), 20)
            for lid in range(24):
                if lid in (5, 11, 17, 23):
                    self.assertIsInstance(cache0[lid], KVCache)
                    self.assertEqual(cache0[lid].offset, len(page_tokens))
                else:
                    self.assertIsInstance(cache0[lid], RotatingKVCache)
                    self.assertEqual(cache0[lid].offset, 0)
                    self.assertIsNone(cache0[lid].keys)
                    self.assertIsNone(cache0[lid].values)

            # 2. pos_offset=3 with P_orig=0 rotates K by +3 in FP64; P_orig=3 with pos_offset=3
            # yields delta_pos=0 with ZERO double-rotation drift.
            prep3 = rapid_mk.prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=3),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )
            cache3, rem3, cached3, _ = rapid_mk.hydrate_rapid_prompt_cache(
                model, [1, 2, 3, 4, 5, 6], prep3
            )
            self.assertEqual(rem3, [4, 5, 6])
            self.assertEqual(cached3, 3 + len(page_tokens))
            self.assertEqual(cache3[5].offset, 6)
            self.assertEqual(cache3[0].offset, 3)

            from mongrelkv import compute_combined_page_checksum

            orig3_raw = b"rapid-orig3-raw"
            (page_dir / "bolt_orig3.raw").write_bytes(orig3_raw)
            (page_dir / "bolt_orig3.mkkv").write_bytes(mkkv_blob)
            (page_dir / "bolt_orig3.manifest.json").write_text(
                json.dumps(
                    {
                        "memory_id": 1,
                        "revision_id": 1,
                        "parent_id": None,
                        "lineage_id": 1,
                        "principal_scope": [1, 1],
                        "policy_generation": 1,
                        "transaction_generation": 1,
                        "valid_from_ts": 0,
                        "valid_to_ts": 0,
                        "content_hash": compute_sha256_hex(orig3_raw),
                        "source_byte_ranges": [[0, len(orig3_raw)]],
                        "tokenizer_fingerprint": "0" * 64,
                        "token_ids": [1, 2, 3],
                        "byte_token_map": [[0, 0]],
                        "embedder_fingerprint": "0" * 64,
                        "representation_kind": "mongrel_kv",
                        "model_fingerprint": "0" * 64,
                        "adapter_fingerprint": None,
                        "layer_set": [5, 11, 17, 23],
                        "shape": [4, 3, 2],
                        "dtype": "mixed_v2",
                        "quantization": "mixed_v2",
                        "position_contract": "engine_post_rope",
                        "payload_reference": "bolt_orig3.mkkv",
                        "checksum": compute_combined_page_checksum(orig3_raw, mkkv_blob),
                        "captured_token_origin": 3,
                        "enable_thinking": False,
                    }
                ),
                encoding="utf-8",
            )
            prep_orig3 = rapid_mk.prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt_orig3.mkkv", pos_offset=3),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )
            cache_orig3, _, _, _ = rapid_mk.hydrate_rapid_prompt_cache(
                model, [1, 2, 3, 4, 5, 6], prep_orig3
            )
            k_raw_l5 = np.transpose(prep_orig3.page.layers[0].k, (1, 0, 2))[None, ...]
            k_inj_l5 = np.asarray(cache_orig3[5].keys[:, :, 3:6, :], dtype=np.float32)
            self.assertLess(float(np.max(np.abs(k_inj_l5 - k_raw_l5))), 1e-6)

            # 3. Live Rapid-MLX Scheduler + MemoryAwarePrefixCache zero-leak isolation
            # AND live-batch solo isolation against self.running!
            # Compatibility shim for mlx-lm snapshots that split deepseek_v32 into a package
            # before rapid_mlx/patches/deepseek_v32_indexer_gate.py adapts to the sub-modules.
            from mlx_lm.models import deepseek_v32 as _dsv32
            from mlx_lm.models import qwen3_5 as _q35

            if hasattr(_dsv32, "layers") and not hasattr(
                _dsv32, "DeepseekV32Attention"
            ):
                _dsv32.DeepseekV32Attention = _dsv32.layers.DeepseekV32Attention
                _dsv32.DeepseekV32DecoderLayer = _dsv32.layers.DeepseekV32DecoderLayer
                _dsv32.Indexer = _dsv32.layers.Indexer
                _dsv32.DeepseekV32Model = _dsv32.model.DeepseekV32Model
            if hasattr(_q35, "model") and not hasattr(_q35, "TextModel"):
                _q35.TextModel = _q35.Model

            sched_cfg = SchedulerConfig(
                max_num_seqs=4,
                enable_prefix_cache=True,
                use_memory_aware_cache=True,
                cache_memory_mb=64,
                hybrid_cache_entries=8,
                use_paged_cache=False,
                spec_decode="none",
            )
            scheduler = Scheduler(model, _FakeTokenizer(), sched_cfg)
            prompt_ids = [1, 2, 3, 4, 5, 6, 7, 8]

            std_req = Request(
                request_id="std-1",
                prompt="std",
                prompt_token_ids=list(prompt_ids),
                sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
            )
            scheduler.add_request(std_req)
            for _ in range(12):
                scheduler.step()
                if not scheduler.running and not scheduler.waiting:
                    break
            self.assertEqual(std_req.status.name, "FINISHED_LENGTH_CAPPED")
            self.assertIsNotNone(scheduler.memory_aware_cache)
            entries_before = len(scheduler.memory_aware_cache._entries)
            stats_before = scheduler.memory_aware_cache.get_stats()
            self.assertGreater(entries_before, 0)

            prep_sched = rapid_mk.prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=0),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=len(prompt_ids),
            )
            mk_req = Request(
                request_id="mk-1",
                prompt="mk",
                prompt_token_ids=list(prompt_ids),
                sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
                mongrel_kv=prep_sched,
                mongrel_kv_cache_salt=prep_sched.cache_salt,
            )
            scheduler.add_request(mk_req)
            self.assertEqual(mk_req.cache_hit_type, "miss")
            self.assertEqual(mk_req.cached_tokens, len(page_tokens))
            self.assertFalse(mk_req.sampling_params.cache_persist)
            for _ in range(12):
                scheduler.step()
                if not scheduler.running and not scheduler.waiting:
                    break
            self.assertEqual(mk_req.status.name, "FINISHED_LENGTH_CAPPED")
            self.assertEqual(len(mk_req.output_token_ids), 2)

            # Prefix cache MUST be completely untouched (zero hits, zero new stores).
            self.assertEqual(len(scheduler.memory_aware_cache._entries), entries_before)
            stats_after = scheduler.memory_aware_cache.get_stats()
            self.assertEqual(stats_before.get("hits"), stats_after.get("hits"))
            self.assertEqual(stats_before.get("stores"), stats_after.get("stores"))

            # Live-batch solo isolation: while std-live is in scheduler.running,
            # mk-live MUST wait until std-live completes; and while mk-live runs,
            # std-after MUST wait!
            std_live = Request(
                request_id="std-live",
                prompt="live",
                prompt_token_ids=[2, 3, 4, 5, 6, 7],
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
            )
            scheduler.add_request(std_live)
            scheduler.step()
            self.assertIn("std-live", scheduler.running)

            mk_live = Request(
                request_id="mk-live",
                prompt="mklive",
                prompt_token_ids=[2, 3, 4, 5, 6, 7],
                sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
                mongrel_kv=prep_sched,
                mongrel_kv_cache_salt=prep_sched.cache_salt,
            )
            scheduler.add_request(mk_live)
            scheduler.step()
            if "std-live" in scheduler.running:
                self.assertNotIn("mk-live", scheduler.running)
                self.assertTrue(
                    any(r.request_id == "mk-live" for r in scheduler.waiting)
                )
            for _ in range(12):
                if "mk-live" in scheduler.running:
                    break
                scheduler.step()
            self.assertEqual(list(scheduler.running.keys()), ["mk-live"])

            std_after = Request(
                request_id="std-after",
                prompt="after",
                prompt_token_ids=[2, 3, 4, 5, 6, 7],
                sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
            )
            scheduler.add_request(std_after)
            scheduler.step()
            if "mk-live" in scheduler.running:
                self.assertNotIn("std-after", scheduler.running)
                self.assertTrue(
                    any(r.request_id == "std-after" for r in scheduler.waiting)
                )
            for _ in range(16):
                if not scheduler.running and not scheduler.waiting:
                    break
                scheduler.step()
            self.assertFalse(scheduler.running)
            self.assertFalse(scheduler.waiting)

            # Fail closed on scheduler when live KV quant or speculative decoding is active.
            scheduler._live_kv_quant = (64, 8)
            try:
                with self.assertRaises(ValueError):
                    scheduler.add_request(
                        Request(
                            request_id="mk-lq",
                            prompt="lq",
                            prompt_token_ids=list(prompt_ids),
                            sampling_params=SamplingParams(max_tokens=2),
                            mongrel_kv=prep_sched,
                        )
                    )
            finally:
                scheduler._live_kv_quant = None

            scheduler.spec_decode_runtime_method = "mtp"
            try:
                with self.assertRaises(ValueError):
                    scheduler.add_request(
                        Request(
                            request_id="mk-spec",
                            prompt="sp",
                            prompt_token_ids=list(prompt_ids),
                            sampling_params=SamplingParams(max_tokens=2),
                            mongrel_kv=prep_sched,
                        )
                    )
            finally:
                scheduler.spec_decode_runtime_method = None

    def test_qwen4_mhsp_and_cascade3_chsp_live_continuation_and_fail_closed_edges(
        self,
    ) -> None:
        # 1. Real Qwen4 (`qwen4_exp`) MHSP v1/v2 live continuation parity!
        qmodel = _make_qwen4_model()
        q_prefix = [2, 3, 4, 5, 6, 7, 8, 9]
        q_cont = [10, 11]
        q_ref_cache = qmodel.make_cache()
        _ = qmodel(mx.array([q_prefix], dtype=mx.int32), cache=q_ref_cache)
        q_ref_logits = qmodel(mx.array([q_cont], dtype=mx.int32), cache=q_ref_cache)
        mx.eval(q_ref_logits)
        q_ref_np = np.asarray(q_ref_logits, dtype=np.float32)

        # 2. Real Cascade 3 (`nemotron_h`) CHSP v1/v2 live continuation parity!
        cmodel = _make_cascade_nemotron_model()
        c_prefix = [2, 3, 4, 5, 6, 7]
        c_cont = [8, 9]
        c_ref_cache = cmodel.make_cache()
        _ = cmodel(mx.array([c_prefix], dtype=mx.int32), cache=c_ref_cache)
        c_ref_logits = cmodel(mx.array([c_cont], dtype=mx.int32), cache=c_ref_cache)
        mx.eval(c_ref_logits)
        c_ref_np = np.asarray(c_ref_logits, dtype=np.float32)

        bolt_model = _make_bolt_gemma4_model()

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            for rq, min_cos in (
                (HybridRecurrentQuant.FP32, 0.9999),
                (HybridRecurrentQuant.INT8_G32, 0.998),
                (HybridRecurrentQuant.BF16, 0.999),
            ):
                qblob = _capture_qwen4_mhsp(qmodel, q_prefix, rq)
                qname = f"qwen4_{rq.name.lower()}.mhsp"
                (pdir / qname).write_bytes(qblob)
                qprep = rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page=qname, pos_offset=0),
                    allowed_dir=pdir,
                    model=qmodel,
                    model_key="qwen4-test",
                    num_prompt_tokens=len(q_cont),
                )
                qhcache, qrem, qcached, qsum = rapid_mk.hydrate_rapid_prompt_cache(
                    qmodel, q_cont, qprep
                )
                self.assertEqual(qrem, q_cont)
                self.assertEqual(qcached, len(q_prefix))
                self.assertEqual(qsum.populated_layers, (1,))
                self.assertEqual(qsum.recurrent_layers, (0,))
                q_got = qmodel(mx.array([q_cont], dtype=mx.int32), cache=qhcache)
                mx.eval(q_got)
                self.assertGreater(_cosine(q_ref_np, np.asarray(q_got)), min_cos)

                cblob = _capture_cascade_chsp(cmodel, c_prefix, rq)
                cname = f"cascade_{rq.name.lower()}.chsp"
                (pdir / cname).write_bytes(cblob)
                cprep = rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page=cname, pos_offset=0),
                    allowed_dir=pdir,
                    model=cmodel,
                    model_key="cascade3-test",
                    num_prompt_tokens=len(c_cont),
                )
                chcache, crem, ccached, csum = rapid_mk.hydrate_rapid_prompt_cache(
                    cmodel, c_cont, cprep
                )
                self.assertEqual(crem, c_cont)
                self.assertEqual(ccached, len(c_prefix))
                self.assertEqual(csum.recurrent_layers, (0, 1))
                self.assertEqual(csum.populated_layers, (2,))
                c_got = cmodel(mx.array([c_cont], dtype=mx.int32), cache=chcache)
                mx.eval(c_got)
                self.assertGreater(_cosine(c_ref_np, np.asarray(c_got)), min_cos)

            # Unsupported architecture and non-zero pos_offset on MHSP/CHSP fail closed.
            with self.assertRaises(MongrelKVCompatibilityError):
                rapid_mk.validate_rapid_mongrelkv_compatibility(
                    bolt_model, parse_chsp((pdir / "cascade_fp32.chsp").read_bytes())
                )
            with self.assertRaises(MongrelKVCompatibilityError):
                rapid_mk.validate_rapid_mongrelkv_compatibility(
                    bolt_model, parse_mhsp((pdir / "qwen4_fp32.mhsp").read_bytes())
                )
            with self.assertRaises(MongrelKVCompatibilityError):
                rapid_mk.validate_rapid_mongrelkv_compatibility(
                    qmodel,
                    parse_mhsp((pdir / "qwen4_fp32.mhsp").read_bytes()),
                    pos_offset=1,
                    num_prompt_tokens=4,
                )

            # Partial-presence MHSP GDN (missing CONV) fails closed with MongrelKVCompatibilityError.
            parsed_q = parse_mhsp((pdir / "qwen4_fp32.mhsp").read_bytes())
            partial_layers = (
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=1,
                        presence=MHSP_PRESENCE_GDN,
                        pool_stride=1,
                        n_pool=len(q_prefix),
                    ),
                    gdn=Qwen4GdnState(
                        conv_state=None,
                        state=parsed_q.layers[0].gdn.state,
                    ),
                ),
                parsed_q.layers[1],
            )
            partial_page = Qwen4StatePage(
                envelope=parsed_q.envelope,
                header=parsed_q.header,
                layers=partial_layers,
                ple_conv=parsed_q.ple_conv,
                tok_hist=parsed_q.tok_hist,
                last_h_nextn=parsed_q.last_h_nextn,
            )
            with self.assertRaises(MongrelKVCompatibilityError):
                rapid_mk.validate_rapid_mongrelkv_compatibility(
                    qmodel, parse_mhsp(encode_mhsp(partial_page))
                )

        # Non-global MKKV layer with delta_pos != 0 on dense KVCache, flat yarn rope_scaling,
        # and k_norm_after_rope fail closed.
        class _DenseModel:
            def __init__(
                self,
                *,
                rope_params: dict | None = None,
                rope_scaling: dict | None = None,
                k_norm_after_rope: bool = False,
            ):
                self.args = SimpleNamespace(
                    rope_parameters=rope_params,
                    rope_scaling=rope_scaling,
                    rope_theta=10000.0,
                    has_k_norm_after_rope=k_norm_after_rope,
                )
                self.layers = [
                    SimpleNamespace(
                        self_attn=SimpleNamespace(
                            n_kv_heads=2,
                            head_dim=64,
                            rope=SimpleNamespace(
                                dims=64, base=10000.0, traditional=False, scale=1.0
                            ),
                            is_sliding=False,
                            k_norm_after_rope=k_norm_after_rope,
                            config=self.args,
                        )
                    )
                    for _ in range(24)
                ]

            def make_cache(self):
                return [KVCache() for _ in range(24)]

        non_global_blob = encode_mkkv_v1(
            scope="donor_22_23",
            n_tokens=2,
            layers_kv={
                22: (
                    np.zeros((2, 2, 64), dtype=np.float32),
                    np.zeros((2, 2, 64), dtype=np.float32),
                ),
                23: (
                    np.zeros((2, 2, 64), dtype=np.float32),
                    np.zeros((2, 2, 64), dtype=np.float32),
                ),
            },
            quant=KvQuantKind.BF16,
        )
        with self.assertRaises(MongrelKVCompatibilityError):
            rapid_mk.validate_rapid_mongrelkv_compatibility(
                _DenseModel(),
                parse_mkkv(non_global_blob),
                pos_offset=2,
                num_prompt_tokens=6,
            )

        global_blob = encode_mkkv_v1(
            scope="donor_23_only",
            n_tokens=2,
            layers_kv={
                23: (
                    np.zeros((2, 2, 64), dtype=np.float32),
                    np.zeros((2, 2, 64), dtype=np.float32),
                )
            },
            quant=KvQuantKind.BF16,
        )
        for bad_dense in (
            _DenseModel(rope_params={"rope_type": "yarn", "factor": 4.0}),
            _DenseModel(rope_scaling={"type": "yarn", "factor": 4.0}),
            _DenseModel(k_norm_after_rope=True),
        ):
            with self.assertRaises(MongrelKVCompatibilityError):
                rapid_mk.validate_rapid_mongrelkv_compatibility(
                    bad_dense,
                    parse_mkkv(global_blob),
                    pos_offset=2,
                    num_prompt_tokens=6,
                )

    def test_fastapi_routes_security_response_cache_isolation_and_noop(self) -> None:
        model = _make_bolt_gemma4_model()
        mkkv_blob = _capture_bolt_mkkv_v2(model, [10, 11, 12])
        chsp_blob = _capture_cascade_chsp(
            _make_cascade_nemotron_model(), [2, 3, 4, 5], HybridRecurrentQuant.FP32
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_dir = root / "pages"
            model_dir = root / "model_dir"
            outside_file = root / "outside.mkkv"
            page_dir.mkdir()
            model_dir.mkdir()
            outside_file.write_bytes(mkkv_blob)

            sys_prompt = "You are a helpful memory assistant."
            sys_sha = compute_system_prompt_sha256(sys_prompt)
            good_vo = hashlib.sha256(b"rapid-vo-good").hexdigest()
            bad_vo = hashlib.sha256(b"rapid-vo-bad").hexdigest()
            hmac_key = b"rapid-test-hmac-key"

            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {
                        "schema": BASE_FINGERPRINT_SCHEMA_V2,
                        "vo_basis_sha256": good_vo,
                        "is_oscar_rv_folded": True,
                    }
                ),
                encoding="utf-8",
            )

            from mongrelkv import compute_combined_page_checksum

            raw_doc = b"rapid-mlx canonical page source"

            def _write_signed_bundle(
                stem: str,
                ext: str,
                blob: bytes,
                extra: dict[str, Any],
            ) -> None:
                (page_dir / f"{stem}.{ext}").write_bytes(blob)
                (page_dir / f"{stem}.raw").write_bytes(raw_doc)
                manifest: dict[str, Any] = {
                    "memory_id": 1,
                    "revision_id": 1,
                    "parent_id": None,
                    "lineage_id": 1,
                    "principal_scope": [1, 1],
                    "policy_generation": 1,
                    "transaction_generation": 1,
                    "valid_from_ts": 0,
                    "valid_to_ts": 0,
                    "content_hash": compute_sha256_hex(raw_doc),
                    "source_byte_ranges": [[0, len(raw_doc)]],
                    "tokenizer_fingerprint": "0" * 64,
                    "token_ids": [1, 2, 3],
                    "byte_token_map": [[0, 0]],
                    "embedder_fingerprint": "0" * 64,
                    "representation_kind": "mongrel_kv",
                    "model_fingerprint": "0" * 64,
                    "adapter_fingerprint": None,
                    "layer_set": [5, 11, 17, 23],
                    "shape": [4, 3, 2],
                    "dtype": "mixed_v2",
                    "quantization": "mixed_v2",
                    "position_contract": "engine_post_rope",
                    "payload_reference": f"{stem}.{ext}",
                    "checksum": compute_combined_page_checksum(raw_doc, blob),
                    **extra,
                }
                manifest["manifest_hmac_hex"] = sign_manifest_hmac(manifest, hmac_key)
                (page_dir / f"{stem}.manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )

            good_bfp = {
                "schema": BASE_FINGERPRINT_SCHEMA_V2,
                "vo_basis_sha256": good_vo,
                "is_oscar_rv_folded": True,
            }
            bad_bfp = {
                "schema": BASE_FINGERPRINT_SCHEMA_V2,
                "vo_basis_sha256": bad_vo,
                "is_oscar_rv_folded": True,
            }
            _write_signed_bundle(
                "valid",
                "mkkv",
                mkkv_blob,
                {
                    "representation_kind": "mongrel_kv",
                    "layer_set": [5, 11, 17, 23],
                    "quantization": "mixed_v2",
                    "dtype": "mixed_v2",
                    "shape": [4, 3, 2],
                    "system_prompt_sha256": sys_sha,
                    "base_fingerprint": good_bfp,
                    "enable_thinking": False,
                },
            )
            _write_signed_bundle(
                "comp",
                "mkkv",
                mkkv_blob,
                {
                    "base_fingerprint": good_bfp,
                    "enable_thinking": False,
                },
            )
            _write_signed_bundle(
                "bad_vo",
                "mkkv",
                mkkv_blob,
                {
                    "base_fingerprint": bad_bfp,
                    "system_prompt_sha256": sys_sha,
                },
            )
            _write_signed_bundle(
                "wrong_arch",
                "chsp",
                chsp_blob,
                {"enable_thinking": False},
            )

            real_sub = page_dir / "real_sub"
            real_sub.mkdir()
            (real_sub / "nested.mkkv").write_bytes(mkkv_blob)
            (page_dir / "intra.mkkv").symlink_to(page_dir / "valid.mkkv")
            (page_dir / "sub_link").symlink_to(real_sub)
            if hasattr(os, "mkfifo"):
                os.mkfifo(page_dir / "pipe.mkkv")

            fake_sched = SimpleNamespace(
                _live_kv_quant=None,
                spec_decode_runtime_method=None,
                config=SimpleNamespace(
                    spec_decode="none", enable_suffix_decoding=False
                ),
            )
            engine = _RecordingEngine(model, model_dir, scheduler=fake_sched)
            cfg = reset_config()
            cfg.engine = engine
            cfg.model_name = "bolt"
            cfg.model_path = str(model_dir)
            cfg.model_registry = None
            cfg.reasoning_parser = None
            cfg.reasoning_parser_name = None
            cfg.tool_parser = None
            cfg.mongrel_kv_dir = None  # Disabled by default!
            cfg.mongrel_kv_hmac_key = hmac_key
            configure_response_cache(16)

            app = FastAPI()
            app.include_router(chat_router)
            app.include_router(completions_router)
            app.include_router(anthropic_router)
            app.include_router(responses_router)
            client = TestClient(app)

            # 1. Default no-op request without mongrel_kv succeeds and uses response_cache.
            std_payload = {
                "model": "bolt",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "hello world"},
                ],
                "max_tokens": 4,
                "temperature": 0.0,
            }
            r1 = client.post("/v1/chat/completions", json=std_payload)
            self.assertEqual(r1.status_code, 200, r1.text)
            self.assertNotIn("mongrel_kv", engine.calls[-1]["kwargs"])
            calls_after_first = len(engine.calls)
            r2 = client.post("/v1/chat/completions", json=std_payload)
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(len(engine.calls), calls_after_first)  # ResponseCache hit!

            # 2. Disabled by default (mongrel_kv_dir=None) -> fail closed HTTP 400!
            r_dis = client.post(
                "/v1/chat/completions",
                json={
                    **std_payload,
                    "mongrel_kv": {"page": "valid.mkkv"},
                },
            )
            self.assertEqual(r_dis.status_code, 400)

            # Enable allowlisted directory.
            cfg.mongrel_kv_dir = str(page_dir)

            # 3. Valid OpenAI /v1/chat/completions (non-streaming & streaming) bypasses response_cache!
            mk_chat_payload = {
                **std_payload,
                "mongrel_kv": {
                    "page": "valid.mkkv",
                    "expected_crc32": f"{compute_crc32(mkkv_blob):08x}",
                },
            }
            rc1 = client.post("/v1/chat/completions", json=mk_chat_payload)
            self.assertEqual(rc1.status_code, 200, rc1.text)
            self.assertIsNotNone(engine.calls[-1]["kwargs"].get("mongrel_kv"))
            self.assertFalse(engine.calls[-1]["kwargs"].get("cache_persist", True))
            self.assertFalse(engine.calls[-1]["kwargs"].get("enable_thinking", True))
            calls_after_mk1 = len(engine.calls)
            # Second identical deterministic MongrelKV call MUST NOT hit response_cache!
            rc2 = client.post("/v1/chat/completions", json=mk_chat_payload)
            self.assertEqual(rc2.status_code, 200, rc2.text)
            self.assertEqual(len(engine.calls), calls_after_mk1 + 1)
            self.assertNotEqual(
                rc1.json()["choices"][0]["message"]["content"],
                rc2.json()["choices"][0]["message"]["content"],
            )

            rc_stream = client.post(
                "/v1/chat/completions",
                json={**mk_chat_payload, "stream": True},
            )
            self.assertEqual(rc_stream.status_code, 200, rc_stream.text)
            self.assertIsNotNone(engine.calls[-1]["kwargs"].get("mongrel_kv"))

            # 4. Valid OpenAI /v1/completions (non-streaming & streaming).
            for stream_flag in (False, True):
                r_comp = client.post(
                    "/v1/completions",
                    json={
                        "model": "bolt",
                        "prompt": "hello completion prompt",
                        "max_tokens": 4,
                        "stream": stream_flag,
                        "mongrel_kv_page": "comp.mkkv",
                    },
                )
                self.assertEqual(r_comp.status_code, 200, r_comp.text)
                self.assertIsNotNone(engine.calls[-1]["kwargs"].get("mongrel_kv"))
                self.assertFalse(engine.calls[-1]["kwargs"].get("cache_persist", True))

            # 5. Valid Anthropic /v1/messages (string & text-block system, non-stream & stream).
            for sys_val, stream_flag in (
                (sys_prompt, False),
                ([{"type": "text", "text": sys_prompt}], True),
            ):
                r_anth = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": sys_val,
                        "stream": stream_flag,
                        "messages": [{"role": "user", "content": "query"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(r_anth.status_code, 200, r_anth.text)
                self.assertIsNotNone(engine.calls[-1]["kwargs"].get("mongrel_kv"))

            # 6. Adversarial HTTP 400 checks (stream=True BEFORE SSE starts!).
            bad_cases = [
                {"page": "../outside.mkkv"},
                {"page": "intra.mkkv"},
                {"page": "sub_link/nested.mkkv"},
                {
                    "page": "valid.mkkv",
                    "expected_crc32": f"{compute_crc32(mkkv_blob) ^ 1:08x}",
                },
                {"page": "bad_vo.mkkv"},
                {"page": "wrong_arch.chsp"},
                {"page": "valid.mkkv", "pos_offset": 999},
            ]
            if hasattr(os, "mkfifo"):
                bad_cases.append({"page": "pipe.mkkv"})

            for mk_payload in bad_cases:
                r_bad = client.post(
                    "/v1/chat/completions",
                    json={
                        **std_payload,
                        "stream": True,
                        "mongrel_kv": mk_payload,
                    },
                )
                self.assertEqual(
                    r_bad.status_code,
                    400,
                    f"Expected 400 for {mk_payload}, got {r_bad.status_code}: {r_bad.text}",
                )

            # System prompt mismatch (OpenAI & Anthropic) and non-text system block smuggling.
            self.assertEqual(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": "Wrong system"},
                            {"role": "user", "content": "q"},
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": "Wrong Anthropic system",
                        "messages": [{"role": "user", "content": "q"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "AAAA",
                                },
                            },
                            {"type": "text", "text": sys_prompt},
                        ],
                        "messages": [{"role": "user", "content": "q"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                ).status_code,
                400,
            )

            # enable_thinking=True and Anthropic thinking enabled/adaptive -> HTTP 400.
            self.assertEqual(
                client.post(
                    "/v1/chat/completions",
                    json={
                        **std_payload,
                        "enable_thinking": True,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                ).status_code,
                400,
            )
            for think_cfg in (
                {"type": "enabled", "budget_tokens": 128},
                {"type": "adaptive"},
            ):
                self.assertEqual(
                    client.post(
                        "/v1/messages",
                        json={
                            "model": "bolt",
                            "max_tokens": 4,
                            "system": sys_prompt,
                            "thinking": think_cfg,
                            "messages": [{"role": "user", "content": "q"}],
                            "mongrel_kv": {"page": "valid.mkkv"},
                        },
                    ).status_code,
                    400,
                )

            # Multimodal media + MongrelKV fails closed on OpenAI & Anthropic.
            self.assertEqual(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "describe"},
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": "data:image/png;base64,AAAA"
                                        },
                                    },
                                ],
                            },
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                ).status_code,
                400,
            )
            self.assertEqual(
                client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": sys_prompt,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": "AAAA",
                                        },
                                    },
                                    {"type": "text", "text": "describe"},
                                ],
                            }
                        ],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                ).status_code,
                400,
            )

            # Multi-prompt /v1/completions list -> HTTP 400.
            self.assertEqual(
                client.post(
                    "/v1/completions",
                    json={
                        "model": "bolt",
                        "prompt": ["prompt one", "prompt two"],
                        "max_tokens": 4,
                        "mongrel_kv_page": "comp.mkkv",
                    },
                ).status_code,
                400,
            )

            # /v1/completions MUST fail closed on a page whose manifest binds system_prompt_sha256.
            self.assertEqual(
                client.post(
                    "/v1/completions",
                    json={
                        "model": "bolt",
                        "prompt": "bypass attempt",
                        "max_tokens": 4,
                        "mongrel_kv_page": "valid.mkkv",
                    },
                ).status_code,
                400,
            )

            # /v1/responses rejects mongrel_kv* fields fail-closed -> HTTP 400.
            for bad_k, bad_v in (
                ("mongrel_kv", {"page": "valid.mkkv"}),
                ("mongrel_kv_page", "valid.mkkv"),
                ("mongrel_kv_pages", ["valid.mkkv"]),
            ):
                self.assertEqual(
                    client.post(
                        "/v1/responses",
                        json={"model": "bolt", "input": "hello", bad_k: bad_v},
                    ).status_code,
                    400,
                )

            # Active live KV quant or speculative decoding fails closed -> HTTP 400.
            fake_sched._live_kv_quant = (64, 8)
            self.assertEqual(
                client.post("/v1/chat/completions", json=mk_chat_payload).status_code,
                400,
            )
            fake_sched._live_kv_quant = None
            fake_sched.config.spec_decode = "mtp"
            self.assertEqual(
                client.post("/v1/chat/completions", json=mk_chat_payload).status_code,
                400,
            )
            fake_sched.config.spec_decode = "none"

            # Wrong HMAC key fails closed -> HTTP 400.
            cfg.mongrel_kv_hmac_key = b"wrong-key"
            self.assertEqual(
                client.post("/v1/chat/completions", json=mk_chat_payload).status_code,
                400,
            )

    def test_round1_audit_regressions(self) -> None:
        """Regression tests covering every P0, P1, and P2 finding from Round 1 audit."""
        import asyncio
        from unittest.mock import patch

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from rapid_mlx.config.server_config import reset_config
        from rapid_mlx.engine.batched import BatchedEngine
        from rapid_mlx.response_cache import (
            configure_response_cache,
            reset_response_cache_for_tests,
        )
        from rapid_mlx.routes.chat import router as chat_router
        from rapid_mlx.scheduler import Scheduler

        model = _make_bolt_gemma4_model()
        qwen_model = _make_qwen4_model()
        casc_model = _make_cascade_nemotron_model()
        mx.eval(model.parameters(), qwen_model.parameters(), casc_model.parameters())

        # [P1-4] Stale pre-window SWA KV retention when pos_offset > 0 and n_tokens >= sliding_window (8).
        page_tokens_long = [10 + (i % 50) for i in range(20)]
        mkkv_long_blob = _capture_bolt_mkkv_v2(model, page_tokens_long)
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "long.mkkv").write_bytes(mkkv_long_blob)
            prep_long = rapid_mk.prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="long.mkkv", pos_offset=2),
                allowed_dir=pdir,
                model=model,
                model_key="bolt-swa",
                num_prompt_tokens=6,
            )
            cache_long, rem_long, cached_long, summary_long = (
                rapid_mk.hydrate_rapid_prompt_cache(
                    model, [1, 2, 3, 4, 5, 6], prep_long
                )
            )
            self.assertEqual(rem_long, [3, 4, 5, 6])
            self.assertEqual(cached_long, 22)
            self.assertEqual(cache_long[5].offset, 22)
            for lid in summary_long.untouched_swa_layers:
                self.assertIsNone(cache_long[lid].keys)
                self.assertIsNone(cache_long[lid].values)
                self.assertEqual(cache_long[lid].offset, 0)

            # [P1-2] Local-layer MKKV (full_0_23) with captured_token_origin==pos_offset>0 fails pre-flight.
            local_layers_kv = {
                lid: (
                    np.zeros(
                        (3, 2, 64 if lid in (5, 11, 17, 23) else 32), dtype=np.float32
                    ),
                    np.zeros(
                        (3, 2, 64 if lid in (5, 11, 17, 23) else 32), dtype=np.float32
                    ),
                )
                for lid in range(24)
            }
            full_blob = encode_mkkv_v1(
                scope="full_0_23",
                n_tokens=3,
                layers_kv=local_layers_kv,
                quant=KvQuantKind.BF16,
            )
            (pdir / "full.mkkv").write_bytes(full_blob)
            (pdir / "full.manifest.json").write_text(
                json.dumps({"captured_token_origin": 2}), encoding="utf-8"
            )
            from fastapi import HTTPException

            with self.assertRaises(HTTPException) as ctx_local:
                rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="full.mkkv", pos_offset=2),
                    allowed_dir=pdir,
                    model=model,
                    model_key="bolt-local",
                    num_prompt_tokens=6,
                )
            self.assertEqual(ctx_local.exception.status_code, 400)

            # [P1-2] Hybrid MHSP & CHSP manifests reject non-zero captured_token_origin pre-flight.
            mhsp_blob = _capture_qwen4_mhsp(
                qwen_model, [10, 11, 12], HybridRecurrentQuant.INT8_G32
            )
            (pdir / "q.mhsp").write_bytes(mhsp_blob)
            (pdir / "q.manifest.json").write_text(
                json.dumps({"captured_token_origin": 2}), encoding="utf-8"
            )
            with self.assertRaises(HTTPException) as ctx_mhsp_orig:
                rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="q.mhsp", pos_offset=0),
                    allowed_dir=pdir,
                    model=qwen_model,
                    model_key="qwen4",
                    num_prompt_tokens=4,
                )
            self.assertEqual(ctx_mhsp_orig.exception.status_code, 400)

            chsp_blob = _capture_cascade_chsp(
                casc_model, [10, 11, 12], HybridRecurrentQuant.INT8_G32
            )
            (pdir / "c.chsp").write_bytes(chsp_blob)
            (pdir / "c.manifest.json").write_text(
                json.dumps({"captured_token_origin": 2}), encoding="utf-8"
            )
            with self.assertRaises(HTTPException) as ctx_chsp_orig:
                rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="c.chsp", pos_offset=0),
                    allowed_dir=pdir,
                    model=casc_model,
                    model_key="cascade",
                    num_prompt_tokens=4,
                )
            self.assertEqual(ctx_chsp_orig.exception.status_code, 400)

            # [P0-3] Zero MLX array ops/evals on FastAPI event-loop thread during pre-flight!
            (pdir / "q_clean.mhsp").write_bytes(mhsp_blob)
            (pdir / "c_clean.chsp").write_bytes(chsp_blob)

            def _forbid_mlx(*_a: Any, **_kw: Any) -> Any:
                raise AssertionError("MLX op executed during route pre-flight!")

            with (
                patch.object(mx, "array", side_effect=_forbid_mlx),
                patch.object(mx, "eval", side_effect=_forbid_mlx),
            ):
                rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="long.mkkv", pos_offset=2),
                    allowed_dir=pdir,
                    model=model,
                    model_key="bolt-pure",
                    num_prompt_tokens=6,
                )
                rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="q_clean.mhsp", pos_offset=0),
                    allowed_dir=pdir,
                    model=qwen_model,
                    model_key="qwen4-pure",
                    num_prompt_tokens=6,
                )
                rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="c_clean.chsp", pos_offset=0),
                    allowed_dir=pdir,
                    model=casc_model,
                    model_key="casc-pure",
                    num_prompt_tokens=6,
                )

            # [P1-3] Flat rope_scaling={"type": "linear", "factor": 2.0} preserves factor=2.0 during RoPE rebasing.
            from mongrelkv import rebase_partial_rope_keys

            rng = np.random.default_rng(7)
            lin_k = {
                0: rng.standard_normal((3, 2, 32)).astype(np.float32),
            }
            lin_v = {
                0: rng.standard_normal((3, 2, 32)).astype(np.float32),
            }

            # Build minimal single-layer model with flat rope_scaling linear factor=2.0
            class RoPE:
                dims = 32
                base = 10000.0
                traditional = False
                scale = 1.0

            class _FlatLinearLayer:
                def __init__(self) -> None:
                    self.layer_type = "full_attention"
                    self.self_attn = SimpleNamespace(
                        n_kv_heads=2,
                        head_dim=32,
                        is_sliding=False,
                        k_norm_after_rope=False,
                        rope=RoPE(),
                        config=SimpleNamespace(
                            rope_parameters=None,
                            rope_scaling={"type": "linear", "factor": 2.0},
                            rope_theta=10000.0,
                            rope_traditional=False,
                        ),
                    )

            class _FlatLinearModel:
                def __init__(self) -> None:
                    self.layers = [_FlatLinearLayer()]
                    self.args = self.layers[0].self_attn.config

                def make_cache(self) -> list[Any]:
                    return [KVCache()]

                def __call__(
                    self, inputs: mx.array, cache: list[Any] | None = None
                ) -> mx.array:
                    t = int(inputs.shape[1])
                    if cache is not None:
                        z = mx.zeros((1, 2, t, 32), dtype=mx.float32)
                        cache[0].update_and_fetch(z, z)
                    return mx.zeros((1, t, 16), dtype=mx.float32)

            lin_model = _FlatLinearModel()
            # Ensure MKKV layer 0 is marked global by using custom single-layer page.
            from mongrelkv import MongrelKVLayer, MongrelKVPage

            lin_page = MongrelKVPage(
                version=1,
                scope="fa_0",
                n_tokens=3,
                n_kv_heads=2,
                is_mixed_v2=False,
                page_quant=KvQuantKind.BF16,
                group_size=32,
                layers=(
                    MongrelKVLayer(
                        layer_id=0,
                        is_global=True,
                        head_dim=32,
                        quant=KvQuantKind.BF16,
                        k=lin_k[0],
                        v=lin_v[0],
                    ),
                ),
            )
            fake_loaded = SimpleNamespace(page=lin_page, sha256="0" * 64, manifest={})
            rapid_mk.validate_rapid_mongrelkv_compatibility(
                lin_model, lin_page, pos_offset=2, num_prompt_tokens=6
            )
            prep_lin = rapid_mk.PreparedMongrelKVInjection(
                loaded=fake_loaded,
                pos_offset=2,
                captured_token_origin=0,
                cache_salt="mongrelkv:test",
                page_ref="lin.mkkv",
            )
            cache_lin, _, _, _ = rapid_mk.hydrate_rapid_prompt_cache(
                lin_model, [1, 2, 3, 4, 5, 6], prep_lin
            )
            k_got = np.asarray(cache_lin[0].keys[:, :, 2:5, :], dtype=np.float32)
            k_exp_f2 = np.transpose(
                rebase_partial_rope_keys(
                    lin_k[0],
                    delta_pos=2,
                    rope_dim=32,
                    rope_base=10000.0,
                    rope_type="neox",
                    factor=2.0,
                ),
                (1, 0, 2),
            )[None, ...]
            k_exp_f1 = np.transpose(
                rebase_partial_rope_keys(
                    lin_k[0],
                    delta_pos=2,
                    rope_dim=32,
                    rope_base=10000.0,
                    rope_type="neox",
                    factor=1.0,
                ),
                (1, 0, 2),
            )[None, ...]
            self.assertLess(float(np.max(np.abs(k_got - k_exp_f2))), 1e-5)
            self.assertGreater(float(np.max(np.abs(k_got - k_exp_f1))), 1e-2)

            # [P0-1], [P0-2], [P1-1] FastAPI route regressions
            short_blob = _capture_bolt_mkkv_v2(model, [10, 11, 12])
            (pdir / "short.mkkv").write_bytes(short_blob)
            model_dir = pdir / "model"
            model_dir.mkdir()

            class _GuidedRecordingEngine(_RecordingEngine):
                supports_guided_generation = True

                def __init__(self, m: Any, md: Path) -> None:
                    super().__init__(m, md)
                    self.guided_called = False

                async def generate_with_schema(self, *a: Any, **kw: Any) -> Any:
                    self.guided_called = True
                    raise AssertionError(
                        "generate_with_schema must NOT be called for MongrelKV requests!"
                    )

            g_engine = _GuidedRecordingEngine(model, model_dir)
            reset_response_cache_for_tests()
            cfg = reset_config()
            cfg.engine = g_engine
            cfg.model_name = "bolt"
            cfg.model_path = str(model_dir)
            cfg.model_registry = None
            cfg.reasoning_parser = None
            cfg.reasoning_parser_name = None
            cfg.tool_parser = None
            cfg.default_reasoning_effort = "high"  # [P0-2] server default!
            cfg.mongrel_kv_dir = str(pdir)
            cfg.mongrel_kv_hmac_key = None
            configure_response_cache(16)

            app = FastAPI()
            app.include_router(chat_router)
            client = TestClient(app)

            # [P1-1] Warm deterministic ResponseCache, then pass mongrel_kv_pos_offset without page -> HTTP 400!
            base_req = {
                "model": "bolt",
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 4,
                "temperature": 0.0,
            }
            self.assertEqual(
                client.post("/v1/chat/completions", json=base_req).status_code, 200
            )
            r_orphan_off = client.post(
                "/v1/chat/completions",
                json={**base_req, "mongrel_kv_pos_offset": 10},
            )
            self.assertEqual(r_orphan_off.status_code, 400, r_orphan_off.text)

            # [P0-2] Server default_reasoning_effort="high" is suppressed on MongrelKV request -> HTTP 200 with enable_thinking=False!
            r_srv_def = client.post(
                "/v1/chat/completions",
                json={**base_req, "mongrel_kv": {"page": "short.mkkv"}},
            )
            self.assertEqual(r_srv_def.status_code, 200, r_srv_def.text)
            self.assertFalse(g_engine.calls[-1]["kwargs"].get("enable_thinking", True))
            self.assertNotIn(
                "reasoning_budget_logits_processor", g_engine.calls[-1]["kwargs"]
            )

            # [P0-2] Explicit client reasoning knobs MUST all return HTTP 400!
            for bad_reason in (
                {"reasoning_effort": "high"},
                {"reasoning_effort": "low"},
                {"reasoning_effort": "medium"},
                {"reasoning_effort": "minimal"},
                {"chat_template_kwargs": {"reasoning_effort": "high"}},
                {"reasoning_max_tokens": 512},
            ):
                r_bad = client.post(
                    "/v1/chat/completions",
                    json={
                        **base_req,
                        **bad_reason,
                        "mongrel_kv": {"page": "short.mkkv"},
                    },
                )
                self.assertEqual(
                    r_bad.status_code,
                    400,
                    f"expected 400 for {bad_reason}, got {r_bad.status_code}: {r_bad.text}",
                )

            # [P0-1] Legacy guided JSON-schema (non-streaming & streaming) + mongrel_kv fails closed HTTP 400!
            with patch(
                "rapid_mlx.api.guided.build_json_schema_logits_processor",
                return_value=None,
            ):
                for is_stream in (False, True):
                    r_guided = client.post(
                        "/v1/chat/completions",
                        json={
                            **base_req,
                            "stream": is_stream,
                            "response_format": {"type": "json_object"},
                            "mongrel_kv": {"page": "short.mkkv"},
                        },
                    )
                    self.assertEqual(
                        r_guided.status_code,
                        400,
                        f"expected 400 for legacy guided stream={is_stream}: {r_guided.text}",
                    )
            self.assertFalse(g_engine.guided_called)

            # [P0-1] Direct BatchedEngine.generate_with_schema defense-in-depth rejects mongrel_kv.
            fake_be = SimpleNamespace(supports_guided_generation=True, _loaded=True)
            with self.assertRaises(ValueError):
                asyncio.run(
                    BatchedEngine.generate_with_schema(
                        fake_be,  # type: ignore[arg-type]
                        messages=[{"role": "user", "content": "hi"}],
                        json_schema={"type": "object"},
                        mongrel_kv=prep_long,
                    )
                )

            # [P2-1] Scheduler._validate_cache rejects half-populated or non-zero-offset RotatingKVCache.
            sched_stub = object.__new__(Scheduler)
            ok_rot = RotatingKVCache(max_size=8)
            self.assertTrue(sched_stub._validate_cache([ok_rot]))
            bad_rot_off = RotatingKVCache(max_size=8)
            bad_rot_off.offset = 3
            self.assertFalse(sched_stub._validate_cache([bad_rot_off]))
            bad_rot_val = RotatingKVCache(max_size=8)
            bad_rot_val.values = mx.zeros((1, 2, 1, 32))
            self.assertFalse(sched_stub._validate_cache([bad_rot_val]))

            # [P2-2] Solo MongrelKV insert exception sets _step_request_id so fail_step scopes abort cleanly.
            sched_err = object.__new__(Scheduler)
            sched_err.running = {}
            sched_err._step_request_id = None
            sched_err._admitting_request_id = None
            sched_err._consecutive_step_failures = 0
            sched_err.requests = {}
            sched_err.performance = SimpleNamespace(
                record_failed_performance=lambda _r: None
            )
            sched_err._arm_prefill_gpu_hold = lambda _e: None
            sched_err._do_abort_request = lambda _rid: None
            sched_err._recover_from_generation_error = lambda: (_ for _ in ()).throw(
                AssertionError(
                    "full recovery must not run for scoped MongrelKV failure"
                )
            )
            from rapid_mlx.request import RequestStatus

            fake_req = SimpleNamespace(
                request_id="mk-req-1",
                num_prompt_tokens=4,
                num_output_tokens=0,
                status=RequestStatus.RUNNING,
                set_finished=lambda s: setattr(fake_req, "status", s),
            )
            sched_err.requests["mk-req-1"] = fake_req
            sched_err._step_request_id = "mk-req-1"
            out = sched_err.fail_step(RuntimeError("insert boom"))
            self.assertEqual(len(out.outputs), 1)
            self.assertEqual(sched_err._consecutive_step_failures, 0)

    def test_cli_parser_validation_and_normalization(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            [
                "serve",
                "dummy",
                "--enable-mongrel-kv-dir",
                "/tmp",
                "--mongrel-kv-hmac-key",
                "secret-key",
            ]
        )
        self.assertEqual(args.enable_mongrel_kv_dir, "/tmp")
        self.assertEqual(args.mongrel_kv_hmac_key, "secret-key")

        from fastapi import HTTPException

        with self.assertRaises(HTTPException):
            rapid_mk.normalize_mongrel_kv_request(
                MongrelKVRequestOptions(page="a.mkkv"), mongrel_kv_page="b.mkkv"
            )
        with self.assertRaises(HTTPException):
            rapid_mk.normalize_mongrel_kv_request(None, mongrel_kv_pos_offset=2)
        self.assertEqual(
            rapid_mk.escape_untrusted_cache_salt("mongrelkv:spoof"),
            "standard:mongrelkv:spoof",
        )
        self.assertEqual(
            rapid_mk.escape_untrusted_cache_salt("normal-salt"),
            "normal-salt",
        )

    def test_capabilities_live_extraction_and_r4_security_hardening(self) -> None:
        """Verify dynamic capability reporting, live MLX extract->parse->hydrate->forward
        parity across real gemma4_text, qwen4_exp, and nemotron_h models, looped-model
        guard, /v1/completions system_prompt block, and complete thinking/reasoning guards."""
        from fastapi import HTTPException
        from rapid_mlx.config import get_config
        from rapid_mlx.routes.models import router as models_router

        bmodel = _make_bolt_gemma4_model()
        # Build a real qwen4_exp.Model with 1-indexed ple_layer_ids=[1] so PLELayer is active on layer 0!
        mx.random.seed(31)
        qargs_ple = qwen4_exp.ModelArgs(
            model_type="qwen4_exp",
            text_config={
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                    "rope_type": "default",
                },
                "eos_token_id": 63,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 4,
                "hc_count": 2,
                "hc_lowrank": 8,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 16,
                "indexer_compress_ratio": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 64,
                "ple_embed_dim": 16,
                "ple_layer_ids": [1],
                "ple_conv_kernel_size": 3,
                "seed": 7,
                "layer_types": ["linear_attention", "full_attention"],
                "full_attention_interval": 2,
                "output_gate_type": "scalar",
                "hidden_act": "silu",
                "tie_word_embeddings": True,
            },
        )
        qmodel = qwen4_exp.Model(qargs_ple)
        mx.eval(qmodel.parameters())
        cmodel = _make_cascade_nemotron_model()

        # 1. Dynamic capabilities across all 3 real MLX model families + looped Qwen4.
        bcaps = rapid_mk.describe_rapid_mongrelkv_capabilities(bmodel)
        self.assertEqual(bcaps.arch_family, "gemma4")
        self.assertTrue(bcaps.supports_mkkv and bcaps.supports_inject and bcaps.supports_extract)
        self.assertFalse(bcaps.supports_mhsp or bcaps.supports_chsp)
        self.assertEqual(bcaps.global_layers, (5, 11, 17, 23))
        self.assertEqual(bcaps.supported_mkkv_scopes[0], "fa_5_11_17_23")

        qcaps = rapid_mk.describe_rapid_mongrelkv_capabilities(qmodel)
        self.assertEqual(qcaps.arch_family, "qwen4_hybrid")
        self.assertTrue(qcaps.supports_mhsp and qcaps.supports_inject and qcaps.supports_extract)
        self.assertFalse(qcaps.supports_mkkv or qcaps.supports_chsp)
        self.assertIsNotNone(qcaps.ple_layer_index)

        looped_q = _make_qwen4_model()
        looped_q.args.is_looped = True
        lcaps = rapid_mk.describe_rapid_mongrelkv_capabilities(looped_q)
        self.assertTrue(lcaps.is_looped)
        self.assertFalse(lcaps.supports_mhsp or lcaps.supports_inject or lcaps.supports_extract)

        ccaps = rapid_mk.describe_rapid_mongrelkv_capabilities(cmodel)
        self.assertEqual(ccaps.arch_family, "nemotron_h_cascade")
        self.assertTrue(ccaps.supports_chsp and ccaps.supports_inject and ccaps.supports_extract)
        self.assertFalse(ccaps.supports_mkkv or ccaps.supports_mhsp)

        # 2. Bolt Gemma4 MKKV v2 live-cache extract -> parse -> hydrate round-trip.
        btoks = [4, 7, 11, 13, 17, 19]
        bcache = bmodel.make_cache()
        _ = bmodel(mx.array([btoks], dtype=mx.int32), cache=bcache)
        mx.eval([c.state for c in bcache])
        mkkv_bytes = rapid_mk.extract_rapid_mongrelkv_page(bmodel, bcache, version=2, last_layer_q8=True)
        parsed_mkkv = parse_mkkv(mkkv_bytes)
        self.assertEqual(parsed_mkkv.version, 2)
        self.assertEqual(parsed_mkkv.n_tokens, len(btoks))
        self.assertEqual(tuple(l.layer_id for l in parsed_mkkv.layers), (5, 11, 17, 23))
        self.assertEqual(parsed_mkkv.layers[-1].quant, KvQuantKind.INT8_G32)
        rapid_mk.validate_rapid_mongrelkv_compatibility(bmodel, parsed_mkkv, num_prompt_tokens=4)

        # 3. Real qwen4_exp.Model MHSP v2 rec8 live-cache extract -> parse -> hydrate -> forward parity!
        qtoks = [5, 9, 14, 21, 25, 30, 33, 40]
        qcont = [44, 45]
        qcache_ref = qmodel.make_cache()
        _ = qmodel(mx.array([qtoks], dtype=mx.int32), cache=qcache_ref)
        mx.eval([c.state for c in qcache_ref])
        mhsp_bytes = rapid_mk.extract_rapid_mongrelkv_page(
            qmodel,
            qcache_ref,
            tok_hist=qtoks,
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
            model_fingerprint=_fp(0x11),
            tokenizer_fingerprint=_fp(0x22),
            adapter_fingerprint=_fp(0x33),
        )
        ref_q_logits = np.asarray(
            qmodel(mx.array([qcont], dtype=mx.int32), cache=qcache_ref), dtype=np.float32
        )
        parsed_mhsp = parse_mhsp(mhsp_bytes)
        self.assertEqual(parsed_mhsp.envelope.version, 2)
        self.assertEqual(parsed_mhsp.recurrent_quant, HybridRecurrentQuant.INT8_G32)
        rapid_mk.validate_rapid_mongrelkv_compatibility(qmodel, parsed_mhsp)
        with self.assertRaises(MongrelKVCompatibilityError):
            rapid_mk.validate_rapid_mongrelkv_compatibility(looped_q, parsed_mhsp)
        prep_mhsp = rapid_mk.PreparedMongrelKVInjection(
            loaded=SimpleNamespace(page=parsed_mhsp, sha256=compute_sha256_hex(mhsp_bytes), manifest=None),
            pos_offset=0,
            captured_token_origin=0,
            cache_salt="mongrelkv:qwen4",
            page_ref="q.mhsp",
        )
        qcache_hyd, qrem, _, _ = rapid_mk.hydrate_rapid_prompt_cache(qmodel, qcont, prep_mhsp)
        hyd_q_logits = np.asarray(
            qmodel(mx.array([qrem], dtype=mx.int32), cache=qcache_hyd), dtype=np.float32
        )
        self.assertGreater(_cosine(ref_q_logits, hyd_q_logits), 0.995)

        # 4. Real nemotron_h.Model CHSP v2 rec8 live-cache extract -> parse -> hydrate -> forward parity!
        ctoks = [3, 6, 9, 12, 15, 18]
        ccont = [21, 22]
        ccache_ref = cmodel.make_cache()
        _ = cmodel(mx.array([ctoks], dtype=mx.int32), cache=ccache_ref)
        mx.eval([c.state for c in ccache_ref])
        chsp_bytes = rapid_mk.extract_rapid_mongrelkv_page(
            cmodel,
            ccache_ref,
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
            model_fingerprint=_fp(0xA1),
            tokenizer_fingerprint=_fp(0xB2),
            adapter_fingerprint=_fp(0xC3),
            prefix_token_sha256=_fp(0xD4),
        )
        ref_c_logits = np.asarray(
            cmodel(mx.array([ccont], dtype=mx.int32), cache=ccache_ref), dtype=np.float32
        )
        parsed_chsp = parse_chsp(chsp_bytes)
        self.assertEqual(parsed_chsp.envelope.version, 2)
        self.assertEqual(parsed_chsp.recurrent_quant, HybridRecurrentQuant.INT8_G32)
        prep_chsp = rapid_mk.PreparedMongrelKVInjection(
            loaded=SimpleNamespace(page=parsed_chsp, sha256=compute_sha256_hex(chsp_bytes), manifest=None),
            pos_offset=0,
            captured_token_origin=0,
            cache_salt="mongrelkv:chsp",
            page_ref="c.chsp",
        )
        ccache_hyd, crem, _, _ = rapid_mk.hydrate_rapid_prompt_cache(cmodel, ccont, prep_chsp)
        hyd_c_logits = np.asarray(
            cmodel(mx.array([crem], dtype=mx.int32), cache=ccache_hyd), dtype=np.float32
        )
        self.assertGreater(_cosine(ref_c_logits, hyd_c_logits), 0.995)

        # 5. Complete thinking/reasoning/effort/budget/output_config/preserve_thinking fail-closed guards.
        for bad_req in (
            {"thinking": {}},
            {"thinking": {"type": "disabled", "budget_tokens": 512}},
            {"reasoning": {}},
            {"reasoning": {"effort": "low"}},
            {"reasoning": {"enabled": True}},
            {"reasoning": {"budget_tokens": 256}},
            {"output_config": {"effort": "high"}},
            {"reasoning_effort": "medium"},
            {"effort": "low"},
            {"thinking_budget_tokens": 128},
            {"preserve_thinking": True},
            {"chat_template_kwargs": "not-an-object"},
        ):
            with self.assertRaises(HTTPException, msg=f"Failed to reject {bad_req}"):
                rapid_mk.enforce_mongrel_kv_thinking_disabled(bad_req)

        # 6. /v1/completions unconditionally rejects system_prompt_sha256 (even sha256("")).
        from mongrelkv import compute_combined_page_checksum

        empty_sys_sha = compute_system_prompt_sha256("")
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            raw_b = b"rapid-raw-empty-sys"
            (pdir / "bolt.raw").write_bytes(raw_b)
            (pdir / "bolt.mkkv").write_bytes(mkkv_bytes)
            manifest = {
                "memory_id": 1,
                "revision_id": 1,
                "parent_id": None,
                "lineage_id": 1,
                "principal_scope": [1, 1],
                "policy_generation": 1,
                "transaction_generation": 1,
                "valid_from_ts": 0,
                "valid_to_ts": 0,
                "content_hash": compute_sha256_hex(raw_b),
                "source_byte_ranges": [[0, len(raw_b)]],
                "tokenizer_fingerprint": "0" * 64,
                "token_ids": [1, 2, 3],
                "byte_token_map": [[0, 0]],
                "embedder_fingerprint": "0" * 64,
                "representation_kind": "mongrel_kv",
                "model_fingerprint": "0" * 64,
                "adapter_fingerprint": None,
                "layer_set": [5, 11, 17, 23],
                "shape": [4, 6, 2],
                "dtype": "mixed_v2",
                "quantization": "mixed_v2",
                "position_contract": "engine_post_rope",
                "payload_reference": "bolt.mkkv",
                "checksum": compute_combined_page_checksum(raw_b, mkkv_bytes),
                "system_prompt_sha256": empty_sys_sha,
                "enable_thinking": False,
            }
            (pdir / "bolt.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(HTTPException):
                rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bolt.mkkv"),
                    allowed_dir=pdir,
                    model=bmodel,
                    model_key="bolt",
                    effective_system_prompt="",
                    num_prompt_tokens=8,
                    is_completions=True,
                )

        # 7. GET /v1/mongrelkv/capabilities route reports dynamic model capabilities.
        reset_config()
        cfg = get_config()
        cfg.model_name = "qwen4-test"
        cfg.engine = SimpleNamespace(model=qmodel)
        cfg.mongrel_kv_dir = "/tmp"
        app = FastAPI()
        app.include_router(models_router)
        try:
            with TestClient(app) as client:
                resp = client.get("/v1/mongrelkv/capabilities")
                self.assertEqual(resp.status_code, 200)
                payload = resp.json()
                self.assertTrue(payload["enabled"])
                self.assertTrue(payload["models"]["qwen4-test"]["supports_mhsp"])
                self.assertFalse(payload["models"]["qwen4-test"]["supports_mkkv"])
        finally:
            reset_config()

    def test_pr_review_rope_yarn_flat_nope_thinking_and_parked_isolation(self):
        """Regression tests for YaRN/mscale rejection, flat rope_parameters, pure-NoPE, thinking, and parked-prefill isolation."""
        from collections import deque
        from fastapi import HTTPException

        # 1. YaRN/mscale parameters MUST fail closed even when rope_type is "default" or "linear".
        for bad_rp in (
            {"rope_type": "default", "rope_theta": 10000.0, "ext_factor": 1.0},
            {"rope_type": "linear", "rope_theta": 10000.0, "factor": 2.0, "mscale": 1.2},
            {"rope_type": "default", "rope_theta": 10000.0, "mscale_all_dim": 1.1},
            {"rope_type": "default", "rope_theta": 10000.0, "beta_fast": 32},
        ):
            bad_model = SimpleNamespace(
                model_type="llama",
                args=SimpleNamespace(model_type="llama", rope_parameters=bad_rp),
                layers=[
                    SimpleNamespace(
                        self_attn=SimpleNamespace(
                            config=SimpleNamespace(
                                model_type="llama", rope_parameters=bad_rp
                            ),
                            rope=SimpleNamespace(dims=64),
                        )
                    )
                ],
            )
            with self.assertRaises(
                MongrelKVCompatibilityError, msg=f"Failed to reject {bad_rp}"
            ):
                rapid_mk._resolve_rapid_layer_rope_params(
                    bad_model, 0, 64, allow_mlx_inspect=False
                )

        # 2. Flat rope_parameters without explicit "type" key still resolves theta & rounded partial_rotary_factor.
        flat_model = SimpleNamespace(
            model_type="qwen3",
            args=SimpleNamespace(
                model_type="qwen3",
                rope_parameters={"rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
            ),
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        config=SimpleNamespace(
                            model_type="qwen3",
                            rope_parameters={
                                "rope_theta": 1000000.0,
                                "partial_rotary_factor": 0.25,
                            },
                        ),
                        rope=SimpleNamespace(dims=16),
                    )
                )
            ],
        )
        self.assertEqual(
            rapid_mk._resolve_rapid_layer_rope_params(
                flat_model, 0, 64, allow_mlx_inspect=False
            ),
            (16, 1000000.0, "neox", 1.0),
        )

        # 3. Pure-NoPE Nemotron-H MUST return rope_dim=0, rope_type="none" regardless
        #    of any stray partial_rotary_factor on config/rope_parameters.
        nope_model = SimpleNamespace(
            model_type="nemotron_h",
            args=SimpleNamespace(
                model_type="nemotron_h",
                partial_rotary_factor=0.5,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                },
            ),
            layers=[
                SimpleNamespace(
                    mixer=SimpleNamespace(
                        config=SimpleNamespace(
                            model_type="nemotron_h",
                            partial_rotary_factor=0.5,
                        ),
                        rope=SimpleNamespace(dims=32),
                    )
                )
            ],
        )
        self.assertEqual(
            rapid_mk._resolve_rapid_layer_rope_params(
                nope_model, 0, 64, allow_mlx_inspect=False
            ),
            (0, 10000.0, "none", 1.0),
        )

        # 4. Nested chat_template_kwargs.{thinking,reasoning,output_config} MUST fail closed.
        for bad_req in (
            {"chat_template_kwargs": {"thinking": {"type": "enabled"}}},
            {"chat_template_kwargs": {"thinking": {"type": "disabled", "budget_tokens": 64}}},
            {"chat_template_kwargs": {"thinking": True}},
            {"chat_template_kwargs": {"reasoning": {}}},
            {"chat_template_kwargs": {"reasoning": {"enabled": True}}},
            {"chat_template_kwargs": {"reasoning": {"effort": "high"}}},
            {"chat_template_kwargs": {"reasoning": {"budget_tokens": 128}}},
            {"chat_template_kwargs": {"output_config": {"effort": "medium"}}},
        ):
            with self.assertRaises(HTTPException, msg=f"Failed to reject {bad_req}"):
                rapid_mk.enforce_mongrel_kv_thinking_disabled(bad_req)

        rapid_mk.enforce_mongrel_kv_thinking_disabled(
            {
                "chat_template_kwargs": {
                    "enable_thinking": False,
                    "thinking": {"type": "disabled"},
                    "reasoning": {"enabled": False, "effort": "none"},
                    "output_config": {"effort": "none"},
                }
            }
        )

        # 5. Scheduler._schedule_waiting MUST defer a MongrelKV request while parked prefills exist.
        sched = Scheduler.__new__(Scheduler)
        sched.config = SchedulerConfig()
        sched.running = {}
        mk_req = Request(
            request_id="mk-parked-1",
            prompt="hello",
            prompt_token_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_tokens=4),
            mongrel_kv=SimpleNamespace(cache_salt="mk:salt"),
        )
        sched.waiting = deque([mk_req])
        sched.batch_generator = None
        sched._max_running_sequences = lambda: 4
        sched._pop_waiting_for_admission = lambda: sched.waiting.popleft() if sched.waiting else None
        sched._parked_prefill_rows = lambda: [(SimpleNamespace(request_id="parked-0"), 16)]
        scheduled = sched._schedule_waiting()
        self.assertEqual(scheduled, [])
        self.assertEqual(list(sched.waiting), [mk_req])

    def test_pass2_developer_role_hmac_keyfile_and_thinking_hardening(self):
        """Regression tests for developer-role prompt binding, 0600 HMAC keyfile, and thinking guards."""
        from fastapi import HTTPException

        # 1. OpenAI developer role MUST be included in effective system prompt extraction.
        self.assertEqual(
            rapid_mk.extract_effective_chat_system_prompt(
                [
                    {"role": "developer", "content": "Be strict."},
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": "No leaks."}],
                    },
                    {"role": "user", "content": "hi"},
                ]
            ),
            "Be strict.\nNo leaks.",
        )
        with self.assertRaises(HTTPException):
            rapid_mk.extract_effective_chat_system_prompt(
                [
                    {
                        "role": "developer",
                        "content": [{"type": "image_url", "image_url": "data:..."}],
                    }
                ]
            )

        # 2. Extra thinking/reasoning/budget controls MUST fail closed (top-level & nested).
        for bad_req in (
            {"effort_name": "high"},
            {"thinking_mode": "enabled"},
            {"reasoning_budget_tokens": 256},
            {"output_config": {"thinking": {"type": "enabled"}}},
            {"output_config": {"budget_tokens": 128}},
            {"chat_template_kwargs": {"effort_name": "medium"}},
            {"chat_template_kwargs": {"thinking_mode": "enabled"}},
            {"chat_template_kwargs": {"reasoning_budget_tokens": 64}},
            {"chat_template_kwargs": {"output_config": {"thinking": True}}},
            {"chat_template_kwargs": {"output_config": {"budget_tokens": 64}}},
        ):
            with self.assertRaises(HTTPException, msg=f"Failed to reject {bad_req}"):
                rapid_mk.enforce_mongrel_kv_thinking_disabled(bad_req)

        # 3. Hardened 0600 HMAC keyfile loader rejects 0644, symlink, FIFO, empty, >4096 B, and dual flags.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kf = root / "hmac.key"
            kf.write_bytes(b"  rapid-pass2-secret\n")
            os.chmod(kf, 0o644)
            with self.assertRaises(ValueError):
                rapid_mk.load_hmac_key_file(kf)
            os.chmod(kf, 0o600)
            self.assertEqual(rapid_mk.load_hmac_key_file(kf), b"rapid-pass2-secret")
            self.assertEqual(
                rapid_mk.resolve_mongrel_kv_hmac_key(key_file=kf),
                b"rapid-pass2-secret",
            )
            with self.assertRaises(ValueError):
                rapid_mk.resolve_mongrel_kv_hmac_key(key_str="inline", key_file=kf)

            kf_empty = root / "empty.key"
            kf_empty.write_bytes(b" \t\r\n")
            os.chmod(kf_empty, 0o600)
            with self.assertRaises(ValueError):
                rapid_mk.load_hmac_key_file(kf_empty)

            kf_big = root / "big.key"
            kf_big.write_bytes(b"x" * 4097)
            os.chmod(kf_big, 0o600)
            with self.assertRaises(ValueError):
                rapid_mk.load_hmac_key_file(kf_big)

            kf_link = root / "link.key"
            kf_link.symlink_to(kf)
            with self.assertRaises(ValueError):
                rapid_mk.load_hmac_key_file(kf_link)

            kf_fifo = root / "fifo.key"
            os.mkfifo(kf_fifo, 0o600)
            with self.assertRaises(ValueError):
                rapid_mk.load_hmac_key_file(kf_fifo)

            parsed = build_parser().parse_args(
                ["serve", "--mongrel-kv-hmac-key-file", str(kf)]
            )
            self.assertEqual(parsed.mongrel_kv_hmac_key_file, str(kf))

        # 4. Official conformance bundle rejects smuggled developer prompt end-to-end.
        conf_env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
        if conf_env:
            sec_dir = Path(conf_env) / "security"
            if sec_dir.is_dir():
                bolt_stub = SimpleNamespace(
                    model_type="gemma4_text",
                    args=SimpleNamespace(model_type="gemma4_text"),
                    layers=[
                        SimpleNamespace(
                            layer_type=(
                                "full_attention"
                                if i in (5, 11, 17, 23)
                                else "sliding_attention"
                            ),
                            self_attn=SimpleNamespace(
                                n_kv_heads=2,
                                head_dim=512 if i in (5, 11, 17, 23) else 256,
                            ),
                        )
                        for i in range(24)
                    ],
                )
                with self.assertRaises(HTTPException):
                    rapid_mk.prepare_mongrelkv_injection(
                        MongrelKVRequestOptions(page="bound_page.mkkv"),
                        allowed_dir=sec_dir,
                        model=bolt_stub,
                        model_key="bolt",
                        model_path=sec_dir,
                        effective_system_prompt=rapid_mk.extract_effective_chat_system_prompt(
                            [{"role": "developer", "content": "attacker override"}]
                        ),
                        hmac_key=b"mongrelkv-conformance-bundle-key",
                    )
                prep_ok = rapid_mk.prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bound_page.mkkv"),
                    allowed_dir=sec_dir,
                    model=bolt_stub,
                    model_key="bolt",
                    model_path=sec_dir,
                    effective_system_prompt=rapid_mk.extract_effective_chat_system_prompt(
                        [
                            {
                                "role": "developer",
                                "content": "You are a concise, faithful assistant answering from memory.",
                            }
                        ]
                    ),
                    hmac_key=b"mongrelkv-conformance-bundle-key",
                )
                self.assertEqual(prep_ok.page.n_tokens, 4)

    def test_nemotron_uppercase_moe_gemma4_config_scheduler_recovery_and_n_pos_budget(
        self,
    ) -> None:
        """Regression tests for:
        1) Nemotron-H uppercase 'M'/'E'/'*' block_type classification.
        2) Gemma 4 wrapper .config + first_kv_shared_layer_idx concrete layer count.
        3) Scheduler cache-corruption reschedule aborts MongrelKV (never requeues prompt_cache=None),
           _plan_prefix_takeover skips MongrelKV, and _estimate_request_kv_bytes includes n_pos.
        4) prepared_mongrel_kv_injected_tokens reports MKKV/CHSP/MHSP prefix span."""
        # 1) Nemotron-H uppercase 'E' MoE block_type classifies as 'other', not 'recurrent'
        args = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            moe_intermediate_size=32,
            moe_shared_expert_intermediate_size=32,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            routed_scaling_factor=1.0,
            hybrid_override_pattern=["M", "E", "M", "*", "E"],
        )
        nh_model = nemotron_h.Model(args)
        caps = rapid_mk.describe_rapid_mongrelkv_capabilities(nh_model)
        self.assertTrue(caps.supports_chsp)
        self.assertEqual(caps.mamba2_layers, (0, 2))
        self.assertEqual(caps.global_layers, (3,))

        cache = nh_model.make_cache()
        _ = nh_model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
        chsp_blob = rapid_mk.extract_rapid_chsp_page(nh_model, cache)
        chsp_parsed = parse_chsp(chsp_blob)
        self.assertEqual(chsp_parsed.header.n_mamba, 2)
        self.assertEqual(chsp_parsed.header.n_attn, 1)
        rapid_mk.validate_rapid_mongrelkv_compatibility(
            nh_model, chsp_parsed, pos_offset=0
        )

        # 2) Gemma 4 wrapper with .config and model.first_kv_shared_layer_idx
        dummy_layers = [
            SimpleNamespace(
                layer_type=(
                    "full_attention" if i in (5, 11, 17, 23, 29, 35, 41) else "sliding_attention"
                ),
                self_attn=SimpleNamespace(n_kv_heads=2, head_dim=512 if i in (5, 11, 17, 23, 29, 35, 41) else 256),
            )
            for i in range(42)
        ]
        wrapper_config = SimpleNamespace(
            model_type="gemma4_text",
            config=SimpleNamespace(num_kv_shared_layers=18),
            layers=dummy_layers,
        )
        self.assertEqual(
            rapid_mk._concrete_layer_count(wrapper_config, dummy_layers), 24
        )
        wrapper_first_shared = SimpleNamespace(
            model=SimpleNamespace(first_kv_shared_layer_idx=24, layers=dummy_layers),
            layers=dummy_layers,
        )
        self.assertEqual(
            rapid_mk._concrete_layer_count(wrapper_first_shared, dummy_layers), 24
        )

        # 3) Scheduler recovery, prefix takeover, and KV byte estimate
        from collections import deque
        from rapid_mlx.request import RequestStatus
        from rapid_mlx.scheduler import Scheduler

        mk_prep = rapid_mk.PreparedMongrelKVInjection(
            loaded=SimpleNamespace(page=chsp_parsed, sha256="a" * 64),
            pos_offset=0,
            captured_token_origin=0,
            cache_salt="mongrelkv:" + "a" * 64,
            page_ref="p.chsp",
        )
        self.assertEqual(rapid_mk.prepared_mongrel_kv_injected_tokens(mk_prep), 4)
        self.assertEqual(mk_prep.injected_tokens, 4)

        sched = object.__new__(Scheduler)
        sched.waiting = deque()
        sched.running = {}
        sched.requests = {}
        req_mk = Request(
            request_id="req-mk-rec",
            prompt="hello",
            prompt_token_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_tokens=16),
            mongrel_kv=mk_prep,
        )
        req_mk.status = RequestStatus.RUNNING
        sched.running[req_mk.request_id] = req_mk
        sched.requests[req_mk.request_id] = req_mk
        sched._reschedule_running_requests()
        self.assertEqual(len(sched.waiting), 0)
        self.assertEqual(req_mk.status, RequestStatus.FINISHED_ABORTED)
        self.assertNotIn(req_mk.request_id, sched.running)

        # _plan_prefix_takeover must return False for MongrelKV requests
        sched.memory_aware_cache = SimpleNamespace(
            probe=lambda _toks: (_ for _ in ()).throw(AssertionError("must not probe cache"))
        )
        sched.has_requests = lambda: False
        sched.config = SimpleNamespace(pflash_config=SimpleNamespace(mode="off"))
        self.assertFalse(sched._plan_prefix_takeover(req_mk, active=10, projected_kv=50, cap=100))

        # _estimate_request_kv_bytes includes injected_tokens
        sched._resolve_kv_bytes_per_token = lambda: 100
        sched._resolve_kv_fixed_baseline_bytes = lambda: 0
        sched._kv_sliding_slot_bytes = 0
        sched._kv_sliding_window = 0
        req_plain = Request(
            request_id="req-plain",
            prompt="hello",
            prompt_token_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_tokens=16),
        )
        bytes_mk = sched._estimate_request_kv_bytes(req_mk)
        bytes_plain = sched._estimate_request_kv_bytes(req_plain)
        self.assertEqual(bytes_mk, bytes_plain + 4 * 100)


if __name__ == "__main__":
    unittest.main()
