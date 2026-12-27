# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MTP sidecars attach with the quantization layout they were saved with."""

import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
pytest.importorskip("mlx_lm")

import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from rapid_mlx.models import qwen4_exp as q4  # noqa: E402
from rapid_mlx.spec_decode.mtp import qwen4_exp_inject as inject  # noqa: E402

pytestmark = [
    pytest.mark.requires_mlx,
    pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal"),
]


def config():
    return q4.TextModelArgs(
        hidden_size=256,
        hc_count=4,
        hc_lowrank=64,
        num_hidden_layers=2,
        vocab_size=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        layer_types=["linear_attention", "linear_attention"],
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=8,
        indexer_compress_ratio=2,
        ple_layer_ids=[],
        eos_token_id=63,
        mtp_num_hidden_layers=1,
    )


def target():
    mx.random.seed(7)
    model = q4.TextModel(config())
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, bits=4, group_size=64)
    model.eval()
    # A loaded checkpoint carries this receipt; the head loader requires it.
    model.norm_convention_receipt = {"source_convention": "zero_centered"}
    return model


def unquantized_head(model, monkeypatch):
    """The head module tree with full-precision linears, built by the loader."""
    with monkeypatch.context() as patch:
        patch.setattr(nn, "quantize", lambda *args, **kwargs: None)
        head = inject._build_mtp(model)
    mx.eval(head.parameters())
    return head


def mixed_8bit(path, module):
    """oQ8e-style head: 8/g128 attention, 8/g64 elsewhere, unquantized router."""
    if not hasattr(module, "to_quantized") or path.endswith("mlp.gate"):
        return False
    if ".self_attn." in path and int(module.weight.shape[-1]) % 128 == 0:
        return {"group_size": 128, "bits": 8}
    return {"group_size": 64, "bits": 8}


def save_sidecar(tmp_path, head):
    weights = {f"mtp.{k}": v for k, v in tree_flatten(head.parameters())}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    return weights


def layout(head):
    """Quantized modules by path; the attach fast path fuses expert gate/up."""
    found = {}
    for path, module in head.named_modules():
        if not (hasattr(module, "bits") and hasattr(module, "group_size")):
            continue
        plan = (module.bits, module.group_size)
        if path.endswith("switch_mlp.gate_up_proj"):
            stem = path.removesuffix("gate_up_proj")
            found[stem + "gate_proj"] = found[stem + "up_proj"] = plan
        else:
            found[path] = plan
    return found


def test_mixed_8bit_sidecar_attaches_with_its_own_layout(tmp_path, monkeypatch):
    model = target()
    head = unquantized_head(model, monkeypatch)
    assert layout(head) == {}
    nn.quantize(head, class_predicate=mixed_8bit)
    mx.eval(head.parameters())
    saved = save_sidecar(tmp_path, head)
    expected = layout(head)
    assert {v for v in expected.values()} == {(8, 64), (8, 128)}

    assert inject.inject_qwen4_exp_mtp_support(model, mtp_sidecar=tmp_path)

    assert layout(model.mtp) == expected
    assert not hasattr(model.mtp.layers[0].mlp.gate, "bits")
    loaded = dict(tree_flatten(model.mtp.parameters()))
    compared = 0
    for key, value in saved.items():
        name = key.removeprefix("mtp.")
        if name.endswith("norm.weight") or name not in loaded:
            continue  # norm convention rewrites; fused expert gate/up renamed
        assert mx.array_equal(loaded[name], value).item(), name
        compared += 1
    assert compared > len(saved) // 2
    tokens = mx.arange(4)[None, :] % 63
    _, hidden = model(tokens, return_hidden=True)
    logits = model.mtp_forward(hidden, tokens, model.make_mtp_cache())
    mx.eval(logits)
    assert mx.all(mx.isfinite(logits)).item()


def test_4bit_sidecar_keeps_the_previous_layout(tmp_path):
    model = target()
    head = inject._build_mtp(model)
    mx.eval(head.parameters())
    save_sidecar(tmp_path, head)
    expected = layout(head)
    assert (4, 64) in set(expected.values())

    assert inject.inject_qwen4_exp_mtp_support(model, mtp_sidecar=tmp_path)

    assert layout(model.mtp) == expected


def test_inconsistent_scales_refuse_attachment(tmp_path, monkeypatch):
    model = target()
    head = unquantized_head(model, monkeypatch)
    nn.quantize(head, class_predicate=mixed_8bit)
    mx.eval(head.parameters())
    weights = save_sidecar(tmp_path, head)
    key = "mtp.layers.0.self_attn.q_proj.scales"
    weights[key] = mx.concatenate([weights[key], weights[key][..., :1]], axis=-1)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)

    assert not inject.inject_qwen4_exp_mtp_support(model, mtp_sidecar=tmp_path)
    assert not hasattr(model, "mtp")
