# SPDX-License-Identifier: Apache-2.0
"""GPU parity and fail-closed contracts for original Qwen4 HC kernels."""

from collections import Counter
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
pytest.importorskip("mlx_lm")
import mlx.nn as nn

from rapid_mlx import qwen4_fastpath_stats as stats
from rapid_mlx.kernels import qwen4_fused_hc as kernels
from rapid_mlx.models import qwen4_exp as q4

pytestmark = [
    pytest.mark.requires_mlx,
    pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal HC kernels"),
]


def hc(
    rows, dtype, bits=4, group=64, combine=True, hidden=256, count=4, norm_dtype=None
):
    mx.random.seed(42)
    module = q4.GatedResidual(
        SimpleNamespace(
            hidden_size=hidden, hc_lowrank=64, hc_count=count, rms_norm_eps=1e-6
        ),
        use_combine=combine,
    )
    module.set_dtype(dtype)
    # Nonzero norm deltas exercise the zero-centered weight convention.
    nd = norm_dtype if norm_dtype is not None else dtype
    module.hc_norm.weight = (mx.random.normal((count * hidden,)) * 0.1).astype(nd)
    if bits:
        nn.quantize(module, bits=bits, group_size=group)
    module.eval()
    x = mx.random.normal((1, rows, count * hidden)).astype(dtype)
    write = (
        mx.random.normal((1, rows, hidden)).astype(dtype),
        mx.random.uniform(shape=(1, rows, count)).astype(dtype),
    )
    return module, x, write


def parity(a, b, label, tolerance=0.04):
    left = a if isinstance(a, tuple) else (a,)
    right = b if isinstance(b, tuple) else (b,)
    assert len(left) == len(right)
    for i, (x, y) in enumerate(zip(left, right)):
        mx.eval(x, y)
        diff = mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32))).item()
        print(f"{label}[{i}] max_abs_diff={diff:.8g}")
        assert mx.all(mx.isfinite(y)).item()
        assert diff <= tolerance


def compare(module, x, write, label):
    q4.set_qwen4_fused_hc_mode(module, "stock")
    expected = module(x, write=write)
    mx.eval(expected)
    q4.set_qwen4_fused_hc_mode(module, "fused")
    actual = module(x, write=write)
    parity(expected, actual, label)
    receipt = q4.qwen4_fused_hc_stats(module)
    assert receipt["fused_calls"] > 0
    assert receipt["fallbacks"] == 0
    assert receipt["packed_modules"] == 0


@pytest.mark.parametrize("rows", [1, 2, 8, 2048])
@pytest.mark.parametrize("bits,group", [(4, 64), (4, 32), (8, 64), (8, 32), (None, 64)])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("write_pending", [False, True])
@pytest.mark.parametrize("combine", [False, True])
def test_hc_parity(rows, bits, group, dtype, write_pending, combine):
    module, x, write = hc(rows, dtype, bits, group, combine)
    compare(
        module,
        x,
        write if write_pending else None,
        f"rows={rows} bits={bits} group={group} dtype={dtype} write={write_pending} combine={combine}",
    )


@pytest.mark.parametrize("rows", list(range(3, 17)) + [17, 4096])
def test_all_verify_widths_and_chunk_boundary(rows):
    module, x, write = hc(rows, mx.bfloat16)
    compare(module, x, write, f"boundary rows={rows}")


def config(ple=False):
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
        ple_layer_ids=[2] if ple else [],
        ple_embed_dim=256,
        heads_per_ngram=1,
        ngram_vocab_size_base=32,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=1,
        eos_token_id=63,
        mtp_num_hidden_layers=1,
    )


@pytest.mark.parametrize("rows", [1, 4, 8, 64, 2048])
def test_full_decoder_with_ple(rows):
    mx.random.seed(17)
    model = q4.TextModel(config(ple=True))
    model.set_dtype(mx.bfloat16)
    # Quantize HC only: PLE's small embedding shards retain their own layout.
    for _, module in model.named_modules():
        if isinstance(module, q4.GatedResidual):
            nn.quantize(module, bits=4, group_size=64)
    model.eval()
    tokens = mx.arange(rows)[None, :] % 63
    q4.set_qwen4_fused_hc_mode(model, "stock")
    expected = model(tokens, return_hidden=True)
    mx.eval(expected)
    q4.set_qwen4_fused_hc_mode(model, "fused")
    actual = model(tokens, return_hidden=True)
    parity(expected, actual, f"PLE model rows={rows}", tolerance=0.08)
    receipt = q4.qwen4_fused_hc_stats(model)
    assert receipt["fused_calls"] == 5
    assert receipt["fallbacks"] == 0


@pytest.mark.parametrize("rows", [1, 2, 8, 2048])
@pytest.mark.parametrize("write_pending", [False, True])
def test_fp32_norm_weight_with_bf16_checkpoint_layout(rows, write_pending):
    module, x, write = hc(rows, mx.bfloat16, bits=4, group=64, norm_dtype=mx.float32)
    compare(
        module,
        x,
        write if write_pending else None,
        f"fp32_norm rows={rows} write={write_pending}",
    )


@pytest.mark.parametrize("rows", [1, 2, 8, 2048])
def test_native_mtp_end_to_end(rows):
    from rapid_mlx.spec_decode.mtp.qwen4_exp_inject import inject_qwen4_exp_mtp_support

    mx.random.seed(22)
    model = q4.TextModel(config())
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, bits=4, group_size=64)
    model.eval()
    assert inject_qwen4_exp_mtp_support(model, allow_random_init=True)
    model.mtp.set_dtype(mx.bfloat16)
    tokens = mx.arange(rows)[None, :] % 63

    def run_target(mode):
        q4.set_qwen4_fused_hc_mode(model, mode)
        logits, hidden = model(tokens, return_hidden=True)
        mx.eval(logits, hidden)
        return logits, hidden

    def run_draft(mode, hidden):
        q4.set_qwen4_fused_hc_mode(model, mode)
        draft = model.mtp_forward(
            hidden, tokens, model.make_mtp_cache(), return_hidden=True
        )
        mx.eval(draft)
        return draft

    stock_target = run_target("stock")
    fused_target = run_target("fused")
    parity(
        stock_target,
        fused_target,
        f"MTP target rows={rows}",
        tolerance=0.12 if rows > 16 else 0.08,
    )
    parity(
        run_draft("stock", stock_target[1]),
        run_draft("fused", stock_target[1]),
        f"MTP draft rows={rows}",
        tolerance=0.2 if rows > 16 else 0.08,
    )
    receipt = q4.qwen4_fused_hc_stats(model)
    assert receipt["fused_calls"] == 8
    assert receipt["fallbacks"] == 0


def test_environment_and_explicit_selection(monkeypatch):
    module, x, _ = hc(1, mx.bfloat16)
    counts = Counter()
    token = stats._active.set(counts)
    try:
        monkeypatch.setenv("RAPID_MLX_QWEN4_FUSED_HC", "0")
        expected = module(x)
        assert counts["hc.fallback.disabled"] == 1
        assert module.fused_hc_calls == 0
        q4.set_qwen4_fused_hc_mode(module)
        parity(expected, module(x), "explicit override")
        assert counts["hc.hit"] == 1
        q4.set_qwen4_fused_hc_mode(module, "stock")
        mx.eval(module(x))
        assert counts["hc.fallback.disabled"] == 2
        assert q4.qwen4_fused_hc_mode_counts(module) == {"stock": 1, "fused": 0}
        with pytest.raises(ValueError):
            q4.set_qwen4_fused_hc_mode(module, "invalid")
    finally:
        stats._active.reset(token)


@pytest.mark.parametrize(
    "case,reason",
    [
        ("geometry", "geometry"),
        ("training", "training"),
        ("fp32", "activation_dtype"),
        ("bias", "unsupported_projection"),
        ("quant", "unsupported_projection"),
        ("write_dtype", "write"),
        ("write_shape", "write"),
    ],
)
def test_decline_and_recording(case, reason):
    module, x, write = hc(
        2, mx.bfloat16, bits=None, count=3 if case == "geometry" else 4
    )
    if case == "training":
        module.train()
    elif case == "fp32":
        module.set_dtype(mx.float32)
        x = x.astype(mx.float32)
    elif case == "bias":
        module.input_mix_weight_down = nn.Linear(x.shape[-1], 64, bias=True)
        module.input_mix_weight_down.set_dtype(mx.bfloat16)
    elif case == "quant":
        nn.quantize(module, mode="mxfp4", bits=4, group_size=32)
    if case == "write_dtype":
        write = (write[0].astype(mx.float32), write[1])
    elif case == "write_shape":
        write = (write[0][:, :1], write[1])  # Stock broadcasting remains valid.
    else:
        write = None
    q4.set_qwen4_fused_hc_mode(module, "stock")
    expected = module(x, write=write)
    q4.set_qwen4_fused_hc_mode(module)
    counts = Counter()
    token = stats._active.set(counts)
    try:
        parity(expected, module(x, write=write), case, tolerance=0)
        assert module.fused_hc_fallback_reasons == {reason: 1}
        assert counts[f"hc.fallback.{reason}"] == 1
    finally:
        stats._active.reset(token)


def test_runtime_failure_is_cached_and_falls_back(monkeypatch, caplog):
    module, x, write = hc(2, mx.bfloat16)
    kernels._VALIDATED.clear()
    kernels._FAILED.clear()
    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("forced compilation failure")

    monkeypatch.setattr(kernels, "_kernel", fail)
    q4.set_qwen4_fused_hc_mode(module, "stock")
    expected = module(x, write=write)
    q4.set_qwen4_fused_hc_mode(module)
    try:
        for _ in range(2):
            parity(expected, module(x, write=write), "runtime failure", tolerance=0)
        assert len(calls) == 1
        assert module.fused_hc_fallback_reasons == {"runtime_error": 2}
        assert caplog.text.count("HC specialization failed") == 1
    finally:
        kernels._FAILED.clear()


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 6, 8, 16])
def test_small_path_uses_two_launches(monkeypatch, rows, pending):
    module, x, write = hc(rows, mx.bfloat16)
    original = kernels._kernel
    launches = []

    def capture(*args, **kwargs):
        kernel = original(*args, **kwargs)

        def run(**launch):
            launches.append((args, launch))
            return kernel(**launch)

        return run

    monkeypatch.setattr(kernels, "_kernel", capture)
    q4.set_qwen4_fused_hc_mode(module)
    mx.eval(module(x, write=write if pending else None))
    assert module.fused_hc_calls == 1
    assert [args[0] for args, _ in launches] == ["norm", "up"]
    assert len(launches[0][1]["output_shapes"]) == (3 if pending else 2)


@pytest.mark.parametrize("bits", [3, 6])
@pytest.mark.parametrize("rows", [1, 2048])
def test_general_affine_uses_native_projections(bits, rows):
    module, x, write = hc(rows, mx.bfloat16, bits=bits, group=64)
    compare(module, x, write, f"general affine bits={bits} rows={rows}")


def test_direct_declines_cover_every_guard(monkeypatch):
    module, x, _ = hc(2, mx.bfloat16, bits=4)
    assert kernels.fused_hc_forward(module, x[:, :0]) == (None, "geometry")

    bad_norm, x2, _ = hc(2, mx.bfloat16, bits=4)
    bad_norm.hc_norm.weight = bad_norm.hc_norm.weight[:-1]
    assert kernels.fused_hc_forward(bad_norm, x2) == (None, "norm")

    bad_weight, x3, _ = hc(2, mx.bfloat16, bits=4)
    down = bad_weight.input_mix_weight_down
    down.weight = down.weight.astype(mx.int32)
    assert kernels.fused_hc_forward(bad_weight, x3) == (
        None,
        "unsupported_projection",
    )

    monkeypatch.setattr(kernels.mx, "default_device", lambda: mx.cpu)
    assert kernels.fused_hc_forward(module, x) == (None, "no_metal")


def test_stats_aggregate_fallback_reasons():
    module, x, _ = hc(2, mx.bfloat16, bits=None)
    module.train()
    q4.set_qwen4_fused_hc_mode(module)
    module(x)
    module(x)
    receipt = q4.qwen4_fused_hc_stats(module)
    assert receipt["fallbacks"] == 2
    assert receipt["fallback_reasons"] == {"training": 2}


def test_large_rows_validate_once_per_configuration(monkeypatch):
    kernels._VALIDATED.clear()
    evals = []
    real_eval = mx.eval

    def counting_eval(*args):
        evals.append(1)
        return real_eval(*args)

    for rows in (64, 96, 2048):
        module, x, write = hc(rows, mx.bfloat16)
        q4.set_qwen4_fused_hc_mode(module, "stock")
        expected = module(x, write=write)
        real_eval(expected)
        q4.set_qwen4_fused_hc_mode(module, "fused")
        monkeypatch.setattr(kernels.mx, "eval", counting_eval)
        actual = module(x, write=write)
        monkeypatch.setattr(kernels.mx, "eval", real_eval)
        parity(expected, actual, f"rows={rows}")
    # Only the first large-row length pays the blocking validation.
    assert len(evals) == 1
    small_module, x, write = hc(4, mx.bfloat16)
    q4.set_qwen4_fused_hc_mode(small_module, "fused")
    monkeypatch.setattr(kernels.mx, "eval", counting_eval)
    small_module(x, write=write)
    monkeypatch.setattr(kernels.mx, "eval", real_eval)
    assert len(evals) == 2
