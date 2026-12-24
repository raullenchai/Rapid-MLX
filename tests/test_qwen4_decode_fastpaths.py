# SPDX-License-Identifier: Apache-2.0
"""Small random-weight parity and fallback contracts for Qwen4 decode ports."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
pytestmark = pytest.mark.requires_mlx

import mlx.nn as nn

from rapid_mlx import gdn_in_proj_fusion as projections
from rapid_mlx import moe_fusion
from rapid_mlx import qwen35_moe_router as router
from rapid_mlx.models import qwen4_exp as q4
from rapid_mlx.models.qwen4_exp_cache import Qwen4ExpStateCache
from rapid_mlx.patches import qwen35_affine4 as affine4


def args(**overrides):
    values = dict(
        hidden_size=128,
        linear_num_value_heads=3,
        linear_num_key_heads=1,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        output_gate_type="sigmoid",
        hidden_act="silu",
        num_experts=256,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def container(layer):
    model = nn.Module()
    model.layer = layer
    model.set_dtype(mx.bfloat16)
    model.eval()
    return model


def inputs(rows=1, batch=1, width=128):
    return (
        mx.random.normal((batch, rows, width), key=mx.random.key(rows + batch)) * 0.3
    ).astype(mx.bfloat16)


def assert_equal(left, right):
    mx.eval(left, right)
    assert projections._bytes_of(left) == projections._bytes_of(right)


@pytest.mark.parametrize(
    "rows,batch", [(1, 1), (2, 1), (8, 1), (9, 1), (16, 1), (4, 2)]
)
def test_native_gdn_packing_preserves_outputs_and_caches(monkeypatch, rows, batch):
    monkeypatch.setenv("RAPID_MLX_GDN_IN_PROJ_FUSION", "1")
    model = container(q4.GatedDeltaNet(args()))
    model.layer.set_fused_gdn_decode_mode("stock")
    nn.quantize(model, group_size=32, bits=4)
    x = inputs(rows, batch)

    def run():
        cache = Qwen4ExpStateCache(2)
        # Masked/ragged prefill followed by ordinary decode.
        prefill = inputs(16, batch)
        cache.lengths = mx.full((batch,), 12, mx.int32)
        mask = mx.broadcast_to(mx.arange(16)[None, :] < 12, (batch, 16))
        first = model.layer(prefill, mask=mask, cache=cache)
        cache.lengths = None
        last = model.layer(x, cache=cache)
        mx.eval(first, last, cache.state)
        return first, last, *cache.state

    expected = run()
    assert projections.fuse_gdn_in_proj(model) == 1
    assert projections.fuse_gdn_in_proj(model) == 0
    assert mx.bfloat16 in model.layer._rapid_gdn_dtypes
    for before, after in zip(expected, run()):
        assert_equal(before, after)
    # Views retain the exact split ABI and no second full bank is needed.
    lo = 0
    for part, hi in zip(
        projections._proj_modules(model.layer), model.layer._rapid_gdn_bounds
    ):
        for name in ("weight", "scales", "biases"):
            assert_equal(
                getattr(part, name), getattr(model.layer.in_proj_fused, name)[lo:hi]
            )
        lo = hi
    monkeypatch.setenv("RAPID_MLX_GDN_IN_PROJ_FUSION", "0")
    monkeypatch.setattr(
        projections, "_fused_projections", lambda *a: pytest.fail("packed")
    )
    for before, after in zip(expected, run()):
        assert_equal(before, after)


def test_projection_probe_decline_and_load_opt_out_leave_qwen4_stock(monkeypatch):
    model = container(q4.GatedDeltaNet(args()))
    nn.quantize(model, group_size=32, bits=4)
    monkeypatch.setenv("RAPID_MLX_GDN_IN_PROJ_FUSION", "0")
    assert projections.fuse_gdn_in_proj(model) == 0
    monkeypatch.setenv("RAPID_MLX_GDN_IN_PROJ_FUSION", "1")
    monkeypatch.setattr(projections, "_probe_projection_parity", lambda _: frozenset())
    assert projections.fuse_gdn_in_proj(model) == 0
    assert not hasattr(model.layer, "in_proj_fused")


@pytest.mark.parametrize("rows", [2, 3, 8])
def test_projection_packing_preserves_rollback_snapshots(monkeypatch, rows):
    monkeypatch.setenv("RAPID_MLX_GDN_IN_PROJ_FUSION", "1")
    model = container(q4.GatedDeltaNet(args()))
    nn.quantize(model, group_size=32, bits=4)

    def run():
        cache = Qwen4ExpStateCache(2)
        mx.eval(model.layer(inputs(16), cache=cache), cache.state)
        output = model.layer(inputs(rows), cache=cache, record_rollback=True)
        mx.eval(output, cache.state, cache.rollback_state)
        return output, cache

    expected, before = run()
    assert projections.fuse_gdn_in_proj(model) == 1
    actual, after = run()
    assert_equal(expected, actual)
    for a, b in zip(before.state, after.state):
        assert_equal(a, b)
    for left, right in zip(before.rollback_state, after.rollback_state):
        for a, b in zip(left, right):
            if a is not None:
                assert_equal(a, b)


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal router")
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("rows", [1, 2, 4, 8, 9])
def test_qwen4_router_and_gate_up_match_stock_and_restore_opt_out(
    monkeypatch, packed, rows
):
    model = container(q4.SparseMoeBlock(args()))
    nn.quantize(model, group_size=32, bits=4)
    x = inputs(rows)
    # Preserve the true native body even if another test installed a wrapper.
    original = getattr(
        q4.SparseMoeBlock,
        "_rapid_qwen35_router_original_call",
        q4.SparseMoeBlock.__call__,
    )
    expected = original(model.layer, x)
    mx.eval(expected)
    if packed:
        monkeypatch.setenv("RAPID_MLX_MOE_GATE_UP_FUSION", "1")
        assert moe_fusion.fuse_gate_up(model) == 1
        assert_equal(expected, original(model.layer, x))
    monkeypatch.setenv("RAPID_MLX_QWEN35_MOE_ROUTER", "1")
    assert router.install_qwen35_moe_router(model) == 1
    assert_equal(expected, model.layer(x, target_verify=False))
    # The exact router also serves verify; preserve its expert gather geometry.
    verify = original(model.layer, x, target_verify=True)
    assert_equal(verify, model.layer(x, target_verify=True))
    monkeypatch.setenv("RAPID_MLX_QWEN35_MOE_ROUTER", "0")
    assert_equal(expected, model.layer(x, target_verify=False))


def test_qwen4_affine4_wrapper_preserves_keyword_contract_and_opt_out(monkeypatch):
    class Block:
        def __call__(self, x, *, target_verify=False):
            return "verify" if target_verify else "stock"

    Block.__module__ = q4.__name__
    block = Block()
    block._rapid_affine4 = True
    block.training = False
    affine4._patch_class(Block)
    monkeypatch.setattr(affine4, "forward", lambda *a: "fused")
    x = inputs(width=2048)
    monkeypatch.setenv("RAPID_MLX_QWEN35_AFFINE4", "1")
    assert block(x, target_verify=False) == "fused"
    assert block(x, target_verify=True) == "verify"
    assert block(inputs(10, width=2048), target_verify=False) == "stock"
    monkeypatch.setenv("RAPID_MLX_QWEN35_AFFINE4", "0")
    assert block(x, target_verify=False) == "stock"
    assert affine4.install_qwen35_affine4(container(q4.SparseMoeBlock(args()))) == 0


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal router")
def test_router_probe_qualifies_compiled_qwen4_tail_and_rejects_drift():
    assert router._probe(256, 8, mx.bfloat16, q4._moe_route)

    def wrong(logits, top_k, normalize):
        indices, scores = q4._moe_route(logits, top_k, normalize)
        return indices, scores + 1

    assert not router._probe(256, 8, mx.bfloat16, wrong)


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal experts")
@pytest.mark.parametrize("rows", [1, 2])
def test_shared_affine4_kernels_match_small_qwen4_moe(monkeypatch, rows):
    """Exercise the reused expert math without allocating production-size banks.

    The production installer retains its fixed geometry gate. Existing
    test_qwen35_affine4 covers that gate and the 2048-wide shared-dot router.
    """
    monkeypatch.setenv("RAPID_MLX_MOE_GATE_UP_FUSION", "1")
    model = container(q4.SparseMoeBlock(args()))
    nn.quantize(model, group_size=64, bits=4)
    x = inputs(rows)
    expected = model.layer(x)
    mx.eval(expected)
    assert moe_fusion.fuse_gate_up(model) == 1
    block = model.layer
    indices, scores = router.fused_router_topk(
        mx.softmax(block.gate(x), axis=-1, precise=True), block.top_k
    )
    gu = block.switch_mlp.gate_up_proj
    dp = block.switch_mlp.down_proj
    gate, down, sig = affine4.kernels()
    bank = (gu.weight, gu.scales, gu.biases)
    act = gate(
        inputs=[x, *bank, *bank, indices, sig],
        template=[
            ("T", x.dtype),
            ("ROWS", 1),
            ("K", 128),
            ("N", 64),
            ("GS", 64),
            ("TOPK", 8),
            ("BITS", 4),
        ],
        grid=(32, 64, 8 * rows),
        threadgroup=(32, 2, 1),
        output_shapes=[(rows, 8, 64)],
        output_dtypes=[x.dtype],
    )[0]
    actual = down(
        inputs=[
            act,
            dp.weight,
            dp.scales,
            dp.biases,
            indices,
            scores,
            block.shared_expert(x),
            block.shared_expert_gate(x),
        ],
        template=[
            ("T", x.dtype),
            ("ROWS", 1),
            ("I", 64),
            ("H", 128),
            ("GS", 64),
            ("TOPK", 8),
            ("SHARED", 1),
            ("BITS", 4),
        ],
        grid=(32, 128, rows),
        threadgroup=(32, 2, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
    relative_rms = mx.sqrt(
        mx.mean((actual.astype(mx.float32) - expected.astype(mx.float32)) ** 2)
        / mx.maximum(mx.mean(expected.astype(mx.float32) ** 2), 1e-12)
    )
    assert mx.all(mx.isfinite(actual)).item()
    assert relative_rms.item() <= 0.025


def text_model(layers=2):
    config = q4.TextModelArgs(
        **vars(args()),
        num_hidden_layers=layers,
        layer_types=["linear_attention"] * layers,
        vocab_size=32,
        hc_count=4,
        hc_lowrank=8,
        head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=1,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=8,
        indexer_compress_ratio=2,
    )
    model = q4.Qwen4ExpTextModel(config)
    model.set_dtype(mx.bfloat16)
    model.eval()
    return model


def test_mtp_head_attached_to_eval_target_inherits_inference_mode(monkeypatch):
    import mlx.nn as nn

    from rapid_mlx.spec_decode.mtp.qwen4_exp_inject import inject_qwen4_exp_mtp_support

    # The tiny test dimensions are not divisible by the 4-bit group size, and
    # this test is about training mode only, so keep the head unquantized.
    monkeypatch.setattr(nn, "quantize", lambda *args, **kwargs: None)
    config = text_model().args
    config.mtp_num_hidden_layers = 1
    model = q4.TextModel(config)
    model.eval()
    assert inject_qwen4_exp_mtp_support(model, allow_random_init=True)
    assert all(not module.training for _, module in model.mtp.named_modules())


@pytest.mark.parametrize("rows", [1, 2, 8, 9])
def test_eager_submission_preserves_values_and_cache_with_opt_out(monkeypatch, rows):
    model = text_model()
    tokens = mx.zeros((1, rows), mx.int32)
    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "0")

    def run():
        cache = [Qwen4ExpStateCache(2) for _ in model.layers]
        result = model(tokens, cache=cache)
        mx.eval(result, [c.state for c in cache])
        return result, [v for c in cache for v in c.state]

    expected, states = run()
    submitted = []
    real_submit = mx.async_eval

    def submit(output):
        submitted.append(output)
        real_submit(output)

    monkeypatch.setattr(mx, "async_eval", submit)
    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "1")
    actual, actual_states = run()
    assert len(submitted) == (len(model.layers) if rows <= 8 else 0)
    assert_equal(expected, actual)
    for before, after in zip(states, actual_states):
        assert_equal(before, after)
    submitted.clear()
    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "0")
    run()
    assert not submitted


@pytest.mark.parametrize("interval,submissions", [(3, 4), (10, 2)])
def test_eager_submission_interval_on_deep_stack(monkeypatch, interval, submissions):
    monkeypatch.setattr(q4, "_eager_dispatch_interval_cache", interval)
    model = text_model(layers=8)
    tokens = mx.zeros((1, 1), mx.int32)

    def run():
        cache = [Qwen4ExpStateCache(2) for _ in model.layers]
        result = model(tokens, cache=cache)
        mx.eval(result, [c.state for c in cache])
        return result

    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "0")
    expected = run()
    submitted = []
    submit = mx.async_eval
    monkeypatch.setattr(mx, "async_eval", lambda x: (submitted.append(x), submit(x)))
    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "1")
    actual = run()
    # Layers 0 and 1, then multiples of the interval (3 and 6 for interval 3).
    assert len(submitted) == submissions
    assert_equal(expected, actual)


@pytest.mark.parametrize(
    "option", ["return_hidden", "record_rollback", "record_qsa_rollback", "training"]
)
def test_eager_submission_preserves_capture_and_rollback(monkeypatch, option):
    model = text_model()
    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "1")
    kwargs = {} if option == "training" else {option: True}
    if option == "training":
        model.train()
    tokens = mx.zeros((1, 2), mx.int32)

    def run():
        cache = [Qwen4ExpStateCache(2) for _ in model.layers]
        result = model(tokens, cache=cache, **kwargs)
        mx.eval(result, [c.state for c in cache], [c.rollback_state for c in cache])
        return result, [c.state for c in cache], [c.rollback_state for c in cache]

    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "0")
    expected = run()
    submitted = []
    submit = mx.async_eval
    monkeypatch.setattr(mx, "async_eval", lambda x: (submitted.append(x), submit(x)))
    monkeypatch.setenv("RAPID_MLX_QWEN4_EAGER_LAYER_DISPATCH", "1")
    actual = run()
    assert len(submitted) == (0 if option == "training" else len(model.layers))
    from mlx.utils import tree_flatten

    for (_, a), (_, b) in zip(tree_flatten(expected), tree_flatten(actual)):
        if isinstance(a, mx.array):
            assert_equal(a, b)
