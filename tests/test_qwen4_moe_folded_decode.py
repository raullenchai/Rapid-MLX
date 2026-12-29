"""Folded singleton MoE numerics and conservative dispatch contracts."""

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.requires_mlx
if not mx.metal.is_available():
    pytest.skip("Metal required", allow_module_level=True)

import mlx.nn as nn

from rapid_mlx import moe_fusion
from rapid_mlx.models import qwen4_exp as q4
from rapid_mlx.patches import qwen35_affine4 as fused
from rapid_mlx.qwen35_moe_router import fused_router_topk


def make_block(monkeypatch, h=128, n=64, e=32, topk=4, quant_gate=True, shared_bits=8):
    monkeypatch.setenv("RAPID_MLX_MOE_GATE_UP_FUSION", "1")
    mx.random.seed(123)
    block = q4.SparseMoeBlock(
        SimpleNamespace(
            hidden_size=h,
            moe_intermediate_size=n,
            shared_expert_intermediate_size=n,
            num_experts=e,
            num_experts_per_tok=topk,
            norm_topk_prob=True,
        )
    )
    block.set_dtype(mx.bfloat16)
    block.eval()
    object.__setattr__(block, "_rapid_qwen35_fused_router", True)
    nn.quantize(block.switch_mlp, group_size=64, bits=4)
    nn.quantize(block.shared_expert, group_size=64, bits=4)
    for name, bits in (
        ("gate", 8 if quant_gate else None),
        ("shared_expert_gate", shared_bits),
    ):
        if bits is not None:
            setattr(
                block,
                name,
                nn.QuantizedLinear.from_linear(
                    getattr(block, name), group_size=64, bits=bits
                ),
            )
    p = block.shared_expert_gate
    weight = mx.dequantize(
        p.weight,
        p.scales.astype(mx.float32),
        p.biases.astype(mx.float32),
        group_size=64,
        bits=shared_bits,
    )
    object.__setattr__(block, "_rapid_affine4_shared_weight", weight)
    return block


def pack(block):
    model = nn.Module()
    model.block = block
    assert moe_fusion.fuse_gate_up(model) == 1


def relative(actual, expected):
    a, b = actual.astype(mx.float32), expected.astype(mx.float32)
    return mx.sqrt(mx.mean((a - b) ** 2) / mx.maximum(mx.mean(b**2), 1e-12)).item()


def legacy(block, x):
    h, n, topk = x.shape[-1], block.shared_expert.up_proj.weight.shape[0], block.top_k
    ids, scores = fused_router_topk(
        mx.softmax(block.gate(x), axis=-1, precise=True), topk
    )
    gu, dp = block.switch_mlp.gate_up_proj, block.switch_mlp.down_proj
    gate, down, sig = fused.kernels()
    bank = (gu.weight, gu.scales, gu.biases)
    act = gate(
        inputs=[x, *bank, *bank, ids, sig],
        template=[
            ("T", x.dtype),
            ("ROWS", 1),
            ("K", h),
            ("N", n),
            ("GS", 64),
            ("TOPK", topk),
            ("BITS", 4),
        ],
        grid=(32, n, topk),
        threadgroup=(32, 2, 1),
        output_shapes=[(topk, n)],
        output_dtypes=[x.dtype],
    )[0]
    glog = (x.astype(mx.float32) @ block._rapid_affine4_shared_weight.T).astype(x.dtype)
    return down(
        inputs=[
            act,
            dp.weight,
            dp.scales,
            dp.biases,
            ids,
            scores,
            block.shared_expert(x),
            glog,
        ],
        template=[
            ("T", x.dtype),
            ("ROWS", 2),
            ("I", n),
            ("H", h),
            ("GS", 64),
            ("TOPK", topk),
            ("SHARED", 1),
            ("BITS", 4),
        ],
        grid=(32, h // 2, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


@pytest.mark.parametrize(
    "h,n,e,topk", [(128, 64, 32, 4), (128, 64, 256, 8), (256, 128, 64, 8)]
)
@pytest.mark.parametrize("quant_gate", [False, True])
def test_folded_stock_and_existing_kernels(monkeypatch, h, n, e, topk, quant_gate):
    block = make_block(monkeypatch, h, n, e, topk, quant_gate)
    x = mx.random.normal((1, 1, h), key=mx.random.key(42)).astype(mx.bfloat16)
    expected = block(x)
    mx.eval(expected)
    pack(block)
    reference = legacy(block, x)
    actual = fused.forward_folded(block, x, bank_views=False)
    prefix = fused.forward_folded(block, x, bank_views=True)
    assert relative(actual, expected) < 0.02
    assert relative(actual, reference) < 0.006
    assert mx.array_equal(actual, prefix).item()
    head = mx.random.normal((h, 128), key=mx.random.key(91))
    assert (
        mx.argmax(actual.astype(mx.float32) @ head).item()
        == mx.argmax(expected.astype(mx.float32) @ head).item()
    )


class RowGate(nn.Linear):
    """Route each row on its own, so only the folded launches see the batch."""

    def __call__(self, x):
        return mx.concatenate([nn.Linear.__call__(self, row[None]) for row in x])


@pytest.mark.parametrize("batch", [2, 5, 9])
@pytest.mark.parametrize("bank_views", [False, True])
def test_folded_batch_is_each_row_alone(monkeypatch, batch, bank_views):
    monkeypatch.setenv("RAPID_MLX_QWEN35_AFFINE4_ROUTER_GEMV", "0")
    block = make_block(monkeypatch, 256, 128, 64, 8, quant_gate=False)
    gate = RowGate(256, 64, bias=False)
    gate.weight = block.gate.weight
    block.gate = gate
    pack(block)
    x = mx.random.normal((batch, 1, 256), key=mx.random.key(17)).astype(mx.bfloat16)
    rows = [fused.forward_folded(block, r[None], bank_views=bank_views) for r in x]
    actual = fused.forward_folded(block, x, bank_views=bank_views)
    assert_bits(actual, mx.concatenate(rows))
    # Membership changes rebuild the plan instead of reusing the wider launch.
    assert_bits(fused.forward_folded(block, x[:1], bank_views=bank_views), rows[0])


@pytest.mark.parametrize("e,topk", [(32, 4), (64, 8), (256, 8)])
@pytest.mark.parametrize("kind", ["zeros", "duplicates", "nan", "inf", "-inf"])
def test_folded_router(monkeypatch, e, topk, kind):
    block = make_block(monkeypatch, e=e, topk=topk)
    pack(block)
    logits = (
        (mx.arange(e) % 3).astype(mx.bfloat16)
        if kind == "duplicates"
        else mx.zeros((e,), mx.bfloat16)
    )
    if kind in ("nan", "inf", "-inf"):
        logits[0] = float(kind)
    x = mx.ones((1, 1, 128), mx.bfloat16)
    gu = block.switch_mlp.gate_up_proj
    sh = block.shared_expert
    arrays = lambda p: (p.weight, p.scales, p.biases)
    gate, _, sig = fused.folded_kernels()
    act, ids, scores, _ = gate(
        inputs=[
            x,
            logits,
            block._rapid_affine4_shared_weight,
            *arrays(gu),
            *arrays(sh.gate_proj),
            *arrays(sh.up_proj),
            sig,
        ],
        template=[
            ("T", x.dtype),
            ("ROWS", 1),
            ("NSG", 2),
            ("K", 128),
            ("N", 64),
            ("GS", 64),
            ("NE", e),
            ("TOPK", topk),
        ],
        grid=(32, (1 + (topk + 1) * 32) * 2, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(topk + 1, 64), (topk,), (topk,), (1,)],
        output_dtypes=[x.dtype, mx.uint32, x.dtype, x.dtype],
    )
    mx.eval(act, ids, scores)
    assert mx.all(ids < e).item()
    if kind in ("zeros", "duplicates", "-inf"):
        ei, es = fused_router_topk(
            mx.softmax(logits[None, None], axis=-1, precise=True), topk
        )
        assert mx.array_equal(ids, ei.reshape(-1)).item()
        assert mx.array_equal(scores, es.reshape(-1)).item()
    if kind == "zeros":
        assert ids.tolist() == list(range(e - topk, e))


class Bank(dict):
    def __init__(self, shape):
        super().__init__()
        self.bits, self.group_size, self.mode = 4, 64, "affine"
        self.weight = SimpleNamespace(shape=shape, dtype=mx.uint32)
        self.scales = SimpleNamespace(
            shape=(*shape[:-1], shape[-1] // 8), dtype=mx.bfloat16
        )
        self.biases = SimpleNamespace(shape=self.scales.shape, dtype=mx.bfloat16)


def production_metadata(monkeypatch):
    # Real shared projections with metadata-only expert banks avoid a large allocation.
    class Qwen3_5MoeSparseMoeBlock:
        num_experts, top_k, norm_topk_prob = 256, 8, True
        _rapid_qwen35_fused_router = True

        def __init__(self):
            self.switch_mlp = SimpleNamespace(
                gate_up_proj=Bank((256, 1024, 256)), down_proj=Bank((256, 2048, 64))
            )
            self.shared_expert_gate = Bank((1, 256))

        def __call__(self, x):
            return mx.zeros_like(x)

    cls = Qwen3_5MoeSparseMoeBlock
    monkeypatch.setattr(fused, "_block_classes", lambda: (cls,))
    block = cls()
    block.shared_expert = q4.MLP(2048, 512)
    block.shared_expert.set_dtype(mx.bfloat16)
    nn.quantize(block.shared_expert, group_size=64, bits=4)
    return block


@pytest.mark.parametrize(
    "mutation", ["bits", "bias", "shape", "subclass", "sharded", "scales", "projection"]
)
def test_shared_layout_fail_closed(monkeypatch, mutation):
    block = production_metadata(monkeypatch)
    assert fused._shared_expert_compatible(block)
    sh = block.shared_expert
    if mutation == "bits":
        sh.gate_proj = nn.QuantizedLinear(2048, 512, bias=False, group_size=64, bits=8)
    elif mutation == "bias":
        sh.up_proj.bias = mx.zeros((512,), mx.bfloat16)
    elif mutation == "shape":
        sh.down_proj.weight = sh.down_proj.weight[:1]
    elif mutation == "subclass":

        class Custom(q4.MLP):
            pass

        sh.__class__ = Custom
    elif mutation == "sharded":
        sh.sharding_group = object()
    elif mutation == "scales":
        sh.gate_proj.scales = sh.gate_proj.scales.astype(mx.float16)
    else:
        sh.gate_proj.sharding_group = object()
    assert not fused._shared_expert_compatible(block)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
def test_dense_shared_gate_and_invalid_bits(monkeypatch, dtype):
    block = production_metadata(monkeypatch)
    block.shared_expert_gate = nn.Linear(2048, 1, bias=False)
    block.shared_expert_gate.set_dtype(dtype)
    assert not fused._compatible(block)
    block.shared_expert_gate.bias = mx.zeros((1,), dtype)
    assert not fused._compatible(block)
    block.shared_expert_gate = nn.QuantizedLinear(
        2048, 1, bias=False, group_size=64, bits=2
    )
    assert not fused._compatible(block)


@pytest.mark.parametrize(
    "case",
    [
        "batch",
        "wide_batch",
        "two",
        "ten",
        "verify",
        "training",
        "dtype",
        "shared",
        "disabled",
        "folded",
    ],
)
def test_patched_block_dispatch(monkeypatch, case):
    block = make_block(monkeypatch, h=2048, n=64)
    pack(block)
    cls = q4.SparseMoeBlock
    # Restore all class changes through monkeypatch, including installer markers.
    for name in ("__call__", "_rapid_affine4_patched", "_rapid_affine4_original"):
        monkeypatch.setattr(cls, name, getattr(cls, name, False), raising=False)
    fused._patch_class(cls)
    object.__setattr__(block, "_rapid_affine4", True)
    object.__setattr__(block, "_rapid_affine4_shared_folded", case != "shared")
    monkeypatch.setenv("RAPID_MLX_QWEN35_AFFINE4", "0" if case == "disabled" else "1")
    if case == "training":
        block.train()
    x = mx.ones(
        (
            2 if case == "batch" else 10 if case == "wide_batch" else 1,
            2 if case == "two" else 10 if case == "ten" else 1,
            2048,
        ),
        mx.float32 if case == "dtype" else mx.bfloat16,
    )
    kwargs = {"target_verify": True} if case == "verify" else {}
    original = cls._rapid_affine4_original
    expected = original(block, x, **kwargs)
    calls = []
    monkeypatch.setattr(
        fused, "forward_folded", lambda b, v: calls.append("folded") or expected
    )

    # The old path's fixed geometry is exercised elsewhere; spy its router entry.
    def route(*args):
        calls.append("existing")
        raise StopIteration

    monkeypatch.setattr(fused, "fused_route", route)
    if case in ("two", "shared"):
        with pytest.raises(StopIteration):
            block(x, **kwargs)
        assert calls == ["existing"]
    else:
        actual = block(x, **kwargs)
        assert mx.array_equal(actual, expected).item()
        assert calls == (["folded"] if case in ("folded", "batch") else [])


@pytest.mark.parametrize("bad", ["shape", "dtype", "sharded", "subclass"])
def test_dense_shared_gate_fails_closed(monkeypatch, bad):
    block = production_metadata(monkeypatch)
    gate = nn.Linear(2048, 1, bias=False)
    if bad == "shape":
        gate.weight = mx.zeros((2, 2048), mx.bfloat16)
    elif bad == "dtype":
        gate.weight = gate.weight.astype(mx.int32)
    elif bad == "sharded":
        gate.sharding_group = object()
    else:

        class CustomLinear(nn.Linear):
            pass

        gate = CustomLinear(2048, 1, bias=False)
    block.shared_expert_gate = gate
    assert not fused._compatible(block)


def assert_bits(actual, expected):
    assert np.array_equal(
        np.array(actual.view(mx.uint16)), np.array(expected.view(mx.uint16))
    )
    assert np.array_equal(
        np.array(actual.astype(mx.float32)), np.array(expected.astype(mx.float32))
    )


def activation(kind):
    x = mx.random.normal((1, 1, 2048), key=mx.random.key(942))
    if kind == "skewed":
        x = x * 6.0 + 0.25
    elif kind == "outliers":
        x = mx.where(mx.arange(2048) % 97 == 0, x * 100, x * 0.01)
    return x.astype(mx.bfloat16)


@pytest.mark.parametrize("quant_gate", [False, True])
@pytest.mark.parametrize("shared_bits", [4, 8])
def test_real_layout_bit_identity(monkeypatch, quant_gate, shared_bits):
    block = make_block(monkeypatch, 2048, 512, 256, 8, quant_gate, shared_bits)
    pack(block)
    assert fused._compatible(block)
    assert fused._shared_expert_compatible(block)
    for gate_rows, down_rows in ((1, 2), (2, 4)):
        monkeypatch.setattr(fused, "_GATE_ROWS", gate_rows)
        monkeypatch.setattr(fused, "_DOWN_ROWS", down_rows)
        for bank_views in (False, True):
            monkeypatch.setattr(
                fused,
                "_singleton_bank_views_enabled",
                lambda enabled=bank_views: enabled,
            )
            for kind in ("normal", "skewed", "outliers"):
                x = activation(kind)
                expected = fused.forward(block, x)
                actual = fused.forward_folded(
                    block,
                    x,
                    gate_rows=gate_rows,
                    down_rows=down_rows,
                    bank_views=bank_views,
                )
                assert_bits(actual, expected)


@pytest.mark.parametrize("kind", ["ties", "duplicates", "near_ties", "wide", "-inf"])
def test_real_router_bit_identity(monkeypatch, kind):
    block = make_block(monkeypatch, 2048, 512, 256, 8)
    pack(block)
    logits = mx.zeros((256,), mx.bfloat16)
    if kind == "duplicates":
        logits = (mx.arange(256) % 3).astype(mx.bfloat16)
    elif kind == "near_ties":
        logits = (1 + mx.arange(256, dtype=mx.float32) / 4096).astype(mx.bfloat16)
    elif kind == "wide":
        logits = (mx.sin(mx.arange(256, dtype=mx.float32)) * 80).astype(mx.bfloat16)
    elif kind == "-inf":
        logits[::3] = -float("inf")
    x = activation("outliers")
    gu, sh = block.switch_mlp.gate_up_proj, block.shared_expert
    arrays = lambda p: (p.weight, p.scales, p.biases)
    gate, _, sig = fused.folded_kernels()
    _, ids, scores, glog = gate(
        inputs=[
            x,
            logits,
            block._rapid_affine4_shared_weight,
            *arrays(gu),
            *arrays(sh.gate_proj),
            *arrays(sh.up_proj),
            sig,
        ],
        template=list(
            dict(T=x.dtype, ROWS=1, NSG=2, K=2048, N=512, GS=64, NE=256, TOPK=8).items()
        ),
        grid=(32, (1 + 9 * 256) * 2, 1),
        threadgroup=(32, 2, 1),
        output_shapes=[(9, 512), (8,), (8,), (1,)],
        output_dtypes=[x.dtype, mx.uint32, x.dtype, x.dtype],
    )
    ei, es, eg = fused.fused_route(block, x, logits)
    assert np.array_equal(np.array(ids), np.array(ei.reshape(-1)))
    assert_bits(scores, es.reshape(-1))
    assert_bits(glog, eg.reshape(-1))


@pytest.mark.parametrize("failure", [None, "ulp_first", "ulp_second", "raise", "outer"])
def test_install_bit_identity_probe(monkeypatch, failure):
    block = make_block(monkeypatch, 2048, 512, 256, 8)
    pack(block)
    monkeypatch.setenv("RAPID_MLX_QWEN35_AFFINE4", "1")
    monkeypatch.setattr(fused, "install_enabled", lambda *a, **k: True)
    cls = type(block)
    for name in ("__call__", "_rapid_affine4_patched", "_rapid_affine4_original"):
        monkeypatch.setattr(cls, name, getattr(cls, name, False), raising=False)
    if cls._rapid_affine4_original is False:
        monkeypatch.delattr(cls, "_rapid_affine4_original")
    real_folded, real_forward = fused.forward_folded, fused.forward
    calls = []

    def folded(b, x, **kwargs):
        assert not b._rapid_affine4_shared_folded
        assert kwargs.get("bank_views") is None
        calls.append(x)
        if failure == "raise":
            raise ValueError("synthetic folded failure")
        out = real_folded(b, x, **kwargs)
        if (failure == "ulp_first" and len(calls) == 1) or (
            failure == "ulp_second" and len(calls) == 2
        ):
            bits = out.view(mx.uint16)
            bits = bits + (mx.arange(2048).reshape(out.shape) == 0).astype(mx.uint16)
            return bits.view(mx.bfloat16)
        return out

    def forward(b, x):
        assert not b._rapid_affine4_shared_folded
        if failure == "outer":
            raise ValueError("synthetic outer failure")
        return real_forward(b, x)

    monkeypatch.setattr(fused, "forward_folded", folded)
    monkeypatch.setattr(fused, "forward", forward)
    object.__setattr__(block, "_rapid_affine4_shared_folded", True)
    model = SimpleNamespace(named_modules=lambda: [("block", block)])
    assert fused.install_qwen35_affine4(model) == int(failure != "outer")
    if failure == "outer":
        assert not hasattr(block, "_rapid_affine4_shared_folded")
        assert not hasattr(block, "_rapid_affine4_shared_weight")
        assert not getattr(block, "_rapid_affine4", False)
    else:
        assert block._rapid_affine4 is True
        assert block._rapid_affine4_shared_folded is (failure is None)
        assert len(calls) == (2 if failure in (None, "ulp_second") else 1)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_register_sigmoid_all_bits(dtype):
    header = (
        fused.Path(fused.__file__).parent / "qwen35_affine4_dot.metal"
    ).read_text()
    kernel = mx.fast.metal_kernel(
        name="test_affine4_sigmoid",
        input_names=["x"],
        output_names=["y"],
        header=header,
        source="uint i = thread_position_in_grid.x; y[i] = rapid_affine4_sigmoid(x[i]);",
    )
    x = mx.arange(65536, dtype=mx.uint16).view(dtype)
    actual = kernel(
        inputs=[x],
        grid=(65536, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[dtype],
    )[0]
    expected = mx.sigmoid(x)
    assert mx.array_equal(mx.isnan(actual), mx.isnan(expected)).item()
    assert_bits(
        mx.where(mx.isnan(expected), 0, actual),
        mx.where(mx.isnan(expected), 0, expected),
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("k,n", [(128, 32), (2048, 256), (512, 64)])
def test_router_gemv_exact_and_opt_out(monkeypatch, dtype, k, n):
    gate = nn.Linear(k, n, bias=False)
    gate.set_dtype(dtype)
    x = mx.random.normal((1, 1, k), key=mx.random.key(87)).astype(dtype)
    assert_bits(fused._router_gemv(gate, x), gate(x))
    monkeypatch.setenv("RAPID_MLX_QWEN35_AFFINE4_ROUTER_GEMV", "0")
    monkeypatch.setattr(
        fused, "_router_gemv_plan", lambda *a: pytest.fail("opt-out ignored")
    )
    assert_bits(fused._router_gemv(gate, x), gate(x))


def test_folded_aliases_and_plan_invalidation(monkeypatch):
    flag = "RAPID_MLX_QWEN35_AFFINE4_BANK_VIEWS"
    monkeypatch.delenv(flag, raising=False)
    assert fused._folded_bank_views_enabled()
    block = make_block(monkeypatch, quant_gate=False)
    pack(block)
    gu = block.switch_mlp.gate_up_proj
    for a, view in zip((gu.weight, gu.scales, gu.biases), fused._bank_bindings(gu)):
        assert view.shape[0] == 1
        assert (
            np.frombuffer(memoryview(a), dtype=np.uint8).ctypes.data
            == np.frombuffer(memoryview(view), dtype=np.uint8).ctypes.data
        )
    x = mx.ones((1, 1, 128), mx.bfloat16)
    for change in ("weight", "gate", "shared", "bank_flag", "router_flag"):
        mx.eval(fused.forward_folded(block, x))
        plan = block._rapid_affine4_folded_plan
        mx.eval(fused.forward_folded(block, x))
        assert block._rapid_affine4_folded_plan is plan
        if change == "weight":
            gu.weight = mx.zeros_like(gu.weight)
        elif change == "gate":
            block.gate = nn.Linear(128, 32, bias=False)
            block.gate.set_dtype(mx.bfloat16)
        elif change == "shared":
            object.__setattr__(
                block,
                "_rapid_affine4_shared_weight",
                mx.zeros_like(block._rapid_affine4_shared_weight),
            )
        else:
            monkeypatch.setenv(
                flag
                if change == "bank_flag"
                else "RAPID_MLX_QWEN35_AFFINE4_ROUTER_GEMV",
                "0",
            )
        actual = fused.forward_folded(block, x)
        assert block._rapid_affine4_folded_plan is not plan
        object.__delattr__(block, "_rapid_affine4_folded_plan")
        assert_bits(actual, fused.forward_folded(block, x))
    assert not fused._folded_bank_views_enabled()


def test_bank_bindings_fall_back_to_full_bank_without_buffer_address(monkeypatch):
    block = make_block(monkeypatch, quant_gate=False)
    pack(block)
    gu = block.switch_mlp.gate_up_proj

    def no_buffer(*args, **kwargs):
        raise BufferError("no host address")

    monkeypatch.setattr(fused.np, "frombuffer", no_buffer)
    views = fused._bank_bindings(gu)
    assert [v.shape for v in views] == [
        a.shape for a in (gu.weight, gu.scales, gu.biases)
    ]
