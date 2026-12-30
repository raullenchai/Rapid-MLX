"""Synthetic dflash fixtures, with no model downloads."""

import subprocess
import sys

import numpy as np
import pytest

from rapid_mlx.models.deepseek_v41_native import draft_gguf


def _write_draft(path, dims, *, key=None, value=None, omit=None, arch="dflash"):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(path, arch)
    metadata = {f"dflash.{k}": v for k, (v, _) in draft_gguf._CONFIG.items()}
    metadata["tokenizer.ggml.mask_token_id"] = 128799
    if key is not None:
        metadata[key] = value
    write = {
        int: writer.add_uint32,
        float: writer.add_float32,
        bool: writer.add_bool,
        list: writer.add_array,
    }
    for name, field in metadata.items():
        write[type(field)](name, field)
    for name, _, shape, kind in dims:
        if name == omit:
            continue
        if kind == "F32":
            data = np.full(shape[::-1], 1.25, dtype="<f4")
        elif kind == "BF16":
            data = np.full(shape[::-1], 0xBFC0, dtype="<u2").view("u1")
        elif kind == "Q8_0":
            block = np.r_[
                np.array([0.5], dtype="<f2").view("u1"), np.arange(32, dtype="u1")
            ]
            data = np.broadcast_to(block, (*shape[:0:-1], 34)).copy()
        else:
            data = np.zeros((*shape[:0:-1], 17), dtype="u1")
            data[..., 0] = np.array([127, 128], dtype="u1")[:, None]
            data[..., 1:] = 0x92
        writer.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType[kind])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture
def tiny_specs(monkeypatch):
    specs = [
        (
            name,
            base,
            {
                "F32": (2,) * len(dims),
                "BF16": (2, 2),
                "Q8_0": (32, 2),
                "MXFP4": (32, 2, 2),
            }[kind],
            kind,
        )
        for name, base, dims, kind in draft_gguf._tensor_specs()
    ]
    monkeypatch.setattr(draft_gguf, "_tensor_specs", lambda: iter(specs))
    return specs


def test_map_dflash(tmp_path, tiny_specs):
    path = tmp_path / "draft.gguf"
    _write_draft(path, tiny_specs)
    (tmp_path / "unrelated.gguf").touch()
    with draft_gguf.open_draft_gguf(path) as (config, mapped):
        arrays = {(name, base): parts for name, base, _, parts in mapped}
    assert len(tiny_specs) == 78
    assert len(arrays) == 87  # Nine routed tensors each have two experts.
    assert config["dspark_target_layer_ids"] == [37, 38, 39]
    assert config["dspark_noise_token_id"] == 128799
    for name, base, shape, kind in tiny_specs:
        if kind == "MXFP4":
            for expert, scale in enumerate((127, 128)):
                weight, scales = arrays[name, base.format(expert=expert)]
                assert weight.dtype == np.uint32 and scales.dtype == np.uint8
                assert weight.shape == (2, 4) and scales.shape == (2, 1)
                np.testing.assert_array_equal(
                    weight[0], [0x22222222] * 2 + [0x99999999] * 2
                )
                np.testing.assert_array_equal(scales, scale)
        elif kind == "Q8_0":
            weight, scales, biases = arrays[name, base]
            assert weight.dtype == np.uint32 and weight.shape == (2, 8)
            assert scales.dtype == biases.dtype == np.float32
            codes = weight.view("u1").astype(np.float32)
            np.testing.assert_array_equal(
                codes * scales + biases, [np.arange(32) * 0.5] * 2
            )
        else:
            (data,) = arrays[name, base]
            assert data.shape == shape[::-1]
            assert data.dtype == (np.float32 if kind == "F32" else np.uint16)
            np.testing.assert_array_equal(data, 1.25 if kind == "F32" else 0xBFC0)


# Written out here, not derived from the loader's table, so that a swapped pair
# of destinations fails. The network computes w2(silu(w1(x)) * w3(x)).
_STAGE_NAMES = {
    "attn_sinks.weight": "attn.attn_sink",
    "attn_kv_a_norm.weight": "attn.kv_norm.weight",
    "attn_q_a_norm.weight": "attn.q_norm.weight",
    "attn_kv.weight": "attn.wkv",
    "attn_output_a.weight": "attn.wo_a",
    "attn_output_b.weight": "attn.wo_b",
    "attn_q_a.weight": "attn.wq_a",
    "attn_q_b.weight": "attn.wq_b",
    "attn_norm.weight": "attn_norm.weight",
    "exp_probs_b.bias": "ffn.gate.bias",
    "ffn_gate_inp.weight": "ffn.gate.weight",
    "ffn_gate_shexp.weight": "ffn.shared_experts.w1",
    "ffn_down_shexp.weight": "ffn.shared_experts.w2",
    "ffn_up_shexp.weight": "ffn.shared_experts.w3",
    "ffn_gate_exps.weight": "ffn.experts.{expert}.w1",
    "ffn_down_exps.weight": "ffn.experts.{expert}.w2",
    "ffn_up_exps.weight": "ffn.experts.{expert}.w3",
    "ffn_norm.weight": "ffn_norm.weight",
    "hc_attn_base.weight": "hc_attn_base",
    "hc_attn_fn.weight": "hc_attn_fn",
    "hc_attn_scale.weight": "hc_attn_scale",
    "hc_ffn_base.weight": "hc_ffn_base",
    "hc_ffn_fn.weight": "hc_ffn_fn",
    "hc_ffn_scale.weight": "hc_ffn_scale",
}
_TOP_NAMES = {
    "enc.output_norm.weight": "mtp.0.main_norm.weight",
    "fc.weight": "mtp.0.main_proj",
    "conf_proj.weight": "mtp.2.confidence_head.proj.weight",
    "markov_w1.weight": "mtp.2.markov_head.embed.weight",
    "markov_w2.weight": "mtp.2.markov_head.head.weight",
    "output_norm.weight": "mtp.2.norm.weight",
}


def test_every_tensor_has_its_own_destination():
    expected = {
        f"blk.{stage}.{source}": f"mtp.{stage}.{destination}"
        for stage in range(3)
        for source, destination in _STAGE_NAMES.items()
    } | _TOP_NAMES
    specs = list(draft_gguf._tensor_specs())
    assert {name: destination for name, destination, *_ in specs} == expected
    assert len(specs) == len(expected)


def test_arrays_come_from_the_named_tensor(tmp_path, tiny_specs):
    """Each plain tensor holds its own value, so a mixed-up read is visible."""
    gguf = pytest.importorskip("gguf")
    path = tmp_path / "draft.gguf"
    write = gguf.GGUFWriter.add_tensor
    names = [name for name, _, _, kind in tiny_specs if kind == "F32"]

    def numbered(self, name, data, **kwargs):
        if name in names:
            data = np.full_like(data, names.index(name))
        return write(self, name, data, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gguf.GGUFWriter, "add_tensor", numbered)
        _write_draft(path, tiny_specs)
    with draft_gguf.open_draft_gguf(path) as (_, mapped):
        seen = {
            name: parts[0].flat[0] for name, _, kind, parts in mapped if kind == "F32"
        }
    assert seen == {name: index for index, name in enumerate(names)}


def _assert_rejected(path, message):
    with (
        pytest.raises(ValueError, match=message),
        draft_gguf.open_draft_gguf(path),
    ):
        pytest.fail("incompatible file was accepted")


def test_reject_another_architecture(tmp_path):
    path = tmp_path / "draft.gguf"
    _write_draft(path, [], arch="llama")
    _assert_rejected(path, "expected GGUF architecture dflash")


@pytest.mark.parametrize(("key", "value"), [("split.count", 2), ("split.no", 1)])
def test_reject_one_part_of_a_split_file(tmp_path, tiny_specs, key, value):
    path = tmp_path / "draft.gguf"
    _write_draft(path, tiny_specs, key=key, value=value)
    _assert_rejected(path, "expected a single dflash GGUF file")


@pytest.mark.parametrize(
    ("shape", "kind", "found"),
    [((2, 4), "BF16", r"BF16 \(2, 4\)"), ((2, 2), "F32", r"F32 \(2, 2\)")],
)
def test_reject_wrong_tensor_shape_or_type(tmp_path, tiny_specs, shape, kind, found):
    path = tmp_path / "draft.gguf"
    written = [
        (name, base, shape, kind) if name == "markov_w1.weight" else (name, base, d, k)
        for name, base, d, k in tiny_specs
    ]
    _write_draft(path, written)
    _assert_rejected(path, rf"markov_w1\.weight: expected BF16 \(2, 2\), got {found}")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("dflash.block_count", 2),
        ("dflash.block_size", 4),
        ("dflash.target_layers", [36, 38, 39]),
        ("dflash.expert_count", 64),
        ("dflash.expert_used_count", 2),
        ("dflash.embedding_length", 4096),
        ("tokenizer.ggml.mask_token_id", 0),
        ("dflash.has_confidence_head", False),
    ],
)
def test_reject_wrong_header(tmp_path, key, value):
    path = tmp_path / "draft.gguf"
    _write_draft(path, [], key=key, value=value)
    with (
        pytest.raises(ValueError, match=key.rsplit(".", 1)[-1]),
        draft_gguf.open_draft_gguf(path),
    ):
        pytest.fail("incompatible header was accepted")


def test_check_tensor_table_before_mapping(tmp_path, tiny_specs):
    path = tmp_path / "draft.gguf"
    _write_draft(path, tiny_specs, omit="markov_w2.weight")
    with (
        pytest.raises(ValueError, match=r"missing=.*markov_w2\.weight"),
        draft_gguf.open_draft_gguf(path),
    ):
        pytest.fail("incomplete tensor table was accepted")


@pytest.mark.requires_mlx
def test_in_memory_weights_and_packed_moe(tmp_path, tiny_specs, monkeypatch):
    from types import SimpleNamespace

    probe = subprocess.run(
        [sys.executable, "-c", "import mlx.core"], capture_output=True, check=False
    )
    if probe.returncode:
        pytest.skip("MLX cannot import on this host, including for CPU streams")
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    from rapid_mlx.models.deepseek_v41_native.dspark import DSpark, DSparkWeights
    from rapid_mlx.models.deepseek_v41_native.serving import _install_packed_mtp_moe

    path = tmp_path / "draft.gguf"
    _write_draft(path, tiny_specs)
    import psutil

    from rapid_mlx.models.deepseek_v41_native import draft_gguf as mapper

    # The memory guard must refuse before any tensor leaves the mapping.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=0))
        patch.setattr(
            mapper, "open_draft_gguf", lambda _: pytest.fail("read before the guard")
        )
        with pytest.raises(MemoryError, match="safety reserve"):
            DSparkWeights(path)
    # The rest must not depend on how much memory this host has free: the tiny
    # fixture needs almost none, but the guard keeps an 8 GB reserve.
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(available=64 * 10**9)
    )
    with mx.stream(mx.cpu):
        weights = DSparkWeights(path)
        assert weights.read("mtp.2.markov_head.head.weight").dtype == mx.bfloat16
        assert weights.read("mtp.2.confidence_head.proj.weight").dtype == mx.float32
        target_io = SimpleNamespace(
            weight=mx.zeros((2, 8), mx.uint32),
            scales=mx.ones((2, 1)),
            biases=mx.zeros((2, 1)),
            bits=8,
            group_size=32,
            mode="affine",
        )
        weights.attach_target(SimpleNamespace(embed=target_io, head=target_io))
        assert weights.quant_config("head") == {
            "bits": 8,
            "group_size": 32,
            "mode": "affine",
        }
        weights.config["dspark_n_routed_experts"] = 2
        draft = DSpark(SimpleNamespace(w=weights, c=weights.config), pin_weights=False)
        assert _install_packed_mtp_moe(draft) > 0
        projection = draft.adapter._packed_mtp_moe["mtp.0.ffn"]["w1"]
        assert projection["biases"] is None
        assert projection["config"] == {"bits": 4, "group_size": 32, "mode": "mxfp4"}
        assert projection["weight"].shape == (2, 2, 4)
        assert projection["scales"].dtype == mx.uint8
        assert "mtp.0.ffn.experts.0.w1.weight" not in weights.entries
