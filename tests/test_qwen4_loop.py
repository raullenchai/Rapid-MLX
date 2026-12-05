import json
from dataclasses import asdict

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
pytest.importorskip("mlx_lm")
pytestmark = pytest.mark.requires_mlx

from mlx_lm.models.base import create_attention_mask

from rapid_mlx.models.qwen4_exp import Model, ModelArgs
from rapid_mlx.models.qwen4_loop import FORMAT, Qwen4Loop, load_loop_adapter
from tests.test_qwen4_exp_vendored import _args


def _adapter(passes):
    meta = dict(
        format=FORMAT,
        num_passes=passes,
        core_start=1,
        core_end=3,
        hc_count=4,
        hidden_size=8,
        mixer_layers=[2],
        mixer_source="core_exit",
        s_hat_mode="rms_match",
        delta_rms_match=True,
        loop_cd_omega=0.0,
    )
    matrices = {
        "workspace_entry.entry_a_t": (64, 3),
        "workspace_entry.entry_b_t": (3, 32),
        "mixer.2.mix_a_t": (32, 3),
        "mixer.2.mix_b_t": (3, 32),
    }
    vectors = [
        "workspace_entry.norm_a.weight",
        "workspace_entry.norm_s.weight",
        "mixer.2.norm.weight",
    ]
    for p in range(1, passes):
        vectors += [
            f"pass.{p}.workspace_entry.gs_tanh",
            f"pass.{p}.workspace_entry.gm_tanh",
            f"pass.{p}.mixer.2.gamma_tanh",
            f"pass.{p}.mixer.2.one_plus_dkappa_tanh",
        ]
    rng = np.random.default_rng(42)
    return meta, {
        key: rng.uniform(-0.3, 0.3, shape).astype(np.float32)
        for key, shape in (matrices | dict.fromkeys(vectors, (4, 8))).items()
    }


def _model():
    mx.random.seed(0)
    args = _args(
        num_hidden_layers=4, layer_types=["linear_attention", "full_attention"] * 2
    )
    return Model(ModelArgs(model_type="qwen4_exp", text_config=asdict(args)))


def test_gates_match_numpy():
    model = _model()
    meta, w = _adapter(2)
    loop = Qwen4Loop(model.model.args, 2, meta, {k: mx.array(v) for k, v in w.items()})
    rng = np.random.default_rng(5)
    anchor, previous, hidden = rng.standard_normal((3, 2, 3, 32), dtype=np.float32)

    def rms(x):
        return np.sqrt(np.mean(x.reshape(2, 3, 4, 8) ** 2, axis=-1) + 1e-6).repeat(
            8, axis=-1
        )

    def norm(x, key):
        return x / rms(x) * w[key].flatten()

    ns = norm(previous, "workspace_entry.norm_s.weight")
    na = norm(anchor, "workspace_entry.norm_a.weight")
    entry_a, entry_b = w["workspace_entry.entry_a_t"], w["workspace_entry.entry_b_t"]
    delta = np.concatenate([ns, na], axis=-1) @ entry_a @ entry_b
    gs = w["pass.1.workspace_entry.gs_tanh"].flatten()
    gm = w["pass.1.workspace_entry.gm_tanh"].flatten()
    matched = delta * rms(anchor) / rms(delta)
    expected_entry = anchor + gs * (ns * rms(anchor) - anchor) + gm * matched
    mix_a, mix_b = w["mixer.2.mix_a_t"], w["mixer.2.mix_b_t"]
    delta = norm(previous, "mixer.2.norm.weight") @ mix_a @ mix_b
    gamma = w["pass.1.mixer.2.gamma_tanh"].flatten()
    gain = w["pass.1.mixer.2.one_plus_dkappa_tanh"].flatten()
    expected_mix = hidden * gain + gamma * delta * rms(hidden) / rms(delta)
    entry = loop.workspace_entry(mx.array(anchor), mx.array(previous), 0)
    mixed = loop.mix(mx.array(hidden), mx.array(previous), 0, 2)
    np.testing.assert_allclose(entry, expected_entry, atol=1e-5, rtol=0)
    np.testing.assert_allclose(mixed, expected_mix, atol=1e-5, rtol=0)


def _write_adapter(path, meta, weights):
    (path / "loop_adapter_mlx.json").write_text(json.dumps(meta))
    mx.save_safetensors(
        str(path / "loop_adapter_mlx.safetensors"),
        {k: mx.array(v) for k, v in weights.items()},
    )


@pytest.mark.parametrize("passes", [2, 3])
def test_loop_prefill_and_decode_match_full_forward(tmp_path, passes):
    model = _model()
    # Inference mode on the text model only: exercises the eager per-layer
    # dispatch without switching the tiny layers onto fused Metal kernels.
    model.model._training = False
    _write_adapter(tmp_path, *_adapter(passes))
    load_loop_adapter(model, passes, str(tmp_path))
    tokens = mx.array([[1, 2, 3, 4]])
    full = model(tokens)
    cache = model.make_cache()
    assert full.shape == (1, 4, 32)
    assert len(cache) == 4 + 2 * (passes - 1)
    assert len({id(c) for c in cache}) == len(cache)
    core_types = [type(cache[1]), type(cache[2])]
    assert [type(c) for c in cache[4:]] == core_types * (passes - 1)
    mx.eval(model(tokens[:, :-1], cache=cache))
    decode = model(tokens[:, -1:], cache=cache)
    np.testing.assert_allclose(decode, full[:, -1:], rtol=1e-5, atol=1e-5)
    for i in [1, 3, *range(4, len(cache), 2)]:
        assert cache[i][0].offset == cache[i][1].offset == 4


def test_loop_off_matches_stock_forward():
    model = _model()
    assert model.model.loop is None
    assert len(model.make_cache()) == len(model.layers)
    tokens = mx.array([[1, 2, 3]])
    embed = model.model.embed_tokens
    h = mx.tile(embed(tokens), (1, 1, 4))
    attention_mask = create_attention_mask(h, None)
    for layer in model.layers:
        h = layer(
            h,
            input_ids=tokens,
            mask=None if layer.is_linear else attention_mask,
            cache=None,
        )
    np.testing.assert_array_equal(
        model(tokens),
        model.language_model.lm_head(model.model.hyper_connection_mixer(h)),
    )


@pytest.mark.parametrize(
    "overrides, missing, error",
    [
        ({"hidden_size": 16}, None, "geometry"),
        ({"core_end": 5}, None, "geometry"),
        ({"format": "other"}, None, "format"),
        ({"num_passes": 3}, None, "num_passes"),
        ({"loop_cd_omega": 0.1}, None, "loop_cd_omega"),
        ({"mixer_source": "anchor"}, None, "core_exit and rms_match"),
        ({"delta_rms_match": 1}, None, "must be a boolean"),
        ({}, "pass.1.mixer.2.gamma_tanh", "missing tensor"),
    ],
)
def test_loader_rejects_invalid_adapter(tmp_path, overrides, missing, error):
    meta, weights = _adapter(2)
    if missing:
        del weights[missing]
    _write_adapter(tmp_path, meta | overrides, weights)
    model = _model()
    with pytest.raises(ValueError, match=error):
        load_loop_adapter(model, 2, str(tmp_path))
    assert model.model.loop is None


@pytest.mark.parametrize("value, ok", [(0.0, True), (0.5, False)])
def test_loader_extra_tensors_must_be_zero(tmp_path, value, ok):
    meta, weights = _adapter(2)
    weights["core.0.lora_b"] = np.full((4, 8), value, np.float32)
    _write_adapter(tmp_path, meta, weights)
    model = _model()
    if ok:
        load_loop_adapter(model, 2, str(tmp_path))
        assert model.model.loop is not None
    else:
        with pytest.raises(ValueError, match="unsupported tensor core.0.lora_b"):
            load_loop_adapter(model, 2, str(tmp_path))


@pytest.mark.parametrize(
    "key, ok",
    [
        # Raw counterpart of a consumed tanh-folded gate: redundant, ignored.
        ("pass.1.mixer.2.gamma", True),
        ("pass.1.workspace_entry.gm", True),
        # Gates for a mixer layer or pass outside the manifest: rejected.
        ("pass.1.mixer.9.gamma_tanh", False),
        ("pass.5.workspace_entry.gm", False),
    ],
)
def test_loader_extra_gates_only_for_consumed_counterparts(tmp_path, key, ok):
    meta, weights = _adapter(2)
    weights[key] = np.full((4, 8), 0.5, np.float32)
    _write_adapter(tmp_path, meta, weights)
    model = _model()
    if ok:
        load_loop_adapter(model, 2, str(tmp_path))
        assert model.model.loop is not None
    else:
        with pytest.raises(ValueError, match=f"unsupported tensor {key}"):
            load_loop_adapter(model, 2, str(tmp_path))


def test_loader_accepts_qwen4_moe_model_type(tmp_path):
    _write_adapter(tmp_path, *_adapter(2))
    model = _model()
    model.model_type = "qwen4_moe"
    load_loop_adapter(model, 2, str(tmp_path))
    assert model.model.loop is not None


@pytest.mark.parametrize(
    "key, shape, error",
    [
        ("pass.1.mixer.2.gamma_tanh", (2, 8), "pass.1.mixer.2.gamma_tanh"),
        ("workspace_entry.entry_a_t", (63, 3), "invalid workspace_entry.entry_a_t"),
    ],
)
def test_loader_rejects_bad_tensor_shapes(tmp_path, key, shape, error):
    meta, weights = _adapter(2)
    weights[key] = np.zeros(shape, np.float32)
    _write_adapter(tmp_path, meta, weights)
    with pytest.raises(ValueError, match=error):
        load_loop_adapter(_model(), 2, str(tmp_path))


def test_loader_rejects_non_qwen4_model(tmp_path):
    _write_adapter(tmp_path, *_adapter(2))
    model = _model()
    model.model_type = "llama"
    with pytest.raises(ValueError, match="qwen4_exp"):
        load_loop_adapter(model, 2, str(tmp_path))


def test_loader_downloads_default_hub_pack(tmp_path, monkeypatch):
    pack = tmp_path / "mlx" / "default_t2"
    pack.mkdir(parents=True)
    _write_adapter(pack, *_adapter(2))
    calls = []

    def fake_download(repo, allow_patterns):
        calls.append((repo, allow_patterns))
        return str(tmp_path)

    monkeypatch.setattr("rapid_mlx.model_downloads.snapshot_download", fake_download)
    model = _model()
    load_loop_adapter(model, 2)
    assert calls == [("sliderforthewin/Looped-Qwen4-35B-A3B", ["mlx/default_t2/*"])]
    assert model.model.loop is not None
    with pytest.raises(ValueError, match="relative Hub subdirectory"):
        load_loop_adapter(_model(), 2, "org/repo:../x")


def test_loop_forward_rejects_rollback_and_foreign_cache(tmp_path):
    model = _model()
    _write_adapter(tmp_path, *_adapter(2))
    load_loop_adapter(model, 2, str(tmp_path))
    tokens = mx.array([[1, 2]])
    with pytest.raises(ValueError, match="make_cache"):
        model(tokens, cache=model.make_cache()[:4])
    with pytest.raises(ValueError, match="speculative rollback"):
        model.model(tokens, cache=model.make_cache(), record_rollback=True)
