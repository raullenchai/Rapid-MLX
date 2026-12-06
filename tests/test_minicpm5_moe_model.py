# SPDX-License-Identifier: Apache-2.0
import builtins
import subprocess
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.requires_mlx

with mx.stream(mx.cpu):
    from rapid_mlx.models import minicpm5_moe as m


@pytest.fixture(autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        mx.random.seed(7)
        yield


def args(**kwargs):
    config = dict(
        hidden_size=8,
        intermediate_size=12,
        moe_intermediate_size=4,
        vocab_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
    )
    return m.ModelArgs(**(config | kwargs))


def test_defaults_and_validation():
    assert m.ModelArgs().model_type == "minicpm5_moe"
    for invalid in [
        dict(hidden_act="relu"),
        dict(rope_scaling={"type": "linear"}),
        dict(rope_parameters={"rope_type": "yarn"}),
    ]:
        with pytest.raises(ValueError):
            m.Model(args(**invalid))
    a = args(rope_parameters={"rope_theta": 42.0}, rope_scaling={"type": "linear"})
    rope = m._make_rope(a)
    assert rope.base == 42.0


@pytest.mark.parametrize("gated,tied,shared", [(True, False, 1), (False, True, 0)])
def test_forward_and_cache(gated, tied, shared):
    a = args(
        use_gated_attention=gated, tie_word_embeddings=tied, n_shared_experts=shared
    )
    model = m.Model(a)
    model.layers[1].mlp.gate.weight = mx.random.normal((4, 8))
    tokens = mx.array([[1, 2, 3, 4, 5]])
    full = model(tokens)
    assert full.shape == (1, 5, 16) and full.dtype == mx.float32
    embeds = model.model.embed_tokens(tokens)
    np.testing.assert_allclose(model(None, input_embeddings=embeds), full, atol=1e-6)
    for chunks in [[1, 1, 1, 1, 1], [2, 3]]:
        cache, outputs, start = model.make_cache(), [], 0
        assert all(isinstance(c, m.KVCache) for c in cache)
        for size in chunks:
            outputs.append(model(tokens[:, start : start + size], cache))
            start += size
            assert all(c.offset == start for c in cache)
        actual = mx.concatenate(outputs, axis=1)
        np.testing.assert_allclose(actual, full, atol=1e-4, rtol=0)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("groups,keep", [(1, 1), (2, 1), (2, 2)])
def test_router(normalize, groups, keep):
    router = m.Router(args(norm_topk_prob=normalize, n_group=groups, topk_group=keep))
    router.weight = mx.random.normal((4, 8))
    router.e_score_correction_bias = mx.array([-8.0, -9.0, -2.0, -3.0])
    x = mx.random.normal((1, 3, 8))
    inds, weights = router(x)
    scores = 1 / (1 + np.exp(-(np.array(x) @ np.array(router.weight).T)))
    choice = scores + np.array(router.e_score_correction_bias)
    if groups > keep:
        choice[..., :2] = -np.inf
    expected = np.argsort(-choice, axis=-1)[..., :2]
    np.testing.assert_array_equal(np.sort(inds, axis=-1), np.sort(expected, axis=-1))
    selected = np.take_along_axis(scores, np.array(inds), axis=-1)
    if normalize:
        selected /= selected.sum(axis=-1, keepdims=True) + 1e-20
    np.testing.assert_allclose(weights, selected * 3.66, rtol=1e-6)


def test_sanitize_and_cast():
    model = m.Model(args(tie_word_embeddings=True))
    prefix = "model.layers.1.mlp"
    weights = {
        f"{prefix}.experts.{e}.{proj}.{kind}": mx.full((2, 3), e)
        for e in range(4)
        for proj in ("gate_proj", "up_proj", "down_proj")
        for kind in ("weight", "scales", "biases", "bias")
    }
    weights["lm_head.weight"] = mx.zeros((16, 8))
    weights["model.rotary_emb.inv_freq"] = mx.zeros((2,))
    clean = model.sanitize(weights)
    assert len(clean) == 12
    assert f"{prefix}.switch_mlp.down_proj.bias" in clean
    for value in clean.values():
        expected = np.broadcast_to(np.arange(4)[:, None, None], (4, 2, 3))
        np.testing.assert_array_equal(value, expected)
    assert model.sanitize(clean) == clean
    assert not model.cast_predicate(prefix + ".gate.e_score_correction_bias")
    assert model.cast_predicate(prefix + ".gate.weight")
    untied = m.Model(args())
    assert "lm_head.weight" in untied.sanitize({"lm_head.weight": mx.zeros((16, 8))})


def test_registration(monkeypatch, caplog):
    from rapid_mlx.byom.preflight import RAPID_MODEL_TYPES
    from rapid_mlx.utils import tokenizer as t

    name = "mlx_lm.models.minicpm5_moe"
    monkeypatch.delitem(sys.modules, name, raising=False)
    types = t._VENDORED_MODEL_TYPES - {"minicpm5_moe"}
    monkeypatch.setattr(t, "_VENDORED_MODEL_TYPES", types)
    original = builtins.__import__

    def fail(name, globals=None, locals=None, fromlist=(), level=0):
        if fromlist and "minicpm5_moe" in fromlist:
            raise ImportError("test unavailable")
        return original(name, globals, locals, fromlist, level)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", fail)
        t._register_vendored_archs()
    assert "minicpm5_moe vendored module failed to register" in caplog.text
    assert name not in sys.modules and "minicpm5_moe" not in t._VENDORED_MODEL_TYPES
    t._register_vendored_archs()
    t._register_vendored_archs()
    assert sys.modules[name] is m
    assert "minicpm5_moe" in t._VENDORED_MODEL_TYPES & RAPID_MODEL_TYPES
    code = (
        "import importlib, rapid_mlx.utils.tokenizer as t; "
        f"t._register_vendored_archs(); assert importlib.import_module({name!r}).Model"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True)
    assert result.returncode == 0, result.stderr


def test_group_limit_excludes_best_expert_outside_kept_group():
    # Group 0 holds the single best expert (0.9) but its top-two sum is 0.9;
    # group 1 sums to 1.2, so only group 1 may route.
    bias = mx.array([0.4, -0.5, -0.5, -0.5, 0.1, 0.1, -0.5, -0.5])
    logits = mx.zeros((1, 1, 8))
    inds, _ = m._group_expert_select(logits, bias, 2, 2, 1, 1.0, False)
    assert sorted(np.array(inds).reshape(-1).tolist()) == [4, 5]
    inds, _ = m._group_expert_select(logits, bias, 2, 1, 1, 1.0, False)
    assert 0 in np.array(inds).reshape(-1).tolist()
