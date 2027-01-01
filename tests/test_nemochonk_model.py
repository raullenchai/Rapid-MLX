# SPDX-License-Identifier: Apache-2.0
"""NemoChonk (Mistral 5) text model on tiny random weights."""

import importlib.util
import json
import sys

import pytest

pytestmark = pytest.mark.requires_mlx

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

from rapid_mlx import _mlx_compat  # noqa: E402

_mlx_compat.install()

from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList  # noqa: E402

from rapid_mlx.models import mistral_large5, nemochonk  # noqa: E402

CONFIG = {
    "model_type": "nemochonk",
    "vocab_size": 256,
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "hybrid_layer_pattern": "M-*EME",
    "gdp": {
        "n_qk_heads": 2,
        "n_v_heads": 2,
        "qk_head_dim": 32,
        "v_head_dim": 16,
        "conv_kernel_size": 4,
        "num_householder": 3,
    },
    "dsa": {"topk": 4, "n_heads": 2, "head_dim": 32},
    "moe": {
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "expert_hidden_dim": 64,
        "expert_latent_dim": 32,
    },
}


@pytest.fixture
def model():
    return _random_model(CONFIG["hybrid_layer_pattern"])


def _random_model(pattern):
    mx.random.seed(7)
    args = nemochonk.ModelArgs.from_dict(CONFIG | {"hybrid_layer_pattern": pattern})
    model = nemochonk.Model(args)
    # Ones would hide a swapped weight.
    params = [
        (name, mx.random.normal(value.shape) * 0.1 + 0.3 * (value.ndim == 1))
        for name, value in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("prefill", [2, 5, 11])
def test_cached_steps_match_one_pass(model, prefill):
    tokens = mx.array([[5, 9, 2, 77, 31, 8, 140, 3, 60, 21, 4, 19]])
    whole = model(tokens)
    cache = model.make_cache()
    parts = [model(tokens[:, :prefill], cache=cache)]
    for i in range(prefill, tokens.shape[1]):
        parts.append(model(tokens[:, i : i + 1], cache=cache))
    assert mx.allclose(whole, mx.concatenate(parts, axis=1), atol=1e-3).item()


@pytest.mark.parametrize("pattern", ["M-*EME", "M-*EME*EME*"])
def test_padded_row_matches_the_same_prompt_alone(pattern):
    # A second sparse layer reads what the first one left at padding steps.
    model = _random_model(pattern)
    alone = model.make_cache()
    model(mx.array([[10, 11]]), cache=alone)
    expected = model(mx.array([[12]]), cache=alone)

    pad = [0, 4]
    batch = [
        ArraysCache(size=2, left_padding=pad)
        if layer.is_linear
        else CacheList(BatchKVCache(pad), BatchKVCache(pad))
        for layer in model.layers
    ]
    model(mx.array([[1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 10, 11]]), cache=batch)
    actual = model(mx.array([[7], [12]]), cache=batch)
    assert mx.allclose(expected[0], actual[1], atol=1e-3).item()


@pytest.mark.parametrize("pattern", ["M-*EME", "M-*EME*EME*"])
def test_row_padded_on_the_right_matches_the_same_prompt_alone(pattern):
    # The scheduler reads prompts of different lengths together this way.
    # Importing it makes a fresh batch count each row's length.
    import rapid_mlx.scheduler  # noqa: F401

    model = _random_model(pattern)
    alone = model.make_cache()
    model(mx.array([[10, 11]]), cache=alone)
    expected = model(mx.array([[12]]), cache=alone)

    batch = [
        type(c).merge([c, d])
        for c, d in zip(model.make_cache(), model.make_cache(), strict=True)
    ]
    for c in batch:
        c.prepare(lengths=[6, 2], right_padding=[0, 4])
    model(mx.array([[1, 2, 3, 4, 5, 6], [10, 11, 0, 0, 0, 0]]), cache=batch)
    for c in batch:
        c.finalize()
    actual = model(mx.array([[7], [12]]), cache=batch)
    assert mx.allclose(expected[0], actual[1], atol=1e-3).item()


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal device")
def test_kernel_matches_the_reference_steps(monkeypatch):
    mx.random.seed(3)
    batch, steps, heads, repeats = 2, 5, 3, 3
    q = mx.random.normal((batch, steps, heads, 32)) * 0.1
    k = mx.random.normal((batch, steps * repeats, heads, 32)) * 0.1
    v = mx.random.normal((batch, steps * repeats, heads, 8))
    g = mx.random.uniform(shape=(batch, steps, heads))
    beta = mx.random.uniform(shape=(batch, steps * repeats, heads))
    state = mx.random.normal((batch, heads, 8, 32))
    args = (q, k, v, g, beta, state, repeats)
    fast = nemochonk.gdp_householder_update(*args)
    monkeypatch.setattr(nemochonk, "_GDP_HOUSEHOLDER_KERNEL", None)
    slow = nemochonk.gdp_householder_update(*args)
    for a, b in zip(fast, slow, strict=True):
        assert mx.allclose(a, b, atol=1e-4).item()


def test_expert_quantization_runs(model):
    nn.quantize(
        model,
        group_size=32,
        bits=4,
        mode="mxfp4",
        class_predicate=lambda path, module: (
            "switch_mlp" in path and hasattr(module, "to_quantized")
        ),
    )
    logits = model(mx.array([[1, 2, 3, 4, 5, 6]]))
    assert mx.all(mx.isfinite(logits)).item()


def test_converted_weights_pass_through_without_vision_and_mtp(model):
    own = dict(tree_flatten(model.parameters()))
    extra = {
        "vision_encoder.patch_conv.weight": mx.zeros((4,)),
        "mtp.linear.weight": mx.zeros((4,)),
        "model.layers.0.mlp.w1.qscale_weight": mx.zeros((4,)),
    }
    assert model.sanitize(own | extra).keys() == own.keys()


def test_short_config_names_describe_the_same_model():
    names = {
        "hidden_size": "dim",
        "intermediate_size": "hidden_dim",
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "num_key_value_heads": "n_kv_heads",
        "rms_norm_eps": "norm_eps",
        "tie_word_embeddings": "tied_embeddings",
    }
    # Values that no default can stand in for.
    long = CONFIG | {
        "num_hidden_layers": 3,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-3,
        "tie_word_embeddings": True,
    }
    short = {names.get(key, key): value for key, value in long.items()}
    assert not names.keys() & short.keys()
    expected = nemochonk.ModelArgs.from_dict(long)
    actual = nemochonk.ModelArgs.from_dict(short)
    for key in names:
        assert getattr(actual, key) == getattr(expected, key) == long[key]


def test_a_decay_floor_keeps_more_of_the_state():
    prompt = mx.array([[5, 9, 2, 77, 31]])
    free = _random_model(CONFIG["hybrid_layer_pattern"])
    held = _random_model(CONFIG["hybrid_layer_pattern"])
    for layer in held.layers:
        if layer.is_linear:
            layer.linear_attn.decay_lower_bound = 0.0
    assert not mx.allclose(free(prompt), held(prompt), atol=1e-3).item()


def test_many_tokens_route_like_few(model):
    # 64 or more choices of an expert take the sorted path.
    prompt = mx.array([[(7 * i) % 251 for i in range(40)]])
    cache = model.make_cache()
    parts = [model(prompt[:, i : i + 8], cache=cache) for i in range(0, 40, 8)]
    whole = model(prompt)
    assert mx.allclose(whole, mx.concatenate(parts, axis=1), atol=1e-3).item()


def test_no_kernel_without_a_metal_device(monkeypatch):
    monkeypatch.setattr(mx.metal, "is_available", lambda: False)
    assert nemochonk._make_gdp_householder_kernel() is None


def test_a_pattern_with_an_unknown_layer_is_refused():
    with pytest.raises(ValueError, match="hybrid_layer_pattern"):
        nemochonk.ModelArgs.from_dict(CONFIG | {"hybrid_layer_pattern": "M-X"})


LARGE5 = {
    "model_type": "mistral_large5",
    "vision_config": {"model_type": "pixtral"},
    "text_config": {
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "hybrid_layer_pattern": "M-*EME",
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
        "index_topk": 4,
        "index_n_heads": 2,
        "index_head_dim": 32,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "moe_latent_size": 32,
    },
}


def _logit(p):
    return mx.log(p / (1 - p))


def _to_large5(weights):
    """Write the weights the way the ``mistral_large5`` layout stores them."""

    def by_head(w):
        # Rows are grouped by update here and by head there.
        return (
            w.reshape(3, 2, -1, *w.shape[1:])
            .transpose(1, 0, *range(2, w.ndim + 2))
            .reshape(w.shape)
        )

    old = dict(weights)
    new = {
        "vision_tower.ln_pre.weight": mx.zeros((1,)),
        "language_model.mtp.norm.weight": mx.zeros((1,)),
    }
    for i, linear in enumerate([True, False, True]):
        src, dst = f"model.layers.{i}.", f"language_model.model.layers.{i}."
        if linear:
            a = src + "linear_attn."
            q, k, v, gate, decay, beta, conv = (
                old.pop(f"{a}{n}.weight")
                for n in [
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_gate",
                    "decay_proj",
                    "beta_proj",
                    "conv1d",
                ]
            )
            new[dst + "self_attn.wqkv_gate.weight"] = mx.concatenate(
                [q, by_head(k), by_head(v), gate]
            )
            new[dst + "self_attn.w_decay_beta.weight"] = mx.concatenate(
                [decay, by_head(beta)]
            )
            cq, ck, cv = mx.split(conv, [len(q), len(q) + len(k)])
            new[dst + "self_attn.conv1d.weight"] = mx.concatenate(
                [cq, by_head(ck), by_head(cv)]
            )
            new[dst + "self_attn.o_norm.weight"] = old.pop(a + "o_norm")
        else:
            new[dst + "self_attn.qkv_proj.weight"] = mx.concatenate(
                [old.pop(f"{src}self_attn.{n}_proj.weight") for n in "qkv"]
            )
        if i:
            new[dst + "mlp.shortcut_norm.weight"] = old.pop(
                src + "shortcut_pre_norm.weight"
            )
            new[dst + "mlp.shortcut_wide_residual.read_logit"] = _logit(
                old.pop(src + "shortcut_read_weight")
            )
        for ours, theirs in (("attn", "attention"), ("ffn", "ffn")):
            read, write, keep = (
                old.pop(f"{src}{ours}_conn.{n}_weight")
                for n in ("read", "write", "retain")
            )
            path = f"{dst}{theirs}_wide_residual."
            new[path + "read_logit"] = _logit(read)
            new[path + "write_logit"] = _logit(write / 2)
            new[path + "retention_logit"] = -_logit((1 - keep) / 0.1)
    new["language_model.model.wide_residual_readout.read_logit"] = _logit(
        old.pop("model.head_read_weight")
    )
    for name, value in old.items():
        new["language_model." + name.replace("linear_attn", "self_attn")] = value
    return new


def test_both_layouts_are_the_same_network(model):
    residuals = [
        (name, mx.random.uniform(low, high, value.shape))
        for name, value in tree_flatten(model.parameters())
        for low, high in [(0.91, 0.99) if "retain" in name else (0.1, 0.9)]
        if name.endswith(("read_weight", "write_weight", "retain_weight"))
    ]
    model.update(tree_unflatten(residuals))
    other = mistral_large5.Model(mistral_large5.ModelArgs.from_dict(LARGE5))
    stored = _to_large5(tree_flatten(model.parameters()))
    other.load_weights(list(other.sanitize(stored).items()))

    tokens = mx.array([[5, 9, 2, 77, 31, 8, 140, 3]])
    expected = model(tokens)
    assert mx.allclose(expected, other(tokens), atol=1e-3).item()
    assert len(other.layers) == len(model.layers)
    cache = other.make_cache()
    parts = [other(tokens[:, :5], cache=cache), other(tokens[:, 5:], cache=cache)]
    assert mx.allclose(expected, mx.concatenate(parts, axis=1), atol=1e-3).item()


def test_a_saved_model_loads_again(model):
    other = mistral_large5.Model(mistral_large5.ModelArgs.from_dict(LARGE5))
    saved = dict(tree_flatten(other.parameters()))
    assert other.sanitize(saved).keys() == saved.keys()


def test_a_published_mixed_quantization_loads(tmp_path):
    from mlx_lm.utils import load_model

    from rapid_mlx.utils.tokenizer import _register_vendored_archs

    _register_vendored_archs()
    other = mistral_large5.Model(mistral_large5.ModelArgs.from_dict(LARGE5))
    wide = {"bits": 8, "group_size": 32, "mode": "affine"}
    modes = {
        name: {"bits": 4, "group_size": 32, "mode": "mxfp4"}
        if "switch_mlp" in name
        else wide
        for name, module in other.named_modules()
        if hasattr(module, "to_quantized")
        and not name.endswith(("w_decay_beta", "gate", "wk", "weights_proj"))
        or name.endswith("wqkv_gate")
    }
    nn.quantize(other, class_predicate=lambda name, _: modes.get(name, False))
    weights = dict(tree_flatten(other.parameters()))
    assert "language_model.model.layers.0.self_attn.wqkv_gate.scales" in weights
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        weights | {"vision_tower.ln_pre.weight": mx.zeros((1,))},
    )
    missing = {"language_model.mtp.layers.0.self_attn.qkv_proj": wide}
    quantization = {"bits": 4, "group_size": 64, "mode": "affine"} | modes | missing
    (tmp_path / "config.json").write_text(
        json.dumps(LARGE5 | {"quantization": quantization})
    )
    loaded, _ = load_model(tmp_path)
    tokens = mx.array([[5, 9, 2, 77, 31, 8]])
    assert mx.allclose(other(tokens), loaded(tokens), atol=1e-4).item()


def test_a_checkpoint_with_a_vision_tower_uses_the_text_engine(tmp_path):
    from rapid_mlx.api.utils import mllm_arch_unsupported_but_text_vendored
    from rapid_mlx.model_auto_config import detect_model_config

    (tmp_path / "config.json").write_text(json.dumps(LARGE5))
    assert mllm_arch_unsupported_but_text_vendored(str(tmp_path))
    config = detect_model_config(str(tmp_path))
    assert (config.tool_call_parser, config.reasoning_parser) == ("mistral", "mistral")
    assert config.is_hybrid and config.is_moe and config.is_text_only


def test_an_unknown_router_score_is_refused():
    with pytest.raises(ValueError, match="softmax"):
        mistral_large5.ModelArgs.from_dict(
            {"text_config": LARGE5["text_config"] | {"scoring_func": "softmax"}}
        )


@pytest.mark.parametrize("name", ["nemochonk", "mistral_large5"])
def test_the_architecture_is_registered(name):
    from rapid_mlx.byom.preflight import RAPID_MODEL_TYPES
    from rapid_mlx.utils import tokenizer

    tokenizer._register_vendored_archs()
    assert name in RAPID_MODEL_TYPES
    assert f"mlx_lm.models.{name}" in sys.modules


@pytest.mark.parametrize("name", ["nemochonk", "mistral_large5"])
def test_a_native_architecture_is_preferred(name, monkeypatch):
    from rapid_mlx.utils import tokenizer

    key = f"mlx_lm.models.{name}"
    monkeypatch.delitem(sys.modules, key, raising=False)
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda target: (
            importlib.util.spec_from_loader(target, loader=None)
            if target == key
            else real(target)
        ),
    )
    tokenizer._register_vendored_archs()
    assert key not in sys.modules


def test_a_failed_lookup_or_import_is_reported(monkeypatch, caplog):
    from rapid_mlx.utils import tokenizer

    caplog.set_level("WARNING", logger="rapid_mlx.utils.tokenizer")
    key = "mlx_lm.models.nemochonk"
    monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setitem(sys.modules, "rapid_mlx.models.nemochonk", None)
    real = importlib.util.find_spec

    def find_spec(target):
        if target == key:
            raise ValueError(target)
        return real(target)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    tokenizer._register_vendored_archs()
    assert key not in sys.modules
    assert "nemochonk vendored module failed to register" in caplog.text
