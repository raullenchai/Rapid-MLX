"""The Dory2.0 decoder on a tiny random model: caches, padding, loops, loading."""

import json

import pytest

pytestmark = pytest.mark.requires_mlx

mx = pytest.importorskip("mlx.core")
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models.cache import ArraysCache, KVCache  # noqa: E402

from rapid_mlx.model_load_errors import (  # noqa: E402
    load_mlx_lm_checked,
    load_model_checked,
)
from rapid_mlx.models.dory2_native import get_model_classes  # noqa: E402

CONFIG = {
    "model_type": "dory2",
    "vocab_size": 48,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 6,
    "layer_types": [
        "linear_attention",
        "mlp",
        "full_attention",
        "linear_attention",
        "mlp",
        "full_attention",
    ],
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "linear_num_householder": 2,
    "n_input_layers": 2,
    "n_recurrent_layers": 3,
    "n_output_layers": 1,
    "n_recurrent_loops": 3,
    "loop_conditioning_hidden_size": 16,
    "loop_conditioning_max_loops": 8,
    "loop_adapter_rank": 4,
}
TOKENS = mx.array([[5, 9, 2, 31, 7, 40, 11, 3, 28, 16]])


def build(**changes):
    mx.random.seed(7)
    model_class, args_class = get_model_classes(dict(CONFIG))
    model = model_class(args_class.from_dict({**CONFIG, **changes}))
    model.eval()
    mx.eval(model.parameters())
    return model


def close(a, b, tolerance=2e-2):
    # Some Apple GPUs round float32 products differently per batch shape.
    assert a.shape == b.shape
    assert mx.max(mx.abs(a - b)).item() < tolerance


@pytest.mark.parametrize(
    "changes",
    [{}, {"loop_adapter_rank": 0, "loop_input_mixing": False}],
    ids=["adapters", "plain"],
)
@pytest.mark.parametrize("chunks", [(6, 4), (1,) * 10, (9, 1)])
def test_reading_in_pieces_matches_one_pass(changes, chunks):
    model = build(**changes)
    whole = model(TOKENS)
    cache, start, pieces = model.make_cache(), 0, []
    for size in chunks:
        pieces.append(model(TOKENS[:, start : start + size], cache))
        start += size
    close(mx.concatenate(pieces, axis=1), whole)


def test_every_loop_visit_keeps_its_own_history():
    model = build()
    cache = model.make_cache()
    # One input layer, two mixers visited three times, one output layer.
    assert [type(c) for c in cache] == [
        ArraysCache,
        *[KVCache, ArraysCache] * 3,
        KVCache,
    ]
    assert len(model.layers) == 2 + 3 * 3 + 1
    model(TOKENS, cache)
    assert {c.offset for c in cache if isinstance(c, KVCache)} == {TOKENS.shape[1]}
    first, second = cache[1].state[0], cache[3].state[0]
    assert mx.max(mx.abs(first - second)).item() > 1e-3


def test_loop_count_can_change_between_requests():
    model = build()
    three = model(TOKENS)
    stale = model.make_cache()
    model.args.n_recurrent_loops = 2
    assert mx.max(mx.abs(model(TOKENS) - three)).item() > 1e-3
    with pytest.raises(ValueError, match="requires 6 cache entries"):
        model(TOKENS, stale)
    model.args.n_recurrent_loops = 9
    with pytest.raises(ValueError, match="loop count"):
        model.make_cache()


def test_padded_rows_match_each_row_alone():
    from mlx_lm.generate import _make_cache

    model = build()
    rows = [[5, 9, 2, 31, 7, 40, 11], [8, 1, 22]]
    width = max(map(len, rows))
    padding = [width - len(row) for row in rows]
    cache = _make_cache(model, padding, None)
    batch = mx.array([[0] * pad + row for pad, row in zip(padding, rows)])
    prompt = model(batch, cache)
    step = model(mx.array([[6], [19]]), cache)
    for i, row in enumerate(rows):
        alone = model.make_cache()
        close(prompt[i : i + 1, padding[i] :], model(mx.array([row]), alone))
        close(step[i : i + 1], model(mx.array([[6, 19][i]])[None], alone))


def test_rows_padded_on_the_right_keep_their_last_real_tokens():
    model = build()
    mixer = model.layers[0].mixer
    x = mx.random.normal((2, 6, CONFIG["hidden_size"]))
    follow = mx.random.normal((2, 1, CONFIG["hidden_size"]))
    lengths = mx.array([6, 3])
    cache = ArraysCache(size=2)
    mixer(x, mx.arange(6) < lengths[:, None], cache)
    after = mixer(follow, None, cache)
    for i, n in enumerate(lengths.tolist()):
        alone = ArraysCache(size=2)
        mixer(x[i : i + 1, :n], None, alone)
        close(after[i : i + 1], mixer(follow[i : i + 1], None, alone))


def test_metal_kernel_matches_the_plain_path():
    model = build()
    fast = model(TOKENS)
    model.train()  # Training always uses the plain operations.
    close(model(TOKENS), fast)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"n_recurrent_loops": 0}, "loop count"),
        ({"n_recurrent_loops": 9}, "loop count"),
        ({"recurrent_kv_cache_mode": "shared"}, "per_loop"),
        ({"hidden_act": "silu"}, "squared ReLU"),
        ({"tie_word_embeddings": True}, "untied"),
        ({"n_output_layers": 2}, "layer layout"),
        ({"layer_types": ["mamba"] * 6}, "layer layout"),
        ({"linear_num_value_heads": 3}, "dimensions"),
        ({"loop_conditioning_hidden_size": 15}, "dimensions"),
    ],
)
def test_unsupported_configs_are_refused(changes, message):
    _, args_class = get_model_classes(dict(CONFIG))
    with pytest.raises(ValueError, match=message):
        args_class.from_dict({**CONFIG, **changes})


def save(model, path, *, repacked):
    prefix = "language_model." if repacked else ""
    weights = {
        prefix + name: value.swapaxes(1, 2) if name.endswith("conv1d.weight") else value
        for name, value in tree_flatten(model.parameters())
    }
    mx.save_safetensors(str(path / "model.safetensors"), weights, {"format": "mlx"})
    (path / "config.json").write_text(json.dumps(CONFIG))


@pytest.mark.parametrize("repacked", [False, True])
def test_a_saved_checkpoint_loads_and_answers_the_same(tmp_path, repacked):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    model = build()
    save(model, tmp_path, repacked=repacked)
    words = {f"w{i}": i for i in range(CONFIG["vocab_size"])}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(words, unk_token="w0")),
        unk_token="w0",
        eos_token="w1",
    ).save_pretrained(tmp_path)

    loaded, tokenizer = load_mlx_lm_checked(str(tmp_path))

    assert tokenizer.convert_tokens_to_ids("w5") == 5
    close(loaded(TOKENS), model(TOKENS), 1e-5)


def test_repacked_quantization_overrides_find_their_layers():
    block = {"group_size": 64, "language_model.lm_head": {"bits": 8}}
    config = {**CONFIG, "quantization": block, "quantization_config": dict(block)}
    get_model_classes(config)
    for key in ("quantization", "quantization_config"):
        assert config[key] == {"group_size": 64, "lm_head": {"bits": 8}}


def test_trellis_checkpoint_without_the_known_kernels_is_left_alone(tmp_path):
    config = {
        "model_type": "dory2",
        "model_file": "dory2_tcq.py",
        "trellis": {"model.layers.0.mixer.q_proj": 48},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "dory2_tcq.py").touch()
    model = object()

    loaded = load_model_checked(
        lambda path: (model, config), tmp_path, trust_remote_code=True
    )

    assert loaded == (model, config)
