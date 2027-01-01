# SPDX-License-Identifier: Apache-2.0
"""Prompts keep their spaces when a model declares the wrong tokenizer class."""

import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoTokenizer

from rapid_mlx.utils.tokenizer import repair_byte_level_decoder

TEXT = "Name one planet.\n    return x\n"


def _save(folder, tokenizer, tokenizer_class="LlamaTokenizerFast"):
    folder.mkdir(exist_ok=True)
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": tokenizer_class, "legacy": True})
    )
    return AutoTokenizer.from_pretrained(folder)


def _byte_level(extra=()):
    letters = sorted(pre_tokenizers.ByteLevel.alphabet()) + list(extra)
    tokenizer = Tokenizer(
        models.BPE(vocab={c: i for i, c in enumerate(letters)}, merges=[])
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def _ids(tokenizer):
    return tokenizer.encode(TEXT, add_special_tokens=False)


def test_spaces_and_newlines_reach_the_model(tmp_path):
    source = _byte_level()
    loaded = _save(tmp_path / "m", source)
    # The defect itself. If this fails, transformers no longer needs the repair.
    assert _ids(loaded) != source.encode(TEXT, add_special_tokens=False).ids

    assert repair_byte_level_decoder(loaded) is True

    assert _ids(loaded) == source.encode(TEXT, add_special_tokens=False).ids
    assert loaded.decode(_ids(loaded)) == TEXT
    assert repair_byte_level_decoder(loaded) is False


@pytest.mark.parametrize("case", ["correct class", "metaspace vocab", "no file"])
def test_other_tokenizers_keep_their_rules(tmp_path, case):
    source = _byte_level(extra=["▁"] if case == "metaspace vocab" else [])
    name = (
        "PreTrainedTokenizerFast" if case == "correct class" else "LlamaTokenizerFast"
    )
    loaded = _save(tmp_path / "m", source, name)
    if case == "no file":
        (tmp_path / "m" / "tokenizer.json").unlink()
    before = str(loaded.backend_tokenizer.pre_tokenizer)

    repair_byte_level_decoder(loaded)

    assert str(loaded.backend_tokenizer.pre_tokenizer) == before


def test_file_without_byte_level_rules_is_left_alone(tmp_path):
    source = _byte_level()
    source.pre_tokenizer = pre_tokenizers.Whitespace()
    loaded = _save(tmp_path / "m", source)
    before = _ids(loaded)

    repair_byte_level_decoder(loaded)

    assert _ids(loaded) == before


def test_unreadable_file_does_not_block_loading(tmp_path, caplog):
    loaded = _save(tmp_path / "m", _byte_level())
    (tmp_path / "m" / "tokenizer.json").write_text("{")

    repair_byte_level_decoder(loaded)

    assert "could not check the tokenizer's splitting rules" in caplog.text
