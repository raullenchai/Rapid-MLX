import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from rapid_mlx.utils.deepseek_v41_1214 import Control, render_messages, tokenize_prompt

FIXTURES = Path(__file__).parent / "fixtures" / "deepseek_v41_1214"
INPUTS = json.loads((FIXTURES / "inputs.json").read_text())
OFFICIAL = json.loads((FIXTURES / "official.json").read_text())


class RecordedBackend:
    """Replay the official fast tokenizer's literal slices without its vocabulary."""

    def to_str(self):
        return json.dumps(
            {
                "added_tokens": [
                    {"content": text, "id": token}
                    for text, token in OFFICIAL["control_ids"].items()
                ],
                "padding": {"unused": True},
                "truncation": {"unused": True},
            }
        )

    def get_vocab_size(self, *, with_added_tokens):
        assert not with_added_tokens
        return 128000

    def get_added_tokens_decoder(self):
        return OFFICIAL["control_ids"]

    @classmethod
    def from_str(cls, data):
        assert json.loads(data) == {
            "added_tokens": [],
            "padding": None,
            "truncation": None,
        }
        return cls()

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=OFFICIAL["literal_ids"][text])


@pytest.mark.parametrize("case", INPUTS)
def test_official_prompt_and_ids(case):
    prompt = render_messages(**INPUTS[case])
    expected = OFFICIAL["cases"][case]
    assert (
        "".join(p.text if isinstance(p, Control) else p for p in prompt)
        == expected["text"]
    )
    assert (
        tokenize_prompt(prompt, SimpleNamespace(backend_tokenizer=RecordedBackend()))
        == expected["token_ids"]
    )


def test_literal_controls_with_a_real_fast_tokenizer():
    backend = Tokenizer(
        BPE(vocab=dict(zip(sorted(ByteLevel.alphabet()), range(256))), merges=[])
    )
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    case = INPUTS["literal_controls"]
    text = case["messages"][0]["content"]
    expected_literal = backend.encode(text, add_special_tokens=False).ids
    backend.add_special_tokens(list(OFFICIAL["control_ids"]))
    controls = {
        token.content: i for i, token in backend.get_added_tokens_decoder().items()
    }
    ids = tokenize_prompt(
        render_messages(**case), SimpleNamespace(backend_tokenizer=backend)
    )
    assert ids == [
        controls["<｜begin▁of▁sentence｜>"],
        controls["<｜User｜>"],
        *expected_literal,
        controls["<｜Assistant｜>"],
        controls["</think>"],
    ]
    assert backend.encode(text, add_special_tokens=False).ids != expected_literal


@pytest.mark.parametrize("bad", ['x" injected="', "a<b", "a>b", "a\nb"])
def test_names_that_cannot_be_quoted_are_rejected(bad):
    tool = {"type": "function", "function": {"name": bad, "parameters": {}}}
    user = {"role": "user", "content": "hi"}
    with pytest.raises(ValueError, match="Unsupported character"):
        render_messages(messages=[user], tools=[tool])
    for name, arguments in ((bad, "{}"), ("echo", json.dumps({bad: 1}))):
        call = {"id": "c", "type": "function"}
        call["function"] = {"name": name, "arguments": arguments}
        assistant = {"role": "assistant", "content": "", "tool_calls": [call]}
        with pytest.raises(ValueError, match="Unsupported character"):
            render_messages(messages=[user, assistant])


def test_namespace_description_is_prepended_to_the_tool_description():
    tool = {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Find pages.",
            "namespace": {"name": "web", "description": "Web tools."},
        },
    }
    prompt = render_messages(messages=[{"role": "user", "content": "hi"}], tools=[tool])
    text = "".join(piece for piece in prompt if isinstance(piece, str))
    assert '"name": "web::search"' in text
    assert "Web tools.\\nFind pages." in text
