"""Regenerate the golden data with the cached, pinned official encoder."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer

FIXTURES = Path(__file__).parent
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"


def main():
    snapshot = Path(sys.argv[1])
    if snapshot.name != REVISION:
        raise ValueError(f"Use the pinned snapshot {REVISION}")
    spec = importlib.util.spec_from_file_location(
        "official_encoding", snapshot / "encoding" / "encoding.py"
    )
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    backend = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    tokenizer = SimpleNamespace(backend_tokenizer=backend)
    literal, controls = official._literal_tokenizer(
        backend,
        backend.get_vocab_size(with_added_tokens=False),
        len(backend.get_added_tokens_decoder()),
    )
    cases = json.loads((FIXTURES / "inputs.json").read_text())
    outputs = {}
    literal_ids = {}
    control_ids = {}
    for name, case in cases.items():
        history = case["messages"].copy()
        if tools := case.get("tools"):
            if history[0]["role"] == "system":
                history[0] = dict(history[0], tools=tools)
            else:
                history.insert(0, {"role": "system", "content": "", "tools": tools})
        mode = "thinking" if case.get("enable_thinking", True) else "chat"
        prompt = official.encode_messages(history, thinking_mode=mode)
        ids = official.tokenize_prompt(prompt, tokenizer)
        outputs[name] = {"text": str(prompt), "token_ids": ids}
        cursor = 0
        for start, end in prompt.special_spans:
            if start > cursor:
                text = prompt[cursor:start]
                literal_ids[text] = literal.encode(text, add_special_tokens=False).ids
            marker = prompt[start:end]
            control_ids[marker] = controls[marker]
            cursor = end
        if cursor < len(prompt):
            text = prompt[cursor:]
            literal_ids[text] = literal.encode(text, add_special_tokens=False).ids

    output = {"cases": outputs, "literal_ids": literal_ids, "control_ids": control_ids}
    (FIXTURES / "official.json").write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
