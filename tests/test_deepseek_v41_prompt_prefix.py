"""Drive native serving's prefill and publication with NumPy-backed state."""

import ast
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from rapid_mlx.models.deepseek_v41_native.draft_depth import DraftDepthPolicy
from rapid_mlx.models.deepseek_v41_native.prompt_prefix import PromptPrefix


@pytest.fixture
def lane():
    class Layer:
        window = 4
        ratio = 2
        comp_state = None

        def __init__(self, capacity):
            self.win_kv = np.zeros((1, self.window), dtype=int)
            self.comp_kv = np.zeros((1, capacity // self.ratio), dtype=int)
            self.index_k = self.comp_kv.copy()

        def write_window(self, start, rows):
            width = min(rows.shape[1], self.window)
            slots = np.arange(start + rows.shape[1] - width, start + rows.shape[1])
            self.win_kv[:, slots % self.window] = rows[:, -width:]

    class Drafter:
        def reset(self):
            self.position = -1
            self.windows = {0: []}

        def observe_many(self, hidden, position, *, defer):
            assert position == self.position + 1
            self.position += hidden.shape[1]
            self.windows[0] = (self.windows[0] + hidden[0].tolist())[-4:]

    runtime = SimpleNamespace(
        drafter=Drafter(), prefill_chunk=2, stop_ids=frozenset(), prompt_prefix=None
    )
    runtime.reset = runtime.drafter.reset
    prefills = []
    fail = Event()

    def model(ids, cache, *, enable_rollback=False, **kwargs):
        start, end = cache.offset, cache.offset + ids.shape[1]
        layer = cache.layers[0]
        if enable_rollback and fail.is_set():
            raise RuntimeError("verify failed")
        if not enable_rollback:
            prefills.append(start)
        # Every restored component influences the next token.
        checksum = (
            ids.sum()
            + layer.win_kv.sum()
            + layer.comp_kv[:, : start // 2].sum()
            + layer.index_k[:, : start // 2].sum()
            + cache.engram_ids[:, :start].sum()
            + sum(runtime.drafter.windows[0])
        )
        logits = np.zeros((*ids.shape, 97))
        logits[..., checksum % 97] = 1
        layer.write_window(start, ids)
        if end // 2 > start // 2:
            layer.comp_kv[:, start // 2 : end // 2] = ids.sum()
            layer.index_k[:, start // 2 : end // 2] = checksum
        cache.engram_ids[:, start:end] = ids
        cache.offset = end
        return logits, ids

    model.make_cache = lambda max_seq_len: SimpleNamespace(
        offset=0,
        layers=[Layer(max_seq_len)],
        engram_ids=np.zeros((1, max_seq_len), dtype=int),
        disable_rollback=lambda: None,
    )
    path = (
        Path(__file__).resolve().parents[1]
        / "rapid_mlx/models/deepseek_v41_native/serving.py"
    )
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and node.module in {"__future__", "http_1214"}
        or isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "MAX_INPUT_TOKENS"
        or isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name
        in {
            "GenerationChunk",
            "render_prompt",
            "stream_generate",
            "_match",
            "_observe_verified",
        }
    ]
    namespace = {
        "__package__": "rapid_mlx.models.deepseek_v41_native",
        "HTTPException": HTTPException,
        "dataclass": dataclass,
        "time": time,
        "logger": logging.getLogger(__name__),
        "PromptPrefix": PromptPrefix,
        "DraftDepthPolicy": DraftDepthPolicy,
        "draft_depth": lambda: 1,
        "DSpark": Drafter,
        "NaiveStreamingDetokenizer": lambda _: SimpleNamespace(
            text="", add_token=lambda _: None, finalize=lambda: None
        ),
        "mx": SimpleNamespace(
            eval=lambda *args: None,
            array=np.array,
            arange=np.arange,
            argmax=np.argmax,
            concatenate=np.concatenate,
            int32=np.int32,
        ),
    }
    exec(compile(tree, str(path), "exec"), namespace)

    def stream(prompt, succeeded=None):
        prefills.clear()
        return namespace["stream_generate"](
            model,
            SimpleNamespace(eos_token_id=99),
            prompt,
            runtime=runtime,
            max_tokens=1,
            generation_succeeded=succeeded,
        )

    return stream, runtime, prefills, fail, namespace["render_prompt"]


@pytest.mark.parametrize("suffix,reused", [([52, 53, 54], 10), ([], 8)])
def test_longest_full_chunk_matches_cold(lane, suffix, reused):
    stream, _, prefills, *_ = lane
    prompt = list(range(1, 11))
    followup = prompt + suffix
    cold = list(stream(followup))
    receipt = Event()
    list(stream(prompt, receipt))
    receipt.set()
    assert list(stream(followup, Event())) == cold
    assert prefills == list(range(reused, len(followup), 2))


def test_long_prompt_retains_1214_prefix(lane):
    stream, runtime, prefills, *_ = lane
    prompt = [1] * 8224
    receipt = Event()
    list(stream(prompt, receipt))
    receipt.set()
    assert runtime.prompt_prefix is not None
    assert runtime.prompt_prefix.cache.engram_ids.shape[1] == len(prompt) + 1 + 8
    list(stream(prompt + [2], Event()))
    assert prefills == [len(prompt)]


def test_1017_prompt_rejects_above_8192(lane):
    *_, render_prompt = lane
    tokenizer = SimpleNamespace(bos_token=None, eos_token=None)
    tokenizer.encode = lambda *_args, **_kwargs: [1] * 8193
    request = SimpleNamespace(
        tools=None, messages=[SimpleNamespace(role="user", content="prompt")]
    )
    with pytest.raises(HTTPException) as exc:
        render_prompt(tokenizer, None, request)
    assert exc.value.status_code == 400
    assert exc.value.detail == (
        "DeepSeek V4.1 Flash currently supports at most 8192 input tokens "
        "in the qualified product lane"
    )


def test_divergence_and_unconfirmed_requests(lane):
    stream, runtime, prefills, fail, _ = lane
    prompt = list(range(12))
    followup = prompt[:9] + [77, 35]
    cold = list(stream(followup))
    receipt = Event()
    list(stream(prompt, receipt))
    receipt.set()
    assert list(stream(followup, Event())) == cold
    assert prefills == [8, 10]
    # Even exhausted generation is ineligible without the HTTP success signal.
    pending = stream(followup, Event())
    next(pending)
    assert prefills[0] == 0
    pending.close()
    assert runtime.prompt_prefix is None

    list(stream(prompt, receipt))
    fail.set()
    with pytest.raises(RuntimeError, match="verify failed"):
        list(stream(followup, Event()))
    assert runtime.prompt_prefix is None


def test_a_prompt_that_differs_in_the_first_chunk_starts_cold(lane):
    stream, _, prefills, *_ = lane
    unrelated = [90, 91, 92, 93, 94]
    cold = list(stream(unrelated))
    receipt = Event()
    list(stream(list(range(1, 11)), receipt))
    receipt.set()
    assert list(stream(unrelated, Event())) == cold
    assert prefills[0] == 0
