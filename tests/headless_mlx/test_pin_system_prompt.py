# SPDX-License-Identifier: Apache-2.0
"""``--pin-system-prompt`` keeps one entry that serves the system prompt."""

import logging
from types import SimpleNamespace

import pytest

from rapid_mlx import memory_cache
from rapid_mlx.config import get_config, reset_config
from rapid_mlx.engine.batched import BatchedEngine
from rapid_mlx.memory_cache import MemoryAwarePrefixCache, MemoryCacheConfig

SYSTEM = tuple(range(100, 140))


def _cache(**config):
    return MemoryAwarePrefixCache(
        object(), MemoryCacheConfig(max_memory_mb=64, **config)
    )


def _add(cache, tokens, size=128, non_trimmable=False):
    entry = memory_cache._CacheEntry(
        tokens=tuple(tokens), cache=[], memory_bytes=size, non_trimmable=non_trimmable
    )
    cache._entries[entry.tokens] = entry
    cache._sorted_keys = sorted(cache._entries)
    cache._note_stored_locked(entry.tokens)
    cache._ledger_add(entry)
    return entry.tokens


def test_pinned_prompt_outlives_newer_entries_but_never_blocks_eviction():
    cache = _cache()
    chat = _add(cache, (*SYSTEM, 1, 2, 3), size=4096)
    system = _add(cache, SYSTEM)
    header_only = _add(cache, (*SYSTEM[:5], 9))
    other = _add(cache, (7, 8))
    cache.pin_prefix(list(SYSTEM))
    cache.pin_prefix([])

    left = []
    while cache._evict_lru():
        left.append(set(cache._entries))
    # Both could serve the prompt; the smaller one stays, and it goes last.
    assert left == [{system, header_only, other}, {system, other}, {system}, set()]
    assert chat not in left[0]


def test_any_longer_conversation_can_hold_the_pin():
    cache = _cache()
    chat = _add(cache, (*SYSTEM, 1, 2, 3))
    _add(cache, (7, 8))
    cache.pin_prefix(list(SYSTEM))
    cache._evict_lru()
    assert set(cache._entries) == {chat}


def test_recurrent_entry_holds_only_what_its_checkpoints_restore(monkeypatch):
    monkeypatch.setattr(
        memory_cache,
        "_snap_position",
        lambda cache, length, target: 30 if length else 0,
    )
    cache = _cache(hybrid_reuse_max_entries=1)
    pinned = _add(cache, (*SYSTEM, 1), non_trimmable=True)
    _add(cache, (7, 8), non_trimmable=True)
    newest = _add(cache, (7, 9), non_trimmable=True)
    cache.pin_prefix(list(SYSTEM))
    cache._enforce_hybrid_bound_locked()
    assert set(cache._entries) == {pinned, newest}

    monkeypatch.setattr(memory_cache, "_snap_position", lambda *args: 0)
    cache._pin_holder.clear()
    assert cache._pin_holders_locked() == set()


def test_a_store_moves_the_pin_to_a_better_entry():
    cache = _cache()
    cache.pin_prefix(list(SYSTEM))
    assert cache._pin_holders_locked() == set()
    chat = _add(cache, (*SYSTEM, 1, 2, 3), size=4096)
    assert cache._pin_holders_locked() == {chat}
    _add(cache, (7, 8))
    assert cache._pin_holders_locked() == {chat}
    system = _add(cache, SYSTEM)
    assert cache._pin_holders_locked() == {system}
    # The same key stored again, then a holder that is gone.
    _add(cache, SYSTEM, size=8192)
    assert cache._pin_holders_locked() == {chat}
    cache._evict_entry_locked(chat, reason="test")
    assert cache._pin_holders_locked() == {system}


def test_evicting_does_not_search_the_cache_again(monkeypatch):
    cache = _cache()
    for index in range(200):
        _add(cache, (*SYSTEM, index))
    cache.pin_prefix(list(SYSTEM))
    cache._evict_lru()

    def searched(*args):
        raise AssertionError("an eviction compared entries again")

    monkeypatch.setattr(cache, "_covered_length", searched)
    for _ in range(198):
        cache._evict_lru()
    assert len(cache._entries) == 1


@pytest.mark.parametrize("pin", [False, True])
def test_longer_store_replaces_the_prefix_unless_it_is_pinned(monkeypatch, pin):
    cache = _cache()
    system = _add(cache, SYSTEM)
    if pin:
        cache.pin_prefix(list(SYSTEM))
    longer = (*SYSTEM, 1, 2)
    entry = memory_cache._CacheEntry(tokens=longer, cache=[], memory_bytes=128)
    monkeypatch.setattr(memory_cache, "_cache_has_non_trimmable", lambda cache: False)
    monkeypatch.setattr(memory_cache, "_trim_to_offset", lambda cache: cache)
    monkeypatch.setattr(
        memory_cache._CacheEntry, "create", classmethod(lambda cls, *a, **kw: entry)
    )
    assert cache.store(list(longer), [object()])
    assert set(cache._entries) == ({system, longer} if pin else {longer})


def test_only_the_most_recent_prompts_stay_pinned():
    cache = _cache()
    for first in (1, 2, 3, 4, 1, 5):
        cache.pin_prefix([first] * 20)
    assert [pin[0] for pin in cache._pins] == [3, 4, 1, 5]


def _engine(cache, renders):
    engine = BatchedEngine.__new__(BatchedEngine)
    engine._is_mllm = False
    engine._tokenizer = SimpleNamespace(encode=lambda text, **_: [ord(c) for c in text])
    engine._engine = SimpleNamespace(
        engine=SimpleNamespace(scheduler=SimpleNamespace(memory_aware_cache=cache))
    )

    def render(messages, tools=None, **kwargs):
        renders.append(messages)
        return f"{tools or ''}" + "".join(
            f"<{m['role']}>{m['content']}" for m in messages
        )

    engine._apply_chat_template = render
    return engine


def test_engine_pins_the_rendered_system_prompt_once_per_prompt():
    cache, renders = _cache(), []
    engine = _engine(cache, renders)
    system = {"role": "system", "content": "be brief"}
    for question in ("a", "b"):
        messages = [system, {"role": "user", "content": question}]
        engine._pin_system_prompt(messages, None, None, None)
    assert list(cache._pins) == [tuple(map(ord, "<system>be brief<user>"))]
    assert len(renders) == 2  # One pair of probes, reused by the second request.

    engine._pin_system_prompt([{"role": "user", "content": "a"}], None, None, None)
    assert len(cache._pins) == 1
    for index in range(20):
        prompt = [{"role": "system", "content": str(index)}]
        engine._pin_system_prompt(prompt, None, None, None)
    assert len(engine._pinned_system_prompts) <= 16


def test_template_that_cannot_render_the_prompt_pins_nothing(caplog):
    cache = _cache()
    engine = _engine(cache, [])
    engine._apply_chat_template = lambda *args, **kwargs: "constant"
    with caplog.at_level(logging.DEBUG, logger="rapid_mlx.engine.batched"):
        engine._pin_system_prompt(
            [{"role": "system", "content": "s"}], None, None, None
        )
    assert not cache._pins
    assert "not pinned" in caplog.text


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
async def test_chat_pins_only_when_asked(enabled, streaming):
    engine = _engine(_cache(), [])
    engine._loaded = True
    pinned = []
    engine._pin_system_prompt = lambda messages, *args: pinned.append(messages)

    class ReachedError(Exception):
        pass

    def stop():
        raise ReachedError

    engine._needs_prefix_boundary_snapshot = stop
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    reset_config()
    get_config().pin_system_prompt = enabled
    try:
        with pytest.raises(ReachedError):
            # The pin comes before the boundary gate on both paths.
            if streaming:
                async for _ in engine.stream_chat(messages):
                    pass
            else:
                await engine.chat(messages)
    finally:
        reset_config()
    assert pinned == ([messages] if enabled else [])
