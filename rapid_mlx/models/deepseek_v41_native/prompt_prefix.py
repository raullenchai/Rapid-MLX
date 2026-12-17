"""Prompt checkpoints for the single-lane Flash 1214 server."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event
from typing import Any


@dataclass
class PromptChunk:
    ring_rows: list[Any]
    draft_windows: dict[int, list[Any]]


@dataclass
class PromptPrefix:
    tokens: list[int]
    cache: Any
    succeeded: Event
    chunk_size: int
    track_draft: bool
    chunks: list[PromptChunk] = field(default_factory=list)

    def capture(self, start: int, mx: Any, drafter: Any) -> None:
        end = start + self.chunk_size
        positions = mx.arange(start, end)
        rows = [
            layer.win_kv[:, positions % layer.window] for layer in self.cache.layers
        ]
        mx.eval(rows)
        # DSpark replaces each window list when it appends a row.
        windows = drafter.windows.copy() if self.track_draft else {}
        self.chunks.append(PromptChunk(rows, windows))

    def restore(self, previous: PromptPrefix, mx: Any, drafter: Any) -> int:
        if (
            not previous.succeeded.is_set()
            or previous.chunk_size != self.chunk_size
            or previous.track_draft != self.track_draft
        ):
            return 0
        # Keep the final forward in the prefill loop for the next-token logits.
        limit = min(len(previous.chunks), (len(self.tokens) - 1) // self.chunk_size)
        match = 0
        for start in range(0, limit * self.chunk_size, self.chunk_size):
            end = start + self.chunk_size
            if self.tokens[start:end] != previous.tokens[start:end]:
                break
            match = end
        if not match:
            return 0

        self.chunks = previous.chunks[: match // self.chunk_size]
        for index, (source, target) in enumerate(
            zip(previous.cache.layers, self.cache.layers, strict=True)
        ):
            count = (target.window + self.chunk_size - 1) // self.chunk_size
            rows = mx.concatenate(
                [chunk.ring_rows[index] for chunk in self.chunks[-count:]], axis=1
            )
            target.write_window(match - rows.shape[1], rows)
            if target.comp_kv is not None:
                # At full chunk boundaries every compression group is closed.
                # Later prompt and verify writes only touch subsequent groups.
                groups = match // target.ratio
                target.comp_kv[:, :groups] = source.comp_kv[:, :groups]
                if target.index_k is not None:
                    target.index_k[:, :groups] = source.index_k[:, :groups]
        if self.cache.engram_ids is not None:
            self.cache.engram_ids[:, :match] = previous.cache.engram_ids[:, :match]
        self.cache.offset = match
        if self.track_draft:
            drafter.position = match - 1
            drafter.windows = self.chunks[-1].draft_windows.copy()
        return match
