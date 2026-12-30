# SPDX-License-Identifier: Apache-2.0
"""Set a partly read prompt aside so another one can be read first.

mlx-lm reads every admitted prompt in one batch, so a request that arrives
while a long prompt is being read has to merge its cache into that batch or
wait for the whole read. Merging pads every row to the longest one. Parking
does neither: the batch object leaves the generator whole, with its caches,
and comes back unchanged when the reader that passed it is done.
"""

from __future__ import annotations

from typing import Any


def install_prefill_parking(bg: Any) -> None:
    """Give ``bg`` a parking list that request removal also searches."""
    bg._parked_prefills = []
    base_remove = bg.remove

    def remove(uids: Any, *args: Any, **kwargs: Any) -> Any:
        gone = set(uids)
        for entry in list(bg._parked_prefills):
            batch, processing = entry
            keep = [i for i, uid in enumerate(batch.uids) if uid not in gone]
            if len(keep) == len(batch.uids):
                continue
            gone.difference_update(batch.uids)
            # Also when nobody is left: others may still hold this batch, and
            # filtering is what lets go of the cache it has read so far.
            batch.filter(keep)
            processing[:] = [processing[i] for i in keep]
            if not keep:
                bg._parked_prefills.remove(entry)
        return base_remove([uid for uid in uids if uid in gone], *args, **kwargs)

    bg.remove = remove


def can_park_prefills(bg: Any) -> bool:
    return getattr(bg, "_parked_prefills", None) is not None


def parked_rows(bg: Any) -> list[tuple[int, int]]:
    """``(uid, tokens read)`` for every prompt that is set aside."""
    return [
        (uid, int(seq[1]))
        for batch, processing in getattr(bg, "_parked_prefills", ())
        for uid, seq in zip(batch.uids, processing)
    ]


def park_prefill(bg: Any) -> None:
    """Move the prompt batch being read out of the generator."""
    batch = bg._prompt_batch
    bg._parked_prefills.append((batch, bg._currently_processing))
    bg._currently_processing = []
    bg._prompt_batch = type(batch).empty(
        batch.model, batch.fallback_sampler, prefill_step_size=batch.prefill_step_size
    )


def resume_prefill(bg: Any, uid: int) -> None:
    """Put the parked batch that holds ``uid`` back; the generator reads none."""
    for index, (batch, _) in enumerate(bg._parked_prefills):
        if uid in batch.uids:
            bg._prompt_batch, bg._currently_processing = bg._parked_prefills.pop(index)
            return


def split_unread_segment(bg: Any, uid: int, position: int) -> bool:
    """End a segment ``position`` tokens into ``uid``'s read, if still ahead.

    The generator reports the end of every segment, which is the point where a
    prompt-state snapshot can be taken.
    """
    batches = [
        (bg._prompt_batch, bg._currently_processing),
        *getattr(bg, "_parked_prefills", ()),
    ]
    segments, done = None, 0
    for batch, processing in batches:
        for row, seq in zip(batch.uids, processing):
            if row == uid:
                segments, done = seq[0], int(seq[1])
    for seq in bg._unprocessed_sequences:
        if seq[0] == uid:
            segments = seq[1]
    left = position - done
    if segments is None or left <= 0:
        return False
    for index, segment in enumerate(segments):
        if left == len(segment):
            return True
        if left < len(segment):
            segments[index : index + 1] = [segment[:left], segment[left:]]
            return True
        left -= len(segment)
    return False
