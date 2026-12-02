# SPDX-License-Identifier: Apache-2.0
"""Stop-prefix holdback for text already classified by either output router."""

from dataclasses import replace

from .base import GenerationOutput


def _lane(channel: str | None) -> str | None:
    # Unrouted fallback text (``None``) continues the answer channel.
    return "content" if channel is None else channel


class RoutedStopBuffer:
    def __init__(self, stops: list[str], *, harmony: bool, answer_scoped: bool):
        self.stops = tuple(stop for stop in stops if stop)
        self.harmony = harmony
        self.answer_scoped = answer_scoped
        self.answer_started = False
        self.stopped = False
        self.pending: GenerationOutput | None = None

    def release(self) -> list[GenerationOutput]:
        """Drain the held suffix once, retaining its original channel."""
        if self.pending is None:
            return []
        pending, self.pending = self.pending, None
        return [pending]

    def feed(self, output: GenerationOutput) -> list[GenerationOutput]:
        if self.stopped:
            return (
                [
                    replace(
                        output, new_text="", tokens=[], tool_calls=None, logprobs=None
                    )
                ]
                if output.finished
                else []
            )

        emitted = []
        # Never join text across semantic boundaries or move a held suffix
        # past a tool payload. Only the current channel can have pending text.
        if self.pending is not None and _lane(self.pending.channel) != _lane(
            output.channel
        ):
            emitted.extend(self.release())

        # ``None`` is unrouted text after a router failure: it stays on the
        # legacy parser path downstream but is still stop-filtered as answer.
        answer = output.channel in ("content", None)
        if answer:
            self.answer_started = True
        active = (
            (answer or output.channel == "reasoning")
            and (not self.harmony or answer)
            and (not self.answer_scoped or self.answer_started)
        )
        if not active:
            emitted.append(output)
            return emitted

        for pending in self.release():
            logprobs = []
            for item in (pending, output):
                if isinstance(item.logprobs, list):
                    logprobs.extend(item.logprobs)
                elif item.logprobs is not None:
                    logprobs.append(item.logprobs)
            output = replace(
                output,
                # An empty terminal sentinel carries no channel of its own.
                channel=(
                    pending.channel
                    if output.channel is None and not output.new_text
                    else output.channel
                ),
                new_text=pending.new_text + output.new_text,
                tokens=pending.tokens + output.tokens,
                logprobs=logprobs or None,
            )
        text = output.new_text
        matches = [text.find(stop) for stop in self.stops if stop in text]
        if matches:
            safe = min(matches)
            self.stopped = True
        else:
            held = max(
                (
                    size
                    for stop in self.stops
                    for size in range(1, min(len(stop), len(text) + 1))
                    if text.endswith(stop[:size])
                ),
                default=0,
            )
            safe = len(text) if output.finished else len(text) - held
            if safe < len(text):
                self.pending = replace(
                    output,
                    new_text=text[safe:],
                    # A token can straddle the visible/held text boundary.
                    # Emit its metadata once, with its first visible text.
                    tokens=[] if safe else output.tokens,
                    logprobs=None if safe else output.logprobs,
                    finished=False,
                    finish_reason=None,
                )
        emitted.append(
            replace(
                output,
                new_text=text[:safe],
                tokens=output.tokens if safe else [],
                logprobs=output.logprobs if safe else None,
            )
        )
        return emitted
