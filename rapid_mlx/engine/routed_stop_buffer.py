# SPDX-License-Identifier: Apache-2.0
"""Stop-prefix holdback for text already classified by either output router."""

from dataclasses import replace

from .base import GenerationOutput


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
        if self.pending is not None and self.pending.channel != output.channel:
            emitted.extend(self.release())

        if output.channel == "content":
            self.answer_started = True
        active = (
            output.channel in ("content", "reasoning")
            and (not self.harmony or output.channel == "content")
            and (not self.answer_scoped or self.answer_started)
        )
        if not active:
            emitted.append(output)
            return emitted

        text = "".join(item.new_text for item in self.release()) + output.new_text
        # Preserve stop-list precedence on the unscoped path; Harmony chooses
        # the earliest occurrence within the final channel.
        matches = [text.find(stop) for stop in self.stops if stop in text]
        if matches:
            safe = min(matches) if self.harmony else matches[0]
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
                    tokens=[],
                    logprobs=None,
                    finished=False,
                    finish_reason=None,
                )
        emitted.append(replace(output, new_text=text[:safe]))
        return emitted
