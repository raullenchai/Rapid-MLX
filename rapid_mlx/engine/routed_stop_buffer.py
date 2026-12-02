# SPDX-License-Identifier: Apache-2.0
"""Stop-prefix holdback for text already classified by either output router."""

from dataclasses import replace

from .base import GenerationOutput


def _lane(channel: str | None) -> str | None:
    # Unrouted fallback text (``None``) continues the answer channel.
    return "content" if channel is None else channel


class RoutedStopBuffer:
    def __init__(self, stops: str | list[str], *, harmony: bool, answer_scoped: bool):
        if isinstance(stops, str):
            stops = [stops]
        self.stops = tuple(stop for stop in stops if stop)
        self.harmony = harmony
        self.answer_scoped = answer_scoped
        self.answer_started = False
        self.stopped = False
        self.matched_stop: str | None = None
        self.pending: list[GenerationOutput] = []

    @staticmethod
    def _emit(
        output: GenerationOutput, segments: list[GenerationOutput], text: str
    ) -> GenerationOutput:
        logprobs = []
        for segment in segments:
            if isinstance(segment.logprobs, list):
                logprobs.extend(segment.logprobs)
            elif segment.logprobs is not None:
                logprobs.append(segment.logprobs)
        return replace(
            output,
            new_text=text,
            tokens=[token for segment in segments for token in segment.tokens],
            logprobs=logprobs or None,
        )

    def release(self) -> list[GenerationOutput]:
        """Drain the held suffix once, retaining its original channel."""
        if not self.pending:
            return []
        pending, self.pending = self.pending, []
        return [self._emit(pending[-1], pending, "".join(s.new_text for s in pending))]

    def feed(self, output: GenerationOutput) -> list[GenerationOutput]:
        if self.stopped:
            return (
                [
                    replace(
                        output,
                        new_text="",
                        tokens=[],
                        tool_calls=None,
                        logprobs=None,
                        finish_reason="stop",
                        matched_stop=self.matched_stop,
                    )
                ]
                if output.finished
                else []
            )

        emitted = []
        # Never join text across semantic boundaries or move a held suffix
        # past a tool payload. Only the current channel can have pending text.
        if self.pending and _lane(self.pending[0].channel) != _lane(output.channel):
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

        segments = self.pending + [output]
        self.pending = []
        # An empty terminal sentinel carries no channel of its own.
        if output.channel is None and not output.new_text:
            output = replace(output, channel=segments[0].channel)
        text = "".join(segment.new_text for segment in segments)
        matches = [(text.find(stop), stop) for stop in self.stops if stop in text]
        if matches:
            # At the same start, the shorter stop completes first.
            safe, self.matched_stop = min(
                matches, key=lambda match: (match[0], len(match[1]))
            )
            self.stopped = True
            output = replace(
                output,
                finish_reason="stop" if output.finished else output.finish_reason,
                matched_stop=self.matched_stop,
            )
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
        visible = []
        offset = 0
        for segment in segments:
            end = offset + len(segment.new_text)
            if end <= safe:
                visible.append(segment)
            elif not self.stopped:
                # A segment's metadata follows its last visible character.
                # Retain it with held text, or discard it if a stop cuts it.
                self.pending.append(
                    replace(
                        segment,
                        new_text=segment.new_text[max(0, safe - offset) :],
                        finished=False,
                        finish_reason=None,
                    )
                )
            offset = end
        emitted.append(self._emit(output, visible, text[:safe]))
        return emitted
