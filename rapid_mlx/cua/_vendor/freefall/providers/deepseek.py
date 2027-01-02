"""DeepSeek Chat Completions (OpenAI format), streamed.

`deepseek:deepseek-flash` always names the newest Flash model, which reads
images. `deepseek-v4-pro` is text only, so it cannot plan from the screen."""

from __future__ import annotations

from typing import Sequence

from ..commands import NORM1000
from .base import Frame, Message, ProviderError
from .openai_compatible import OpenAICompatibleProvider


class DeepSeekProvider(OpenAICompatibleProvider):
    vendor = "deepseek"

    def __init__(self, model: str, api_key: str | None, base_url: str):
        super().__init__(model, api_key, base_url)
        # Asked for pixels, deepseek-flash often misses vertically; on the
        # 0-1000 grid it lands on the target.
        self.coordinate_space = NORM1000

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no DeepSeek API key (set DEEPSEEK_API_KEY)")
        return super().headers()

    def payload(self, messages: list[Message], images: Sequence[Frame], max_tokens: int) -> dict:
        p = super().payload(messages, images, max_tokens)
        # Thinking is on by default at high effort. It would delay the first
        # command and can use up max_tokens before any command is written.
        p["thinking"] = {"type": "disabled"}
        return p


def create(model: str, config) -> DeepSeekProvider:
    return DeepSeekProvider(model, config.api_key("deepseek"), config.base_url("deepseek"))
