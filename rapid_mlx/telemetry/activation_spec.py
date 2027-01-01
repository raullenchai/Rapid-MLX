# SPDX-License-Identifier: Apache-2.0
"""Shared activation names, surfaces, and inference-success predicate.

Nothing here transmits or reads consent. Engine and desktop v2 emitters use
these definitions so the event registry and local marker names stay aligned.
"""

from __future__ import annotations

# Local milestones. Each marker may be claimed at most once per install id.
ACTIVATION_FIRST_INFERENCE = "first_inference"
ACTIVATION_MODEL_PULL = "model_pull"
ACTIVATION_AGENT_SETUP = "agent_setup"
ACTIVATION_FIRST_CHAT_REPLY = "first_chat_reply"
ACTIVATION_FIRST_VISION_REPLY = "first_vision_reply"
ACTIVATION_FIRST_DICTATION = "first_dictation"
ACTIVATION_FIRST_IMAGE = "first_image"
ACTIVATION_TOOL_CARD_SHOWN = "tool_card_shown"
ACTIVATION_TOOL_CARD_COPY_URL = "tool_card_copy_url"
ACTIVATION_TOOL_CARD_COPY_COMMAND = "tool_card_copy_command"
ACTIVATION_TOOL_CARD_LAUNCH = "tool_card_launch"
ACTIVATION_TOOL_CARD_DISMISSED = "tool_card_dismissed"

# Where the milestone happened. ``cli`` = the interactive REPL / a CLI
# subcommand; ``api`` = the HTTP server serving an external caller;
# ``desktop`` = the native Mac app.
SURFACE_CLI = "cli"
SURFACE_API = "api"
SURFACE_DESKTOP = "desktop"
ACTIVATION_KIND_SURFACE_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        (ACTIVATION_FIRST_INFERENCE, SURFACE_CLI),
        (ACTIVATION_FIRST_INFERENCE, SURFACE_API),
        (ACTIVATION_MODEL_PULL, SURFACE_CLI),
        (ACTIVATION_AGENT_SETUP, SURFACE_CLI),
        (ACTIVATION_FIRST_CHAT_REPLY, SURFACE_DESKTOP),
        (ACTIVATION_FIRST_VISION_REPLY, SURFACE_DESKTOP),
        (ACTIVATION_FIRST_DICTATION, SURFACE_DESKTOP),
        (ACTIVATION_FIRST_IMAGE, SURFACE_DESKTOP),
        (ACTIVATION_TOOL_CARD_SHOWN, SURFACE_DESKTOP),
        (ACTIVATION_TOOL_CARD_COPY_URL, SURFACE_DESKTOP),
        (ACTIVATION_TOOL_CARD_COPY_COMMAND, SURFACE_DESKTOP),
        (ACTIVATION_TOOL_CARD_LAUNCH, SURFACE_DESKTOP),
        (ACTIVATION_TOOL_CARD_DISMISSED, SURFACE_DESKTOP),
    }
)
ACTIVATION_KINDS: frozenset[str] = frozenset(
    kind for kind, _ in ACTIVATION_KIND_SURFACE_PAIRS
)


def is_successful_inference(status: int, completion_tokens: int) -> bool:
    """The single success predicate shared by call sites and tests.

    A request is a successful inference iff the HTTP status is 2xx AND the
    generation was non-empty. An error response or an empty completion is
    explicitly NOT engagement.
    """
    try:
        status_ok = 200 <= int(status) < 300
        nonempty = int(completion_tokens) > 0
    except (TypeError, ValueError):
        return False
    return status_ok and nonempty
