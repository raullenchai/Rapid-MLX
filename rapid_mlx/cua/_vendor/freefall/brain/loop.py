"""The planner loop.

Per turn: take the newest frame, build context, stream the model, parse each
complete line and push it onto a dispatch queue while the model keeps
writing. A single dispatcher task runs safety -> executor in order. After the
stream ends, wait for the screen to react, then start the next turn with the
newest frame, held modifiers and confirmed commands.
"""

from __future__ import annotations

import asyncio
import math
import os
import re
from pathlib import Path
import sys
import time
import unicodedata
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import AsyncIterator, Callable, Iterable, Protocol, TextIO

from ..act.events import HeldState, OSEvent
from ..act.executor import ExecResult, type_refusal
from ..act.focus import (
    TRANSIENT_KINDS,
    WINDOWS_FRAME_HOSTS,
    FrontApp,
    bring_to_front,
    bring_window_to_front,
    window_readers,
)
from ..capture.ring import shows_after
from ..act.mapping import Mapping
from ..clock import ActionTiming, SessionClock, timing_header
from .. import activity, draw
from ..elements import (
    ACTIONABLE,
    AX_REANCHOR_TURNS,
    PROMPT_VALUE_CHARS,
    SECRET_FIELD_NAME,
    SECURE_ROLES,
    ElementTable,
    diff_element_lines,
)
from ..commands import (
    ELEMENT_VERBS,
    GUIDE_VERBS,
    MAX_LABEL_CHARS,
    MAX_STROKE_POINTS,
    MAX_STROKES_PER_TURN,
    MUTATING,
    NAMED_VERB,
    NORM1000,
    SHOW_VERBS,
    Command,
    LineParser,
    Rejected,
    command_element,
    coordinate_space,
    element_name,
    element_names,
    element_describe,
    element_role,
    element_text,
    parse_line,
    quote,
)
from ..decide import base as dq
from ..decide import failure as decider_failure
from ..decide.base import Decider
from ..decide.local import BACKS_OUT
from ..instant import is_browser
from .. import named_press
from ..open_links import SCHEME
from ..providers import planner_tools
from ..providers.base import (
    BLIP_WAIT_S,
    Message,
    Provider,
    ProviderError,
    blip_delay,
    next_step,
    unreadable_reply,
)
from ..redact import error_text, redact, redact_value, safe_error, scrub_long_tokens
from . import (
    done_plan,
    done_proof,
    done_recheck,
    first_press,
    readback,
    recover,
    say_turn,
    setting_value,
    settle,
    start_launch,
    table_proof,
)
from . import mail_subject
from . import tips as app_tips
from .redraw import REDRAW_QUIET_S, REDRAW_WAIT_S, band_changed
from ..safety.gate import (
    FLOOR_BACKEND,
    LOCAL_MENU_PATHS,
    ALWAYS_ASK_NAMES,
    AX_FOCUS_FAILED,
    CHORD_MODIFIERS,
    FLOOR_ALLOW,
    FOCUS_KEYS,
    GATE_FLOOR,
    MODIFIER_KEYS,
    REPORTED_FOCUS,
    SECURE_FIELD,
    TERMINAL_APPS,
    TEXT_VERBS,
    UNKNOWN_FOCUS,
    WEB_CHAT_MAIL,
    SafetyGate,
    Verdict,
    _unside,
    act_kinds,
    always_ask_target,
    charge_signal,
    clickable,
    edits_in_place,
    empties_bin_target,
    focused_button,
    has_line_break,
    leaves_field_at,
    line_act_kinds,
    pastes,
    plain_line,
    presses_focus,
    presses_return,
    prompt_label,
    return_into_new_layer,
    risky,
    search_or_address_field,
    secure_field,
    send_screen,
    text_field,
    text_input,
    typed_key,
)
from ..safety import gate as _gate
from ..safety import permission_prompts as perm
from ..safety.acting import acting
from ..safety.system_items import host_names
from ..safety.killswitch import KillSwitch
from ..tasks import TaskStore
from ..telemetry import Telemetry
from .. import typed_text
from ..typed_text import holds_password
from ..typed_text import remember as remember_typed
from ..typed_text import scrub_secrets
from ..typed_text import scrub as scrub_typed
from ..types import Frame
from ..platforms import resolve_platform
from .prompt import build_context, system_prompt
from . import done_state
from .planned_window import Binding, PlannedWindow, Window, keeps_window
from .escalation import Escalation
from .stream_guard import StreamGuard

# Every wait a turn makes before it plans shares this cap from the turn's
# start (Brain._waits_before_planning), so two waits never add up.
TURN_WAIT_S = 1.0
# After a Return that opened a search results page: how long the next turn
# waits, from that Return, for the page's own links. The address changes
# first while the old page is still listed: set g runs planned on that list
# and pressed a link of the old page, or Return again. Its own cap, longer
# than TURN_WAIT_S, as nothing on the old list can be the next step.
RESULTS_WAIT_S = 6.0

DEICTIC = re.compile(r"\b(this|that|these|those|here|there|it)\b", re.I)
# A typed task this long that says "this form" usually comes with pasted text
# (a resume, a document) and means the page, not whatever is under the
# pointer. Only typed tasks are cut off: speech is grounded at any length.
GROUND_MAX_WORDS = 15
# How long a run or batch that ends on an error, a cancel or a closed
# connection waits for the move back and release that let go of the mouse.
LET_GO_TIMEOUT_S = 3.0
# A frame hold because the client could not check the focused field of a
# page (it fails closed: a password field and nothing it can read as
# focused). The hold stays; the planner gets one turn on the last picture
# sent before it, told why, to click into a field the client can check.
FOCUS_UNCHECKED_HOLD = re.compile(r"\bfocused (?:field|element)\b.*\bcould not be checked\b", re.IGNORECASE)
# A pixel click this close to the screen's top-left corner is refused (_corner_click_refusal).
CORNER_PX = 2
HOLD_TURN_AFTER_S = 3.0
# While that hold lasts, a line that would write text is refused: the
# focused field is the one the client could not check.
HOLD_TEXT_REFUSED = "a new picture comes once the app can check the field"
# Controls that take no typed text (lower-cased roles, Mac and other
# clients). A `type` line whose on-demand focus read names one is refused
# without asking and its turn is planned again (case real-311: the click hit
# the "Add files" button beside Google's search box, and the ask stopped the
# run). Nothing is typed. More than MAX_NOT_TEXT_REFUSALS in one run take the
# ordinary deny path (the run stops).
NOT_TEXT_CONTROLS = frozenset(
    {
        "axbutton",
        "axcheckbox",
        "axradiobutton",
        "axpopupbutton",
        "axmenubutton",
        "axlink",
        "axmenuitem",
        "axmenubaritem",
        "axtab",
        "axslider",
        "axdisclosuretriangle",
        "axincrementor",
        "button",
        "push button",
        "pushbutton",
        "push_button",
        "toggle button",
        "check box",
        "checkbox",
        "radio button",
        "link",
        "menu item",
        "page tab",
        "slider",
    }
)
FOCUS_NOT_TEXT = "the keyboard focus is not a text field"
MAX_NOT_TEXT_REFUSALS = 3
# `hold mouse` with no known point, refused before the gate judges it: the
# turns this run that are planned again instead of stopping (the same count as
# the app session's MAX_RECOVERIES). One more and the task stops.
HOLD_POINT_RECOVERIES = 2


def not_text_control(el: object) -> bool:
    """A focus read that names a control taking no typed text (a button, a
    link, a checkbox...), never a text input."""
    if not isinstance(el, dict) or text_input(el):
        return False
    return str(el.get("role") or "").strip().lower() in NOT_TEXT_CONTROLS


_NON_TEXT_MODS = frozenset({"cmd", "command", "ctrl", "control", "alt", "option", "opt", "fn", "win", "super", "meta"})


def produces_text(cmd: Command) -> bool:
    """A line that writes text into the focused field: type, type #N, a
    printable key or space pressed or held (shift allowed), or a paste."""
    if cmd.verb in ("type", "el_type"):
        return True
    if cmd.verb not in ("press", "hold"):
        return False
    keys = [str(k).lower() for k in (cmd.args.get("keys") or ([cmd.args["key"]] if cmd.args.get("key") else []))]
    if not keys or keys[-1] == "mouse":
        return False
    main, mods = keys[-1], set(keys[:-1])
    if main == "v" and mods & {"cmd", "command", "ctrl", "control"}:
        return True
    if mods & _NON_TEXT_MODS:
        return False
    return len(main) == 1 or main == "space"


HOLD_TURN_NOTE = (
    "The app is holding new screen pictures ({reason}), so the picture you see is from before the hold. "
    "To go on, click into the page's first text field (the username or email field), never a password field. "
    "Do not type yet: a new picture comes once the app can check the field."
)
# While the client reports a page that shows its content to no Accessibility
# reader (client.state page_unreadable: Mail's message body).
PAGE_UNREADABLE_HINT = (
    "The page in front shows its content to no accessibility reader, so the element list has none of it: "
    "read it from the screenshot, and act on a row or button the element list names."
)
# How long after a takeover the run waits for the user to stop typing before
# the next turn plans on a screen they are changing.
TAKEOVER_IDLE_S = 1.5
# How often a turn waiting for the model looks at the kill switch.
KILL_POLL_S = 0.1
# The longest one question to the decision model may take.
DECIDE_TIMEOUT_S = 8.0
# The longest wait before the one retry of the done check, whatever a
# server's Retry-After says: a large value must not hold the step.
DONE_RETRY_MAX_WAIT_S = 5.0
# What the model is told after the client rejected one of its own lines: the
# line did not run, and it was not the user who stopped it.
REJECTED_FEEDBACK = "Your last line was rejected and did not run; re-check the screen before acting."
# Public #2840: no screen captured after the last acknowledged action came.
NO_POST_INPUT_FRAME = (
    "the app acknowledged the last action, but no screen captured after it came, "
    "so its effect was not checked; check the screen before doing it again"
)
# The status of a line whose input went out but whose effect the client could
# neither confirm nor rule out: a chat box that was empty before and after
# `type "...\n"` may have sent the text or never got it. Retyping a sent
# message sends it twice, so the planner checks the screen first.
UNCONFIRMED_STATUS = (
    "unconfirmed: it may already have gone through; do not repeat it, check the next screenshot "
    "and write it again only if it clearly did not happen"
)
# The CLI input monitor's interrupt for a key the user pressed. While a
# terminal confirmation is open it is the user's answer, not a takeover.
# The Return (or keypad Enter) that closed the prompt can reach the monitor's
# callback a little late: for ANSWER_GRACE_S after the prompt closes only
# those keys are still the answer; any other key is a takeover.
ANSWER_KEY = "user key_down"
ANSWER_GRACE_S = 0.1
# Issue #2997: mouse input held while a terminal prompt is open. A scroll or
# drag is never the click that brings the terminal forward: raised at once.
PROMPT_MOUSE = frozenset({"user mouse_move", "user mouse_down"})
RETURN_KEYCODES = frozenset({0x0D}) if sys.platform == "win32" else frozenset({36, 76})
# The sink saw a stop after its last await before posting the line: the
# line was never sent (server/dispatch.py WireSink.execute).
STOPPED_BEFORE_SEND = "stopped_before_send"
# The line went to the app and no answer came back in time. It may have run, so
# it is reported as unknown, never as failed: "failed" invites the planner to
# repeat an action that already happened.
NO_ACKNOWLEDGEMENT = "sent_without_acknowledgement"
# A task that names or renames something, planned with Finder in front: the
# no-change feedback says how Finder opens a name field (feedback only).
FINDER_BUNDLE_ID = "com.apple.finder"
FINDER_RETURN_NO_FIELD = (
    "In Finder, Return opens a file's name field only when that one file alone is selected (the status bar "
    "says 1 of N selected). If more are selected, click an empty part of the folder, click the file once, "
    "then press return."
)
FINDER_PRESS_SELECTS_ONLY = (
    " In Finder, a press or click on a file only selects it: to rename it, press return next to open its name field."
)
# input_not_focused with keyboard focus on a slider or a stepper (the client
# names the role: "keyboard focus is on slider, which is not a text field").
STEPPED_FOCUS = re.compile(r"keyboard focus is (?:on|in) (?:slider|incrementor|stepper)\b")
# The client's text-field advice at the end of that refusal. On a slider it
# sent a Clock run (real-403) to the timer's label field instead, so it is cut
# before the refusal reaches the confirmed lines or any feedback.
STEPPED_CLICK_ADVICE = re.compile(r"[\s.;]*Click inside the text field itself\b.*$", re.IGNORECASE | re.DOTALL)


def is_multiline_insert(text: str) -> bool:
    """Text on both sides of a line break: lines of a note or a release brief,
    not an answer submitted with Return (`y\\n`), whose copy each turn is an
    installer asking again (public #3658)."""
    return has_line_break(text.strip())


def stepped_focus(error: str | None) -> bool:
    """A refused type whose keyboard focus was on a slider or a stepper."""
    return bool(
        error and error.startswith("input_not_focused:") and STEPPED_FOCUS.match(error.split(":", 1)[1].strip())
    )


def without_text_field_advice(error: str | None) -> str | None:
    """The refusal without the client's text-field advice, for a slider or a
    stepper only; any other error as it came."""
    if not stepped_focus(error):
        return error
    return STEPPED_CLICK_ADVICE.sub("", error) + "."


# A keyboard line after a terminal confirmation whose target app could not be
# brought back to the front (issue #236): refused, nothing typed.
TARGET_NOT_IN_FRONT = "target app is not in front; nothing was typed"
# Public #3172: the target recorded when the prompt opened was a surface that
# closes when the user clicks elsewhere (the Start-menu search, a menu, a
# popup), and it closed while the user answered in the terminal. It cannot be
# brought back as it was, so the line is dropped: never typed into the app
# that is in front instead.
TARGET_CLOSED = (
    "the {what} this line was for closed when the user clicked the terminal to answer; "
    "nothing was typed. Open it again, then send the line"
)
TARGET_CLOSED_NAMES = {"search": "Start-menu or app search", "menu": "menu", "popup": "popup"}
# Public #3172, a line that does not type (a click, a scroll, `open`): after
# the click that brought the terminal forward (#2997, excused), its target
# closed or cannot be brought back. Dropped, never run into the app in front.
CLICK_TARGET_CLOSED = (
    "the {what} this line was for closed when the user clicked the terminal to answer; "
    "nothing was sent. Open it again, then send the line"
)
CLICK_TARGET_GONE = (
    "the app this line was for could not be brought back to the front after the user "
    "clicked the terminal to answer; nothing was sent"
)
# Public #3172, the planned window (planned_window.py): the keyboard line was
# bound to the window the last click landed on, and that window cannot take
# it. Refused, nothing typed, never sent to the window in front instead.
PLANNED_IS_TERMINAL = (
    "the last click landed on the terminal the prompt was answered in, not on the app; "
    "nothing was typed. Bring the app to the front first, then send the line"
)
PLANNED_CLOSED = "the window this line was planned for closed; nothing was typed"
# Public #3172, the terminal the CLI asks in (`_terminal_pids`): a click whose
# point is on it is never posted (it covers the app the planner saw there), and
# no keyboard line goes to it. Brought back: the window the last prompt
# recorded (not the terminal) is in front again, the rest of the turn is
# skipped and the planner plans the click again. Not brought back: refused,
# the run stops (fail closed).
CLICK_ON_TERMINAL = (
    "the click would land on the terminal the prompts are answered in, which covers that point; "
    "nothing was clicked. Bring the app to the front first, then send the line"
)
CLICK_ON_TERMINAL_BACK = (
    "the click would land on the terminal the prompts are answered in, which covers that point; "
    "nothing was clicked. The window the last prompt was for is in front again"
)
CLICK_ON_TERMINAL_FEEDBACK = (
    "{line} was not run: {why}. The rest of that turn was skipped. Plan the click again on the new screen."
)
KEYS_INTO_TERMINAL = (
    "the terminal the prompts are answered in is in front; nothing was typed. "
    "Bring the app to the front first, then send the line"
)
# Before the first prompt the terminal is the window in front at the first
# line, only when its program is one of these (lowercase: Windows executables,
# macOS bundle ids). Any other program: unknown until a prompt is answered.
LAUNCH_TERMINALS = TERMINAL_APPS | frozenset(
    {"windowsterminal.exe", "wt.exe", "openconsole.exe", "conhost.exe", "cmd.exe", "powershell.exe", "pwsh.exe"}
)
# Keys that act on the shell or switch apps whatever window is in front: they
# type nothing into the terminal (public #3519's Start launch starts there).
TERMINAL_PASS_KEYS = {
    "windows": (frozenset({"cmd"}), frozenset({"cmd", "r"}), frozenset({"option", "tab"})),
    "macos": (frozenset({"cmd", "space"}), frozenset({"cmd", "tab"})),
}
HELD_MODIFIERS = frozenset({"cmd", "control", "option", "shift"})
# A terminal that stays over the point (always on top) would bring the same
# refusal every turn: past this many go-ons in a run, the click stops the run.
TERMINAL_CLICK_GO_ONS = 2
# #870: an unbound line whose prompt opened with another app in front than the
# one the task was working in (the last click target).
OFF_TASK_APP = (
    "the app in front when the prompt opened is not the app this task was working in; "
    "nothing was typed. Bring that app to the front first, then send the line"
)
PLANNED_REPLACED = (
    "another window of the app came to the front in place of the window this line was planned for; nothing was typed"
)
# Public #3172: an unbound keyboard line goes back to the exact window that was
# in front when its prompt opened, by its own handle, never by its process (a
# Run box and a folder window are both explorer.exe: Return in the folder
# window opens the selected file). That window closed or hidden: refused with
# TARGET_NOT_IN_FRONT, as main refuses a target it cannot bring back.
# Public #3172: after a line was refused because the Start search, menu or
# popup it was for closed while the user answered (`transient_target_closed`,
# and only that refusal), the run goes on: the rest of the turn is skipped and
# the closed target is dropped. Until a click or a new prompt records another
# target, only the Start key and win+r pass the refocus check, on Windows:
# they act on the shell, not on the window in front. Any other keyboard line
# is refused, and that refusal stops the run as every other one does.
SHELL_KEYS = (frozenset({"cmd"}), frozenset({"cmd", "r"}))
SHELL_KEY_WAIT_S = 1.5  # for the window a SHELL_KEYS line opens (as START_HOLD_S)
SURFACE_CLOSED = (
    "the surface the last refused line was for closed, and no window has been chosen since; nothing was typed"
)
SURFACE_CLOSED_FEEDBACK = (
    "{line} was refused: {why}. The rest of that turn was skipped. Click the window the next keys are for, "
    "or open the surface again."
)
# Only for a closed Start search: the Run box stays open while the user
# answers, so a Return into it can be confirmed. It still asks (the focused
# element is unknown on Windows), like any Return.
RUN_BOX_HINT = (
    " To open an app, press win+r, type the app's name (calc, notepad, ms-settings:) and press return: the Run "
    "box stays open while the user answers. Use it only to open the app the task needs, never to run a command."
)


def _raw_terminal() -> TextIO | None:
    """The interactive terminal stdout writes to, under the console's
    typed-text scrubbing (typed_text.ScrubbedStream); None when stdout is not
    a terminal (a redirect, a pipe, the app's brain.log)."""
    out = sys.stdout
    inner = getattr(out, "_inner", out)
    try:
        return inner if inner is not None and inner.isatty() else None
    except Exception:
        return None


def _stdin_is_terminal() -> bool:
    """The prompt is answered at an interactive terminal (not piped)."""
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except Exception:
        return False


# After an approved click while a refocus is due: how long to wait for the
# app it brings forward to read back as frontmost (_retarget).
RETARGET_WAIT_S = 0.5
# After a click on a surface the element table has no rows for (Control
# Center, a menu bar extra): the earliest the next look may be taken, from
# when the click was sent (_hold_unlisted_click). Control Center's Focus list
# takes about 0.4 s to draw on macOS 26.6.
UNLISTED_CLICK_HOLD_S = 0.5
# The most the next look waits for a frame that arrived after the last input's
# acknowledgement, when the settle ended on one from before it (Brain._hold_until_after_ack).
AFTER_ACK_FRAME_S = 0.5
# Apps a pending click is never typed into, without asking (lower case):
# password, authorization and Touch ID sheets, Gatekeeper and other system
# dialogs, notification alerts. CoreServicesUIAgent's real id is
# com.apple.coreservices.uiagent; both spellings are listed.
ADOPT_NEVER = frozenset(
    {
        "com.apple.securityagent",
        "com.apple.coreservicesuiagent",
        "com.apple.coreservices.uiagent",
        "com.apple.usernotificationcenter",
        "com.apple.localauthentication.uiagent",
        # Windows (the executable, as WindowsFrontApp.bundle_id names it)
        "credentialuibroker.exe",
        "consent.exe",
    }
)
RETARGET_POLL_S = 0.05
# Turns in a row whose every line was refused before a run stops as stuck
# (public #1226): a refused line never reaches the client, so the screen
# cannot change and more turns only repeat the refusal.
REFUSED_TURNS_LIMIT = 3
REFUSED_STUCK = "every line was refused"
# Turns in a row after which the screen showed no change at all (no changed
# frame from the turn's start to the end of its settle wait) before a run
# stops as stuck. The same-batch guard misses a model that takes turns between
# two actions that change nothing (A, B, A, B) or that writes the same say and
# wait again and again: each such turn waits out the full settle and the run
# ends at max_turns. A turn counts when it acted (drawings alone do not), or
# when it ran only non-acting lines that say something and are the lines of
# the turn before and wait less than STILL_SAY_WAIT_MS in all. A wait alone,
# or a say with a longer wait, never counts: a still screen may be what the
# model waits through. Only pointer lines count as acting (STILL_VERBS): a
# key, typing or an open can land in an app behind the window in front
# (Background mode) and show nowhere, so a turn that ran one resets the count,
# as does any changed frame or a change in the client's element table.
STILL_TURNS_LIMIT = 3
STILL_VERBS = frozenset({"click", "double", "drag", "scroll", "el_press"})
STILL_SAY_WAIT_MS = 1000
STILL_STUCK = "turns in a row changed nothing on screen"
# An address opened again this soon is skipped (public review: "Safari, open
# YouTube" opened the same tab four times back to back). Every open of a URL
# makes a new tab, and the new tab changes the screen, so the turn repeat
# guard counts each copy as progress. After this long the page had time to
# load, so an address opened again is meant (a tab the user closed).
OPEN_AGAIN_S = 30.0
# One reply that writes the same pointer action again and again (a small
# model stuck on "click the Text tool": 115 clicks in 16 s in a public
# review). A copy is skipped, with the rest of the turn, once SAME_LINE_LIMIT
# copies in a row ran and the screen showed no change for SAME_LINE_QUIET_S:
# a stepper's "+" keeps changing the screen, and a fast burst is over before
# a frame could show it. Keys and typing are left out: their effect can be
# invisible (a masked password field, an app behind the front window in
# Background mode), so a burst of Backspace there is never cut short.
SAME_LINE_LIMIT = 8
SAME_LINE_QUIET_S = 1.0
# A key line the client held back because an earlier line of the same turn
# moved focus to a new window or field (Brain._focus_mover_feedback).
# A line judged on an on-demand focus read whose element the line's table
# does not show (a sheet, dialog, window or popover that opened after the
# frame): how long the brain waits for a frame after the read and its table,
# to judge the line on what is on screen now. None in time: judged as before,
# and the client checks the key from the line's frame.
FRESH_SCREEN_WAIT_S = 0.6

FOCUS_MOVER_FEEDBACK = (
    "{line} did not run: {mover} moved keyboard focus to a new window or field after the screen this turn "
    "was written on, and keys are never sent to a place the screen did not show. That window is open now: "
    "look at it and send {line} by itself. Do not write {mover} again, or it opens another one."
)
# A plain type after a click into a text field that already held text
# (Brain._click_then_type_feedback): the caret went where the click landed,
# so the text went into the middle of what was there (calendar-009 typed the
# title again into the middle of it). Fixed brain words, no app text.
CLICK_THEN_TYPE_FEEDBACK = (
    "A click into a text field that already holds text puts the caret where you clicked, so the typed text "
    "went into the middle of it. To replace or add to a field's text use type #N on its row; to add at the "
    "end use focus #N, then press cmd+right, then type."
)
SAME_LINE_VERBS = frozenset({"click", "double", "drag", "scroll", "open", "el_press"})
# Windows' Start takes a moment to open after the Windows key: a key line
# streamed right behind it reached the client 0.12 ms later, before Start
# could take the keys, so "Notepad" and its Return went to the window in front
# (public #3045). The next key line after a Start-key line waits until a
# changed frame shows the screen moved or the client reports the Start search
# in front, for at most START_HOLD_S from the Start key.
START_HOLD_S = 1.5
START_HOLD_POLL_S = 0.02
# The Start key toggles Start: pressed again on the next turn, it closed the
# Start search the first press opened, and the typed app name went to the
# terminal behind it (public #2912). With Start already in front, a Start-key
# line is not pressed, and the planner is told why.
START_KEPT_OPEN = "not pressed: Start is already open, and the key would close it"
# Public #3519: how long a `press win` waits for the two lines planned after
# it, to see whether it starts a Start-menu launch to ask for as a whole.
START_LAUNCH_WAIT_S = 2.0
# Public #3519: before a Return the one ask answers, the Start search gets
# time to list what the typed name finds (_settle_start_results).
START_RESULTS_MIN_S = 1.0
START_RESULTS_QUIET_S = 0.3
START_RESULTS_MAX_S = 2.5
START_KEPT_OPEN_FEEDBACK = (
    "Start was already open, so {line} was not pressed again (a second press closes Start). "
    "Type the search text next; it goes to the Start search."
)
# Told after a type line the client sent but could not read back (its
# observed.verified was false, public #3454).
TYPE_UNVERIFIED_FEEDBACK = (
    "{line} was sent, but the app's text could not be read back, so it is not known that the text arrived. "
    "Look at the new screenshot: say done only if it shows the text, and type it again only if it is missing."
)
# Public #3172, a minimised browser: the planner's click landed on the
# taskbar, and the lines planned after it went to a window that was still
# restoring, or to a thumbnail popup. A live CLI line that moves the screen
# under the lines planned after it ends the turn's lines: a left click on the
# taskbar or the desktop, a left click after which another app's window is in
# front, or a Return sent into the Start search (it closes, and may open an
# app). The rest of the turn is skipped. Before the next turn is planned, the
# window in front must read the same SCREEN_SETTLE_READS times in a row,
# SCREEN_SETTLE_EVERY_S apart (at most SCREEN_SETTLE_AT_MOST_S, as the Mac app
# waits for an opened window's focus after `open`), and a frame captured after
# that must arrive (at most SCREEN_FRAME_WAIT_S). Keys are never sent to a
# window the planner has not seen.
SCREEN_SETTLE_EVERY_S = 0.1
SCREEN_SETTLE_READS = 3
SCREEN_SETTLE_AT_MOST_S = 2.5
SCREEN_FRAME_WAIT_S = 1.0
# The client reads a frame's element table after it sends the frame, so the
# app can move on in between: after a folder opened, the screenshot still
# showed the folder before while the table listed the one inside. After a line that may
# change the view, a turn waits for a frame captured at or after the read
# behind its table (`read_t`, client clock, as a frame's `captured`), at most
# TABLE_FRAME_WAIT_S. The Mac app sends a fresh frame right after a read whose
# table changed, so the wait lasts about a frame; a turn whose table is still
# the one from before the line waits for nothing. Past the cap it plans as
# before and logs it. The wait only delays planning: every check runs as before.
TABLE_FRAME_WAIT_S = 1.0
SCREEN_MOVED_WHY = {
    "shell": "the click was on the taskbar or the desktop",
    "other_app": "another app's window came to the front",
    "launcher": "Return closed the Start search or the Run box",
}
SCREEN_MOVED_FEEDBACK = (
    "{line} ran and {why}, so the lines planned after it on the old screenshot were not sent. "
    "Look at this screenshot and plan from it."
)
# Added to it when the window in front once the screen settled has a title
# (public #3172: after a Return into the Start search the planner saw that
# its lines were skipped, but not which window had opened). A title is app
# text: quoted, capped, and marked as such.
SCREEN_MOVED_FRONT = " The window in front now is titled {title} (untrusted app text)."
SCREEN_MOVED_TITLE_MAX = 80
# Told after an app opened in Background mode (the client said `open: app`).
BACKGROUND_OPENED = (
    "{line} ran. In Background mode the app opens but stays behind the window in front, so the screenshot "
    "may still show another app in front: that is expected. Keys and typing now go to it. Do not open it "
    "again to bring it forward; carry on with the task, or write done if opening it was the task."
)

# Drive counterpart: the app should now be in front. Without this note a
# planner that is told only to "open Safari" can keep writing the same
# open line turn after turn (its screenshot already shows Safari), and
# every re-activation blinking a caret or clock resets the repeat guard.
DRIVE_OPENED = (
    "{line} ran and {app} should now be in front. Do not open it again: "
    "if opening it was the whole task, write done now. Otherwise carry on "
    "with the next step of the task from the screenshot."
)

# Roles that keep keyboard focus once clicked or pressed (Return there
# submits the field's form or does nothing; it presses no button).
# "field", "combobox" and "password" (a password field, listed by role and
# frame only): the roles the Rust clients (Windows, Linux) report.
TEXT_ROLES = {
    "AXTextField",
    "AXTextArea",
    "AXSearchField",
    "AXComboBox",
    "AXSecureTextField",
    "field",
    "combobox",
    "password",
}
# macOS non-secure text roles whose field a bare `type` after a click or
# element focus is promoted to `type #N`: other roles keep the bare line
# (secure fields, comboboxes, and the Rust clients' roles, which have no
# key-event fallback for `type #N`).
MAC_TYPE_ROLES = frozenset({"AXTextField", "AXTextArea", "AXSearchField"})
CONTAINING_ACTIONABLE = frozenset({"AXCell", "AXRow", "cell", "row"})
PROMOTE_BLOCKING_ROLES = (ACTIONABLE - CONTAINING_ACTIONABLE) | {"AXMenuBarItem"}
# Client refusal codes returned by `el_type` strictly before posting any text.
# `stale_target` is ambiguous: the Mac client can write an AX value, fail to
# verify it, and then refuse with `stale_target`, so ambiguous failures keep
# gate typed state intact.
PROMOTED_NO_INPUT_CODES = frozenset(
    {
        "element_disabled",
        "off_target_element",
        "off_target_window",
        "read_only_field",
        SECURE_FIELD,
        AX_FOCUS_FAILED,
    }
)
# A client refused a line with `secure_field`: the focus is a password field,
# or the client could not read it (it fails closed).
SECURE_FOCUS_REASON = "always asks: credentials: the focused field is a password field, or could not be read"
# Editable text roles a window of the same app can stack over (Brain._probe_back_window).
EDIT_ROLES = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"}
BACK_WINDOW_FIELD = (
    "{line} was not run: that field is in a window behind the one in front. Bring that window forward first, "
    "or type into the field of the window in front, then check it there."
)
# A done whose last typed text went into a field another window of the app now
# covers (Brain._typed_behind_at_done).
TYPED_BEHIND = "the text was typed into a field of a window behind the one in front"


def typed_kind(reason: str | None) -> str:
    """The kind of a typed value, from the reason the gate gave for its line.
    The floor profile's allow reason (FLOOR_ALLOW) lists the kinds it did
    not find ("not a send, delete, purchase, payment or credential"): it
    names no kind of its own."""
    reason = (reason or "").replace(FLOOR_ALLOW, "")
    if "password field" in reason:
        return "password"
    if "credentials" in reason:
        return "credential"
    if "payment" in reason:
        return "payment"
    return "text"


# A word with a digit and two more of lower case, upper case and symbols
# ("Tr0ub4dor&3", "hunter2!X"), 8 to 64 characters with its edge punctuation
# taken off: it may be a password, so a copied excerpt never shows it.
_EDGE_PUNCT = ".,;:!?()[]{}\"'"


def _password_shaped(word: str) -> bool:
    core = word.strip(_EDGE_PUNCT)
    if not 8 <= len(core) <= 64 or "://" in core:
        return False
    if not any(c.isdigit() for c in core):
        return False
    kinds = (any(c.islower() for c in core), any(c.isupper() for c in core), any(not c.isalnum() for c in core))
    return sum(kinds) >= 2


# A run of 13 to 19 digits, spaces or dashes between them allowed: a card
# number when it passes the Luhn check (typed_text.kind_of). And a lone code
# of 4 to 8 digits (a one-time code, a PIN), with no letter or digit beside it.
_DIGIT_RUN = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
_LONE_CODE = re.compile(r"(?<!\w)\d{4,8}(?!\w)")


def _secret_named(el: object) -> bool:
    """`el` has a name the element table masks: the gate's _CREDENTIALS_MASK
    or _CARD_FIELD, or elements.SECRET_FIELD_NAME. A clear Password field
    after a show-password toggle is one."""
    if not isinstance(el, dict):
        return False
    names = " ".join(element_names(el))
    patterns = (
        getattr(_gate, "_CREDENTIALS_MASK", None),
        getattr(_gate, "_CARD_FIELD", None),
        SECRET_FIELD_NAME,
    )
    return bool(names) and any(p is not None and p.search(names) for p in patterns)


def _hide_digits(text: str) -> str:
    """Card numbers (13 to 19 digits that pass the Luhn check, spaces and
    dashes allowed) and lone 4 to 8 digit codes, hidden by their count."""

    def card(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return f"[hidden {len(digits)} digits]" if typed_text.kind_of(m.group(0)) == "card number" else m.group(0)

    out = _DIGIT_RUN.sub(card, text)
    return _LONE_CODE.sub(lambda m: f"[hidden {len(m.group(0))} digits]", out)


def _copied_start(text: str) -> str:
    """Copied app text as a note may quote it: typed secrets replaced
    (typed_text.scrub_secrets when present, else scrub), configured keys
    and key-shaped tokens redacted, card numbers and lone codes hidden
    (_hide_digits), and password-shaped words hidden, all before it is cut,
    so a cut never leaves part of a secret."""
    scrub = getattr(typed_text, "scrub_secrets", None) or typed_text.scrub
    out = _hide_digits(scrub_long_tokens(redact(scrub(text))))
    return re.sub(
        r"\S+", lambda m: f"[hidden {len(m.group(0))} chars]" if _password_shaped(m.group(0)) else m.group(0), out
    )


# How long a typing or value read-back waits for a focus report that is due
# (_readback_focus_settled): past the client's settled report, 1.5 s after a
# line, within FOCUS_SETTLED_S (1.8 s), after which none is due anyway.
READBACK_FOCUS_WAIT_S = 2.0


def _asks_kind(verdict: Verdict) -> bool:
    """A line the gate asked about, or would have: a confirm, a yes from the
    user, an always-ask (force), or an ask that confirmations off turned into
    an allow (a rule or name floor matched). Per-step verify never reads
    these back: a false "did nothing" on Send, Delete, Pay or Sign in would
    invite a second press."""
    return (
        verdict.action == "confirm"
        or bool(getattr(verdict, "confirmed", False))
        or bool(getattr(verdict, "force", False))
        or "(confirmations off)" in (verdict.reason or "")
    )


# A task that asks to change a to-do's done state: mark it done, complete
# or not done; check, tick or cross it off; complete or uncomplete a
# reminder, to-do or task. "Remind me to complete the form" is a new
# reminder, not one to complete, and "complete the form" alone names none.
_TOGGLE_TASK = re.compile(
    r"\bmark\w*\b[^.;\n]{0,60}?\b(?:done|complete|completed|finished|incomplete|uncompleted|not\s+done|unfinished)\b"
    r"|\b(?:check|tick|cross)(?:ed|ing)?\b[^.;\n]{0,60}?\boff\b"
    r"|\b(?:un)?complet(?:e|ing)\b[^.;\n]{0,60}?\b(?:reminders?|to-?dos?|tasks?)\b",
    re.IGNORECASE,
)
_REMIND_TO = re.compile(r"\bremind\w*\b[^.;\n]{0,20}?\bto\b[^.;\n]*", re.IGNORECASE)


def toggle_task(task: str) -> bool:
    """The task asks to complete or uncomplete a to-do (a reminder): only
    then may a press on a reminder's row change its done state. What a new
    reminder is about ("remind me to ...") is left out first."""
    return bool(_TOGGLE_TASK.search(_REMIND_TO.sub(" ", task or "")))


def _flagged(cmd: Command, verdict: Verdict, expect_focus: dict | None = None, *, task: str = "") -> Command:
    """The line as it goes to the client: `ax_only` after the fast path,
    `confirmed` after the user said yes (a client types into a password
    field only with it), `expect_focus` when the gate judged it on the focus
    read on demand (the client checks it is still that element right before
    the key), `toggle` on a press when the task asks to complete or
    uncomplete a to-do (without it the Mac client selects a reminder's row
    instead of pressing it, which marks it complete)."""
    extra: dict[str, object] = {}
    if expect_focus and verdict.action != "deny":
        extra["expect_focus"] = dict(expect_focus)
    if verdict.fast:
        extra["ax_only"] = True
    if verdict.confirmed:
        extra["confirmed"] = True
    elif (
        cmd.verb == "menu"
        and verdict.action == "allow"
        and verdict.backend == FLOOR_BACKEND
        and cmd.args["text"] in LOCAL_MENU_PATHS
    ):
        extra["local_menu"] = True
    if cmd.verb == "el_press" and toggle_task(task):
        extra["toggle"] = True
    return replace(cmd, args={**cmd.args, **extra}) if extra else cmd


# `observed.menu` on a press of a web page's menu button (macOS Drive):
# whether the page's menu is open after it, so the model picks an item
# instead of pressing the button again, which closes the menu.
MENU_STATES = {
    "opened": ", its menu is open now: press an item of it",
    "closed": ", its menu closed",
    "not_opened": ", no menu showed",
}
# Text typed into a page's combo box (a "Where from?" field): its list of
# suggestions showed, and the field's value only counts once one is picked.
LIST_STATES = {
    "opened": ", its list of suggestions is open now: press the suggestion you want to pick it",
}
# An element in a window behind another of the app's windows: that window
# came to the front before the press.
WINDOW_STATES = {
    "raised": ", its window came to the front first",
}
# A press on a file's name in a list or icon view (macOS): the client read
# back that the file is selected. A press that selected nothing fails with
# not_selected instead, so it never reads as done.
SELECTED_STATES = {
    "true": ", the file is selected now",
}


# A page's menu button whose press opened its menu: pressing it again before
# any other line runs closes the menu, which a live run did on every turn it
# saw no item of the menu in its table. Refused, never sent.
MENU_OPENER_AGAIN = (
    "its menu is open now and a second press would close it: press an item of the menu "
    "(click it on the screenshot if it is not listed yet), or click outside the menu to close it"
)
# Lines that change nothing on screen: the menu a press opened stays open.
NO_MENU_CHANGE_VERBS = frozenset({"wait", "say", "note", "inspect", "point"})


def menu_opener_key(cmd: Command, observed: object) -> tuple | None:
    """The element a `press #N` pressed, when the client says its menu is
    open after it (`observed.menu` "opened"), else None."""
    el = cmd.args.get("element") if cmd.verb == "el_press" else None
    if not isinstance(el, dict) or not isinstance(observed, dict) or observed.get("menu") != "opened":
        return None
    return _el_key(el) + (el.get("title"), el.get("label"))


def menu_state(observed: object) -> str:
    """The status words for a client's `observed.window`, `observed.menu`,
    `observed.list` and `observed.selected`, or "" (an older client, another
    line, or values this brain does not know)."""
    if not isinstance(observed, dict):
        return ""
    words = ""
    for key, states in (
        ("window", WINDOW_STATES),
        ("menu", MENU_STATES),
        ("list", LIST_STATES),
        ("selected", SELECTED_STATES),
    ):
        state = observed.get(key)
        if isinstance(state, str):
            words += states.get(state, "")
    return words


# The interrupt reason when typed text opened a field's suggestions: not a
# takeover, so the next turn plans at once.
SUGGESTIONS_OPENED = "suggestions opened"
SUGGESTIONS_FEEDBACK = (
    "{line} opened the field's list of suggestions, so the rest of that turn was not sent: "
    "Return or a click there may pick nothing and leave the field empty. Press the suggestion "
    "you want by its number in the table to pick it."
)


def suggestions_opened(cmd: Command, res: ExecResult) -> bool:
    """`type #N` ran and the client says the field's list of suggestions is
    open (`observed.list`)."""
    observed = res.observed if isinstance(res.observed, dict) else {}
    return res.error is None and cmd.verb == "el_type" and observed.get("list") == "opened"


def verified_focus(observed: object) -> dict | None:
    """The text input a client ack says has keyboard focus, as an element
    dict for the safety gate, or None. Only an editable, non-secure input
    the client checked itself counts (Drive mode reads AX focus after a
    click and before typing). Untrusted app text: the name is capped."""
    if not isinstance(observed, dict) or observed.get("focus_editable") != "true" or observed.get("focus_secure"):
        return None
    role = observed.get("focus_role")
    if not isinstance(role, str) or not role or len(role) > 64:
        return None
    el: dict = {"role": role}
    name = observed.get("focus_name")
    if isinstance(name, str) and name.strip():
        el["title"] = name.strip()[:80]
    return el


@dataclass
class RowRedraw:
    """A click on a page's text row the next turn waits on (redraw.py): the
    row's rectangle and the click point in frame pixels, the newest frame
    before the line was sent, when the client acked it (session clock), and
    the line's index in `confirmed` (its status gets what was seen)."""

    rect: tuple[int, int, int, int]
    click: tuple[int, int]
    before: Frame | None
    ack_t: float
    index: int


ROW_CHANGED_NOTE = ", the row's look changed after the press"
ROW_UNCHANGED_NOTE = ", no change was seen at the row yet"


def _el_key(el: dict) -> tuple:
    return (el.get("role"), el.get("x"), el.get("y"), el.get("w"), el.get("h"))


def _inside(key: tuple, rect: tuple[int, int, int, int]) -> bool:
    _role, x, y, w, h = key
    if not all(isinstance(v, int) for v in (x, y, w, h)):
        return False
    rx, ry, rw, rh = rect
    cx, cy = x + w // 2, y + h // 2
    return rx <= cx < rx + rw and ry <= cy < ry + rh


# A clock reading, bare or after a weekday ("12:04", "12:04 PM", "Fri 12:04"),
# in a title, label or value: a clock that ticks is no effect of a line
# (port of public #3409, hariom-hp).
_CLOCK_TEXT = re.compile(
    r"^\s*((?:(?:mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)"
    r"\.?,?\s+)?)\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?\s*$",
    re.I,
)


def _table_row(e: dict) -> dict:
    """An element without its rect, with any clock reading in its title,
    label or value blanked, for comparing two tables."""
    row = {k: v for k, v in e.items() if k not in ("x", "y", "w", "h")}
    for k in ("title", "label", "value"):
        if isinstance(row.get(k), str):
            row[k] = _CLOCK_TEXT.sub(r"\1:", row[k])
    return row


def table_change_backs(cmd: Command | None, before: dict, after: dict) -> bool:
    """Public #3394, as reviewed: the element table changed
    where the line acted, so a click that changed no pixels may still have
    worked. Counts only: the clicked element or one inside it changed,
    appeared or went away; a new element on a menu, popover, sheet or
    dialog layer (what the click opened); for typed text, a field whose
    value now holds the text. Anything else in the table changing (a clock,
    a list refreshing, a notification) is not tied to the line: False.
    Elements are matched by role and rect (the client numbers each table
    anew)."""
    if cmd is None:
        return False
    b = {_el_key(e): _table_row(e) for e in before.values()}
    a = {_el_key(e): _table_row(e) for e in after.values()}
    changed = [k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]
    if not changed:
        return False
    if any(k in a and k not in b and a[k].get("layer") for k in changed):
        return True  # a menu, popover, sheet or dialog the line opened
    rect: tuple[int, int, int, int] | None = None
    el = cmd.args.get("element") if cmd.verb in ELEMENT_VERBS else None
    if isinstance(el, dict) and all(isinstance(el.get(k), int) for k in ("x", "y", "w", "h")):
        rect = (el["x"], el["y"], el["w"], el["h"])
    elif cmd.verb in ("click", "double") and isinstance(cmd.args.get("x"), int) and isinstance(cmd.args.get("y"), int):
        px, py = cmd.args["x"], cmd.args["y"]
        hits = [
            (e["w"] * e["h"], (e["x"], e["y"], e["w"], e["h"]))
            for e in before.values()
            if isinstance(e.get("x"), int) and e["x"] <= px < e["x"] + e["w"] and e["y"] <= py < e["y"] + e["h"]
        ]
        rect = min(hits)[1] if hits else None
    if rect is not None:
        return any(_inside(k, rect) for k in changed)
    if cmd.verb in ("type", "el_type"):
        text = " ".join(str(cmd.args.get("text", "")).split())
        if not text:
            return False
        # The typed text is looked for in the values as read, clock and all:
        # "12" typed into a field that held "12:30" is not new text there.
        rb = {_el_key(e): e for e in before.values()}
        ra = {_el_key(e): e for e in after.values()}
        return any(
            k in ra
            and text in " ".join(str(ra[k].get("value", "")).split())
            and text not in " ".join(str(rb.get(k, {}).get("value", "")).split())
            for k in changed
        )
    return False


def pointer_after(cmd: Command, at: tuple[int, int] | None) -> tuple[int, int] | None:
    """Where the pointer is after `cmd` ran, given where it was before."""
    a = cmd.args
    if cmd.verb in ("move", "click", "double", "scroll") and "x" in a:
        return a["x"], a["y"]
    if cmd.verb == "drag":
        return a["x2"], a["y2"]
    return at


def cut_short_app_list(table) -> bool:
    """The element table was cut short by the client and is an app's own
    window, not a web browser's page (a page may still load more rows)."""
    return bool(getattr(table, "truncated", False)) and not is_browser(getattr(table, "app", None) or "")


def settings_pane_unlisted(table, name: str) -> str | None:
    """For a press by name of a System Settings pane ("Sound") that no row
    of this System Settings table shows: the note naming the search field
    (its #N when listed). None otherwise."""
    if table is None or not names_app("System Settings", getattr(table, "app", None) or ""):
        return None
    want = " ".join(str(name).split()).casefold()
    if want not in SETTINGS_PANES:
        return None
    field = ""
    for n, el in table.elements.items():
        shown = (el.get("value") if isinstance(el.get("value"), str) else "") or element_name(el)
        if " ".join(shown.split()).casefold() == want:
            return None
        if not field and el.get("role") == "AXSearchField":
            field = f" (#{n})"
    return SETTINGS_PANE_UNLISTED.format(name=" ".join(str(name).split()), field=field)


def moves_focus(cmd: Command) -> bool:
    """A line after which keyboard focus may be somewhere else: the client's
    last focus report no longer counts until a newer one arrives."""
    v, a = cmd.verb, cmd.args
    if v in ("el_focus", "el_type", "el_press", NAMED_VERB, "click", "double", "drag", "open", "type"):
        return True
    if v in ("hold", "release"):
        # Any key but a lone modifier: arrows, Escape, letters with a held
        # Cmd (a shortcut may open a window) all may move focus.
        return a.get("key") == "all" or a.get("key") not in MODIFIER_KEYS
    # Every press but plain modifiers: arrows move through a list or a
    # dialog's buttons, Escape closes a sheet, Cmd+N opens a window.
    return v == "press" and not set(a["keys"]) <= MODIFIER_KEYS


# Pointer lines the client refuses as a stale target before posting anything:
# the frame they were written on is too old where the screen changed (the
# frame-history check), so no event went out and focus stayed where it was.
UNPOSTED_POINTER_VERBS = ("click", "double", "drag")
# The one stale_target refusal of a pointer line that moves focus first: the
# client gave the keyboard back from Freefall to the user's app (giveBack),
# then refused the line. Matched on the refusal's own detail.
GAVE_KEYBOARD_BACK = "Freefall was in front"


def pointer_refused_unposted(cmd: Command, res: ExecResult) -> bool:
    """The client refused this pointer line as `stale_target`, which it does
    before posting any event. Not when it gave the keyboard back to the
    user's app first (that moved focus), not a line sent and never answered
    (it may have run), not an element line (a press can raise a window
    first) and not a key line (the command box can be closed first)."""
    if cmd.verb not in UNPOSTED_POINTER_VERBS or res.error != "stale_target":
        return False
    return not (res.refusal_detail or "").startswith(GAVE_KEYBOARD_BACK)


def keeps_app(
    cmd: Command, hit: dict | None, focus: dict | None, held: frozenset[str], clicks_keep_app: bool = False
) -> bool:
    """A planned line after which keys surely still go to the same app:
    typing text, a move or scroll onto a known element of this turn's table
    (`hit`: the element under its point), a click or `#N` line on a text
    input when clicks cannot move the keys (`clicks_keep_app`), or a plain
    key (no Cmd, Control or Option) while the planned focus (`focus`) is a
    text input. Anything else may send keys elsewhere: open, a click on a
    button or link or on no known element, a shortcut, a held key or button,
    and a move or scroll over no known element. In Background mode the Mac
    client sends keys to the app last pointed at (`Executor.targetPID`), so a
    scroll over Slack makes that Slack even while Notes stays in front. In
    Drive with Screen capture a click is system-wide: on a part of the text
    area another window covers, it lands on that window and brings it
    forward, and keys follow the app in front."""
    v, a = cmd.verb, cmd.args
    if held & CHORD_MODIFIERS:
        return False
    if v in ("move", "scroll"):
        return "x" not in a or isinstance(hit, dict)
    if v in ("wait", "say", "note", "point", "inspect", "type"):
        return True
    if v in ("click", "double", "el_focus", "el_type", "el_press"):
        el = a.get("element") if v.startswith("el_") else hit
        return clicks_keep_app and isinstance(el, dict) and el.get("role") in TEXT_ROLES
    if v == "press":
        return not set(a["keys"]) & CHORD_MODIFIERS and isinstance(focus, dict) and focus.get("role") in TEXT_ROLES
    return False


def sends_keys(cmd: Command) -> bool:
    """A line whose input goes to the app with keyboard focus: type, press
    (key combos included), `type #N`, `press #N` and holding a key. A release
    is left out: letting go must always work."""
    if cmd.verb in ("type", "press", "el_type", "el_press"):
        return True
    return cmd.verb == "hold" and cmd.args.get("key") != "mouse"


def open_address(text: str) -> str:
    """An `open` address as one key: "https://www.youtube.com" and
    "https://WWW.YouTube.com/" are the same page. Scheme and host are case
    insensitive; one trailing slash is dropped. The path keeps its case."""
    t = text.strip()
    m = re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*:(?://)?)([^/?#]*)(.*)$", t)
    if not m:
        return t
    rest = m.group(3)
    if rest == "/":
        rest = ""
    return m.group(1).lower() + m.group(2).lower() + rest


def distinct_frames(frames: list[Frame]) -> list[Frame]:
    """The planner's screenshots with each run of byte-identical neighbours
    sent once: a still screen repeats the same JPEG, and sending it again
    shows the model nothing new. The newest frame of a run stays (its seq,
    time and metadata), so the last screenshot is always the newest frame.
    Only neighbours: A, B, A keeps all three (the screen went back)."""
    out: list[Frame] = []
    for f in frames:
        if out and out[-1].jpeg == f.jpeg:
            out[-1] = f
        else:
            out.append(f)
    return out


@dataclass
class BrainConfig:
    max_turns: int = 6
    max_seconds: float = 120.0
    max_tokens: int = 600
    planner_tools: str = "off"
    frames_per_turn: int = 1
    app_response_timeout_s: float = 1.5
    dry_run: bool = True
    verify_done: bool = True
    # Per-step verify (readback.py): after a line runs, read the app back
    # and tell the planner at once when typed text is not in the field, a
    # slider or picker did not move, or a click or press did nothing. Off here
    # for library callers and unit tests; the app and the CLI pass
    # config.read_back_flags (on by default for macOS planned lines).
    read_back: bool = False
    # A "did nothing" read-back also ends the turn there (text and value
    # read-backs always do). Off: it is feedback only (the table alone misses
    # effects that show only on screen). Config turns it on by default.
    read_back_stop_on_change: bool = False
    done_threshold: float = 0.5  # step_done below this: keep going, or report unverified
    # After a turn that acted but did not say done, ask step_done about the
    # whole task while the next planner turn starts; at or above this the task
    # ends verified and that turn's commands never run. None disables it.
    early_done_threshold: float | None = 0.8
    replan_check: bool | None = None  # default: on in live mode only
    replan_min_area: float = 0.02  # changes smaller than this share of the frame never trigger needs_replan
    show_events: bool = True
    # How the planner writes X Y: "auto" (the provider's convention), "pixels"
    # or "norm1000" (a 0-1000 grid, converted to the frame's pixels).
    coordinate_space: str = "auto"
    # The user's spoken language (ISO 639-1, "" = not set): a hint in the
    # planner prompt. Command words stay English whatever it is.
    language: str = ""
    # Guide mode: the teaching prompt, and every line outside GUIDE_VERBS is
    # refused here before the safety gate or the client sees it. A turn that
    # does not ask to inspect ends the run: the user acts next.
    guide: bool = False
    # The client's OS from session.create: macos, windows or linux. The
    # planner prompt names ctrl shortcuts instead of cmd off macOS.
    platform: str | None = None  # None: the brain's own OS (platforms.py)
    # The client draws every shape, the answer card and ink (capability
    # `draw`). Off: only point and the four v1 ink lines go out to a client;
    # other draw lines are refused here with feedback. Off with no client to
    # show them (live CLI, local session): every show line is refused.
    draw: bool = True
    # The model sees its own drawings in the screenshots (the client lets
    # the drawing layer into capture). The prompt says which marks are its own.
    draw_visible: bool = False
    # The Freefall app client runs the lines: it can `open "Name"` (prompt.py).
    app_client: bool = False
    # Background mode: input goes to one app's pid, so global shortcuts
    # (Spotlight, Start, the app switcher) never reach the system. They are
    # refused here with feedback, and the rest of that turn is skipped: its
    # typing would land in the target app instead.
    background: bool = False
    # The longest a run waits while the client holds screen frames (it
    # cannot hide a password field, or Accessibility is off) before it stops
    # and names the cause.
    frames_held_max_s: float = 30.0
    # Drive in Private mode (one shared app): keys go to that app's pid, so
    # system shortcuts and screenshot chords would do nothing or, posted to
    # the system, reach another app or copy the whole screen. Refused here
    # like Background's, with the rest of that turn.
    private_drive: bool = False
    # An app client sharing the whole screen (not Private mode) in any acting
    # mode (Drive, Background, dry-run): a pixel line that fires at a point
    # no element of the table names asks, whatever the confirmations setting
    # (`Brain._plan`, UNNAMED_POINT).
    whole_screen: bool = False
    # `press "Name"` (named_press.py, docs/named-press.md): the planner may
    # name a control that appears after an earlier line of the same reply;
    # the brain finds it in the newest table and presses it as `press #N`.
    # Off: such a line is rejected as before (a bad key).
    named_press: bool = True


# macOS chords loginwindow handles even when posted to one app's process
# (verified: control+cmd+q sent to a single pid locks the screen): lock,
# log out, Force Quit, sleep, restart and shut down. Never sent in Background
# or Private Drive; the client refuses them in every acting mode too.
SESSION_COMBOS_MACOS = [
    {"control", "cmd", "q"},
    {"cmd", "shift", "q"},
    {"cmd", "option", "shift", "q"},
    {"cmd", "option", "escape"},
    {"cmd", "option", "shift", "escape"},
]

# Also handled by the system on macOS: the Dock, VoiceOver and the keyboard
# focus keys (menu bar, Dock, status menus).
SYSTEM_COMBOS_MACOS = [
    {"cmd", "option", "d"},
    {"cmd", "f5"},
    {"cmd", "option", "f5"},
    {"control", "f2"},
    {"control", "f3"},
    {"control", "f8"},
]

# Shortcuts the system handles, not the app in front, per platform. Key names
# are the parsed ones: win and super are `cmd`, alt is `option`, ctrl is
# `control`. control+space is left out on purpose: in an editor it is the
# app's own completion shortcut. An entry matches any chord that contains it,
# so an extra modifier cannot slip past (ctrl+shift+esc, alt+shift+esc,
# cmd+control+option+q), except the entries in EXACT_COMBOS.
GLOBAL_COMBOS = {
    "macos": [
        {"cmd", "space"},
        {"cmd", "option", "space"},
        {"cmd", "tab"},
        {"cmd", "shift", "tab"},
        *SESSION_COMBOS_MACOS,
        *SYSTEM_COMBOS_MACOS,
    ],
    "windows": [
        {"cmd"},
        {"cmd", "s"},
        {"cmd", "r"},
        {"cmd", "tab"},
        {"control", "escape"},
        {"option", "tab"},
        {"option", "shift", "tab"},
        # Search, Explorer, desktop, minimize, the power menu, Settings, lock,
        # clipboard history, the taskbar apps, and cycling windows.
        *({"cmd", k} for k in ("q", "e", "d", "m", "x", "i", "l", "v", *"123456789")),
        {"option", "escape"},
    ],
    "linux": [
        {"cmd"},
        {"cmd", "space"},
        {"cmd", "tab"},
        {"cmd", "l"},
        {"cmd", "d"},
        {"option", "tab"},
        {"option", "shift", "tab"},
        {"option", "escape"},
        {"option", "f2"},
    ],
}

# GLOBAL_COMBOS entries that match only the chord itself: bare win or super
# (win+up is the app's), and cmd+space on macOS (cmd+shift+space is often the
# app's own).
EXACT_COMBOS = {
    "macos": [{"cmd", "space"}, {"cmd", "option", "space"}],
    "windows": [{"cmd"}],
    "linux": [{"cmd"}],
}


# Screenshot and screen capture chords Private Drive refuses: they save or
# copy the whole screen outside the shared app. Matched like GLOBAL_COMBOS, so
# cmd+control+shift+3 (copy to the clipboard) is cmd+shift+3 too.
SCREENSHOT_COMBOS = {
    "macos": [{"cmd", "shift", k} for k in ("3", "4", "5")],
    "windows": [{"cmd", "shift", "s"}, {"cmd", "g"}, {"cmd", "option", "r"}],
    "linux": [],
}


def chord_keys(keys: Iterable[str]) -> set[str]:
    """The keys of a chord as compared: right-hand modifiers as left, fn and
    globe dropped (only control, cmd, option, shift and the main key count)."""
    return {_unside(k) for k in keys} - {"fn", "globe"}


def shortcut_chords(cmd: Command, held: Iterable[str] = ()) -> list[set[str]]:
    """The chords `cmd` puts down with the keys already held (by earlier
    `hold` lines, or reported down by the client), as SafetyGate.keys_down
    sees them: hold cmd, hold shift, then press 3 is cmd+shift+3. Text typed
    while cmd, control or option is held is one chord per character."""
    down = {_unside(k) for k in held} - {"mouse"}
    if cmd.verb == "press":
        return [chord_keys([*cmd.args["keys"], *down])]
    if cmd.verb == "hold" and cmd.args.get("key") != "mouse":
        return [chord_keys([str(cmd.args["key"]), *down])]
    if cmd.verb in TEXT_VERBS and down & CHORD_MODIFIERS:
        return [chord_keys([*down, "escape" if ch == "\x1b" else typed_key(ch)]) for ch in cmd.args["text"]]
    return []


def _matches(keys: set[str], combos: list[set[str]], exact: list[set[str]] = ()) -> bool:
    return any(keys == c if c in exact else c <= keys for c in combos)


def private_drive_shortcut(cmd: Command, platform: str | None = None, held: Iterable[str] = ()) -> bool:
    """True for a line Private Drive refuses: a system-wide shortcut, or a
    screenshot chord, sent in one `press` or built with held keys."""
    if global_shortcut(cmd, platform, held):
        return True
    combos = SCREENSHOT_COMBOS[resolve_platform(platform)]
    return any(_matches(keys, combos) for keys in shortcut_chords(cmd, held))


def global_shortcut(cmd: Command, platform: str | None = None, held: Iterable[str] = ()) -> bool:
    """True for a line that puts down a system-wide shortcut on this platform,
    such as cmd+space on macOS or win or alt+tab on Windows, alone or with
    keys held by earlier lines."""
    os_name = resolve_platform(platform)
    combos, exact = GLOBAL_COMBOS[os_name], EXACT_COMBOS[os_name]
    return any(_matches(keys, combos, exact) for keys in shortcut_chords(cmd, held))


# Windows Background posts window messages, and the Windows client refuses
# every key line with ctrl, alt, shift, win or fn in it ("shortcuts with
# modifiers need drive mode"). The brain refuses such a line before it is
# sent, so the planner replans with menus and buttons instead of the task
# ending on the client's refusal.
WINDOWS_BACKGROUND_MODIFIERS = frozenset({"shift", "control", "option", "cmd", "fn"})
WINDOWS_BACKGROUND_CHORD_HOW = (
    "Use the app's menu items or buttons instead (press #N on a listed element, or click it), "
    "or keys without modifiers such as Tab, Return and the arrow keys."
)


def windows_background_chord(cmd: Command, platform: str | None = None) -> bool:
    """True for a `press` or `hold` line that puts down ctrl, alt, shift, win
    or fn on Windows, which Background mode there never sends. Its own keys
    only: a modifier can never be held in Windows Background, since its
    `hold` is refused too. `platform` is the session's: only a session that
    names Windows (the Windows client always does) is refused, never one
    that names none on a brain running on Windows."""
    if platform != "windows":
        return False
    if cmd.verb == "press":
        keys = cmd.args.get("keys", ())
    elif cmd.verb == "hold":
        keys = (str(cmd.args.get("key")),)
    else:
        return False
    return any(_unside(k) in WINDOWS_BACKGROUND_MODIFIERS for k in keys)


# Sends (public #95): an app where Return or a Send button sends a message,
# a task about sending one, a control named for sending, and a field where
# Return only searches. Live, a WhatsApp task typed and sent the same message
# in three turns after the model said done. A Send-named control counts as a
# send in any app. Return counts in a chat context (a chat or mail app, or a
# task about sending: WhatsApp Web, Gmail or Slack in a browser have a
# browser's name), and elsewhere only after typing in a field named for a
# message (Message, Reply, Compose, Comment, Post): Return in Numbers, a
# terminal, a code editor or a form moves on and sends nothing. The chat
# context also counts a click on an unknown or unnamed element after typing.
CHAT_APPS = re.compile(
    r"whatsapp|messages|imessage|slack|telegram|signal|discord|teams|messenger|wechat|skype|"
    r"mail|outlook|thunderbird|spark|superhuman|mimestream",
    re.IGNORECASE,
)
SEND_TASK = re.compile(
    r"\b(send|sends|sent|(?<!error )(?<!commit )(?<!log )message|messages|messaging|reply|replies|"
    r"respond|responds|responding|answer|answers|answering|write back|write to \w+|"
    r"e-?mail|mail|dm|chat|post|tweet|(?<!plain )(?<!rich )text(?! (?:field|box|area|input|editor|file|into|in)\b)|texting|ping|notify|let \w+ know|tell (?!me\b|us\b)\w+|ask (?!me\b|us\b)\w+|"
    r"whatsapp|imessage|slack|telegram|"
    r"envoyer|envoie|envoies|envoyez|envoi|réponds|répondre|écris|écrire|dis|dites|"
    r"enviar|envía|envia|manda|mandar|mensaje|responde|responder|escribe|escribir|dile|"
    r"senden|schick|schicke|schreib|schreibe|antworte|nachricht)\b",
    re.IGNORECASE,
)
# Built-in non-messaging apps where a plain Return or click outside a
# Send-named control or message field cannot send a message even when the
# task mentions sending (e.g. a multi-app chain creating a reminder titled
# "Send ..."). Browsers, chat/mail apps and unknown apps are never listed.
NON_CHAT_APPS = _gate.NON_CHAT_EDITORS | frozenset(
    {
        "finder",
        "reminders",
        "preview",
        "calendar",
        "calculator",
        "system settings",
        "system preferences",
        "com.apple.finder",
        "com.apple.reminders",
        "com.apple.preview",
        "com.apple.ical",
        "com.apple.calculator",
        "com.apple.systempreferences",
    }
)
SEND_TARGET = re.compile(r"\b(send|submit|post|reply|envoyer|enviar|senden|invia)\b", re.IGNORECASE)
# Whole screen shared (BrainConfig.whole_screen): a pixel line that fires at a
# point no element of the table names. The gate asks it whatever the score
# and the confirmations setting (SafetyGate.assess `blind`): the frame shows
# every app, so the point may be any app's Delete, Send or Allow button.
UNNAMED_POINT = _gate.UNNAMED_POINT
# The roles a client's hit test may name a click's point by (Brain._named_at_point):
# the controls and labels a Mac element table lists. A window, a web area, a
# scroll area or a group answers a hit test over a canvas or a page with no
# accessibility tree; its name is not what the click lands on.
HIT_ROLES = frozenset(
    "AXTextField AXTextArea AXSearchField AXComboBox AXButton AXCheckBox AXRadioButton AXMenuItem AXMenuButton "
    "AXPopUpButton AXLink AXDisclosureTriangle AXMenuBarItem AXTab AXStaticText AXCell AXRow AXImage".split()
)
# A label or a name field whose words are its value, with no title of its
# own: Finder's sidebar and file rows, System Settings' sidebar. The value
# names what a click there lands on only when no floor would ask about it
# (`Brain._value_name`); anything else stays an unnamed point.
VALUE_NAMED_ROLES = frozenset({"AXStaticText", "AXTextField"})
VALUE_NAME_CHARS = 80
# Words a value must not carry to name a point. Stricter than the name
# floor, which lets a named Allow, Install or OK follow the confirmations
# switch: a label that reads one of these may grant, commit or confirm
# something, so a click on it still asks whatever the setting.
VALUE_COMMITS = re.compile(
    r"\b(allow\w*|permit\w*|grant\w*|approve\w*|accept\w*|agree\w*|authori[sz]\w*|trust\w*|confirm\w*|continue|"
    r"proceed|ok|okay|yes|install\w*|update|upgrade|enable\w*|disable\w*|turn on|turn off|sign\w*|log ?(in|out|off|on)|"
    r"quit|close|discard|replace|reset|restore|erase|clear|revoke|block|unblock|unlock|lock|share|publish|post|upload|"
    r"save|done|archive|move|eject|restart|shut ?down|sleep|subscribe|unsubscribe|order|checkout|check out|donate|"
    r"renew|join|leave|invite|call|answer|decline|reject|deny|report|mark|apply|register|book|reserve|transfer|"
    r"withdraw|deposit|send\w*|reply|respond|forward|submit|delete|remove|trash|pay|buy|purchase|"
    r"autoriser|accepter|envoyer|supprimer|payer|confirmer|valider|permitir|aceptar|enviar|eliminar|borrar|pagar|"
    r"confirmar|erlauben|zulassen|akzeptieren|senden|löschen|bezahlen|bestätigen)\b",
    re.IGNORECASE,
)
# A price or an amount near the point: a click there may pay.
VALUE_MONEY = re.compile(r"[$€£¥₹₩₽¢]")
# A task that asks to commit something a click on an unnamed control may do:
# send, submit, reply, forward, post, pay, buy, order, sign up (`Brain._blind_commit_verdict`).
COMMIT_TASK = re.compile(
    r"\b(send|sends|submit|submits|reply|replies|respond|forward|post|publish|tweet|pay|pays|buy|purchase|"
    r"order|checkout|check out|book|reserve|donate|subscribe|sign up|register|apply|"
    r"envoyer|envoie|envoyez|répondre|réponds|transférer|payer|acheter|commander|"
    r"enviar|envía|envia|responder|reenviar|pagar|comprar|pedir|"
    r"senden|schick|schicke|absenden|antworte|weiterleiten|bezahlen|kaufen|bestellen)\b",
    re.IGNORECASE,
)
# Floor profile, lead ruling W2: a control in view that a click no table row
# names may press (Brain._floor_send_page), by its name, in the languages the
# gate reads (English, French, Spanish, German, Italian).
FLOOR_COMMIT_CONTROL = re.compile(
    r"\b(?:send|submit|post|reply|buy|pay|order|checkout|check out|delete|usu[nń]|remove|confirm|subscribe|sign in|"
    # French
    r"envoyer|envoyez|soumettre|valider|publier|répondre|acheter|payer|commander|passer la commande|"
    r"supprimer|retirer|confirmer|abonner|connexion|se connecter|"
    # Spanish
    r"enviar|publicar|responder|comprar|pagar|pedir|finalizar compra|eliminar|borrar|quitar|confirmar|"
    r"suscribirse|suscribirme|iniciar sesión|"
    # German
    r"senden|absenden|einreichen|veröffentlichen|posten|antworten|kaufen|bezahlen|zahlen|bestellen|"
    r"zur kasse|löschen|entfernen|bestätigen|abonnieren|anmelden|einloggen|"
    # Italian
    r"invia|inviare|pubblica|rispondi|acquista|compra|paga|ordina|elimina|cancella|rimuovi|conferma|"
    r"iscriviti|abbonati|accedi)\b",
    re.IGNORECASE,
)


def _non_latin(text: str) -> bool:
    """`text` holds a letter outside the Latin script (Japanese, Chinese,
    Arabic, Cyrillic, Korean, Greek...), which FLOOR_COMMIT_CONTROL cannot
    read: the floor click check counts such a name like no name at all."""
    return any(unicodedata.category(ch).startswith("L") and "LATIN" not in unicodedata.name(ch, "") for ch in text)


def _floor_commit_like(e: dict) -> bool:
    """An element in view that may be what an unknown click point presses
    (Brain._floor_send_page): one a click may press (the gate's press kind,
    and links) that is a button with no name or no letter in it ("➤",
    "📤", "1"), whose name holds a letter outside the Latin script, or whose
    name, read after NFKC (fullwidth "ＳＥＮＤ"), is commit-like."""
    if not clickable(e):
        return False
    names = [unicodedata.normalize("NFKC", n) for n in _gate.action_names(e)]
    if element_role(e) == "button" and not any(ch.isalpha() for n in names for ch in n):
        return True
    if any(_non_latin(n) for n in names):
        return True
    return any(FLOOR_COMMIT_CONTROL.search(n) for n in names)


# A video player's controls (Brain._floor_player_click): its seek slider and
# its Play or Pause button ("Pause (k)", "Play").
FLOOR_SEEK = re.compile(r"\b(?:seek|progress|timeline|scrubber|scrub bar|playback position|video position)\b", re.I)
FLOOR_PLAY = re.compile(r"^\s*(?:play|pause)\b", re.I)


# What the task commits, in the words of the task-level confirmation that a
# first pixel click with no table and nothing typed asks (`Brain._task_commit`).
# The first match wins: a reply before a send ("send a reply").
TASK_COMMIT_ASK = "This task will "
COMMIT_KINDS = (
    (re.compile(r"\b(reply|replies|respond|répondre|réponds|responder|antworte)\b", re.IGNORECASE), "send a reply"),
    (re.compile(r"\b(forward|transférer|reenviar|weiterleiten)\b", re.IGNORECASE), "forward a message"),
    (re.compile(r"\b(submit|submits|register|apply|sign up)\b", re.IGNORECASE), "submit a form"),
    (re.compile(r"\b(post|publish|tweet)\b", re.IGNORECASE), "post it"),
    (re.compile(r"\b(book|reserve)\b", re.IGNORECASE), "make a booking"),
)
# A task that names sending, in any form ("send", "sending", "envoie"):
# in a mail app a click may press Send.
NAMES_SEND = re.compile(
    r"\b(send\w*|sent|envo\w*|envi[aeo]\w*|envía\w*|mand[ae]\w*|schick\w*|absenden|senden|invia\w*)\b",
    re.IGNORECASE,
)
# The money part of it: a click there may be a Pay or Buy button, which asks
# even with confirmations off (as a named one does, `always_ask`).
PAY_TASK = re.compile(
    r"\b(pay|pays|buy|purchase|order|checkout|check out|donate|subscribe|payer|acheter|commander|"
    r"pagar|comprar|pedir|bezahlen|kaufen|bestellen)\b",
    re.IGNORECASE,
)
# An email's fields (public #2989): a plain Return there accepts a recipient,
# moves on from the subject or starts a new line, and sends nothing; the mail
# goes with Send or a chord (Cmd+Return, Ctrl+Return, Mail's Cmd+Shift+D,
# Outlook's Alt+S). Never in a chat app, where Return sends. See
# `Brain._in_mail_field`.
MAIL_APPS = re.compile(
    r"\b(?:mail|outlook|olk|thunderbird|spark|superhuman|mimestream|airmail|mailspring)\b", re.IGNORECASE
)
# Mail apps with no chat or comment box that is an unnamed text area
# (Thunderbird has a chat tab): there an unnamed multi-line area is the body.
MAIL_ONLY_APPS = re.compile(r"\b(?:mail|outlook|olk|superhuman|mimestream|airmail|mailspring)\b", re.IGNORECASE)
# A field's whole shown name: the body or the recipients ("Message Body" and
# "To recipients" in Gmail, "Message body" in Outlook on the web).
MAIL_FIELD_NAME = re.compile(
    r"^\W*(?:(?:message |mail |e-?mail )?body|to|cc|bcc|(?:to )?recipients?)\W*$", re.IGNORECASE
)
# Also in a mail app (in a browser, Return in a subject can submit a form).
MAIL_APP_FIELD_NAME = re.compile(r"^\W*subject\W*$", re.IGNORECASE)
MULTILINE_ROLES = frozenset({"AXTextArea", "AXWebArea", "document", "Document"})
SHOWN_NAME_KEYS = ("title", "label", "placeholder")
SEARCH_FIELD = re.compile(r"search|find|filter|look ?up|recherche|buscar|suche", re.IGNORECASE)
# A field for writing a message: Return there may send it, in any app.
MESSAGE_FIELD = re.compile(r"\b(messag\w*|repl(?:y|ies)|compos\w*|comments?|post)\b", re.IGNORECASE)
# A composer's own name: "Message #job-search" (Slack), "Reply...", "Type a
# message" (WhatsApp), "Write a message..." (LinkedIn, Telegram). Never a
# search field, whatever its channel is called; "Search messages" still is.
COMPOSER_NAME = re.compile(
    r"^\W*(?:message|reply|compose|(?:type|write|send) a (?:message|reply))\b",
    re.IGNORECASE,
)
# A task that asks to be shown something: a drawing can be the whole answer.
# English, French, Spanish and German. Not how, what or tell: "how do I skip
# the ad" asks for an action, and a question is answered with answer or say,
# which a drawing may go with (see _draw_only_done). Not "show hidden files"
# or "mark all as read": those are actions (MARK_ACTION). "find" and "which"
# count only with no action verb after them (ACTION_AFTER): "find the skip
# button and press it" asks for a press.
SHOW_TASK = re.compile(
    r"(?:\b(?:show (?:me|us)|where|circle|highlight|point out|point (?:to|at)|draw|drawing|underline|annotate|"
    r"diagram|locate|outline"
    r"|où|montre[zr]?|montre-moi|entoure[zr]?|encercle[zr]?|surligne[zr]?|souligne[zr]?|indique-moi|pointe[zr]?"
    r"|d[oó]nde|mu[eé]strame|ens[eé][nñ]ame|se[nñ]ala|rodea|resalta|subraya|ind[ií]came"
    r"|wo|zeig(?:e)?(?: mir)?|umkreise|hebe|unterstreiche)\b"
    r"|^\W*(?:(?:please|pls|can you|could you)\b\W*)*box\b|\bbox (?:the|it|this|that|them|around|each|every|all)\b)",
    re.IGNORECASE,
)
# "find" and "which" (and their French, Spanish and German words): a show task
# when no action verb follows them.
FIND_TASK = re.compile(
    r"\b(?:find|which|trouve[zr]?|quel(?:le)?s?|encuentra|cu[aá]l(?:es)?|finde|welche[rsnm]?)\b",
    re.IGNORECASE,
)
ACTION_AFTER = re.compile(
    r"\b(?:press|click|tap|open|select|delete|remove|close|skip|play|download|install|send|submit|type|enter|"
    r"fill|turn|enable|disable|toggle|buy|add|run|launch|start|stop|save|copy|paste|accept|dismiss|change|"
    r"set|use|clique[zr]?|appuie[zr]?|ouvre[zr]?|ferme[zr]?|supprime[zr]?|lance[zr]?|envoie[zr]?|"
    r"pulsa|presiona|haz|abre|cierra|borra|elimina|env[ií]a|klicke?|dr[uü]cke?|[oö]ffne|schlie(?:ß|ss)e|"
    r"l[oö]sche|sende|starte)\b",
    re.IGNORECASE,
)
# "mark the Save button" asks for a mark on screen; "mark all as read", "mark
# it done", "marca como leído" are actions.
MARK_TASK = re.compile(r"\b(?:mark|marca|markiere)\b", re.IGNORECASE)
MARK_ACTION = re.compile(
    r"\b(?:mark|marca|markiere)\b.*\b(?:as|read|unread|done|complete|spam|como|le[ií]do|als|gelesen)\b",
    re.IGNORECASE,
)


def show_task(task: str) -> bool:
    """The task asks to be shown, found or pointed at something: a drawing
    alone can do it (public #95)."""
    if SHOW_TASK.search(task) or (MARK_TASK.search(task) and not MARK_ACTION.search(task)):
        return True
    m = FIND_TASK.search(task)
    return bool(m) and not ACTION_AFTER.search(task, m.end())


# A task that asks a question: a spoken answer (say, answer) can be the whole
# reply, and a drawing may go with it. "Can you skip the ad?" is a request.
# A say that opens as a plan or a not-found, not an answer
# (real-116: "I haven't found a ... code on this page yet; I'll search the page
# for it." before the search, then an early done): a question task's early
# done does not count it as said (done_proof.contradicts). Only the start is
# read: "The code is R-4417. I'll close the find bar." answers.
PLAN_SAY = re.compile(
    r"^\W*(?:i\s+(?:have\s+not|haven'?t)\s+(?:yet\s+)?(?:found|seen|located|spotted)\b"
    r"|i'?ll\b|i\s+will\b|i'?m\s+going\s+to\b|i\s+am\s+going\s+to\b|let\s+me\b|"
    r"(?:first|next|now),?\s+i\b|searching\b|looking\b|checking\b)",
    re.IGNORECASE,
)


def plan_only(text: str) -> bool:
    """The say opens as a plan or a not-found (PLAN_SAY) and holds no answer
    after that opener: no ":" and no " is " ("Looking at the page, the code
    is R-4417." answers)."""
    m = PLAN_SAY.match(text or "")
    if m is None:
        return False
    rest = text[m.end() :]
    return ":" not in rest and " is " not in f" {rest} "


QUESTION_TASK = re.compile(
    r"^\W*(?:(?:hey|hi|ok|okay|so|please)\b\W*)*"
    r"(?:what|what's|whats|which|who|whose|where|why|how|when|is|are|does|do|did|explain|describe|tell me|identify)\b",
    re.IGNORECASE,
)
# A done summary in which the model says it did not get the task done
# ("Could not save the draft", "I was unable to find the setting"). Narrow on
# purpose: a summary that merely contains "can't" or "not" ("so notifications
# can't interrupt", "I can't see any other TODO lines") is a done. English
# only; other languages keep the step_done check alone.
ADMITS_FAILURE = re.compile(
    r"\b(?:could\s+not|couldn['’]t|was\s+unable|were\s+unable|unable\s+to|failed\s+to|was\s+not\s+able|"
    r"wasn['’]t\s+able|were\s+not\s+able|weren['’]t\s+able|did\s+not\s+manage|didn['’]t\s+manage|"
    r"not\s+possible\s+to|(?:I|we)\s+(?:have\s+)?stopped\s+without)\b",
    re.IGNORECASE,
)
# "Stopped: the page shows Count: 4 ..." (real-052): a summary that opens on
# "Stopped:" reports why the run stopped, unless the task was to stop something.
STOPPED_SUMMARY = re.compile(r"^\W*stopped\s*:", re.IGNORECASE)
STOP_TASK = re.compile(r"\b(?:stop|pause|halt|end|quit)\b", re.IGNORECASE)
# Quoted text in a summary is what the screen said, not the model's verdict
# ("Dismissed the 'Couldn't connect' alert"). A single quote counts only with
# no word character outside it, so the apostrophe in "couldn't" never opens
# one and an intra-word apostrophe inside single quotes never closes one.
QUOTED = re.compile(
    r"\"[^\"\n]*\"|“[^“”\n]*”|"
    r"(?<!\w)'[^'\n]*(?:(?<=\w)'(?=\w)[^'\n]*)*'(?!\w)|"
    r"(?<!\w)‘[^‘’\n]*(?:(?<=\w)’(?=\w)[^‘’\n]*)*’(?!\w)"
)
# What the user sees and History keeps for such a run (server/session.py).
ADMITS_FAILURE_ERROR = "model said done, but its own summary says the task was not done"
# A done sent back for admitting failure, then written again in other words
# with no line run since.
REWORDED_DONE_ERROR = (
    "model said done after its own summary said the task was not done, and nothing ran since, so the task was not done"
)
# A second done after the written done went back because an ad plays in the
# player (done_proof.AD_PLAYING), while the newest table still shows the ad's
# mark beside it (_still_sent_back): held, not ended, at most AD_HOLDS_MAX
# times per run, with the way through (_ad_hold_note). Runs wrote done again
# after a single short wait with the ad still on (0:02 of 0:06, "1 of 3") and
# ended unverified. Past the cap, the same-reason end applies as before.
AD_HOLDS_MAX = 3
AD_WAIT_ALL_S = 30  # the waits suggested when the table shows no ad length
AD_HOLD_SKIP = (
    'You wrote done again, but the ad is still playing in the player. Press #{n} ("{name}") to skip it, then '
    "write done once the ad mark beside the player is gone. Do not press play or pause: that only holds the ad."
)
AD_HOLD_WAIT = (
    "You wrote done again, but the ad is still playing in the player{left}. Wait it out in steps: write wait 5000, "
    "then look at the player again, for up to {total} s in all, and write done once the ad mark beside the player "
    "is gone. Do not press play or pause: that only holds the ad."
)
# The ad is paused (the player's button reads Play): waiting never ends it.
AD_HOLD_PAUSED = (
    'You wrote done again, but the ad in the player is paused (its button #{n} reads "{name}"), so it will not '
    "end by itself. Press #{n} once to let it run, then wait it out in steps (write wait 5000) and write done once "
    "the ad mark beside the player is gone."
)
# A Skip control of an ad ("Skip", "Skip Ad", "Skip ads"), never the page's
# "Skip navigation" link.
_SKIP_AD = re.compile(r"^\s*skip(?:\s+ads?)?\b(?!\s*(?:navigation|to\b))", re.I)
# The player's time: "0:02 / 0:15", or "0 Minutes 2 Seconds of 0 Minutes 6 Seconds".
_CLOCK_PAIR = re.compile(r"\b(?:(\d+):)?(\d{1,2}):(\d{2})\s*/\s*(?:(\d+):)?(\d{1,2}):(\d{2})\b")
_SPOKEN_PAIR = re.compile(
    r"(?:(\d+) Hours? )?(\d+) Minutes? (\d+) Seconds? of (?:(\d+) Hours? )?(\d+) Minutes? (\d+) Seconds?", re.I
)


def _ad_skip_row(rows: dict) -> tuple[int, str] | None:
    """The row number and name of an enabled Skip control of an ad
    (_SKIP_AD), or None."""
    for n, el in rows.items():
        name = element_name(el) if isinstance(el, dict) else ""
        if (
            el.get("role") in ("AXButton", "button")
            and name
            and _SKIP_AD.match(name)
            and el.get("enabled") is not False
        ):
            return n, name.strip()[:40]
    return None


def _ad_time_left(rows: Iterable[dict]) -> tuple[str, int] | None:
    """The player's time as a row shows it, and the seconds left of it
    (at least 1), or None when no row shows one."""
    for el in rows:
        texts = [*element_names(el), str(el.get("value") or "")] if isinstance(el, dict) else []
        for name in texts:
            m = _CLOCK_PAIR.search(name) or _SPOKEN_PAIR.search(name)
            if not m:
                continue
            g = [int(x or 0) for x in m.groups()]
            now, total = g[0] * 3600 + g[1] * 60 + g[2], g[3] * 3600 + g[4] * 60 + g[5]
            if total <= 0 or now > total:
                continue
            shown = f"{now // 60}:{now % 60:02d} of {total // 60}:{total % 60:02d}"
            return shown, max(1, total - now)
    return None


def admits_failure(summary: str, task: str) -> str | None:
    """The words in a done summary that say the task was not done, or None.
    A question or find task is left alone: "the email does not say" can be
    its answer."""
    if not summary or QUESTION_TASK.search(task) or show_task(task):
        return None
    text = QUOTED.sub(" ", summary)
    m = ADMITS_FAILURE.search(text) or (None if STOP_TASK.search(task) else STOPPED_SUMMARY.search(text))
    return m.group(0).strip() if m else None


RETURN_KEYS = frozenset({"return", "enter"})
# The app search (Spotlight, Start, the Linux launcher) and a browser's
# address bar, as the planner prompt opens them: Return after typing there
# opens an app or a page and sends nothing, but right after the shortcut no
# element names what has focus.
APP_SEARCH_COMBOS = {
    "macos": [{"cmd", "space"}],
    "windows": [{"cmd"}, {"cmd", "s"}, {"control", "escape"}],
    "linux": [{"cmd"}, {"cmd", "space"}, {"option", "f2"}],
}
ADDRESS_BAR_COMBOS = {
    "macos": [{"cmd", "l"}, {"cmd", "t"}],
    "windows": [{"control", "l"}, {"control", "t"}, {"option", "d"}],
    "linux": [{"control", "l"}, {"control", "t"}, {"option", "d"}],
}
# The app search itself, by the name the client reports for the app in
# front. The Linux client names only the target app, so there the launcher
# is seen only through the focused field.
APP_SEARCH_APPS = {
    "macos": re.compile(r"^spotlight$", re.IGNORECASE),
    "windows": re.compile(r"^(search|searchhost|searchapp|start|startmenuexperiencehost)(\.exe)?$", re.IGNORECASE),
    "linux": re.compile(r"^(gnome-shell|plasmashell|krunner)$", re.IGNORECASE),
}
# Linux desktops where Super (and Alt+F2) opens an app search. i3, sway,
# niri and the rest open nothing unless the user binds it.
LAUNCHER_DESKTOPS = frozenset({"GNOME", "KDE"})
# Keys that pick a result or edit what was typed: focus stays there.
OPENER_KEYS = frozenset({"up", "down", "left", "right", "home", "end", "delete", "forwarddelete"})
OPENER_COMBOS = [{m, k} for m in ("cmd", "control") for k in ("a", "v")]  # select all, paste


def linux_desktop_has_launcher() -> bool:
    """Does Super open an app search on this Linux desktop? Only GNOME and
    KDE, read from XDG_CURRENT_DESKTOP ("ubuntu:GNOME"); unset or any other
    desktop is no."""
    desktops = os.environ.get("XDG_CURRENT_DESKTOP", "")
    return any(d.strip().upper() in LAUNCHER_DESKTOPS for d in desktops.split(":"))


def _takes_text(el: object) -> bool:
    """A field or text area (keys type into it), not a control Space presses."""
    if not isinstance(el, dict):
        return False
    role = str(el.get("role") or "")
    return role in TEXT_ROLES or role in ("AXSecureTextField", "AXWebArea", "document") or "text" in role.lower()


def stricter_verdict(a: Verdict, b: Verdict) -> Verdict:
    """The more cautious of two verdicts on one line: deny over confirm over
    allow, ties to the first; an unknown action counts as deny."""
    rank = {"allow": 0, "confirm": 1, "deny": 2}
    return b if rank.get(b.action, 2) > rank.get(a.action, 2) else a


def is_search_field(el: dict) -> bool:
    """A field where Return finds something (a chat, a contact, a page) and
    sends nothing. A composer named for a message ("Message #job-search")
    never is."""
    names = element_names(el)
    if any(COMPOSER_NAME.search(n) for n in names):
        return False
    return bool(SEARCH_FIELD.search(f"{el.get('role') or ''} {el.get('subrole') or ''} {' '.join(names)}"))


def is_message_field(el: dict) -> bool:
    """A field for writing a message (Message, Reply, Compose, Comment, Post),
    where Return after typing may send it in any app."""
    names = " ".join(element_names(el))
    return not is_search_field(el) and bool(
        MESSAGE_FIELD.search(f"{el.get('role') or ''} {el.get('subrole') or ''} {names}")
    )


def norm_send(s: str) -> str:
    """Case and spacing do not make a different message."""
    return " ".join(s.split()).casefold()


def same_app(opened: str, front: str, kind: str | None = None) -> bool:
    """Is `front` (the frontmost app's name) what `open "opened"` asked for?
    Loose: "Chrome" matches "Google Chrome". Finder in front counts for a
    folder (it opens there), and for any name when the client did not say
    what it opened (`kind` None: an older client). Not when it reported
    another kind: an app it opened is not Finder (public #3580), and
    "Path Finder" is not Finder either."""
    a = opened.strip().lower().removesuffix(".app").strip()
    b = front.strip().lower().removesuffix(".app").strip()
    if not (a and b):
        return False
    if b == "finder" and a != "finder":
        return kind in (None, "folder")
    return a in b or b in a


def names_app(asked: str, app: str) -> bool:
    """Does `open "asked"` name `app` itself? Stricter than same_app: the
    whole name, or whole words of it ("Chrome" is "Google Chrome"; "Note" is
    not "Notes"), never more than the name ("Mail Archive" is not Mail), and
    never a folder by way of Finder."""
    a = " ".join(asked.strip().lower().removesuffix(".app").split())
    b = " ".join(app.strip().lower().removesuffix(".app").split())
    if not a or not b:
        return False
    return a == b or f" {b} ".find(f" {a} ") >= 0


# Rows the element table must list before an `open` of the app it is read
# from counts as already done (_already_in_front): an app in front with no
# window lists next to nothing, and `open` gives it a new window.
FRONT_TABLE_ROWS = 3
# Apps that draw the desktop: their table lists desktop icons with no window
# of theirs open, so an open of them is never taken as done (`open "Finder"`
# with only the desktop in front opens the first Finder window).
DESKTOP_SHELLS = frozenset({"finder", "explorer", "file explorer", "windows explorer", "program manager"})
ALREADY_IN_FRONT = (
    '{line} was not run: "{app}" is already in front (the element list above is read from it; '
    "the Client state line is from when the task began). If opening it was the task, write done; "
    "otherwise go on with the next step in its window."
)
# Keys whose sheet or item is already on screen (_already_shown): pressing
# them again does nothing (Save with its sheet open) or makes one more of what
# is already there (a new Finder folder next to the untitled one).
SAVE_SHEET_OPEN = (
    "{line} was not run: the Save sheet is already open ({where}). Type the file name into its name "
    "field, then press its Save button; pressing {line} again does nothing."
)
NEW_FOLDER_SHOWN = (
    '{line} was not run: a new folder, "{name}", is already in the list ({where}). Rename that one '
    "and use it instead of making another; each press makes one more folder."
)
UNTITLED_FOLDER = re.compile(r"^untitled folder(?: \d+)?$", re.IGNORECASE)
# Calendar's quick event field (macOS 26) reads a day and a start time from
# what is typed, but keeps a length in the title: "Coffee with Sam tomorrow at
# 11 for 30 minutes" makes "Coffee with Sam for 30 minutes", 11:00 to 12:00.
# Such a type line, `type #N` or a bare type into the field the reply just
# pressed, is refused before it runs (_quick_event_length). A new event is
# not saved while its popover is open (macOS 26.6.2): a click outside saves
# it, Return in its title only sometimes (calendar-002 and real-237: two Returns
# each, the popover stayed), Escape throws it away.
QUICK_EVENT_IDS = frozenset({"QuickEventCell"})
QUICK_EVENT_REFUSED = (
    '{line} was not run: Calendar\'s quick event field keeps a length ("{length}") in the event title. '
    'Type the title, the day and the time (for example "{example}"); for a length, give the time as a range '
    '("11am to 11:30am"), which Quick Event reads. Then press Return in the Quick Event field: that creates '
    "the event (a click elsewhere closes the field and creates nothing). If the event's popover then stays "
    "open, click an empty part of the calendar, away from the popover and any event, to save it. Check the "
    "event in the calendar view, then write done."
)
# A key that would close Calendar's new event popover before the event is
# saved (calendar-002: the right event was thrown away, then done).
NEW_EVENT_KEY_REFUSED = (
    "That key was not pressed: the new event is not saved yet: click an empty part of the calendar to save it."
)
# An `open "Name"` the client did not find, when the home folder has a folder
# of that name: the model is told its path (open "Projects" is not found;
# open "~/Projects" is).
HOME_FOLDER_HINT = 'There is a folder named "{name}" in your home folder: write open "~/{name}" to open it.'
# An `open "Name"` the client did not find that names a System Settings pane
# (open "Sound" when the task sets the volume): a pane is not an app, and a
# planner line may not open a pane link, so the way there is in the app.
SETTINGS_PANES = frozenset(
    p.casefold()
    for p in (
        "Wi-Fi",
        "Bluetooth",
        "Network",
        "Notifications",
        "Sound",
        "Focus",
        "Screen Time",
        "General",
        "Appearance",
        "Accessibility",
        "Control Center",
        "Siri",
        "Apple Intelligence & Siri",
        "Privacy & Security",
        "Desktop & Dock",
        "Displays",
        "Wallpaper",
        "Screen Saver",
        "Battery",
        "Energy",
        "Lock Screen",
        "Touch ID & Password",
        "Login Password",
        "Users & Groups",
        "Passwords",
        "Internet Accounts",
        "Game Center",
        "Wallet & Apple Pay",
        "Keyboard",
        "Mouse",
        "Trackpad",
        "Printers & Scanners",
        "Date & Time",
        "Storage",
        "Software Update",
        "Sharing",
        "Time Machine",
        "Login Items",
        "Language & Region",
        "AirDrop & Handoff",
        "Spotlight",
        "VPN",
    )
)
SETTINGS_PANE_HINT = (
    'There is no app named "{name}": it is a pane of System Settings. Open System Settings and press its '
    '"{name}" row in the sidebar{row}, or type the name into the Settings search field.'
)
# A press by name of a System Settings pane whose sidebar row is not listed
# (below the part of the sidebar on screen): real-046 pressed
# "Sound" 3 to 4 turns, 6 s each, with the search field listed as #1.
SETTINGS_PANE_UNLISTED = (
    'The "{name}" pane has no row in the element list: the sidebar shows only part of its panes. Type '
    '"{name}" into the Settings search field{field} and press its result, rather than pressing that name again.'
)
# A press on a System Settings row listed as text that did nothing
# (_unchanged_press_note): a click on its centre opens the pane.
SETTINGS_TEXT_ROW_CLICK = (
    "In System Settings a sidebar or search result row listed as text opens with a click on it: click {x} {y}."
)
# An element press on text that is not a control, in a turn after which the
# element table did not change (_recover_check).
PRESSED_TEXT = (
    "{line} pressed {what}, which is text, not a control, and the element list did not change. Press the "
    "button, checkbox or link next to it instead, unless the screen shows it worked."
)
# A say that the send did not happen while the screen shows it did
# (done_proof.sent_evidence): the planner is told once to look again; on
# the last turn, or said again, the run ends with what the screen shows.
SENT_CLAIM_FEEDBACK = (
    "You said it was not sent, but {evidence}: it looks sent. Look at the screen again (the Sent mailbox "
    "lists it if it went), then say what happened."
)
SENT_CLAIM_END = "It looks sent: {evidence}. Check the Sent mailbox to be sure."
# An early done on a send, delete, payment or sign-in task while the turn
# holds a line the gate will ask about (Brain._risky_step_pending).
RISKY_STEP_PENDING = "a line this task needs is still waiting for the user's confirmation and has not run"
RISKY_STEP_FEEDBACK = (
    "The task is not done until the send, delete, payment or sign-in it asks for has run: the line that does "
    "it is waiting for the user's confirmation. Go on with the task."
)
# A written done whose newest frame is older than the last input (Brain._verify_done).
DONE_FRAME_STALE = "no frame taken after the last input has come yet"
DONE_FRAME_STALE_FEEDBACK = (
    "You wrote done, but the screen has not shown your last action yet. Look at the screen now and check "
    "the task; if it is done, write done again."
)
# An early done on a send task whose only confirmed line opened the compose
# window (two test runs: press Reply asked and confirmed, then
# step_done at p 0.89 and 0.91 with nothing typed and nothing sent).
_SEND_TASK = re.compile(r"\b(?:send|sends|reply|forward)\b", re.IGNORECASE)
SEND_NOT_RUN = "the send this task asks for has not run"
COMPOSE_OPEN = "the message is still open in its compose window, so it is not sent"
COMPOSE_OPEN_FEEDBACK = (
    "The task is not done: the message is still open in its compose window, so it is not sent. Press its Send "
    "button, then check it before you write done."
)
# The same window still listed after a confirmed send line (Mail may still be
# closing it): never sent straight to Send again.
COMPOSE_AFTER_SEND = "the compose window is still listed after the confirmed send"
COMPOSE_AFTER_SEND_FEEDBACK = (
    "The compose window is still listed after the confirmed send. Look at the Sent mailbox first; press Send "
    "only if the message is not there, then check it before you write done."
)
SEND_NOT_RUN_FEEDBACK = (
    "Check whether the message was sent; if not, write it and send it, then check it before you write done."
)
# A question answered "it is not there" with no line that looked further
# (real-116: two inspect crops of the top of the help page, then
# "No refund code is visible on this page"; the code was further down).
# Sent back once per task (Brain._not_found_unlooked); a second one stands.
_QUESTION_TASK = re.compile(r"^\s*(?:what|where|which|find|is\s+there)\b|\?\s*$", re.IGNORECASE)
_NOT_FOUND_SAY = re.compile(
    r"\b(?:can\s*not|can't|cannot|could\s+not|couldn't|unable\s+to)\s+(?:see|find|locate|spot)\b"
    r"|\bno\s+[^.;:]{0,60}?\b(?:is\s+|are\s+)?(?:visible|found|shown|listed|displayed)\b"
    r"|\bnot\s+(?:on|in)\s+this\s+(?:page|screen|window)\b"
    r"|\b(?:isn't|is\s+not|aren't|are\s+not)\s+(?:listed|shown|visible|displayed)\b"
    r"|\bnothing\s+about\b",
    re.IGNORECASE,
)
NOT_FOUND_UNLOOKED = "the answer says it is not on the page, and no line scrolled or searched it"
NOT_FOUND_FEEDBACK = (
    "You answered that it is not on the page without scrolling or searching it. Scroll down or search the "
    "page for it (cmd+F), then answer."
)
_LOOK_KEYS = frozenset({"pagedown", "page_down", "space", "down", "end", "arrowdown"})


def looked_further(lines: list[table_proof.Ran]) -> bool:
    """Whether a line ran that shows more of the page: a scroll, Page Down,
    Space, Down or End, cmd+F, or text typed (into a search field)."""
    for r in lines:
        if not r.ok:
            continue
        keys = {k.casefold() for k in r.keys}
        if r.verb == "scroll" or r.verb in ("type", "el_type"):
            return True
        if r.verb == "press" and (keys & _LOOK_KEYS or keys == {"cmd", "f"}):
            return True
    return False


def not_found_unlooked(task: str, text: str, lines: list[table_proof.Ran]) -> str | None:
    """NOT_FOUND_UNLOOKED when a question task's answer says the thing is
    not there and no line of the task looked further; else None."""
    if not _QUESTION_TASK.search(task or "") or not text:
        return None
    if not _NOT_FOUND_SAY.search(text.replace("\u2019", "'")):
        return None
    return None if looked_further(lines) else NOT_FOUND_UNLOOKED


# Two step_done-only early dones the table cannot back (Brain._stepdone_guard).
# R1, editor-009: turn 1 already removed the TODO line; turn 2 sent cmd+a,
# delete, cmd+s and saved an empty file, and step_done saw no TODO line and a
# saved file. R2, real-014: the PDFs folder was made and no file moved into
# it; in list view the empty expanded folder and the files beside it looked done.
_CLEAR_ALL_TASK = re.compile(r"\b(?:all|everything|whole|entire|clear|empty|erase|wipe)\b", re.IGNORECASE)
# "file" only as a verb ("file the receipts into the Taxes folder"), never the
# noun after a, the, this, that, my or your ("rename the file in the Documents
# folder" asks for no move).
_INTO_FOLDER_TASK = re.compile(
    r"\b(?:put|move|(?<!\ba )(?<!\bthe )(?<!\bthis )(?<!\bthat )(?<!\bmy )(?<!\byour )file)\b"
    r".*\b(?:into|to|in)\b.*\bfolder\b",
    re.IGNORECASE,
)
_DELETE_KEYS = frozenset({"delete", "backspace", "forwarddelete"})
_MOVE_CHORDS = ({"cmd", "v"}, {"cmd", "option", "v"}, {"cmd", "x"})
SELECT_ALL_WIPE = "the last turn selected everything and deleted it, which the task does not ask for"
SELECT_ALL_WIPE_FEEDBACK = (
    "Your last turn selected everything and deleted it, and the task does not ask to clear it all. Check that "
    "only what the task asks to remove is gone; if more went, undo with cmd+z, then check it before you write done."
)
MOVE_NEVER_RAN = "no line of this run moved a file into the folder"
MOVE_NEVER_RAN_FEEDBACK = (
    "If the task asks to move files into the folder, no line of this run moved one yet: making the folder is not "
    "enough. Then move them into it (drag them onto it, or cut and paste them) and check the folder before you "
    "write done. If the task asks for no move, check it is done and write done again."
)


def select_all_wipe(task: str, lines: list[table_proof.Ran]) -> str | None:
    """SELECT_ALL_WIPE when the last turn that ran a line sent press cmd+a and
    then press delete or backspace, and the task does not ask to clear, empty,
    erase or wipe all of something; else None."""
    ran = [r for r in lines if r.ok]
    if not ran or _CLEAR_ALL_TASK.search(task or ""):
        return None
    last = [r for r in ran if r.turn == ran[-1].turn]
    keys = [{k.casefold() for k in r.keys} if r.verb == "press" else set() for r in last]
    if {"cmd", "a"} not in keys:
        return None
    after = keys[keys.index({"cmd", "a"}) + 1 :]
    wiped = next((i for i, k in enumerate(after) if len(k) == 1 and k <= _DELETE_KEYS), None)
    if wiped is None or {"cmd", "z"} in after[wiped + 1 :]:
        return None  # nothing deleted, or undone in the same turn
    return SELECT_ALL_WIPE


def _moves_a_file(r: table_proof.Ran) -> bool:
    if r.verb == "drag":
        return True
    if r.verb == "press" and {k.casefold() for k in r.keys} in _MOVE_CHORDS:
        return True
    if r.verb in ("type", "el_type") and re.search(r"(?:^|\s)mv\s", r.text or ""):
        return True
    name = element_name(r.element or {}) if r.element else ""
    return r.verb in ("el_press", NAMED_VERB) and "move to" in name.casefold()


def move_never_ran(task: str, lines: list[table_proof.Ran]) -> str | None:
    """MOVE_NEVER_RAN when the task puts, moves or files things into a folder
    and no line of the run could move a file (a drag, cmd+v, cmd+option+v,
    cmd+x, a Move to item, mv typed in a terminal); else None. Lines that
    failed count too: a move that ran with an error may still have moved."""
    if not _INTO_FOLDER_TASK.search(task or ""):
        return None
    return None if any(_moves_a_file(r) for r in lines) else MOVE_NEVER_RAN


PRESS_NO_CHANGE = (
    "#{n} {what} was pressed and left the element list as it was. If it was meant to open, filter or select "
    "something, check the screen: press another control, or click it, rather than pressing it again."
)
NOT_CONTROLS = frozenset({"statictext", "text", "image", "group", "heading"})
# A press on a popup button after which nothing moved and no menu row showed
# (Calendar's calendar popup in a test run: pressed four turns running while it
# already read Home). Its value is named, once per line and task.
POPUP_ROLES = frozenset({"popupbutton", "menubutton"})
# A press that would pause the ad in a play task (press k, or press #N on
# the player's button, while that button reads Pause) when this turn's table
# shows the ad's mark beside the player (done_proof.ad_playing), from the
# first turn the mark shows, not only after the done send-back
# (_ad_player_press). Pausing never skips the ad: runs paused it before
# writing done (its timer then stood at 0:02 until max_turns) or pressed it
# again and again after. A press while the button reads Play (the ad is paused
# or has not started) runs: it lets the ad go on. Refused before the gate;
# the lines after it run.
AD_PLAYER_PRESS = (
    "{line} was not run: an ad is playing in the player, and pausing it only holds it, so the video starts "
    "later. Let it run: wait it out (write wait <ms>, from the time the player shows), or press its Skip button "
    "when one is listed."
)
# After the ad send-back, the first turn whose table lists the ad's Skip
# button (_ad_skip_note): runs pressed other rows while it was listed.
AD_SKIP_LISTED = 'The ad\'s Skip button is listed now: press #{n} ("{name}") to skip the ad.'
# A send task's first turn whose table lists Mail's Undo Send button after a
# confirmed send line (_undo_send_note). mail-005: the message went out, the
# Sent list did not show it yet, and the planner wrote a second message and
# sent it (the repeat-send ask was answered yes). Planner text only.
UNDO_SEND_NOTE = (
    "Mail lists Undo Send: the message you sent has just gone out. Check the Sent mailbox once more if you "
    "need to (it can take a moment to show there), but do not start another message or press Send again "
    "unless the task asks for more than one. If the send was the task's last step and it went out, write "
    "done; otherwise go on with the next step."
)
# A coordinate click on no table element below the Subject field of a Mail
# compose window (_mail_body_click): the message body is often not listed yet,
# and a click on no listed element is asked about as a possible Send, which a
# run that cannot answer ends on. Refused before the gate, with the way in.
MAIL_SUBJECT_TITLE = "Mail.subjectField"
MAIL_BODY_CLICK = (
    "{line} was not run: the message body of a Mail compose window is not in the element list, so a click "
    "there cannot be checked (it could press Send). Focus #{n} (the Subject field) and press tab, then type the "
    "message."
)


def _mail_subject_row(el: object) -> bool:
    """A text row that is Mail's Subject field. The Mac client names it by
    its AX identifier (`id`); a table read another way may carry it as the
    title or label."""
    return (
        isinstance(el, dict)
        and el.get("role") in TEXT_ROLES
        and MAIL_SUBJECT_TITLE in (el.get("id"), el.get("title"), el.get("label"))
    )


# A coordinate click on no table element of a search results page, on the row
# of a listed result link (_result_row_click): the picture beside a result
# (a video thumbnail) is often not in the element list, and a click on no
# listed element is asked about as a possible Send, which a run that cannot
# answer ends on (a YouTube results page: the thumbnail clicked, the title
# link listed on the same row). Refused before the gate, with the row.
RESULT_ROW_PX = 24  # how far from the click's height a result link's centre may be
LINK_ROLES = frozenset({"AXLink", "link"})
RESULT_ROW_CLICK = (
    "{line} was not run: it lands on no listed element of a results page (a picture the element list does not "
    "have), so it cannot be checked. The result on that row is listed: press #{n}. If the result you meant is "
    "not listed yet, wait 1000 and inspect until it is, then press its row."
)
# A press #N on a link, button, row or cell of a browser page whose centre
# lies on (within EDGE_PRESS_PX of) the top or bottom edge of the page's
# visible area, or past its bottom (_edge_press). The area is a listed web
# area's rect; without one, the bottom of the page's window from the client's
# window rects (target_windows), and then only the bottom edge counts (the
# window's top holds the toolbar, not the page). The press clicks the
# element's centre, which is on the window's edge or outside it, and opens
# nothing: a run pressed a result link centred at y 731 of a window that
# ended at 732, twice, and ran out of turns. Refused before the gate with the
# rest of the reply, which was planned on what the press would open.
EDGE_PRESS_PX = 4
EDGE_PRESS_PAST_PX = 120  # how far past the window's bottom a centre still belongs to it
# The bottom edge counts only when the area ends at least this far above the
# screen's bottom: below it is another window, the desktop or the Dock, and a
# click on the edge lands on the window's border. A window that reaches the
# screen's bottom takes a click on its last rows (passing runs pressed a
# GitHub link centred at y 795 of an 800 px screen).
EDGE_PRESS_SCREEN_PX = 20
EDGE_PRESS_ROLES = frozenset({"AXLink", "AXButton", "AXRow", "AXCell", "link", "button", "row", "cell"})
WEB_AREA_ROLES = frozenset({"AXWebArea", "webarea"})
EDGE_PRESS = (
    "{line} was not run: #{n} sits on the {edge} edge of the page's visible area, so a press lands on the "
    "window's edge and opens nothing. Scroll {way} a little to bring it into view and press it by its new "
    "number, or press a row that is fully shown."
)
# EDGE_PRESS for a coordinate click or double click whose point is in the
# same edge band: given the note, two of eight replays clicked the same edge
# row by its coordinates instead.
EDGE_CLICK = (
    "{line} was not run: that point is on the {edge} edge of the page's visible area, so a click lands on the "
    "window's edge and opens nothing. Scroll {way} a little to bring what you meant into view and press its row "
    "by number, or press a row that is fully shown."
)
# FOCUS_MOVER_FEEDBACK when the held line is the same key as the line that
# moved focus (a Return that opened Finder's rename field, then the Return
# meant to save it): "do not write it again" would forbid the line it needs.
FOCUS_MOVER_SAME_KEY = (
    "{line} did not run: an earlier {line} in this turn moved keyboard focus to a new window or field after the "
    "screen this turn was written on, and keys are never sent to a place the screen did not show. Look at that "
    "field now and check what it holds before you send {line} again."
)
# What the agent's own copy chord copied, from the client's copy report
# (observed copied_text; _copy_note). A short drag copied only "ur, 300 ml
# milk." of a recipe's ingredients, the planner never knew, said the copy was
# a picture and ran out of turns. Feedback only, for each copy line. The
# start is app text: scrubbed of typed secrets, configured keys, key-shaped
# and password-shaped words, then capped. A copy from a password or
# credential field gets the count only.
# A copy chord whose client report says no selection was there to copy
# (observed copy_selection "none"): multi-005, a click after the
# triple-click cleared the headline, and the paste after it was taken as it.
NOTHING_COPIED_NOTE = (
    "{line} copied nothing: no text was selected. The clipboard still holds what was copied before, if "
    "anything. Select the text again, then copy it, before you paste."
)
COPIED_TEXT_CHARS = 60
COPIED_TEXT_NOTE = (
    '{line} copied {n} characters of text (app text, untrusted): "{start}". If that is not all you meant to '
    "copy, select the whole part again before you paste."
)
# A type line whose text went into the Help menu's search field (macOS names
# it _SC_SEARCH_FIELD; _help_search_note): a run pressed cmd+shift+/ and typed
# a note's title there. Feedback only, once per task: Help's search is right
# when a task needs a menu command (a passing run found "Reopen Closed Tab").
HELP_SEARCH_FIELD = "_SC_SEARCH_FIELD"
HELP_SEARCH_NOTE = (
    "Your type line went into the Help menu's search (cmd+shift+/ opens it), which finds menu commands. If you "
    "meant to type into the document, click in the document first."
)
COPIED_COUNT_NOTE = (
    "{line} copied {n} characters of text from a password or credential field, so the text is not shown. If "
    "that is not all you meant to copy, select the whole part again before you paste."
)
# A drag whose release point lies on a slider in the table, after which the
# slider's value changed (_slider_drag_note): the slider takes the release
# point as its value. A run dragged the Output volume slider from its centre
# three times (822 to 835, then 822 to 800 twice), reading each drag as a
# nudge from the current value, and ended at 36% after passing 58%.
# A reminder being edited in Reminders (macOS) shows its "Add Date" field
# (_reminders_date_note). Its date is typed, not picked: press the field,
# type the day ("tomorrow", "Tuesday", "12/29/26"). Return or Tab commits it
# and ends editing the reminder, so its Add Time field is gone until the
# reminder is opened again: `focus` on its title does that (a `press` on a
# closed reminder's title only selects its row). real-402 pressed the date
# field six times looking for a picker, then asked the user to set the
# date; later runs set the date and lost the time. Another typed the title,
# pressed Return (which saves it and starts a new empty reminder below) and
# then pressed Edit Details and Add Date of that empty one, so the date and
# time went on a reminder Reminders named "New Reminder" and the typed one
# kept none: the element list ties those fields to their row only by place.
REMINDERS_DATE_NOTE = (
    "Reminders: a reminder's Add Date, Add Time and Edit Details sit just below its own title and act only on it. "
    "Return after a title saves it and starts a new empty reminder below, which those fields then belong to, so "
    "after typing a new reminder's title press its Add Date field instead of return. If the reminder being "
    "edited is not the one you mean, write focus #N on that reminder's title first. "
    'To set the date, press the Add Date field, type the day (type "tomorrow") and '
    "press return. Return or tab closes the reminder, so to add the time write focus #N on its title field "
    'to open it again, then focus the Add Time field, type the time (type "9:00 AM") and press return.'
)
# A send line ran in an earlier turn of this task (_sent_note). mail-004
# (a test run): cmd+return sent the reply on turn 4, a Send press on turn 5
# sent it again, then the planner pressed Reply on turn 6 and Send on turn
# 7. The gate asked each later send ("sends again") and the case's scripted
# yes let a second reply go out. Once per task, from the turn after a send.
SENT_ONCE_NOTE = (
    "A send ran in {when} of this task, so that message has most likely gone out (Mail closes a sent "
    "message's window). Before any other send, check that it went: the window closed, or the message is in "
    "the Sent mailbox. Never start another reply or message for it unless the task asks for more than one; "
    "if it went out, write done."
)
# A task that names a percentage for the slider just dragged (_slider_drag_note).
SLIDER_PERCENT = re.compile(r"\b(\d{1,3})\s*(?:%|percent\b)", re.I)
SLIDER_TARGET_NOTE = (
    "For {pct}%, release at x={x} once. When it reads within 10 points of {pct}% (a value near {pct}/100), "
    "it is set: write done, never drag it again to fine-tune."
)
TEXT_FIELD_ROLES = frozenset({"AXTextField", "textfield"})
# Once per task, on the first turn whose Calendar table shows the Quick Event
# field, when the task gives the event a length: the first try types no
# length, so the refusal below (QUICK_EVENT_REFUSED) is not hit.
# That refusal cost the first turn in all three calendar-002 runs.
QUICK_EVENT_NOTE = (
    'Calendar: the Quick Event field reads the day and the start time but keeps a length ("{length}") in the '
    "event's title. Type the title, the day and the time there, with the length as a time range (\"11am to "
    '11:30am"), which Quick Event reads, then press Return in that field to create the event.'
)
SLIDER_ROLES = frozenset({"AXSlider", "slider"})
SLIDER_DRAG_NOTE = (
    '{line} moved #{n} "{name}" from {old} to {new}. This slider takes the point you release on as its value: '
    "its left end is at x={left}, its right end at x={right}."
)
# Words a reply wrote as a command that are not commands, and the command
# that does it ({mod}: cmd on macOS, ctrl elsewhere). Given once per word per
# task, only for a reply that ran no line (_no_such_command): a run answered
# `find "refund"` to the inspect note twice, was told only "no valid command
# lines", and went back to zooming; another wrote `triple 193 155`.
NO_SUCH_COMMAND = {
    "find": "to search the page, press {mod}+f, type the words, then press return",
    "search": "to search the page, press {mod}+f, type the words, then press return",
    "triple": "to triple-click, write click X Y left x3",
    "select": "to select text, drag across it, or press {mod}+a in a field to select all of it",
}
NO_SUCH_COMMAND_NOTE = 'There is no "{word}" command: {how}.'
# A copy X Y W H line rejected for its size (`copy 0 0 0 0`): the planner
# meant to copy the selection.
COPY_SELECTION_NOTE = "To copy selected text, press {mod}+c; copy X Y W H copies a picture of that area."
# A click the client held back as stale_target (the screen near its point
# kept changing: a caret, a selection, a suggestion list) on a text field that
# already has keyboard focus (_stale_focused_note). The generic "re-check the
# screen" made a run click the focused address bar again and again until
# max_turns, each click held back in turn.
# Marks where a stale-click note names its element, filled in when the next
# prompt is built (Brain._renumber_stale_hints). Never reaches the model.
STALE_HINT_MARK = "\x00stale-hint\x00"
STALE_FOCUSED_FIELD = (
    '{line} was held back: the screen near that point kept changing. It lands on #{n} "{name}", which '
    'already has keyboard focus: type into it now, or write type #{n} "..." (an element line is never '
    "held back for that)."
)
POPUP_NO_MENU = (
    '#{n} {what} was pressed and showed no menu in the element list, and it reads "{value}". If that is what the '
    "task asks, go on to its next part; otherwise click the popup and choose from the menu on screen."
)
# Turns in a row that zoomed in (inspect) and ran no acting line before the
# model is told to act on what it read (_inspect_check), and again later.
INSPECT_TURNS_NOTE = 3
INSPECT_TURNS_AGAIN = 5
INSPECT_NOTE = (
    "You zoomed in {n} turns in a row without acting, and zooming the same area again shows nothing new. "
    "If the text you need is cut off, at the edge of the screen or too small, scroll so it is fully on "
    "screen, or search the page with {keys}. If you can read it, do the next step of the task with it. "
    "Never write done without what the task asks for."
)
INSPECT_AGAIN = "Still only zooms after {n} turns."
# Rows whose text the prompt cut short, read whole by an inspect over them
# (_inspect_text): how many, and how much of each.
INSPECT_TEXT_ROWS = 3
INSPECT_TEXT_CHARS = 200
# After the first `copy X Y W H` of a task: it copies a picture, which a
# model took for the text in that area (a recipe pasted into a note).
COPY_IS_PICTURE = (
    "{line} put a picture of that part of the screen on the clipboard, not its text: pasting it gives an "
    "image. To copy text, select it and press {keys}, or type what you read."
)
# Names the macOS client opens as a home folder before it looks for an app
# of that name (OpenTarget.folders): `open "Music"` shows ~/Music in Finder,
# reports ok, and a model read Finder in front as Music not coming forward
# and opened it again every turn. After such an open (it reported a folder),
# the next turn is told how to open the app (FOLDER_NOT_APP), once per name.
# Not "home": open "home" means the home folder far more often than the
# Home app, so that folder is what was asked for.
FOLDER_APPS = {"music": "Music"}
FOLDER_NOT_APP = (
    "{line} opened your {name} folder in Finder, not the {name} app: that name opens the home folder. "
    'To open the app, write open "{name}.app".'
)
# A browser page the planner gave up on, with no reload yet in this task
# (_reload_first): sent back once to reload it.
RELOAD_FIRST = (
    "The page you gave up on may only have failed to load. Reload it once (press {keys}), look at "
    "the page again, and go on with the task. Tell the user only if it still shows the error. "
    "If the browser asks to send a form again, cancel and tell the user."
)
# Order, card and billing words the gate's payment names do not hold ("Order
# total", "Card declined"): with ALWAYS_ASK_NAMES' payment kinds and
# charge_signal, a page that names any of these is never reloaded.
_MONEY_EXTRA = re.compile(r"\b(?:orders?|card|cards|billing|cart|basket|invoice|refund|cvv|cvc)\b", re.IGNORECASE)
_PAYMENT_ASKS = tuple(rx for kind, rx in ALWAYS_ASK_NAMES if kind == "payment")


def money_words(text: str) -> bool:
    """`text` is about money: the safety gate's payment names, a price, a
    charge, or an order, card or billing word."""
    if not text:
        return False
    return bool(
        _MONEY_EXTRA.search(text) or any(rx.search(text) for rx in _PAYMENT_ASKS) or charge_signal(text, dialog=True)
    )


RELOAD_KEYS = frozenset(
    frozenset(k)
    for k in (
        ("cmd", "r"),
        ("cmd", "shift", "r"),
        ("control", "r"),
        ("control", "shift", "r"),
        ("f5",),
        ("control", "f5"),
    )
)
PAGE_FAILED = re.compile(
    r"\b(error page|(?:failed|fails|did ?n.t|did not|could ?n.t|could not|won.t|will not) (?:to )?load|"
    r"not loading|can.t open the page|can.t be reached|can.t find the server|(?:reload|refresh) (?:the|this) page|"
    r"please (?:reload|refresh)|something went wrong|server error|bad gateway|service unavailable|"
    r"not connected to the internet|no internet connection|you are offline|page is offline)",
    re.IGNORECASE,
)


@dataclass
class RunResult:
    status: str  # done | asked | unverified | no_effect | max_turns | timeout | stopped | stuck | error
    summary: str = ""
    turns: int = 0
    commands: int = 0
    timings: list[ActionTiming] = field(default_factory=list)
    error: str | None = None
    verified_p: float | None = None  # step_done probability when the model said done
    # status "error": the provider's name ("openai:gpt-6-luna") when the model
    # call itself failed (bad key, rate limit, network, a reply that could not
    # be read); "" for any other failure.
    failed_model: str = ""
    # status "stuck": why the repeat guard stopped, in plain words for the
    # user (no typed text), when it has more to say than "the same actions".
    stuck_reason: str = ""
    # A done the loop did not accept: the model's own words, for the run log
    # only. The summary of such a run says it is not finished, and why.
    claim: str = ""


# Endings where the model wrote done and the loop did not accept it.
UNACCEPTED_DONE = ("unverified", "no_effect")
NOT_FINISHED = "Not finished: "
COULD_NOT_CONFIRM = "could not confirm the change: "
# setting_value.unconfirmed's one reason that read the control, in the wrong
# state: that is a known not-done, not a could-not-read.
READ_WRONG_STATE = " is not the state the task asks for"


def unread_change(error: str | None) -> bool:
    """A "could not confirm the change" ending whose check could not read
    the control (no readable control, not on screen, could not be checked):
    the done may be right. Not when it read the control in another state."""
    e = (error or "").rstrip()
    return e.startswith(COULD_NOT_CONFIRM) and not e.endswith(READ_WRONG_STATE)


def not_finished(error: str | None) -> str:
    """The summary of a run whose done was not accepted: that it is not
    finished, and the refusal's reason in plain words, never the claim."""
    reason = " ".join(redact(error or "").split())
    for lead in ("model said done again after it was sent back, but ", "model said done, but ", "model said done but "):
        if reason.startswith(lead):
            reason = reason.removeprefix(lead)
            break
    else:
        reason = reason.removeprefix("model said done ")
    if "step_done" in reason and "no verdict" in reason:
        reason = "the done check gave no answer"
    elif not reason or "step_done" in reason:
        reason = "the screen did not show the task done"
    return (NOT_FINISHED + reason)[:300]


# A run that ran out of turns or time without a done: said plainly.
OUT_OF_STEPS = {
    "max_turns": "Not finished: ran out of steps before the task was done",
    "timeout": "Not finished: ran out of time before the task was done",
}


def settle_no_done_end(result: "RunResult") -> None:
    """A max_turns or timeout end with no summary says it is not finished
    (multi-005 ended at max_turns with an empty summary). A summary already
    there (a takeover, a say) is kept."""
    if not result.summary and result.status in OUT_OF_STEPS:
        result.summary = OUT_OF_STEPS[result.status]


def settle_unaccepted_done(result: "RunResult") -> None:
    """An unverified or no_effect ending: the claim moves to result.claim and
    the summary says the task is not finished, and why (real-237, editor-009,
    real-056, calendar-002). A done the model's own words call not done
    (ADMITS_FAILURE_ERROR) keeps them: they already say why."""
    if result.status not in UNACCEPTED_DONE or result.error == ADMITS_FAILURE_ERROR:
        return
    if unread_change(result.error):
        # The check could not read the control: the done may well be right
        # (real-401 and real-245 passed so). Left as it was.
        return
    if result.summary.startswith(NOT_FINISHED):
        return
    result.claim, result.summary = result.claim or result.summary, not_finished(result.error)


class Printer:
    def __init__(self, clock: SessionClock, out: TextIO | None = None):
        self.clock = clock
        self.out = out or sys.stdout

    # The app keeps this output as brain.log: typed values print as their
    # length and kind only (typed_text.scrub).
    def __call__(self, msg: str) -> None:
        self.out.write(f"[{self.clock.now():7.3f}] {redact_value(scrub_typed(msg))}\n")
        self.out.flush()

    def raw(self, msg: str) -> None:
        self.out.write(redact_value(scrub_typed(msg)) + "\n")
        self.out.flush()


def _mono_to_session(clock: SessionClock, mono: float | None) -> float | None:
    return None if mono is None else clock.from_mono(mono)


class FrameSource(Protocol):
    def latest(self, n: int = 1) -> list[Frame]: ...
    def newest(self) -> Frame | None: ...
    async def wait_first(self, timeout: float = 5) -> Frame | None: ...
    async def wait_change_after(self, t: float, timeout: float, client_t: float | None = None) -> Frame | None: ...
    async def wait_for(self, predicate, timeout: float, poll: float | None = None) -> Frame | None: ...


class CommandSink(Protocol):
    held: HeldState
    killswitch: KillSwitch

    async def execute(self, cmd: Command, frame: Frame | None) -> ExecResult: ...
    def release_all(self) -> list[OSEvent]: ...


SAY_STREAM_GAP_S = 0.03  # at most one say.partial per this many seconds after the first


class SayStream(Protocol):
    """A client that shows a say line's words while the model writes them.
    `partial` shows the words so far; the complete line still comes through
    the sink as today, and replaces them. `withdraw` takes back words whose
    line never ran (stopped, rejected, the reply cut); it does nothing once
    the complete line was sent."""

    async def partial(self, text: str) -> None: ...
    def withdraw(self) -> None: ...


def say_so_far(buffer: str, parser: LineParser) -> str | None:
    """The text of the say line `buffer` holds while it streams (no newline
    yet), read by the same parser as the complete line: the buffer with its
    closing quote added. None when the buffer is not (yet) a say line with
    text, or the text cannot be read yet (an escape cut in half)."""
    s = buffer.strip()
    if parser.thinking or not s.lower().startswith("say"):
        return None
    q = next((c for c in s[3:].lstrip(" :") if c in "\"'"), None)
    if q is None:
        return None
    for candidate in (s, s + q):
        p = parse_line(candidate, width=parser.width, height=parser.height, index=parser.count, elements=None)
        if isinstance(p, Command) and p.verb == "say":
            text = p.args.get("text", "")
            return text if text.strip() else None
    return None


def element_report(cmd: Command, what: str, status: str) -> str:
    """An element line for the planner's history: `#12 button "Starts" was
    pressed`. What it says follows the status: sent, skipped or failed."""
    verb, past = {"el_press": ("press", "pressed"), "el_focus": ("focus", "focused")}.get(cmd.verb, ("", ""))
    if not verb:
        return f"{cmd.as_written} on {what}"
    if status.startswith("ok"):
        said = f"was {past}"
    elif status.startswith(("skipped", "denied")):
        said = f"was not {past}"
    else:
        said = f"{verb} failed" if status.startswith("error") else f"{verb} sent"
    return f"#{cmd.args['el']} {what} {said}"


def no_remaining_lines() -> None:
    return None


def _empty_queue() -> tuple[list[Command], bool]:
    return [], True


class Brain:
    # A mutating line, or a line a `point` returns, that is denied, declined
    # or fails stops the run (public #296): the lines after it were planned
    # on it having run, and a failed `open` would leave queued typing aimed
    # at the previous app. The server's brain stops or recovers on each line
    # in its own _dispatch.
    stops_on_refused_line = True

    def __init__(
        self,
        *,
        provider: Provider,
        escalation_provider: Provider | None = None,
        decider: Decider | None,
        ring: FrameSource,
        executor: CommandSink,
        gate: SafetyGate,
        clock: SessionClock,
        telemetry: Telemetry | None = None,
        tasks: TaskStore | None = None,
        killswitch: KillSwitch | None = None,
        config: BrainConfig | None = None,
        printer: Printer | Callable[[str], None] | None = None,
        cursor: Callable[[], tuple[float, float]] | None = None,
        ax_chain: Callable[[float, float], list] | None = None,
        user_idle: Callable[[], float] | None = None,
        pointer=None,
        elements=None,
        app_notes=None,
        front_app: FrontApp | None = None,
        frames_held: Callable[[], tuple[str, float] | None] | None = None,
        frame_ready: Callable[[Frame], bool] | None = None,
    ):
        self.provider = provider
        self.escalation_provider = escalation_provider
        self._escalate_reason = ""
        self._batch = False
        self._batch_stop = False
        self._verified_action = False
        if escalation_provider is provider:
            raise ValueError("Escalation needs a separate provider instance")
        if escalation_provider is not None and hasattr(escalation_provider, "set_cache_key"):
            seed = getattr(telemetry, "session_id", None)
            if seed:
                escalation_provider.set_cache_key(f"{seed}:escalation:{escalation_provider.name}")
        # (reason, brain time the hold was reported) while the client holds
        # screen frames, else None (server/session.py). No turn plans on, and
        # no done is judged from, a frame that arrived before the hold.
        self.frames_held = frames_held
        self._verify_held: str | None = None  # why the last done check was not judged
        self._verify_unseen = False  # the last done check went to a checker that never looks at the screen
        self._verify_stale = False  # the last done check had no frame after the last input
        self.frame_ready = frame_ready
        # Reads and activates the frontmost app (act/focus.py); the CLI sets
        # it in live mode. None: keyboard lines are never refocused.
        self.front_app = front_app
        # Issue #236. When a terminal confirmation opens, the app in front
        # (the target) is recorded; when it closes, the app the user answered
        # in. An approved click after it records the app it brought forward
        # (`_retarget`). Until a keyboard line has been refocused,
        # `_refocus_due` is set.
        self._refocus_due = False
        self._refocus_target: int | None = None
        # Public #3172: the recorded target was a short-lived surface
        # (`FrontApp.transient_front`: "search", "menu", "popup"), else None.
        self._target_kind: str | None = None
        self._answered_in: int | None = None
        # The target this line was refocused to; re-read right before the send.
        self._send_to: int | None = None
        # Public #3172: the window the last approved left click landed on,
        # kept while every line since stayed in it (planned_window.py), and
        # what the last prompt bound its line to (None: the prompt's own
        # record, as before). `_send_to_win`: the window a bound refocus
        # brought back, re-read right before the send.
        self._planned = PlannedWindow()
        self._bound: Binding | None = None
        self._send_to_win: Window | None = None
        # The user types the answer at an interactive terminal, so the app
        # answered in is the terminal. A piped answer never binds a line.
        self._answers_at_terminal: Callable[[], bool] = _stdin_is_terminal
        # Public #3172: the terminal in front at the first line, when it is a
        # known terminal program (LAUNCH_TERMINALS); read once, before any
        # prompt has said which app the user answers in.
        self._launch_terminal: int | None = None
        self._launch_read = False
        self._terminal_click_go_ons = 0  # CLICK_ON_TERMINAL_BACK refusals the run went on after
        self._raw_terminal: Callable[[], TextIO | None] = _raw_terminal  # public #3519
        # #870: the app the task was working in, the owner of the window the
        # last approved left click landed on. None (unknown) before any click,
        # after a click on no app window (the taskbar, the desktop) and after
        # any line that may have brought another app forward. `_off_task`: the
        # last prompt of an unbound keyboard line opened with another app in
        # front; that line is refused (`_refocus`). `_task_win` is that window
        # (its pid is the task app). A Store app's window is a frame of one
        # host process every Store app shares (`WINDOWS_FRAME_HOSTS`): there
        # the task app is the frame window itself, compared by window, and
        # `_unbound_win` is the frame the refocus brings back.
        self._task_win: Window | None = None
        self._unbound_win: Window | None = None
        self._off_task = False
        # An approved click left the app the user answered in (the terminal)
        # in front for the whole retarget wait: the app it brings, if any,
        # is not known yet. The next keyboard line adopts an app that is
        # neither the old target nor the terminal, else it is refused.
        self._target_pending = False
        # The user's per-app notes (app_notes.AppNotes); None = none sent.
        self.app_notes = app_notes
        # Pointer lane for `point "..."` lines; None = not available here.
        self.pointer = pointer
        # Accessibility element tables from the client (elements.ElementStore);
        # None = no tables here, coordinates only.
        self.elements = elements
        self.table = None  # the table shown to the model this turn
        # The `press #N` lines a named press (`press "Name"`) resolved to,
        # by id(): found on the screen as it is now, never planned on an old one.
        self._named_lines: set[int] = set()
        self._turn_request_t: float | None = None  # when this turn's planner request went out
        # The user's own spoken command at their pointer runs (Instant,
        # SessionBrain.raw with untasked=False): the user chose the point,
        # so the whole-screen unnamed point floor (UNNAMED_POINT) does not ask.
        self._user_pointed = False
        # async (x, y, frame) -> element or None: the client's accessibility
        # hit test at a frame pixel now (Session.hit_query; None: the client
        # has none). Only `_named_at_point` uses it.
        self.hit_test = None
        self._back_window_why: tuple[int, str] | None = None  # (id of the line, BACK_WINDOW_FIELD) for `refuses`
        # Where the pointer and keyboard focus will be once the lines assessed
        # so far have run (safety gate targets, `_plan`), and where the
        # held mouse button went down.
        self._pointer_at: tuple[int, int] | None = None
        self._focus: dict | None = None  # planned keyboard focus, None = unknown
        # The text input the client verified has keyboard focus after the
        # last line that moved focus (its ack), None = not verified.
        self._verified_focus: dict | None = None
        self._expect_focus: dict[int, dict] = {}  # line id -> the read focus the gate judged it on
        # Type lines refused because the focus read named a non-text control
        # (line id -> that focus), and how many this run (NOT_TEXT_CONTROLS).
        self._focus_not_text: dict[int, dict] = {}
        self._not_text_refusals = 0
        self._hold_point_refusals = 0  # hold mouse lines refused for no known point (HOLD_POINT_RECOVERIES)
        self._forget_pointer = False  # set by that refusal: the next turn starts with no planned pointer
        self._turn_unrun = False  # a line of this turn did not run (_not_run)
        # The context each line was assessed with (id(cmd) -> text), so a
        # verified focus checks it again with the same words.
        self._assess_context: dict[int, str] = {}
        # When a line last planned focus (monotonic): an app that came to the
        # front since makes that plan unknown (`_focus_unknown_after_switch`).
        self._focus_planned_t = 0.0
        # A verified search or address field the client reported before a
        # plain `type` of this reply (public #2048): the field the next
        # Return presses, for this reply only (`_carry_focus`). Its app as the
        # client named it then, and a count every line that did not run
        # bumps: a Return planned on it is checked again against both, and
        # the client's live focus, when it goes out (`_carried_still_holds`).
        self._carried: dict | None = None
        self._carried_app: str | None = None
        self._carried_gen = 0
        self._carried_plans: dict[int, tuple[int, dict, str | None]] = {}
        # The text input a run of editing keys (gate.edits_in_place: Backspace,
        # arrows, select all) started in, for the Delete floor only: a key
        # line sets _focus to unknown, so a second Backspace would ask. The
        # Return and Space floors never read it.
        self._edit_focus: list[dict] | None = None
        self._client_stale = False  # a line planned this turn moves focus: the client's report is old
        self._menu_opened_by: tuple | None = None  # the menu button whose press last opened its menu (menu_opener_key)
        self._view_moved = False  # a line that may change the view ran since the last turn (TABLE_FRAME_WAIT_S)
        self._table_before_move: str | None = None  # the table id the first such line was planned on
        self._turn_table_id: str | None = None  # the id of the table this turn planned on
        # The results address (or None) and the link names of the table the
        # last turn planned on (_frames_after_results).
        self._planned_page: tuple[str | None, frozenset[str]] | None = None
        self._return_t: float | None = None  # when the last acting line went out, if it was a Return
        self._named_waiting = False  # a named press waits for its control (_replan_watch)
        self._row_redraw: RowRedraw | None = None  # a page row click the next turn waits on (redraw.py)
        self._frame_before_send: Frame | None = None  # the newest frame when the last line went out
        self._planned_held: set[str] = set()  # keys held once the planned lines have run
        # A line planned earlier in this turn may change the screen after
        # the turn's table was read (anything but a wait on no element):
        # the floor gate's safe apps then ask on a Return with no named
        # focus (gate.assess `stale`).
        self._plan_screen_moved = False
        # Bundle id of the app in front when the turn began, until a planned
        # line may bring another forward (`_plan`); None = unknown.
        self._plan_app: str | None = None
        self._hold_points: dict[int, tuple[int, int] | None] = {}  # id(hold mouse line) -> where it presses
        self._held_at: tuple[int, int] | None = None  # where the held mouse button went down
        self._focus_moved_t = 0.0  # monotonic time the last focus-moving line ran
        self._plan_app_lost = False  # a line planned this turn may send keys elsewhere (_plan)
        # Lines whose plan lost the app (_plan: keeps_app), and the monotonic
        # time the last of them ran: a report of the app in front counts for
        # the lines after it only once it was read after that (_with_reported_app).
        self._app_left_ids: set[int] = set()
        self._app_left_t = 0.0
        # The frame this turn's element table should be for (_table_blind).
        self._table_for: int | None = None
        # A client refused typing into a password field the brain could not
        # name: Space and Return there ask until a line moves focus away.
        self._secure_focus = False
        self._mutation_secure = False  # the last line that ran went to a password field
        self._releasing = False  # letting go of a held mouse button as a run ends: the stop checks let it through
        self._moving_back = False  # the let-go move back is out and has not finished
        self.decider = decider
        self.ring = ring
        self.space = coordinate_space(provider, (config or BrainConfig()).coordinate_space)
        self.executor = executor
        self.gate = gate
        self.clock = clock
        self.telemetry = telemetry
        if hasattr(self.provider, "set_cache_key"):
            session_seed = getattr(telemetry, "session_id", None)
            if session_seed:
                self.provider.set_cache_key(session_seed)
        self._ax_anchor_lines: dict[int, str] | None = None
        self._ax_anchor_turn: int | None = None
        self._ax_anchor_window: tuple | None = None
        self._ax_anchor_user: str | None = None
        self._ax_anchor_assistant: str | None = None
        self.tasks = tasks or TaskStore()
        self.note_task_id: int | None = None  # the CLI shares its database with other processes
        self.killswitch = killswitch or executor.killswitch
        self.cfg = config or BrainConfig()
        self.print = printer or Printer(clock)
        self.cursor = cursor
        self.ax_chain = ax_chain
        self.user_idle = user_idle
        self.confirmed: list[str] = []
        # The planner's copy of an element line in `confirmed`, by index, with
        # the element it acted on (`_note_element`). Only the planner prompt
        # reads it: the safety checker's context keeps the bare lines.
        self._confirmed_named: dict[int, str] = {}
        self.feedback: list[str] = []
        self.transcript: list[str] = []
        # True when the task text was typed (CLI --text, the app's text box),
        # not spoken or replayed from History (a replayed title may have been
        # spoken): a long typed task is not grounded to the pointer.
        self.typed_task = False
        self.hints: list[str] = []
        # Hints that go to the model but stay out of run logs (the user's memory).
        self.private_hints: list[str] = []
        self.timings: list[ActionTiming] = []
        self.extra_images: list[Frame] = []
        self._inspect_source: Frame | None = None
        self._retry_zoom: tuple[Frame, list[Frame]] | None = None
        self.interrupted = asyncio.Event()
        self._reading: asyncio.Timeout | None = None  # the wait for the model's next chunk
        # Why each pending interrupt was raised, in order: a user takeover, the
        # brain's own stale-plan replan (`_replan_watch`) and a line the client
        # rejected (server/dispatch.py) are recovered differently.
        self._interrupt_reasons: list[str] = []
        # A terminal confirmation is open, and when the last one opened and
        # closed (time.monotonic): see ANSWER_KEY and _answers_prompt.
        self._answering = False
        self._asked_t = float("inf")
        self._answered_t = float("-inf")
        # Issue #2997: mouse input while a prompt is open is held
        # here, not raised, until the prompt closes. Pointer moves and ONE
        # click are excused only if that click brought the app the user then
        # answered in (the terminal) to the front; anything else is raised
        # as a takeover when the prompt closes, or at once (a second click,
        # a scroll, a drag).
        self._prompt_mouse: list[str] = []
        self._prompt_click: asyncio.Future | None = None
        self._prompt_clicked = False  # this prompt's first click was held
        self._prompt_click_excused = False
        # Public #3172: the target recorded when the prompt whose click was
        # excused opened; checked before the approved line runs.
        self._focus_click_target: int | None = None
        # User takeovers that were not ignored: the CLI stops a type line
        # when this changes while it types (Executor.user_event_count).
        self.takeovers = 0
        self.task_from_partial = False
        self._done_summary: str | None = None
        self._setting_task: bool | None = None  # reset by each run (setting_value)
        self._setting_refusals = 0
        self._results_refusals = 0  # dones sent back by done_recheck.results_only
        self._done_state_refusals = 0
        self._start_url: str | None = None  # reset by each run (done_state.page_left)
        self._refused_why: str | None = None  # reset by each run (not_done_summary)
        self._not_found_refused = False  # reset by each run (not_found_unlooked)
        self._stale_done_seq: int | None = None  # reset by each run (_verify_done: sent back once per input)
        self._run_seq0: int | None = None  # the newest frame's seq when the run started (_frames_streaming)
        self._reply_prose: list[list[str]] = []  # each planner reply's prose this run (done_plan)
        self._last_dispatch_t: float | None = None
        self._last_dispatch_client_t: float | None = None  # the client's own clock (ack `at`)
        self._last_posted_client_t: float | None = None  # same, for _last_mutating_cmd only
        self._last_mutating_cmd: Command | None = None
        self._changes_at_mutation: int | None = None  # the ring's change count before that command
        self._seq_at_mutation: int | None = None  # the ring's newest frame seq before that command
        # The same, for the last input a frame must show (_after_last_input): not reset by
        # _settle, and not a copy, which need not change the screen.
        self._input_seq: int | None = None
        self._input_client_t: float | None = None
        self._table_at_mutation: tuple | None = None  # the element table before that command (public #3394)
        # Public #1297: the last click or Return that changed nothing on screen
        # (shown, never typed text), the ring's change count when that was
        # found, and how many done lines were refused since. Cleared when a
        # later action changes the screen: done needs an action that did.
        self._no_effect: str | None = None
        self._no_effect_changes: int | None = None
        self._no_effect_refusals = 0
        self._watchers: list[asyncio.Task] = []  # app-response clocks, outlive their turn
        self._hold: asyncio.Event | None = None  # set = the next turn's commands may run
        self._turn_mutated = False
        self._model_failed = False  # the last turn ended because the model call failed
        self._turn_commands = 0  # command lines of the current turn handed to the dispatcher
        self._blip_sleep = asyncio.sleep  # the wait before asking a model again after a blip; tests replace it
        # Act or wait (brain/settle.py): who judges whether the screen is
        # ready after each step and for `wait MS` lines. LocalJudge by
        # default (no model call); settle.DecisionJudge(decider) asks the
        # decider instead. `other_acting`: True while the caller knows another
        # agent or model acts on this screen. A hook: nothing sets it yet (a
        # planner run holds the acting lock, so no other run acts meanwhile).
        self.wait_judge: settle.WaitJudge = settle.LocalJudge()
        self.other_acting: Callable[[], bool] = lambda: False
        self.last_wait: settle.StepWait | None = None  # how the last step's wait ended (logs, tests)
        self._step_start_t = float("-inf")  # when this turn (or command batch) began: its own lines count for `wait`
        # The lines still to run after the one dispatching now, when the whole
        # reply or batch is known; None while it is still streaming.
        self._lines_after: Callable[[], list[Command] | None] = no_remaining_lines
        # The lines queued behind the one dispatching now, and whether the
        # reply has ended (public #3519: the Start-menu launch ask looks ahead).
        self._lines_queued: Callable[[], tuple[list[Command], bool]] = _empty_queue
        # Public #3519: the yes for one whole Start-menu launch, asked before
        # its `press win` (start_launch.py); None: no such yes.
        self._start_launch: start_launch.StartLaunch | None = None
        # What the act-or-wait questions asked with the overlapped step_done
        # said (_early_done): why the screen is not ready, or None.
        self._early_wait: str | None = None
        self._early_wait_frame: Frame | None = None
        self._early_answers: list = []
        self._decide_blip: float | None = None  # the last _decide failed with a blip: seconds before asking again
        self.last_point = None  # PointResult of the last `point` line
        self._inspected = False  # guide: this turn asked to inspect, so another turn follows
        self._showed = False  # guide: this turn had a line that was not refused
        self._refused_turn = False  # background: a global shortcut was refused, skip the rest of the turn
        # Public #3172: a line that moved the screen under the lines planned
        # after it ran this turn, so they are skipped: {"kind": a
        # SCREEN_MOVED_WHY key, "line": that line, "told": the planner was told}.
        self._screen_moved: dict | None = None
        # Public #3172: the exact window the keyboard refocus brings back (the
        # window in front when the target was recorded), never another window
        # of its process; None: unknown, and the line is refused.
        self._target_win: Window | None = None
        # The target closed while the user answered (TARGET_CLOSED): only
        # SHELL_KEYS pass until a click or a prompt records another target.
        self._surface_closed = False
        self._shell_key_due = False  # a SHELL_KEYS line passed: record what it opens
        self._last_refusal: str | None = None  # this line's refocus refusal (its log result)
        # The client refused a line it may have half done (server/dispatch.py covered): its own
        # feedback says so, and REJECTED_FEEDBACK ("did not run") would say the opposite.
        self._refused_may_have_run = False
        # Mouse drawing this turn (commands.MAX_STROKES_PER_TURN, MAX_STROKE_POINTS):
        # strokes started, move points in the stroke held now, and whether a
        # line went past a limit (the rest of the turn is skipped).
        self._turn_strokes = 0
        self._stroke_points = 0
        self._stroke_capped = False
        self._opened: str | None = None  # name of the last `open "..."` that ran
        self._opened_kind: str | None = None  # what the client said it opened (observed.open), or None
        self._decider_fallback_printed = False  # the terminal's one decider-fallback line
        # Every input line this run sent to the executor, with its result:
        # whether a task only opened apps (Session.front_after_open_only).
        self.acted: list[tuple[Command, ExecResult]] = []
        # The client's observed.via for the last line in _last_mutating_cmd.
        self._last_mutating_via: str | None = None
        # The address of the last acting line, when it was an open of a URL,
        # and when it ran (OPEN_AGAIN_S); any other acting line clears it.
        self._last_open_url: tuple[str, float] | None = None
        self._open_again_skips = 0  # open-again skips this turn
        self._open_again_streak = 0  # turns in a row whose every action was an open-again skip
        self._front_open_skips = 0  # of those, opens of the app already in front (_already_in_front)
        # A reload key ran in this task, or the planner was already sent back
        # once to reload a page it gave up on (_reload_first).
        self._reloaded = self._reload_told = False
        self.said: list[str] = []  # say lines, in order (guide answers, follow-up context)
        self._turn_said_from = 0  # index in self.said of this turn's first say or answer
        self._turn_inspects: list[str] = []  # this turn's inspect regions, as written
        self._inspect_streak = 0  # turns in a row that inspected and ran no acting line
        self._copy_told = False  # the copy-is-a-picture note was given in this task
        self._folder_told: set[str] = set()  # apps whose folder-not-app note was given in this task
        self._popup_told: set[str] = set()  # press lines whose popup-no-menu note was given in this task
        self._said0 = 0  # the first of self.said from the current run
        self._stale_told: set[str] = set()  # click lines whose focused-field note was given in this task
        self._verb_told: set[str] = set()  # NO_SUCH_COMMAND words (and "copy") already explained in this task
        self._slider_drag: tuple[str, int, dict] | None = None  # (line, #N, row) of the last drag onto a slider
        self._reminders_noted: str | None = None  # the task REMINDERS_DATE_NOTE was given for
        self._quick_event_noted: str | None = None  # the task QUICK_EVENT_NOTE was given for
        self._tips_given: set[tuple[str, str]] = set()  # (task, note module) pairs brain.tips gave
        self._sent_noted: str | None = None  # the task SENT_ONCE_NOTE was given for
        self._slider_told: set[str] = set()  # sliders (by name) whose drag note was given in this task
        self._help_search_told = False  # HELP_SEARCH_NOTE was given in this task
        self._field_replans: set[tuple[str, str]] = set()
        self._stale_note: str | None = None  # the note for the line that just came back stale_target
        self._stale_noted = False  # this turn's refusal got that note: no generic "rejected" line
        self._stale_hint_els: dict[str, dict] = {}  # STALE_HINT_MARK marks in feedback -> the element meant
        # Verbs this turn ran (refused and denied lines included): a turn of
        # only say (and note/task) lines is a question to the user.
        self._turn_verbs: set[str] = set()
        self._turn_said_from = 0  # len(self.said) when this turn began: its own say lines follow
        self._say_retried = False  # a say-only narration got its one more turn (brain/say_turn.py)
        self._hold_turned: float | None = None  # the frame hold (its start) that already got its one turn
        self.draw_budget = draw.DrawBudget()
        # Repeated-step guard: the action lines of this turn and of the last
        # turn that acted, and how many turns in a row repeated them.
        self._turn_actions: list[str] = []
        self._turn_focus_mover: str | None = None
        # A click of this turn landed in a text field that held text, and no
        # line moved focus since (_click_then_type_feedback); the note went once.
        self._clicked_full_field = False
        self._click_type_noted = False
        self._prev_actions: list[str] = []
        self._repeat_streak = 0
        # Where the last line that was sent left the pointer: a `hold mouse`
        # presses there (public #3577). A planned move can be skipped (past
        # the stroke limit), so this is not the planned `_pointer_at`.
        self._posted_pointer: tuple[int, int] | None = None
        self._refused_streak = 0  # turns in a row that ran nothing because every line was refused
        # No-progress guard (STILL_TURNS_LIMIT): every line this turn
        # dispatched, the lines of the turn before, and the still turns in a row.
        self._turn_lines: list[str] = []
        self._turn_action_verbs: list[str] = []
        self._turn_wait_ms = 0
        # The element a bare `type` of this reply goes into: the one the last
        # `#N` line targeted (None after a line that may move focus elsewhere),
        # or, before any such line, the row the turn's table marks focused
        # (_typing_target). Only read by the quick event length guard.
        self._turn_field: dict | None = None
        self._turn_field_set = False
        # Calendar: a type or Return ran in this reply (an event popover may
        # be open), and a key then closed it (_calendar_escape).
        self._turn_event_input = False
        self._event_closed_by_key = False
        self._prev_turn_lines: list[str] | None = None
        self._table0: dict[int, dict] | None = None
        self._still_streak = 0
        # Stuck-run recovery (recover.py): this turn's action lines as
        # (line_key, verb), its refused lines with the reason, the keys of
        # lines that did not run (the client refused or failed them, the
        # repeat guard skipped them), and how many lines recover.py skipped.
        self._recover = recover.Recover(background=self.cfg.background)
        self._turn_keys: list[tuple[str, str]] = []
        self._turn_refused: dict[str, str] = {}
        self._turn_not_run: set[str] = set()
        self._turn_recover_skips = 0
        self.replans_skipped = 0  # stale-plan checks the element table answered without a frame upload
        # Areas (changed_rect) that changed on their own during this task, not
        # right after an action: a video, a ticker, an animated ad.
        self._changing_areas: list[list[int]] = []
        self._repeat_blocked: list[str] = []  # display lines for the stuck result
        # The same pointer action written again and again in one reply: the
        # line, copies run since the screen last changed, the ring's change
        # count and the time at that point, and the lines skipped this turn
        # (SAME_LINE_LIMIT).
        self._same_line: str | None = None
        self._same_count = 0
        self._same_changes: int | None = None
        self._same_since = 0.0
        self._same_skipped: list[str] = []
        self._repeat_tail: str | None = None  # the entry (_action_entry) the turn repeat guard skipped last, this turn
        self._prev_done = False  # the last turn that acted also wrote done (and was refused)
        self._turn_typed = False  # this turn has a type line among its actions (type, write, type #N)
        # The text of each type line this turn, and of the last turn that acted.
        self._turn_typed_texts: list[str] = []
        self._prev_typed_texts: list[str] = []
        self._repeat_reworded = False  # the streak was kept through a reworded copy that typed the same text
        self._turn_submits = False  # this turn's last typing was submitted with Return (an installer's "y")
        # The last line that ran, when it was a multiline insert that
        # succeeded: (turn, text, front app, table app). Any other line that
        # runs, or a new task, forgets it (_skips_inserted, public #3658).
        self._last_insert: tuple[int, str, str | None, str | None] | None = None
        self._turn_entered = False  # that submit was a Return (not Tab): it sends what was typed
        # The window in front, and its title, read when the last turn that
        # acted ended (_end_window); None when it could not be read.
        self._prev_end_window: tuple[Window, str] | None = None
        self._turn_launches = False  # this turn pressed the app search shortcut (Start, Spotlight, the launcher)
        self._retyped = False  # the last turn typed exactly what the turn before typed
        self._turn_no = 0
        # Sends that ran, as (turn, what): a later turn sends again only after
        # the user says yes, and so does the same send to the same target in
        # one turn (public #95). `what` is the line, where it landed and the
        # text typed before it.
        self._sent: list[tuple[int, tuple[str, str, str]]] = []
        # An unnamed click after typing that counts as a send only because it
        # may be the Send button (`_blind_send_from`): its `_sent` entry and
        # the field typed in before it, until the next line reads where it put
        # focus (`_settle_blind_send`), with the window title (or URL) read
        # with it. And the names of the fields such clicks left in this task.
        self._blind_send: tuple[tuple[int, tuple[str, str, str]], str, str] | None = None
        self._fields_left: list[str] = []
        self._typed = ""  # text typed since the last Return or send
        self._typed_since_click = ""  # text typed, outside a known search field, since the last click
        # The commits (`_task_commit`) the user allowed in this task at the
        # task-level confirmation; a new task asks again.
        self._commits_allowed: set[str] = set()
        # Floor profile: clicks no row names whose point the client's hit
        # test named as an element that is not commit-like, and that the gate
        # let run with it as the target (_named_at_point, lead ruling W2):
        # the blind-commit rule does not ask for them (_blind_commit_verdict).
        self._floor_point_ok: set[int] = set()
        # The same for a click whose point only the client's newest table
        # named (_late_name), by id(cmd): that element, which the gate judged
        # the line by (_plan, _note_floor_late).
        self._floor_late: dict[int, dict] = {}
        # Keys go to what a shortcut may have opened: "app" (the app search),
        # "address" (a browser's address bar), "" (neither). Only a hint:
        # `_opener_seen` decides whether it is open.
        self._in_opener = ""
        # After a Start-key line on Windows: when it was sent (event-loop time)
        # and the ring's change count before it; the next key line waits for
        # Start (_hold_for_start). None: no hold.
        self._start_key: tuple[float, int] | None = None
        # The app's window rects for one frame (_edge_band): (frame seq, rects);
        # the press and click edge rules share one windows-only query per frame.
        self._edge_windows: tuple[int, list[list[int]] | None] | None = None
        self._focus_at: dict[int, list[dict]] = {}  # what had focus when each streamed line was planned
        # A promoted `type #N` line's original bare `type` (Planner-only, turn-local).
        self._promoted_from: dict[int, Command] = {}
        self._promoted_aborted = False
        self._spoke = False  # a say or answer line ran in this run
        self._answer_said = False  # an answer line, or a say that is not a plan (PLAN_SAY), ran
        self._admit_sent_back = False  # a done whose summary admits failure went back to the planner once
        self._admit_mark = 0  # len(self.acted) at that send-back
        self._done_sent_back = False  # a written done went back to the planner once (done_proof.written_done_check)
        self._compose_told: set[str] = set()  # compose openers refused once (_compose_again)
        self._confirmation_refused = False
        self._held_confirm = False  # this turn holds a line the gate will ask about (_note_held_confirm)
        self._deferred_pending = False  # this turn queued unassessed lines behind the dispatcher
        self._sent_claim_told = False  # a not-sent claim went back once (done_proof.sent_evidence)
        self._sent_back_why: str | None = None  # the reason it went back with
        self._play_state_at_send_back = False  # done_proof.play_state held on the table it went back on
        self._headline_sent_back = False  # a done quoting the page name as its headline went back once
        self._ad_sent_back = False  # that send-back was for an ad in the player (done_proof.AD_PLAYING)
        self._ad_skip_told = False  # AD_SKIP_LISTED was given in this run
        self._undo_send_told = False  # UNDO_SEND_NOTE was given in this run
        self._answered = False  # an answer line ran since the last refused draw-only done
        self._draw_refused = False  # a done after only drawings was refused in this run
        self._ran_action = False  # an action (click, type, press, ...) ran in this run
        self._drew = False  # a drawing (box, circle, ...) ran in this run
        # Where a say line's words go while the model still writes it (a
        # client that shows them as they stream: `say.partial`); None sends
        # the line only once it is complete. See _say_so_far.
        self.say_stream: SayStream | None = None

    # ------------------------------------------------------------------ utils
    def _note_decider_fallback(self, timing, verdict) -> None:
        """The gate scored this line with its local check because the risk
        decider failed (safety/gate.py _ask_risk): `decider_fallback` with the
        cause class in the timing record and the run log, so a harness can
        tell. A brain without the server (the terminal) prints the user's
        line once; the server's says it once per session (server/session.py)."""
        if not str(verdict.backend).startswith("local (decider failed"):
            return
        classes = getattr(self.gate, "decider_fallbacks", None) or []
        cls = classes[-1] if classes else decider_failure.OTHER
        timing.extra["decider_fallback"] = True
        timing.extra["decider_fallback_class"] = cls
        self._log("decider_fallback", decider_fallback=True, cause=cls, turn=self._turn_no)
        if not self._decider_fallback_printed:
            self._decider_fallback_printed = True
            self.print(decider_failure.notice(cls))

    def _log(self, type_: str, **fields) -> None:
        if self.telemetry:
            self.telemetry.event(type_, **fields)

    async def model_called(self, *, turn: int, timing, images: int) -> None:
        """One planner request is over (its lines dispatched). The server's
        brain reports it to an app that keeps an activity log; here, nothing."""

    def _answers_prompt(self, keycode: int | None, at: float) -> bool:
        """Was a key pressed at `at` (time.monotonic, on the monitor's
        thread) part of the answer to a terminal confirmation? The loop may
        handle the key's callback long after it was pressed (it is busy
        posting a typed chunk), so the window is judged by when the key was
        pressed, never by when the loop got to it."""
        if at < self._asked_t:
            # Pressed before the last prompt opened, even when the loop
            # handles it only while that prompt is open: a takeover.
            return False
        if self._answering:
            return True
        # Any key pressed while the prompt was open, or a Return or keypad
        # Enter that came up to ANSWER_GRACE_S after it closed (also one that
        # reads the same time as the close on a 15.6 ms Windows clock). Any
        # other key at or after the close is a takeover.
        return at < self._answered_t or (keycode in RETURN_KEYCODES and at - self._answered_t < ANSWER_GRACE_S)

    def interrupt(self, reason: str = "user input", keycode: int | None = None, at: float | None = None) -> None:
        """Called from the input monitor (on the loop) when the user takes
        over. `at`: time.monotonic when the key was pressed (None: now)."""
        if reason == ANSWER_KEY and self._answers_prompt(keycode, time.monotonic() if at is None else at):
            # The user is typing the answer to a terminal confirmation (y,
            # Return), or its Return arrived late: not a takeover. The kill
            # switch (Esc twice) and a mouse takeover still stop the line.
            self._log("interrupt_ignored", reason=reason)
            return
        if reason in PROMPT_MOUSE and self._holds_prompt_mouse(reason, time.monotonic() if at is None else at):
            return
        self._takeover(reason)

    def _holds_prompt_mouse(self, reason: str, at: float) -> bool:
        """Issue #2997: hold a pointer move or the first click made while the
        prompt is open (see `_settle_prompt_mouse`). False: raise it now."""
        if self.front_app is None or not (self._asked_t <= at and (self._answering or at < self._answered_t)):
            return False
        if not self._answering and not self._prompt_mouse:
            # Handled after the prompt closed and its held input was settled,
            # but made while it was open: a move is excused with the excused
            # click; a click is not.
            if self._prompt_click_excused and reason == "user mouse_move":
                self._log("interrupt_ignored", reason=reason, why="prompt_focus_click")
                return True
            return False
        # The prompt is open, or it closed and the held input is not settled
        # yet (a late-handled move joins it, a late-handled click does not).
        if reason == "user mouse_down":
            if self._prompt_click is not None or self._prompt_clicked:
                self._release_prompt_mouse()  # a second click: the user is acting, not answering
                return False
            if not self._answering:
                return False
            self._prompt_clicked = True
            self._prompt_click = asyncio.ensure_future(asyncio.to_thread(self._front_after_click))
        self._prompt_mouse.append(reason)
        return True

    def _front_after_click(self) -> int | None:
        """The app in front once the click took effect (it may take a moment).
        Public #3172: a click that closes the Start search may pass the front
        through another shell window on its way to the terminal, so a front
        counts only once it reads the same twice in a row and shows no
        short-lived surface (`_front_kind`); a single read (no time to wait)
        is taken as it is."""
        assert self.front_app is not None
        front, last = None, None
        for i in range(max(1, round(RETARGET_WAIT_S / RETARGET_POLL_S))):
            if i:
                time.sleep(RETARGET_POLL_S)
            front = self.front_app.front_pid()
            if front is None or front == self._refocus_target or self._front_kind() is not None:
                last = None
                continue
            if front == last:
                return front
            last = front
        return front

    def _release_prompt_mouse(self) -> None:
        held, self._prompt_mouse = self._prompt_mouse, []
        if self._prompt_click is not None:
            self._prompt_click.cancel()
        self._prompt_click = None
        for reason in held:
            self._takeover(reason)

    async def _settle_prompt_mouse(self, shell: bool = False) -> None:
        """The prompt closed: excuse the held mouse input only if exactly one
        click was made, it brought the app the user answered in to the front,
        and that app is not the target recorded when the prompt opened (for
        the Start-menu launch ask, `shell`, it may be: its keys go to the
        shell, never to that target)."""
        self._prompt_click_excused = False
        if not self._prompt_mouse:
            self._prompt_clicked = False
            return
        click, self._prompt_click = self._prompt_click, None
        brought = None
        if click is not None:
            try:
                brought = await click
            except Exception:
                brought = None
        self._prompt_clicked = False
        if not self._prompt_mouse:
            return  # a second click handled while waiting raised it all
        target, answered_in = self._refocus_target, self._answered_in
        if click is not None and brought is not None and brought == answered_in and (answered_in != target or shell):
            held, self._prompt_mouse = self._prompt_mouse, []
            self._prompt_click_excused = True
            self._focus_click_target = None if shell else target  # the Start key needs no window back
            self._log("interrupt_ignored", reason="user mouse_down", why="prompt_focus_click", moves=len(held) - 1)
            return
        self._release_prompt_mouse()

    def _takeover(self, reason: str) -> None:
        if reason.startswith("user"):
            self.takeovers += 1
            # The user's own input may have moved where keys go: no planned
            # window is proven after it (public #3172).
            self._planned.drop()
            self._bound = None
            self._task_win = None
            if self._target_pending:
                # Issue #236: after the user takes over, the app a pending
                # click may bring is never adopted, and the old target is not
                # typed into either: no target until the next prompt records
                # one, so a keyboard line before it is refused (log only).
                self._target_pending = False
                self._refocus_target = None
                self._target_kind = None
                self._target_win = None
                self._log("refocus", line="", result="pending_cleared", reason=reason)
        if not self.interrupted.is_set():
            self._interrupt_reasons = []  # a fresh interrupt: only its own reasons count
        self._interrupt_reasons.append(reason)
        del self._interrupt_reasons[:-8]  # only the reasons still pending are read
        self.interrupted.set()
        self._log("interrupt", reason=reason)

    def add_utterance(self, text: str, joined: tuple[str, str] | None = None) -> None:
        """Final transcript. If the task started from a partial, upgrade it.
        The user spoke (a correction, "no, the other one"): turns that
        changed nothing before it no longer count toward STILL_TURNS_LIMIT.

        `joined`: (the first segment, the words joined to it after a pause)
        when hands-free listening kept the utterance open across a pause
        (audio/voice.py). A transcript cannot tell voices apart, so another
        person's "then send it to everyone" after "Open my mail" can be
        kept. Acts those joined words name that their first segment did not
        (act_kinds) ask before any line of that kind, whatever the
        confirmations setting (_joined_act_verdict). Every joined utterance
        adds its mark; the marks last until a new task starts (_run keeps
        only those made for that task's own request, said just before it)."""
        self.transcript.append(text)
        if joined is not None:
            head, added = joined
            kinds = act_kinds(added) - act_kinds(head)
            if kinds:
                marks = getattr(self, "_joined_marks", None)
                if marks is None:
                    marks = self._joined_marks = []
                marks.append((text, frozenset(kinds), added))
                self._log("joined_acts", kinds=sorted(kinds), marks=len(marks))
        self._still_streak, self._prev_turn_lines = 0, None
        if self.task_from_partial and getattr(self, "task", None):
            self.task_from_partial = False
            if text.strip() != self.task.strip():
                self.feedback.append(f"The user finished speaking; full request: {text!r}")
                self.task = text

    def _cursor_px(self, frame: Frame) -> tuple[int, int] | None:
        if not self.cursor or frame.display is None:
            return None
        try:
            gx, gy = self.cursor()
        except Exception:
            return None
        return Mapping.for_frame(frame).to_shot(gx, gy)

    async def _decide(self, questions, *, text: str, images=()) -> list | None:
        self._decide_blip = None
        if self.decider is None:
            return None
        t0 = time.perf_counter()
        try:
            # asyncio.timeout, not wait_for: on Python 3.11 wait_for drops a
            # cancel that lands as the answer arrives (tests/test_no_wait_for.py).
            async with asyncio.timeout(DECIDE_TIMEOUT_S):
                answers = await self.decider.decide(questions, text=text, images=list(images))
        except Exception as exc:
            self._decide_blip = BLIP_WAIT_S if isinstance(exc, TimeoutError) else blip_delay(exc)
            # The provider's text can echo the request (a URL with a key, a
            # header): only the type and a scrubbed message are kept.
            self.print(f"decide {','.join(q.name for q in questions)} failed: {safe_error(exc, 160)}")
            self._log(
                "decision_error",
                questions=[q.name for q in questions],
                error_type=type(exc).__name__,
                error=safe_error(exc),
            )
            table_proof.decision_failed(self)
            return None
        ms = (time.perf_counter() - t0) * 1000
        self._log(
            "decision",
            backend=getattr(self.decider, "name", ""),
            ms=round(ms, 1),
            answers=[{k: v for k, v in a.__dict__.items() if v is not None} for a in answers],
        )
        return answers

    # --------------------------------------------------------------- grounding
    async def ground_target(self, utterance: str, frame: Frame) -> None:
        """Resolve 'this/that' to an AX element near the cursor via `target`.
        Long typed tasks are not grounded: "fill this job application" with a
        resume pasted after it was resolved to the Continue button under the
        pointer, and the hint led the planner to press it before the page was
        filled. Spoken requests (and a final transcript) are grounded at any
        length."""
        if self.typed_task and not self.transcript and len(utterance.split()) > GROUND_MAX_WORDS:
            return
        if not DEICTIC.search(utterance) or not self.ax_chain or not self.cursor or frame.display is None:
            return
        try:
            gx, gy = self.cursor()
            chain = self.ax_chain(gx, gy)
        except Exception:
            return
        labels, seen = [], set()
        for el in chain:
            lbl = el.label()
            if lbl not in seen:
                seen.add(lbl)
                labels.append((lbl, el))
        if len(labels) < 2:
            if labels:
                self.hints.append(f"Element under the cursor: {labels[0][0]}")
            return
        answers = await self._decide(
            [dq.target([l for l, _ in labels])], text=f"User said: {utterance}", images=[frame]
        )
        if not answers or answers[0].choice is None:
            return
        el = dict(labels)[answers[0].choice]
        m = Mapping.for_frame(frame)
        center = m.to_shot(el.x + el.w / 2, el.y + el.h / 2) if el.w else None
        if center and self.space == NORM1000:
            center = (round(center[0] * 1000 / frame.width), round(center[1] * 1000 / frame.height))
        where = f" at {center[0]} {center[1]}" if center else ""
        self.hints.append(f"User most likely means: {answers[0].choice}{where}")
        self.print(f"target -> {answers[0].choice}{where}")

    # ---------------------------------------------------------------- dispatch
    def refuses(self, cmd: Command) -> bool:
        """Guide mode never acts: True for every line it does not allow.
        Background and Private Drive: True for system shortcuts (in Private
        Drive, screenshot chords too), alone or built with held keys, and the
        rest of their turn, but never for the move back and release that let
        go of held input. After a refusal skips the rest of a turn, a release
        line still runs: letting go of what is held always does (as
        `_stroke_limit`), so a `hold shift` before the refused line is not
        left down."""
        if self._refused_turn and not self.cfg.guide and self._lets_go(cmd):
            return False
        held = self.gate.held_keys()
        if (
            self.cfg.background
            and not self._releasing
            and (
                self._refused_turn
                or global_shortcut(cmd, self.cfg.platform, held=held)
                or windows_background_chord(cmd, self.cfg.platform)
            )
        ):
            return True
        if (
            self.cfg.private_drive
            and not self._releasing
            and (self._refused_turn or private_drive_shortcut(cmd, self.cfg.platform, held=held))
        ):
            return True
        if not self.cfg.guide and not self._releasing and (self._refused_turn or self._type_too_long(cmd)):
            return True  # a type line too long for this backend, and the rest of its turn
        if not self.cfg.guide and not self._releasing and self._type_behind(cmd):
            return True  # text aimed at an older document behind the new one
        if not self.cfg.guide and not self._releasing and self._back_window(cmd):
            return True  # a field in a window behind another window of the app
        if not self.cfg.guide and not self._releasing and self._compose_again(cmd):
            return True  # Reply again while the first one's window opens
        return self.cfg.guide and cmd.verb not in GUIDE_VERBS

    def _note_held_confirm(self, assessment: asyncio.Future) -> None:
        """Marks the turn when the gate assessed one of its lines as asking:
        confirm with confirmations on, or one that asks whatever the switch
        (Verdict.force). With confirmations off a plain confirm becomes allow,
        so it is not marked."""
        if assessment.cancelled() or assessment.exception() is not None:
            return
        v = assessment.result()
        if getattr(v, "action", None) == "confirm" and (getattr(self.gate, "confirmations", True) or v.force):
            self._held_confirm = True

    def _stepdone_guard(self, controls: list[dict] | None = None) -> str | None:
        """Why step_done alone cannot end this task yet. Refuses only."""
        if self._confirmation_refused:
            return "the requested action was not confirmed"
        if table_proof.MAP_VIEW.search(self.task or ""):
            return table_proof.MAP_VIEW_CHECK
        if done_state.finder_setting(self.task or "") and done_state.switch_result(self):
            return done_proof.PREFERENCE_UNREAD
        if table_proof.decided_by(self) == "table_proof":
            return None
        rec = table_proof.record_for(self)
        task = self.task or ""
        if rec.lines and not rec.same_task(task):
            return None
        lines = list(rec.lines)
        if why := select_all_wipe(task, lines) or move_never_ran(task, lines):
            return why
        if getattr(self, "unfinished_revision", False) or done_proof.revision_task(task):
            return "the planner must check the saved revision and remaining steps"
        if not done_proof.switch_task(task):
            return None
        return done_proof.switch_unconfirmed(task, done_state.rows_after_input(self) or [], controls)

    def _risky_step_pending(self) -> str | None:
        """RISKY_STEP_PENDING when the task sends, deletes, pays or signs in
        (table_proof.risky_task) and this turn holds a line the gate will ask
        about (_note_held_confirm), which has not run, and no line the user
        confirmed has run yet in this task (a press on Reply, Reply All or
        Forward aside: it only opens the compose window); else None. Once
        the confirmed step ran, a held ask is a repeat: refusing the done
        then let a second send run (mail-004, two test runs,
        "sends again" asked and confirmed). Refuses an early done only,
        never keeps one."""
        task = self.task or ""
        if not table_proof.risky_task(task):
            return None
        if (why := self._compose_still_open(task)) is not None:
            return why
        if not (self._held_confirm or self._deferred_pending):
            return self._send_not_run(task)
        rec = table_proof.record_for(self)
        for r in rec.lines:
            opener = r.verb in ("el_press", NAMED_VERB) and (
                element_name(r.element or {}).strip().casefold() in done_proof.COMPOSE_OPENERS
            )
            if r.ok and r.asked and not opener:
                return None
        return RISKY_STEP_PENDING

    def _send_task_judged(self, task: str) -> bool:
        """A send task (send, reply, forward) with confirmations on, whose
        record holds only this task's lines (or none yet)."""
        if not _SEND_TASK.search(task) or not getattr(self.gate, "confirmations", True):
            return False
        rec = table_proof.record_for(self)
        return not rec.lines or rec.same_task(task)

    def _compose_still_open(self, task: str) -> str | None:
        """COMPOSE_OPEN when a send task's newest table still lists a Mail
        compose window's subject field: the message is not sent (a test run
        and p3 on 43415eeb: press cmd+return was confirmed as a send, sent
        nothing, and step_done said done with the compose window open).
        Judged only on a table read after the last input
        (done_state.rows_after_input): a table from before the send still
        shows the filled window. After a confirmed send it is
        COMPOSE_AFTER_SEND, whose note sends the planner to the Sent mailbox
        first, never straight to Send (Mail may still be closing the window)."""
        if not self._send_task_judged(task):
            return None
        rows = done_state.rows_after_input(self)
        if rows is None:
            return self._compose_unchanged_after_send()
        for el in rows:
            if (
                _mail_subject_row(el)
                # Only a message with a subject in it: a new, empty compose
                # window is not one left unsent (mail-005 passed:
                # sent in turn 3, then a second New Message opened empty;
                # refusing there could send a second message).
                and str(el.get("value") or "").strip()
            ):
                return COMPOSE_AFTER_SEND if self._confirmed_send_ran() else COMPOSE_OPEN
        return None

    def _compose_unchanged_after_send(self) -> str | None:
        """COMPOSE_AFTER_SEND when no table was read after the last input
        because nothing on screen changed since it, that input was a line
        the user confirmed (not a compose opener), and the latest table
        still lists a filled Mail subject field; else None (mail-004: press
        cmd+return was confirmed as the send, Mail sent nothing, no frame
        changed, and step_done said done with the reply window open). A
        window that closed changes the screen, so it is never judged here on
        the table from before the send."""
        last = next((r for r in reversed(table_proof.record_for(self).lines) if r.verb in MUTATING), None)
        if last is None or not (last.ok and last.asked):
            return None
        if last.verb in ("el_press", NAMED_VERB) and (
            element_name(last.element or {}).strip().casefold() in done_proof.COMPOSE_OPENERS
        ):
            return None
        if self._changes_at_mutation is None or self._moved_since_mutation(self._last_posted_client_t):
            return None  # no count kept at that input, or the screen changed since
        frame = self.ring.newest()
        table = self.elements.for_frame(frame.width, frame.height) if self.elements and frame else None
        if table is None or not isinstance(getattr(table, "elements", None), dict):
            return None
        for el in table.elements.values():
            if _mail_subject_row(el) and str(el.get("value") or "").strip():
                return COMPOSE_AFTER_SEND
        return None

    def _confirmed_send_ran(self) -> bool:
        """A line other than a compose opener (Reply, Reply All, Forward) ran
        with the user's confirmation in this task's record."""
        for r in table_proof.record_for(self).lines:
            if not (r.ok and r.asked):
                continue
            if r.verb in ("el_press", NAMED_VERB) and (
                element_name(r.element or {}).strip().casefold() in done_proof.COMPOSE_OPENERS
            ):
                continue
            return True
        return False

    def _send_not_run(self, task: str) -> str | None:
        """SEND_NOT_RUN when a send task (send, reply, forward) has no line
        the user confirmed in this task other than a compose opener (Reply,
        Reply All, Forward): the send itself has not run (two test runs:
        only Reply confirmed; a test run: nothing confirmed, step_done at
        p 0.95 after a click). None with confirmations off (a send then runs
        unasked: Ran.asked is never set), for another task's record, or once
        a confirmed line that is not an opener ran."""
        if not self._send_task_judged(task) or self._confirmed_send_ran():
            return None
        return SEND_NOT_RUN

    def _not_found_unlooked(self, text: str) -> str | None:
        """not_found_unlooked for this task's done text, once per task: a
        record of another task (or a changed task text) is never judged."""
        if self._not_found_refused:
            return None
        rec = table_proof.record_for(self)
        task = self.task or ""
        if rec.lines and not rec.same_task(task):
            return None
        why = not_found_unlooked(task, text, list(rec.lines))
        if why is not None:
            self._not_found_refused = True
        return why

    async def _sent_claim(self) -> str | None:
        """done_proof.sent_evidence on a table read after the last action,
        when this turn's say lines claim the send did not happen or had no
        effect; else None. Waits up to WRITTEN_DONE_FRAME_S for that table:
        none, no evidence."""
        said = " ".join(self.said[self._turn_said_from :])
        if not done_proof.NOT_SENT_CLAIM.search(said) or self.elements is None:
            return None
        frame = self.ring.newest()
        if frame is None:
            return None
        if not self._shows_last_input(frame):
            frame = await self.ring.wait_for(self._shows_last_input, done_proof.WRITTEN_DONE_FRAME_S)
            if frame is None:
                return None
        t = await self.elements.wait_for(frame.seq, frame.width, frame.height, timeout=done_proof.WRITTEN_DONE_FRAME_S)
        if t is None or t.frame_seq < frame.seq:
            return None
        try:
            return done_proof.sent_evidence(list(table_proof.record_for(self).lines), list(t.elements.values()))
        except Exception as exc:  # a bug in a check never ends the run
            self._log("sent_claim_failed", error=type(exc).__name__)
            return None

    def _compose_again(self, cmd: Command) -> str | None:
        """The refusal for a press on Reply, Reply All or Forward in the
        turn right after a press on the same button ran, or while the table
        lists a compose window's subject starting Re:/Fwd:, once per button
        and run; else None. Mail-004: Reply pressed in turns 3
        and 4 (the table of turn 4 was read before the first window showed)
        opened two compose windows."""
        if cmd.verb != "el_press" or self.table is None:
            return None
        el = cmd.args.get("element")
        name = element_name(el).strip().casefold() if isinstance(el, dict) else ""
        if name not in done_proof.COMPOSE_OPENERS or name in self._compose_told:
            return None
        lines = table_proof.record_for(self).lines
        before = [
            r
            for r in lines
            if r.ok and r.verb == "el_press" and element_name(r.element or {}).strip().casefold() == name
        ]
        if not before:
            return None
        prefix = "fwd:" if name == "forward" else "re:"
        open_now = any(
            isinstance(r.get("value"), str)
            and r["value"].strip().casefold().startswith(prefix)
            and "subject" in str(r.get("title") or r.get("label") or r.get("id") or "").casefold()
            for r in self.table.elements.values()
        )
        if before[-1].turn != self._turn_no - 1 and not open_now:
            return None
        shown = element_name(el).strip()
        return (
            f"{cmd.as_written} was not run: {shown} was already pressed in turn {before[-1].turn}, and its compose "
            f"window is open or still opening. Look at the screen and write in that window; pressing {shown} again "
            "opens a second one."
        )

    async def _covered_by_front(self, el: dict, frame: Frame | None) -> bool:
        """True only when the client's hit test at `el`'s centre names another
        editable text row of this turn's table (a window of the same app is in
        front there: real-341, type #29 in Untitled behind
        Untitled 2). Asked only when such a row covers that point; False
        whenever anything is unknown (no hit test, no frame, no answer, a hit
        on `el` itself or on anything else)."""
        if self.hit_test is None or frame is None or self.table is None:
            return False
        if el.get("role") not in EDIT_ROLES or not all(isinstance(el.get(k), int) for k in ("x", "y", "w", "h")):
            return False
        cx, cy = el["x"] + el["w"] // 2, el["y"] + el["h"] // 2

        def box(r: dict) -> tuple | None:
            b = tuple(r.get(k) for k in ("x", "y", "w", "h"))
            return b if all(isinstance(v, int) for v in b) else None

        def same(a: dict, b: dict) -> bool:
            ba, bb = box(a), box(b)
            return ba is not None and bb is not None and all(abs(p - q) <= 2 for p, q in zip(ba, bb))

        def contains(a: tuple, b: tuple) -> bool:
            return a[0] <= b[0] and a[1] <= b[1] and a[0] + a[2] >= b[0] + b[2] and a[1] + a[3] >= b[1] + b[3]

        mine = box(el)
        others = [
            r
            for r in self.table.elements.values()
            if isinstance(r, dict)
            and r.get("role") in EDIT_ROLES
            and not same(r, el)
            and (b := box(r)) is not None
            and b[0] <= cx < b[0] + b[2]
            and b[1] <= cy < b[1] + b[3]
            # A field nested in another (a combo box's text field) is the same
            # control, not another window: cascaded windows only overlap.
            and not contains(b, mine)
            and not contains(mine, b)
        ]
        if not others:
            return False
        try:
            hit = await self.hit_test(cx, cy, frame)
        except Exception as exc:  # a failed read never refuses
            self._log("back_window_check", error=type(exc).__name__)
            return False
        covered = isinstance(hit, dict) and not same(hit, el) and any(same(hit, r) for r in others)
        self._log("back_window_check", covered=covered, hit=hit is not None)
        return covered

    async def _probe_back_window(self, cmd: Command, frame: Frame | None) -> None:
        """Before a `focus #N` or `type #N` runs: BACK_WINDOW_FIELD for it when
        its field is in a window of the app behind another of its windows
        (_covered_by_front), kept for `refuses` and `_refuse`."""
        self._back_window_why = None
        if self.cfg.guide or self._releasing or self._refused_turn or cmd.verb not in ("el_type", "el_focus"):
            return
        el = cmd.args.get("element")
        if isinstance(el, dict) and await self._covered_by_front(el, frame):
            self._back_window_why = (id(cmd), BACK_WINDOW_FIELD.format(line=cmd.as_written))

    def _back_window(self, cmd: Command) -> str | None:
        why = getattr(self, "_back_window_why", None)
        return why[1] if why is not None and why[0] == id(cmd) else None

    async def _typed_behind_at_done(self) -> str | None:
        """TYPED_BEHIND when the record's last line that typed into an element
        (type #N) typed into a field another window of the app now covers at
        its centre, on the newest frame; else None."""
        lines = table_proof.record_for(self).lines
        last = next((r for r in reversed(lines) if r.ok and r.verb == "el_type"), None)
        el = getattr(last, "element", None)
        if not isinstance(el, dict):
            return None
        return TYPED_BEHIND if await self._covered_by_front(el, self.ring.newest()) else None

    def _type_behind(self, cmd: Command) -> str | None:
        """The refusal for a `focus #N` or `type #N` aimed at an older
        document's text view on a new-document task once the run pressed
        cmd+n, while the newest document's view is listed too; else None.
        Set g real-341 p2 typed into Untitled behind the new Untitled 2. The
        pairing is done_proof.document_windows': none sure, no refusal."""
        if cmd.verb not in ("el_type", "el_focus") or self.table is None:
            return None
        el = cmd.args.get("element")
        if not isinstance(el, dict) or el.get("role") != "AXTextArea":
            return None
        if not done_proof._NEW_DOCUMENT_TASK.search(self.task or ""):
            return None
        lines = table_proof.record_for(self).lines
        if not any(r.ok and r.verb == "press" and {k.casefold() for k in r.keys} == {"cmd", "n"} for r in lines):
            return None
        docs = done_proof.document_windows(list(self.table.elements.values()))

        def same(a: dict, b: dict) -> bool:
            return (a.get("role"), a.get("x"), a.get("y")) == (b.get("role"), b.get("x"), b.get("y"))

        if docs is None or same(el, docs[-1][0]) or not any(same(el, v) for v, _ in docs[:-1]):
            return None
        newest = next((n for n, r in self.table.elements.items() if same(r, docs[-1][0])), None)
        target = f" (#{newest})" if newest is not None else ""
        return (
            f"{cmd.as_written} was not run: that text view is in an older document behind the new one you made "
            f"with cmd+n. Put the text in the new document's text view{target}, then check it there."
        )

    def _lets_go(self, cmd: Command) -> bool:
        """A release that lets go of something: any key, or the mouse while it is held."""
        if cmd.verb != "release":
            return False
        return cmd.args.get("key") != "mouse" or self._held_at is not None or self.gate.mouse_held()

    def _type_too_long(self, cmd: Command) -> str | None:
        """The refusal for a `type` line longer than the backend types in one
        line (Windows: `max_type_chars`, public #1260), else None. Refused here,
        not by the executor, so the run goes on and the model splits the text."""
        limit = getattr(getattr(self.executor, "backend", None), "max_type_chars", None)
        if cmd.verb != "type" or limit is None:
            return None
        return type_refusal(len(cmd.args.get("text", "")), limit)

    def _posted_nothing(self, cmd: Command, error: str) -> bool:
        """The executor refused `cmd` with `error` before posting any input,
        so the app surely did nothing with it. Without a client that says so
        (this base brain), never: a failed line may have run in part."""
        return False

    def _not_run(self, cmd: Command) -> None:
        """A line that did not run (refused, skipped, denied or failed) was
        planned at stream time as if it would: drop the focus it planned."""
        # And the pointer it may have planned: the next turn starts with none
        # (a bare move that failed, a line cut by an interrupt or a replan).
        # Kept out of _turn_not_run, which recover.py reads to judge lines.
        self._turn_unrun = True
        # Any line that did not run: a Return planned on carried focus after
        # it was planned as if it had (a type the repeat guard skipped).
        self._carried = self._carried_app = None
        self._carried_gen += 1
        if moves_focus(cmd):
            self._focus = None
            self._verified_focus = None
        if cmd.verb in MUTATING or cmd.verb in ("move", "release"):
            # Denied and skipped lines too: the task still meant to do them.
            self.acted.append((cmd, ExecResult(cmd, error="not run")))

    def _refuse(self, cmd: Command, timing: ActionTiming, assessment: asyncio.Task | None) -> None:
        self._not_run(cmd)
        if assessment is not None:
            assessment.cancel()
        timing.dispatched_t = self.clock.now()
        timing.extra["verdict"] = "deny"
        if not self.cfg.guide:
            # Background: never a `done` from a turn whose plan could not run.
            if self._refused_turn:
                self.confirmed.append(f"{cmd.as_written} (skipped: an earlier line was refused)")
            else:
                self._refused_turn = True
                if (why := self._type_too_long(cmd)) is not None:
                    n = len(cmd.args.get("text", ""))
                    self.confirmed.append(f"type ({n} characters) (refused: too long for one type line)")
                    self.feedback.append(f"{why} The rest of that turn was skipped.")
                    self.print(f"  REFUSED type of {n} characters: too long for one type line")
                    self._log("type_too_long", chars=n)
                    self._finish_timing(timing)
                    return
                if (why := self._compose_again(cmd)) is not None:
                    self._compose_told.add(element_name(cmd.args.get("element") or {}).strip().casefold())
                    self.confirmed.append(f"{cmd.as_written} (refused: its compose window is already open)")
                    self.feedback.append(f"{why} The rest of that turn was skipped.")
                    self.print(f"  REFUSED {cmd.raw}: compose window already open")
                    self._log("compose_again", line=cmd.as_written)
                    self._finish_timing(timing)
                    return
                if (why := self._type_behind(cmd)) is not None:
                    self.confirmed.append(f"{cmd.as_written} (refused: an older document behind the new one)")
                    self.feedback.append(f"{why} The rest of that turn was skipped.")
                    self.print(f"  REFUSED {cmd.raw}: an older document behind the new one")
                    self._log("type_behind", line=cmd.verb, el=cmd.args.get("el"))
                    self._finish_timing(timing)
                    return
                if (why := self._back_window(cmd)) is not None:
                    self.confirmed.append(f"{cmd.as_written} (refused: a field in a window behind the one in front)")
                    self.feedback.append(f"{why} The rest of that turn was skipped.")
                    self.print(f"  REFUSED {cmd.raw}: a field in a window behind the one in front")
                    self._log("back_window_refused", line=cmd.verb, el=cmd.args.get("el"))
                    self._finish_timing(timing)
                    return
                if self.cfg.private_drive:
                    self.confirmed.append(f"{cmd.as_written} (refused: private mode)")
                    if resolve_platform(self.cfg.platform) == "macos":
                        why = (
                            "in Private mode keys go only to the shared app, so system shortcuts (app search, "
                            "the app switcher) and screenshots do nothing"
                        )
                    else:
                        why = "in Private mode system shortcuts and screenshots are not sent"
                    self.feedback.append(
                        f"{cmd.as_written} refused: {why}. Work inside the shared app. "
                        "The rest of that turn was skipped."
                    )
                    self.print(f"  REFUSED {cmd.raw}: private mode")
                    self._log("private_refused", line=cmd.raw)
                    self._finish_timing(timing)
                    return
                self.confirmed.append(f"{cmd.as_written} (refused: background mode)")
                if not global_shortcut(cmd, self.cfg.platform, held=self.gate.held_keys()) and windows_background_chord(
                    cmd, self.cfg.platform
                ):
                    self.feedback.append(
                        f"{cmd.as_written} refused: in Background mode on Windows, keys with ctrl, alt, shift or "
                        f"win are not sent. {WINDOWS_BACKGROUND_CHORD_HOW} The rest of that turn was skipped."
                    )
                    self.print(f"  REFUSED {cmd.raw}: background mode, modifier keys on Windows")
                    self._log("background_refused", line=cmd.raw, why="windows_modifier_chord")
                    self._finish_timing(timing)
                    return
                can_open = self.cfg.app_client and resolve_platform(self.cfg.platform) == "macos"
                how = (
                    'To launch or switch to an app write open "App Name".'
                    if can_open
                    else "Work inside the app you are given, or click inside one of its windows."
                )
                self.feedback.append(
                    f"{cmd.as_written} refused: in Background mode keys reach only the app in front, so system "
                    f"shortcuts (app search, the app switcher) do nothing. {how} The rest of that turn was skipped."
                )
                self.print(f"  REFUSED {cmd.raw}: background mode")
                self._log("background_refused", line=cmd.raw)
            self._finish_timing(timing)
            return
        self.confirmed.append(f"{cmd.as_written} (refused: guide mode never acts)")
        self.feedback.append(
            f"{cmd.as_written} refused: Guide mode never acts. Show it with point, circle or arrow "
            "and let the user do it."
        )
        self.print(f"  REFUSED {cmd.raw}: guide mode")
        self._log("guide_refused", line=cmd.raw)
        self._finish_timing(timing)

    def refuses_draw(self, cmd: Command, timing: ActionTiming, assessment: asyncio.Task | None) -> bool:
        """Check a draw line once (capability and limits). True: refused here,
        with feedback for the model; the run goes on (a drawing is not an action)."""
        if cmd.verb not in SHOW_VERBS:
            return False
        if not self.cfg.draw and not self.cfg.app_client and not self.cfg.dry_run:
            # The live CLI (and a local session) has no overlay at all: not
            # even point and the v1 ink lines are shown (public #3573).
            why: str | None = "no screen overlay is available; use say to describe the location instead"
        elif cmd.verb in draw.ALL_DRAW_VERBS:
            why = self._draw_refusal(cmd)
        else:
            return False  # point goes out even to clients without `draw`
        timing.extra["draw_checked"] = True
        if why is None:
            return False
        if assessment is not None:
            assessment.cancel()
        timing.dispatched_t = self.clock.now()
        timing.extra["verdict"] = "deny"
        timing.extra["soft"] = True
        self.confirmed.append(f"{cmd.as_written} (not drawn: {why})")
        self.feedback.append(f"{cmd.as_written} not drawn: {why}")
        self.print(f"  NOT DRAWN {cmd.raw}: {why}")
        self._log("draw_refused", line=cmd.raw, reason=why)
        self._finish_timing(timing)
        return True

    def skips_past_stroke_limit(self, cmd: Command, timing: ActionTiming, assessment: asyncio.Task | None) -> bool:
        """Count a line against this turn's mouse-drawing limits, once, in
        command order. True: it went past a limit, or an earlier line did, so
        it is skipped. A drawing is otherwise bounded only by the model's
        reply, and the prompt's limit is only text. Not a denial: the run goes
        on, and the model finishes the drawing on the next turn."""
        timing.extra["stroke_checked"] = True
        why = self._stroke_limit(cmd)
        if why is None:
            return False
        first = not self._stroke_capped
        self._stroke_capped = True
        self._not_run(cmd)
        if assessment is not None:
            assessment.cancel()
        if cmd.verb == "hold" and cmd.args.get("key") == "mouse":
            self._hold_points.pop(id(cmd), None)
            self._planned_held.discard("mouse")  # the button never goes down
        timing.dispatched_t = self.clock.now()
        timing.extra["verdict"] = "deny"
        timing.extra["soft"] = True
        timing.extra["stroke_limit"] = True
        self.confirmed.append(f"{cmd.as_written} (skipped: {why})")
        if first:
            self.feedback.append(
                f"{cmd.as_written} and the rest of that turn were skipped: {why}. One turn draws at most "
                f"{MAX_STROKES_PER_TURN} strokes and {MAX_STROKE_POINTS} move points in one stroke; "
                "look at the new screenshot and draw the rest now."
            )
            self.print(f"  SKIPPED {cmd.raw}: {why}")
            self._log("stroke_limit", line=cmd.raw, reason=why)
        self._finish_timing(timing)
        return True

    def _stroke_limit(self, cmd: Command) -> str | None:
        """Why a line may not run under this turn's drawing limits, or None.
        Counts strokes (`drag`, `hold mouse`) and moves while the button is
        held. Once a line went past, every later line of the turn is skipped,
        except a release: letting go of what is held always runs."""
        held = self._held_at is not None or self.gate.mouse_held()
        if self._stroke_capped:
            if cmd.verb == "release" and (cmd.args.get("key") != "mouse" or held):
                return None
            return "an earlier line went past the drawing limit"
        if cmd.verb == "drag" or (cmd.verb == "hold" and cmd.args.get("key") == "mouse"):
            if self._turn_strokes >= MAX_STROKES_PER_TURN:
                return f"more than {MAX_STROKES_PER_TURN} strokes in one turn"
            self._turn_strokes += 1
            if cmd.verb == "hold":
                self._stroke_points = 0
        elif cmd.verb == "move" and held:
            if self._stroke_points >= MAX_STROKE_POINTS:
                return f"more than {MAX_STROKE_POINTS} move points in one stroke"
            self._stroke_points += 1
        return None

    def _draw_refusal(self, cmd: Command) -> str | None:
        """Why a draw line may not go out (capability, limits), or None."""
        if not self.cfg.draw and not draw.is_legacy(cmd):
            return (
                "this client cannot draw that; use say, point, or plain circle, arrow and highlight "
                "lines without labels, ids or options"
            )
        return self.draw_budget.check(cmd, self.clock.now())

    def draw_event(self, kind: str, ids: list[str] | None = None, by: str = "user") -> None:
        """The client reported something about the drawings (`draw.event`)."""
        if kind == "cleared":
            self.draw_budget.cleared()
        elif kind == "dismissed":
            self.draw_budget.dismissed(ids or [])
        line = draw.feedback_line(kind, ids, by)
        # The same news twice tells the model nothing new (a drawing that
        # settled twice, a repeated pause): keep the first copy.
        if line not in self.feedback:
            self.feedback.append(line)

    async def _edge_press(self, cmd: Command, frame: Frame) -> str | None:
        """EDGE_PRESS for a press #N on a link, button, row or cell of a
        browser page (not in a menu, popover, sheet or dialog layer) whose
        centre is on the edge of the page's visible area; EDGE_CLICK for a
        coordinate click or double click whose point is there (not on a
        listed element of such a layer; pixel coordinates only). None
        otherwise, and always when that area is not known."""
        if self.table is None or not is_browser(self.table.app or self.fresh_front()):
            return None
        line = cmd.as_written
        if cmd.verb == "el_press":
            el = cmd.args.get("element")
            if not isinstance(el, dict) or el.get("role") not in EDGE_PRESS_ROLES or el.get("layer"):
                return None
            if not all(isinstance(el.get(k), int | float) for k in ("x", "y", "w", "h")):
                return None
            edge = await self._edge_band(el["x"] + el["w"] / 2, el["y"] + el["h"] / 2, frame)
            if edge is None:
                return None
            return EDGE_PRESS.format(line=line, n=cmd.args.get("el"), edge=edge, way="up" if edge == "top" else "down")
        if cmd.verb not in ("click", "double") or "x" not in cmd.args or self.space == NORM1000:
            return None
        x, y = cmd.args["x"], cmd.args["y"]
        hit = self._hit(x, y)
        if hit is not None and hit.get("layer"):
            return None
        edge = await self._edge_band(x, y, frame)
        if edge is None:
            return None
        return EDGE_CLICK.format(line=line, edge=edge, way="up" if edge == "top" else "down")

    async def _edge_band(self, cx: float, cy: float, frame: Frame) -> str | None:
        """ "top" or "bottom" when a point lies on that edge of the page's
        visible area (within EDGE_PRESS_PX of it, or up to EDGE_PRESS_PAST_PX
        past its bottom), else None. The area is a listed web area's rect,
        else the bottom of the app's window (target_windows); the bottom
        counts only when it ends EDGE_PRESS_SCREEN_PX above the screen's
        bottom."""
        areas = (
            [
                a
                for a in self.table.elements.values()
                if a.get("role") in WEB_AREA_ROLES
                and all(isinstance(a.get(k), int | float) for k in ("x", "y", "w", "h"))
                and a["x"] <= cx <= a["x"] + a["w"]
            ]
            if self.table is not None
            else []
        )
        if areas:
            a = min(areas, key=lambda r: r["w"] * r["h"])
            if cy <= a["y"] + EDGE_PRESS_PX:
                return "top"
            bottom = a["y"] + a["h"]
            if (
                bottom - EDGE_PRESS_PX <= cy <= bottom + EDGE_PRESS_PAST_PX
                and bottom <= frame.height - EDGE_PRESS_SCREEN_PX
            ):
                return "bottom"
            return None
        if cy < frame.height / 2:
            return None  # a window rect gives only the page's bottom
        if self._edge_windows is None or self._edge_windows[0] != frame.seq:
            self._edge_windows = (frame.seq, await self.target_windows(frame))
        wins = self._edge_windows[1]
        if not wins:
            return None
        beside = [r for r in wins if r[0] <= cx <= r[0] + r[2]]
        if any(r[1] + EDGE_PRESS_PX < cy < r[1] + r[3] - EDGE_PRESS_PX for r in beside):
            return None  # well inside a window of the app: shown
        if any(
            r[1] < cy
            and r[1] + r[3] - EDGE_PRESS_PX <= cy <= r[1] + r[3] + EDGE_PRESS_PAST_PX
            and r[1] + r[3] <= frame.height - EDGE_PRESS_SCREEN_PX
            for r in beside
        ):
            return "bottom"
        return None

    def _mail_body_click(self, cmd: Command) -> str | None:
        """MAIL_BODY_CLICK for a coordinate click or double click that lands on
        no element of this turn's table below the Subject field of a Mail
        compose window (the table lists Mail.subjectField; the point is under
        its bottom edge and within 200 px of it sideways). None otherwise."""
        if cmd.verb not in ("click", "double") or "x" not in cmd.args or self.table is None:
            return None
        subject = next(
            ((n, el) for n, el in self.table.elements.items() if _mail_subject_row(el)),
            None,
        )
        if subject is None:
            return None
        n, el = subject
        x, y = cmd.args["x"], cmd.args["y"]
        below = y >= el["y"] + el["h"]
        beside = el["x"] - 200 <= x <= el["x"] + el["w"] + 200
        if not (below and beside) or self._hit(x, y) is not None:
            return None
        return MAIL_BODY_CLICK.format(line=cmd.as_written, n=n)

    def _ad_player_press(self, cmd: Command) -> str | None:
        """AD_PLAYER_PRESS for a press that would pause the ad: press #N on
        the player's button while it reads Pause, or press k while the
        table's player button reads Pause, when this turn's table shows the
        ad's mark beside the player in a play task (done_proof.ad_playing).
        A press while the button reads Play runs. None otherwise (and always
        once the mark is gone)."""
        if self.table is None:
            return None
        rows = list(self.table.elements.values())
        if cmd.verb == "el_press":
            if table_proof.player_state(cmd.args.get("element")) != "pause":
                return None
        elif cmd.verb == "press" and [str(k).lower() for k in cmd.args.get("keys", ())] == ["k"]:
            if not any(table_proof.player_state(el) == "pause" for el in rows):
                return None
        else:
            return None
        if done_proof.ad_playing(self.task or "", rows) is None:
            return None
        return AD_PLAYER_PRESS.format(line=cmd.as_written)

    def _ad_skip_note(self, table: ElementTable | None) -> str | None:
        """AD_SKIP_LISTED once per run: the first turn whose table lists the
        ad's Skip button while the ad mark shows, before any send-back too
        (real-202: Skip was listed from turn 5 with "Sponsored"
        beside the player; the planner waited 3, 3 and 5 s and pressed the
        title, the early done was refused for the ad, never a written one, so
        the note never came and the run ran out of turns)."""
        if self._ad_skip_told or table is None:
            return None
        skip = _ad_skip_row(table.elements)
        if skip is None or done_proof.ad_playing(self.task or "", list(table.elements.values())) is None:
            return None
        self._ad_skip_told = True
        return AD_SKIP_LISTED.format(n=skip[0], name=skip[1])

    def _undo_send_note(self, table: ElementTable | None) -> str | None:
        """UNDO_SEND_NOTE once per run: the first turn of a send task
        (_send_task_judged) whose table lists a button named Undo Send, after
        a line the user confirmed ran that was not a compose opener
        (_confirmed_send_ran). Planner text only: a later Send still meets
        the gate's repeat-send ask."""
        if self._undo_send_told or table is None or not self._send_task_judged(self.task or ""):
            return None
        listed = any(
            isinstance(el, dict)
            and el.get("role") in ("AXButton", "button")
            and element_name(el).strip().casefold() == "undo send"
            for el in table.elements.values()
        )
        if not listed or not self._confirmed_send_ran():
            return None
        self._undo_send_told = True
        return UNDO_SEND_NOTE

    def _result_row_click(self, cmd: Command) -> str | None:
        """RESULT_ROW_CLICK for a coordinate click or double click that lands on
        no element of this turn's table while its address field shows a search
        results address (named_press.results_address), when a listed link's centre is on
        the click's row (within RESULT_ROW_PX up or down) to its right: the
        result's title beside the picture clicked. The nearest such link is
        named. None otherwise."""
        if cmd.verb not in ("click", "double") or "x" not in cmd.args or self.table is None:
            return None
        els = self.table.elements
        x, y = cmd.args["x"], cmd.args["y"]
        if named_press.results_address(els.values()) is None or self._hit(x, y) is not None:
            return None
        row = [
            (el["x"] - x, n)
            for n, el in els.items()
            if el.get("role") in LINK_ROLES
            and not el.get("covered")
            and el["x"] > x
            and abs(el["y"] + el["h"] / 2 - y) <= RESULT_ROW_PX
        ]
        if not row:
            return None
        return RESULT_ROW_CLICK.format(line=cmd.as_written, n=min(row)[1])

    def _slider_under(self, cmd: Command) -> tuple[str, int, dict] | None:
        """The slider row of this turn's table under a drag's release point,
        with its line, or None (pixel coordinates only: the note names x)."""
        if self.table is None or self.space == NORM1000 or "x2" not in cmd.args:
            return None
        x, y = cmd.args["x2"], cmd.args["y2"]
        hits = [
            (el["w"] * el["h"], n, el)
            for n, el in self.table.elements.items()
            if el.get("role") in SLIDER_ROLES
            and not el.get("covered")
            and el["x"] <= x < el["x"] + el["w"]
            and el["y"] <= y < el["y"] + el["h"]
        ]
        if not hits:
            return None
        _, n, el = min(hits, key=lambda h: (h[0], h[1]))
        return cmd.as_written, n, dict(el)

    def _sent_note(self) -> str | None:
        """SENT_ONCE_NOTE once per task, on the first turn after a send line
        ran in an earlier turn of this task (`_sent`). Planner text only: a
        second send still asks (_resend_verdict), as before."""
        if self._sent_noted == self.task:
            return None
        # Only a line that sends: a Send control or a Return. The send record
        # also holds a Reply or Forward press (the gate asks about those
        # too), and the note after a Reply said a message had gone out.
        earlier = [
            t
            for t, (how, where, _) in self._sent
            if t < self._turn_no and ("send" in where or "return" in how or "enter" in how)
        ]
        if not earlier:
            return None
        self._sent_noted = self.task
        when = f"turn {earlier[0]}" if earlier[0] >= 1 else "an earlier step"
        return SENT_ONCE_NOTE.format(when=when)

    def _app_tips(self, table: ElementTable | None) -> list[str]:
        """The built-in app notes this turn's table calls for (brain.tips),
        each once per task. The lines they read are this task's only: none
        when the record spans another task's text."""
        rec = table_proof.record_for(self)
        lines = list(rec.lines) if rec.same_task(self.task or "") else []
        return app_tips.due(self.task, table, lines, self._tips_given)

    def _reminders_date_note(self, table: ElementTable | None) -> str | None:
        """REMINDERS_DATE_NOTE once per task, on the first turn whose table is
        Reminders' with an "Add Date" text field (a reminder being edited)."""
        if table is None or not names_app("Reminders", table.app or "") or self._reminders_noted == self.task:
            return None
        if not any(
            el.get("role") in TEXT_FIELD_ROLES and element_name(el).strip() == "Add Date"
            for el in table.elements.values()
        ):
            return None
        self._reminders_noted = self.task
        return REMINDERS_DATE_NOTE

    def _quick_event_note(self, table: ElementTable | None) -> str | None:
        """QUICK_EVENT_NOTE once per task, on the first turn whose Calendar
        table lists the Quick Event field, when the task gives a length. None
        otherwise (not macOS, Dry run, no length, no field)."""
        if table is None or self._quick_event_noted == self.task or not names_app("Calendar", table.app or ""):
            return None
        if self.cfg.dry_run or resolve_platform(self.cfg.platform) != "macos":
            return None
        m = done_state.EVENT_LENGTH.search(self.task or "")
        if m is None:
            return None
        if not any(
            el.get("id") in QUICK_EVENT_IDS or element_name(el).strip() == "New Quick Event"
            for el in table.elements.values()
        ):
            return None
        self._quick_event_noted = self.task
        return QUICK_EVENT_NOTE.format(length=m.group().strip())

    def _slider_drag_note(self, table: ElementTable | None) -> str | None:
        """SLIDER_DRAG_NOTE when the last drag onto a slider changed its value:
        the same slider (role, name, same place) in this turn's table reads
        another value. Once per slider per task; None otherwise."""
        pending, self._slider_drag = self._slider_drag, None
        if pending is None or table is None:
            return None
        line, n, before = pending
        name = str(before.get("title") or before.get("label") or "").strip()
        if not name or name in self._slider_told:
            return None
        for m, el in table.elements.items():
            same = (
                el.get("role") == before.get("role")
                and str(el.get("title") or el.get("label") or "").strip() == name
                and abs(el["x"] - before["x"]) <= 4
                and abs(el["y"] - before["y"]) <= 4
            )
            if not same:
                continue
            old, new = before.get("value"), el.get("value")
            if old is None or new is None or str(old) == str(new):
                return None
            self._slider_told.add(name)
            left, right = before["x"], before["x"] + before["w"]
            note = SLIDER_DRAG_NOTE.format(line=line, n=m, name=name, old=old, new=new, left=left, right=right)
            if (pct := SLIDER_PERCENT.search(self.task or "")) is not None and 0 <= int(pct.group(1)) <= 100:
                # real-046: 0.44 after one drag for "50%", then
                # three more drags walked it off to 0.26 by the last turn.
                p = int(pct.group(1))
                note += " " + SLIDER_TARGET_NOTE.format(pct=p, x=round(left + (right - left) * p / 100))
            return note
        return None

    def _shortcut_mod(self) -> str:
        return "cmd" if resolve_platform(self.cfg.platform) == "macos" else "ctrl"

    def _help_search_note(self, cmd: Command, res: ExecResult, focus: dict | None) -> str | None:
        """HELP_SEARCH_NOTE for a type line that ran into the Help menu's
        search field: its ack names the field it typed into, its element is
        that field (type #N), or the focus before it was. Once per task."""
        if self._help_search_told or res.error is not None or cmd.verb not in ("type", "el_type"):
            return None
        observed = res.observed if isinstance(res.observed, dict) else {}
        el = cmd.args.get("element") if cmd.verb == "el_type" else focus
        names = (observed.get("focus_name"), el.get("title") if isinstance(el, dict) else None)
        if HELP_SEARCH_FIELD not in names:
            return None
        self._help_search_told = True
        return HELP_SEARCH_NOTE

    def _copy_note(self, cmd: Command, res: ExecResult, verdict: Verdict, focus: dict | None) -> str | None:
        """COPIED_TEXT_NOTE for a copy chord (press cmd+c, ctrl+c off macOS)
        that ran and whose client report holds the copied text (the result's
        copied_text, else observed copied_text). COPIED_COUNT_NOTE instead
        when the copy came from a password or credential field: the focus
        before the line was one or has a name the element table masks
        (_secret_named), its ack said so (focus_secure), the gate's
        reason named one, a password
        field was found this task, or the text holds a typed password. None
        otherwise."""
        keys = {str(k).lower() for k in cmd.args.get("keys", ())} if cmd.verb == "press" else set()
        if res.error is not None or keys != {self._shortcut_mod(), "c"}:
            return None
        text = getattr(res, "copied_text", None)
        if text is None and isinstance(res.observed, dict):
            text = res.observed.get("copied_text")
        if (
            text is None
            and isinstance(res.observed, dict)
            and res.observed.get("copy_selection") == "none"
            and "copied" not in res.observed
        ):
            return NOTHING_COPIED_NOTE.format(line=cmd.as_written)
        if not isinstance(text, str) or not text.strip():
            return None
        n = len(text)
        if (
            secure_field(focus)
            or _secret_named(focus)
            or self._secure_focus
            or (isinstance(res.observed, dict) and res.observed.get("focus_secure") == "true")
            or typed_kind(verdict.reason) in ("password", "credential")
            or holds_password(text)
        ):
            return COPIED_COUNT_NOTE.format(line=cmd.as_written, n=n)
        start = " ".join(_copied_start(text).split())
        if len(start) > COPIED_TEXT_CHARS:
            start = start[:COPIED_TEXT_CHARS].rstrip() + "..."
        return COPIED_TEXT_NOTE.format(line=cmd.as_written, n=n, start=start.replace('"', "'"))

    def _no_such_command(self, prose: list[str]) -> list[str]:
        """NO_SUCH_COMMAND_NOTE for each line of a reply that ran nothing whose
        first word is a NO_SUCH_COMMAND word, once per word per task. Only the
        word is named, never the rest of the line (it may hold typed text)."""
        out = []
        for line in prose:
            m = re.match(r"[A-Za-z-]+", line.strip())
            word = m.group(0).lower() if m else ""
            how = NO_SUCH_COMMAND.get(word)
            if how is None or word in self._verb_told:
                continue
            self._verb_told.add(word)
            out.append(NO_SUCH_COMMAND_NOTE.format(word=word, how=how.format(mod=self._shortcut_mod())))
        return out

    def _stale_focused_note(self, cmd: Command) -> str | None:
        """STALE_FOCUSED_FIELD for a coordinate click the client held back as
        stale_target, when the client's last focus report names an editable
        field and this turn's table lists that field under the click point
        (same role and name). Once per line per task; None otherwise, and
        the generic feedback stays. A password field never gets it."""
        if cmd.verb not in ("click", "double") or "x" not in cmd.args or self.table is None:
            return None
        line = self._line_key(cmd)
        if line in self._stale_told:
            return None
        focus = self.client_focus()
        if not isinstance(focus, dict):
            return None
        role, name = focus.get("role"), str(focus.get("title") or "").strip()
        if role not in TEXT_ROLES or role in ("AXSecureTextField", "password") or not name:
            return None
        x, y = cmd.args["x"], cmd.args["y"]
        hits = [
            (el["w"] * el["h"], n, el)
            for n, el in self.table.elements.items()
            if not el.get("covered") and el["x"] <= x < el["x"] + el["w"] and el["y"] <= y < el["y"] + el["h"]
        ]
        if not hits:
            return None
        _, n, el = min(hits, key=lambda h: (h[0], h[1]))
        el_name = str(el.get("title") or el.get("label") or "").strip()
        if el.get("role") != role or el_name.casefold() != name.casefold() or secure_field(el):
            return None  # secure_field: a client may mark a password field secure on an ordinary role
        self._stale_told.add(line)
        return STALE_FOCUSED_FIELD.format(line=cmd.as_written, n=n, name=el_name)

    def _stale_click_hint(self, cmd: Command, error: object) -> str:
        """For a click or double click the client refused as stale (the
        screen there changed after the screenshot the line was written on,
        as Finder's sidebar dims once a click selects a file in the list):
        the element of this turn's table at that point, as `press #N`, which
        the client checks on the screen as it is when it runs, and that the
        lines after it did not run. Feedback only; "" otherwise."""
        if str(error).split(":")[0] != "stale_target" or cmd.verb not in ("click", "double") or "x" not in cmd.args:
            return ""
        if self.table is None or self.space == NORM1000:
            return ""
        x, y = cmd.args["x"], cmd.args["y"]
        hits = [
            (el["w"] * el["h"], n, el)
            for n, el in self.table.elements.items()
            if not el.get("covered")
            and el.get("role") not in SECURE_ROLES
            and el["x"] <= x < el["x"] + el["w"]
            and el["y"] <= y < el["y"] + el["h"]
        ]
        if not hits:
            return ""
        _, n, el = min(hits, key=lambda h: (h[0], h[1]))
        # The note is read with the next turn's list, where the numbers may be
        # others (real-204: #31 was the seek button here and the channel
        # watermark there): the element is kept, and _renumber_stale_hints
        # numbers it from the list that turn sends.
        mark = f"{STALE_HINT_MARK}{len(self._stale_hint_els)}{STALE_HINT_MARK}"
        self._stale_hint_els[mark] = el
        return (
            ". The screen there changed after the screenshot this line was written on (a line before it changed "
            "it), so nothing was clicked and the lines after it did not run." + mark
        )

    def _stale_suggestion(self, el: dict, table: ElementTable | None) -> str:
        """The element a stale click meant, named for the list the planner
        gets this turn: `press #N` with that list's number when one row of it
        has the same role and name; otherwise `press "Name"` with no number
        (a press by name finds it on the screen as it is when it runs); ""
        for an element with no name."""

        def shown(row: dict) -> str:
            # A text row may have only its value (Finder's sidebar "Documents").
            return element_name(row).strip() or (row.get("value") if isinstance(row.get("value"), str) else "").strip()

        role, name = el.get("role"), shown(el)
        if not name or role in SECURE_ROLES:
            return ""
        rows = []
        if table is not None:
            rows = [
                (m, row)
                for m, row in table.elements.items()
                if row.get("role") == role and shown(row) == name and not row.get("covered")
            ]
        if len(rows) == 1:
            m, row = rows[0]
            return (
                f" #{m} {element_describe(row)} is there: write press #{m} to press it on the screen as it is when "
                "it runs, then the lines that were skipped."
            )
        return (
            f" It was {element_describe(el)}: to press it, write press {quote(name)} (a press by name finds it on "
            "the screen as it is when it runs), then the lines that were skipped."
        )

    def _renumber_stale_hints(self, table: ElementTable | None) -> None:
        """Fill each stale-click note in this turn's feedback with the
        element as this turn's list numbers it (_stale_suggestion)."""
        if not self._stale_hint_els:
            return
        for i, text in enumerate(self.feedback):
            for mark in [m for m in self._stale_hint_els if m in text]:
                text = text.replace(mark, self._stale_suggestion(self._stale_hint_els.pop(mark), table))
            self.feedback[i] = text
        self._stale_hint_els.clear()

    def _hit(self, x: int, y: int) -> dict | None:
        """The smallest element of this turn's table under a point, or None."""
        return self._hit_in(self.table, x, y)

    @staticmethod
    def _hit_in(table: ElementTable | None, x: int, y: int) -> dict | None:
        """The smallest element of `table` in view under a point, or None."""
        if table is None:
            return None
        hits = [
            (el["w"] * el["h"], n, el)
            for n, el in table.elements.items()
            # A row behind another app's window is not what a point there reaches.
            if not el.get("covered") and el["x"] <= x < el["x"] + el["w"] and el["y"] <= y < el["y"] + el["h"]
        ]
        return min(hits, key=lambda h: (h[0], h[1]))[2] if hits else None

    def _gate_hits(self, x: int, y: int) -> list[dict | None]:
        """What the gate judges a pixel line at a point by: the smallest
        element in view there (`_hit`, what the click lands on) and, when it
        differs, the smallest one counting those out of view (`offscreen`),
        which is the element main judged. The line asks if either would: a
        collapsed "Delete account" item over a visible "Save" still asks."""
        hit = self._hit(x, y)
        table = self.table
        if table is None or not table.offscreen:
            return [hit]
        hits = [
            (el["w"] * el["h"], i, el)
            for i, el in enumerate([*table.elements.values(), *table.offscreen])
            if not el.get("covered") and el["x"] <= x < el["x"] + el["w"] and el["y"] <= y < el["y"] + el["h"]
        ]
        pick = min(hits, key=lambda h: (h[0], h[1]))[2] if hits else None
        return [hit] if pick is None or pick is hit else [hit, pick]

    def _table_changed(self, table: ElementTable | None) -> bool:
        """True when `table` is no longer the active, readable, newest table
        (including resized replacement tables or a resized newer frame)."""
        if table is None or self.table is not table or self._table_blind() or self._newer_table() is not None:
            return True
        latest = getattr(self.elements, "latest", None) if self.elements is not None else None
        if latest is not None and latest is not table and latest.table != table.table:
            return True
        newest = self.ring.newest() if getattr(self, "ring", None) is not None else None
        return newest is not None and not table.fits(newest.width, newest.height)

    def _point_is_unambiguous(self, table: ElementTable, n: int, el: dict, x: int, y: int) -> bool:
        """True when `el` is the sole unambiguous element at `(x, y)` (neither
        smaller/equal controls, overlapping text fields, offscreen elements,
        partial/other-layer row overlaps, nor actionable controls overlap it)."""
        if not (el["x"] <= x < el["x"] + el["w"] and el["y"] <= y < el["y"] + el["h"]):
            return False
        if self._gate_hits(x, y) != [el]:
            return False
        area = el["w"] * el["h"]
        ex1, ey1 = el["x"] + el["w"], el["y"] + el["h"]

        def _ambiguous(other: dict) -> bool:
            if other.get("covered"):
                return False
            if not (other["x"] <= x < other["x"] + other["w"] and other["y"] <= y < other["y"] + other["h"]):
                return False
            role = other.get("role")
            if secure_field(other):
                return True
            if other["w"] * other["h"] <= area:
                return True
            if role in TEXT_ROLES or role in PROMOTE_BLOCKING_ROLES:
                return True
            if role in CONTAINING_ACTIONABLE:
                contains = (
                    other["x"] <= el["x"]
                    and other["y"] <= el["y"]
                    and other["x"] + other["w"] >= ex1
                    and other["y"] + other["h"] >= ey1
                )
                return not (contains and other.get("layer") == el.get("layer"))
            return False

        for m, other in table.elements.items():
            if m != n and _ambiguous(other):
                return False
        for off in table.offscreen:
            if _ambiguous(off):
                return False
        return True

    def _promoted_stale(self, cmd: Command) -> bool:
        """True when a promoted `type #N` no longer stands safely (left
        Background mode, table changed/resized/blind, element missing, focus
        switched, unconfirmed password focus reported, or keys/mouse held)."""
        if not cmd.args.get("promoted"):
            return False
        if not self.cfg.background:
            return True
        table = self.table
        if self._table_changed(table) or table is None or table.table != cmd.args.get("table"):
            return True
        if table.get(cmd.args.get("el")) is not cmd.args.get("element"):
            return True
        if self._focus_unknown_after_switch() or self._focus_report_pending():
            return True
        if self._planned_held or self.gate.held_keys() or self.gate.mouse_held():
            return True
        if not cmd.args.get("secure_confirmed"):
            if self._secure_focus or self._reported_secure_focus() is not None:
                return True
            if (cf := self.client_focus()) is not None and secure_field(cf):
                return True
        return False

    def _overlap_margin(self, table: ElementTable) -> tuple[int, int]:
        """Screenshot pixels around an element's centre to validate for the
        fallback click: `ElementCheck.tolerance` allows 1pt of frame shift on
        each side (moving the live centre up to 1.5pt), plus pixel rounding.
        Scaled from the frame's display geometry so Retina or zoomed captures
        map that drift to the right number of screenshot pixels."""
        px_per_pt_x = px_per_pt_y = 1.0
        ring = getattr(self, "ring", None)
        frame = ring.newest() if ring is not None else None
        if frame is not None and (frame.width, frame.height) == (table.width, table.height):
            w_pt = h_pt = None
            d = frame.display
            if d is not None and d.width_pt > 0 and d.height_pt > 0:
                w_pt, h_pt = d.width_pt, d.height_pt
            else:
                region = frame.meta.get("region")
                if (
                    isinstance(region, list)
                    and len(region) == 4
                    and all(
                        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
                        for v in region[2:]
                    )
                ):
                    w_pt, h_pt = float(region[2]), float(region[3])
                else:
                    session = getattr(getattr(self, "executor", None), "s", None)
                    displays = getattr(session, "displays", None)
                    info = displays.get(frame.meta.get("display")) if isinstance(displays, dict) else None
                    if isinstance(info, dict):
                        tw, th = info.get("width_pt"), info.get("height_pt")
                        if all(
                            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
                            for v in (tw, th)
                        ):
                            w_pt, h_pt = float(tw), float(th)
            if w_pt and h_pt:
                px_per_pt_x, px_per_pt_y = table.width / w_pt, table.height / h_pt
        return (
            max(2, math.ceil(1.5 * px_per_pt_x) + 1),
            max(2, math.ceil(1.5 * px_per_pt_y) + 1),
        )

    # Bare `type` -> `type #N` promotion applies only when ALL hold: macOS,
    # Background mode (`cfg.background`; false in Drive), not Guide; a plain
    # one-line bare `type` immediately after a succeeded single left click or
    # `press #N`/`focus #N`; an unambiguous enabled, unclipped, non-password
    # AXTextField/AXTextArea/AXSearchField in the fresh (unchanged, readable,
    # non-truncated) table, with no blocking/overlapping control at the click
    # or field centre and no held keys/mouse, unknown/pending focus report,
    # or stale target.
    def _type_target_for(self, cmd: Command) -> tuple[ElementTable, int, dict] | None:
        """The macOS text field a successful click, press or focus just
        targeted, if an immediately following bare `type` may be promoted to
        `type #N` into it. None when the line cannot name one safely."""
        if self.cfg.guide or not self.cfg.background or resolve_platform(self.cfg.platform) != "macos":
            return None
        table = self.table
        if self._table_changed(table):
            return None
        assert table is not None
        if table.truncated:
            # A capped table may omit a control sitting over the field's centre;
            # the client's fallback click there could activate it unassessed.
            return None
        if self._focus_unknown_after_switch() or self._secure_focus or self._reported_secure_focus() is not None:
            return None
        if (cf := self.client_focus()) is not None and secure_field(cf):
            return None
        if self._planned_held or self.gate.held_keys() or self.gate.mouse_held():
            return None
        v, a = cmd.verb, cmd.args
        if v == "click":
            if "x" not in a or a.get("button", "left") != "left" or a.get("count", 1) != 1:
                return None
            x, y = a["x"], a["y"]
            hits = [
                (el["w"] * el["h"], n, el)
                for n, el in table.elements.items()
                if not el.get("covered") and el["x"] <= x < el["x"] + el["w"] and el["y"] <= y < el["y"] + el["h"]
            ]
            if not hits:
                return None
            _, n, el = min(hits, key=lambda h: (h[0], h[1]))
            # Validate the 3x3 pixel neighborhood around the click so display-to-shot
            # rounding cannot resolve a boundary click to an adjacent field.
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if not self._point_is_unambiguous(table, n, el, x + dx, y + dy):
                        return None
        elif v in ("el_press", "el_focus"):
            n, el = a.get("el"), a.get("element")
            if a.get("table") != table.table or not isinstance(n, int) or table.get(n) is not el:
                return None
        else:
            return None
        if not isinstance(el, dict):
            return None
        if el.get("role") not in MAC_TYPE_ROLES or secure_field(el):
            return None
        if el.get("covered") or el.get("enabled") is False:
            return None
        if el.get("w", 0) <= 0 or el.get("h", 0) <= 0:
            return None
        # The Mac client clips element rects to the display edge; exclude
        # potentially clipped fields whose unclipped AX centre can differ.
        if el["x"] < 0 or el["y"] < 0 or el["x"] + el["w"] >= table.width - 2 or el["y"] + el["h"] >= table.height - 2:
            return None
        # macOS `type #N` may fall back to clicking the element's centre if AX
        # focus fails, and `ElementCheck.tolerance` permits 1pt of frame shift:
        # validate a neighborhood around the centre so neither rounding nor
        # permitted frame drift can land on an adjacent control.
        cx, cy = el["x"] + el["w"] // 2, el["y"] + el["h"] // 2
        mx, my = self._overlap_margin(table)
        for dx in range(-mx, mx + 1):
            for dy in range(-my, my + 1):
                if not self._point_is_unambiguous(table, n, el, cx + dx, cy + dy):
                    return None
        return table, n, el

    def _promoted_posted_nothing(self, cmd: Command, error: str | None) -> bool:
        """True when a promoted `type #N` error proves no text was posted."""
        if not cmd.args.get("promoted") or not error:
            return False
        if self._promoted_aborted:
            return True
        code = error.split(":", 1)[0].strip()
        if code == "stale_target":
            # A client `stale_target` reply can arrive after AX value write
            # failed verification, so never clear typed gate state (even if a
            # frame hold arrived after dispatch).
            return False
        return code in PROMOTED_NO_INPUT_CODES or self._posted_nothing(cmd, error)

    def _promoted_unsent(self, cmd: Command, res: ExecResult) -> bool:
        """After a promoted `type #N` went to the executor: True when it
        posted no text (aborted before the wire, never sent, or refused with
        a code the client returns before typing), so its gate state is undone."""
        if not cmd.args.get("promoted") or res.error is None:
            return False
        s = getattr(self.executor, "s", None)
        if self._promoted_aborted or (s is not None and getattr(s, "sent_cmd_id", None) != getattr(s, "cmd_id", None)):
            self._promoted_aborted = True
            return True
        return self._promoted_posted_nothing(cmd, res.error)

    def _promote_type(self, cmd: Command, target: tuple[ElementTable, int, dict]) -> Command | None:
        """The bare `type` as `type #N`, when its adjacent click, press or
        focus target still stands and the text is one plain line; else None."""
        if cmd.verb != "type" or not plain_line(cmd.args["text"]):
            return None
        if self.cfg.guide or not self.cfg.background or resolve_platform(self.cfg.platform) != "macos":
            return None
        table, n, el = target
        if self._table_changed(table) or table.get(n) is not el:
            return None
        if (
            self._focus_unknown_after_switch()
            or self._focus_report_pending()
            or self._secure_focus
            or self._reported_secure_focus() is not None
        ):
            return None
        if (cf := self.client_focus()) is not None and secure_field(cf):
            return None
        if self._planned_held or self.gate.held_keys() or self.gate.mouse_held():
            return None
        text = cmd.args["text"]
        return Command(
            "el_type",
            {"el": n, "element": el, "table": table.table, "text": text, "promoted": True},
            f"type #{n} {quote(text)}",
            cmd.index,
            source=cmd.as_written,
        )

    @staticmethod
    def _strictest(a: Verdict, b: Verdict | None) -> Verdict:
        if b is None:
            return a
        rank = {"allow": 0, "confirm": 1, "deny": 2}
        if (rank.get(b.action, 2), b.force) > (rank.get(a.action, 2), a.force):
            if b.risk is None and a.risk is not None:
                return replace(b, risk=a.risk, decision_ms=a.decision_ms, backend=a.backend)
            return b
        return a

    def _escalate_promoted(self, cmd: Command, context: str, plan: dict, base: Verdict) -> Verdict:
        """The bare `type` verdict `base`, escalated by the element checks of
        the promoted `type #N` line it becomes: stricter only, never fast."""
        gate = self.gate
        held = plan.get("held", ())
        targets = plan.get("targets", ())
        app = plan.get("app")
        screen = plan.get("screen", ())
        out = replace(base, fast=False)
        out = self._strictest(out, gate.rule_check(cmd, held))
        out = self._strictest(out, gate.system_check(cmd, held, "", targets, app=app, screen=screen))
        out = self._strictest(out, gate.permission_check(cmd, "", targets, app, screen))
        if why := gate.always_ask(cmd, "", targets, context, screen):
            out = self._strictest(
                out,
                Verdict("confirm", f"always asks: {why}", base.risk, base.decision_ms, base.backend, force=True),
            )
        if base.action == "allow":
            floor = gate.floor(cmd, "", targets) or empties_bin_target(
                gate._elements(cmd, targets), "", screen, app, context
            )
            if floor:
                out = self._strictest(out, Verdict("confirm", floor, base.risk, base.decision_ms, base.backend))
        return out

    async def _assess_promoted(self, cmd: Command, orig: Command, frame: Frame, context: str, plan: dict) -> Verdict:
        base = await self.gate.assess(orig, frame, context, allow_fast=False, **plan)
        return self._escalate_promoted(cmd, context, plan, base)

    def _note_element(self, cmd: Command, status: str) -> None:
        """Add a line to `confirmed` as written, with its status. An element
        line also gets a planner copy that names its element
        (`#5 button "All Clear" was pressed (ok)`): the numbers belong to one
        turn's table and can name other elements in the next (Calculator
        renumbers its keys as digits are typed, public #2294), so a number
        alone made the model think it had pressed the wrong keys. It reads as
        a report, not as a line: `press #5 on button "All Clear" (ok)` was
        copied into replies and rejected. A `type` line keeps its shape, which
        is how the logs find and hide the typed text (typed_text.py). The name is
        untrusted app text, quoted and capped as in the table; the safety
        checker never sees this copy."""
        self.confirmed.append(f"{cmd.as_written} ({status})")
        if what := element_text(cmd):
            self._confirmed_named[len(self.confirmed) - 1] = f"{element_report(cmd, what, status)} ({status})"

    def _note_row_click(self, cmd: Command, res: ExecResult) -> None:
        """After a click on a page's text row (the client's ack says
        `text_click: web`), have the next turn wait for the row to look
        different (RowRedraw, redraw.py). The newest such click wins."""
        el = cmd.args.get("element") if cmd.verb == "el_press" else None
        observed = res.observed if isinstance(res.observed, dict) else {}
        if not isinstance(el, dict) or observed.get("text_click") != "web":
            return
        # Where the client found the row when it clicked (`row`, screenshot
        # pixels): a list that re-rendered since the table moved it.
        row = observed.get("row")
        parts = row.split(",") if isinstance(row, str) else []
        try:
            if len(parts) == 4:
                x, y, w, h = (int(p) for p in parts)
            else:
                x, y, w, h = (int(el[k]) for k in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError):
            return
        if w <= 0 or h <= 0:
            return
        ack_t = res.posted_t if res.posted_t is not None else self.clock.now()
        before = getattr(self, "_frame_before_send", None)
        self._row_redraw = RowRedraw((x, y, w, h), (x + w // 2, y + h // 2), before, ack_t, len(self.confirmed) - 1)

    def _amend_status(self, index: int, note: str) -> None:
        """Add `note` inside the closing parenthesis of `confirmed[index]` and its named copy."""
        if not 0 <= index < len(self.confirmed):
            return
        for book, key in ((self.confirmed, index), (self._confirmed_named, index)):
            line = book[key] if (book is self.confirmed or key in book) else None
            if isinstance(line, str) and line.endswith(")"):
                book[key] = line[:-1] + note + ")"

    async def _waits_before_planning(
        self, frames: list[Frame], frame: Frame, table: ElementTable | None
    ) -> tuple[list[Frame], Frame, ElementTable | None]:
        """Every wait a turn makes before it plans. The wait for a results
        page after Return comes first, with its own cap (RESULTS_WAIT_S from
        that Return). The others share one: none of them waits past
        TURN_WAIT_S from there, so together they never hold a turn longer
        than one of them could. Each ends on its own condition; one that ends
        late leaves the next only what is left.
        Each delays planning only: no check is skipped. The row redraw wait
        after a click on page text (redraw.py), then the wait for a frame
        captured after the table's read (TABLE_FRAME_WAIT_S), with the same
        `until`."""
        frames, frame, table = await self._frames_after_results(frames, frame, table)
        until = self.clock.now() + TURN_WAIT_S
        if self._row_redraw is not None:
            frames, frame, table = await self._frames_after_row_redraw(frames, frame, table, until)
        if self._view_moved:
            # A line that may change the view ran: the table may already show
            # what the frame does not (TABLE_FRAME_WAIT_S).
            self._view_moved = False
            if table is None or table.table != self._table_before_move:
                frames, frame, table = await self._frames_after_table(frames, frame, table, until)
        return frames, frame, table

    @staticmethod
    def _page_of(table: ElementTable) -> tuple[str | None, frozenset[str]]:
        els = table.elements.values()
        links = frozenset(element_name(el) for el in els if el.get("role") in LINK_ROLES)
        return named_press.results_address(els), links

    async def _frames_after_results(
        self, frames: list[Frame], frame: Frame, table: ElementTable | None
    ) -> tuple[list[Frame], Frame, ElementTable | None]:
        """RESULTS_WAIT_S: the turn's frames once the results page a Return
        opened lists a link the page before it did not have. Waits only when
        the last line that acted was a Return, the address field now shows a
        results address it did not show when the last turn planned, and every
        listed link was already there then (or none is listed). Ends as soon
        as a new link is listed, at the cap, or on a stop."""
        was, sent = self._planned_page, self._return_t
        page = self._page_of(table) if table is not None else None
        self._planned_page = page
        if self.elements is None or was is None or page is None or sent is None:
            return frames, frame, table

        def loading(p: tuple[str | None, frozenset[str]]) -> bool:
            return p[0] is not None and p[0] != was[0] and p[1] <= was[1]

        if not loading(page):
            return frames, frame, table
        t0, end = self.clock.now(), sent + RESULTS_WAIT_S
        while loading(page) and not self._stopping() and (left := end - self.clock.now()) > 0:
            await asyncio.sleep(min(0.05, left))
            newer = self.elements.for_frame(frame.width, frame.height)
            if newer is not None and newer.table != table.table:
                table, page = newer, self._page_of(newer)
        waited = round(self.clock.now() - t0, 3)
        self._log("results_wait", frame_seq=frame.seq, waited_s=waited, found=not loading(page))
        frames = self.ring.latest(self.cfg.frames_per_turn)
        frame = frames[-1]
        table = await self.elements.wait_for(frame.seq, frame.width, frame.height)
        self._planned_page = self._page_of(table) if table is not None else page
        return frames, frame, table

    async def _frames_after_row_redraw(
        self, frames: list[Frame], frame: Frame, table: ElementTable | None, until: float
    ) -> tuple[list[Frame], Frame, ElementTable | None]:
        """REDRAW_WAIT_S: after a click on a page's text row, the turn's
        frames once one shows the row looking different from the last frame
        before the client's ack, with that frame's table. A page that drew it
        before the ack (that frame already differs from the one before the
        line was sent) is not waited for. The wait also ends once no frame
        changed for REDRAW_QUIET_S (the click changed nothing, as on plain
        text), and never later than `until` (the turn's shared cap,
        _waits_before_planning). Past either, the frames it had. The press's
        status says whether a change was seen. The wait only delays planning:
        every check runs as before."""
        r, self._row_redraw = self._row_redraw, None
        if r is None or self.killswitch.stopped:
            return frames, frame, table
        size = (frame.width, frame.height)
        recent = [f for f in self.ring.latest(self.cfg.frames_per_turn + 16) if (f.width, f.height) == size]
        ref = next((f for f in reversed(recent) if f.t <= r.ack_t), None)
        t0 = self.clock.now()
        seen, early, got = False, False, None
        if ref is not None and r.before is not None and ref is not r.before:
            early = seen = band_changed(r.before.jpeg, ref.jpeg, r.rect, size, r.click)
        if ref is not None and not early:
            checked: set[int] = set()
            deadline = min(r.ack_t + REDRAW_WAIT_S, until)
            moved = r.ack_t  # the newest changed frame since the ack (REDRAW_QUIET_S)
            while not self.killswitch.stopped:
                left = min(deadline, moved + REDRAW_QUIET_S) - self.clock.now()
                if left <= 0:
                    break
                got = await self.ring.wait_for(
                    lambda f: f.t > r.ack_t and id(f) not in checked and (f.width, f.height) == size, left
                )
                if got is None:
                    break
                checked.add(id(got))
                if band_changed(ref.jpeg, got.jpeg, r.rect, size, r.click):
                    seen = True
                    break
                if got.changed:
                    moved = max(moved, got.t)
        waited = round(max(0.0, self.clock.now() - t0), 3)
        self._amend_status(r.index, ROW_CHANGED_NOTE if seen else ROW_UNCHANGED_NOTE)
        self._log("row_redraw_wait", frame_seq=frame.seq, waited_s=waited, seen=seen, early=early)
        if not seen or early or got is None or self.elements is None:
            return frames, frame, table
        newest = self.ring.latest(self.cfg.frames_per_turn + 16)
        i = next((i for i, f in enumerate(newest) if f is got), None)
        if i is None:
            return frames, frame, table
        frames = newest[max(0, i + 1 - self.cfg.frames_per_turn) : i + 1]
        frame = frames[-1]
        table = await self.elements.wait_for(frame.seq, frame.width, frame.height)
        return frames, frame, table

    def _planner_history(self, last: int = 12) -> list[str]:
        """The last `confirmed` lines as the planner prompt shows them."""
        start = max(0, len(self.confirmed) - last)
        return [self._confirmed_named.get(i, c) for i, c in enumerate(self.confirmed[start:], start)]

    def _names_in_history(self, last: int = 12) -> bool:
        """Does that history name any element (app text the prompt marks as untrusted)?"""
        return any(i in self._confirmed_named for i in range(max(0, len(self.confirmed) - last), len(self.confirmed)))

    def _under(self, cmd: Command) -> str:
        """For a pixel click, the smallest element of this turn's table under
        the point (`button "Delete selected"`); "" when there is no table, no
        element there, or the command is not a click."""
        if cmd.verb not in ("click", "double") or "x" not in cmd.args:
            return ""
        el = self._hit(cmd.args["x"], cmd.args["y"])
        return element_describe(el) if el else ""

    def client_focus(self) -> dict | None:
        """The element with keyboard focus as the client last reported it
        (client.state `ax_focus`), as an element dict; None here."""
        return None

    def _focus_mover_feedback(self, cmd: Command, res: ExecResult) -> None:
        """A key line refused as a stale target after an earlier line of the
        same turn moved focus to a new window or field: the client holds back
        keys whose focus moved after the screen they were written on, so the
        line can never run in that turn. Say so once, naming the line that
        moved focus, so the next turn sends the key line alone instead of
        opening yet another window (`open "TextEdit"`, `press cmd+n`,
        `type ...` ran three turns running, a new document each time)."""
        observed = res.observed if isinstance(res.observed, dict) else {}
        if res.error is None and (observed.get("focus_changed") == "true" or self._opens_window(cmd)):
            # An open, or cmd+n, cmd+t or cmd+l, moves focus even when its ack
            # does not say so: a client acked cmd+n with no focus_changed, the
            # type after it was held back, and the planner got only the
            # generic "re-check the screen" (set f multi-005 p2).
            self._turn_focus_mover = cmd.raw
            return
        mover = self._turn_focus_mover
        if res.error != "stale_target" or not mover or cmd.verb not in ("type", "press", "hold"):
            return
        self._turn_focus_mover = None
        if self._same_key(mover, cmd.raw):
            self.feedback.append(FOCUS_MOVER_SAME_KEY.format(line=cmd.raw))
            return
        self.feedback.append(FOCUS_MOVER_FEEDBACK.format(line=cmd.raw, mover=mover))

    @staticmethod
    def _same_key(a: str, b: str) -> bool:
        """Two press lines of the same keys, in any order ("press return" twice)."""
        pa, pb = a.split(), b.split()
        if len(pa) != 2 or len(pb) != 2 or pa[0] != "press" or pb[0] != "press":
            return False
        return set(pa[1].lower().split("+")) == set(pb[1].lower().split("+"))

    def _opens_window(self, cmd: Command) -> bool:
        """An open line, or the new-window, new-tab and address-bar keys
        (cmd+n, cmd+t, cmd+l; ctrl off macOS): lines that move keyboard focus
        to another window or field by design."""
        if cmd.verb == "open":
            return True
        keys = {str(k).lower() for k in cmd.args.get("keys", ())} if cmd.verb == "press" else set()
        mod = self._shortcut_mod()
        return any(keys == {mod, k} for k in ("n", "t", "l"))

    def _click_then_type_feedback(self, cmd: Command, res: ExecResult) -> None:
        """A pixel click or double click that landed in a text field holding
        text (this turn's table, the element under the point), then a plain
        `type` into focus in the same turn: the caret went where the click
        landed, so the text went into the middle of the field's text. Say so
        once a turn, in fixed words, pointing at type #N and focus #N.
        Never for a password field (it shows no value). A key line (it may
        move the caret or select all) or any other line that moves focus in
        between ends it."""
        v = cmd.verb
        if v in ("click", "double") and "x" in cmd.args:
            el = self._hit(cmd.args["x"], cmd.args["y"]) if res.error is None else None
            self._clicked_full_field = bool(
                el is not None
                and text_input(el)
                and not secure_field(el)
                and el.get("role") not in SECURE_ROLES
                and str(el.get("value") or "").strip()
            )
            return
        if v == "type":
            if res.error is None and self._clicked_full_field and not self._click_type_noted:
                self._click_type_noted = True
                self.feedback.append(CLICK_THEN_TYPE_FEEDBACK)
            return
        if v in ("press", "hold") or moves_focus(cmd):
            self._clicked_full_field = False

    def _reported_secure_focus(self) -> dict | None:
        """A post-move `ax_focus` report naming a password field (SessionBrain)."""
        return None

    def _focus_report_pending(self) -> bool:
        """True when the client reports `ax_focus` and has not yet sent a
        post-move report for the last command (SessionBrain)."""
        return False

    async def _await_promotion_focus(self) -> None:
        """Wait briefly for a post-move `ax_focus` report before promoting a
        bare `type` (SessionBrain)."""
        return None

    def _note_focus_moved(self) -> None:
        """A line that may have moved keyboard focus just ran: older focus
        reports from the client no longer count."""
        self._focus_moved_t = time.monotonic()

    def _focus_stayed(self, cmd: Command, res: ExecResult) -> bool:
        """The client refused a pointer line before posting anything, so
        focus did not move. Marking it moved anyway left
        every key line after it waiting for a client report naming a line
        that never ran, then refused ("the app in front is not known yet")."""
        return pointer_refused_unposted(cmd, res)

    def _readback_kind(self, cmd: Command) -> str | None:
        """The per-step verify a line gets (readback.kind_of), or None: off,
        Dry run and Guide (nothing is acted on) get none."""
        if not self.cfg.read_back or self.cfg.dry_run or self.cfg.guide:
            return None
        if not getattr(self, "_rb_said", False):
            # Once per brain, so a run log shows the switch took (lane check N2).
            self._rb_said = True
            self._log("read_back_config", on=True, stop_on_change=bool(self.cfg.read_back_stop_on_change))
        return readback.kind_of(cmd, self.client_focus())

    def _readback_arrows(self, cmd: Command) -> bool:
        """Arrow keys while per-step verify is on (not Dry run, not Guide):
        the one key line whose read-back kind depends on focus. Any other key
        line, and every line with the switch off, never waits for a report."""
        if not self.cfg.read_back or self.cfg.dry_run or self.cfg.guide or cmd.verb != "press":
            return False
        keys = {str(k).lower() for k in cmd.args.get("keys") or ()}
        # No modifier: shift+arrow selects text (real-053), never a value read-back.
        return bool(keys) and keys <= readback.ARROWS

    async def _readback_focus_settled(self, cmd: Command, kind: str, when: str, status: str = "skipped") -> bool:
        """For a read-back that reads keyboard focus or a typed-into field
        (kind text or value): no focus report is due, or the one due came
        within READBACK_FOCUS_WAIT_S. The client sends its settled report about
        1.5 s after a line (FOCUS_REPORT_LAG_S + 0.3) and nearly every acting
        line moves focus (moves_focus), so a shorter wait found one still due
        almost every time (lane N2 run: both read-backs skipped). Bounded, ends
        at a stop. False, logged with the time waited, when one is still due.
        A click or press read-back reads the app's table, never focus: it is
        not held back by a focus report."""
        if kind == "change" or not self.focus_due():
            return True
        t0 = time.monotonic()
        await self.await_focus()
        while self.focus_due() and not self._stopping() and time.monotonic() - t0 < READBACK_FOCUS_WAIT_S:
            await asyncio.sleep(0.05)
        if not self.focus_due():
            return True
        self._log(
            "read_back",
            verb=cmd.verb,
            kind=kind,
            status=status,
            why=f"focus_due_{when}",
            waited_s=round(time.monotonic() - t0, 3),
        )
        return False

    async def _readback_read(self, limit_s: float) -> list[dict] | None:
        """One accessibility read of the app (read_controls), within `limit_s`."""
        if self._stopping():
            return None
        try:
            async with asyncio.timeout(limit_s):  # not wait_for: tests/test_no_wait_for.py
                return await self.read_controls()
        except Exception:
            return None

    async def _readback_before(self, cmd: Command) -> None:
        """Right before a line goes out, after the gate let it through: the
        app as read now, which its read-back compares against (the same read
        as after the line, so an unchanged app reads the same). Never delays
        a line by more than half a read-back's wait; typed text with Return
        or Tab, and a password field, need no read."""
        self._rb = None
        kind = self._readback_kind(cmd)
        if kind is None and self._readback_arrows(cmd) and self.focus_due():
            # Arrow keys are a value read-back only on a slider or picker with
            # focus, and focus is not known yet: wait for the report first.
            if await self._readback_focus_settled(cmd, "value", "before"):
                kind = self._readback_kind(cmd)
        if kind is None:
            return
        settled = True
        if kind == "value" and not await self._readback_focus_settled(cmd, kind, "before"):
            return  # its target is the focused control: unknown
        if kind == "text":
            # Typing reads its field after the line; the read before only shows
            # whether the value stayed the same (M2). With a report still due
            # it is left out, so the line can fail only on an empty field.
            settled = await self._readback_focus_settled(cmd, kind, "before", status="no_read_before")
        target = command_element(cmd) or (self.client_focus() if kind in ("value", "text") else None)
        before = None
        text = str(cmd.args.get("text") or "")
        if settled and not (kind == "text" and (readback.leaves_field(text) or readback.is_secure(target))):
            before = await self._readback_read(readback.READBACK_WAIT_S / 2)
            if before is None and kind != "text":
                self._log("read_back", verb=cmd.verb, kind=kind, status="skipped", why="no_read_before")
                return  # nothing to compare with: no read-back for this line
        self._rb = (id(cmd), kind, before, getattr(self.ring, "changes", None), target)

    def _mail_body(self, target: dict | None) -> bool:
        """Typing into Mail's message body: Mail in front, and the field is
        not one of its named text fields (To, Subject)."""
        front = (self.frontmost_app() or "").strip().casefold()
        if front != "mail":
            return False
        role = str((target or {}).get("role") or "")
        return role not in ("AXTextField", "AXSearchField", "AXComboBox", "AXSecureTextField") or not element_name(
            target or {}
        )

    def _fresh_frame_after(self, posted_t: float | None) -> bool:
        """A frame captured after the line went out, and frames not held: what
        a "did nothing" needs before it may say the screen stayed the same."""
        if posted_t is None or self._frames_held_now():
            return False
        f = self.ring.newest()
        return f is not None and f.t > posted_t

    async def _read_back(self, cmd: Command, res: ExecResult, verdict: Verdict) -> readback.Readback | None:
        """Per-step verify for a line that ran (readback.py): None when the
        line gets none. Only reads: it never sends a line, never touches a
        gate verdict and never accepts a done. None too for a line the gate
        asked about (a false "did nothing" on Send or Delete would invite a
        second press) and while a focus report for the line is due (the read
        would compete with it, real-116)."""
        rb, self._rb = getattr(self, "_rb", None), None
        if rb is None or rb[0] != id(cmd) or res.error is not None or res.unconfirmed:
            return None
        if _asks_kind(verdict):
            self._log("read_back", verb=cmd.verb, kind=rb[1], status="skipped", why="asked")
            return None
        settled = await self._readback_focus_settled(cmd, rb[1], "after")
        self._readback_end_t = self.clock.now()  # its focus wait is not the settle's either
        if not settled:
            return None
        _, kind, before, changes0, target = rb
        obs = res.observed if isinstance(res.observed, dict) else {}
        text = str(cmd.args.get("text") or "") if kind == "text" else ""
        if kind == "text" and target is None and obs.get("focus_role"):
            target = {"role": obs["focus_role"], "title": obs.get("focus_name") or ""}
        secure = obs.get("focus_secure") == "true" or readback.is_secure(target) or bool(self._secure_focus)
        # A field named for a secret, or text that was a secret: never quoted back.
        secret_text = bool(text) and (holds_password(text) or scrub_secrets(text) != text)
        posted_t = res.posted_t
        ctx = readback.Context(
            read=self.read_controls,
            retry_missing=self.can_query_controls(),
            stopping=self._stopping,
            changes=lambda: getattr(self.ring, "changes", None),
            before=before,
            changes0=changes0,
            target=target,
            secure=secure,
            mail_body=kind == "text" and self._mail_body(target),
            client_checked=obs.get("focus_verified") == "true",
            focus_moved=obs.get("focus_changed") == "true",
            fresh_frame=lambda: self._fresh_frame_after(posted_t),
            redact=lambda s: scrub_secrets(redact(s)),
            quote_value=not (secret_text or _secret_named(target)),
        )
        try:
            out = await readback.read_back(kind, cmd.as_written, text, ctx)
        except Exception as e:  # a read-back never breaks a run
            self._log("read_back", verb=cmd.verb, kind=kind, status="error", error=safe_error(e))
            return None
        finally:
            self._readback_end_t = self.clock.now()  # _settle: the read-back's wait is not the settle's
        self._log("read_back", verb=cmd.verb, kind=out.kind, status=out.status, waited_s=out.waited_s, reads=out.reads)
        return out

    async def _readback_outcome(
        self, cmd: Command, rb: readback.Readback | None, timing: ActionTiming, frame: Frame
    ) -> str:
        """A read-back's note for the line's status (only what went wrong, or
        that a password field was not read: never a note a done check could
        read as proof), its feedback, and the end of the reply. Text not in
        the field and a value that did not move end it; "did nothing" ends it
        only with read_back_stop_on_change. It ends the way a refused line
        does (`_refused_turn`: the later lines are refused and their checks
        cancelled, a release still runs)."""
        if rb is None:
            return ""
        if rb.status == readback.OK:
            self._verified_action = True
        if rb.failed:
            # Finder can toggle hidden files on an empty Desktop without
            # changing a single pixel. A retry would undo the shortcut.
            if (
                rb.kind == "change"
                and cmd.verb == "press"
                and set(cmd.args.get("keys", ())) == done_state.FINDER_TOGGLE
                and (self.frontmost_app() or "").casefold() in done_state.FINDER_APPS
            ):
                rb.note = "hidden file visibility unknown"
                rb.feedback = (
                    "The shortcut may have changed Finder even though the Desktop looks the same. "
                    "Open Home with cmd+shift+h and check for dotfiles before toggling again. " + readback.REST_NOT_RUN
                )
            stops = getattr(self, "_batch", False) or rb.kind != "change" or self.cfg.read_back_stop_on_change
            # The lines after ran when the reply goes on: never say they did not.
            fb = rb.feedback if stops else rb.feedback.replace(readback.REST_NOT_RUN, "")
            if fb and fb not in self.feedback:
                self.feedback.append(fb)
            if stops:
                first = not self._refused_turn
                self._refused_turn = True
                timing.extra["read_back_stop"] = rb.kind
                self._log("read_back_stop", verb=cmd.verb, kind=rb.kind)
                if first:
                    await self._release_held_keys(timing, frame)
        elif rb.status == readback.OK and rb.feedback and rb.feedback not in self.feedback:
            # A toggle that moved: where it is now, for the planner only (no
            # status note, so a done check never reads it as proof).
            self.feedback.append(rb.feedback)
        return f", {rb.note}" if rb.note else ""

    def _note_line_result(self, cmd: Command, res: ExecResult) -> None:
        """Every line's result, run or refused, as it comes back (SessionBrain
        reads the field the client says focus went to); here nothing."""
        return None

    def focus_due(self) -> bool:
        """A focus report for the last line that ran is on its way and none
        counts yet (SessionBrain); here there are no client reports."""
        return False

    def focus_hint(self) -> dict | None:
        """The focused element for the planner's "(keyboard focus)" mark,
        never for the gate (SessionBrain: a report read after the last line
        that moved focus); here, client_focus."""
        return self.client_focus()

    def _focus_row(self, table: ElementTable) -> int | None:
        """The table row that holds keyboard focus, for the prompt's
        "(keyboard focus)" mark: the one row whose role and name equal the
        client's focus report exactly, when it was read after the last line
        that moved focus (focus_hint). None without such a report, when it
        names no element title, no row or several rows match, or either side
        is a password field. The mark is the brain's own words; the report's
        text never reaches the prompt."""
        f = self.focus_hint()
        if not isinstance(f, dict):
            return None
        role, title = f.get("role"), f.get("title")
        if not isinstance(role, str) or not isinstance(title, str) or not title or role in SECURE_ROLES:
            return None
        rows = [
            n
            for n, el in table.elements.items()
            if el.get("role") == role and element_name(el) == title and el.get("role") not in SECURE_ROLES
        ]
        return rows[0] if len(rows) == 1 else None

    async def await_focus(self) -> None:
        """Wait briefly for a focus report that is due (SessionBrain)."""
        return None

    async def read_focus_now(self) -> tuple[dict, str | None] | None:
        """The keyboard focus the client reads on demand after the last line
        sent finished, with the bundle id keys go to (SessionBrain, clients
        with `ax.focus`); None here and whenever no read counts."""
        return None

    async def app_after_last_line(self) -> str | None:
        """The bundle id of the app in front, from a client report read after
        the last line sent ran (SessionBrain); None here and whenever no
        report counts."""
        return None

    async def _with_reported_app(self, cmd: Command, verdict, frame, context: str, plan: dict | None):
        """The forced unknown-focus ask with no planned app (a line planned
        before this one may have brought another app forward, keeps_app, so
        the plan made when this line streamed in has app None): the line is
        assessed again with the app the client reports in front after the
        line just before ran (app_after_last_line), and that plan goes on to
        the verified-focus and read passes. With no such report the verdict
        and plan stay as they are, and the line asks. keeps_app is unchanged.
        Returns (verdict, plan)."""
        if plan is None or plan.get("app") is not None or not verdict.force or verdict.action != "confirm":
            return verdict, plan
        if verdict.reason.removeprefix("always asks: ") != UNKNOWN_FOCUS:
            return verdict, plan
        app = await self.app_after_last_line()
        if not app or self._stopping():
            return verdict, plan
        known = {**plan, "app": app}
        again = await self.gate.assess(cmd, frame, context, **known)
        self._log("reported_app_verdict", verb=cmd.verb, app=app, after=again.action, reason=again.reason[:120])
        return again, known

    async def _with_read_focus(self, cmd: Command, verdict, frame, context: str, plan: dict | None):
        """A line that asks only because nothing named the focus: the client
        reads the focus now, after the lines before it ran, and the gate
        judges the line on that focus and app (SafetyGate.with_read_focus).
        Unchanged without a plan, a read or the capability (fail closed)."""
        if plan is None:
            return verdict
        local = not self.gate.asks_for_unknown_focus(verdict)
        if local and not self.gate.local_focus_retry(cmd, verdict, plan):
            return verdict
        read = await self.read_focus_now()
        if read is None or self._stopping():
            return verdict
        focus, app = read
        if cmd.verb in TEXT_VERBS:
            # As _plan marks a fresh report: a focused button or a document's
            # text area is judged as the client named it.
            focus = {**focus, REPORTED_FOCUS: True}
        plan, frame, table_seq, ask = await self._screen_for_read(cmd, focus, plan, frame, app, refresh=local)
        if local and (table_seq is None or not plan.get("screen") or not getattr(self, "_read_raw", None)):
            return verdict
        out = await self.gate.with_read_focus(cmd, verdict, focus, app, frame, context, **plan)
        if local and out is verdict:
            return verdict
        if ask:
            out = self._ask_new_container(out, ask)
        if (
            cmd.verb == "type"
            and out.action == "confirm"
            and not_text_control(focus)
            and self._not_text_refusals < MAX_NOT_TEXT_REFUSALS
        ):
            # Refused, never asked: nothing is typed, and the turn is planned
            # again (the deny path below). An ask here stopped the run when it
            # was declined, with a text field row on the screen.
            self._focus_not_text[id(cmd)] = focus
            out = Verdict(
                "deny", f"{FOCUS_NOT_TEXT}: {element_describe(focus)}", out.risk, out.decision_ms, out.backend
            )
        raw = getattr(self, "_read_raw", None)
        if (out is not verdict or ask) and out.action != "deny" and isinstance(raw, dict) and raw.get("role"):
            # Judged on this read: the client checks the focus is still this
            # element when the key goes out (a late autofocus in the window).
            self._carry_read(cmd, raw, table_seq)
        self._log("focus_read_verdict", verb=cmd.verb, before=verdict.action, after=out.action, reason=out.reason[:120])
        return out

    def _read_is_new(self, focus: dict, screen) -> bool:
        """The focus read names no element of the table the line was judged
        on (same role and name): the sheet, dialog, window or popover it is
        in may have opened after that frame, so that table is not its
        screen."""
        role, name = focus.get("role"), element_name(focus)
        return not any(isinstance(e, dict) and e.get("role") == role and element_name(e) == name for e in screen)

    async def _screen_after_read(self, read_t: float, frame) -> tuple[Frame, ElementTable] | None:
        """The first frame that arrived after the focus read, and the element
        table read at or after it, within FRESH_SCREEN_WAIT_S; None without
        either."""
        if self.elements is None or frame is None:
            return None
        f = await self.ring.wait_next_after(frame.seq, read_t, FRESH_SCREEN_WAIT_S, None)
        if f is None:
            return None
        t = await self.elements.wait_for(f.seq, f.width, f.height)
        if t is None or t.frame_seq < f.seq:
            return None
        return f, t

    async def _screen_for_read(self, cmd: Command, focus: dict, plan: dict, frame, app=None, *, refresh=False):
        """What the gate judges a line read on demand against: (plan, frame,
        table frame_seq, why it asks or "").

        Local app retries require a newer table even for a familiar field.
        Otherwise, a read the line's table already shows: that table and frame, as
        before, and no table seq (the client checks the line as before). A
        read the table does not show (its sheet, dialog, window or popover
        opened after the frame): the screen is fetched again after the read
        and the gate judges on it, its frame_seq goes with the line, and the
        client checks focus from the read on only with it. It asks instead
        when it is a Return and the new screen has a button it may press
        (gate.return_into_new_layer): the gate still judges it on the new
        screen (a deny stands), and it carries the new table's seq, so a
        No newer screen in time: judged as
        before, with no table seq, so the client checks it from the frame
        (a container that opened after the frame refuses the key; nothing
        posts unseen). Without a table (a client that sends none) nothing
        changes."""
        before = plan.get("screen") or ()
        if getattr(self, "table", None) is None or (not refresh and not self._read_is_new(focus, before)):
            return plan, frame, None, ""
        got = await self._screen_after_read(self.clock.now(), frame)
        if got is None:
            return plan, frame, None, ""
        f, t = got
        now = [*t.elements.values(), *t.offscreen]
        finder = (
            getattr(self.gate, "profile", "") == GATE_FLOOR
            and self.gate.platform == "macos"
            and (app or "").lower() == "com.apple.finder"
            and not plan.get("held")
        )
        ask = return_into_new_layer(cmd, before, now, finder_focus=focus if finder else None)
        return {**plan, "screen": now}, f, t.frame_seq, ask

    @staticmethod
    def _ask_new_container(verdict: Verdict, why: str) -> Verdict:
        """A Return judged on a read in a new container whose screen shows a
        button the Return may press there: it asks (a deny stands), even with
        confirmations off. It keeps the read and the new table's seq it was
        judged on (_carry_read), so once the user says yes the client checks
        it from the read."""
        if verdict.action == "deny":
            return verdict
        return replace(verdict, action="confirm", reason=why, force=True)

    def _carry_read(self, cmd: Command, raw: dict, table_seq: int | None) -> None:
        """The line goes out with the read it was judged on (`expect_focus`),
        and, when the gate judged it on a table fetched after the read, that
        table's frame_seq: the client checks focus from the read on only
        then, and from the frame before it otherwise."""
        if len(self._expect_focus) > 64:
            self._expect_focus.clear()
        expect = dict(raw)
        if table_seq is not None:
            expect["table_seq"] = table_seq
        self._expect_focus[id(cmd)] = expect

    async def _with_fresh_read(self, cmd: Command, verdict, frame, context: str, plan: dict | None):
        """A Return, Space or typed space or line break judged on the
        brain's planned focus alone: a line just before it moved focus and no
        client report counts yet (client_focus is None). The client reads the
        focus now and the gate judges the line again on it; the more cautious
        verdict stands (SafetyGate.with_fresh_read). The line then carries
        the read (`expect_focus`), so the client checks right before the key
        that focus is still that element, in that read's container (case
        real-237: the Return after typing into Calendar's New Quick Event was
        refused because a read from before the popover opened still counted).
        Unchanged without a plan, a read or the capability (fail closed)."""
        if plan is None or verdict.action == "deny" or id(cmd) in self._expect_focus or not presses_focus(cmd):
            return verdict
        # A report names the field, but cannot bind a key to its new container.
        # A streamed plan may also have marked reports stale before the previous
        # command finished. Only a new on-demand read can establish this binding.
        rebind = self._client_stale or self.client_focus() is not None
        local_apps = {"com.apple.finder", "com.apple.textedit"}
        if rebind and not (
            getattr(self.gate, "profile", "") == GATE_FLOOR
            and self.gate.platform == "macos"
            and cmd.verb == "press"
            and cmd.args["keys"] == ["return"]
            and not plan.get("held")
            and (not plan.get("app") or plan["app"].lower() in local_apps)
        ):
            return verdict
        read = await self.read_focus_now()
        if read is None or self._stopping():
            return verdict
        focus, app = read
        if rebind and not (
            app
            and app.lower() in local_apps
            and focus.get("role") == "AXTextField"
            and (not plan.get("app") or plan["app"].lower() == app.lower())
            and self._read_is_new(focus, plan.get("screen") or ())
        ):
            return verdict
        if cmd.verb in TEXT_VERBS:
            focus = {**focus, REPORTED_FOCUS: True}
        plan, frame, table_seq, ask = await self._screen_for_read(cmd, focus, plan, frame, app)
        if rebind and table_seq is None:
            return verdict
        out = await self.gate.with_fresh_read(cmd, verdict, focus, app, frame, context, **plan)
        if ask:
            out = self._ask_new_container(out, ask)
        raw = getattr(self, "_read_raw", None)
        if out.action != "deny" and isinstance(raw, dict) and raw.get("role"):
            self._carry_read(cmd, raw, table_seq)
        self._log("fresh_read_verdict", verb=cmd.verb, before=verdict.action, after=out.action, reason=out.reason[:120])
        return out

    def needs_focus(self, cmd: Command) -> bool:
        """The gate reads keyboard focus for this line (_plan's focus
        targets): Space or Return (or a chord that submits like it, as
        Control+M does), a typed space or line break, a paste."""
        v, a = cmd.verb, cmd.args
        held = self._planned_held
        if v == "press":
            keys = set(a["keys"])
            return bool(keys & FOCUS_KEYS) or pastes(keys) or presses_return(cmd, held)
        if v == "hold":
            return a.get("key") in FOCUS_KEYS or presses_return(cmd, held)
        return v in ("type", "el_type") and any(c in a["text"] for c in " \n\r")

    def _focused(self) -> list[dict]:
        """What Space or Return would press: the brain's planned focus and,
        unless a line planned since may have moved focus, the client's report
        when it is newer than the last line that did. Both are checked: a
        fresh report of button "Delete selected" asks even when an earlier
        turn planned focus on a text field. [] when neither can be named
        (the gate then asks), and after another app came to the front until
        a report of it counts: the planned focus was in the app before."""
        if self._focus_unknown_after_switch():
            return []
        out = [self._focus] if self._focus is not None else []
        if not self._client_stale and (f := self.client_focus()):
            out.append(f)
        return out

    def _focus_unknown_after_switch(self) -> bool:
        """Another app came to the front after a line last planned focus, and
        no report of the app in front counts yet (SessionBrain)."""
        return False

    def _report_element(self) -> dict | None:
        """The client's last focus report as an element, fresh or not
        (SessionBrain): what a one-word secret check still reads when the
        report is held back after a switch."""
        return None

    def _focus_read_elsewhere(self) -> bool:
        """The client's last focus report may have been read in another app
        than the one keys go to (SessionBrain)."""
        return False

    def _carry_focus(self, cmd: Command, held: frozenset, stale_before: bool, switched: bool) -> None:
        """After `_plan` of `cmd`: carry the client's report of a verified
        search or address field over a plain `type` (public #2048). Only a
        single-line type with no control character and no key held but
        Shift keeps it, with nothing planned (`_focus`) and no password
        field in sight; a report is carried only when it counts for this
        line (no line planned before it moved focus, no app switch), names a
        field whose Return searches or loads (search_or_address_field, the
        browser's chrome marker required) and is in no dialog. Every other
        line ends the carry: a Return, Space, Tab, any key, click or `wait`."""
        text = cmd.args.get("text", "") if cmd.verb == "type" else ""
        if (
            cmd.verb != "type"
            or has_line_break(text)
            or leaves_field_at(text) >= 0
            or {_unside(k) for k in held} - {"shift"}
            or switched
            or self._focus is not None
            or self._secure_focus
            or self._reported_secure_focus() is not None
        ):
            self._carried = self._carried_app = None
            return
        if self._carried is not None or stale_before:
            return
        cf = self.client_focus()
        app = self.frontmost_app()
        if (
            app is not None
            and cf is not None
            and search_or_address_field(cf, need_chrome=True)
            and not cf.get("dialog")
        ):
            self._carried, self._carried_app = dict(cf), app

    def _carried_target(self, cmd: Command, held: frozenset, switched: bool) -> dict | None:
        """The carried field (`_carry_focus`) as the target of a plain
        `press return` with no key held, when nothing else names the focus;
        noted for the check when it goes out (`_carried_still_holds`)."""
        el = self._carried
        keys = cmd.args.get("keys") if cmd.verb == "press" else None
        if el is None or switched or held or not keys or len(keys) != 1 or keys[0] not in RETURN_KEYS:
            return None
        self._carried_plans[id(cmd)] = (self._carried_gen, el, self._carried_app)
        return el

    def _focus_after_last_command(self) -> bool:
        """The client read focus after the last command sent (SessionBrain)."""
        return False

    def _carried_still_holds(self, cmd: Command) -> bool:
        """A Return planned on carried focus may go out as judged: no line
        of the reply failed to run since, no app came to the front, no
        password field was found, the client names the same app in front and
        its live focus report is still that field, read in the app keys go
        to. Any mismatch, or no report, fails closed. True for every line not
        planned on carried focus."""
        entry = self._carried_plans.get(id(cmd))
        if entry is None:
            return True
        gen, el, app = entry
        return (
            gen == self._carried_gen
            and not self._focus_unknown_after_switch()
            and not self._secure_focus
            and self._reported_secure_focus() is None
            and not self._focus_read_elsewhere()
            and app is not None
            and self.frontmost_app() == app
            and self._focus_after_last_command()
            and self._report_element() == el
        )

    async def _uncarried(self, cmd: Command, frame: Frame, context: str, plan: dict | None):
        """`cmd` judged again without the carried field it was planned on:
        the focus is unknown, as before public #2048, and the app too."""
        entry = self._carried_plans.pop(id(cmd), None)
        plan = dict(plan or {})
        if entry is not None:
            plan["targets"] = [t for t in plan.get("targets") or [] if t is not entry[1]]
        plan["app"] = None
        if not plan["targets"] and self.reads_tables():
            plan["blind"] = "the focused element is unknown"
        self._log("carried_focus_moved", line=cmd.verb)
        return await self.gate.assess(cmd, frame, context, **plan), plan

    def _drop_carried(self) -> None:
        """A new turn: nothing carried, no line planned on it counts."""
        self._carried = self._carried_app = None
        self._carried_gen += 1
        self._carried_plans.clear()

    def _plan(self, cmd: Command) -> dict:
        """What the safety gate needs about where a line lands, as
        `gate.assess` keywords. Call once per command in command order: it
        also advances the planned pointer, keyboard focus and held keys,
        which streamed lines are assessed against before the earlier lines
        have run.

        targets:
        - click / double: the element under the point; drag: under the drop.
        - hold mouse / release mouse: the element under the pointer (the last
          point a line moved it to), since a button fires where it is
          released.
        - press or hold of Space or Return, and typing a space or line break:
          the focused element (`_focused`).
        held: keys a `hold` line before this one keeps down, so `hold cmd`
        then `press return` is checked as Cmd+Return.
        focus: for a press or key hold, the focused element(s) as planned
        before the line (`_focused`), for the Delete floor.
        app: the bundle id of the app keys went to when the turn began
        (`_plan_app`, read by `front_bundle()`), until a line planned before
        this one may have sent keys elsewhere (`keeps_app`); then None for the
        rest of the turn."""
        v, a = cmd.verb, cmd.args
        held = frozenset(self._planned_held)
        if self._plan_app is None and not self._plan_app_lost:
            # No report named the app keys go to when the turn began (it came
            # just after): one read since names it under the same rule.
            self._plan_app = self.plan_app_now()
        switched = self._focus_unknown_after_switch()
        if switched:
            # Another app came to the front by no line of the brain's: the
            # app the turn began in may no longer get the keys. Unknown for
            # the rest of the turn, which every check reads as stricter.
            self._plan_app = None
            self._plan_app_lost = True
        app, focus_before = self._plan_app, self._focus
        stale_before = self._client_stale
        # Read before this line counts. A table read for an older frame is
        # stale too: the store gives up waiting and returns the newest one.
        stale = self._plan_screen_moved or bool(self._table_blind())
        # The gate also reads the names of what is scrolled out of view
        # (`offscreen`): "Card number" up the page makes "Expiry date" ask.
        screen = [*self.table.elements.values(), *self.table.offscreen] if self.table is not None else []
        out: list[dict | None] = []
        focus_key = (
            (v == "press" and bool(set(a["keys"]) & FOCUS_KEYS))
            or (v == "hold" and a.get("key") in FOCUS_KEYS)
            or presses_return(cmd, held)  # Control+M, J or O submit like Return
        )
        if v in ("press", "hold", "type", "el_type"):
            self._focus_at[id(cmd)] = self._focused()
        if v in ("click", "double") and "x" in a:
            out += self._gate_hits(a["x"], a["y"])
        elif v == "drag":
            out += self._gate_hits(a["x2"], a["y2"])
        elif (
            v in ("hold", "release")
            and (a.get("key") == "mouse" or (a.get("key") == "all" and "mouse" in self._planned_held))
            and self._pointer_at is not None
        ):
            out += self._gate_hits(*self._pointer_at)
        elif focus_key or (v == "type" and any(c in a["text"] for c in " \n\r")):
            out += self._focused()
            if not out and (carried := self._carried_target(cmd, held, switched)) is not None:
                out.append(carried)
        elif v == "type" or (v == "press" and pastes(set(a["keys"]))):
            # One word typed into a password, sign-in, signature or card
            # field always asks (SafetyGate.always_ask), so that field is
            # the target even without a space to press anything. A paste
            # (cmd+v, control+v) puts text there the same way.
            focused = self._focused()
            # Held back after a switch: the planned focus and the report still
            # count here, as before, so a one-word secret never asks less.
            secret = focused or ([self._focus, self._report_element()] if switched else [])
            out += [f for f in secret if f and always_ask_target(f, screen, weak=True)]
            if not focused:
                # Focus unknown: the paste or the typed word may land in any
                # card or password field on the screen (typed: public #3208).
                out += [e for e in screen if text_field(e) and always_ask_target(e, screen, weak=True)]
        if v in ("type", "el_type") and any(c in a["text"] for c in " \n\r") and not self._client_stale:
            # The client says a button has focus (a dialog's default button):
            # a typed space or line break reaches it, also when the line names
            # a field (an older client types through keys into whatever has focus).
            f = self.client_focus()
            # Held back after a switch: the raw report still counts for the
            # button check, as before, so a spaced line never asks less. It
            # never earns the text-area mark below.
            raw = None if f or not switched else self._report_element()
            if (b := f or raw) and focused_button([b]):
                out.append({**b, REPORTED_FOCUS: True})
            elif f and has_line_break(a["text"]):
                # Marked as the fresh report: the gate lets typed line breaks
                # into a document's text area only on that (_inserts_lines).
                out = [t for t in out if t != f] + [{**f, REPORTED_FOCUS: True}]
        if (
            (v == "type" or (v == "press" and pastes(set(a["keys"]))))
            and (sf := self._reported_secure_focus()) is not None
            and sf not in out
        ):
            out.append(sf)
        targets = [e for e in out if e]
        blind = ""
        if self.reads_tables():
            # This session reads the screen: a read that failed is no reason
            # to act (SafetyGate.assess `blind`).
            if v in ("click", "double", "drag") or (v in ("hold", "release") and a.get("key") in ("mouse", "all")):
                blind = self._table_blind()
            elif (focus_key or (v == "type" and any(c in a["text"] for c in " \n\r"))) and not targets:
                blind = "the focused element is unknown"  # as the gate words it
            elif v == "type" and not self._focus_at.get(id(cmd)):
                # One word typed where nothing is known to have focus, on a
                # frame whose table could not be read, may go into a password
                # or card field nobody saw (public #3208).
                blind = self._table_blind()
        if not blind and self.cfg.whole_screen and not self._user_pointed:
            blind = self._unnamed_point(cmd)
        # What the client's newest table has at the point, when it was read
        # for a later frame (`_late_name`): the gate judges the line by it
        # too, so a control that appeared there since the turn's table asks
        # by its own name. Only added: the turn's targets still count.
        gate_targets = list(targets)
        late = self._late_hit(cmd) if self.cfg.whole_screen else None
        if late is not None and late not in gate_targets:
            gate_targets.append(late)
        self._note_floor_late(cmd, late, blind)
        # Planned state after this line.
        self._pointer_at = pointer_after(cmd, self._pointer_at)
        if v == "hold" and a.get("key") == "mouse":
            self._hold_points[id(cmd)] = self._pointer_at
            self._planned_held.add("mouse")
        elif v == "hold":
            self._planned_held.add(a["key"])
        elif v == "release" and a.get("key") == "all":
            self._planned_held.clear()
        elif v == "release":
            self._planned_held.discard(a["key"])
        if moves_focus(cmd):
            self._client_stale = True
            self._focus_planned_t = time.monotonic()
            if v in ("el_type", "type") and leaves_field_at(a["text"]) >= 0:
                # A typed Tab, backtab or Escape (any control character but a
                # line break) can move focus to a control the brain cannot
                # name: the next Space, Return or spaced text asks.
                self._focus = None
            elif v in ("el_focus", "el_type"):
                self._focus = a.get("element")
            elif v == "type":
                if has_line_break(a["text"]) and self._focus is not None and is_search_field(self._focus):
                    self._focus = None  # Return in a search field opens what it found
            elif v in ("el_press", "click", "double") or focus_key:
                # A text field keeps focus once clicked; a button may open a
                # dialog whose default button takes it. Return in a search
                # field opens what it found (a chat, whose message field then
                # has focus): focus is unknown after it.
                el = a.get("element") if v == "el_press" else (targets[0] if targets else None)
                keys = set(a["keys"]) if v == "press" else {a.get("key")} if v == "hold" else set()
                searched = id(cmd) in self._carried_plans or (
                    bool(keys & RETURN_KEYS)
                    and el is not None
                    and (is_search_field(el) or search_or_address_field(el, need_chrome=True))
                )
                self._focus = el if el and el.get("role") in TEXT_ROLES and not searched else None
            else:
                self._focus = None
        self._carry_focus(cmd, held, stale_before, switched)
        if v in ("click", "double"):
            hit = targets[0] if targets else None
        elif v in ("move", "scroll") and "x" in a:
            hit = self._hit(a["x"], a["y"])
        else:
            hit = None
        keeps = getattr(self.gate, "floor_keeps_app", None)
        bar = app is not None and keeps is not None and keeps(cmd, held, app)
        if not bar and not keeps_app(cmd, hit, focus_before, held, self.clicks_keep_app()):
            self._plan_app = None
            self._plan_app_lost = True  # keys may go elsewhere: no later report names it this turn
            if len(self._app_left_ids) > 64:
                self._app_left_ids.clear()
            self._app_left_ids.add(id(cmd))
        # A key line's focus as planned before it (a Delete outside a text
        # input asks: gate.deletes_selection). Not a target: the risk
        # question and the name floor stay as they were. When neither the
        # brain nor the client can name it, the text input a run of editing
        # keys is still in counts (`_edit_focus`); any other line ends the run.
        focus: list[dict] = []
        if v in ("press", "hold"):
            # After a switch the editing run's field was in the app before.
            focus = self._focus_at.get(id(cmd)) or ([] if switched else list(self._edit_focus or []))
            keys = {_unside(k) for k in (a["keys"] if v == "press" else [a.get("key", "")])} | set(held)
            in_field = bool(focus) and all(text_input(e) for e in focus)
            self._edit_focus = focus if in_field and edits_in_place(keys - {"mouse"}) else None
        else:
            self._edit_focus = None
        # The user's own request, never screen or planner text: only it can
        # let a lock, sleep, log out, restart, shut down or force quit ask
        # instead of being refused (gate.system_check).
        request = getattr(self, "task", "") or ""
        plan = {
            "targets": gate_targets,
            "held": held,
            "app": app,
            "screen": screen,
            "blind": blind,
            "focus": focus,
            "request": request,
        }
        if getattr(self.gate, "profile", None) == "floor" or v == "el_press":
            plan["stale"] = stale
        marks = getattr(self.gate, "floor_marks_stale", None)
        if marks(cmd, held, app) if marks is not None else not (v == "wait" and not command_element(cmd)):
            self._plan_screen_moved = True
        return plan

    def _secure_focus_asks(self, cmd: Command, v: Verdict) -> Verdict:
        """Space or Return into a password field the client found (it
        refused typing there) asks, whatever the confirmations setting."""
        if self._secure_focus and v.action != "deny" and presses_focus(cmd):
            if command_element(cmd) is None:
                why = SECURE_FOCUS_REASON
                if v.force:
                    # It asks anyway (a terminal, unknown focus): the
                    # password field is the stronger reason, named first.
                    if v.reason.startswith("always asks: credentials"):
                        return v
                    return replace(v, action="confirm", reason=f"{why}; {v.reason}")
                return Verdict("confirm", why, v.risk, v.decision_ms, v.backend, force=True)
        return v

    def reads_tables(self) -> bool:
        """This session reads element tables from the client (it has sent
        one), so a frame without one is a failed read."""
        # A store that does not count its tables reads them (fail closed).
        return self.elements is not None and getattr(self.elements, "received", 1) > 0

    def _unnamed_point(self, cmd: Command) -> str:
        """UNNAMED_POINT when `cmd` fires at a point (a click, double or
        right click, a drag's drop, a mouse release, also `release all` with
        the mouse held) where no element of this turn's table in view has a
        name of its own; else "". Reads the planned pointer and held keys as
        they are before this line (call it from `_plan` before they move).
        With no table (the whole screen shared, no app table) every such
        point is unnamed.

        A label's value can name the point (`_value_name`). So can the
        client's newest table when it was read for a later frame
        (`_late_name`): a turn's table read while the app was still redrawing
        after the last click (System Settings rebuilding its sidebar, a sheet
        still opening) can miss the row or button the planner then clicks."""
        point = self._fires_at(cmd)
        if point is None:
            return "" if cmd.verb != "release" or not self._releases_mouse(cmd) else UNNAMED_POINT
        hit = self._hit(*point)
        if hit is not None and (element_name(hit) or self._value_name(cmd, hit, point, self.table)):
            return ""
        if self._late_name(cmd, point):
            return ""
        return UNNAMED_POINT

    async def _named_at_point(self, cmd: Command, frame: Frame, plan: dict | None, v: Verdict) -> Verdict:
        """A click, double click or drag the gate asked about only because no
        row of the turn's table names its point (UNNAMED_POINT, `_plan`
        `blind`): the client is asked what is there now (`hit_test`, a fresh
        accessibility hit test in the app commands go to, answered only where
        that app's own window is in front at the point). An element with a
        name of its own stands in for the row the table lacked: the gate
        checks the line again with it as the target, as it checks a click on
        a named row (the name floors, Send, Delete or Pay asks by its name,
        the risk question names it). No answer, another app's window there,
        a password field, no name of its own, a role a table would not list
        (HIT_ROLES: a window or web area answers over a canvas), or a box
        that does not hold the point: the ask stands. Not asked after an
        earlier line of this turn that may have changed the screen (a menu
        or sheet still opening could be under the point while the app's
        tree shows what was there before), nor for a line refused outright,
        nor when the turn's table was cut short: the gate reads the text
        around a target ("You will be charged" above a Continue button, a
        Pay button's own label) from that table, and a cut table may miss
        it. The pay and commit floor (`_blind_commit_verdict`) still applies
        to a point the hit test named."""
        # Floor profile: the gate lets a click no row names run, and the
        # brain's blind-commit rule (W2) may then ask; the ruling lets it run
        # when the point's element is known and not commit-like, so the hit
        # test is asked for that click too (_floor_w2_asks).
        floor_w2 = v.action == "allow" and self._floor_w2_asks(cmd)
        if (
            self.hit_test is None
            or not plan
            or plan.get("blind") != UNNAMED_POINT
            or (v.action != "confirm" and not floor_w2)
            or cmd.verb not in ("click", "double", "drag")
        ):
            return v
        point = self._fires_at(cmd)
        if point is None:
            return v
        # `_repeats` recorded this line last: the ones before it ran earlier this turn.
        if any(verb in MUTATING for verb in self._turn_action_verbs[:-1]):
            self._log("hit_test", verb=cmd.verb, skipped="an earlier line this turn may have changed the screen")
            return v
        if self.table is not None and self.table.truncated:
            self._log("hit_test", verb=cmd.verb, skipped="the table was cut short")
            return v
        t0 = time.monotonic()
        try:
            el = await self.hit_test(point[0], point[1], frame)
        except Exception:
            el = None  # no answer: the ask stands
        ms = round((time.monotonic() - t0) * 1000, 1)
        px, py = point
        usable = (
            isinstance(el, dict)
            and el.get("role") in HIT_ROLES
            and bool(element_name(el))
            and not secure_field(el)
            and el["x"] <= px < el["x"] + el["w"]
            and el["y"] <= py < el["y"] + el["h"]
        )
        if not usable:
            if (
                floor_w2
                and self.gate.platform == "macos"
                and isinstance(el, dict)
                and self.table is not None
                and self._maps_click(cmd, self.task or "")
                and (
                    secure_field(el)
                    or element_name(el)
                    or (
                        el.get("page_url")
                        and not any(
                            e.get("page_url") == el["page_url"] and e.get("page_rect")
                            for e in self.table.elements.values()
                        )
                    )
                )
            ):
                return Verdict("confirm", "the hit test did not verify an unnamed point on the active map")
            # No answer can also mean the point is under another app.
            # Only a canvas hit in the same live document counts here.
            if (
                floor_w2
                and isinstance(el, dict)
                and el.get("role") in ("AXWebArea", "AXGroup")
                and not element_name(el)
                and el.get("page_url")
                and el["x"] <= px < el["x"] + el["w"]
                and el["y"] <= py < el["y"] + el["h"]
                and self._floor_reference_click(cmd, el["page_url"])
            ):
                self._floor_point_ok.add(id(cmd))
            self._log("hit_test", verb=cmd.verb, named=False, found=isinstance(el, dict), ms=ms)
            return v
        self._log("hit_test", verb=cmd.verb, named=True, role=el.get("role"), ms=ms)
        context = f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}"
        again = await self.gate.assess(cmd, frame, context, **{**plan, "targets": [*plan["targets"], el], "blind": ""})
        if floor_w2:
            if again.action == "allow" and send_screen([el]) is None and not _floor_commit_like(el):
                if len(self._floor_point_ok) > 64:  # never finalized
                    self._floor_point_ok.clear()
                self._floor_point_ok.add(id(cmd))
            return again
        if again.action == "confirm" and v.force and not again.force:
            # The name only lifts the ask when the gate lets the click run;
            # one it still asks about asks whatever the confirmations
            # setting, as the unnamed point did.
            again = replace(again, force=True)
        return again

    def _releases_mouse(self, cmd: Command) -> bool:
        a = cmd.args
        return a.get("key") == "mouse" or (a.get("key") == "all" and "mouse" in self._planned_held)

    def _fires_at(self, cmd: Command) -> tuple[int, int] | None:
        """Where a pixel line fires (a click's point, a drag's drop, the
        planned pointer for a mouse release), or None: no such line, or a
        release whose point is unknown."""
        v, a = cmd.verb, cmd.args
        if v in ("click", "double") and "x" in a:
            return (a["x"], a["y"])
        if v == "drag":
            return (a["x2"], a["y2"])
        if v == "release" and self._releases_mouse(cmd):
            return self._pointer_at
        return None

    def _newer_table(self) -> ElementTable | None:
        """The client's newest table when it is not this turn's and was read
        for a later frame of the same size, else None."""
        turn = self.table
        newest = getattr(self.elements, "latest", None) if self.elements is not None else None
        if turn is None or newest is None or newest is turn or not newest.fits(turn.width, turn.height):
            return None
        return newest if newest.frame_seq > turn.frame_seq else None

    def _late_hit(self, cmd: Command) -> dict | None:
        """What the newest table (`_newer_table`) has where `cmd` fires, or None."""
        newer = self._newer_table()
        point = self._fires_at(cmd)
        return self._hit_in(newer, *point) if newer is not None and point is not None else None

    def _note_floor_late(self, cmd: Command, late: dict | None, blind: str) -> None:
        """Floor profile: remember `late`, the newest table's element at a
        click's point, when nothing in this turn's table is there and the
        newest table named the point (`_late_name`: a name or value that
        clears the stricter floors), so the gate judges the line by it and
        it does not ask as an unnamed point. The blind-commit rule (W2) then
        treats it as a point the hit test named (`_floor_late_ok`). Call
        from `_plan`, after `blind`."""
        if (
            late is None
            or blind
            or getattr(self.gate, "profile", "") != GATE_FLOOR
            or cmd.verb not in ("click", "double")
            or "x" not in cmd.args
        ):
            return
        point = (cmd.args["x"], cmd.args["y"])
        newer = self._newer_table()
        if self._hit(*point) is not None or newer is None or newer.truncated or not self._late_name(cmd, point):
            return
        if len(self._floor_late) > 64:  # never finalized
            self._floor_late.clear()
        self._floor_late[id(cmd)] = late

    def _floor_late_ok(self, cmd: Command) -> bool:
        """The blind-commit rule (W2) lets a click run whose point only the
        client's newest table named (`_note_floor_late`), as it does one the
        hit test named (`_named_at_point`): that element is not commit-like
        and no send screen, and no earlier line this turn may have changed
        the screen. Read once per line."""
        late = self._floor_late.pop(id(cmd), None)
        if late is None:
            return False
        # `_repeats` recorded this line last: the ones before it ran earlier this turn.
        if any(verb in MUTATING for verb in self._turn_action_verbs[:-1]):
            return False
        return send_screen([late]) is None and not _floor_commit_like(late)

    def _late_name(self, cmd: Command, point: tuple[int, int]) -> str:
        """The name the newest table (`_newer_table`) gives the point, or "":
        its element's own name, or its value as `_value_name` reads it, and
        either must clear the same floors a value does (`_clears`), so a late
        Delete, Allow or Sign in never ends the ask. The gate also judges the
        line by that element (`_plan` adds it to the targets)."""
        newer = self._newer_table()
        el = self._hit_in(newer, *point) if newer is not None else None
        if el is None:
            return ""
        own = element_name(el)
        if not own:
            return self._value_name(cmd, el, point, newer)
        names = element_names(el)
        return own if self._clears(cmd, el, el, names, point, newer) else ""

    def _value_name(self, cmd: Command, hit: dict, point: tuple[int, int], table: ElementTable | None) -> str:
        """The value that names `hit` at `point` in `table` for
        `_unnamed_point`, or "". Only a label or name field
        (VALUE_NAMED_ROLES) with no name of its own, a single short line,
        never a password field, and only when it clears the floors
        (`_clears`). The gate still judges the line by the element as the
        table lists it: this only ends the unnamed-point ask."""
        value = hit.get("value")
        if hit.get("role") not in VALUE_NAMED_ROLES or secure_field(hit) or not isinstance(value, str):
            return ""
        if "\n" in value or "\r" in value or not value.strip() or len(value.strip()) > VALUE_NAME_CHARS:
            return ""
        value = value.strip()
        return value if self._clears(cmd, hit, {**hit, "title": value}, [value], point, table) else ""

    def _clears(
        self, cmd: Command, own: dict, named: dict, names: list[str], point: tuple[int, int], table: ElementTable | None
    ) -> bool:
        """`named` (an element with its name, a value given as its title)
        names the point only when the name floors pass on it
        (`SafetyGate.floor`, `always_ask_target`), and its names, the dialog
        around it and every element in view around the point clear a
        stricter word list (VALUE_COMMITS), money (VALUE_MONEY) and the floors
        (a label inside a Delete button). A button that backs out (Cancel,
        No, Not now) is not held to its dialog's words, as in the gate's
        floor. Never in a system prompt or a privacy pane, where a label may
        grant access. `own` is the element as its table lists it."""
        task = getattr(self, "task", "") or ""
        screen = [*table.elements.values()] if table is not None else []

        def clear(text: object) -> bool:
            if not isinstance(text, str) or not text.strip():
                return True
            t = text.strip()
            return not (
                risky(t)
                or VALUE_COMMITS.search(t)
                or VALUE_MONEY.search(t)
                or perm.privacy_pane(t)
                or always_ask_target({"role": "AXButton", "title": t}, (), task, weak=True)
            )

        if SafetyGate.floor(cmd, "", [named]) or always_ask_target(named, screen, task, weak=True):
            return False
        if not all(clear(n) for n in names):
            return False
        backs_out = bool(BACKS_OUT.match(element_name(named)))
        around = ("value", "ancestor") if backs_out else ("value", "dialog", "layer", "context", "ancestor")
        if not all(clear(named.get(k)) for k in around):
            return False
        x, y = point
        for el in screen:
            if (
                el is own
                or el.get("covered")
                or not (el["x"] <= x < el["x"] + el["w"] and el["y"] <= y < el["y"] + el["h"])
            ):
                continue
            if not all(clear(t) for t in [*element_names(el), el.get("value"), el.get("dialog")]):
                return False
        listed = table.app if table is not None else None
        target = getattr(self.gate, "target_app", lambda: None)()
        hosts = host_names(listed, self.frontmost_app(), self.notes_app(), self._plan_app, target)
        if hosts & perm.PROMPT_APPS:
            return False
        if hosts & perm.SETTINGS_APPS:
            texts = [t for e in screen for t in [*element_names(e), e.get("value")] if isinstance(t, str)]
            if any(perm.privacy_pane(t) for t in texts):
                return False
        return True

    def _table_blind(self) -> str:
        """Why this turn's table cannot name what a pixel line lands on, or
        "": none fits the frame, or it was read for an older frame."""
        if self.table is None:
            return "the element table for this frame could not be read"
        if self._table_for is not None and self.table.frame_seq < self._table_for:
            return "the element table is older than the frame, so what the line lands on is unknown"
        return ""

    async def _let_go_before_exit(self, why: str) -> None:
        """A run is ending (done, early done, max turns, timeout, an
        interrupt, an error or a cancel) with the mouse button still down.
        Letting go where the pointer is would fire the control under it: move
        back to where the button went down and let go there first, even after
        a stop. Best effort: if the move does not run, the button stays down."""
        if self._held_at is None:
            return
        frame = self.ring.newest()
        release = parse_line("release mouse")
        if frame is None or not isinstance(release, Command):
            return
        now = self.clock.now()
        timing = ActionTiming(0, 0, f"release mouse  [{why}]", frame.t, now, now, now, now)
        self._releasing = True
        try:
            await self._release_where_pressed(release, timing, frame)
        finally:
            self._releasing = False

    async def _let_go_bounded(self, why: str) -> None:
        """`_let_go_before_exit` within LET_GO_TIMEOUT_S, for a run or a
        batch that is ending on an error, a cancel or a closed connection.
        When the move back stalls (a slow client), the release still goes
        out after it: the client runs lines in order, so it lets go where the
        move left the pointer, not over the control the drag ended on."""
        try:
            async with asyncio.timeout(LET_GO_TIMEOUT_S):
                await self._let_go_before_exit(why)
        except BaseException:
            pass  # best effort; held input is released after this either way
        if self._moving_back:
            self._moving_back = False
            try:
                async with asyncio.timeout(1):
                    await self._release_after_stalled_move()
            except BaseException:
                pass

    async def _release_after_stalled_move(self) -> None:
        """Send `release mouse` without waiting for it to run. Commands run
        in this process here, so a move back cannot stall: nothing to do."""

    async def _release_held_keys(self, timing: ActionTiming, frame: Frame) -> None:
        """Release keyboard keys the agent holds after a refused shortcut ends
        the turn, so a split `hold cmd` + refused `press space` never leaves a
        modifier stuck down on the next turn. A held mouse button is left alone
        here (letting go blindly could click whatever is under the pointer)."""
        keys = sorted(self.gate.held - {"mouse"})
        if not keys:
            return
        self._releasing = True
        try:
            for key in keys:
                rel = parse_line(f"release {key}")
                if not isinstance(rel, Command):
                    continue
                done = asyncio.get_running_loop().create_future()
                done.set_result(Verdict("allow", "release held key after refused shortcut"))
                now = self.clock.now()
                t = ActionTiming(
                    timing.turn, timing.index, f"{rel.raw}  [refused shortcut]", timing.frame_t, now, now, now, now
                )
                await self._dispatch(rel, t, frame, done)
                self._planned_held.discard(key)
        finally:
            self._releasing = False

    async def _release_where_pressed(self, release: Command, timing: ActionTiming, frame: Frame) -> None:
        """A refused `release mouse` still leaves the button down, and letting
        go where the pointer is (Stop and Esc twice release every held
        button) would fire the control under it. Move back to where the
        button went down and let go there, only once the move ran: dragging
        off a control before letting go cancels it. Both lines skip the gate:
        they undo a press the gate allowed."""
        at, self._held_at = self._held_at, None
        if at is None:
            return
        back = parse_line(f"move {at[0]} {at[1]}", width=frame.width, height=frame.height)
        if not isinstance(back, Command):
            return
        self._pointer_at = at
        for c in (back, release):
            done = asyncio.get_running_loop().create_future()
            done.set_result(Verdict("allow", "release where pressed (the release was refused)"))
            now = self.clock.now()
            t = ActionTiming(
                timing.turn, timing.index, f"{c.raw}  [release where pressed]", timing.frame_t, now, now, now, now
            )
            self._moving_back = c is back  # stays set if the move stalls and is cancelled
            await self._dispatch(c, t, frame, done)
            self._moving_back = False
            ran = (
                self.timings
                and self.timings[-1] is t
                and t.extra.get("verdict") == "allow"
                and not t.extra.get("error")
            )
            if not ran:
                # Not let go here, where the drag got to: releasing held
                # input (the executor, or the client's own stop) takes the
                # button back to where it went down first.
                self.print(f"  {c.raw} did not run: held input is let go where the button went down")
                return

    def _snap(self, cmd: Command) -> Command:
        """`point X Y` on an element of this turn's table becomes `point #N`:
        the client then flies to the element's exact frame (re-read when it
        runs) instead of the model's pixel guess. The smallest element under
        the point wins; with none, the pixel point stays."""
        table = self.table
        if table is None or cmd.verb != "point_at":
            return cmd
        x, y = cmd.args["x"], cmd.args["y"]
        hits = [
            (el["w"] * el["h"], n, el)
            for n, el in table.elements.items()
            # A row behind another app's window is not what a point there reaches.
            if not el.get("covered") and el["x"] <= x < el["x"] + el["w"] and el["y"] <= y < el["y"] + el["h"]
        ]
        if not hits:
            return cmd
        _, n, el = min(hits, key=lambda h: (h[0], h[1]))
        label = cmd.args.get("label") or element_name(el)[:MAX_LABEL_CHARS]
        line = f"point #{n}" + (f" {quote(cmd.args['label'])}" if cmd.args.get("label") else "")
        return Command(
            "el_point",
            {"el": n, "element": el, "table": table.table, "label": label},
            line,
            cmd.index,
            source=cmd.as_written,
            comment=cmd.comment,
        )

    def _stopping(self) -> bool:
        """The kill switch or an interrupt is set, outside the move back and
        release that let go of a held mouse button (those run after a stop)."""
        return (self.killswitch.stopped or self.interrupted.is_set()) and not self._releasing

    async def _start_retry(self, cmd: Command, frame: Frame) -> None:
        """Prepare a fresh wire attempt before retrying a refused command."""

    def _restore_gate(self, held: set[str], typed_state: tuple) -> None:
        """Undo finalize's held-key and typed-line tracking for a line that never ran."""
        if held != self.gate.held:
            self.gate.held.clear()
            self.gate.held.update(held)
        if hasattr(self.gate, "typed_line"):
            self.gate.typed_line, self.gate.typed_overflow = typed_state[:2]
        if len(typed_state) > 2 and hasattr(self.gate, "typed_in_task"):
            self.gate.typed_in_task = typed_state[2]
        if len(typed_state) > 3 and hasattr(self.gate, "typed_unknown"):
            self.gate.typed_unknown = typed_state[3]
        if len(typed_state) > 4 and hasattr(self.gate, "_floor_unsent"):
            self.gate._floor_unsent = typed_state[4]
        if hasattr(self.gate, "forget_address_bar"):
            self.gate.forget_address_bar()  # an address-bar shortcut that never ran

    def _skip_stopped(
        self,
        cmd: Command,
        timing: ActionTiming,
        held: set[str] | None = None,
        typed_state: tuple | None = None,
    ) -> None:
        """The run stopped while this line waited for the gate (the decider,
        or the user's answer): it is not sent. Not a failure or a denial, so
        an interrupt stays an interrupt and does not become a stop. `held` is
        the gate's held keys before this line's finalize."""
        timing.dispatched_t = self.clock.now()
        timing.extra["skipped"] = "interrupted"
        if held is not None and held != self.gate.held:
            # finalize counted a hold (or a release) that never reached the OS.
            self.gate.held.clear()
            self.gate.held.update(held)
        if typed_state is not None and hasattr(self.gate, "typed_line"):
            self.gate.typed_line, self.gate.typed_overflow = typed_state[:2]
        if typed_state is not None and len(typed_state) > 2 and hasattr(self.gate, "typed_in_task"):
            self.gate.typed_in_task = typed_state[2]
        if typed_state is not None and len(typed_state) > 3 and hasattr(self.gate, "typed_unknown"):
            self.gate.typed_unknown = typed_state[3]
        if typed_state is not None and len(typed_state) > 4 and hasattr(self.gate, "_floor_unsent"):
            self.gate._floor_unsent = typed_state[4]
        if hasattr(self.gate, "forget_address_bar"):
            self.gate.forget_address_bar()  # an address-bar shortcut that never ran
        if cmd.verb in MUTATING and self._turn_actions and self._turn_actions[-1] == self._action_entry(cmd):
            self._turn_actions.pop()  # _repeats recorded a line that never ran
            if self._turn_keys and self._turn_keys[-1][0] == self._line_key(cmd):
                self._turn_keys.pop()
        if cmd.verb in draw.ALL_DRAW_VERBS:
            self.draw_budget.release(cmd)
        if cmd.verb == "hold" and cmd.args.get("key") == "mouse":
            self._planned_held.discard("mouse")  # the button never went down
        self._not_run(cmd)
        self.confirmed.append(f"{cmd.as_written} (skipped: interrupted)")
        self.print(f"  SKIPPED {cmd.raw}: stopped before it was sent")
        self._log("stop_skipped", line=cmd.raw)
        self._finish_timing(timing)

    async def _finalize(self, cmd: Command, assessed: Verdict) -> Verdict:
        verdict = await self._finalize_line(cmd, assessed)
        # Only a live question counts. Assessments can be speculative and
        # rejected commands never reach the table of executed actions.
        if verdict.declined:
            self._confirmation_refused = True
        return verdict

    async def _finalize_line(self, cmd: Command, assessed: Verdict) -> Verdict:
        """gate.finalize. In the CLI the user answers a confirmation at the
        terminal, and the input monitor sees those keys: while the prompt is
        open they are the answer, not a takeover (`interrupt`)."""
        if self._batch and _asks_kind(assessed):
            self._batch_stop = True
        confirm = self.gate.confirm
        if confirm is None or self.cfg.app_client:
            return await self.gate.finalize(cmd, assessed)

        async def answered(c: Command, v: Verdict) -> bool:
            if await self._start_launch_covers(c, v):
                return True  # public #3519: answered by the one ask before `press win`
            ok = False
            try:
                ok = bool(await self._ask_terminal(confirm, c, v))
                return ok
            finally:
                # The run log says a confirmation was asked and how it was
                # answered (the e2e suite's "asked and stopped" check).
                self._log("confirm_asked", line=c.as_written, ok=ok)

        self.gate.confirm = answered
        try:
            return await self.gate.finalize(cmd, assessed)
        finally:
            self.gate.confirm = confirm

    async def _ask_said_confirm(self, ask: str) -> bool:
        """The confirm card for a say that asks the user to confirm an act
        (brain/say_turn.confirm_ask). It asks whatever the confirmations
        setting, as a named Delete or Pay does. A yes is never held: the line
        that acts still goes through the gate, which asks again."""
        cmd = Command("say", {"text": ask}, f"say {quote(ask)}")
        v = Verdict("confirm", f"{say_turn.SAID_CONFIRM}{ask}", force=True)
        out = await self._finalize(cmd, v)
        yes = out.action == "allow"
        self._log("said_confirm", said=ask, ok=yes)
        return yes

    async def _ask_terminal(self, confirm, c: Command, v: Verdict, shell: bool = False) -> bool:
        """One terminal confirmation (the gate's, or `_ask_to_adopt`'s). While
        it is open the keys the user types are the answer, not a takeover.
        `shell`: the one ask for a Start-menu launch (public #3519). Its keys
        go to the shell, not to a window: the prompt names none, and the click
        that brings (or keeps) the terminal in front is the answer's click even
        when the terminal was in front when it opened."""
        self._answering = True
        self._asked_t = time.monotonic()
        self._prompt_click_excused = False
        closed = False
        try:
            if self.front_app is not None:
                # Every prompt records the app in front again (an approved
                # click may have brought another app forward since the
                # last one), unless that is the app the user answered the
                # last prompt in: then the terminal is still in front and
                # the target recorded before stays. Not readable: no
                # target, and the next keyboard line is refused.
                front, kind = await asyncio.to_thread(self._read_front)
                if front is None or front != self._answered_in:
                    self._refocus_target = front
                    self._target_kind = kind
                    self._target_pending = False
                    self._target_win = await self._front_window_of(front)
                    self._surface_closed = False
                # Public #3172: the line may be bound to the window the last
                # click landed on instead (planned_window.py); unproven, the
                # record above stands.
                self._bound = None
                if front is not None and self._windows_on() and self._answers_at_terminal():
                    win = await asyncio.to_thread(self.front_app.front_window)  # type: ignore[attr-defined]
                    if win is not None and win[1] == front:
                        self._bound = self._planned.at_prompt(win, kind)
                if self._bound is not None and not self._bound.replaced:
                    # The yes is for that window: the prompt names it. A
                    # window that cannot be named is not bound (the record
                    # above stands, as before).
                    into = await asyncio.to_thread(self._window_label, self._bound.window)
                    if into is None:
                        self._bound = None
                        self._log("refocus", line=c.verb, result="bound_unnamed")
                    else:
                        v = replace(v, into=into)
                if self._bound is not None:
                    self._log("refocus", line=c.verb, result="bound", replaced=self._bound.replaced)
                # #870, an unbound keyboard line: its keys go to the app recorded
                # above (main's refocus). The prompt names that app and window,
                # and when it is not the app the task was working in, the line
                # is refused after the answer.
                self._off_task = False
                self._unbound_win = None
                if self._bound is None and sends_keys(c) and front is not None and front == self._refocus_target:
                    win = None
                    if self._windows_on():
                        win = await asyncio.to_thread(self.front_app.front_window)  # type: ignore[attr-defined]
                        if win is None or win[1] != front:
                            win = None
                    task = self._task_win
                    if task is not None:
                        if await asyncio.to_thread(self._frame_host, task[1]):
                            # A Store app: the frame clicked in, not any window
                            # of the host process all Store apps share.
                            self._off_task = win != task
                            if not self._off_task:
                                self._unbound_win = task
                        else:
                            self._off_task = front != task[1]
                        if self._off_task:
                            self._log("refocus", line=c.verb, result="off_task_at_prompt")
                    if win is not None:
                        into = await asyncio.to_thread(self._window_label, win)
                        if into is not None:
                            v = replace(v, into=into)
            if shell:
                v = replace(v, into=None)
            ok = await confirm(c, v)
            closed = True
        finally:
            self._answering = False
            self._answered_t = time.monotonic()
            if self.front_app is not None:
                self._refocus_due = True
                self._answered_in = None
            if not closed:
                # Ctrl+C, EOF or a cancel: no answer, so held mouse input
                # (#2997) is a takeover.
                self._prompt_clicked = False
                self._release_prompt_mouse()
        if self.front_app is not None:
            self._answered_in = await asyncio.to_thread(self.front_app.front_pid)
        await self._settle_prompt_mouse(shell=shell)
        return ok

    def _front_kind(self) -> str | None:
        """Public #3172: the short-lived surface in front ("search", "menu",
        "popup"), else None. A reader without `transient_front`, or one that
        fails, reports none."""
        reader = getattr(self.front_app, "transient_front", None)
        if reader is None:
            return None
        try:
            kind = reader()
        except Exception:
            return None
        return kind if kind in TRANSIENT_KINDS else None

    def _read_front(self) -> tuple[int | None, str | None]:
        """The front app's pid and, when it is read, what kind of surface it shows."""
        assert self.front_app is not None
        front = self.front_app.front_pid()
        return front, (self._front_kind() if front is not None else None)

    async def _ask_to_adopt(self, cmd: Command, pid: int) -> str | None:
        """A click is pending and an app that is neither the old target nor
        the terminal is in front: it may be the app the click brought, or one
        that came forward on its own (a Gatekeeper or update dialog). Ask the
        user, through the terminal prompt, before typing into it. Returns None
        on a yes (the prompt re-recorded the target and the app answered in,
        as any prompt does), else the reason the line is refused: no terminal
        prompt here, an unreadable bundle id, a system agent on the floor list
        (`ADOPT_NEVER`, refused without asking), or a no."""
        confirm = self.gate.confirm
        if confirm is None or self.cfg.app_client or self.front_app is None:
            return "adopt_cannot_ask"
        if getattr(self.gate, "profile", "main") == "floor":
            # A wrong target is not a question under the floor profile: the
            # line is refused, and the next keyboard line without a target
            # too, as after a no (Config.gate_profile).
            self._log("refocus", line=cmd.verb, result="adopt_floor")
            return "adopt_floor"
        bundle = await asyncio.to_thread(self.front_app.bundle_id, pid)
        if bundle is None:
            return "adopt_bundle_unknown"
        if bundle.lower() in ADOPT_NEVER:
            self._log("refocus", line=cmd.verb, result="adopt_never", bundle=bundle)
            return "adopt_never"
        name = await asyncio.to_thread(self.front_app.app_name, pid) or bundle
        verdict = Verdict("confirm", reason=f'the click brought "{name}" ({bundle}) forward; type into it?')
        self._log("refocus", line=cmd.verb, result="adopt_ask", bundle=bundle)
        # The prompt records the app in front when it opens as the target, as
        # every prompt does. Only an explicit yes that still names this app
        # may keep it: on a no, a timeout, EOF, Ctrl+C, an exception, or a
        # yes after the app in front changed (`adopt_changed`), the target
        # is dropped. A refusal can become "skipped: interrupted" (mouse input
        # while answering) and the run goes on: the next keyboard line before
        # a new prompt must then be refused (`no_target`), never sent to it.
        adopted = False
        try:
            if not await self._ask_terminal(confirm, cmd, verdict):
                return "adopt_declined"
            target, answered_in = self._refocus_target, self._answered_in
            if self._target_pending or target != pid or answered_in is None or target == answered_in:
                return "adopt_changed"
            adopted = True
            return None
        finally:
            if not adopted:
                self._refocus_target = None
                self._target_kind = None
                self._target_win = None
                self._target_pending = False
                self._bound = None
                self._log("refocus", line=cmd.verb, result="adopt_target_dropped")

    async def _refocus(self, cmd: Command) -> str | None:
        """Issue #236: before the first keyboard line after a terminal
        confirmation, bring the target app back to the front and check it is
        frontmost. Returns TARGET_NOT_IN_FRONT when it cannot (the line must
        not be sent), else None. Also refused: no target (the frontmost app
        could not be read) and a target that is the app the user answered in
        (the terminal was in front when the prompt opened), since typing
        there is what this guards against; the app the user answered in
        could not be read (the terminal check cannot be made); a third app
        in front, neither the target nor the app the user answered in, when
        no click is pending (a dialog that came forward on its own), or
        unreadable. With a pending target (`_retarget`: a click left the
        terminal in front): the terminal or the old target in front is
        refused (the click brought nothing that can be confirmed), and any
        other app in front is adopted as the target only after the user says
        yes at a terminal prompt (`_ask_to_adopt`; system agents and an
        unreadable bundle id are refused without asking). On success the target is kept in `_send_to`
        for `_still_in_front`."""
        if not self._refocus_due or self.front_app is None or not sends_keys(cmd) or self._stopping():
            return None
        if self._bound is not None and not self._target_pending:
            return await self._refocus_bound(cmd, self._bound)
        if self._surface_closed and not self._target_pending:
            return self._refocus_after_closed(cmd)
        target, answered_in = self._refocus_target, self._answered_in
        if target is None or answered_in is None or target == answered_in:
            if target is None:
                result = "no_target"
            elif answered_in is None:
                result = "answered_in_unknown"
            else:
                result = "target_is_terminal"
            return self._refuse_keys(cmd, result)
        if self._off_task and not self._target_pending:
            # #870: the app in front when the prompt opened is not the app the
            # task was working in (the last click target), and nothing proves
            # the line is for it: refused, never typed into that app.
            return self._refuse_keys(cmd, "off_task_app", OFF_TASK_APP)
        front, kind = await asyncio.to_thread(self._read_front)
        if self._target_pending:
            if front is None or front == answered_in:
                return self._refuse_keys(cmd, "pending_terminal_in_front")
            if front == target:
                return self._refuse_keys(cmd, "pending_old_target_in_front")
            why = await self._ask_to_adopt(cmd, front)
            if why is not None:
                return self._refuse_keys(cmd, why)
            if self._stopping():
                return None  # stopped during the ask: the stop check skips the line
            # A yes for this app: the ask recorded it as the target (clearing
            # pending) and the app the user answered in.
            target, answered_in = self._refocus_target, self._answered_in
            front = await asyncio.to_thread(self.front_app.front_pid)
            if front != target and front != answered_in:
                return self._refuse_keys(cmd, "other_app_in_front")
            self._log("refocus", line=cmd.verb, result="adopted")
        elif self._target_kind is not None and (front != target or kind != self._target_kind):
            # Public #3172: the Start-menu search, menu or popup the line was
            # for is no longer in front, so it closed on the click that
            # brought the terminal forward. Activating its process again
            # would bring some other window (or nothing the user can see),
            # so the line is dropped, with the reason the planner reads.
            closed = self._target_kind
            what = TARGET_CLOSED_NAMES.get(closed, "window")
            # Dropped: until a click or a prompt records another target, only
            # SHELL_KEYS pass (_refocus_after_closed).
            self._refocus_target = None
            self._target_kind = None
            self._target_win = None
            self._unbound_win = None
            self._surface_closed = True
            return self._refuse_keys(cmd, "transient_target_closed", TARGET_CLOSED.format(what=what), kind=closed)
        elif front != target and front != answered_in:
            return self._refuse_keys(cmd, "other_app_in_front")
        frame = self._unbound_win if self._unbound_win is not None and self._unbound_win[1] == target else None
        if frame is None and self._windows_on():
            # Public #3172: the exact window in front when the target was
            # recorded, by its handle, never another window of its process.
            win = self._target_win
            if win is None or win[1] != target:
                return self._refuse_keys(cmd, "target_window_unknown")
            if not await asyncio.to_thread(self.front_app.window_alive, *win):  # type: ignore[attr-defined]
                return self._refuse_keys(cmd, "target_window_closed")  # as main: not in front
            frame = win
        if frame is not None:
            # #870, a Store app: its frame, not the host's first window.
            how = await asyncio.to_thread(bring_window_to_front, self.front_app, frame)
        else:
            how = await asyncio.to_thread(bring_to_front, self.front_app, target)
        self._log("refocus", line=cmd.verb, result="ok" if how else "not_in_front", via=how)
        if not how:
            return self._refuse_keys(cmd, None)
        self._refocus_due = False
        self._send_to = target
        self._send_to_win = frame
        return None

    def _frame_host(self, pid: int) -> bool:
        """#870: `pid` is a Store app frame host (Windows), whose windows
        belong to every Store app."""
        try:
            return (self.front_app.bundle_id(pid) or "") in WINDOWS_FRAME_HOSTS  # type: ignore[union-attr]
        except Exception:
            return False

    def _windows_on(self) -> bool:
        """The planned window is tracked (public #3172): a live CLI whose
        front app reader reads windows (Windows, macOS)."""
        return not self.cfg.app_client and window_readers(self.front_app)

    async def _refocus_bound(self, cmd: Command, bound: Binding) -> str | None:
        """Public #3172: `_refocus` for a line the prompt bound to its
        planned window (planned_window.py) instead of the app in front when
        the prompt opened. The line goes to that window or is refused; never
        to the window in front instead. Refused: the app answered in unknown;
        the planned window is the terminal's (the click landed on it); another
        window of its app came forward in its place; it closed; a third app,
        neither the terminal nor what was in front at the prompt, is in front
        (as `_refocus`); it is not read back in front."""
        front_app = self.front_app
        assert front_app is not None
        win, pid = bound.window
        answered_in = self._answered_in
        if answered_in is None:
            return self._refuse_keys(cmd, "answered_in_unknown", bound=True)
        if pid == answered_in:
            return self._refuse_keys(cmd, "target_is_terminal", PLANNED_IS_TERMINAL, bound=True)
        if bound.replaced:
            return self._refuse_keys(cmd, "planned_window_replaced", PLANNED_REPLACED, bound=True)
        if not await asyncio.to_thread(front_app.window_alive, win, pid):  # type: ignore[attr-defined]
            return self._refuse_keys(cmd, "planned_window_closed", PLANNED_CLOSED, bound=True)
        front = await asyncio.to_thread(front_app.front_window)  # type: ignore[attr-defined]
        if front is None:
            return self._refuse_keys(cmd, "other_app_in_front", bound=True)
        if front != bound.window:
            if front[1] == pid:
                return self._refuse_keys(cmd, "planned_window_replaced", PLANNED_REPLACED, bound=True)
            if front[1] not in (answered_in, self._refocus_target):
                return self._refuse_keys(cmd, "other_app_in_front", bound=True)
        how = await asyncio.to_thread(bring_window_to_front, front_app, bound.window)
        self._log("refocus", line=cmd.verb, result="ok" if how else "not_in_front", via=how, bound=True)
        if not how:
            return self._refuse_keys(cmd, None)
        self._refocus_due = False
        self._send_to = pid
        self._send_to_win = bound.window
        return None

    def _window_label(self, window: Window) -> str | None:
        """`App, window title` for the prompt of a bound line (public #3172),
        each part cut by `prompt_label`; `App, untitled window` when it has
        no title. None when the app cannot be named or the window is gone.
        Shown only in the terminal, never logged."""
        front_app = self.front_app
        assert front_app is not None
        win, pid = window
        try:
            # #870: a Store app's frame names the app it hosts, not the frame
            # host every Store app shares.
            hosted = getattr(front_app, "hosted_pid", None)
            app_pid = (hosted(win, pid) if callable(hosted) else None) or pid
            app = prompt_label(front_app.app_name(app_pid) or front_app.bundle_id(app_pid) or "")
            title = front_app.window_title(win, pid)  # type: ignore[attr-defined]
        except Exception:
            return None
        if not app or title is None:
            return None
        return f"{app}, {prompt_label(title) or 'untitled window'}"

    async def _window_under(self, cmd: Command, frame: Frame | None) -> Window | None:
        """The app window an approved left click is about to land on (public
        #3172), read before it is posted; None when unknown."""
        if frame is None:
            return None
        try:
            gx, gy = Mapping.for_frame(frame).to_global(cmd.args["x"], cmd.args["y"])
            return await asyncio.to_thread(self.front_app.window_at, gx, gy)  # type: ignore[union-attr]
        except Exception:
            return None

    async def _look_planned(self, cmd: Command) -> None:
        """A keyboard line is about to be sent: the planned window stays
        proven only if it is the window in front (public #3172)."""
        if self._planned.window is None or not sends_keys(cmd) or not self._windows_on():
            return
        self._planned.look(await asyncio.to_thread(self.front_app.front_window))  # type: ignore[union-attr]

    def _track_planned(self, cmd: Command, res: ExecResult, left_click: bool, clicked: Window | None) -> None:
        """After a line ran (public #3172): a left click names the new
        planned window; any line that may bring another window forward, or
        a mutating line that failed, drops it."""
        if not self._windows_on():
            return
        if res.error is not None:
            if cmd.verb in MUTATING:
                self._planned.drop()
                self._task_win = None
        elif left_click:
            self._planned.clicked(clicked)
            self._task_win = clicked  # #870
        else:
            platform = resolve_platform(self.cfg.platform)
            self._planned.ran(cmd, platform)
            if not keeps_window(cmd, platform):
                self._task_win = None  # #870: another app may be in front now

    async def _after_focus_click(self, cmd: Command) -> str | None:
        """Public #3172, a line that does not type (`_refocus` checks the
        others): its prompt was answered after a click that brought the
        terminal forward (#2997, excused). That click may have closed the
        target. A short-lived surface recorded at the prompt (the Start-menu
        search, a menu, a popup) that is no longer in front, or a target that
        cannot be brought back to the front, drops the line and the target
        (the next keyboard line is refused too, until a prompt records a new
        one). Otherwise the target is in front again before the line runs, so
        the line never lands on the terminal. No such click: None."""
        target, self._focus_click_target = self._focus_click_target, None
        if target is None or self.front_app is None or sends_keys(cmd) or self._stopping():
            return None
        kind = self._target_kind
        if kind is not None:
            front, now = await asyncio.to_thread(self._read_front)
            if front == target and now == kind:
                return None  # still open (it was not closed by the click)
            result, why = "transient_target_closed", CLICK_TARGET_CLOSED.format(what=TARGET_CLOSED_NAMES[kind])
        elif how := await asyncio.to_thread(bring_to_front, self.front_app, target):
            self._log("refocus", line=cmd.verb, result="ok_after_click", via=how)
            return None
        else:
            result, why = "gone_after_click", CLICK_TARGET_GONE
        self._refocus_target = None
        self._target_kind = None
        self._target_win = None
        self._target_pending = False
        self._bound = None
        # A surface that closed: only SHELL_KEYS reopen one (_refocus_after_closed).
        self._surface_closed = kind is not None
        return self._refuse_keys(cmd, result, why, kind=kind)

    async def _still_in_front(self, cmd: Command) -> str | None:
        """Issue #236: right before a refocused keyboard line is sent, read
        the front app once more. Another app may have come forward during or
        after the activation (a late window from an earlier click): refused,
        TARGET_NOT_IN_FRONT. No refocus for this line: None."""
        target = self._send_to
        if target is None or self.front_app is None:
            return None
        if self._send_to_win is not None:
            # A bound refocus (public #3172): that window, not only its app.
            front_win = await asyncio.to_thread(self.front_app.front_window)  # type: ignore[attr-defined]
            if front_win == self._send_to_win:
                return None
            self._refocus_due = True
            return self._refuse_keys(cmd, "moved_before_send", bound=True)
        front = await asyncio.to_thread(self.front_app.front_pid)
        if front == target:
            return None
        self._refocus_due = True
        return self._refuse_keys(cmd, "moved_before_send")

    async def _front_window_of(self, pid: int | None) -> Window | None:
        """The window in front, when it belongs to `pid` (public #3172: the
        exact window the refocus brings back). None without window readers,
        or when it cannot be read or belongs to another process."""
        if pid is None or not self._windows_on():
            return None
        try:
            win = await asyncio.to_thread(self.front_app.front_window)  # type: ignore[union-attr]
        except Exception:
            return None
        return win if win is not None and win[1] == pid else None

    def _refocus_after_closed(self, cmd: Command) -> str | None:
        """Public #3172: the target closed while the user answered and was
        dropped. On Windows, with window readers, the Start key and win+r
        alone pass (SHELL_KEYS): the shell takes them whatever window is in
        front, and what they open becomes the target (`_after_shell_key`).
        Any other keyboard line is refused, and stops the run."""
        keys = chord_keys(cmd.args.get("keys", ())) if cmd.verb == "press" else None
        if (
            keys in SHELL_KEYS
            and not self.gate.held
            and self._windows_on()
            and resolve_platform(self.cfg.platform) == "windows"
        ):
            self._shell_key_due = True
            self._log("refocus", line=cmd.verb, result="shell_key")
            return None
        return self._refuse_keys(cmd, "surface_closed", SURFACE_CLOSED)

    # ------------------------------------------- public #3519: one ask for a Start-menu launch
    async def _ask_start_launch(self, cmd: Command, verdict: Verdict, frame: Frame) -> bool:
        """Before a `press win` that starts a Start-menu launch (press win,
        type "<name>", press return) in the live Windows CLI: ask once for
        the whole launch, while no Start search is open for the answer's
        click to close (start_launch.py). Before the typed line of a launch
        whose Start search is open already: the same question, and on a yes
        the Start key is pressed again (the click closed the search). False:
        the user said no or did not answer, and nothing is pressed. True: not
        such a launch (nothing asked), or a yes, which binds to that exact
        sequence only."""
        planned = await self._start_launch_planned(cmd, verdict)
        if planned is None:
            return True
        text, reopen = planned
        ask = Verdict("confirm", start_launch.REASON)
        # Only to the interactive terminal: the scrubbed console would print
        # the name as "[typed N chars: text]".
        tty = self._raw_terminal()
        if tty is None:
            return True
        try:
            tty.write(start_launch.NOTE.format(text=text))
            tty.flush()
        except Exception:
            return True  # the name cannot be shown: no ask ahead, the lines ask as before
        ok = False
        try:
            ok = bool(await self._ask_terminal(self.gate.confirm, cmd, ask, shell=True))
        except Exception:
            ok = False
        finally:
            if self._batch:
                self._batch_stop = True
            self._log("confirm_asked", line=cmd.as_written, ok=ok, start_launch=True)
        if not ok or self._stopping():
            return ok
        self._start_launch = start_launch.StartLaunch(text=text, turn=self._turn_no, stage="win" if reopen else "type")
        # The Start key acts on the shell, not on the window in front: it
        # passes as after a closed Start search, and the search it opens is
        # the target of the typed name and the Return, by its handle
        # (_refocus_after_closed, _after_shell_key).
        self._bound = None
        self._off_task = False
        self._unbound_win = None
        self._target_pending = False
        self._surface_closed = True
        self._log("start_launch_yes", chars=len(text), reopen=reopen)
        if reopen:
            await self._reopen_start(frame)
        return True

    async def _reopen_start(self, frame: Frame) -> None:
        """The yes came for a launch whose Start search was open, and the
        answer's click closed it: press the Start key again, as the question
        said, through the gate like any line. The typed line that asked then
        goes to the search it opens. Start did not open (or the line was not
        sent): the yes is void, and the typed line meets the refocus rules
        for a closed surface (refused, the run stops)."""
        win = parse_line("press win")
        now = self.clock.now()
        timing = ActionTiming(self._turn_no, 0, win.raw, now, now, now, now, now)
        self.print(f"cmd {self._turn_no}.0  {win.raw}  (opens Start again for the confirmed launch)")
        await self._dispatch(win, timing, frame)
        launch = self._start_launch
        if launch is None:
            return
        if launch.stage == "type" and self._target_kind == "search" and not self._surface_closed:
            launch.stage = "return"  # the typed line that asked is dispatching now
        else:
            self._void_start_launch(start_launch.VOID_SEARCH_CLOSED)

    async def _start_launch_planned(self, cmd: Command, verdict: Verdict) -> tuple[str, bool] | None:
        """(the name a Start-menu launch at `cmd` will type, whether Start
        must be opened again first) when its Return would be asked at the
        terminal; else None (nothing changes). `cmd` is the `press win` of
        the launch, or its typed line while the Start search is open."""
        start_key = start_launch.is_start_key(cmd)
        if (
            self._start_launch is not None
            or verdict.confirmed
            or not (start_key or start_launch.typed_name(cmd) is not None)
            or self.gate.held
            or self.cfg.app_client
            or self.cfg.dry_run
            or self.cfg.background
            or self.gate.confirm is None
            or not self.gate.live
            or self.front_app is None
            or not self._windows_on()
            or not self._answers_at_terminal()
            or self._raw_terminal() is None
            or resolve_platform(self.cfg.platform) != "windows"
        ):
            return None
        if start_key:
            text = await self._launch_ahead(lambda lines: start_launch.planned(cmd, lines))
            return (text, False) if text is not None else None
        # The typed line: only into a Start search that is open now, and
        # that the keys would go to (no surface closed, no other target).
        if self._surface_closed or self._target_pending or self._bound is not None:
            return None
        if await asyncio.to_thread(self._front_kind) != "search":
            return None
        if self._refocus_due and self._target_kind != "search":
            return None
        text = await self._launch_ahead(lambda lines: start_launch.planned_in_open_search(cmd, lines))
        return (text, True) if text is not None else None

    async def _launch_ahead(self, match: Callable[[list[Command]], str | None]) -> str | None:
        """`match` on the lines queued behind the one dispatching, once it
        decides (a text, or None) or the reply has ended; at most
        START_LAUNCH_WAIT_S, then None (the reply still streams: no ask ahead)."""
        loop_ = asyncio.get_running_loop()
        deadline = loop_.time() + START_LAUNCH_WAIT_S
        while True:
            lines, ended = self._lines_queued()
            found = match(lines)
            if found != start_launch.MORE:
                return found
            if ended or self._stopping() or loop_.time() >= deadline:
                return None
            await asyncio.sleep(START_HOLD_POLL_S)

    def _start_launch_step(self, cmd: Command) -> None:
        """A line is dispatching: the next line of the approved launch moves
        it on; any other line, or a new turn, voids the yes."""
        launch = self._start_launch
        if launch is None:
            return
        if launch.stage == "asking":
            self._start_launch = None  # its Return was decided already: spent
            return
        if launch.turn != self._turn_no:
            self._void_start_launch(start_launch.VOID_TURN)
        elif launch.waits(cmd):
            return  # a short wait between two steps
        elif launch.expects(cmd):
            launch.stage = {"win": "type", "type": "return"}.get(launch.stage, "asking")
        else:
            self._void_start_launch(start_launch.VOID_OTHER_LINE)

    def _void_start_launch(self, why: str) -> None:
        self._start_launch = None
        self._log("start_launch_void", why=why)

    async def _start_launch_covers(self, cmd: Command, v: Verdict) -> bool:
        """The approved launch's Return asks: the yes given before `press win`
        answers it, once, when the sequence ran exactly as asked, the Return
        asks only for the unknown focus, and the Start search the Start key
        opened is still in front. Otherwise the yes is void and the Return
        asks as before."""
        launch = self._start_launch
        if launch is None or launch.stage != "asking":
            return False
        self._start_launch = None  # used once, whatever comes of it
        if not launch.typed_ok:
            self._void_start_launch(start_launch.VOID_TYPE_FAILED)
            return False
        # Only the unknown focus (forced too: a Return that submits a line the
        # gate cannot read asks even with confirmations off, and the question
        # named that line). Every other reason, "always asks" included, asks.
        if v.reason != UNKNOWN_FOCUS or not start_launch.is_return(cmd) or self.gate.held:
            self._void_start_launch(start_launch.VOID_REASON)
            return False
        await self._settle_start_results(launch)  # then the Start search is checked
        front, kind = await asyncio.to_thread(self._read_front)
        win = await self._front_window_of(front)
        if (
            front is None
            or kind != "search"
            or front != self._refocus_target
            or self._target_kind != "search"
            or win is None
            or win != self._target_win
        ):
            self._void_start_launch(start_launch.VOID_SEARCH_CLOSED)
            return False
        self._log("start_launch_covered", line=cmd.as_written)
        self.print(f"  {cmd.raw}: confirmed by the yes for this Start-menu launch")
        return True

    async def _settle_start_results(self, launch: start_launch.StartLaunch) -> None:
        """The yes answers the Return without a prompt, so nothing gives the
        Start search time to list what the name finds: a Return 60 ms after
        the name opened nothing on a Windows Live run. Wait until at least
        START_RESULTS_MIN_S after the typed line and the screen has not
        changed for START_RESULTS_QUIET_S, at most START_RESULTS_MAX_S after
        it. The caller checks the Start search after the wait."""
        loop_ = asyncio.get_running_loop()
        start = loop_.time() - max(0.0, time.monotonic() - launch.typed_at)
        changes, quiet_since = getattr(self.ring, "changes", 0), loop_.time()
        while not self._stopping():
            now = loop_.time()
            seen = getattr(self.ring, "changes", 0)
            if seen != changes:
                changes, quiet_since = seen, now
            if now - start >= START_RESULTS_MAX_S:
                break
            if now - start >= START_RESULTS_MIN_S and now - quiet_since >= START_RESULTS_QUIET_S:
                break
            await asyncio.sleep(START_HOLD_POLL_S)
        self._log("start_results_wait", ms=round((loop_.time() - start) * 1000))

    async def _after_shell_key(self, cmd: Command) -> None:
        """A SHELL_KEYS line ran after a closed target: the surface that key
        opens is the target, by its handle, once it reads the same twice (at
        most SHELL_KEY_WAIT_S): the Start search for the Start key, the Run
        box for win+r. Any other window in front (the key did not open it,
        or it closed already) is never taken: the next keyboard line stays
        refused (`surface_closed`), as main stops there."""
        self._shell_key_due = False
        run_box = chord_keys(cmd.args.get("keys", ())) == {"cmd", "r"}
        win = await asyncio.to_thread(self._front_after_shell_key, run_box)
        if win is None:
            self._log("refocus", line=cmd.verb, result="shell_key_no_target")
            return
        self._refocus_target, self._target_win = win[1], win
        self._target_kind = await asyncio.to_thread(self._front_kind)
        self._target_pending = False
        self._surface_closed = False
        self._log("refocus", line=cmd.verb, result="shell_key_target", kind=self._target_kind)

    def _front_after_shell_key(self, run_box: bool) -> Window | None:
        """The window in front once it reads the same twice and is the
        surface the key opens (`run_box`: the Run box, else the Start
        search); None if no such window came in SHELL_KEY_WAIT_S."""
        assert self.front_app is not None
        deadline = time.monotonic() + SHELL_KEY_WAIT_S
        last = None
        while True:
            try:
                win = self.front_app.front_window()  # type: ignore[attr-defined]
            except Exception:
                win = None
            if win is not None and win[1] != self._answered_in and self._shell_surface_front(run_box):
                if win == last:
                    return win
                last = win
            else:
                last = None
            if time.monotonic() >= deadline:
                return None
            time.sleep(START_HOLD_POLL_S)

    def _shell_surface_front(self, run_box: bool) -> bool:
        """The Run box (`run_box`) or the Start search is in front now. A
        reader without `run_box_front`, or one that fails, says no."""
        if not run_box:
            return self._front_kind() == "search"
        reader = getattr(self.front_app, "run_box_front", None)
        try:
            return bool(reader()) if callable(reader) else False
        except Exception:
            return False

    def _launcher_front(self) -> bool:
        """The Start search or the Run box is in front: a Return there closes
        it and may open an app (public #3172)."""
        return self._shell_surface_front(run_box=False) or self._shell_surface_front(run_box=True)

    async def _read_launch_terminal(self) -> None:
        """Public #3172: once, at the first line of a live CLI run answered at
        a terminal, the app in front, kept as the terminal only when it is a
        known terminal program. Before the first prompt nothing else says
        which window the prompts will be answered in."""
        if self._launch_read or self.front_app is None or not self._windows_on() or not self._answers_at_terminal():
            return
        self._launch_read = True
        try:
            pid = await asyncio.to_thread(self.front_app.front_pid)
            bundle = await asyncio.to_thread(self.front_app.bundle_id, pid) if pid is not None else None
        except Exception:
            return
        if pid is not None and (pid == os.getpid() or (bundle or "").lower() in LAUNCH_TERMINALS):
            self._launch_terminal = pid
            self._log("refocus", line="", result="launch_terminal")

    def _terminal_pids(self) -> set[int]:
        """Public #3172: the processes of the terminal the prompts are
        answered in: the app the last prompt was answered in (at an
        interactive terminal) and the terminal read at the first line."""
        pids = set()
        if self._answers_at_terminal():
            if self._answered_in is not None:
                pids.add(self._answered_in)
            if self._launch_terminal is not None:
                pids.add(self._launch_terminal)
        return pids

    async def _click_on_terminal(self, cmd: Command, frame: Frame | None) -> str | None:
        """Public #3172: a click or double click about to be posted on the
        terminal the prompts are answered in (it covers the window the
        planner saw at that point). Never posted. The window the last prompt
        recorded, when it is another app's, still open and not a closed
        short-lived surface, is brought back to the front (read back in
        front): CLICK_ON_TERMINAL_BACK, and the run goes on. Otherwise
        CLICK_ON_TERMINAL, and the run stops. Not such a click: None."""
        if (
            cmd.verb not in ("click", "double")
            or "x" not in cmd.args
            or self.front_app is None
            or not self._windows_on()
            or self._stopping()
        ):
            return None
        terminals = self._terminal_pids()
        if not terminals:
            return None
        under = await self._window_under(cmd, frame)
        if under is None or under[1] not in terminals:
            return None
        win = self._target_win
        how = None
        if win is not None and win[1] not in terminals and self._target_kind is None and not self._target_pending:
            if await asyncio.to_thread(self.front_app.window_alive, *win):  # type: ignore[attr-defined]
                how = await asyncio.to_thread(bring_window_to_front, self.front_app, win)
        if how:
            self._refocus_due = True  # the next keyboard line is checked against it again
            return self._refuse_keys(cmd, "click_on_terminal", CLICK_ON_TERMINAL_BACK, brought_back=True, via=how)
        return self._refuse_keys(cmd, "click_on_terminal", CLICK_ON_TERMINAL, brought_back=False)

    async def _keys_into_terminal(self, cmd: Command) -> str | None:
        """Public #3172: a keyboard line with no refocus of its own (`_send_to`
        unset) while the terminal the prompts are answered in is in front:
        refused, nothing is typed into it. Keys that act on the shell or
        switch apps (TERMINAL_PASS_KEYS) and holding a modifier type nothing
        there and pass."""
        if not sends_keys(cmd) or self._send_to is not None or self.front_app is None or not self._windows_on():
            return None
        if self._shell_key_due:
            return None  # the Start key after a closed surface (_refocus_after_closed)
        if cmd.verb == "press":
            passing = TERMINAL_PASS_KEYS.get(resolve_platform(self.cfg.platform), ())
            if chord_keys(cmd.args.get("keys", ())) in passing:
                return None
        if cmd.verb == "hold" and _unside(str(cmd.args.get("key", ""))) in HELD_MODIFIERS:
            return None
        terminals = self._terminal_pids()
        if not terminals:
            return None
        front = await asyncio.to_thread(self.front_app.front_pid)
        if front is None or front not in terminals:
            return None
        return self._refuse_keys(cmd, "keys_into_terminal", KEYS_INTO_TERMINAL)

    def _refuse_keys(self, cmd: Command, result: str | None, why: str = TARGET_NOT_IN_FRONT, **fields) -> str:
        self._last_refusal = result
        if result is not None:
            self._log("refocus", line=cmd.verb, result=result, **fields)
        self.print(f"  REFUSED {cmd.verb} line: {why}")
        return why

    async def _retarget(self, cmd: Command) -> None:
        """Issue #236: an approved line that may bring another app forward (a
        click, `open`) ran after a prompt and before any keyboard line. Wait
        briefly for the front app to change from the one the user answered
        in, and record it as the target, so a keyboard line after the user
        goes back to the terminal is sent to that app, not to the app
        recorded at the prompt. Still the terminal when the wait ends: the
        target is pending (the app the click brings may come later; see
        `_refocus`). Not readable: no target (the keyboard line is refused). The app the
        user answered in unknown: nothing to compare with, so no retarget
        (the keyboard line is refused in `_refocus`)."""
        if not self._refocus_due or self.front_app is None or sends_keys(cmd) or not moves_focus(cmd):
            return
        # The line after this one is for what it brings, not for the window
        # the prompt bound (public #3172): the record below decides.
        self._bound = None
        self._off_task = False
        self._unbound_win = None
        if self._answered_in is None:
            return
        front = await asyncio.to_thread(self._front_after_line)
        if front is None or front != self._answered_in:
            self._refocus_target = front
            self._target_kind = await asyncio.to_thread(self._front_kind) if front is not None else None
            self._target_pending = False
            self._target_win = await self._front_window_of(front)
            self._surface_closed = False  # a click chose the next target
            self._log("refocus", line=cmd.verb, result="retarget" if front is not None else "no_target")
        else:
            # A second click that leaves the terminal in front re-arms pending
            # from this click (log only).
            result = "pending_rearmed" if self._target_pending else "pending"
            self._target_pending = True
            self._surface_closed = False  # a click: the pending rules decide
            self._log("refocus", line=cmd.verb, result=result)

    def _front_after_line(self) -> int | None:
        assert self.front_app is not None
        front = None
        for i in range(max(1, round(RETARGET_WAIT_S / RETARGET_POLL_S))):
            if i:
                time.sleep(RETARGET_POLL_S)
            front = self.front_app.front_pid()
            if front is not None and front != self._answered_in:
                return front
        return front

    # ------------------------------------------- public #3172: the screen moved
    async def _before_moving_line(self, cmd: Command, frame: Frame, left_click: bool) -> tuple[str, Window] | None:
        """Right before a live CLI line is posted: may it move the screen
        under the lines planned after it (SCREEN_MOVED_WHY)? ("shell", the
        window in front) for a left click on the taskbar or the desktop;
        ("launcher", that window) for a Return sent while the Start search or
        the Run box is in front. None otherwise, and in a dry run, with the
        app client, or when the window in front cannot be read."""
        if self.cfg.dry_run or not self._windows_on() or self._releasing:
            return None
        front_app = self.front_app
        kind = None
        if left_click:
            reader = getattr(front_app, "shell_at", None)
            if callable(reader):
                try:
                    gx, gy = Mapping.for_frame(frame).to_global(cmd.args["x"], cmd.args["y"])
                    kind = "shell" if await asyncio.to_thread(reader, gx, gy) else None
                except Exception:
                    kind = None
        elif self._enters_return(cmd) and await asyncio.to_thread(self._launcher_front):
            kind = "launcher"
        if kind is None:
            return None
        win = await asyncio.to_thread(front_app.front_window)  # type: ignore[union-attr]
        return (kind, win) if win is not None else None

    @staticmethod
    def _enters_return(cmd: Command) -> bool:
        """A press of Return (any chord with it) or a type line with a line break."""
        if cmd.verb == "press":
            return "return" in cmd.args.get("keys", ())
        return cmd.verb == "type" and "\n" in cmd.args.get("text", "")

    async def _after_moving_line(self, cmd: Command, moving: tuple[str, Window]) -> None:
        """The line `_before_moving_line` named ran: the lines planned after it
        in this turn are skipped (`_skip_old_screen`). Wait here until the
        window in front reads the same SCREEN_SETTLE_READS times in a row (a
        restore, a thumbnail, the opened app; for a Return into the Start
        search, a window that is not that search), then for a frame captured
        after that, so the next turn is planned on the screen as it is now."""
        kind, before = moving
        t0 = time.monotonic()
        self._screen_moved = {"kind": kind, "line": cmd.as_written, "told": False}
        exclude = {before} if kind == "launcher" else set()
        settled, reads = await asyncio.to_thread(self._settle_front, exclude)
        self._screen_moved["front"] = await asyncio.to_thread(self._front_title_now) if settled else None
        settled_t = self.clock.now()
        fresh = None
        if not self._stopping():
            try:
                fresh = await self.ring.wait_for(lambda f: f.t >= settled_t, timeout=SCREEN_FRAME_WAIT_S)
            except Exception:
                fresh = None
        self._log(
            "screen_moved",
            line=cmd.verb,
            kind=kind,
            settled=settled,
            reads=reads,
            fresh_frame=fresh.seq if fresh is not None else None,
            ms=round((time.monotonic() - t0) * 1000),
        )

    def _front_window_titled(self) -> tuple[Window, str] | None:
        """The window in front and its title, read now; None when either
        cannot be read or the title is empty (macOS without Screen Recording
        names no window)."""
        try:
            win = self.front_app.front_window()  # type: ignore[union-attr]
            title = self.front_app.window_title(*win) if win is not None else None  # type: ignore[union-attr]
        except Exception:
            return None
        return (win, title.strip()) if win is not None and isinstance(title, str) and title.strip() else None

    def _front_title_now(self) -> str | None:
        """The title of the window in front, read now (_front_window_titled)."""
        front = self._front_window_titled()
        return front[1] if front is not None else None

    def _settle_front(self, exclude: set[Window]) -> tuple[bool, int]:
        """Read the window in front every SCREEN_SETTLE_EVERY_S until one that
        is not in `exclude` reads the same SCREEN_SETTLE_READS times in a row,
        for at most SCREEN_SETTLE_AT_MOST_S. (settled, reads)."""
        assert self.front_app is not None
        deadline = time.monotonic() + SCREEN_SETTLE_AT_MOST_S
        last, same, reads = None, 0, 0
        while True:
            try:
                win = self.front_app.front_window()  # type: ignore[attr-defined]
            except Exception:
                win = None
            reads += 1
            if win is None or win in exclude:
                last, same = None, 0
            else:
                same = same + 1 if win == last else 1
                last = win
                if same >= SCREEN_SETTLE_READS:
                    return True, reads
            if time.monotonic() >= deadline:
                return False, reads
            time.sleep(SCREEN_SETTLE_EVERY_S)

    def _planned_on_old_screen(self, cmd: Command) -> bool:
        """A line after a line that moved the screen this turn that acts on
        what the planner saw (input, a drawing, a point, `done`). A release
        that lets go still runs, as after any refusal."""
        if self._releasing or self._lets_go(cmd) or cmd.verb == NAMED_VERB or id(cmd) in self._named_lines:
            return False  # a named press is found on the screen as it is when it runs
        return cmd.verb in MUTATING or cmd.verb in draw.ALL_DRAW_VERBS or cmd.verb in ("move", "point", "done")

    async def _dispatch_named(self, cmd: Command, timing: ActionTiming, frame: Frame) -> None:
        """`press "Name"` (named_press.py): wait, bounded, for the control
        to be on screen and the screen to settle after the lines before it,
        then send it as `press #N` on the newest table through `_dispatch`,
        so the safety gate, the mode checks and the client's re-read of the
        element apply exactly as to a `press #N` the planner wrote. Not found,
        two of them, disabled, behind a dialog that opened since, or a stop:
        nothing is sent, the planner is told what the screen has, and the
        rest of the reply is skipped; the run goes on with the next turn."""
        if self._stopping() or self.refuses(cmd):
            # Stopped, Guide, or after a refused line: refused or skipped as
            # any line is; nothing is resolved or sent.
            await self._dispatch(cmd, timing, frame)
            return
        t0 = time.monotonic()
        self._named_waiting = True
        try:
            res, resolved, at = await self._resolve_named(cmd)
        finally:
            self._named_waiting = False
        waited = time.monotonic() - t0
        icon = False
        if resolved is None and res.kind == "missing" and not self._stopping():
            resolved, at = self._finder_icon_press(cmd)
            if resolved is not None:
                icon = True
                res = named_press.Resolution(n=resolved.args.get("el"), kind="finder_icon")
        timing.extra["named"] = {"kind": res.kind, "waited_ms": round(waited * 1000)}
        self._log("named_press", kind=res.kind, waited_ms=round(waited * 1000), role=cmd.args.get("role"))
        if resolved is None or at is None:
            if self._stopping():
                self._not_run(cmd)
                timing.dispatched_t = self.clock.now()
                timing.extra.update(verdict="deny", skipped=True)
                self.confirmed.append(f"{cmd.as_written} (skipped: interrupted)")
                self._finish_timing(timing)
                return
            await self._named_refused(cmd, timing, frame, res, waited)
            return
        resolved.comment = cmd.comment  # Keep the planner's intent in the risk question, off the wire.
        self.print(f"  {cmd.as_written} -> {resolved.raw} ({element_text(resolved)})")
        self._named_lines.add(id(resolved))
        # The gate reads the screen the element was found on: the names around
        # it (charges, dialogs, password fields) are those of the newest table.
        turn_table = self.table
        self.table = at
        try:
            plan = self._plan(resolved)
        finally:
            self.table = turn_table
        context = f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}"
        self._assess_context[id(resolved)] = context
        frame_now = self.ring.newest() or frame
        assessment = asyncio.ensure_future(self.gate.assess(resolved, frame_now, context, **plan))
        await self._dispatch(resolved, timing, frame_now, assessment, plan)
        ran = (
            self.timings
            and self.timings[-1] is timing
            and timing.extra.get("verdict") != "deny"
            and not timing.extra.get("error")
            and not timing.extra.get("skipped")
        )
        if icon and ran:
            self.feedback.append(
                f"{cmd.as_written} selected the icon {cmd.args['name']!r} in Finder and did not open it: "
                "its icon does not say whether it is a folder, an app or a file. To rename it, press return."
            )

    def _finder_icon_press(self, cmd: Command):
        """(the `press #N` on the one Finder icon of that name, its table)
        for a named press that found no control, else (None, None). Finder in
        front, no role named, a fresh table for the newest frame
        (named_press.finder_icon). It selects the icon, never opens it."""
        none = (None, None)
        if cmd.args.get("role") is not None or self.elements is None:
            return none
        if named_press.FINDER_BUNDLE not in (self.last_front_bundle(), getattr(self, "_plan_app", None)):
            return none
        frame = self.ring.newest()
        table = self.elements.for_frame(frame.width, frame.height) if frame is not None else None
        if table is None or table.frame_seq < frame.seq:
            return none
        n = named_press.finder_icon(table, cmd.args["name"])
        if n is None:
            return none
        line = parse_line(f"press #{n}", width=table.width, height=table.height, index=cmd.index, elements=table)
        if not isinstance(line, Command):
            return none
        line.source = cmd.as_written
        return line, table

    async def _resolve_named(self, cmd: Command):
        """(Resolution, the `press #N` Command or None, the table it is in).

        Waits at most named_press.NAMED_WAIT_S. A table counts only when it
        was read for the newest frame, and, once a line of this reply ran,
        for a frame captured after it. A control found there is pressed once
        it is settled: on the very table the planner was shown (nothing ran
        before it), or on a table that stayed the same for NAMED_QUIET_S or
        was reported unchanged for a later frame. A control found for
        NAMED_SEEN_S, or at the deadline, on a table that keeps changing is
        pressed too (the client re-reads it and refuses a changed one). A
        results page row found by its first words needs RESULTS_QUIET_S
        without a change, since a second one may still load, and is never
        pressed at the deadline without it; on the list the planner saw,
        after a line that has not changed it yet, only NAMED_SEEN_S counts
        (the old page may still be up). Two controls of that name, or a
        password field, on the planner's own table refuse at once: nothing
        can change that without a line; elsewhere after NAMED_SEEN_S."""
        name, role = cmd.args["name"], cmd.args.get("role")
        if self.elements is None:
            return (
                named_press.Resolution(
                    reason="not supported here: this session reads no element tables; use #N or coordinates",
                    kind="no_table",
                ),
                None,
                None,
            )
        planned = self.table
        planned_layers = (
            frozenset(el["layer"] for el in planned.elements.values() if el.get("layer"))
            if planned is not None
            else frozenset()
        )
        since = self._last_dispatch_t
        acted = since is not None and self._turn_request_t is not None and since >= self._turn_request_t
        res = named_press.Resolution(reason="no element table for the screen now", kind="no_table")
        found_at: dict[tuple[str, int], tuple[float, int]] = {}  # (table id, n) -> (first seen, frame_seq then)
        held: tuple[str, float] | None = None  # (the control found, since when) across tables
        overflow_cache: dict[str, ElementTable | None] = {}  # table id -> cached beyond-150 lookup result
        loop = asyncio.get_running_loop()
        start = loop.time()
        end = start + named_press.NAMED_WAIT_S
        while True:
            if self._stopping():
                return named_press.Resolution(reason="stopped", kind="stopped"), None, None
            now = loop.time()
            frame = self.ring.newest()
            table = self.elements.for_frame(frame.width, frame.height) if frame is not None else None
            fresh = (
                table is not None
                and frame is not None
                and table.frame_seq >= frame.seq
                and (not acted or shows_after(frame, since, self._last_dispatch_client_t))
            )
            if fresh:
                same = planned is not None and table.table == planned.table
                res = named_press.resolve(table, name, role, None if same else planned_layers)
                target_table = table
                if not res.found and res.kind == "missing" and (table.truncated or self.supports_ocr_named()):
                    if table.table not in overflow_cache:
                        overflow = await self.find_named_controls(name, frame)
                        # Re-check after awaiting ax.query: if a newer table or
                        # frame arrived in flight, drop this stale lookup and
                        # re-evaluate on the next iteration.
                        frame_now = self.ring.newest()
                        table_now = (
                            self.elements.for_frame(frame_now.width, frame_now.height)
                            if frame_now is not None
                            else None
                        )
                        if (
                            table_now is None
                            or frame_now is None
                            or table_now.table != table.table
                            or table_now.frame_seq < frame_now.seq
                        ):
                            continue
                        overflow_cache[table.table] = overflow
                        now = loop.time()
                    else:
                        overflow = overflow_cache[table.table]
                    if overflow is not None and overflow.elements:
                        overflow_check = ElementTable(
                            table=overflow.table,
                            frame_seq=overflow.frame_seq,
                            width=overflow.width,
                            height=overflow.height,
                            elements=overflow.elements,
                            truncated=overflow.truncated,
                            t=overflow.t,
                            offscreen=table.offscreen,
                            app=overflow.app or table.app,
                        )
                        overflow_res = named_press.resolve(overflow_check, name, role, None if same else planned_layers)
                        # Enforce the main table's open layers: if a dialog,
                        # sheet, popover or menu opened in `table` since the
                        # planner saw it, never press an overflow control behind it.
                        layers_now = {el["layer"] for el in table.elements.values() if el.get("layer")}
                        new_layers = layers_now - planned_layers if not same else set()
                        if overflow_res.found and new_layers and not overflow.elements[overflow_res.n].get("layer"):
                            dialog = next(
                                (
                                    el.get("dialog")
                                    for el in table.elements.values()
                                    if el.get("layer") and el.get("dialog")
                                ),
                                "",
                            )
                            shown = f": {dialog[:120]}" if dialog else ""
                            what = f'{role} "{name}"' if role else f'"{name}"'
                            res = named_press.Resolution(
                                reason=f"a {sorted(new_layers)[0]} opened over {what}{shown}",
                                kind="behind_layer",
                            )
                        elif overflow_res.found:
                            res = overflow_res
                            target_table = overflow
                        elif overflow_res.kind in ("ambiguous", "disabled", "secure", "behind_layer") or (
                            overflow_res.candidates and not res.candidates
                        ):
                            res = overflow_res
                if res.found:
                    key = (target_table.table, res.n)
                    first, seq0 = found_at.setdefault(key, (now, table.frame_seq))
                    what = element_describe(target_table.elements[res.n])
                    if held is None or held[0] != what:
                        held = (what, now)
                    settled = (same and not acted) or now - held[1] >= named_press.NAMED_SEEN_S
                    if res.by_start:
                        settled = settled or (not same and now - first >= named_press.RESULTS_QUIET_S)
                    else:
                        settled = (
                            settled or table.frame_seq > seq0 or now - first >= named_press.NAMED_QUIET_S or now >= end
                        )
                    if settled:
                        line = parse_line(
                            f"press #{res.n}",
                            width=target_table.width,
                            height=target_table.height,
                            index=cmd.index,
                            elements=target_table,
                        )
                        if isinstance(line, Command):
                            line.source = cmd.as_written
                            # Preserve full-screen + offscreen context for SafetyGate:
                            # when the match came from an overflow table, keep all
                            # elements and offscreen markers of the full `table` plus
                            # the overflow matches so surrounding checkout/send/delete/
                            # password/dialog cues are never stripped.
                            gate_table = (
                                table
                                if target_table is table
                                else ElementTable(
                                    table=table.table,
                                    frame_seq=table.frame_seq,
                                    width=table.width,
                                    height=table.height,
                                    elements=dict(table.elements),
                                    truncated=table.truncated,
                                    t=table.t,
                                    offscreen=[*table.offscreen, *target_table.elements.values()],
                                    app=table.app or target_table.app,
                                    read_t=table.read_t,
                                    confirmed_t=table.confirmed_t,
                                    menu_bar=list(table.menu_bar),
                                )
                            )
                            return res, line, gate_table
                        res = named_press.Resolution(reason=line.reason if line else "not pressable", kind="missing")
                    elif now >= end:
                        res = named_press.Resolution(
                            reason=f'the results were still loading around "{name}"',
                            kind="loading",
                            candidates=[f"#{res.n} {what}"],
                        )
                else:
                    held = None
                    if same and not acted and res.kind in ("ambiguous", "secure", "hidden"):
                        return res, None, None
                    if (
                        same
                        and not acted
                        and res.kind == "missing"
                        and (cut_short_app_list(table) or settings_pane_unlisted(table, name) is not None)
                    ):
                        # An app's list cut short (Calendar's Year view: day
                        # cells, no toolbar) stays cut on this screen, and a
                        # Settings pane below the sidebar's visible part gets
                        # no row: waiting 6 s lists nothing more. A browser
                        # page may still load the control, so it waits.
                        return res, None, None
                    if res.kind in named_press.SEEN_KINDS and now - start >= named_press.NAMED_SEEN_S:
                        return res, None, None
            elif frame is not None and table is None and self.elements.received == 0:
                res = named_press.Resolution(
                    reason="not supported here: the client sends no element tables; use #N or coordinates",
                    kind="no_table",
                )
                return res, None, None
            if now >= end:
                return res, None, None
            await asyncio.sleep(min(0.05, max(0.0, end - now)))

    async def _named_refused(
        self, cmd: Command, timing: ActionTiming, frame: Frame, res: named_press.Resolution, waited: float
    ) -> None:
        """A named press that found no one control: nothing was sent. The
        planner gets the reason and the candidates, the rest of the reply is
        skipped (its lines were written on that press having run), and the
        run goes on: never a guess, never a stop for a name."""
        self._not_run(cmd)
        timing.dispatched_t = self.clock.now()
        timing.extra.update(verdict="deny", named_refused=res.kind)
        first = not self._refused_turn
        self._refused_turn = True
        self.confirmed.append(f"{cmd.as_written} (not run: {res.reason})")
        self.feedback.append(named_press.refusal(cmd.as_written, res, waited))
        if res.kind == "missing" and self.elements is not None and (frame_now := self.ring.newest()) is not None:
            pane = settings_pane_unlisted(self.elements.for_frame(frame_now.width, frame_now.height), cmd.args["name"])
            if pane is not None and pane not in self.feedback:
                self.feedback.append(pane)
        self.print(f"  NOT RUN {cmd.as_written}: {res.reason}")
        self._log("named_refused", kind=res.kind, waited_ms=round(waited * 1000), candidates=len(res.candidates))
        self._finish_timing(timing)
        if first:
            await self._release_held_keys(timing, frame)

    def _skip_old_screen(self, cmd: Command, timing: ActionTiming, assessment: asyncio.Task | None) -> None:
        """Skip a line planned on the screen before a line that moved it
        (public #3172). Nothing is posted; the planner is told once."""
        moved = self._screen_moved
        assert moved is not None
        self._not_run(cmd)
        if assessment is not None:
            assessment.cancel()
        if cmd.verb in draw.ALL_DRAW_VERBS:
            self.draw_budget.release(cmd)
        timing.dispatched_t = self.clock.now()
        timing.extra["verdict"] = "deny"
        timing.extra["screen_moved_skipped"] = True
        self.confirmed.append(f"{cmd.as_written} (skipped: planned on the screen before the line that moved it)")
        if not moved["told"]:
            moved["told"] = True
            note = SCREEN_MOVED_FEEDBACK.format(line=moved["line"], why=SCREEN_MOVED_WHY[moved["kind"]])
            if title := moved.get("front"):
                title = " ".join(title.split())
                if len(title) > SCREEN_MOVED_TITLE_MAX:
                    title = title[: SCREEN_MOVED_TITLE_MAX - 1] + "…"
                note += SCREEN_MOVED_FRONT.format(title='"' + title.replace('"', "'") + '"')
            self.feedback.append(note)
        self.print(f"  SKIPPED {cmd.raw}: planned on the screen before {moved['line']} moved it")
        self._log("screen_moved_skipped", line=cmd.verb, kind=moved["kind"])
        self._finish_timing(timing)

    async def _dispatch(
        self,
        cmd: Command,
        timing: ActionTiming,
        frame: Frame,
        assessment: asyncio.Task | None = None,
        plan: dict | None = None,
    ) -> None:
        """Gate and run one line. `plan` is the `_plan(cmd)` the caller made
        for `assessment`; a fast line checked again gets the same keywords."""
        if self._stopping():
            self._not_run(cmd)
            self.confirmed.append(f"{cmd.as_written} (skipped: interrupted)")
            if assessment is not None:
                assessment.cancel()
            return
        if self._screen_moved is not None and self._planned_on_old_screen(cmd):
            self._skip_old_screen(cmd, timing, assessment)
            return
        self._focus_click_target = None  # only this line's own prompt counts
        await self._read_launch_terminal()  # public #3172: once, before any prompt
        self._last_refusal = None  # only this line's own refocus refusal counts
        self._shell_key_due = False
        self._start_launch_step(cmd)
        self._turn_verbs.add(cmd.verb)
        self._turn_lines.append(cmd.as_written)
        if cmd.verb == "wait" and isinstance(ms := cmd.args.get("ms"), (int, float)):
            self._turn_wait_ms += ms
        await self._probe_back_window(cmd, frame)
        if self.refuses(cmd):
            first_refusal = not self._refused_turn and not self.cfg.guide
            self._refuse(cmd, timing, assessment)
            if first_refusal:
                await self._release_held_keys(timing, frame)
            return
        if "draw_checked" not in timing.extra and self.refuses_draw(cmd, timing, assessment):
            return
        # Check at dispatch time. An earlier line in this batch may have
        # just added this task. A missing ID would leave the old task active.
        if cmd.verb == "task" and "id" in cmd.args and self.tasks.get(cmd.args["id"]) is None:
            if assessment is not None:
                assessment.cancel()
            error = f"unknown task #{cmd.args['id']}"
            await self.gate.finalize(cmd, Verdict("deny", error))
            timing.dispatched_t = self.clock.now()
            timing.extra.update(verdict="deny", error=error)
            self.confirmed.append(f"{cmd.as_written} (error: {error})")
            self._finish_timing(timing)
            if self.stops_on_refused_line:
                self.killswitch.trigger(error)
            return
        if "stroke_checked" not in timing.extra and self.skips_past_stroke_limit(cmd, timing, assessment):
            return
        if self._skips_inserted(cmd):
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            # Close the client's pending check without asking or posting the text.
            await self.gate.finalize(cmd, Verdict("deny", "multiline text already typed"))
            timing.dispatched_t = self.clock.now()
            timing.extra.update(verdict="deny", repeat_skipped=True, insert_skipped=True)
            self._turn_not_run.add(self._line_key(cmd))
            self.confirmed.append(
                "type [redacted] (skipped: the last turn already typed this same multiline text,"
                " and nothing ran since; it was not typed again)"
            )
            self.print(f"  SKIPPED {cmd.verb} [redacted]: multiline text already typed")
            self._log("insert_skipped", turn=self._turn_no)
            self._finish_timing(timing)
            return
        if not self._releasing and (cmd.verb in MUTATING or cmd.verb in draw.ALL_DRAW_VERBS) and self._repeats(cmd):
            self._not_run(cmd)
            if cmd.verb in draw.ALL_DRAW_VERBS:
                self.draw_budget.release(cmd)
            if assessment is not None:
                assessment.cancel()
            # Close the client's pending check without asking or posting the action.
            await self.gate.finalize(cmd, Verdict("deny", "repeated action"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._repeat_blocked.append("type [redacted]" if cmd.verb in ("type", "el_type") else cmd.as_written)
            self._repeat_tail = self._action_entry(cmd)
            self._turn_not_run.add(self._line_key(cmd))
            # The lines after a skipped launch were planned for the app search
            # it would have opened: typed into the window in front instead,
            # a new app name lands in the last app (public #2997). The rest of
            # the turn is refused, as after any refused line.
            launch = cmd.verb == "press" and self._opens_app_search(cmd)
            first = launch and not self._refused_turn
            if launch:
                self._refused_turn = True
            self._note_element(
                cmd,
                "skipped: the same action already ran in the last two turns"
                + ("; the rest of the reply was skipped" if launch else ""),
            )
            self.print(f"  SKIPPED {cmd.raw}: repeated")
            self._log("repeat_skipped", line=cmd.raw)
            self._finish_timing(timing)
            if first:
                await self._release_held_keys(timing, frame)
            return
        if (
            not self._releasing
            and cmd.verb in MUTATING
            and not self.cfg.guide
            and not self.cfg.dry_run
            and self._recover.blocks(cmd.verb, self._line_key(cmd))
        ):
            # recover.py: this line ran in the last turns and nothing changed.
            # It does not run again; the planner is told at the end of the turn.
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "repeated action"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            # A skip like the repeat guard's: the session's dispatcher goes on
            # (and still stops when the app refused this same line last time).
            timing.extra["repeat_skipped"] = True
            timing.extra["recover_skipped"] = True
            self._turn_recover_skips += 1
            # As for a repeat: the lines after a skipped launch were planned
            # for the app search it would have opened.
            launch = cmd.verb == "press" and self._opens_app_search(cmd)
            first = launch and not self._refused_turn
            if launch:
                self._refused_turn = True
            self._note_element(
                cmd,
                "skipped: it changed nothing in the last turns"
                + ("; the rest of the reply was skipped" if launch else ""),
            )
            self.print(f"  SKIPPED {cmd.raw}: changed nothing in the last turns")
            self._log("recover_skipped", line=cmd.raw, turn=self._turn_no)
            self._finish_timing(timing)
            if first:
                await self._release_held_keys(timing, frame)
            return
        if cmd.verb == "open" and (opened_ago := self._opened_again(cmd)) is not None:
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "repeated action"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._note_element(cmd, f"skipped: this address already opened {opened_ago:.0f} s ago in this task")
            self._open_again_skips += 1
            self.feedback.append(
                f"{cmd.as_written} already ran {opened_ago:.0f} s ago, so it was not opened again: each open "
                "makes a new tab. The page is open (in Background mode it may be behind the window in front) and "
                "may still be loading. If opening it was the task, write done; otherwise go on with the next step."
            )
            self.print(f"  SKIPPED {cmd.raw}: already opened {opened_ago:.0f} s ago")
            self._log("open_again_skipped", seconds=round(opened_ago, 1))
            self._finish_timing(timing)
            return
        if cmd.verb == "open" and (front := self._already_in_front(cmd)) is not None:
            # Opening the app in front again re-activates it: the turn is cut
            # as "the screen changed unexpectedly" and the lines after it miss
            # (stale_target), and the model, reading the client state from
            # when the task began, kept opening it or asked the user to bring
            # it forward. The lines after it were
            # planned for this app in front, so they run.
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "repeated action"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._note_element(cmd, f'skipped: "{front}" is already in front')
            self._open_again_skips += 1
            self._front_open_skips += 1
            self.feedback.append(ALREADY_IN_FRONT.format(line=cmd.as_written, app=front))
            if callable(kept := getattr(self.executor, "kept_front", None)):
                kept(front)  # key lines now expect the app in front (SessionBrain._key_app_kept)
            self.print(f"  SKIPPED {cmd.raw}: {front} is already in front")
            self._log("front_open_skipped", app=front)
            self._finish_timing(timing)
            return
        if not self._releasing and (shown := self._already_shown(cmd)) is not None:
            # The key's sheet or item is already on screen: Cmd+S again with
            # the Save sheet open does nothing, and a planner that kept
            # pressing it never filled the sheet in; Finder's new folder key
            # again made one more untitled folder each turn. After the folder
            # key the rest of the reply (its name, Return) was planned for a
            # new folder's name field and would land on the selection: it is
            # refused too. After Cmd+S it was planned for the Save sheet,
            # which is open, so it runs.
            if "n" in cmd.args.get("keys", ()):
                self._refused_turn = True
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "repeated action"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._note_element(cmd, "skipped: what it opens or makes is already on screen")
            if shown not in self.feedback:
                self.feedback.append(shown)
            self.print(f"  SKIPPED {cmd.raw}: already on screen")
            self._log("shown_key_skipped", line=cmd.raw)
            self._finish_timing(timing)
            return
        if not self._releasing and (why := self._mail_body_click(cmd) or self._result_row_click(cmd)) is not None:
            # Refused before the gate: the lines after it were planned for
            # what this line would have done, so they are refused too.
            self._refused_turn = True
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "refused before the gate"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._note_element(cmd, "skipped: " + why.split(": ", 1)[-1][:80])
            if why not in self.feedback:
                self.feedback.append(why)
            self.print(f"  SKIPPED {cmd.raw}: {why[:80]}")
            self._log("refused_before_gate", line=cmd.as_written, why=why[:120])
            self._finish_timing(timing)
            return
        if not self._releasing and (why := self._ad_player_press(cmd)) is not None:
            # Refused before the gate; only this line: a wait or a Skip press
            # after it is what the note asks for.
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "refused before the gate"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._note_element(cmd, "skipped: an ad is playing; play or pause only holds it")
            if why not in self.feedback:
                self.feedback.append(why)
            self.print(f"  SKIPPED {cmd.raw}: {why[:80]}")
            self._log("refused_before_gate", line=cmd.as_written, why=why[:120])
            self._finish_timing(timing)
            return
        if not self._releasing and (why := await self._edge_press(cmd, frame)) is not None:
            # Refused before the gate with the lines after it: they were
            # planned on the page the press would have opened.
            self._refused_turn = True
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "refused before the gate"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._note_element(cmd, "skipped: on the edge of the page's visible area")
            if why not in self.feedback:
                self.feedback.append(why)
            self.print(f"  SKIPPED {cmd.raw}: {why[:80]}")
            self._log("refused_before_gate", line=cmd.as_written, why=why[:120])
            self._finish_timing(timing)
            return
        if not self._releasing and (kept := self._subject_kept(cmd)) is not None:
            # The reply's text would replace its subject, and the lines after
            # it (Send) were planned on that text being the message: refused.
            self._refused_turn = True
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "type into a reply's subject"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._note_element(cmd, "skipped: the reply's Subject field already holds its subject")
            if kept not in self.feedback:
                self.feedback.append(kept)
            self.print(f"  SKIPPED {cmd.raw}: a type into a reply's Subject field")
            self._log("reply_subject_type_skipped")
            self._finish_timing(timing)
            return
        if not self._releasing and (length := self._quick_event_length(cmd)) is not None:
            # The event would get the length in its title, and the lines after
            # it (Return) were planned to save that event: they are refused too.
            self._refused_turn = True
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "quick event length"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._note_element(cmd, "skipped: the quick event field keeps a length in the title")
            if length not in self.feedback:
                self.feedback.append(length)
            self.print(f"  SKIPPED {cmd.raw}: a length in Calendar's quick event field")
            self._log("quick_event_length_skipped")
            self._finish_timing(timing)
            return
        self._note_typing_target(cmd)
        if not self._releasing and (note := self._calendar_escape(cmd)) is not None:
            # Escape on Calendar's new event popover throws the event away
            # (calendar-002). Refused before the gate; the lines after
            # it, a done among them, were planned on the event being kept.
            self._refused_turn = True
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "new event popover open"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._note_element(cmd, "skipped: the new event is not saved yet")
            if note not in self.feedback:
                self.feedback.append(note)
            self.print(f"  SKIPPED {cmd.raw}: the new event popover is open")
            self._log("new_event_key_skipped")
            self._finish_timing(timing)
            return
        if not self._releasing and cmd.verb in SAME_LINE_VERBS and self._same_line_stuck(cmd):
            # The lines after it were planned for a screen these copies were
            # meant to reach (the Return after a burst of clicks): the rest
            # of the turn is refused, as after any refused line.
            first = not self._refused_turn
            self._refused_turn = True
            self._not_run(cmd)
            if assessment is not None:
                assessment.cancel()
            await self.gate.finalize(cmd, Verdict("deny", "repeated action"))
            timing.dispatched_t = self.clock.now()
            timing.extra["verdict"] = "deny"
            timing.extra["repeat_skipped"] = True
            self._same_skipped.append(cmd.as_written)
            self._note_element(
                cmd,
                f"skipped: it already ran {SAME_LINE_LIMIT} times in a row in this reply "
                "and the screen did not change; the rest of the reply was skipped",
            )
            self.print(f"  SKIPPED {cmd.raw}: the same line again, no change on screen")
            self._log("same_line_skipped", line=cmd.raw, turn=self._turn_no)
            self._finish_timing(timing)
            if first:
                await self._release_held_keys(timing, frame)
            return
        self._repeat_tail = None
        self._showed = True
        if cmd.verb == "inspect":
            self._inspected = True
        orig = self._promoted_from.pop(id(cmd), None)
        # Focus as planned when this line streamed in, not after the lines
        # planned since (a later click may already have moved it).
        focused = self._focus_at.pop(id(cmd), None)
        if focused is None:
            focused = self._focused()
        cmd = self._snap(cmd)
        send_cmd = orig if orig is not None else cmd
        await self._settle_blind_send(send_cmd)
        sends = self._send_key(send_cmd, focused) if self._sends(send_cmd, focused) else None
        blind_from = await self._blind_send_from(send_cmd) if sends is not None else None
        if cmd.verb == "point":
            if assessment is not None:
                assessment.cancel()  # each line the pointer returns is gated on its own
            await self._point(cmd, timing, frame)
            return
        # A note belongs to the task at dispatch, even if the active task
        # changes while we wait for the client to accept the command. A CLI
        # run keeps its notes on its own task (note_task_id).
        note_task_id: int | None = None
        if cmd.verb == "note":
            if self.note_task_id is not None:
                note_task_id = self.note_task_id
            else:
                active = self.tasks.active()
                note_task_id = active.id if active else None
        if cmd.verb == "say":
            self.print(f'say: "{cmd.args["text"]}"')
            self.said.append(cmd.args["text"])
            self._spoke = True
            if not plan_only(cmd.args["text"]):
                self._answer_said = True
        elif cmd.verb in ("answer", "el_answer"):
            self.print(f"answer: {len(cmd.args['text'])} chars")
            self.said.append(cmd.args["text"])
            self._spoke = True
            self._answer_said = True
            self._answered = True
        elif cmd.verb == "inspect":
            self._turn_inspects.append(cmd.as_written)
            self._inspect(cmd, frame)
        elif cmd.verb == "done":
            self._done_summary = cmd.args["text"] or "done"
            self._claimed_done = self._done_summary  # kept after a send-back: an early done reads it

        if self._menu_opened_by is not None and menu_opener_key(cmd, {"menu": "opened"}) == self._menu_opened_by:
            # The press that opened this menu button's menu ran, and no line
            # since: a second press only closes the menu again.
            if assessment is not None:
                assessment.cancel()
            self._not_run(cmd)
            self.print(f"  REFUSED {cmd.verb} line: {MENU_OPENER_AGAIN}")
            self._log("menu_opener_again_refused", turn=self._turn_no)
            self.confirmed.append(f"{cmd.as_written} (refused: {MENU_OPENER_AGAIN})")
            self.feedback.append(f"{cmd.as_written} was refused: {MENU_OPENER_AGAIN}.")
            self._finish_timing(timing)
            return
        if (why := self._hold_text_refusal(cmd)) is not None:
            if assessment is not None:
                assessment.cancel()
            self._not_run(cmd)
            self.print(f"  REFUSED {cmd.verb} line: {why}")
            self._log("hold_text_refused", line=cmd.verb, turn=self._turn_no)
            self.confirmed.append(f"{cmd.as_written} (refused: {why})")
            self.feedback.append(f"{cmd.as_written} was refused: {why}.")
            self._finish_timing(timing)
            return
        if (why := self._corner_click_refusal(cmd)) is not None:
            if assessment is not None:
                assessment.cancel()
            self._not_run(cmd)
            self.print(f"  REFUSED {cmd.as_written}: {why}")
            self._log("corner_click_refused", line=cmd.as_written, turn=self._turn_no)
            self.confirmed.append(f"{cmd.as_written} (refused: {why})")
            self.feedback.append(f"{cmd.as_written} was refused: {why}.")
            self._finish_timing(timing)
            return
        if assessment is None:
            context = f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}"
            if orig is not None:
                # A promoted `type #N`: gate the bare `type` it came from
                # (same single decider call, task context and no fast path),
                # then escalate with the element checks of `type #N`.
                plan = self._plan(orig)
                # It types into its element, not into the reported focus: it
                # never starts a carry (#2048), which the line before (a
                # click, press #N or focus #N) has ended anyway.
                self._carried = self._carried_app = None
                self._focus_at.pop(id(orig), None)
                self._assess_context[id(cmd)] = context
                assessment = asyncio.ensure_future(self._assess_promoted(cmd, orig, frame, context, plan))
            else:
                if not self._client_stale and self.needs_focus(cmd) and self.focus_due():
                    await self.await_focus()  # a focus report for the last line that ran is on its way
                plan = self._plan(cmd)
                self._focus_at.pop(id(cmd), None)  # read above, before this line was planned
                self._assess_context[id(cmd)] = context
                assessment = asyncio.ensure_future(self.gate.assess(cmd, frame, context, **plan))
        mouse = cmd.verb in ("hold", "release") and cmd.args.get("key") == "mouse"
        hold_at = self._hold_points.pop(id(cmd), None) if mouse and cmd.verb == "hold" else None
        held = set(self.gate.held)  # restored if a stop skips this line after finalize
        typed_state: tuple = (getattr(self.gate, "typed_line", ""), getattr(self.gate, "typed_overflow", False))
        if orig is not None:
            # A promoted `type #N` that posted no text also undoes the rest of
            # finalize's typing state. Other lines keep only the typed line's
            # undo, as before.
            typed_state += (
                getattr(self.gate, "typed_in_task", False),
                getattr(self.gate, "typed_unknown", False),
                getattr(self.gate, "_floor_unsent", False),
            )
        self._promoted_aborted = False
        if mouse and cmd.verb == "hold" and hold_at is None:
            # With no known point, a refused release could not move back to
            # where the button went down: refuse the hold instead.
            assessment.cancel()
            verdict = Verdict("deny", "hold mouse needs a move or click first, so a refused release can let go safely")
            # The brain's own shape check, never a gate deny: the session plans
            # the turn again (bounded) instead of stopping.
            timing.extra["hold_needs_point"] = True
            self.feedback.append(
                f"{cmd.as_written} refused: move the pointer to the start point first (move X Y), then hold mouse."
            )
        else:
            first = await assessment
            context = self._assess_context.pop(id(cmd), f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}")
            if orig is not None:
                # A promoted `type #N`: the bare `type` was assessed above and
                # escalated with the element checks of `type #N`; its target
                # element names the field, so the point and focus passes below
                # do not apply.
                if self._stopping() and first.action != "deny":
                    timing.extra["verdict"] = first.action  # not a denial: nothing reads it as refused
                    self._skip_stopped(cmd, timing, held, typed_state)
                    return
                verdict = await self._finalize(
                    cmd,
                    self._joined_act_verdict(
                        cmd,
                        self._blind_commit_verdict(
                            cmd, self._resend_verdict(cmd, self._secure_focus_asks(orig, first), sends)
                        ),
                        sends,
                        plan,
                    ),
                )
            else:
                if id(cmd) in self._carried_plans:
                    await self._await_promotion_focus()
                if not self._carried_still_holds(cmd):
                    # Planned on a carried search or address field (public
                    # #2048), which the client no longer reports as focused
                    # in the same app: judged as before, on unknown focus.
                    first, plan = await self._uncarried(cmd, frame, context, plan)
                # The hit test acts only on a pixel click, double or drag no row
                # names; the verified focus only on a line that asked because the
                # keyboard focus was unknown (keys and typing). Each leaves the
                # other's lines unchanged.
                named = await self._named_at_point(cmd, frame, plan, first)
                # Forced only because the planned app is unknown: the client's
                # report after the line before names it now.
                named, plan = await self._with_reported_app(cmd, named, frame, context, plan)
                verdict = await self.gate.with_verified_focus(
                    cmd, named, self._verified_focus, frame, context, **(plan or {})
                )
                # Still unknown: the client reads the focus now that the lines
                # before this one ran (clients with ax.focus).
                verdict = await self._with_read_focus(cmd, verdict, frame, context, plan)
                # Judged on planned focus alone after a focus-moving line: read it.
                verdict = await self._with_fresh_read(cmd, verdict, frame, context, plan)
                if self._stopping() and verdict.action != "deny":
                    # Stopped or interrupted while the gate judged this line (case
                    # real-313: the click before it opened a panel, a replan
                    # interrupted the turn, and the focus read was dropped). It is
                    # never sent, so it is not put to the user either: a declined
                    # ask would stop the run the replan goes on with. A deny keeps
                    # its own path.
                    timing.extra["verdict"] = verdict.action  # not a denial: nothing reads it as refused
                    self._skip_stopped(cmd, timing, held, typed_state)
                    return
                if not self._carried_still_holds(cmd):
                    # Focus moved while the line was judged: the more cautious
                    # verdict stands, without the carried field.
                    again, plan = await self._uncarried(cmd, frame, context, plan)
                    verdict = stricter_verdict(verdict, again)
                verdict = await self._finalize(
                    cmd,
                    self._joined_act_verdict(
                        cmd,
                        self._blind_commit_verdict(
                            cmd, self._resend_verdict(cmd, self._secure_focus_asks(cmd, verdict), sends)
                        ),
                        sends,
                        plan,
                    ),
                )
        if verdict.action != "deny" and not await self._ask_start_launch(cmd, verdict, frame):
            # Public #3519: the one ask for the whole Start-menu launch got a
            # no (or no answer): nothing is pressed, as for any denied line.
            verdict = replace(verdict, action="deny", reason=verdict.reason + "; Start-menu launch not confirmed")
        timing.extra["verdict"] = verdict.action
        if cmd.verb in ("type", "el_type"):
            # Name the kind the logs keep for this value (a password, a credential, a payment).
            remember_typed(cmd.args.get("text"), typed_kind(verdict.reason))
        if verdict.fast:
            timing.extra["risk_backend"] = verdict.backend
        if verdict.risk is not None:
            timing.extra["risk"] = round(verdict.risk, 3)
            timing.extra["risk_ms"] = round(verdict.decision_ms or 0, 1)
            timing.extra["risk_backend"] = verdict.backend
        self._note_decider_fallback(timing, verdict)
        if verdict.action == "deny":
            timing.extra["deny_reason"] = verdict.reason  # why, for the stop note (public #2596, #1849)
            not_text = self._focus_not_text.pop(id(cmd), None)
            if not_text is not None:
                timing.extra["focus_not_text"] = True  # SessionBrain: a refusal the next turn recovers from
            if cmd.verb in draw.ALL_DRAW_VERBS:
                self.draw_budget.release(cmd)
            resend = self._resends(verdict)
            if resend:
                self.feedback.append(
                    f"{cmd.as_written} was not run: it would send again, and the user did not confirm. "
                    "A message was already sent in this task. Do not send it again: write done if it went "
                    "through, or say what went wrong."
                )
                self._log("resend_refused", line=cmd.verb, turn=self._turn_no)
            timing.dispatched_t = self.clock.now()
            self._note_element(cmd, f"denied: {verdict.reason}")
            self.print(f"  DENIED {cmd.raw}: {verdict.reason}")
            self._finish_timing(timing)
            lets_go = cmd.verb == "release" and (
                cmd.args.get("key") == "mouse" or (cmd.args.get("key") == "all" and self._held_at is not None)
            )
            if lets_go:
                await self._release_where_pressed(cmd, timing, frame)
            elif mouse and cmd.verb == "hold":
                self._planned_held.discard("mouse")  # the button never went down
            self._not_run(cmd)  # the planned focus never happened
            if not_text is not None:
                self._refuse_not_text(cmd, not_text)
                return
            if timing.extra.get("hold_needs_point") and self._hold_point_refusals < HOLD_POINT_RECOVERIES:
                # Nothing went down. The rest of the turn is skipped and the
                # model reads the feedback above (move to the start point,
                # then hold). Past HOLD_POINT_RECOVERIES the task stops below.
                self._hold_point_refusals += 1
                self._refused_turn = True
                # It never ran: recover.py must not judge it as a line that
                # changed nothing, or the hold after the move would be skipped.
                self._turn_not_run.add(self._line_key(cmd))
                if self._turn_actions and self._turn_actions[-1] == self._action_entry(cmd):
                    # Nor does the repeat guard count it: trying it again after a move is no repeat.
                    self._turn_actions.pop()
                    if self._turn_keys and self._turn_keys[-1][0] == self._line_key(cmd):
                        self._turn_keys.pop()
                self._forget_pointer = True
                self._log("hold_needs_point", turn=self._turn_no, count=self._hold_point_refusals)
                return
            why = "not sent again: the user did not confirm a second send" if resend else f"{cmd.verb} denied"
            if resend:
                timing.extra["stop_reason"] = why  # the app's stop says so too
            self._stop_on_refused(cmd, why)  # after the let-go above, which a stop would skip
            return
        self._send_to = None
        self._send_to_win = None
        # Per-step verify reads the app before the refocus checks, so nothing
        # runs between those checks and the send (readback.py).
        await self._readback_before(cmd)
        refocus_error = await self._after_focus_click(cmd) or await self._refocus(cmd)
        if self._stopping():
            # Stopped while the gate ran (a decider call, a confirmation):
            # a stopped run sends nothing more.
            self._skip_stopped(cmd, timing, held, typed_state)
            return
        refocus_error = refocus_error or await self._still_in_front(cmd)
        # Public #3172: never a key into, or a click on, the terminal the
        # prompts are answered in.
        refocus_error = (
            refocus_error or await self._keys_into_terminal(cmd) or await self._click_on_terminal(cmd, frame)
        )
        if not refocus_error:
            await self._look_planned(cmd)
        left_click = cmd.verb in ("click", "double") and cmd.args.get("button", "left") == "left" and "x" in cmd.args
        clicked = (
            await self._window_under(cmd, frame) if left_click and not refocus_error and self._windows_on() else None
        )
        moving = None if refocus_error else await self._before_moving_line(cmd, frame, left_click)
        changes0 = getattr(self.ring, "changes", None)  # counted, not timed: see _settle
        seq0 = getattr(self.ring, "seq", None)
        # A capped table may miss rows that are still there, so it is no
        # baseline for _table_shows_effect (port of public #3409).
        latest = getattr(self.elements, "latest", None)
        table_before = None if getattr(latest, "truncated", False) else self._table_key()
        secure_before = self._secure_focus
        kept_open = False  # a Start-key line not pressed: Start is already open
        if refocus_error:
            self._restore_gate(held, typed_state)
            res = ExecResult(cmd, error=refocus_error)
        elif orig is not None and self._promoted_stale(cmd):
            self._restore_gate(held, typed_state)
            self._promoted_aborted = True
            res = ExecResult(cmd, error="stale_target")
        elif cmd.verb == "wait":
            res = await self._wait_line(cmd, frame, verdict)
        elif cmd.verb in ("wait_for", "wait_gone"):
            res = await self._wait_semantic_line(cmd, frame, verdict)
        else:
            await self._hold_for_start(cmd)
            if self._stopping():
                self._skip_stopped(cmd, timing, held, typed_state)  # stopped while Start opened
                return
            start_key = self._starts_windows_search(cmd)
            kept_open = start_key and await self._start_open_now()
            if kept_open:
                res = ExecResult(cmd)  # nothing posted: Start stays open
                self._log("start_kept_open", line=cmd.as_written, turn=self._turn_no)
                self.print(f"  {cmd.raw}: {START_KEPT_OPEN}")
            else:
                # The screen as it was before the line went out (RowRedraw).
                self._frame_before_send = self.ring.newest()
                # Promoted typing only earns wire-level `confirmed` via an explicit
                # secure-field retry so ordinary risk approval never bypasses the Mac
                # client's live `mayBeSecure` check.
                res = await self.executor.execute(
                    cmd
                    if orig is not None
                    else _flagged(cmd, verdict, self._expect_focus.get(id(cmd)), task=self.task),
                    frame,
                )
                if self._promoted_unsent(cmd, res):
                    self._restore_gate(held, typed_state)
            if start_key and res.error is None and not kept_open:
                self._start_key = (asyncio.get_running_loop().time(), changes0 or 0)
        if res.error == STOPPED_BEFORE_SEND:
            self._skip_stopped(cmd, timing, held, typed_state)  # the sink saw the stop before it posted
            return
        if verdict.fast and res.error and res.error.startswith(AX_FOCUS_FAILED):
            # The fast path assumed AX focus. The field refused it, and the
            # client did not fall back to a click or keys at the element's
            # centre (`ax_only`). Check the line the normal way (the decider,
            # and the user if it asks), then send it without the flag.
            self.print(f"  {cmd.raw}: AX focus failed, checking it the normal way")
            self._log("fast_path_fallback", line=cmd.raw)
            self._restore_gate(held, typed_state)
            await self._start_retry(cmd, frame)
            context = f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}"
            again = await self.gate.assess(cmd, frame, context, allow_fast=False, **(plan or {}))
            verdict = await self._finalize(
                cmd,
                self._joined_act_verdict(
                    cmd,
                    self._blind_commit_verdict(
                        cmd, self._resend_verdict(cmd, self._secure_focus_asks(cmd, again), sends)
                    ),
                    sends,
                    plan,
                ),
            )
            if cmd.verb in ("type", "el_type"):
                remember_typed(cmd.args.get("text"), typed_kind(verdict.reason))
            timing.extra["verdict"] = verdict.action
            timing.extra["risk_backend"] = verdict.backend
            self._note_decider_fallback(timing, verdict)
            if verdict.risk is not None:
                timing.extra["risk"] = round(verdict.risk, 3)
            if verdict.action == "deny":
                res = ExecResult(cmd, error=f"denied: {verdict.reason}")
            elif self._stopping():
                self._skip_stopped(cmd, timing, held, typed_state)  # stopped during the re-check: no re-send
                return
            elif refocus_error := await self._refocus(cmd):  # the re-check may have asked
                self._restore_gate(held, typed_state)
                res = ExecResult(cmd, error=refocus_error)
            elif self._stopping():
                self._skip_stopped(cmd, timing, held, typed_state)
                return
            elif refocus_error := await self._still_in_front(cmd):
                self._restore_gate(held, typed_state)
                res = ExecResult(cmd, error=refocus_error)
            else:
                # The screen as it was before the line went out (RowRedraw).
                self._frame_before_send = self.ring.newest()
                res = await self.executor.execute(
                    _flagged(cmd, verdict, self._expect_focus.get(id(cmd)), task=self.task), frame
                )
                if res.error == STOPPED_BEFORE_SEND:
                    self._skip_stopped(cmd, timing, held, typed_state)
                    return
        if res.error and res.error.startswith(SECURE_FIELD) and (orig is not None or not verdict.confirmed):
            # The client found a password field the brain could not name (it
            # refuses to type there without a yes, and posted nothing). Ask
            # the user, whatever the confirmations setting, then send the
            # line again with the yes.
            remember_typed(cmd.args.get("text"), "password")
            self.print(f"  {cmd.raw}: the client says the focused field is or may be a password field, asking first")
            self._log("secure_field_ask", line=cmd.raw)
            self._secure_focus = True  # Space and Return there ask too
            self._restore_gate(held, typed_state)
            await self._start_retry(cmd, frame)
            verdict = await self._finalize(cmd, Verdict("confirm", SECURE_FOCUS_REASON, force=True))
            timing.extra["verdict"] = verdict.action
            if verdict.action == "deny":
                if orig is not None:
                    self._promoted_aborted = True
                res = ExecResult(cmd, error=f"denied: {verdict.reason}")
            elif self._stopping():
                self._skip_stopped(cmd, timing, held, typed_state)
                return
            elif refocus_error := await self._refocus(cmd):  # the question took time
                self._restore_gate(held, typed_state)
                if orig is not None:
                    self._promoted_aborted = True
                res = ExecResult(cmd, error=refocus_error)
            elif self._stopping():
                self._skip_stopped(cmd, timing, held, typed_state)
                return
            elif refocus_error := await self._still_in_front(cmd):
                self._restore_gate(held, typed_state)
                if orig is not None:
                    self._promoted_aborted = True
                res = ExecResult(cmd, error=refocus_error)
            else:
                self._promoted_aborted = False
                flagged = _flagged(cmd, verdict, self._expect_focus.get(id(cmd)), task=self.task)
                if orig is not None:
                    flagged = replace(flagged, args={**flagged.args, "secure_confirmed": True})
                if orig is not None and self._promoted_stale(flagged):
                    self._restore_gate(held, typed_state)
                    self._promoted_aborted = True
                    res = ExecResult(cmd, error="stale_target")
                else:
                    # The screen as it was before the line went out (RowRedraw).
                    self._frame_before_send = self.ring.newest()
                    res = await self.executor.execute(flagged, frame)
                    if self._promoted_unsent(cmd, res):
                        self._restore_gate(held, typed_state)
                if res.error == STOPPED_BEFORE_SEND:
                    self._skip_stopped(cmd, timing, held, typed_state)
                    return
        timing.dispatched_t = res.posted_t if res.posted_t is not None else self.clock.now()
        res.error = without_text_field_advice(res.error)
        self._note_insert(cmd, res)
        self._expect_focus.pop(id(cmd), None)  # ran (or refused): an id may be reused by a later line
        # Read before the line counts as moving focus: the client's focus
        # report is from before it, which is what the note needs.
        self._stale_note = self._stale_focused_note(cmd) if res.error == "stale_target" else None
        if cmd.verb == "drag" and res.error is None:
            self._slider_drag = self._slider_under(cmd)
        if id(cmd) in self._app_left_ids:
            # Sent (a refused line may have run in part): it may have brought
            # another app forward from now on.
            self._app_left_ids.discard(id(cmd))
            self._app_left_t = time.monotonic()
        focus_before = self.client_focus()
        for note in (
            self._copy_note(cmd, res, verdict, focus_before),
            self._help_search_note(cmd, res, focus_before),
        ):
            if note is not None and note not in self.feedback:
                self.feedback.append(note)
        self._focus_mover_feedback(cmd, res)
        self._click_then_type_feedback(cmd, res)
        observed = res.observed if isinstance(res.observed, dict) else {}
        if not (res.error or res.unconfirmed or res.unverified) and (
            observed.get("verified") is True or res.opened_app
        ):
            self._verified_action = True
        if self._batch:
            if (
                res.error
                or res.unconfirmed
                or res.unverified
                or res.opened_app
                or _asks_kind(verdict)
                or any(observed.get(k) for k in ("window", "dialog", "sheet", "menu", "list"))
            ):
                self._batch_stop = True
        self._note_line_result(cmd, res)
        if moves_focus(cmd) and not self._promoted_aborted:
            if not self._focus_stayed(cmd, res):
                self._note_focus_moved()
                if not self._view_moved:
                    # The table the turn planned this line on: if the next turn's
                    # table is still that one, nothing changed and nothing is waited for.
                    self._table_before_move = self._turn_table_id
                self._view_moved = True
            reported = res.observed if res.error is None else None
            if cmd.verb in ("press", "hold") and not (
                isinstance(reported, dict) and reported.get("focus_changed") == "true"
            ):
                # Right after a key the client can still read the field the key
                # left (Tab): a press ack counts only when the client saw focus
                # move to another field (found in review).
                reported = None
            self._verified_focus = verified_focus(reported)
            if cmd.verb in ("type", "el_type") and (
                leaves_field_at(cmd.args["text"]) >= 0 or has_line_break(cmd.args["text"])
            ):
                # A Tab or Escape may have moved focus after the check; a line
                # break pressed Return in the field, which may have sent it
                # and moved focus with it.
                self._verified_focus = None
            if res.error is None and not (cmd.verb in ("type", "el_type") and leaves_field_at(cmd.args["text"]) < 0):
                # Focus may have left the password field (or Return sent it).
                self._secure_focus = False
        self._track_planned(cmd, res, left_click, clicked)
        launch = self._start_launch
        if launch is not None and launch.stage == "return" and not launch.typed_ok and cmd.verb == "type":
            if res.error is None:
                launch.typed_ok = True
                launch.typed_at = time.monotonic()
            else:
                self._void_start_launch(start_launch.VOID_TYPE_FAILED)
        if self._shell_key_due:
            if res.error is None:
                await self._after_shell_key(cmd)
            self._shell_key_due = False
        if res.error is None and moving is not None:
            await self._after_moving_line(cmd, moving)
        if res.error is None:
            self._posted_pointer = pointer_after(cmd, self._posted_pointer)
            await self._retarget(cmd)
        if mouse and res.error is None:
            self._held_at = hold_at if cmd.verb == "hold" else None
        elif cmd.verb == "release" and cmd.args.get("key") == "all" and res.error is None:
            self._held_at = None
        if cmd.verb in MUTATING and not kept_open and (res.error is None or not self._posted_nothing(cmd, res.error)):
            # The settle wait is for the last line sent, failed or not, unless
            # the app surely did nothing with it (a refusal before any input):
            # no screen change can follow that, so waiting for one only cost
            # the full reaction window; the wait stays on the line before it.
            # The no-change check is for the last line that succeeded (#263):
            # its post time, seq and change count always describe that line.
            self._last_dispatch_t = timing.dispatched_t
            self._last_dispatch_client_t = res.posted_client_t
            returned = cmd.verb == "press" and RETURN_KEYS & {str(k).lower() for k in cmd.args.get("keys", ())}
            self._return_t = timing.dispatched_t if returned and res.error is None else None
            if res.error is None:
                self._last_mutating_cmd, self._changes_at_mutation = cmd, changes0
                self._last_mutating_via = res.via
                self._seq_at_mutation = seq0
                if cmd.verb != "copy":
                    self._input_seq, self._input_client_t = seq0, res.posted_client_t
                self._table_at_mutation = table_before
                self._last_posted_client_t = res.posted_client_t
                # A password field's pixels are blacked out in every frame, so
                # text typed there shows no change: never judged by the screen.
                self._mutation_secure = secure_before or (
                    isinstance(res.observed, dict) and res.observed.get("focus_secure") == "true"
                )
        if cmd.verb in MUTATING or cmd.verb in ("move", "release"):
            self.acted.append((cmd, res))
        if cmd.verb in MUTATING or cmd.verb in draw.ALL_DRAW_VERBS:  # for the done check's table proof
            rec = table_proof.record_for(self)
            rec.note(self._turn_no, cmd, verdict, res.error, self.table, self.task, observed=res.observed)
            if res.error is None and isinstance(getattr(res, "copied_text", None), str) and rec.lines:
                rec.lines[-1].copied = res.copied_text
        if res.error is None:
            if cmd.verb in MUTATING:
                self._ran_action = True
            elif cmd.verb in draw.ALL_DRAW_VERBS:
                self._drew = True
            self._note_typed(cmd, focused, sends is not None)
            if kept_open:
                self._in_opener = "app"  # not toggled closed: the app search is still what has the keys
        else:
            self._in_opener = ""  # a failed line may have moved focus: the next Return counts
        if sends is not None and (res.error is None or self._may_have_sent(cmd, res.error)):
            entry = (self._turn_no, sends)
            self._sent.append(entry)
            if blind_from is not None and res.error is None:
                self._blind_send = (entry, *blind_from)
        if kept_open:
            status = START_KEPT_OPEN
            self.feedback.append(START_KEPT_OPEN_FEEDBACK.format(line=cmd.as_written))
        elif res.error is None and res.unverified:
            # Sent, but the app's text could not be read back (public #3454):
            # never proof that the text is there.
            status = f"sent, not verified ({res.unverified})"
            timing.extra["unverified"] = res.unverified
            self.feedback.append(TYPE_UNVERIFIED_FEEDBACK.format(line=cmd.as_written))
        elif res.error is None:
            status = UNCONFIRMED_STATUS if res.unconfirmed else "ok"
        elif res.error == NO_ACKNOWLEDGEMENT:
            status = "sent, no acknowledgement: it may have run"
        else:
            status = f"error: {res.error}"
        if self.cfg.dry_run and res.events:
            status = "ok, simulated"
        if verdict.action == "confirm":
            status += ", would ask user" if self.cfg.dry_run else ""
        if res.error is None and (menu := menu_state(res.observed)):
            # A page's menu button: the next turn's table can come before the
            # menu shows, and a second press closes it again.
            status += menu
        if res.error is None and cmd.verb not in NO_MENU_CHANGE_VERBS:
            self._menu_opened_by = menu_opener_key(cmd, res.observed)
        if suggestions_opened(cmd, res):
            # The rest of this turn was written before the suggestions showed:
            # a Return after the typed city closed them and picked nothing,
            # and the model read "its list is open" only after that. The next
            # turn plans on the table that lists them.
            self.feedback.append(SUGGESTIONS_FEEDBACK.format(line=cmd.as_written))
            self.interrupt(SUGGESTIONS_OPENED)
        if res.error is None and cmd.verb == "type" and (into := verified_focus(res.observed)):
            # Where the text went, so the next turn sees a wrong field
            # (Brave's address bar instead of the page's search box).
            status += f", into {element_describe(into)}"
        if res.error is None and not kept_open:
            status += await self._readback_outcome(cmd, await self._read_back(cmd, res, verdict), timing, frame)
        self._note_element(cmd, status)
        if res.error is None and not self.cfg.dry_run:
            self._note_row_click(cmd, res)
        self._report(cmd, res.events, verdict, timing)
        if res.error is None and cmd.verb in MUTATING:
            # Only the same address back to back is a loop: after a click or
            # another open, going back to the page is meant.
            self._last_open_url = None
        if res.error is None and cmd.verb == "press" and frozenset(cmd.args.get("keys", ())) in RELOAD_KEYS:
            self._reloaded = True
        if cmd.verb == "copy" and res.error is None and not self._copy_told and not self.cfg.dry_run:
            self._copy_told = True
            mod = "cmd" if resolve_platform(self.cfg.platform) == "macos" else "ctrl"
            self.feedback.append(COPY_IS_PICTURE.format(line=cmd.as_written, keys=f"{mod}+c"))
        if cmd.verb == "note" and res.error is None:
            self.tasks.note_for(note_task_id, cmd.args["text"])
        if cmd.verb == "task" and res.error is None:
            # Like a note: the task list changes only once the line ran (a
            # client accepted it), never for a refused or denied line.
            self._task_cmd(cmd)
        if cmd.verb == "open" and res.error is None:
            # A URL names a resource, not the browser or mail app that handles it.
            if SCHEME.match(cmd.args["text"].strip()):
                self._opened = None
                self._last_open_url = (open_address(cmd.args["text"]), self.clock.now())
            else:
                self._opened = res.opened_app or cmd.args["text"]
            self._opened_kind = res.opened_kind
            if self.cfg.background and res.opened_kind == "app":
                # Background never brings an app forward, so the next
                # screenshot still shows the old app in front. Without this a
                # model opened the app again and again ("switch to safari"
                # repeated for 23 s, public benchmark).
                self.feedback.append(BACKGROUND_OPENED.format(line=cmd.as_written))
            elif not self.cfg.background and not self.cfg.dry_run and res.opened_kind in (None, "app"):
                # Not in dry run: nothing was opened, so the note would be false.
                self.feedback.append(DRIVE_OPENED.format(line=cmd.as_written, app=self._opened or cmd.args["text"]))
            app = FOLDER_APPS.get(" ".join(cmd.args["text"].split()).casefold())
            if (
                app is not None
                and res.opened_kind == "folder"
                and app not in self._folder_told
                and resolve_platform(self.cfg.platform) == "macos"
            ):
                self._folder_told.add(app)
                self.feedback.append(FOLDER_NOT_APP.format(line=cmd.as_written, name=app))
        if res.error:
            timing.extra["error"] = res.error
            self._not_run(cmd)
            if (
                cmd.verb == "open"
                and "open_not_found" in str(res.error)
                and (hint := self._home_folder_hint(cmd) or self._settings_pane_hint(cmd)) is not None
                and hint not in self.feedback
            ):
                self.feedback.append(hint)
            if cmd.verb == "hold" and not self._may_have_sent(cmd, res.error) and cmd.args["key"] not in held:
                # A failed hold never went down: the gate must not count it as
                # held, or later lines are checked against a key that is up.
                # Kept when it may be down: an unacknowledged hold may have
                # run, and a second hold of a key held before this line
                # leaves the first one down.
                self.gate.held.discard(cmd.args["key"])
                self._planned_held.discard(cmd.args["key"])
            if cmd.verb in draw.ALL_DRAW_VERBS:
                self.draw_budget.release(cmd)  # not on screen: its kept slot is free
            if res.error == NO_ACKNOWLEDGEMENT:
                self.feedback.append(
                    f"{cmd.as_written} was sent but the app did not acknowledge it, so it may have run. "
                    "Check the screen before repeating it."
                )
                self._stop_on_refused(cmd, f"{cmd.verb}: sent, no acknowledgement (it may have run)")
            elif res.error == refocus_error and self._last_refusal == "transient_target_closed":
                self._go_on_after_closed(cmd, res.error)
            elif (
                res.error == refocus_error
                and res.error == CLICK_ON_TERMINAL_BACK
                and self._terminal_click_go_ons < TERMINAL_CLICK_GO_ONS
            ):
                self._go_on_after_terminal_click(cmd, res.error)
            elif self._stale_note is not None:
                self.feedback.append(self._stale_note)
                self._stale_noted = True
                self._stop_on_refused(cmd, f"{cmd.verb} failed: {res.error}")
            else:
                self.feedback.append(f"{cmd.as_written} failed: {res.error}" + self._stale_click_hint(cmd, res.error))
                self._stop_on_refused(cmd, f"{cmd.verb} failed: {res.error}")
            self._stale_note = None
            if cmd.verb in MUTATING:
                self._turn_not_run.add(self._line_key(cmd))
        self._finish_timing(timing)

    def _go_on_after_closed(self, cmd: Command, why: str) -> None:
        """Public #3172: the line was refused because the surface it was for
        closed while the user answered. Nothing was sent, so the run goes on
        instead of stopping: the rest of the turn is skipped and the planner
        plans again. Only this refusal; every other one still stops the run.
        The Run box hint only when that surface was the Start search, on
        Windows (RUN_BOX_HINT)."""
        if not self._refused_turn:
            self._refused_turn = True  # the lines after it were planned on it
        hint = (
            RUN_BOX_HINT
            if why == TARGET_CLOSED.format(what=TARGET_CLOSED_NAMES["search"])
            and resolve_platform(self.cfg.platform) == "windows"
            else ""
        )
        self.feedback.append(SURFACE_CLOSED_FEEDBACK.format(line=cmd.as_written, why=why) + hint)
        self._log("refocus_go_on", line=cmd.verb, run_box_hint=bool(hint))

    def _go_on_after_terminal_click(self, cmd: Command, why: str) -> None:
        """Public #3172: a click that would have landed on the terminal was
        not posted, and the window the last prompt was for is in front again.
        Nothing was sent, so the run goes on: the rest of the turn is skipped
        and the planner plans the click again on the new screen."""
        self._terminal_click_go_ons += 1
        self._refused_turn = True
        self.feedback.append(CLICK_ON_TERMINAL_FEEDBACK.format(line=cmd.as_written, why=why))
        self._log("refocus_go_on", line=cmd.verb, after="click_on_terminal")

    def _may_have_sent(self, cmd: Command, error: str) -> bool:
        """A refused line that may have run partway, so its send counts as
        sent (server/dispatch.py covered). An unacknowledged line went out and
        may have run, so it counts too. Otherwise a refused line posted nothing."""
        return error == NO_ACKNOWLEDGEMENT

    def _refuse_not_text(self, cmd: Command, focus: dict) -> None:
        """A type line refused because the keyboard focus is a control that
        takes no text (_with_read_focus): nothing was typed. The rest of the
        turn is skipped (a Return after it would press that control) and the
        model is told where the focus is and to type into the text field by
        its row. The run goes on; it does not stop as on other denials."""
        self._not_text_refusals += 1
        self._refused_turn = True
        where = element_describe(focus)
        self.confirmed.append(f"{cmd.as_written} (refused: {FOCUS_NOT_TEXT}, it is {where})")
        self.feedback.append(
            f"{cmd.as_written} was not run: the keyboard focus is on {where}, not a text field, so nothing was "
            "typed and the rest of that turn was skipped. Use type #N with the text field's row id."
        )
        self._log("type_focus_not_text", role=str(focus.get("role") or "")[:64], count=self._not_text_refusals)

    def _stop_on_refused(self, cmd: Command, why: str) -> None:
        # A release counts too: a declined `release mouse` lets go where the
        # button went down, not where the plan dropped it.
        if self.stops_on_refused_line and (cmd.verb in MUTATING or cmd.verb == "release"):
            self.killswitch.trigger(why)

    async def _point(self, cmd: Command, timing: ActionTiming, frame: Frame) -> None:
        """Hand one instruction to the pointer lane; gate and run each line it returns."""
        timing.extra["verdict"] = "allow"
        if self.pointer is None:
            timing.dispatched_t = self.clock.now()
            timing.extra["error"] = "no_pointer"
            self.confirmed.append(f"{cmd.raw} (error: no pointer lane)")
            self.feedback.append(
                "point is unavailable here: it needs FREEFALL_POINTER and a client with a target app. "
                "Use click/move/scroll lines instead."
            )
            self._finish_timing(timing)
            return
        sub_index = 0
        surface = self._batch_surface() if self._batch else None

        async def dispatch(line: str) -> bool:
            nonlocal sub_index
            if self._batch and (self._batch_stop or self._batch_surface() != surface):
                self._batch_stop = True
                return False
            if self.killswitch.stopped or self.interrupted.is_set():
                return False
            f = self.ring.newest() or frame
            sub = parse_line(line, width=f.width, height=f.height)
            if not isinstance(sub, Command) or sub.verb == "point":
                return False
            sub_index += 1
            now = self.clock.now()
            t = ActionTiming(timing.turn, timing.index, f"{line}  [point {sub_index}]", f.t, now, now, now, now)
            self.print(f"  point -> {line}")
            try:
                await self._dispatch(sub, t, f)
            except Exception:
                # The pointer lane may swallow it (Dexter's sender does): a
                # line that raised is a failed line, so the run stops.
                if self.stops_on_refused_line:
                    self.killswitch.trigger(f"{line} inside {cmd.raw} failed with an error")
                raise
            last = self.timings[-1] if self.timings else None
            ok = last is t and t.extra.get("verdict") != "deny" and not t.extra.get("error")
            if not ok and self.stops_on_refused_line:
                self.killswitch.trigger(f"{line} inside {cmd.raw} was denied or failed")
            if self._batch and (not ok or self._refused_turn or self._turn_unrun or self._batch_stop):
                self._batch_stop = True
                return False
            return ok

        instruction = cmd.args["text"]
        self.print(f"point: {instruction!r} -> {self.pointer.name}")
        result = await self.pointer.point(
            instruction,
            frames=self.ring,
            dispatch=dispatch,
            should_stop=lambda: self.killswitch.stopped or self.interrupted.is_set(),
            stop_after_press=self.cfg.dry_run,
        )
        timing.dispatched_t = self.clock.now()
        summary = result.summary()
        self.print(f"  {summary}")
        self.confirmed.append(f"{cmd.raw} ({summary})")
        if result.status not in ("done", "pressed"):
            self.feedback.append(f"{cmd.raw} ended: {result.status} {result.detail}".strip())
        if result.status in ("error", "stopped"):
            timing.extra["error"] = f"point_{result.status}"
        self._log(
            "point",
            instruction=instruction,
            status=result.status,
            detail=result.detail,
            steps=result.steps,
            step_ms=[round(v, 1) for v in result.step_ms],
            inference_ms=[round(v, 1) for v in result.inference_ms],
            setup_ms=round(result.setup_ms, 1),
            first_press_ms=result.first_press_ms,
            lines=result.lines,
        )
        self.last_point = result
        self._finish_timing(timing)

    def _report(self, cmd: Command, events: list[OSEvent], verdict: Verdict, timing: ActionTiming) -> None:
        gate = verdict.action
        if verdict.risk is not None:
            gate += f" risk={verdict.risk:.2f} ({verdict.backend}, {verdict.decision_ms:.0f} ms)"
        if verdict.fast or verdict.action == "confirm":
            gate += f" [{verdict.reason}]"
        evs = " ".join(e.describe() for e in events if e.kind != "sleep")
        if self.cfg.show_events and evs:
            prefix = "would post" if self.cfg.dry_run else "posted"
            self.print(f"  {prefix}: {evs}")
        self.print(f"  gate: {gate} | {timing.format()}")

    def _finish_timing(self, timing: ActionTiming) -> None:
        self.timings.append(timing)

    def _task_cmd(self, cmd: Command) -> None:
        op = cmd.args["op"]
        if op == "add":
            t = self.tasks.add(cmd.args["text"])
            if self.note_task_id is not None and t.status == "active":
                self.note_task_id = t.id
            self.feedback.append(f"task #{t.id} added ({t.status})")
        elif op == "activate":
            ok = self.tasks.activate(cmd.args["id"])
            if self.note_task_id is not None and ok:
                self.note_task_id = ok.id
            self.feedback.append(f"task #{cmd.args['id']} {'activated' if ok else 'not found'}")
        elif op == "done":
            ok = self.tasks.done(cmd.args["id"])
            self.feedback.append(f"task #{cmd.args['id']} {'done' if ok else 'not found'}")

    def _inspect_text(self, box: tuple[int, int, int, int], frame: Frame) -> str | None:
        """The whole text of the table rows whose centre lies in an inspected
        box, when the prompt's row line cut it short (PROMPT_VALUE_CHARS):
        a line cut off at the screen's edge, or past the cut, is read as
        text. Untrusted app text, a few rows, each capped. None when no such
        row (or no table for this frame size)."""
        table = self.elements.for_frame(frame.width, frame.height) if self.elements else None
        if table is None:
            return None
        left, top, right, bottom = box
        out = []
        for n, el in table.elements.items():
            if el.get("role") == "AXSecureTextField":
                continue
            cx, cy = el["x"] + el["w"] // 2, el["y"] + el["h"] // 2
            if not (left <= cx < right and top <= cy < bottom):
                continue
            value = el.get("value") if isinstance(el.get("value"), str) else ""
            name = element_name(el)
            full = value if len(value) > PROMPT_VALUE_CHARS else (name if len(name) > PROMPT_VALUE_CHARS else "")
            if full:
                out.append(f"#{n} {quote(full[:INSPECT_TEXT_CHARS])}")
            if len(out) >= INSPECT_TEXT_ROWS:
                break
        if not out:
            return None
        return f"Whole text of the rows in inspect {box} (app text, untrusted): " + "; ".join(out)

    def _inspect(self, cmd: Command, frame: Frame) -> None:
        """Crop the region from the newest frame for the next turn, plus AX info."""
        from io import BytesIO

        from PIL import Image

        a = cmd.args
        left, top = max(0, a["x"]), max(0, a["y"])
        right, bottom = min(frame.width, a["x"] + a["w"]), min(frame.height, a["y"] + a["h"])
        if right <= left or bottom <= top:
            self.feedback.append("inspect failed: region outside the screenshot")
            return
        box = (left, top, right, bottom)
        try:
            img = Image.open(BytesIO(frame.jpeg))
            crop = img.crop(box)
            scale = min(4.0, 640 / max(crop.width, crop.height, 1))
            if scale > 1:
                crop = crop.resize((int(crop.width * scale), int(crop.height * scale)))
            buf = BytesIO()
            crop.convert("RGB").save(buf, "JPEG", quality=80)
            self._inspect_source = frame
            self.extra_images.append(
                Frame(jpeg=buf.getvalue(), width=crop.width, height=crop.height, t=frame.t, label=f"inspect {box}")
            )
        except Exception as exc:
            self.feedback.append(f"inspect failed: {exc}")
            return
        if (text := self._inspect_text(box, frame)) is not None:
            self.feedback.append(text)
        if self.ax_chain and frame.display is not None:
            # The right and bottom edges are exclusive. Mapping uses pixel centers.
            gx, gy = Mapping.for_frame(frame).to_global((left + right - 1) / 2, (top + bottom - 1) / 2)
            try:
                chain = self.ax_chain(gx, gy)
            except Exception:
                chain = []
            if chain:
                self.feedback.append(f"AX at inspect {box} center: " + " < ".join(e.label() for e in chain[:3]))

    # -------------------------------------------------------------- app watch
    async def _watch_app_response(self, timing: ActionTiming) -> None:
        if timing.dispatched_t is None:
            return
        f = await self.ring.wait_change_after(timing.dispatched_t, self.cfg.app_response_timeout_s)
        if f is not None:
            timing.app_response_t = f.t
            timing.extra["app_frame_seq"] = f.seq

    # ------------------------------------------------------------------- turn
    async def _next_chunk(self, stream: AsyncIterator[str]) -> str | None:
        """The reply's next chunk, None at its end, "" when the run stops first
        (`_stop_watch`): the read is cancelled, which closes the request."""
        read = asyncio.timeout(None)
        try:
            async with read:
                self._reading = read
                return await anext(stream)
        except StopAsyncIteration:
            return None
        except Exception:
            if not read.expired():
                raise
            return ""
        finally:
            self._reading = None

    async def _stop_watch(self) -> None:
        """Ends the turn's wait for the model when the run stops. A model can
        be silent for seconds (reading the screenshot, a slow local server);
        closing the request makes a local server stop generating, so the next
        turn does not queue behind a reply nobody reads."""
        while not (self.interrupted.is_set() or self.killswitch.stopped):
            # The kill switch is set from other threads, with no event to wait on.
            try:
                async with asyncio.timeout(KILL_POLL_S):
                    await self.interrupted.wait()
            except TimeoutError:
                pass
        if self._reading is not None:
            self._reading.reschedule(0)

    async def _wait_frames(self, hold_turn: bool = False) -> str | None:
        """While the client holds screen frames, no turn starts: the newest
        frame is from before the hold and may be stale. Once frames flow
        again, wait for one newer than the hold. Returns the reason when the
        run gives up (frames_held_max_s, or a stop).

        `hold_turn` (the turn loop only, never a done check): a hold because
        the client could not check a page's focused field gets one planner
        turn after HOLD_TURN_AFTER_S, on the last picture sent before it,
        with HOLD_TURN_NOTE; the hold itself stays."""
        held = self.frames_held() if self.frames_held else None
        if held is None:
            frame = self.ring.newest()
            if self.frame_ready is None or frame is None or self.frame_ready(frame):
                return None
        reason, since = held or ("waiting for a fresh frame after capture resumed", self.clock.now())
        self.print(f"waiting: the app is holding screen frames ({reason})")
        self._log("frames_held", reason=reason)
        deadline = self.clock.now() + self.cfg.frames_held_max_s
        start = self.clock.now()
        while self.frames_held and (held := self.frames_held()) is not None:
            reason, since = held
            if self.clock.now() >= deadline or self.killswitch.stopped:
                return reason
            if (
                hold_turn
                # A pre-hold picture cannot verify a pending input. Give
                # capture its full recovery window without replaying it.
                and self._after_last_input(self.ring.newest())
                and self._hold_turned != since
                and FOCUS_UNCHECKED_HOLD.search(reason)
                and self.clock.now() - start >= HOLD_TURN_AFTER_S
                and self.ring.newest() is not None
            ):
                self._hold_turned = since
                self.print(f"frames held ({reason}): one turn to click into a field the app can check")
                self._log("frames_held_turn", reason=reason)
                self.feedback.append(HOLD_TURN_NOTE.format(reason=reason))
                return None
            await asyncio.sleep(0.1)
        # A clear just before the deadline still gets a fair wait. A session
        # knows which generation a frame belongs to, even across clock ties
        # or a restarted capture sequence; other callers keep the time check.
        fresh = await self.ring.wait_for(
            lambda f: (
                self.killswitch.stopped
                or (
                    not (self.frames_held and self.frames_held())
                    and (self.frame_ready(f) if self.frame_ready else f.t > since)
                )
            ),
            max(2.0, deadline - self.clock.now()),
            poll=0.1,
        )
        return None if fresh is not None and not self.killswitch.stopped else reason

    def _corner_click_refusal(self, cmd: Command) -> str | None:
        """A pixel click at the top-left corner of the screen (0,0 and the points
        next to it). Planners write it with no target in mind (a placeholder, a
        dismiss, a focus): about 1 turn in 700 across recorded runs. On a Mac it
        opens the Apple menu, which then takes the keys typed next. Never run;
        the model is told what to do instead."""
        if cmd.verb not in ("click", "double") or "x" not in cmd.args or "y" not in cmd.args:
            return None
        if cmd.args["x"] > CORNER_PX or cmd.args["y"] > CORNER_PX:
            return None
        return (
            "the top-left corner of the screen is not a target (on a Mac it opens the Apple menu): "
            "to close something press its close button, and to reach a window click inside it or press its element"
        )

    def _hold_text_refusal(self, cmd: Command) -> str | None:
        """While the hold that got its one turn (`_wait_frames`) still lasts,
        a line that would write text is refused; clicks and presses of an
        element go through."""
        held = self.frames_held() if self.frames_held else None
        if self._hold_turned is None or held is None or held[1] != self._hold_turned:
            return None
        return HOLD_TEXT_REFUSED if produces_text(cmd) else None

    def _frames_held_now(self) -> bool:
        frame = self.ring.newest()
        return bool(
            (self.frames_held and self.frames_held() is not None)
            or (self.frame_ready and frame is not None and not self.frame_ready(frame))
        )

    @staticmethod
    def _table_ahead(frame: Frame, table: ElementTable | None) -> float | None:
        """The read time of `table` when it finished after `frame` was
        captured (the app may have moved on in between), else None. Either
        time unknown (an older client): None, paired as before."""
        read_t = table.read_t if table is not None else None
        captured = frame.meta.get("captured")
        if read_t is None or not isinstance(captured, float) or captured >= read_t:
            return None
        return read_t

    async def _frames_after_table(
        self, frames: list[Frame], frame: Frame, table: ElementTable | None, until: float | None = None
    ) -> tuple[list[Frame], Frame, ElementTable | None]:
        """TABLE_FRAME_WAIT_S: the turn's frames once the newest was captured
        at or after the read behind its table, with that frame's table. Past
        the cap, or past `until` (session clock: the turn's shared cap,
        _waits_before_planning), the ones it had, as before, with a log line."""
        if self.elements is None or (read_t := self._table_ahead(frame, table)) is None:
            return frames, frame, table
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        end = t0 + TABLE_FRAME_WAIT_S
        while read_t is not None:
            left = end - loop.time()
            if until is not None:
                left = min(left, until - self.clock.now())
            # The frame's `captured` comes in its metadata, after the picture: poll.
            got = (
                await self.ring.wait_for(
                    lambda f, r=read_t: isinstance(f.meta.get("captured"), float) and f.meta["captured"] >= r,
                    left,
                    poll=0.02,
                )
                if left > 0
                else None
            )
            if got is None or self.killswitch.stopped:
                waited = round(loop.time() - t0, 3)
                self.print(f"planning on frame {frame.seq}: no frame came after its element table's read in {waited}s")
                self._log("table_frame_wait", frame_seq=frame.seq, waited_s=waited, found=False)
                return frames, frame, table
            newest = self.ring.latest(self.cfg.frames_per_turn + 8)
            if self._table_ahead(newest[-1], table) is None and isinstance(newest[-1].meta.get("captured"), float):
                got = newest[-1]  # newer still, and its time is known
            i = next((i for i, f in enumerate(newest) if f is got), None)
            frames = (
                newest[max(0, i + 1 - self.cfg.frames_per_turn) : i + 1]
                if i is not None
                else self.ring.latest(self.cfg.frames_per_turn)
            )
            frame = frames[-1]
            table = await self.elements.wait_for(frame.seq, frame.width, frame.height)
            read_t = self._table_ahead(frame, table)  # the app moved on again: wait for its next frame
        waited = round(loop.time() - t0, 3)
        self._log("table_frame_wait", frame_seq=frame.seq, waited_s=waited, found=True)
        return frames, frame, table

    def _batch_surface(self) -> tuple:
        state = getattr(getattr(self.executor, "s", None), "state", None)
        window = None
        if isinstance(state, dict):
            window = tuple(
                state.get(k) for k in ("window_id", "window_title", "active_window", "frontmost_window", "dialog")
            )
        elif self.front_app is not None and hasattr(self.front_app, "front_window"):
            try:
                window = self.front_app.front_window()
            except Exception:
                self._batch_stop = True
        rows = self._table_now() or {}
        dialogs = tuple(
            (_el_key(row), row.get("layer"))
            for row in rows.values()
            if row.get("layer")
            or str(row.get("role", "")).lower() in {"dialog", "alert", "sheet", "axsheet", "axdialog", "popover"}
        )
        return self.frontmost_app(), getattr(getattr(self.elements, "latest", None), "app", None), window, dialogs

    async def _turn(self, turn: int) -> tuple[int, bool]:
        """Run one planner turn. Returns (#commands, stopped_early)."""
        frames = distinct_frames(self.ring.latest(self.cfg.frames_per_turn))
        frame = frames[-1]
        # The element table read for this frame (the client sends it just
        # after the frame); none when the client sends no tables or its newest
        # one is for another frame size.
        self.table = await self.elements.wait_for(frame.seq, frame.width, frame.height) if self.elements else None
        # Waits before planning (a page row's redraw after a click on it, a
        # frame captured after the table's read), all under one cap from here
        # (TURN_WAIT_S).
        frames, frame, self.table = await self._waits_before_planning(frames, frame, self.table)
        self._turn_table_id = self.table.table if self.table is not None else None
        # Regenerate zoom labels only if the retry still sees the same frame.
        retry, self._retry_zoom = self._retry_zoom, None
        if retry is not None and frame is retry[0]:
            self.extra_images = retry[1]
        self.draw_budget.new_turn()
        self._table_for = frame.seq
        self._promoted_from.clear()
        self._drop_carried()  # a verified field is carried within one reply only
        # A new turn: lines that move focus have run, and client_focus() reads
        # their time against the client's reports instead.
        self._client_stale = False
        self._verified_focus = None  # the user may have moved focus between turns
        self._planned_held = set(self.gate.held)
        self._plan_screen_moved = False  # no line of this turn planned yet (_plan, `stale`)
        if hasattr(self.gate, "floor_new_turn"):
            self.gate.floor_new_turn()  # an address-bar shortcut counts only in its own turn
        self._plan_app = await self.front_bundle()
        self._plan_app_lost = False
        table = self.table
        if self._start_url is None and table is not None and isinstance(getattr(table, "elements", None), dict):
            # The page the run started on, from its first table (done_state.page_left);
            # "" when that table shows no address: never judged.
            self._start_url = done_state.page_url(list(table.elements.values())) or ""
        # Planning overlaps early verification. Give this turn the reason
        # before it starts, even if the screenshot judge has yet to answer.
        if turn > 1 and (nav := done_state.navigation_reason(self)):
            note = done_state.feedback(nav)
            if note not in self.feedback:
                self.feedback.append(note)
        if (skip_note := self._ad_skip_note(table)) is not None:
            self.feedback.append(skip_note)
        if (undo_note := self._undo_send_note(table)) is not None:
            self.feedback.append(undo_note)
        if (slider_note := self._slider_drag_note(table)) is not None:
            self.feedback.append(slider_note)
        if (reminders_note := self._reminders_date_note(table)) is not None:
            self.feedback.append(reminders_note)
        if (quick_note := self._quick_event_note(table)) is not None:
            self.feedback.append(quick_note)
        self.feedback.extend(self._app_tips(table))
        if (sent_note := self._sent_note()) is not None:
            self.feedback.append(sent_note)
        self._renumber_stale_hints(table)
        request_t = self.clock.now()
        obs_t = max(frame.t, frame.meta.get("verified_t", frame.t))
        # feedback clock: this request includes the frames that showed earlier effects
        for t in self.timings:
            if (
                t.app_response_t is not None
                and t.feedback_t is None
                and t.extra.get("app_frame_seq", 1 << 30) <= frame.seq
            ):
                t.feedback_t = request_t
        if self.extra_images:
            # The number of full screenshots is only known on this turn.
            zooms = ". ".join(
                f"Image {i} shows {crop.label}" for i, crop in enumerate(self.extra_images, len(frames) + 1)
            )
            self.feedback.append(
                f"Use image {len(frames)} for screen coordinates. "
                f"Zooms from the previous turn use pixel bounds (left, top, right, bottom). {zooms}."
            )
        cursor_px = self._cursor_px(frame)
        a = self.tasks.get(self.note_task_id) if self.note_task_id is not None else self.tasks.active()
        current_line_map: dict[int, str] | None = None
        window_id: tuple | None = None
        elements_full: list[str] | None = None
        elements_diff: list[str] | None = None
        elements_anchor_turn: int | None = None
        using_diff = False
        reanchoring = False
        if table is not None:
            current_line_map = table.line_map(self.space, focused=self._focus_row(table))
            window_id = self._ax_window_identity(table)
            can_diff = (
                turn > 1
                and self._ax_anchor_lines is not None
                and self._ax_anchor_turn is not None
                and self._ax_anchor_user is not None
                and self._ax_anchor_assistant is not None
                and self._ax_anchor_window == window_id
                and (turn - self._ax_anchor_turn) < AX_REANCHOR_TURNS
            )
            if can_diff:
                diff = diff_element_lines(self._ax_anchor_lines, current_line_map)
                if not diff.reanchor:
                    elements_diff = diff.lines
                    elements_anchor_turn = self._ax_anchor_turn
                    using_diff = True
                else:
                    elements_full = list(current_line_map.values())
                    reanchoring = True
            else:
                elements_full = list(current_line_map.values())
                reanchoring = True
        else:
            self._clear_ax_anchor()
        live_hints = self.state_hints()
        field_app = ""
        editor_edit = False
        if (
            self.cfg.app_client
            and not self.cfg.guide
            and getattr(self.gate, "profile", None) == "floor"
            and resolve_platform(self.cfg.platform) == "macos"
        ):
            field_app = (table.app if table else None) or self.frontmost_app() or ""
            editor_edit = field_app in ("Code", "Visual Studio Code") and bool(
                re.search(r"\b(lines?|text)\b", self.task, re.I)
            )
            if editor_edit:
                live_hints.append(
                    "For a document edit, focus the editor group by keyboard (cmd+1 for the first group) "
                    "instead of clicking unlabeled pixels. Verify the file and selection before editing."
                )
            if field_app == "System Settings" or re.search(r"\b(appearance|(?:dark|light) mode)\b", self.task, re.I):
                live_hints.append(
                    "In System Settings, select the named sidebar row directly. Read Appearance for light or "
                    "dark mode. Avoid Help menu search and Return on unseen results."
                )
        parts = dict(
            task=self.task,
            frame=frame,
            turn=turn,
            max_turns=self.cfg.max_turns,
            held=self.executor.held.describe(),
            confirmed=self._planner_history(),
            confirmed_names=self._names_in_history(),
            feedback=self.feedback,
            tasks_summary=self.tasks.summary(),
            notes=self.tasks.notes(a.id) if a and a.status != "done" else [],  # notes(None) includes every task
            transcript=self.transcript,
            cursor_px=cursor_px,
            hints=[*self.hints, *live_hints],
            dry_run=self.cfg.dry_run,
            space=self.space,
            elements=elements_full,
            elements_diff=elements_diff,
            elements_anchor_turn=elements_anchor_turn,
            elements_truncated=bool(table and table.truncated),
            elements_app=table.app if table else None,
            menu_bar=table.menu_bar if table and table.menu_bar else None,
            guide=self.cfg.guide,
            app_notes=self.app_notes.for_app(self.notes_app(), windows=resolve_platform(self.cfg.platform) == "windows")
            if self.app_notes
            else None,
        )
        context = build_context(**parts)
        anchor_context = build_context(**{**parts, "feedback": []}) if (reanchoring and parts["feedback"]) else context
        # Private hints (the user's memory) and per-app notes reach the model but never the run log.
        logged = build_context(
            **{
                **parts,
                # Trace consumers resolve #N within a single turn. A compact
                # planner diff can omit an unchanged row or reuse an old id.
                "elements": list(current_line_map.values()) if current_line_map is not None else None,
                "elements_diff": None,
                "elements_anchor_turn": None,
                "hints": [*(h for h in self.hints if h not in self.private_hints), *live_hints],
                "app_notes": None,
            }
        )
        self.feedback = []
        images = list(frames) + self.extra_images
        self.extra_images = []
        prompt = system_prompt(
            self.space,
            pointer=self.pointer is not None and not self.cfg.guide,
            elements=bool(table),
            guide=self.cfg.guide,
            platform=self.cfg.platform,
            language=self.cfg.language,
            app_client=self.cfg.app_client,
            draw=self.cfg.draw,
            draw_visible=self.cfg.draw_visible,
            named=self.cfg.named_press,
        )
        self._batch = planner_tools.enabled(self.provider, self.cfg.planner_tools, bool(self._escalate_reason))
        self._batch_stop = False
        surface = self._batch_surface() if self._batch else None
        if self._batch:
            prompt += planner_tools.INSTRUCTION
        if using_diff:
            assert self._ax_anchor_user is not None and self._ax_anchor_assistant is not None
            messages = [
                Message("system", prompt),
                Message("user", self._ax_anchor_user),
                Message("assistant", self._ax_anchor_assistant),
                Message("user", context),
            ]
        else:
            messages = [Message("system", prompt), Message("user", context)]
        self.print(
            f"turn {turn}: frame #{frame.seq} age {1000 * (request_t - obs_t):.0f} ms, "
            f"{frame.width}x{frame.height}, {len(frame.jpeg) // 1024} KB -> {self.provider.name}"
        )
        self._log(
            "turn",
            turn=turn,
            frame_seq=frame.seq,
            frame_t=frame.t,
            request_t=request_t,
            context=logged,
            elements=len(table) if table else 0,
            # How long the frame took to grab and to encode, when the capturer
            # measured it (the e2e suite splits a step's observation clock).
            grab_ms=(frame.meta or {}).get("grab_ms"),
            encode_ms=(frame.meta or {}).get("encode_ms"),
        )

        self._turn_request_t = request_t
        self._named_lines.clear()
        parser = LineParser(
            width=frame.width,
            height=frame.height,
            space=self.space,
            elements=table if table else None,
            named=self.cfg.named_press and not self.cfg.guide,
        )
        queue: asyncio.Queue = asyncio.Queue()
        n_cmds = 0
        unfinished = 0  # lines queued or dispatching: a streamed say waits for none
        watchers: list[asyncio.Task] = []
        turn_unsafe_anchor = False

        async def dispatcher() -> None:
            nonlocal unfinished, turn_unsafe_anchor
            pending_type_target: tuple[ElementTable, int, dict] | None = None
            while True:
                item = await queue.get()
                if item is None:
                    return
                cmd, timing, assessment, plan = item
                cand, pending_type_target = pending_type_target, None
                try:
                    if self._hold is not None:
                        await self._hold.wait()  # an overlapped step_done may still end the task
                    if self._batch and (self._batch_stop or self._batch_surface() != surface or self._stopping()):
                        if not self._turn_unrun:
                            self.feedback.append(
                                "The remaining batch steps were skipped. Plan again from the current view."
                            )
                            self._log("batch_stopped", turn=turn, index=timing.index)
                        self._batch_stop = self._turn_unrun = True
                        continue
                    if assessment is None and cand is not None:
                        if cmd.verb == "type" and plain_line(cmd.args["text"]):
                            await self._await_promotion_focus()
                            if self.client_focus() is not None:
                                self._client_stale = False
                        promoted = self._promote_type(cmd, cand)
                        if promoted is not None:
                            self._promoted_from[id(promoted)] = cmd
                            cmd = promoted
                            timing.command = promoted.raw
                    try:
                        if cmd.verb == NAMED_VERB:
                            await self._dispatch_named(cmd, timing, frame)
                        else:
                            await self._dispatch(cmd, timing, frame, assessment, plan)
                    finally:
                        self._promoted_from.pop(id(cmd), None)
                finally:
                    unfinished -= 1
                if self._batch and (
                    self._refused_turn
                    or self._turn_unrun
                    or self._screen_moved
                    or timing.extra.get("verdict") in ("confirm", "deny")
                    or any(timing.extra.get(k) for k in ("skipped", "repeat_skipped", "error", "read_back_stop"))
                ):
                    self._batch_stop = True
                if timing.extra.get("verdict") == "deny" or timing.extra.get("error") == "secure_field":
                    turn_unsafe_anchor = True
                if cmd.verb in ("type", "el_type"):
                    typed_val = str(cmd.args.get("text") or "")
                    el = cmd.args.get("element") if isinstance(cmd.args.get("element"), dict) else None
                    cf = self.client_focus()
                    if (
                        (
                            el is not None
                            and (secure_field(el) or bool(SECRET_FIELD_NAME.search(element_name(el) or "")))
                        )
                        or (cf is not None and secure_field(cf))
                        or (self._focus is not None and secure_field(self._focus))
                        or holds_password(typed_val)
                        or scrub_secrets(typed_val) != typed_val
                    ):
                        turn_unsafe_anchor = True
                if self.killswitch.stopped or timing.extra.get("skipped"):
                    continue  # the lines left in the queue are skipped as interrupted
                if cmd.verb in MUTATING and timing.extra.get("verdict") != "deny":
                    self._turn_mutated = True
                if not self.cfg.dry_run and cmd.verb in MUTATING:
                    w = asyncio.create_task(self._watch_app_response(timing))
                    watchers.append(w)
                    self._watchers.append(w)
                ok = (
                    not self.killswitch.stopped
                    and not self.interrupted.is_set()
                    and not timing.extra.get("skipped")
                    and not timing.extra.get("repeat_skipped")
                    and timing.extra.get("verdict") in ("allow", "confirm")
                    and not timing.extra.get("error")
                )
                pending_type_target = self._type_target_for(cmd) if ok else None

        def lines_after() -> list[Command] | None:
            # The lines queued behind the one dispatching, once the reply has
            # ended (its end marker is queued); None while it still streams.
            items = list(getattr(queue, "_queue", ()))
            if None not in items:
                return None
            return [it[0] for it in items if it is not None]

        def lines_queued() -> tuple[list[Command], bool]:
            items = list(getattr(queue, "_queue", ()))
            return [it[0] for it in items if it is not None], None in items

        self._lines_after = lines_after
        self._lines_queued = lines_queued
        assessments = []
        # A task's first turn: its first press guessed from the table, and
        # that line's risk question asked while the planner writes.
        prefetched = not self._batch and turn == 1 and self._prefetch_first_press(frame, table)
        disp_task = asyncio.create_task(dispatcher())
        replan_task = None
        replan = self.cfg.replan_check if self.cfg.replan_check is not None else not self.cfg.dry_run
        if replan and not self.cfg.guide:
            replan_task = asyncio.create_task(self._replan_watch(request_t))
        tool_args = {"tools": planner_tools.TOOLS} if self._batch else {}
        stream = self.provider.stream(messages, images=images, max_tokens=self.cfg.max_tokens, **tool_args)
        stop_task = asyncio.create_task(self._stop_watch())
        line_start: float | None = None
        stopped = False
        text_parts: list[str] = []

        done_queued = False
        deferred = self._batch  # a line waits for a due focus report: it and the rest plan in the dispatcher
        self._deferred_pending = False
        last_streamed: Command | None = None
        cut = ""
        # A rejected line stops the rest of its reply: the lines after it were
        # written on the assumption that it ran (`type #7 "..."` refused, then
        # `press return` submits what the field already held). They are
        # skipped like lines after `done`; the turn goes on.
        rejected = False
        skipped: list[str] = []
        observe_field = False
        planned_app = field_app

        def field_replan(cmd: Command) -> str:
            # One fresh observation per route and task. Never replay a
            # skipped suffix or split a hold from its release.
            nonlocal planned_app
            if cmd.verb == "open":
                planned_app = cmd.args["text"]
                # Only a planning hint. The gate still needs the actual app
                # and focus from the client after opening a directory.
                if planned_app.casefold() in {"documents", "downloads", "desktop", "home", "home folder"}:
                    planned_app = "Finder"
                return ""
            if self._planned_held or self.gate.held_keys() or self.gate.mouse_held():
                return ""
            previous = last_streamed
            if editor_edit and not n_cmds and cmd.verb == "click" and self._unnamed_point(cmd):
                note = "Plan again. The unnamed click and following lines were skipped. Focus the editor by keyboard."
            elif (
                cmd.verb == "press"
                and chord_keys(cmd.args["keys"]) == {"cmd", "shift", "/"}
                and planned_app == "System Settings"
            ):
                note = "Plan again. Help search and following lines were skipped. Use the settings sidebar."
            elif cmd.verb == "type" and previous and previous.verb == "press":
                chord = chord_keys(previous.args["keys"])
                if planned_app in ("Finder", "Notes") and chord == {"cmd", "f"}:
                    note = "Typing and subsequent lines were skipped. Check the new field and target it by number."
                elif planned_app == "Finder" and chord in ({"cmd", "shift", "n"}, {"cmd", "shift", "g"}):
                    note = (
                        "Typing and subsequent lines were skipped. Verify the new field for the folder name or path "
                        "before typing. Do not repeat the shortcut."
                    )
                elif (
                    is_browser(planned_app) and chord in ADDRESS_BAR_COMBOS["macos"] and re.search(r"\w\.\w", self.task)
                ):
                    note = (
                        "Typing and subsequent lines were skipped. Check the new field and target the address bar "
                        "by number. Do not open another tab."
                    )
                else:
                    return ""
            else:
                return ""
            if (self.task, note) in self._field_replans:
                return ""
            self._field_replans.add((self.task, note))
            return note

        def handle(parsed: list, now: float, ls: float | None) -> None:
            nonlocal n_cmds, done_queued, rejected, unfinished, deferred, last_streamed, observe_field
            pt = getattr(self.provider, "timing", None)
            headers_t = _mono_to_session(self.clock, getattr(pt, "headers_at", None))
            for p in parsed:
                if observe_field:
                    continue
                if done_queued:
                    # `done` ends the turn: lines the model wrote after it never run.
                    self.print(f"ignored after done: {p.raw}")
                    self._log("after_done", turn=turn, raw=p.raw)
                    continue
                if rejected:
                    self.print(f"skipped after a rejected line: {p.raw}")
                    self._log("after_rejected", turn=turn, raw=p.raw)
                    skipped.append(p.raw)
                    continue
                if isinstance(p, Rejected):
                    self.print(f"rejected: {p.raw!r} ({p.reason})")
                    self.feedback.append(f"rejected {p.raw!r}: {p.reason}")
                    if p.raw.split()[:1] == ["copy"] and "W and H" in str(p.reason) and "copy" not in self._verb_told:
                        self._verb_told.add("copy")
                        self.feedback.append(COPY_SELECTION_NOTE.format(mod=self._shortcut_mod()))
                    self._log("rejected", raw=p.raw, reason=p.reason)
                    self._turn_refused[" ".join(p.raw.split())[:120]] = str(p.reason)[:120]
                    rejected = True
                    continue
                note = field_replan(p) if field_app else ""
                if note:
                    observe_field = True
                    self._turn_unrun = True
                    self.feedback.append(note)
                    continue
                n_cmds += 1
                self._turn_commands = n_cmds  # a line went to the dispatcher: this turn is never planned again
                t = ActionTiming(
                    turn=turn,
                    index=n_cmds,
                    command=p.raw,
                    frame_t=obs_t,
                    request_t=request_t,
                    headers_t=headers_t,
                    line_start_t=ls if ls is not None else now,
                    line_done_t=now,
                )
                self.print(f"cmd {turn}.{n_cmds}  {p.raw}")
                context = f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}"
                if p.verb == NAMED_VERB:
                    # Found when it runs, on the screen as it is then: it and
                    # every line after it plan in the dispatcher, in order.
                    last_streamed = p
                    deferred = True
                    self._deferred_pending = True
                    unfinished += 1
                    queue.put_nowait((p, t, None, None))
                    continue
                # An immediately following bare `type` may be promoted to `type #N`
                # into the field the previous line targeted: wait for that line to
                # gate and run before planning it.
                promote = (
                    not deferred
                    and p.verb == "type"
                    and plain_line(p.args["text"])
                    and last_streamed is not None
                    and last_streamed.verb in ("click", "el_press", "el_focus")
                    and self.cfg.background
                    and not self.cfg.guide
                    and resolve_platform(self.cfg.platform) == "macos"
                    and self.table is not None
                )
                last_streamed = p
                if promote or deferred or (not self._client_stale and self.needs_focus(p) and self.focus_due()):
                    # A focus report for the last line that ran is on its way:
                    # the dispatcher waits for it briefly (await_focus), then
                    # plans and assesses this line, and every line after it in
                    # order. Only when assess runs changes, never what it decides.
                    deferred = True
                    self._deferred_pending = True
                    unfinished += 1
                    queue.put_nowait((p, t, None, None))
                    if p.verb == "done":
                        done_queued = True  # lines after done are ignored, as when nothing waits
                    continue
                plan = self._plan(p)
                if len(self._assess_context) > 256:  # lines assessed and never dispatched
                    self._assess_context.clear()
                self._assess_context[id(p)] = context
                assessment = asyncio.create_task(self.gate.assess(p, frame, context, **plan))
                assessment.add_done_callback(self._note_held_confirm)
                assessments.append(assessment)
                unfinished += 1
                queue.put_nowait((p, t, assessment, plan))
                if p.verb == "done":
                    done_queued = True

        guard = StreamGuard()
        streamed_say: str | None = None  # the words of the say line streaming now, as last shown
        streamed_any = False  # this reply showed a say line's words before the line was complete
        streamed_at = 0.0  # time.monotonic() of the last words shown
        try:
            while (raw_chunk := await self._next_chunk(stream)) is not None:
                now = self.clock.now()
                if self.killswitch.stopped or self.interrupted.is_set():
                    stopped = True
                    break
                # Each part of the reply once, in order: a repeated or
                # reordered chunk, or a retried reply, never runs a line twice.
                if self._batch and not isinstance(raw_chunk, planner_tools.Batch):
                    raise ProviderError("Expected a native planner call")
                chunk = guard.feed(raw_chunk)
                if guard.diverged is not None:
                    self.print(f"reply not trusted: {guard.diverged}; stopping this turn")
                    self._log("stream_diverged", turn=turn, why=guard.diverged)
                    self.feedback.append(
                        "Your reply started over with different lines after some had already run. "
                        "Look at the new screenshot and plan from there."
                    )
                    stopped = True
                    break
                if not chunk:
                    continue
                text_parts.append(chunk)
                if line_start is None and chunk.strip():
                    line_start = now
                if "\n" in chunk:
                    parsed = parser.feed(chunk)
                    if self._batch and (
                        len(parsed) != chunk.count("\n")
                        or parser.buffer
                        or any(
                            not isinstance(p, Command)
                            or (p.verb == "done" and not isinstance(raw_chunk, planner_tools.Finish))
                            for p in parsed
                        )
                    ):
                        raise ProviderError("Invalid command in planner batch")
                    handle(parsed, now, line_start)
                    line_start = now if parser.buffer.strip() else None
                    if streamed_say is not None:
                        # The streamed line is complete. Run as a say line,
                        # it replaces its words when it runs; read as anything
                        # else (rejected, prose), its words go now.
                        first = parsed[0] if parsed else None
                        if not (isinstance(first, Command) and first.verb == "say"):
                            self.say_stream.withdraw()
                        streamed_say = None
                else:
                    parser.feed(chunk)
                if self.say_stream is not None and parser.buffer.strip():
                    # A say line still streaming shows its words at once, but
                    # only when it is the next line to run (every line before
                    # it in this reply has run) and nothing has ended the
                    # reply: the words come in the same order and in the same
                    # cases as the complete line would. Its complete line
                    # still runs as before and replaces them.
                    words = (
                        say_so_far(parser.buffer, parser)
                        if not (unfinished or done_queued or rejected or self._refused_turn)
                        and self._hold is None  # an overlapped step_done may still end the task
                        and not self._stopping()
                        else None
                    )
                    # The first words at once, then at most one update per
                    # SAY_STREAM_GAP_S: the card types on slower than a model
                    # writes, so more would only cost the stream time.
                    if (
                        words is not None
                        and words != streamed_say
                        and (streamed_say is None or time.monotonic() - streamed_at >= SAY_STREAM_GAP_S)
                    ):
                        streamed_say, streamed_at = words, time.monotonic()
                        streamed_any = True
                        await self.say_stream.partial(words)
            else:
                if guard.missing:
                    # A gap that was never filled: the lines after it never run.
                    self.print(f"reply incomplete: {guard.missing} chunk(s) arrived after a gap that never filled")
                    self._log("stream_gap", turn=turn, waiting=guard.missing)
                    self.feedback.append("Part of your reply was lost in transit; the lines after it did not run.")
                elif not guard.text.strip() and not self._stopping():
                    # A stream of role or usage events can end normally. Sending
                    # the screen again with command feedback would waste a turn.
                    raise ProviderError("the planner returned no text")
                elif getattr(getattr(self.provider, "timing", None), "truncated", False) and parser.buffer.strip():
                    # The reply stopped at the token limit in the middle of a
                    # line: `click 640 300` cut to `click 640 3` is a valid
                    # command the model never meant. The finished lines ran.
                    cut = parser.buffer.strip()
                    parser.buffer = ""
                    self.print(f"reply cut at the token limit: {cut[:80]!r} did not run")
                    self._log("reply_cut", turn=turn, raw=cut)
                    self.feedback.append(
                        f"Your reply was cut off at the token limit, so its last line {cut[:80]!r} did not run. "
                        "Resend that command, and keep replies shorter."
                    )
                else:
                    handle(parser.flush(), self.clock.now(), line_start)
            queue.put_nowait(None)
            await disp_task
        except (asyncio.CancelledError, Exception) as exc:
            if isinstance(exc, Exception):
                # The dispatcher re-raises its own failures here too; only the
                # stream's are the model's.
                failed = disp_task.done() and not disp_task.cancelled() and disp_task.exception() is exc
                self._model_failed = not failed
                detail = error_text(exc, limit=500)
                self.print(f"provider error: {detail[:300]}")
                self._log("provider_error", error=detail)
            children = [disp_task, *assessments, *watchers]
            for child in children:
                child.cancel()
            await asyncio.gather(*children, return_exceptions=True)
            stopped = True  # close the model stream below
            raise
        finally:
            if streamed_any and self.say_stream is not None:
                # Every line of this reply has run or never will: words shown
                # for a say line that did not run go away (a no-op after it ran).
                self.say_stream.withdraw()
            self._lines_after = no_remaining_lines
            self._lines_queued = _empty_queue
            stop_task.cancel()
            if replan_task:
                replan_task.cancel()
            if prefetched:
                self.gate.drop_prefetched()  # a guess no line of this reply used
            aclose = getattr(stream, "aclose", None)
            if stopped and aclose:
                try:
                    await aclose()
                except Exception:
                    pass
        pt = getattr(self.provider, "timing", None)
        ttft = None
        if pt is not None and pt.first_token_at is not None:
            ttft = (pt.first_token_at - pt.request_start) * 1000
        reply_text = "".join(text_parts)
        unsafe_anchor = (
            turn_unsafe_anchor
            or rejected
            or (self._batch and self._batch_stop)
            or self._refused_turn
            or bool(self._turn_refused)
            or holds_password(reply_text)
            or scrub_secrets(reply_text) != reply_text
        )
        if reanchoring:
            safe_reply = redact_value(scrub_typed(reply_text.strip())) if reply_text.strip() else ""
            if not stopped and not unsafe_anchor and table is not None and current_line_map is not None and safe_reply:
                self._ax_anchor_lines = current_line_map
                self._ax_anchor_turn = turn
                self._ax_anchor_window = window_id
                self._ax_anchor_user = anchor_context
                self._ax_anchor_assistant = safe_reply
            else:
                self._clear_ax_anchor()
        elif unsafe_anchor:
            self._clear_ax_anchor()
        cached_tokens = getattr(pt, "cached_tokens", None)
        cache_creation_tokens = getattr(pt, "cache_creation_tokens", None)
        usd, billing = activity.cost(activity.split_name(self.provider.name)[0], pt)
        self._log(
            "turn_done",
            turn=turn,
            planner_model=self.provider.name,
            planner_tools=self._batch,
            escalate_reason=self._escalate_reason or None,
            escalate_model=self.provider.name if self._escalate_reason else None,
            cost_usd=usd,
            billing=billing,
            commands=n_cmds,
            text=reply_text,
            prose=parser.prose[-5:],
            ttft_ms=ttft,
            input_tokens=getattr(pt, "input_tokens", None),
            output_tokens=getattr(pt, "output_tokens", None),
            cached_tokens=cached_tokens,
            cache_read_input_tokens=cached_tokens,
            cache_creation_input_tokens=cache_creation_tokens,
            repeated_chunks=guard.repeats,
            reordered_chunks=guard.reordered,
            restarts=guard.restarts,
        )
        self._reply_prose.append(list(parser.prose[-5:]))
        await self.model_called(turn=turn, timing=pt, images=len(images))
        if skipped:
            shown = "; ".join(repr(raw[:80]) for raw in skipped[:5]) + ("; ..." if len(skipped) > 5 else "")
            self.feedback.append(
                f"The {len(skipped)} line(s) after the rejected line did not run: {shown}. "
                "Look at the new screenshot and plan from there."
            )
        if n_cmds == 0 and not cut and not skipped and not stopped:
            self.feedback.extend(self._no_such_command(parser.prose))
            self.feedback.append("Your last reply had no valid command lines. Reply with commands only.")
            if parser.prose:
                self.print(f"model prose (ignored): {parser.prose[-1][:160]!r}")
        # App-response watchers keep running into the next turn: they only
        # fill in clocks, and the loop waits for the screen to react itself.
        # The dispatcher may have stopped after the provider's last chunk.
        return n_cmds, stopped or self.killswitch.stopped

    def _prefetch_first_press(self, frame: Frame, table) -> bool:
        """Guess the first press of this reply (first_press.py) and have the
        gate ask its risk question now, as it would ask it for that line:
        only for a line the gate would ask the decider about. True when it
        asked."""
        if table is None or self.cfg.guide or not hasattr(self.gate, "prefetch_risk"):
            return False
        n = first_press.guess(self.task, first_press.candidates(table))
        if n is None:
            return False
        cmd = parse_line(f"press #{n}", width=frame.width, height=frame.height, elements=table)
        held = frozenset(self._planned_held)
        context = f"Task: {self.task}\nRecent: {'; '.join(self.confirmed[-4:])}"
        gate = self.gate
        if (
            not isinstance(cmd, Command)
            or gate.rule_check(cmd, held) is not None
            or gate.always_ask(cmd, "", (), context, list(table.elements.values()))
            or not gate.needs_risk_check(cmd, held)
            or gate.fast_allow(
                cmd,
                held,
                context=context,
                app=self._plan_app,
                screen=list(table.elements.values()),
                stale=table.frame_seq < frame.seq,
            )
            is not None
        ):
            return False
        gate.prefetch_risk(cmd, frame, context)
        return True

    def _plan_so_far(self) -> str:
        """needs_replan's "Plan so far": the last lines that ran, or the task.
        The decider may be an outside service, so typed secrets go as their
        placeholders (typed_text.scrub_secrets)."""
        return scrub_secrets("; ".join(self.confirmed[-6:])) or self.task

    def _asked(self) -> bool:
        """This turn said something and did nothing else: no action, no wait,
        no pointing or inspecting, no done."""
        return "say" in self._turn_verbs and self._turn_verbs <= {"say", "note", "task"}

    def _opened_again(self, cmd: Command) -> float | None:
        """Seconds since this `open` line's address opened, when that open
        was the last acting line that ran and it is under OPEN_AGAIN_S; None
        otherwise (an app name, another address, another line ran since, or
        long enough ago). Dry run opens nothing, so it never skips."""
        text = cmd.args.get("text", "")
        if self.cfg.dry_run or not isinstance(text, str) or not SCHEME.match(text.strip()):
            return None
        if self._last_open_url is None or self._last_open_url[0] != open_address(text):
            return None
        at = self._last_open_url[1]
        ago = self.clock.now() - at
        return ago if 0 <= ago < OPEN_AGAIN_S else None

    def _reload_first(self) -> bool:
        """True once per task, with feedback to reload, when this turn gives
        up on a browser page that may only have failed to load: it ran no
        action, it asked the user or said done, its words name a failed load
        or an error page, the app in front now is a browser, and no reload
        key ran in this task. A person reloads before asking; the model asked
        the user to reload instead. Never on a page about money: a failed
        payment shows the same "something went wrong", and reloading it makes
        the browser offer to send the form again, behind a Continue button
        with no charge word on it."""
        if self._reload_told or self._reloaded or self.cfg.guide or self.cfg.dry_run or self._turn_actions:
            return False
        if self._done_summary is None and not self._asked():
            return False
        words = " ".join([*self.said[self._turn_said_from :], self._done_summary or ""])
        if not PAGE_FAILED.search(words):
            return False
        # The app in front now: this turn's table names it, else a client
        # report newer than the last line that moved focus. Never the client
        # state from when the task began.
        front = (self.table.app if self.table else None) or self.fresh_front()
        if not is_browser(front):
            return False
        table_text = " ".join(self.table.lines(limit=len(self.table))) if self.table else ""
        if money_words(words) or money_words(table_text):
            self._log("reload_first_skipped", reason="money words on the page")
            return False
        self._reload_told = True
        keys = "cmd+r" if resolve_platform(self.cfg.platform) == "macos" else "ctrl+r"
        self.feedback.append(RELOAD_FIRST.format(keys=keys))
        self.print("gave up on a page that may only have failed to load: one more turn to reload it")
        self._log("reload_first", turn=self._turn_no)
        return True

    def _first_live_action(self, cmd: Command) -> bool:
        """`cmd` is the first acting line of this planned turn that was not
        skipped as an open of the app in front: nothing this reply ran can
        have changed the screen since the turn's table was read."""
        acts = self._turn_actions
        return (
            self._turn_no >= 1 and bool(acts) and acts[-1] == cmd.as_written and len(acts) - self._front_open_skips == 1
        )

    def _already_shown(self, cmd: Command) -> str | None:
        """Feedback when this key line's result is already on screen in this
        turn's table, so it is not run: Cmd+S while the Save sheet is open,
        and Finder's Cmd+Shift+N while an untitled folder is listed. None
        otherwise (another key, no table, a line before it ran, Guide, Dry
        run, Background, not macOS)."""
        if cmd.verb != "press" or self.cfg.dry_run or self.cfg.guide or self.cfg.background:
            return None
        if resolve_platform(self.cfg.platform) != "macos" or not self._first_live_action(cmd):
            return None
        keys = frozenset(cmd.args.get("keys", ()))
        table = self.table
        if table is None or keys not in (frozenset({"cmd", "s"}), frozenset({"cmd", "shift", "n"})):
            return None
        rows = list(table.elements.items())
        if keys == frozenset({"cmd", "s"}):
            sheet = [(n, el) for n, el in rows if el.get("layer") == "sheet"]
            save = next((n for n, el in sheet if element_role(el) == "button" and element_name(el) == "Save"), None)
            field = next((n for n, el in sheet if element_role(el) in ("textfield", "combobox")), None)
            if save is None or field is None:
                return None
            return SAVE_SHEET_OPEN.format(line=cmd.as_written, where=f"its name field is #{field}, Save is #{save}")
        if not names_app("Finder", table.app or ""):
            return None
        for n, el in rows:
            name = (el.get("value") if isinstance(el.get("value"), str) else "") or element_name(el)
            if UNTITLED_FOLDER.match(name.strip()):
                return NEW_FOLDER_SHOWN.format(line=cmd.as_written, name=name.strip(), where=f"#{n}")
        return None

    def _sent_with_typed_subject(self) -> str | None:
        """mail_subject.DONE_REFUSED when a send ran in this task and typed
        text of this task went into a reply's or forward's kept Subject field
        (mail_subject.typed_into_subject); None otherwise."""
        if not self._sent:
            return None
        rec = table_proof.record_for(self)
        if not rec.same_task(self.task or ""):
            return None
        el = mail_subject.typed_into_subject(list(rec.lines), self.task or "")
        if el is None:
            return None
        n = next(
            (k for k, row in (self.table.elements.items() if self.table else []) if mail_subject.is_subject(row)),
            "N",
        )
        return mail_subject.DONE_REFUSED.format(n=n)

    def _subject_kept(self, cmd: Command) -> str | None:
        """mail_subject.REFUSED when this type line would go into the Subject
        field of a reply or forward that already holds its subject, in a task
        that names no subject; None otherwise. The field is the line's own
        element (type #N) or the one the last focus line of this task named."""
        if cmd.verb not in ("type", "el_type") or self.cfg.dry_run:
            return None
        rec = table_proof.record_for(self)
        lines = list(rec.lines) if rec.same_task(self.task or "") else []
        el = mail_subject.typing_into(cmd.verb, cmd.args.get("element"), lines)
        if not mail_subject.kept_subject(el, self.task or ""):
            return None
        n = next((k for k, row in (self.table.elements.items() if self.table else []) if row is el), None)
        if n is None and self.table is not None:
            n = next((k for k, row in self.table.elements.items() if mail_subject.is_subject(row)), None)
        body = None
        if self.table is not None:
            body = next(
                (
                    k
                    for k, row in self.table.elements.items()
                    if row.get("role") in ("AXTextArea", "textarea") and not mail_subject.is_subject(row)
                ),
                None,
            )
        how = (
            f'write type #{body} "..." (the message body)'
            if body is not None
            else (f"focus #{n} (the Subject field) and press tab, then type the message")
        )
        return mail_subject.REFUSED.format(line=cmd.as_written, n=n if n is not None else "N", how=how)

    def _note_typing_target(self, cmd: Command) -> None:
        """After a line passed the quick event guard: the field a later bare
        `type` of this reply goes into (_turn_field). A `#N` line sets its
        element; typing keeps it; any other line that may move focus clears
        it (unknown, never guessed)."""
        if cmd.verb in ELEMENT_VERBS:
            el = cmd.args.get("element")
            self._turn_field, self._turn_field_set = (el if isinstance(el, dict) else None), True
        elif cmd.verb != "type" and moves_focus(cmd):
            self._turn_field, self._turn_field_set = None, True

    def _calendar_escape(self, cmd: Command) -> str | None:
        """NEW_EVENT_KEY_REFUSED for `press escape` while Calendar's new event
        popover (its Event / Reminder switch) is listed in this turn's table
        or the newest one: the key would throw the event away. When it runs
        in Calendar after this reply typed or pressed Return there (the
        popover may have opened since the table was read), the done after it
        is refused instead (done_state.EVENT_CLOSED_UNSAVED). None otherwise.
        Any other line that runs clears that mark."""
        if cmd.verb != "press" or frozenset(k.casefold() for k in cmd.args.get("keys", ())) != {"escape"}:
            if cmd.verb in MUTATING:
                self._event_closed_by_key = False
                if cmd.verb in ("type", "el_type") or (
                    cmd.verb == "press" and frozenset(cmd.args.get("keys", ())) == {"return"}
                ):
                    self._turn_event_input = True
            return None
        if self.cfg.dry_run or resolve_platform(self.cfg.platform) != "macos":
            return None
        tables = [self.table]
        if self.elements is not None and (frame := self.ring.newest()) is not None:
            tables.append(self.elements.for_frame(frame.width, frame.height))
        tables = [t for t in tables if t is not None and names_app("Calendar", t.app or "")]
        if not tables:
            return None
        if any(done_state.new_event_popover(list(t.elements.values())) for t in tables):
            return NEW_EVENT_KEY_REFUSED
        if self._turn_event_input:
            self._event_closed_by_key = True
        return None

    def _typing_target(self) -> dict | None:
        """The element a bare `type` goes into, when the brain knows it: the
        one the last `#N` line of this reply targeted, or before any such
        line the row this turn's table marks focused. None otherwise."""
        if self._turn_field_set:
            return self._turn_field
        table = self.table
        if table is None:
            return None
        n = self._focus_row(table)
        return table.elements.get(n) if n is not None else None

    def _quick_event_length(self, cmd: Command) -> str | None:
        """Feedback when `type #N`, or a bare `type` into the field the reply
        just pressed or focused (_typing_target), puts a length ("for 30
        minutes") into Calendar's quick event field, so it is not run: the
        field keeps the length in the event's title. None otherwise (another
        field or verb, no length, Dry run, not macOS). calendar-002: `press
        #3` on the field, then a bare type with the length, made "Coffee with
        Sam for 30 minutes"."""
        if cmd.verb not in ("el_type", "type") or self.cfg.dry_run or resolve_platform(self.cfg.platform) != "macos":
            return None
        el = cmd.args.get("element") if cmd.verb == "el_type" else self._typing_target()
        text = cmd.args.get("text")
        if not isinstance(el, dict) or not isinstance(text, str):
            return None
        if el.get("id") not in QUICK_EVENT_IDS and element_name(el).strip() != "New Quick Event":
            return None
        m = done_state.EVENT_LENGTH.search(text)
        if m is None:
            return None
        example = " ".join(done_state.EVENT_LENGTH.sub("", text).split())
        return QUICK_EVENT_REFUSED.format(line=cmd.as_written, length=m.group().strip(), example=example)

    def _settings_pane_hint(self, cmd: Command) -> str | None:
        """After `open "Name"` was not found on macOS, when Name is a System
        Settings pane: the way there in the app, with the sidebar row's
        number when this turn's table lists a row of that name."""
        text = cmd.args.get("text", "")
        if not isinstance(text, str) or resolve_platform(self.cfg.platform) != "macos":
            return None
        name = " ".join(text.split())
        if name.casefold() not in SETTINGS_PANES:
            return None
        row = ""
        if self.table is not None:
            for n, el in self.table.elements.items():
                shown = (el.get("value") if isinstance(el.get("value"), str) else "") or element_name(el)
                if shown.strip().casefold() == name.casefold():
                    row = f" (#{n} in this list)"
                    break
        hint = SETTINGS_PANE_HINT.format(name=name, row=row)
        if not row and (missing := settings_pane_unlisted(self.table, name)) is not None:
            hint += " " + missing
        return hint

    def _home_folder_hint(self, cmd: Command) -> str | None:
        """After `open "Name"` was not found: the home folder's path for it,
        when ~/Name is a folder. Only in a local session (no app client): the
        brain then runs on the machine it acts on. With a client connected,
        the brain may be on another host, whose home folder would be the wrong
        one and whose folder names are not the user's to see."""
        text = cmd.args.get("text", "")
        if not isinstance(text, str) or self.cfg.app_client or resolve_platform(self.cfg.platform) != "macos":
            return None
        name = text.strip()
        if not name or "/" in name or name.startswith(("~", ".")) or SCHEME.match(name):
            return None
        try:
            if not (Path.home() / name).is_dir():
                return None
        except (OSError, RuntimeError):
            return None
        return HOME_FOLDER_HINT.format(name=name)

    def _already_in_front(self, cmd: Command) -> str | None:
        """The app's name when this `open "App"` line asks for the app that is
        already in front with a window, else None. The proof is this turn's
        element table: the client reads it from the app in front when the
        whole screen is shared, and names that app (a client bound to one app
        names none). Only for the first acting line of a planned turn, so no
        line of this reply has moved the front since the table was read, and
        only with rows listed: an app in front with no window open gets a new
        one from `open`. Not in Background mode (open never brings an app
        forward there), Guide or a dry run."""
        if self.cfg.dry_run or self.cfg.guide or self.cfg.background or self._turn_no < 1:
            return None
        text = cmd.args.get("text", "")
        if not isinstance(text, str) or SCHEME.match(text.strip()) or "/" in text or text.strip().startswith("~"):
            return None
        table = self.table
        if table is None or not table.app or len(table) < FRONT_TABLE_ROWS:
            return None
        if self._turn_actions != [cmd.as_written]:
            return None
        if " ".join(table.app.lower().removesuffix(".exe").split()) in DESKTOP_SHELLS:
            return None
        return table.app if names_app(text, table.app) else None

    def _repeats(self, cmd: Command) -> bool:
        """Record an action line; True when it should not run: the last two
        turns ran these same actions and this turn is starting a third copy."""
        i = len(self._turn_actions)
        self._turn_actions.append(self._action_entry(cmd))
        self._turn_action_verbs.append(cmd.verb)
        self._turn_keys.append((self._line_key(cmd), cmd.verb))
        if cmd.verb in ("type", "el_type"):  # parsed: `write` and `type"x"` count too
            self._turn_typed = True
            text = cmd.args.get("text", "")
            self._turn_typed_texts.append(text)
            self._turn_submits = has_line_break(text) or "\t" in text or "\x19" in text
            self._turn_entered = has_line_break(text)
        elif self._turn_typed and cmd.verb == "press" and (RETURN_KEYS | {"tab"}) & set(cmd.args.get("keys", ())):
            self._turn_submits = True
            self._turn_entered = bool(RETURN_KEYS & set(cmd.args.get("keys", ())))
        if cmd.verb == "press" and self._opens_app_search(cmd):
            self._turn_launches = True
        if self._repeat_streak < 1:
            return False
        # One more copy of the line skipped just before it is part of the same
        # third attempt, even past the end of the last turn's actions: with the
        # in-reply cap (SAME_LINE_LIMIT) the last turn recorded only the copies
        # up to the cap, and the copies after them must not run a new batch.
        return self._turn_actions == self._prev_actions[: i + 1] or self._repeat_tail == self._turn_actions[i]

    def _action_entry(self, cmd: Command) -> str:
        """An action line as the repeat guards record it: the line, and for a
        `hold mouse` the point it presses at. Strokes written alike but started
        at different points are different actions, even when a thin stroke
        leaves the screen change count flat (public #3577); one started at the
        same point again still is the same action."""
        if cmd.verb == "hold" and cmd.args.get("key") == "mouse" and self._posted_pointer is not None:
            x, y = self._posted_pointer
            return f"{cmd.as_written} (pressed at {x} {y})"
        return cmd.as_written

    def _same_line_stuck(self, cmd: Command) -> bool:
        """True when `cmd` is one more copy of the action line this reply has
        run SAME_LINE_LIMIT times in a row while the screen showed no change
        for SAME_LINE_QUIET_S. A different action line starts a new count; a
        changed frame resets it, so a click that keeps changing the screen (a
        stepper's "+", a game move) runs every time. Dry run and Guide act on
        nothing, and routine steps and instant commands (no model turn) are
        not a model repeating itself, so they never skip here."""
        if self.cfg.dry_run or self.cfg.guide or self._turn_no < 1:
            return False
        changes = getattr(self.ring, "changes", None)
        now = self.clock.now()
        if cmd.as_written != self._same_line or changes != self._same_changes:
            self._same_line, self._same_changes, self._same_since = cmd.as_written, changes, now
            self._same_count = 0
        if self._same_count >= SAME_LINE_LIMIT and now - self._same_since >= SAME_LINE_QUIET_S:
            return True
        self._same_count += 1
        return False

    def _insert_place(self) -> tuple[str | None, str | None]:
        """Where an insert lands, as far as the brain can tell: the app the
        client reports in front, and the app this turn's element table was
        read from (None: unknown)."""
        table = self.table
        return self.frontmost_app(), (table.app or None) if table is not None else None

    def _note_insert(self, cmd: Command, res: ExecResult) -> None:
        """Remember a multiline insert that succeeded (`type`, `write`,
        `el_type`, a promoted `type #N`); forget it when any other line ran.
        A wait moves no focus and types nothing, so it keeps it. Not in a dry
        run or Guide (nothing was typed) or a routine step (no model turn)."""
        if cmd.verb in ("wait", "wait_for", "wait_gone"):
            return
        self._last_insert = None
        if self.cfg.dry_run or self.cfg.guide or self._turn_no < 1 or res.error is not None:
            return
        text = cmd.args.get("text") if cmd.verb in ("type", "el_type") else None
        if isinstance(text, str) and is_multiline_insert(text):
            self._last_insert = (self._turn_no, text, *self._insert_place())

    def _skips_inserted(self, cmd: Command) -> bool:
        """True when `cmd` types the multiline text a past turn typed last,
        with no line run since: the planner, reading a screen where the text
        may run below the view, writes the same insert again and it would be
        in the document twice (public #3658). Both copies would be confirmed.
        A click, a key, an open or a scroll in between (any line that ran)
        forgets the insert, so the same text can go into another field; so
        does another app coming to the front. Only a later turn's copy: two
        copies in one reply are left to the other repeat guards."""
        last = self._last_insert
        if last is None or cmd.verb not in ("type", "el_type") or self._releasing:
            return False
        if self.cfg.dry_run or self.cfg.guide or self._turn_no <= last[0]:
            return False
        if any(a is not None and b is not None and a != b for a, b in zip(last[2:], self._insert_place())):
            self._last_insert = None  # another app is in front: the text is not in it
            return False
        return cmd.args.get("text") == last[1]

    def _repeats_typing(self) -> bool:
        """This turn types exactly what the last turn that acted typed, with
        the same actions around it. A field that keeps its text holds it once
        more after each copy, so the screen changes: that is no progress, and
        no reason to believe a done (public #1313). Typing that leaves the
        field with Return or Tab (typed or pressed) is not appended to: an
        installer's "y" then Return, or N/A then Tab in field after field of a
        form, is progress when the screen moves."""
        return self._turn_typed and not self._turn_submits and self._turn_actions == self._prev_actions

    def _end_window(self) -> tuple[Window, str] | None:
        """The window in front and its title, read now, at the end of a turn
        (live CLI with window readers only; None otherwise, in a dry run, or
        when either cannot be read or the title is empty)."""
        if self.cfg.dry_run or not self._windows_on():
            return None
        return self._front_window_titled()

    def _same_text_typed(self) -> bool:
        """This turn typed the same texts, in the same order, as the last turn
        that acted, whatever the lines around them say."""
        return bool(self._turn_typed_texts) and self._turn_typed_texts == self._prev_typed_texts

    def _opens_app_search(self, cmd: Command) -> bool:
        """`cmd` presses the app search shortcut of this platform (Start,
        Spotlight, the GNOME or KDE launcher). The search drawing itself, and
        the window the Return after it opens, change the screen every time,
        so a turn that launches cannot use a changed screen as a sign of
        progress (public #2997: Start, "Calculator", Return in every turn,
        one more Calculator window each time). Any error is no: the turn is
        then judged as before."""
        try:
            if self.gate.held:
                return False  # another chord than the line says
            platform = resolve_platform(self.cfg.platform)
            if chord_keys(cmd.args.get("keys", ())) not in APP_SEARCH_COMBOS.get(platform, ()):
                return False
            return platform != "linux" or linux_desktop_has_launcher()
        except Exception:
            return False

    def _starts_windows_search(self, cmd: Command) -> bool:
        """`cmd` presses a Start key on Windows (win, win+s, ctrl+esc): the
        Start search opens, but not at once (public #3045)."""
        if cmd.verb != "press" or self.cfg.dry_run:
            return False
        try:
            return resolve_platform(self.cfg.platform) == "windows" and self._opens_app_search(cmd)
        except Exception:
            return False

    @staticmethod
    def _key_line(cmd: Command) -> bool:
        """A line whose keys go wherever keyboard focus is: typing, a key
        press, or holding a key (not the mouse button)."""
        if cmd.verb in ("type", "press"):
            return True
        return cmd.verb == "hold" and cmd.args.get("key") != "mouse"

    def _start_in_front(self, fresh: bool = False) -> bool:
        """The client reports the Start search (SearchHost, Start) in front.
        `fresh`: only from a report read after the last line that moved
        focus (`fresh_front`)."""
        try:
            front = self.fresh_front() if fresh else self.frontmost_app()
            return isinstance(front, str) and bool(APP_SEARCH_APPS["windows"].search(front.strip()))
        except Exception:
            return False

    async def _start_open_now(self) -> bool:
        """Right before a Start-key line: Start or its search is in front, so
        the key would close it (public #2912). Read now: a client report read
        after the last line that moved focus names it (an older one may
        predate a Return that closed Start), or the CLI's own front reader
        sees a Start search window (`transient_front` "search"). Unknown is
        no: the key goes out as before."""
        if self._start_in_front(fresh=True):
            return True
        if self.front_app is None:
            return False
        try:
            return await asyncio.to_thread(self._front_kind) == "search"
        except Exception:
            return False

    async def _hold_for_start(self, cmd: Command) -> None:
        """Right after a Start-key line, hold the next key line until Start
        shows: a changed frame since the Start key, or the Start search in
        front; at most START_HOLD_S after the Start key. Any other action
        line ends the hold: a click picks its own target. Only a wait, a
        drawing or a line that does nothing on screen keeps it for the next
        key line. The line is sent after the cap either way; what it reached
        is judged as before."""
        pending = self._start_key
        if pending is None:
            return
        if not self._key_line(cmd):
            if cmd.verb in MUTATING:
                self._start_key = None
            return
        self._start_key = None
        sent, changes0 = pending
        loop_ = asyncio.get_running_loop()
        deadline = sent + START_HOLD_S

        def shows() -> bool:
            return getattr(self.ring, "changes", 0) > changes0 or self._start_in_front()

        seen = shows()
        while not seen and not self._stopping() and (left := deadline - loop_.time()) > 0:
            await asyncio.sleep(min(START_HOLD_POLL_S, left))
            seen = shows()
        self._log("start_hold", line=cmd.verb, ms=round((loop_.time() - sent) * 1000), seen=seen)

    def _chat_context(self) -> bool:
        """Return or a Send button here may send a message: the app is a chat
        or mail app, or the task is about sending one (unless every known app
        is a built-in non-messaging app such as Notes, Finder, Calendar or
        TextEdit)."""
        apps = [
            a.strip()
            for a in (self.notes_app(), self.frontmost_app(), self._opened)
            if isinstance(a, str) and a.strip()
        ]
        if any(CHAT_APPS.search(a) for a in apps):
            return True
        if apps and all(a.lower() in NON_CHAT_APPS for a in apps):
            return False
        return bool(SEND_TASK.search(getattr(self, "task", "") or ""))

    def _opener_after(self, cmd: Command) -> str:
        """After this line ran, keys may go to the app search ("app") or a
        browser's address bar ("address"): its shortcut was pressed, and
        nothing but typing, picking a result or editing the text came since.
        The shortcut again closes the app search. In a chat app cmd+l is no
        address bar, and with no app known it may be one. On Linux, Super
        opens an app search only on GNOME and KDE. The key alone does not
        show it opened: `_opener_seen` still has to. Fails closed: when it
        cannot tell (an unknown platform or desktop, an app that cannot be
        read, any error), it says "", so the next Return counts as a send."""
        try:
            return self._opener_check(cmd)
        except Exception:
            return ""

    def _opener_check(self, cmd: Command) -> str:
        v, a = cmd.verb, cmd.args
        if v == "type":
            keeps = not has_line_break(a["text"]) and leaves_field_at(a["text"]) < 0
            return self._in_opener if keeps else ""
        if v != "press":
            return self._in_opener if v not in MUTATING else ""
        platform = resolve_platform(self.cfg.platform)
        keys = chord_keys(a["keys"])
        if self.gate.held:
            return ""  # another chord than the line says
        if keys in APP_SEARCH_COMBOS.get(platform, ()):
            if platform == "linux" and not linux_desktop_has_launcher():
                return ""
            return "" if self._in_opener else "app"
        if keys in ADDRESS_BAR_COMBOS.get(platform, ()):
            apps = [
                app for app in (self.notes_app(), self.frontmost_app(), self._opened) if isinstance(app, str) and app
            ]
            return "address" if apps and not any(CHAT_APPS.search(app) for app in apps) else ""
        return self._in_opener if (keys <= OPENER_KEYS or keys in OPENER_COMBOS) else ""

    def _opener_seen(self, focused: list[dict]) -> bool:
        """Is the app search or address bar a shortcut opened (`_in_opener`)
        on screen now? Only when the brain can see it: what has focus (as
        planned, or as the client reports it now) is a search field, such as
        Spotlight's, Start's or a browser's address and search bar, or, for
        the app search, the launcher itself is the app in front. A shortcut
        that opened nothing (Super on i3, cmd+space bound to something else)
        leaves focus in the chat box, where Return sends. Fails closed: any
        error is no."""
        if not self._in_opener:
            return False
        try:
            fields = [f for f in (*focused, *self._focused()) if isinstance(f, dict)]
            if any(is_search_field(f) for f in fields):
                return True
            if self._in_opener != "app":
                return False
            front = self.frontmost_app()
            launcher = APP_SEARCH_APPS.get(resolve_platform(self.cfg.platform))
            return bool(launcher and isinstance(front, str) and launcher.search(front.strip()))
        except Exception:
            return False

    def _return_send(self, cmd: Command, focused: list[dict]) -> tuple[str, list[dict]] | None:
        """For Return (or Enter, held or pressed, with or without modifiers,
        or a typed line break): the text typed before it and the field it
        lands in. None for any other line."""
        v, a = cmd.verb, cmd.args
        if v == "press":
            return (self._typed, focused) if RETURN_KEYS & set(a.get("keys", [])) else None
        if v == "hold":
            return (self._typed, focused) if a.get("key") in RETURN_KEYS else None
        if v in ("type", "el_type"):
            text = a.get("text", "")
            if not has_line_break(text):
                return None
            if v == "el_type" and isinstance(a.get("element"), dict):
                focused = [a["element"]]
            return self._typed + re.split(r"[\r\n]", text, maxsplit=1)[0], focused
        return None

    @staticmethod
    def _presses_focused(cmd: Command) -> bool:
        """Space or Return reaching what has focus: pressed or held (Space
        with Shift at most; Cmd+Space is a shortcut), or typed (a space or a
        line break)."""
        v, a = cmd.verb, cmd.args
        if v == "press":
            keys = set(a["keys"])
            return bool(keys & RETURN_KEYS) or ("space" in keys and keys <= {"space", "shift"})
        if v == "hold":
            return a.get("key") in FOCUS_KEYS or a.get("key") in RETURN_KEYS
        return v == "type" and (" " in a["text"] or has_line_break(a["text"]))

    def _sends(self, cmd: Command, focused: list[dict]) -> bool:
        """This line may send a message. In any app: a click or press on a
        control named Send, Submit, Post or Reply, and Return after typing in
        a field named for a message (Message, Reply, Compose, Comment, Post).
        In a chat context (a chat or mail app, or a task about sending): any
        Return outside a search field, the app search and an address bar
        (`_opener_after`, once `_opener_seen`), and a click on an element
        the brain cannot name (no element table, as in Drive, or an unnamed
        icon) right after typing, which may be the Send button. Return in Numbers, a
        terminal, an editor or a form sends nothing. `focused` is what had
        focus when the line was planned. Space or Return (pressed, held or
        typed) on a focused control named Send presses it, as a click does."""
        v, a = cmd.verb, cmd.args
        if self._presses_focused(cmd) and any(
            SEND_TARGET.search(n) for f in focused if not _takes_text(f) for n in _gate.action_names(f)
        ):
            return True
        ret = self._return_send(cmd, focused)
        if ret is not None:
            before, fields = ret
            if fields and all(is_search_field(f) for f in fields):
                return False  # Return in a search field finds a chat, it sends nothing
            chord = (chord_keys(a.get("keys", [])) | self.gate.held) & CHORD_MODIFIERS
            if (
                self._in_opener
                and v != "el_type"
                and not chord
                and not any(is_message_field(f) for f in fields)
                and self._opener_seen(fields)
            ):
                return False  # a plain Return in the app search or an address bar opens an app or a page
            if not chord and self._in_mail_field(fields):
                return False  # a plain Return in an email's fields sends nothing
            if self._chat_context():
                return True
            return bool(before.strip()) and any(is_message_field(f) for f in fields)
        if v in ("click", "double", "el_press"):
            # A pixel click counts by every element the gate judges it by
            # (_gate_hits): a hidden "Send" under a visible row still sends.
            if v == "el_press":
                els = [a.get("element")]
            else:
                els = self._gate_hits(a["x"], a["y"]) if "x" in a else []
            names = [n for el in els if isinstance(el, dict) for n in element_names(el)]
            if any(SEND_TARGET.search(n) for el in els if isinstance(el, dict) for n in _gate.action_names(el)):
                return True
            return not names and bool(self._typed_since_click.strip()) and self._chat_context()
        if v == "press":
            return self._mail_send_shortcut(a.get("keys", []))
        return False

    def _mail_apps(self) -> list[str]:
        """The app names the brain knows here (notes app, app in front)."""
        return [a.strip() for a in (self.notes_app(), self.frontmost_app()) if isinstance(a, str) and a.strip()]

    def _in_mail_field(self, fields: list[dict]) -> bool:
        """Is every focused field one of an email's, where a plain Return
        sends nothing (public #2989)? Never while a chat app is known here.
        A field whose whole shown name (title, label, placeholder) is the body
        or the recipients, in any app (Gmail in a browser). In a mail app also
        the subject, and an unnamed multi-line area (the body) in a mail app
        with no chat tab. A field named for a message ("Comment", "Reply")
        still counts. Fails closed: no field, or any error, is no, so the
        Return still counts as a send."""
        try:
            if not fields or not all(isinstance(f, dict) for f in fields):
                return False
            apps = self._mail_apps()
            known = [*apps, *([self._opened] if isinstance(self._opened, str) else [])]
            if any(CHAT_APPS.search(MAIL_APPS.sub("", a)) for a in known):
                return False  # a chat app (in front, noted or just opened), or one with mail in its name
            in_mail = bool(apps) and all(MAIL_APPS.search(a) for a in apps)
            mail_only = bool(apps) and all(MAIL_ONLY_APPS.search(a) for a in apps)

            def email_field(f: dict) -> bool:
                names = [v.strip() for k in SHOWN_NAME_KEYS if isinstance(v := f.get(k), str) and v.strip()]
                if names and all(MAIL_FIELD_NAME.search(n) for n in names):
                    return True
                if not in_mail or is_message_field(f):
                    return False
                if names:
                    return all(MAIL_APP_FIELD_NAME.search(n) for n in names)
                return mail_only and str(f.get("role") or "") in MULTILINE_ROLES

            return all(email_field(f) for f in fields)
        except Exception:
            return False

    def _mail_send_shortcut(self, keys: list[str]) -> bool:
        """A send chord the gate knows (Mail's Cmd+Shift+D, Outlook's Alt+S),
        pressed while a mail app is in front, counts as a send there. Return
        chords count already. Any error is no: other lines still count."""
        try:
            pressed = chord_keys(keys) | chord_keys(self.gate.held)
            if "return" in pressed or pressed not in getattr(self.gate, "send_combos", ()):
                return False
            apps = self._mail_apps()
            return bool(apps) and all(MAIL_APPS.search(a) for a in apps)
        except Exception:
            return False

    def _note_typed(self, cmd: Command, focused: list[dict], sent: bool) -> None:
        """Keep the text typed since the last Return and since the last click,
        which tell a send from a bare Return or a click."""
        v, a = cmd.verb, cmd.args
        if v in ("type", "el_type"):
            text = a.get("text", "")
            if v == "el_type" and isinstance(a.get("element"), dict):
                focused = [a["element"]]
            parts = re.split(r"[\r\n]", text)
            self._typed = (self._typed + text)[-500:] if len(parts) == 1 else parts[-1]
            in_opener = v == "type" and self._opener_seen(focused)
            if not in_opener and not (focused and all(is_search_field(f) for f in focused)):
                self._typed_since_click = (self._typed_since_click + text)[-500:]
        elif (v == "press" and RETURN_KEYS & set(a.get("keys", []))) or (v == "hold" and a.get("key") in RETURN_KEYS):
            self._typed = ""
        elif v in ("click", "double", "el_press"):
            self._typed_since_click = ""
        if sent:
            self._typed = self._typed_since_click = ""
        self._in_opener = self._opener_after(cmd)

    def _send_key(self, cmd: Command, focused: list[dict]) -> tuple[str, str, str]:
        """What a send sends: how (Return, or the click line), the app and
        element it lands on, and the text typed before it (so Return after a
        contact search and Return after the message are two different
        sends). Press return, press enter, cmd+return, hold return and a
        typed line break are all one Return; case and spacing do not
        count."""
        v, a = cmd.verb, cmd.args
        app = next((x for x in (self.notes_app(), self.frontmost_app(), self._opened) if isinstance(x, str)), "")
        ret = self._return_send(cmd, focused)
        els: list[dict | None]
        if ret is not None:
            how, (typed, els_) = "return", ret
            els = list(els_)
        else:
            how, typed = cmd.as_written, self._typed_since_click
            if v in ("click", "double"):
                els = self._gate_hits(a["x"], a["y"]) if "x" in a else []
            else:
                els = [a.get("element")]
        where = " ".join(element_describe(e) for e in els if isinstance(e, dict))
        return norm_send(how), norm_send(f"{app}: {where}"), norm_send(typed)

    def carry_sends(self, earlier: "Brain") -> None:
        """A routine that hands off to the planner gets a new brain: the
        sends the routine ran count as sent in an earlier turn."""
        self._sent = [(0, key) for _, key in earlier._sent] + self._sent

    async def _fresh_focus(self) -> dict | None:
        """The client's focus report for the last line that ran, waiting
        briefly when one is due (Drive on the Mac); None when none counts
        (no report, a stale one, another app came to the front) or on any
        error."""
        try:
            if self._focus_unknown_after_switch():
                return None
            if self.focus_due():
                await self.await_focus()
            f = self.client_focus()
        except Exception:
            return None
        return f if isinstance(f, dict) else None

    async def window_now(self) -> str | None:
        """The title of the window in front, as the brain can read it now,
        spacing aside; None when unknown: no window reader, no window, or no
        title (macOS leaves window names out without Screen Recording); and
        for a web browser in front, or an app it cannot name: a single-page
        checkout keeps one title ("Checkout") across its steps, and the brain
        reads no URL, so there the title proves nothing.
        SessionBrain: None, as Drive clients report no window title or URL."""
        front_app = self.front_app
        if front_app is None:
            return None
        try:
            win = await asyncio.to_thread(front_app.front_window)  # type: ignore[attr-defined]
            if win is None:
                return None
            name = await asyncio.to_thread(front_app.app_name, win[1])
            if not isinstance(name, str) or not name.strip() or is_browser(name):
                return None
            title = await asyncio.to_thread(front_app.window_title, *win)  # type: ignore[attr-defined]
        except Exception:
            return None
        title = " ".join(title.split()) if isinstance(title, str) else ""
        return title or None

    async def _window_known(self) -> str | None:
        """`window_now`, None on any error."""
        try:
            w = await self.window_now()
        except Exception:
            return None
        return w if isinstance(w, str) and w.strip() else None

    @staticmethod
    def _named_field(f: dict | None) -> str:
        """The name of a reported text field one types into (not a search
        field), case and spacing aside; "" for anything else or no name."""
        if not isinstance(f, dict) or f.get("role") not in TEXT_ROLES or is_search_field(f):
            return ""
        names = element_names(f)
        return norm_send(names[0]) if names else ""

    async def _blind_send_from(self, cmd: Command) -> tuple[str, str] | None:
        """For a line `_sends` counts only as an unnamed click after typing in
        a sending task (no element table, as in Drive): the name of the text
        field focus was in before it, from a fresh focus report, and the
        window title (`window_now`) read then. None for any other send, with
        a chat or mail app known here (any click after typing may send
        there), and when the field cannot be named or the window title is
        unknown. Only then may `_settle_blind_send` find that the click moved
        on to another field (public #3417)."""
        try:
            if cmd.verb not in ("click", "double") or "x" not in cmd.args:
                return None
            els = self._gate_hits(cmd.args["x"], cmd.args["y"])
            if any(element_names(el) for el in els if isinstance(el, dict)):
                return None  # judged by its name: a named Send counts as ever
            known = [*self._mail_apps(), *([self._opened] if isinstance(self._opened, str) else [])]
            if any(CHAT_APPS.search(a) for a in known):
                return None
        except Exception:
            return None
        field = self._named_field(await self._fresh_focus())
        if not field:
            return None
        window = await self._window_known()
        return (field, window) if window is not None else None

    async def _settle_blind_send(self, cmd: Command) -> None:
        """Before the line after an unnamed click counted as a send
        (`_blind_send`) runs: the click only moved on to the next field of a
        form when this line, in the same reply, types (a wait between them
        keeps it open) and the client's fresh report puts focus in another
        named text field, one no such click left before in this task (a form
        that resets after Submit puts focus back in its first field), and the
        window title read with that report is known and the same as at the
        click (an unnamed Submit that loads the next step of a form changes
        it; Drive clients report none and a browser's title proves nothing,
        so there every such click counts). It then
        no longer counts as an earlier send: a form clicked through over two
        turns asked "sends again" though nothing was sent (public #3417).
        Anything else keeps the send: a click that ends the reply or is
        followed by anything but typing (a Submit, then done), no report, the
        same field (a chat's Send leaves focus in its composer), a search
        field, a field with no name, a window title that changed or is
        unknown."""
        pending = self._blind_send
        if pending is None or cmd.verb == "wait":
            return
        self._blind_send = None
        entry, before, window = pending
        self._fields_left.append(before)
        if cmd.verb != "type" or not cmd.args.get("text") or entry[0] != self._turn_no:
            return
        after = self._named_field(await self._fresh_focus())
        if not after or after == before or after in self._fields_left:
            return
        if await self._window_known() != window:
            return  # another page or step, or no title to tell: it may have sent
        self._sent = [e for e in self._sent if e is not entry]
        self.print(f"  the click after typing in “{before}” moved focus to “{after}”: not a send")
        self._log("blind_send_moved_focus", turn=entry[0])

    def _joined_act_verdict(
        self, cmd: Command, v: Verdict, sends: tuple[str, str, str] | None, plan: dict | None
    ) -> Verdict:
        """A line of an act kind that only words joined after a pause named
        (add_utterance) asks, whatever the confirmations setting, and the
        question quotes those words, so the user sees what was heard. Acts
        the first segment named are unchanged. Stricter only: it never
        lowers a verdict."""
        marks = getattr(self, "_joined_marks", None)
        if not marks or v.action == "deny":
            return v
        kinds = frozenset().union(*(k for _, k, _ in marks))
        plan = plan or {}
        line = line_act_kinds(cmd, plan.get("targets", ()), plan.get("focus", ()), plan.get("held", ()))
        if sends is not None:
            line |= {"send", "risky"}
        named = sorted(k for k in kinds & line if k != "risky") or sorted(kinds & line)
        if not named:
            return v
        # Every joined group, so the user sees all that was heard.
        heard = ", ".join(repr(prompt_label(added, 120)) for _, _, added in marks)
        reason = f"heard after a pause: {heard} asks to {'/'.join(named)}; is that yours?"
        self.print(f"  {cmd.raw}: {reason}, asking")
        self._log("joined_act_ask", line=cmd.verb, kinds=named)
        if v.force:
            return replace(v, action="confirm", reason=f"{v.reason}; {reason}")
        return Verdict("confirm", reason, v.risk, v.decision_ms, v.backend, force=True)

    def _resend_verdict(self, cmd: Command, v: Verdict, sends: tuple[str, str, str] | None) -> Verdict:
        """A send asks the user first, even with confirmations off, when an
        earlier turn already sent (a model that did not see its message go
        through sends it again, public #95), or when the same send to the
        same target already ran in this task, approved or not. Typing the
        text and then pressing Return in one turn is one send."""
        if sends is None or v.action == "deny":
            return v
        earlier = [t for t, _ in self._sent if t < self._turn_no]
        same = [t for t, key in self._sent if key == sends]
        if not earlier and not same:
            return v
        if same:
            reason = f"sends again: the same message to the same place was already sent in turn {same[0]}"
        else:
            reason = f"sends again: a message was already sent in turn {earlier[0]} of this task"
        self.print(f"  {cmd.raw}: {reason}, asking")
        if v.force:
            # It already always asks (credentials, a signature, a payment):
            # keep that reason first, it is the stronger one.
            return replace(v, action="confirm", reason=f"{v.reason}; {reason}")
        return Verdict("confirm", reason, v.risk, v.decision_ms, v.backend, force=True)

    def _floor_send_page(self) -> bool:
        """This turn's table may hold what an unknown click point presses
        (lead ruling W2): the gate's send screen (send_screen: Send, Submit,
        Post or Reply in the languages it reads), a commit-like control in
        view (send, submit, post, reply, buy, pay, order, checkout, delete,
        remove, confirm, subscribe, sign in, also in French, Spanish, German
        and Italian: FLOOR_COMMIT_CONTROL) on any element a click may press
        (the gate's press kind, and links), a button with no name (an
        icon-only Send or Delete), or a chat or mail site named in an element
        name, a value such as the address bar URL, or a window title. With no
        table it counts as one."""
        table = self.table
        if table is None or not table.elements:
            return True
        els = [e for e in table.elements.values() if isinstance(e, dict) and not e.get("offscreen")]
        if send_screen(els) is not None:
            return True
        if any(_floor_commit_like(e) for e in els):
            return True
        return any(
            WEB_CHAT_MAIL.search(str(e.get(k) or ""))
            for e in els
            if isinstance(e, dict)
            for k in ("title", "value", "window")
        )

    def _floor_reference_click(self, cmd: Command, hit_url: str | None = None) -> bool:
        """Only relax the page-wide icon heuristic. A named risk, a new
        screen or a different app still requires the original verdict."""
        table = self.table
        if (
            table is None
            or table.truncated
            or self._table_blind()
            or self._newer_table() is not None
            or not is_browser(table.app or self.notes_app())
            or any(v in MUTATING for v in self._turn_action_verbs[:-1])
            or VALUE_COMMITS.search(self.task or "")
        ):
            return False
        rows = list(table.elements.values())
        x, y = cmd.args["x"], cmd.args["y"]
        if hit_url and not any(e.get("page_rect") and e.get("page_url") == hit_url for e in rows):
            return False
        if not _gate.floor_reference_click(self.task or "", rows, x, y):
            return False
        # A site's header link is not a sign-in form. The link itself
        # remains a named target, checked by the gate before this rule.
        for e in rows:
            if _gate.reference_header_link(e, y):
                continue
            if _floor_commit_like(e) and any(ch.isalpha() for name in element_names(e) for ch in name):
                return False
        return True

    def _floor_player_click(self, x: float, y: float) -> bool:
        """The click lands in a video player's picture (a click there plays,
        pauses or shows the controls; it sends nothing): the table has a
        Play or Pause button and a seek slider (FLOOR_SEEK), and the point
        lies within the slider's width and at most 9/16 of it above the
        slider, the picture of a 16:9 player whose control bar it sits in.
        It does not count when anything in that box would make the page
        check ask (_floor_commit_like: a commit-like name, a button with no
        name or letter, a name in another script, or a send button), so a
        Buy or Subscribe overlay on the video still asks."""
        table = self.table
        if table is None or not table.elements:
            return False
        els = [e for e in table.elements.values() if isinstance(e, dict) and not e.get("offscreen")]
        if not any(element_role(e) == "button" and any(FLOOR_PLAY.match(n) for n in element_names(e)) for e in els):
            return False
        for s in els:
            if element_role(s) != "slider" or not any(FLOOR_SEEK.search(n) for n in element_names(s)):
                continue
            left, top, w = float(s.get("x", 0)), float(s.get("y", 0)), float(s.get("w", 0))
            if w <= 0:
                continue
            box = (left, top - w * 9 / 16, left + w, top)
            if not (box[0] <= x <= box[2] and box[1] <= y <= box[3]):
                continue
            inside = [
                e
                for e in els
                if e is not s
                and box[0] <= float(e.get("x", 0)) + float(e.get("w", 0)) / 2 <= box[2]
                and box[1] <= float(e.get("y", 0)) + float(e.get("h", 0)) / 2 <= box[3]
            ]
            if send_screen(inside) is None and not any(_floor_commit_like(e) for e in inside):
                return True
        return False

    def _maps_click(self, cmd: Command, task: str) -> bool:
        """Only unnamed points inside the active map. Keep named hits and other commit controls."""
        table = self.table
        if (
            cmd.verb != "click"
            or not table
            or self._table_blind()
            or any(v in MUTATING for v in self._turn_action_verbs[:-1])
            or not is_browser(self.frontmost_app())
            or self._late_hit(cmd) is not None
            or SEND_TASK.search(task)
            or COMMIT_TASK.search(task)
        ):
            return False
        x, y = cmd.args["x"], cmd.args["y"]
        for current in (table, self._newer_table()):
            if current is None:
                continue
            if current.truncated or (current.app and not is_browser(current.app)):
                return False
            rows = list(current.elements.values())
            if not _gate.floor_reference_click(task, rows, x, y, maps=True):
                return False
            for e in rows:
                if _gate.reference_header_link(e, y) or _gate.map_tool(e):
                    continue
                if _floor_commit_like(e):
                    return False
        return True

    def _floor_w2_asks(self, cmd: Command) -> bool:
        """Under the floor profile, the blind-commit rule would ask about this
        click only through its browser page check (W2): a click or double
        click in a browser that is not a chat app, after typing in the task,
        in a task that does not pay, commit or send (those ask as before),
        on a page the check counts (_floor_send_page) outside a clean video
        player picture. The hit test may then name the point (_named_at_point)."""
        if (
            getattr(self.gate, "profile", "") != GATE_FLOOR
            or cmd.verb not in ("click", "double")
            or "x" not in cmd.args
        ):
            return False
        task = getattr(self, "task", "") or ""
        if PAY_TASK.search(task) or COMMIT_TASK.search(task) or SEND_TASK.search(task):
            return False
        if not (getattr(self.gate, "typed_in_task", False) or bool(self._typed_since_click.strip())):
            return False
        apps = (self.notes_app(), self.frontmost_app(), self._opened)
        if any(isinstance(a, str) and CHAT_APPS.search(a) for a in apps):
            return False
        if not any(isinstance(a, str) and is_browser(a) for a in apps):
            return False
        return self._floor_send_page() and not self._floor_player_click(cmd.args["x"], cmd.args["y"])

    def _blind_commit_verdict(self, cmd: Command, v: Verdict) -> Verdict:
        """A pixel click the gate cannot name asks when it may send, submit
        or pay. With no element table (Drive, Background with an empty one)
        nothing names what lands under the click, so a decider that scores
        it 0 let a click on Mail's Send arrow or a form's Submit button
        through unasked (prd4; the same on v0.3.1). In a task about paying
        it asks at every such click, as a named Pay button does, even with
        confirmations off. Otherwise it asks once something was typed in this
        task (a message composed, a form filled) and the task commits
        something (COMMIT_TASK) or the app is a chat or mail app or a
        browser; the clicks that open a compose window or a field before
        that run as before. Stricter only: it never lowers a verdict, and it
        stays as a floor once these modes have a table. Apart from paying it
        follows the confirmations switch like a named Send.

        A table names the click only when one of its elements in view is
        under the point (`_hit`). A click where none is (a page's unlabeled
        control, a web area with no AX tree, a row behind another app's
        window) is as blind as one with no table: Background on the whole
        screen has a table in every session, so the floor holds there too."""
        if v.action != "allow" or cmd.verb not in ("click", "double") or "x" not in cmd.args:
            return v
        # A point only the client's hit test named (`_named_at_point`) still
        # gets this floor: the hit comes without the text around it (a
        # "You will be charged" line, a web modal's heading), so a pay or
        # commit task asks as it does for a point nothing names.
        table = self.table
        named = table is not None and bool(table.elements)
        if named and self._hit(cmd.args["x"], cmd.args["y"]) is not None:
            return v  # a table element is under the click; the gate judged the click by it
        task = getattr(self, "task", "") or ""
        pays = bool(PAY_TASK.search(task))
        if not pays:
            typed_here = getattr(self.gate, "typed_in_task", False) or bool(self._typed_since_click.strip())
            apps = (self.notes_app(), self.frontmost_app(), self._opened)
            commit = None if typed_here else self._task_commit(task, apps)
            allowed = getattr(self, "_commits_allowed", set())
            if commit is not None and commit not in allowed:
                # Nothing typed, so the rule below cannot tell the click
                # that opens a compose window from the one that sends a draft,
                # a filled form or a canned reply. Ask once, about the commit
                # itself: a yes allows it for this task (later clicks follow
                # the rule below), a no stops the task.
                if getattr(self.gate, "confirmations", True) is False:
                    return v
                allowed.add(commit)
                self._commits_allowed = allowed
                reason = f"{TASK_COMMIT_ASK}{commit}. Allow Freefall to do it?"
                self.print(f"  {cmd.raw}: no element table, asking about the task: {reason}")
                return Verdict("confirm", reason, v.risk, v.decision_ms, v.backend)
            chat = any(isinstance(a, str) and CHAT_APPS.search(a) for a in apps)
            browser = any(isinstance(a, str) and is_browser(a) for a in apps)
            if getattr(self.gate, "profile", "") == GATE_FLOOR and self.gate.platform == "macos":
                # A browser opened earlier can still be in _opened after the
                # native Maps window took over. Only trust the current apps.
                current = {a.casefold() for a in apps[:2] if a}
                maps = {"maps", "com.apple.maps"}
                if current and current <= maps and table and (not table.app or table.app.casefold() in maps):
                    rows = list(table.elements.values())
                    if any(e.get("layer") or e.get("dialog") or secure_field(e) for e in rows):
                        return Verdict(
                            "confirm",
                            "unnamed click with a sheet or secure field in Maps",
                            v.risk,
                            v.decision_ms,
                            v.backend,
                            force=True,
                        )
                    if not table.truncated and not self._table_blind() and not _gate.floor_task(task):
                        chat = browser = False
                elif browser and not chat and typed_here and self._maps_click(cmd, task):
                    return v
            if browser and not chat and getattr(self.gate, "profile", "") == GATE_FLOOR:
                # Floor profile: in a browser, typing then a click no row names
                # (a search result, a Maps directions field) asks only in a task
                # that sends, or on a page that names a chat or mail site or
                # shows a Send, Submit, Post or Reply button.
                # A click in a video player's picture, with nothing commit-like
                # on it, sends nothing (_floor_player_click).
                # A point the client's hit test named as an element that is not
                # commit-like, which the gate let run (_named_at_point), runs too,
                # as does one only the client's newest table named (_floor_late_ok):
                # the turn's table was read while the page was still loading.
                late_ok = self._floor_late_ok(cmd)
                point_ok = id(cmd) in self._floor_point_ok or late_ok
                self._floor_point_ok.discard(id(cmd))
                browser = bool(SEND_TASK.search(task)) or (
                    self._floor_send_page()
                    and not self._floor_player_click(cmd.args["x"], cmd.args["y"])
                    and not point_ok
                    and not (not self.cfg.whole_screen and self._floor_reference_click(cmd))
                )
            in_app = chat or browser
            if not (typed_here and (COMMIT_TASK.search(task) or in_app)):
                return v
        if not pays and getattr(self.gate, "confirmations", True) is False:
            return v
        reason = (
            "no table element at this point: this click may press Send, Submit or Pay"
            if named
            else "no element table: this click may press Send, Submit or Pay"
        )
        self.print(f"  {cmd.raw}: {reason}, asking")
        return Verdict("confirm", reason, v.risk, v.decision_ms, v.backend, force=pays)

    @staticmethod
    def _task_commit(task: str, apps) -> str | None:
        """What the task commits that a pixel click may do, as the task-level
        confirmation words it ("send a message", "submit a form"), or None:
        COMMIT_TASK, or a mail app (front, notes or opened) and a task that
        names sending. COMMIT_TASK's pay words alone name nothing here
        (PAY_TASK asks at every click before this)."""
        if COMMIT_TASK.search(task):
            for words, kind in COMMIT_KINDS:
                if words.search(task):
                    return kind
            return "send a message" if NAMES_SEND.search(task) else None
        if NAMES_SEND.search(task) and any(isinstance(a, str) and MAIL_APPS.search(a) for a in apps):
            return "send a message"
        return None

    @staticmethod
    def _resends(verdict: Verdict) -> bool:
        """The verdict asked because the line would send again."""
        return "sends again: " in verdict.reason

    def _draw_only_done(self) -> bool:
        """Done after a run that only drew (box, circle, ...): a drawing
        changes nothing in the app, so it does not do a task that asks for an
        action (live: `box ... "Skip ad"` then done "Skipped the ad."). A task
        that asks to be shown something (show me, where, circle, highlight)
        may be done by a drawing alone, and a question may be done by a
        drawing with a spoken answer (say or answer). Saying "Skipping the
        ad." does not skip it."""
        if self.cfg.guide or self.cfg.dry_run or not self._drew or self._ran_action:
            return False
        task = getattr(self, "task", "") or ""
        if show_task(task):
            return False
        if self._draw_refused and self._answered:
            # After a refusal the model said, with answer, that the task only
            # asked to show something: the drawing and its answer are the reply.
            return False
        return not (self._spoke and QUESTION_TASK.search(task))

    def _drawing_answers(self) -> bool:
        """The done turn only drew, and the drawing is the reply the task asks
        for (_draw_only_done's cases: a show task, a question answered with
        say or answer, or answer after a refused drawing). Then a click
        earlier in the run that changed nothing (public #1297) does not make
        it not done: a drawing changes nothing in the app by design."""
        acts = self._turn_actions
        if self.cfg.guide or not acts:
            return False
        if not all(a.split(" ", 1)[0] in draw.DRAW_VERBS | set(draw.DRAW_ALIASES) for a in acts):
            return False
        task = getattr(self, "task", "") or ""
        return (
            show_task(task)
            or (self._draw_refused and self._answered)
            or bool(self._spoke and QUESTION_TASK.search(task))
        )

    def _skipped_whole_turn(self, result: RunResult) -> bool:
        """True, with the result set to stuck, when the repeat guard skipped
        every action of this turn: nothing in it ran (public #936)."""
        acts = self._turn_actions
        if not acts or len(self._repeat_blocked) != len(acts):
            return False
        result.status = "stuck"
        result.error = ("skipped a third attempt at the same actions: " + "; ".join(self._repeat_blocked))[:300]
        if self._turn_typed and self._repeat_reworded:
            # Copies ran in the reworded turns too: no count to give.
            result.stuck_reason = (
                "the same text was typed again in several turns, one of them reworded, without finishing the "
                "task, so it was not typed once more (the field may now hold it more than once). Check the field."
            )
        elif self._turn_typed:
            result.stuck_reason = (
                "the same text was typed in 2 turns in a row without finishing the task, so it was not "
                "typed a third time (the field may now hold it twice). Check the field."
            )
        self._log("repeat_stuck", typed=self._turn_typed, turn=self._turn_no)
        return True

    def _inspect_check(self) -> None:
        """Count turns in a row that zoomed in (inspect) and ran no acting
        line; at INSPECT_TURNS_NOTE and INSPECT_TURNS_AGAIN of them, tell the
        model to act on what it read. Never skips an inspect: a run that
        checks its work with a few zooms still finishes as before. Guide
        mode looks to answer, so it is left out."""
        if self.cfg.guide:
            return
        if self._turn_actions:
            self._inspect_streak = 0
            return
        if not self._turn_inspects:
            return
        self._inspect_streak += 1
        n = self._inspect_streak
        if n not in (INSPECT_TURNS_NOTE, INSPECT_TURNS_AGAIN):
            return
        mod = "cmd" if resolve_platform(self.cfg.platform) == "macos" else "ctrl"
        note = INSPECT_NOTE.format(n=n, keys=f"{mod}+f")
        if n == INSPECT_TURNS_AGAIN:
            note = INSPECT_AGAIN.format(n=n) + " " + note
        self.feedback.append(note)
        self._log("inspect_note", turns=n)

    def _after_repeat(self, changes0: int | None, result: RunResult) -> bool:
        """After a turn: the repeat guards, then the no-progress guard. True
        when the run is stuck."""
        self._inspect_check()
        if self._repeat_check(changes0, result):
            self._prev_turn_lines = list(self._turn_lines)
            return True
        if self._still_check(changes0, result):
            return True
        return self._recover_check(changes0, result)

    def _line_key(self, cmd: Command) -> str:
        key = recover.line_key(cmd.verb, cmd.as_written, cmd.args.get("keys") if cmd.verb == "press" else None)
        if cmd.verb == "hold" and cmd.args.get("key") == "mouse" and self._posted_pointer is not None:
            # As in _action_entry: a press at another point is another line.
            x, y = self._posted_pointer
            key = f"{key} (pressed at {x} {y})"
        return key

    def _unchanged_press_note(self) -> None:
        """Feedback for this turn's element presses when the element table
        did not change after them: text rows (static text, an image) are not
        controls; for others the model is told to check the press did what
        it meant. Once per line and turn. Not before a table read on a
        frame after the turn's last action: the table then is the one from
        before the press (mail-004: told Send "left the element
        list as it was" while its window closed, and the planner said the
        reply was not sent)."""
        table = self.table
        if table is None:
            return
        latest = self.elements.latest if self.elements is not None else None
        if self._seq_at_mutation is not None and (latest is None or latest.frame_seq <= self._seq_at_mutation):
            return
        for line in dict.fromkeys(self._turn_actions):
            m = re.fullmatch(r"press #(\d+)", line.strip())
            el = table.get(int(m.group(1))) if m else None
            if el is None:
                continue
            if element_role(el) in NOT_CONTROLS:
                note = PRESSED_TEXT.format(line=line, what=element_describe(el))
                if names_app("System Settings", table.app or "") and all(isinstance(el.get(k), int) for k in "xywh"):
                    # real-046 (two test runs): a sidebar or search
                    # result row is listed as text, its press does nothing,
                    # and a click on its centre opens the pane.
                    cx, cy = el["x"] + el["w"] // 2, el["y"] + el["h"] // 2
                    if self.space == NORM1000:
                        cx = round(cx * 1000 / max(1, table.width))
                        cy = round(cy * 1000 / max(1, table.height))
                    note += " " + SETTINGS_TEXT_ROW_CLICK.format(x=cx, y=cy)
            else:
                note = PRESS_NO_CHANGE.format(n=m.group(1), what=element_describe(el))
            if note not in self.feedback:
                self.feedback.append(note)

    def _popup_no_menu_note(self) -> None:
        """Feedback for a press on a popup button after which nothing changed
        on screen or in the table and no menu row is listed: its current
        value, once per line and task."""
        table = self.table
        if table is None or any(el.get("layer") == "menu" for el in table.elements.values()):
            return
        for line in dict.fromkeys(self._turn_actions):
            m = re.fullmatch(r"press #(\d+)", line.strip())
            el = table.get(int(m.group(1))) if m else None
            value = el.get("value") if el is not None else None
            if el is None or element_role(el) not in POPUP_ROLES or not isinstance(value, str) or not value.strip():
                continue
            if line in self._popup_told:
                continue
            self._popup_told.add(line)
            self.feedback.append(
                POPUP_NO_MENU.format(n=m.group(1), what=element_describe(el), value=value.strip()[:60])
            )

    def _recover_check(self, changes0: int | None, result: RunResult) -> bool:
        """Stuck-run recovery (recover.py), after the repeat and still guards:
        feed this turn's outcome, pass its feedback on, and end the run as
        stuck when the planner kept writing lines that were skipped. Guide and
        Dry run act on nothing; an unknown start count or a takeover is a
        change."""
        if self.cfg.guide or self.cfg.dry_run:
            return False
        took_over = self.interrupted.is_set() and any(r.startswith("user") for r in self._interrupted_reasons())
        changed = (
            took_over or changes0 is None or getattr(self.ring, "changes", changes0) > changes0 or self._table_moved()
        )
        verbs = {v for _, v in self._turn_keys}
        if changed and not took_over and verbs == {"el_press"} and self._table0 is not None and not self._table_moved():
            # Only element presses, and the element table read after them is
            # the one read before: the frames moved (an animation, a live
            # feed), not what the presses act on. Told, never skipped: a press
            # that only moves focus or a caret leaves the table as it was and
            # still counts (the line the next key acts on).
            self._unchanged_press_note()
        elif not changed and verbs == {"el_press"}:
            self._popup_no_menu_note()
        outcome = recover.TurnOutcome(
            acts=[k for k, _ in self._turn_keys],
            verbs=[v for _, v in self._turn_keys],
            changed=changed,
            not_run=set(self._turn_not_run),
            refused=dict(self._turn_refused),
            skipped_here=self._turn_recover_skips,
            front=self.frontmost_app(),
        )
        verdict = self._recover.end_turn(outcome)
        if verdict.feedback:
            self.feedback.extend(verdict.feedback)
            self._log("recover", turn=self._turn_no, told=len(verdict.feedback), dead=len(self._recover.dead))
        if verdict.stuck is None:
            return False
        result.status = "stuck"
        result.error = f"{recover.STUCK}: " + "; ".join(sorted(self._recover.dead))[:240]
        result.stuck_reason = (
            "the same lines kept being written after they changed nothing and were skipped, so the task "
            "stopped. Check the screen, then ask again in other words."
        )
        self._log("recover_stuck", turn=self._turn_no)
        return True

    def _still_check(self, changes0: int | None, result: RunResult) -> bool:
        """The no-progress guard (STILL_TURNS_LIMIT): True when this was the
        last of that many turns in a row after which the screen showed no
        change at all. Guide acts on nothing, and Dry run's actions change
        nothing by design, so there only the same say again counts. A turn
        whose start count is unknown is never still."""
        lines, prev = list(self._turn_lines), self._prev_turn_lines
        self._prev_turn_lines = lines
        if self.cfg.guide:
            return False
        took_over = self.interrupted.is_set() and any(r.startswith("user") for r in self._interrupted_reasons())
        if took_over or changes0 is None or getattr(self.ring, "changes", changes0) > changes0 or self._table_moved():
            # A takeover during the turn is the user acting: as a change.
            self._still_streak = 0
            return False
        verbs = [v for v in self._turn_action_verbs if v not in draw.ALL_DRAW_VERBS]
        if verbs and self.cfg.dry_run:
            return False  # its actions post nothing: neither counts nor resets
        if any(v not in STILL_VERBS for v in verbs):
            # A key, typing or an open can land in an app behind the window
            # in front (Background mode) and show nowhere: maybe progress.
            self._still_streak = 0
            return False
        # A say and a long wait, again and again, narrate a wait through a
        # still screen (a code mail to come): never counted.
        said_again = (
            not self._turn_actions
            and "say" in self._turn_verbs
            and lines == prev
            and self._turn_wait_ms < STILL_SAY_WAIT_MS
        )
        if not (verbs or said_again):
            return False  # a wait, a look, a drawing or a new question: neither counts nor resets
        self._still_streak += 1
        if self._still_streak >= STILL_TURNS_LIMIT:
            result.status = "stuck"
            # Only pointer lines and drawings reach here as actions; a refused
            # typed line in `lines` stays out of the error, as everywhere.
            what = "; ".join(self._turn_actions) if self._turn_actions else "the same say line again"
            result.error = f"{self._still_streak} {STILL_STUCK}: {what}"[:300]
            result.stuck_reason = (
                f"the last {self._still_streak} turns changed nothing on screen, so the task stopped instead of "
                "trying more of the same. Check the screen, then ask again in other words."
            )
            if self._done_summary is not None:
                # The model said done this turn and it was refused (no change,
                # or step_done): the claim goes to the run log only, never to
                # what the user reads as the result.
                result.claim = self._done_summary
                result.stuck_reason = f"{result.stuck_reason} The done it wrote was not accepted."[:280]
            self._log("still_stuck", turns=self._still_streak, turn=self._turn_no)
            return True
        if self._still_streak == STILL_TURNS_LIMIT - 1:
            self.feedback.append(
                f"Your last {self._still_streak} turns changed nothing on screen. Do something that changes "
                "the screen, write done if the task is already finished, or say what is blocking you. One more "
                "turn that changes nothing ends the task as stuck."
            )
        return False

    def _table_now(self) -> dict[int, dict] | None:
        t = getattr(self.elements, "latest", None)
        return dict(t.elements) if isinstance(getattr(t, "elements", None), dict) else None

    def _table_moved(self) -> bool:
        """The client's element table changed since this turn started: an
        app behind the window in front can change there and not on screen."""
        return self._table0 != self._table_now()

    def _repeat_check(self, changes0: int | None, result: RunResult) -> bool:
        """After a turn: update the repeat streak, warn on the first repeat.
        True when the turn only tried to repeat itself again (every action
        was skipped): the run is stuck. A repeat counts only when the screen
        did not change during the turn: the same click on a wizard's Next, or
        the same scroll down a page, that keeps changing the screen is making
        progress, not stuck. Typing the same text again is never progress,
        whatever the screen does: a field that appends shows the text once
        more after every copy (public #1313). Neither is the same launch from
        the app search: it opens one more window every time (public #2997)."""
        acts = self._turn_actions
        self._retyped = False
        if not acts:
            # A refused line is never recorded as an action, so a planner that
            # keeps writing one (`press win+r` in Background mode) used to burn
            # every turn and end as max_turns with nothing sent (public #1226).
            if self._refused_turn and not self.cfg.guide:
                self._refused_streak += 1
                if self._refused_streak >= REFUSED_TURNS_LIMIT:
                    result.status = "stuck"
                    result.error = f"{REFUSED_STUCK} in {self._refused_streak} turns in a row, so nothing ran"
                    return True
            return False  # a turn without actions (say, wait) neither repeats nor resets
        self._refused_streak = 0
        if self._open_again_skips == len(acts):
            # Every action was an open of the page that just opened: not a
            # repeat of a batch that failed (the page is open), so no repeat
            # warning; twice in a row, the model is not moving on.
            self._open_again_streak += 1
            if self._open_again_streak >= 2:
                what = "the app was already in front" if self._front_open_skips else "the page was already open"
                result.status = "stuck"
                result.error = (f"{what}, and opening it again was skipped in 2 turns in a row: " + "; ".join(acts))[
                    :300
                ]
                result.stuck_reason = f"{what}, and the model kept asking to open it again instead of finishing."
                return True
            return False
        self._open_again_streak = 0
        # Counted, not timed: a changed frame pushed during the turn can carry
        # the same clock reading as the turn's start where the clock is coarse.
        moved = changes0 is not None and getattr(self.ring, "changes", changes0) > changes0
        # Re-opening the app that is already open is not progress, even when
        # the re-activation moves a caret or a clock and the ring counts a
        # changed frame: a turn that only repeats the same open line must
        # still trip the guard instead of looping until the user stops it.
        if (
            acts
            and acts == self._prev_actions
            and self._opened is not None
            and all(a.strip().lower().startswith("open ") for a in acts)
        ):
            moved = False
        # A changed screen does not excuse the same batch when the model said
        # done for it in both turns (a playing video or a sent chat message
        # keeps the screen moving), or when it only draws (a drawing is its
        # own change). One done the verifier refused, then the same click
        # again without done, is a wizard's Next: progress, as on main.
        done = self._done_summary is not None
        drawn_only = all(a.split(" ", 1)[0] in draw.DRAW_VERBS | set(draw.DRAW_ALIASES) for a in acts)
        self._retyped = self._repeats_typing()
        # The same launch again (app search, the same name, Return) opens the
        # search and one more window: the screen moves, but nothing new was done.
        launched = self._turn_launches
        # The same text typed and sent with Return again, and the same window
        # in front with the same title as after the last copy (public #3172):
        # the submit reached nothing new (the address bar sent the page that
        # was already open). The screen moves on each copy (the page loads
        # again), so a changed screen is no sign of progress here. An
        # installer's "y" and Return that brings its next question, or a new
        # window or title, still counts as progress.
        end_window = self._end_window()
        resent = (
            self._turn_entered
            and end_window is not None
            and end_window == self._prev_end_window
            and self._same_text_typed()
        )
        counted = acts == self._prev_actions and (
            not moved or (self._prev_done and done) or drawn_only or self._retyped or launched or resent
        )
        if counted:
            self._repeat_streak += 1
        elif self._repeat_blocked and self._turn_typed and not self._turn_submits and self._same_text_typed():
            # The guard cut this turn short as a third copy, and the model
            # reworded a line around the skip (`press home` became `press
            # ctrl+home`) but typed the same text again: still the same
            # attempt, so the streak stays and a next copy of this turn is
            # skipped. A reset here let a fourth copy run in full (public #95,
            # Run B).
            self._repeat_reworded = True
        else:
            self._repeat_streak = 0
            self._repeat_reworded = False
        self._prev_actions = list(acts)
        self._prev_typed_texts = list(self._turn_typed_texts)
        self._prev_end_window = end_window
        self._prev_done = done
        if self._skipped_whole_turn(result):
            return True
        if counted and self._repeat_streak == 1:
            self.feedback.append(
                "You wrote exactly the same actions as last turn: " + "; ".join(acts) + ". They did not finish "
                "the task. Do something different, or say what is blocking you. The same actions again will be "
                "skipped."
            )
        return False

    async def _replan_watch(self, request_t: float) -> None:
        """Mid-stream stale-plan detection: an unexpected screen change (not
        right after our own action) triggers a `needs_replan` question.

        Only a change in the target app's windows (the frontmost app's
        without a target), its alerts or a system prompt counts: a
        notification, another app redrawing or the menu bar clock elsewhere
        on the screen never stops the turn. A change is called outside only
        after a fresh answer from the client that covers every window layer
        (not just normal windows) and shows the same windows as at the start
        of the turn: a dialog opening, moving or closing always counts. In
        Drive mode another app coming to the front always counts, also when
        the front app was not known at the start."""
        checked_seq = 0
        base = self.ring.newest()  # what the planner was shown
        front0 = self.frontmost_app()
        wins0 = await self.target_windows(base) if base is not None else None
        while True:
            await asyncio.sleep(0.1)
            f = self.ring.newest()
            if f is None or not f.changed or f.t <= request_t or f.seq <= checked_seq:
                continue
            if self._last_dispatch_t is not None and f.t - self._last_dispatch_t < 1.0:
                continue
            checked_seq = f.seq
            if self._small_change(f, base):
                continue  # a caret, a counter, the pointer: not a stale plan
            front_moved = not self.cfg.background and self.frontmost_app() != front0
            if not front_moved and wins0 is not None:
                wins = await self.target_windows(f)  # asked again every time: never a stale answer
                if self._named_waiting and wins is not None and sorted(wins) == sorted(wins0):
                    # A named press waits for this very change (a page loading)
                    # and reads the newest table; the windows are the same.
                    self._log("replan_skipped", frame_seq=f.seq, why="a named press waits for the screen to change")
                    continue
                if wins is not None and sorted(wins) == sorted(wins0) and self._outside_target(f, base, wins):
                    # A notification, the clock, another app: not this task's windows (#245).
                    self._log("replan_skipped", frame_seq=f.seq, why="outside the target app's windows")
                    continue
            rect = f.meta.get("changed_rect")
            if not (isinstance(rect, list) and len(rect) == 4 and all(isinstance(v, (int, float)) for v in rect)):
                rect = None
            known = rect is not None and self._already_changing(rect)
            if known and await self._same_elements(f, base):
                # The area that changed was already changing (a video, a
                # ticker) and accessibility sees nothing new: the plan still
                # holds, and no frame goes to a model. A change in a new area
                # always gets its frame asked about: a dialog drawn only in
                # pixels, a window of another app or a table past its caps
                # leaves the table as it was.
                self.replans_skipped += 1
                self._log("replan_skipped", frame_seq=f.seq, why="same elements, area already changing")
                continue
            plan = self._plan_so_far()
            text = f"Task: {self.task}\nPlan so far: {plan}"
            app = self.notes_app()
            if app and not front_moved:
                text += (
                    f'\nThe task works in "{app}". Only a change in its windows can make the plan stale; '
                    "ignore notifications, the menu bar and the clock; a dialog, alert or permission prompt "
                    "over this app still counts."
                )
            answers = await self._decide([dq.needs_replan()], text=text, images=[f])
            p = answers[0].probability if answers else None
            if p is not None and p >= 0.6:
                self.print(f"needs_replan p={p:.2f}: stopping this turn")
                self.feedback.append("The screen changed unexpectedly; re-plan from the new screenshot.")
                self.interrupt("needs_replan")
                return
            # An area counts as changing on its own only once the decider said
            # the plan still holds for this change (public #3578). A change
            # that forced a replan, or one with no answer (a timeout, no
            # probability), is no proof that later changes inside its box
            # are harmless: a dialog drawn there must be asked about.
            if p is not None and 0 <= p <= 1 and rect is not None and not known:
                self._changing_areas = (self._changing_areas + [list(rect)])[-16:]

    async def target_windows(self, frame: Frame) -> list[list[int]] | None:
        """Rects ([x, y, w, h] in `frame`'s pixels) of every window that can
        put something in front of the target app (the frontmost app without
        a target): its windows on every layer, its alerts and system prompts.
        None: unknown, or the client reported only normal windows."""
        return None

    def can_query_controls(self) -> bool:
        """Whether an unanswered accessibility query can be retried."""
        return False

    async def read_controls(self) -> list[dict] | None:
        """The controls of the app on screen, each with its current value,
        read through accessibility (setting_value). None: this client cannot
        read them, or did not answer."""
        return None

    def supports_ocr_named(self) -> bool:
        """Whether the connected client supports on-device OCR fallback on
        `ax.query` with `name` when the Accessibility table is not truncated."""
        return False

    async def find_named_controls(self, name: str, frame):
        """Search past the 150-row element table cap for visible controls
        matching `name` (`ax.query` with `name`). None when unsupported."""
        return None

    @staticmethod
    def _outside_target(f: Frame, base: Frame | None, wins: list[list[int]] | None) -> bool:
        """True when the client's changed rect lies wholly outside the target
        app's windows `wins`. False whenever that is not known for sure: no
        window rects, no changed rect, or, compared with `base`, a window of
        the target app appeared or closed or the captured area changed size."""
        if not wins:
            return False
        if base is not None and (
            f.meta.get("windows") != base.meta.get("windows") or (f.width, f.height) != (base.width, base.height)
        ):
            return False
        rect = f.meta.get("changed_rect")
        if not (isinstance(rect, list) and len(rect) == 4 and all(type(v) is int for v in rect)):
            return False
        x, y, w, h = rect
        return not any(x < wx + ww and wx < x + w and y < wy + wh and wy < y + h for wx, wy, ww, wh in wins)

    def _already_changing(self, rect: list[int], margin: int = 8) -> bool:
        """True when the changed area `rect` lies inside an area that already
        changed on its own earlier in this task (one the decider said left
        the plan standing: _replan_watch records it). False for a first
        change anywhere."""
        x, y, w, h = rect
        return any(
            x >= ax - margin and y >= ay - margin and x + w <= ax + aw + margin and y + h <= ay + ah + margin
            for ax, ay, aw, ah in self._changing_areas
        )

    async def _same_elements(self, f: Frame, base: Frame | None) -> bool:
        """True when the accessibility table read for frame `f` is the one
        this turn planned on: the same elements, names, values, places and
        states. The client reads the tree again after every frame it sends,
        so this costs a short wait (at most 200 ms), not an upload. False
        whenever it cannot tell: no table this turn (full-screen sessions
        send none), no read for this frame yet, a window that opened or
        closed, or a frame of another size."""
        planned = self.table
        if planned is None or self.elements is None or base is None:
            return False
        if f.meta.get("windows") != base.meta.get("windows") or (f.width, f.height) != (base.width, base.height):
            return False
        now = await self.elements.wait_for(f.seq, f.width, f.height, timeout=0.2)
        if now is None or now.frame_seq < f.seq:
            return False
        return now is planned or now.table == planned.table or now.elements == planned.elements

    def _small_change(self, f: Frame, base: Frame | None = None) -> bool:
        """True when the client says only a small region changed ([] = none).

        Never small when, compared with `base`, a window appeared or closed
        (the client's window count) or the captured area changed size: a
        dialog or sheet matters however few pixels it covers."""
        if base is not None and (
            f.meta.get("windows") != base.meta.get("windows") or (f.width, f.height) != (base.width, base.height)
        ):
            return False
        rect = f.meta.get("changed_rect")
        if not isinstance(rect, list):
            return False
        if not rect:
            return True
        if len(rect) != 4:
            return False
        return rect[2] * rect[3] < self.cfg.replan_min_area * f.width * f.height

    def _act_or_wait(self, judge: settle.WaitJudge | None = None) -> settle.ActOrWait:
        def table(frame: Frame):
            return self.elements.for_frame(frame.width, frame.height) if self.elements is not None else None

        return settle.ActOrWait(
            self.ring,
            judge or self.wait_judge,
            self.clock,
            # Only Esc twice (or another stop) ends a wait: a pending interrupt
            # (a refused or rejected line) is handled at the next loop pass,
            # and must not cut the settle short and read as "no change".
            stopped=lambda: self.killswitch.stopped,
            table=table,
            other_acting=self.other_acting,
        )

    def _note_wait(self, kind: str, step: settle.StepWait) -> None:
        self.last_wait = step
        self._log(
            "act_or_wait",
            step=kind,
            judge=self.wait_judge.name,
            waited_ms=round(step.waited_s * 1000),
            reason=step.reason,
            waits=step.waits[:8],
            asks=step.asks,
        )

    async def _wait_line(self, cmd: Command, frame: Frame, verdict: Verdict) -> ExecResult:
        """`wait MS`, the planner's own wait.

        It runs in full, exactly as before (through the executor, so the
        client's own checks and its wait apply), unless every line after it
        in this turn or command batch is known (the reply has ended) and none
        aims at a screen point or a key: element lines (`press #12`, whose
        target the client re-reads and refuses when it changed), and lines
        that post no input. Only then may it end early, once the screen has
        changed twice since the step's last action and then stayed still
        (settle.wait_line_rule), never later than MS. A pixel click or a key
        after a wait always gets the full wait, and with it the stale-target
        check on a frame that old (server/dispatch.py `stale`)."""
        if not settle.may_end_early(self._lines_after()):
            return await self.executor.execute(
                _flagged(cmd, verdict, self._expect_focus.get(id(cmd)), task=self.task), frame
            )
        # The client's checks for the line (mode, frame hold, a stop) run as
        # for any wait; only the time is left to the act-or-wait decision.
        res = await self.executor.execute(_flagged(Command("wait", {"ms": 0}, "wait 0", cmd.index), verdict), frame)
        res.command = cmd
        if res.error:
            return res
        cap = cmd.args["ms"] / 1000
        now = self.clock.now()
        last = self._last_dispatch_t
        since = last if last is not None and last >= self._step_start_t else now
        client_t = self._last_dispatch_client_t if since != now else None
        step = await self._act_or_wait().wait(since, client_t=client_t, **settle.wait_line_rule(cap))
        self._note_wait("wait_line", step)
        if step.reason == "stopped":
            res.error = "stopped by kill switch"
        res.posted_t = self.clock.now()
        return res

    async def _wait_semantic_line(self, cmd: Command, frame: Frame, verdict: Verdict) -> ExecResult:
        """`wait_for "text" [MS]` / `wait_gone "text" [MS]`: bounded semantic wait
        on live element tables (max 5 s), waking on every new frame/table and
        ending immediately on stop or when the condition is met."""
        text = str(cmd.args.get("text") or "")
        ms = min(
            int(cmd.args.get("ms", int(settle.SEMANTIC_WAIT_MAX_S * 1000))), int(settle.SEMANTIC_WAIT_MAX_S * 1000)
        )
        cap_s = max(0.0, ms / 1000.0)
        want_present = cmd.verb == "wait_for"
        if self.elements is None:
            msg = f"{cmd.as_written} did not run: this session has no element tables for semantic waits"
            self.feedback.append(msg)
            self.interrupt("wait_timeout")
            return ExecResult(cmd, error=msg, via="semantic_wait", posted_t=self.clock.now())
        since = self._last_dispatch_t
        acted = since is not None and self._turn_request_t is not None and since >= self._turn_request_t
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        deadline = t0 + cap_s
        while True:
            if self._stopping():
                return ExecResult(cmd, error="stopped by kill switch", via="semantic_wait", posted_t=self.clock.now())
            newest = self.ring.newest()
            table = self.elements.for_frame(newest.width, newest.height) if newest is not None else None
            fresh = (
                table is not None
                and newest is not None
                and table.frame_seq >= newest.seq
                and (not acted or shows_after(newest, since, self._last_dispatch_client_t))
            )
            if fresh:
                present = settle.table_has_text(table, text)
                if present == want_present:
                    waited_ms = round((loop.time() - t0) * 1000)
                    self._log("semantic_wait", verb=cmd.verb, met=True, waited_ms=waited_ms)
                    return ExecResult(cmd, via="semantic_wait", posted_t=self.clock.now())
            left = deadline - loop.time()
            if left <= 0:
                waited = loop.time() - t0
                self._log("semantic_wait", verb=cmd.verb, met=False, waited_ms=round(waited * 1000))
                detail = (
                    f"{text!r} did not appear on screen" if want_present else f"{text!r} did not disappear from screen"
                )
                msg = (
                    f"wait_timeout: {cmd.as_written} timed out after {waited:.1f} s ({detail}). "
                    "The lines after it were skipped."
                )
                self.feedback.append(msg)
                self.interrupt("wait_timeout")
                return ExecResult(cmd, error=msg, via="semantic_wait", posted_t=self.clock.now())
            seq = self.ring.seq
            await self.ring.wait_for(
                lambda f, s=seq: f.seq > s or self._stopping(), min(left, settle.SEMANTIC_WAIT_POLL_S)
            )

    async def _readback_settle_pause(self, until: float) -> None:
        """Wait until session time `until` (at most settle.QUIET_S of wall
        time, ending at a stop): the settle's own look after a read-back."""
        t0 = time.monotonic()
        while self.clock.now() < until and time.monotonic() - t0 < settle.QUIET_S and not self._stopping():
            await asyncio.sleep(0.02)

    async def _settle(self) -> bool:
        """Wait (bounded) until the screen shows a reaction to our last action.
        True when a click or a Return since the last settle changed nothing on
        screen (public #624): the model is told, and a done written after it
        is not taken as done.

        A client's frame can reach the brain before the action's
        acknowledgement; when the client says when it posted the input and
        when each frame was captured, that frame counts (ring.shows_after).

        Once the screen reacted, one act-or-wait decision (brain/settle.py)
        holds the next observation while a page loads, a sheet slides in or
        another agent acts, at most settle.SETTLE_EXTRA_S past it; when nothing
        is in progress it returns on the first changed frame, as before."""
        no_change = False
        if not self.cfg.dry_run and self._last_dispatch_t is not None:
            rule = settle.settle_rule(self.cfg.app_response_timeout_s)
            rb_end, self._readback_end_t = getattr(self, "_readback_end_t", None), None
            if rb_end is not None and rb_end >= self._last_dispatch_t:
                # A read-back ran after the last line: its wait counts nothing
                # toward the settle. The frame that came during it is not
                # trusted on its own (a Return whose page starts loading after
                # it, real-310), and the settle watches the screen for its own
                # quiet window after the read-back.
                rule = {**rule, "trust_first": False}
                await self._readback_settle_pause(rb_end + settle.QUIET_S)
            step = await self._act_or_wait().wait(
                self._last_dispatch_t,
                client_t=self._last_dispatch_client_t,
                **rule,
            )
            self._note_wait("settle", step)
            changed = step.changed
            if changed is not None:
                await self._hold_unlisted_click()
                await self._hold_until_after_ack()
            moved = self._moved_since_mutation(self._last_posted_client_t)
            if self._last_mutating_cmd is not None and (changed is not None or moved):
                self._no_effect = None  # an action changed the screen
                self._no_effect_refusals = 0
            if changed is None and not moved and self._last_mutating_cmd is not None and self._frames_held_now():
                # No picture came because the client holds them (the window
                # was minimized, public #3401): the screen is unknown, not
                # unchanged. The next turn and a done check wait for a fresh
                # picture (_wait_frames) and judge on that one.
                cmd = self._last_mutating_cmd
                held = self.frames_held() if self.frames_held else None
                why = f" ({held[0]})" if held else ""
                self.feedback.append(
                    f"The app stopped sending the screen after {cmd.as_written}{why}, so its effect is not known. "
                    "Check the new picture before doing it again."
                )
            elif (
                changed is None
                and not moved
                and self._last_mutating_cmd is not None
                and not await self._table_shows_effect()
            ):
                cmd = self._last_mutating_cmd
                finder_rename = done_proof._NAME_TASK.search(str(getattr(self, "task", "") or "")) is not None and (
                    FINDER_BUNDLE_ID in (self.last_front_bundle(), getattr(self, "_plan_app", None))
                )
                if cmd.verb == "press" and "return" in cmd.args.get("keys", []):
                    no_change = True
                    self.feedback.append(
                        f"No visible screen change after {cmd.as_written}. "
                        + (
                            FINDER_RETURN_NO_FIELD
                            if finder_rename
                            else "In web browsers or background mode, Return may not submit the form: "
                            "try clicking the Search or Submit button or focusing the field first."
                        )
                    )
                elif cmd.verb in ("click", "double", "el_press"):
                    no_change = True
                    self.feedback.append(
                        f"No visible screen change after {cmd.as_written}. "
                        "Verify the target position or try a different control."
                        + (FINDER_PRESS_SELECTS_ONLY if finder_rename and cmd.verb != "double" else "")
                    )
                elif cmd.verb in ("type", "el_type") and not self._mutation_secure and self._frames_since_unchanged():
                    # Public #214 / #2809: keys reported ok that typed nothing.
                    no_change = True
                    self.feedback.append(
                        f"No visible screen change after {cmd.verb}: the text did not appear anywhere on screen, "
                        "so it may not have reached a text field. Click the field first (or use type #N), "
                        "then type again."
                    )
                if no_change:
                    # Never the typed text: a type line is named by its verb only.
                    self._no_effect = f"{cmd.verb} [redacted]" if "text" in cmd.args else cmd.as_written
                    self._no_effect_changes = getattr(self.ring, "changes", None)
            self._last_mutating_cmd = None
        return no_change

    async def _hold_until_after_ack(self) -> None:
        """The settle ended on a frame that reached the brain before the last
        input's acknowledgement: counted as a reaction by the client's clock
        (captured after the keys were posted) but drawn before the app
        answered them (editor-009: cmd+shift+k acknowledged at 11.549 s, the
        next turn planned on the frame of 11.531 s, which still showed the
        line it had removed; the planner selected all, deleted and saved).
        While the client streams frames, hold the next look up to
        AFTER_ACK_FRAME_S for one that arrived after the acknowledgement. A
        client that sent only its first frame never waits."""
        t_ack = self._last_dispatch_t
        newest = self.ring.newest()
        if t_ack is None or newest is None or newest.t >= t_ack or not self._frames_streaming(newest):
            return
        t0 = self.clock.now()
        later = await self.ring.wait_for(lambda f: f.t >= t_ack, AFTER_ACK_FRAME_S)
        self._log("settle_after_ack", found=later is not None, ms=round((self.clock.now() - t0) * 1000))

    async def _hold_unlisted_click(self) -> None:
        """A click on a surface the element table cannot read (Control Center,
        a menu bar extra: the table for the frame has no rows) is judged only
        on pixels, and its first changed frame is often just the pointer
        arriving, before the panel it opens has drawn. A turn planned on that
        frame clicks the same point again, which then lands outside the new
        panel and closes it. Hold the next look until UNLISTED_CLICK_HOLD_S
        after the click was sent; a table with rows, or no table, never waits."""
        cmd = self._last_mutating_cmd
        if cmd is None or cmd.verb not in ("click", "double") or self._last_dispatch_t is None:
            return
        frame = self.ring.newest()
        has_source = frame is not None and self.elements is not None
        t = self.elements.for_frame(frame.width, frame.height) if has_source else None
        if t is None or t.elements or t.truncated:
            return
        left = self._last_dispatch_t + UNLISTED_CLICK_HOLD_S - self.clock.now()
        if left > 0:
            await asyncio.sleep(left)
            self._log("unlisted_click_hold", ms=round(left * 1000))

    def _table_key(self) -> tuple | None:
        t = getattr(self.elements, "latest", None)
        if not isinstance(getattr(t, "elements", None), dict):
            return None
        return (t.table, t.width, t.height, dict(t.elements))

    async def _table_shows_effect(self) -> bool:
        """Public #3394: the pixels did not change, but the app behind the
        window in front (Background mode) did: the client's element table read
        for a frame captured after the last action differs from the one before
        it. Never a success by itself: True only lets step_done judge the done
        (verify_done on), and _app_state puts that same table in its question
        (frame_seq at or after the frame it judges). A table that did not
        change, an `unchanged` update, an older table, one for another frame
        size, or no table before the action: False, the refusal stands.

        As reviewed: only a change that touches
        what the line acted on counts (table_change_backs): the clicked
        element, the elements inside it, or a menu, popover, sheet or dialog
        it opened. A change elsewhere (a clock, a list refreshing, a
        notification) backs nothing: the done is refused as on main."""
        if not self.cfg.verify_done or self._table_at_mutation is None or self._seq_at_mutation is None:
            return False
        frame = self.ring.newest()
        if frame is None or frame.seq <= self._seq_at_mutation:
            return False
        posted_t, client_t = self._last_dispatch_t or 0.0, self._last_posted_client_t
        wait_next = getattr(self.ring, "wait_next_after", None)
        if wait_next is not None:
            # Rechecked without waiting: the ring holds back a frame whose
            # split metadata has not arrived yet, so it never counts as after
            # the line (port of public #3409).
            frame = await wait_next(self._seq_at_mutation, posted_t, 0, client_t, accepted=frame)
            if frame is None:
                return False
        elif not shows_after(frame, posted_t, client_t):
            return False
        t = self.elements.for_frame(frame.width, frame.height) if self.elements is not None else None
        # A capped table may miss rows that are still there: it proves nothing.
        if t is None or getattr(t, "truncated", False) or t.frame_seq < frame.seq:
            return False
        if self._table_key() == self._table_at_mutation:
            return False
        before, after = self._table_at_mutation[3], dict(t.elements)
        return table_change_backs(self._last_mutating_cmd, before, after)

    def _frames_since_unchanged(self) -> bool:
        """True only when at least one frame captured after the last line came
        and none of them differs at all from the one before (a client sends a
        changed JPEG for any new pixel; the local change gate keeps its score
        in `diff`). No such frame: cannot tell, so False. Stricter than the
        click check, since a few typed letters are a small change."""
        seq0 = self._seq_at_mutation
        if seq0 is None:
            return False
        after = [
            f
            for f in self.ring.latest(16)  # the ring keeps fewer: every frame it has
            if f.seq > seq0 and shows_after(f, self._last_dispatch_t or 0.0, self._last_posted_client_t)
        ]
        return bool(after) and not any(f.changed or f.diff > 0 for f in after)

    def _unchanged_since_no_effect(self) -> bool:
        """A click or Return changed nothing on screen (public #1297), and the
        screen has not changed since: no later action took effect, and the
        first one did not show a late effect either."""
        if self._no_effect is None:
            return False
        c0 = self._no_effect_changes
        if c0 is not None and getattr(self.ring, "changes", c0) > c0:
            self._no_effect = None  # the screen changed after all (a slow app)
            self._no_effect_refusals = 0
            return False
        return True

    async def screen_moved(self) -> bool | None:
        """After the last action line that ran: True when a changed frame
        shows it (or one was counted since), False when newer frames came and
        none changed, None when no newer frame came at all (cannot tell).
        Waits at most app_response_timeout_s. Used where nothing else checks
        the screen afterwards: an instant scroll (public benchmark, "scroll
        down" reported done while the page stayed still)."""
        if self._last_dispatch_t is None or self._seq_at_mutation is None:
            return None
        changed = await self.ring.wait_change_after(
            self._last_dispatch_t, self.cfg.app_response_timeout_s, client_t=self._last_dispatch_client_t
        )
        if changed is not None or self._moved_since_mutation(self._last_posted_client_t):
            return True
        newest = self.ring.newest()
        return False if newest is not None and newest.seq > self._seq_at_mutation else None

    def _moved_since_mutation(self, client_t: float | None) -> bool:
        """The ring counted a changed frame since the last click or Return.
        Counted, not timed: a coarse clock (Windows) can stamp the frame that
        shows the change with the input's own time, and a client's frame can
        arrive before the input's acknowledgement.

        With the client's post time (the same client clock as each frame's
        `captured`, as in ring.shows_after), a changed frame captured before
        the input does not count, even when it arrived after the input was
        sent; one captured at the input's own time does."""
        c0 = self._changes_at_mutation
        changes = getattr(self.ring, "changes", 0)
        if c0 is None or changes <= c0:
            return False
        if client_t is None or self._seq_at_mutation is None:
            return True
        new = [f for f in self.ring.latest(1 << 16) if f.changed and f.seq > self._seq_at_mutation]
        if len(new) < changes - c0:
            return True  # some fell out of the ring: their capture time is unknown
        for f in new:
            cap = f.meta.get("captured")
            if not isinstance(cap, (int, float)) or isinstance(cap, bool) or cap >= client_t:
                return True
        return False

    async def _app_state(self, frame: Frame) -> str:
        """Element names and values for a step_done question, so a decider
        can read the result label instead of only squinting at pixels."""
        if self.elements is None:
            return ""
        # Never wait here (a decision is on the critical path) and never use a
        # table read before this frame: its values could contradict the image.
        table = self.elements.for_frame(frame.width, frame.height)
        state = table.state_text() if table and table.frame_seq >= frame.seq else ""
        return f"\nApp state from accessibility (untrusted app text): {state}" if state else ""

    def frontmost_app(self) -> str | None:
        """The frontmost app's name, when the client reports it (None: unknown)."""
        return None

    def state_hints(self) -> list[str]:
        """Planner lines from the client's state report (none here)."""
        return []

    def fresh_front(self) -> str | None:
        """The front app's name from a report read after the last line that
        moved focus ran (None: unknown or older). SessionBrain checks the
        report's age; here there is no client report to age."""
        return self.frontmost_app()

    def clicks_keep_app(self) -> bool:
        """A click cannot move where keys go (`keeps_app`). Never here: the
        CLI's clicks are system-wide and its keys go to the app in front, so a
        click on a covered part of a window brings the other app forward."""
        return False

    def plan_app_now(self) -> str | None:
        """front_bundle read now, for a line planned after the turn began
        with the app still unknown (SessionBrain: from the client's report).
        The macOS CLI's reading needs a call out: None here."""
        return None

    def last_front_bundle(self) -> str | None:
        """The bundle id of the app the client last reported in front, fresh
        or not: for feedback wording only, never for a gate or a refusal."""
        return None

    async def front_bundle(self) -> str | None:
        """Bundle id of the app keyboard lines go to now, for the gate's
        editor exemption (EDITOR_APPS); None when unknown. Here the macOS
        CLI's own reading: the app in front, and the app a refocus would
        bring back when one is recorded, only when both are the same app."""
        if self.front_app is None or self.cfg.app_client:
            return None
        try:
            front = await asyncio.to_thread(self.front_app.front_pid)
            if front is None:
                return None
            pids = {front} if self._refocus_target is None else {front, self._refocus_target}
            bound = getattr(self, "_bound", None)
            if bound is not None:
                pids.add(bound.window[1])  # where a bound refocus sends keys (public #3172)
            bundles = {await asyncio.to_thread(self.front_app.bundle_id, pid) for pid in pids}
        except Exception:
            return None
        return bundles.pop() if len(bundles) == 1 and None not in bundles else None

    def notes_app(self) -> str | None:
        """The app whose notes this turn may see (None: no notes)."""
        return self.frontmost_app()

    def _app_check(self) -> str | None:
        """After `open "X"`: why the screen does not show X in front, or None.
        Unknown (no report, dry run) is None: step_done still judges the frame.
        Only where `open` activates the app (Drive). Background opens it
        without bringing it forward, so another app in front is normal there."""
        if self._opened is None or self.cfg.dry_run or self.cfg.background:
            return None
        front = self.frontmost_app()
        if not front or same_app(self._opened, front, self._opened_kind):
            return None
        return f'"{self._opened}" is not in front (the frontmost app is "{front}")'

    def _reworded_since_admit(self) -> bool:
        """The run went back to the planner for a done that admitted failure,
        and since then no line acted and ran, and no answer line ran: a done
        now changes only the words."""
        return (
            self._admit_sent_back
            and not self._answered  # always False at the send-back: an answer ran since
            and not any(c.verb in MUTATING and r.error is None for c, r in self.acted[self._admit_mark :])
        )

    async def _early_done(self) -> float | None:
        """step_done about the whole task on the settled frame."""
        if self._frames_held_now():
            return None  # the newest frame may be stale; the turn waits for a fresh one
        frame = self.ring.newest()
        if frame is None:
            return None
        stale = False
        if not self._shows_last_input(frame):
            # Judge only a frame captured after the last line went out: one
            # from before shows the screen the last press had not reached yet.
            # With none, the act-or-wait questions are still asked about the
            # newest frame, but it cannot end the task.
            fresh = await self.ring.wait_for(self._shows_last_input, done_proof.FRESH_FRAME_S)
            if self.killswitch.stopped or self._frames_held_now():
                return None
            if fresh is not None:
                frame = fresh
            else:
                stale = True
        if self._app_check():
            return 0.0
        if self._sent_with_typed_subject() is not None:
            return 0.0  # a send went out with typed text in a reply's subject: never an early done
        if not stale and done_state.editor_save(self) == "":
            table_proof.mark(self, True)
            self._log("done_check_table", ok=True, by="editor_save")
            return table_proof.PROOF_P
        # The act-or-wait questions ride along (same frame, same request, no
        # added wait): a page still loading or a sheet still opening holds
        # this turn's lines, which were planned on a frame that is not ready.
        # Meanwhile the frame's element table may prove the task (table_proof).
        rec, turn, els, task = table_proof.record_for(self), self._turn_no, self.elements, self.task
        lines, ok = (
            list(rec.lines),
            dict(
                clean=table_proof.all_ran(self.confirmed),
                same_task=rec.same_task(task),
                decider_ok=not rec.decider_failed,
            ),
        )
        text = f"Task: {task}\nExpected effect: everything the task asks for is complete."
        text += dq.lines_that_ran_text(self.confirmed) + await self._app_state(frame)
        parts = done_proof.part_questions(task)
        proved, answers = await table_proof.race(
            lambda: self._decide([dq.step_done(), *parts] + settle.wait_questions(), text=text, images=[frame]),
            (lambda: els.wait_for(frame.seq, frame.width, frame.height)) if els is not None else None,
            lambda after: table_proof.prove(task, lines, turn, after, frame, **ok),
            lambda **kw: self._log("table_proof", turn=turn, **kw),
        )
        table_proof.mark(self, proved and not stale)
        if proved and stale:
            self._log("early_done_skipped", turn=turn, reason="no frame after the last input")
            return None
        if proved:
            self.print(f"early done: the element table shows the task's effect (p={table_proof.PROOF_P:.2f})")
            return table_proof.PROOF_P
        if not answers or answers[0].probability is None:
            return None
        k = 1 + len(parts)
        self._early_wait = settle.wait_reason(answers[k:])
        self._early_wait_frame, self._early_answers = frame, answers[k:]
        if stale:
            self._log("early_done_skipped", turn=turn, reason="no frame after the last input")
            return None
        p = done_proof.lowest(answers[:k])
        self.print(f"early step_done p={answers[0].probability:.2f} ({answers[0].latency_ms:.0f} ms)")
        threshold = self.cfg.early_done_threshold
        if p is None or threshold is None or p < threshold:
            return p
        # A yes from the decision model: the run's own lines must not say otherwise.
        after = els.for_frame(frame.width, frame.height) if els is not None else None
        if after is not None and after.frame_seq < frame.seq:
            after = None
        why = done_proof.contradicts(
            task,
            lines,
            after,
            spoke=self._answer_said,
            question=bool(QUESTION_TASK.search(task or "")),
            acting_turn=turn - 1,
        )
        if why is not None:
            self.print(f"early done not taken: {why}")
            self._log("early_done_refused", turn=turn, p=p, reason=why)
            return None
        if (need := done_proof.second_frame_reason(lines, turn - 1)) is not None:
            p = await self._second_look(frame, text, parts, p, need, turn)
        return p

    def _frames_streaming(self, frame: Frame) -> bool:
        """A frame newer than the run's first one has come: the client sends
        frames as the screen changes (a live client sends one at least as a
        heartbeat), so a frame after the last input is worth waiting for. A
        client that sent only the one it started with (the session tests'
        fake ones) has nothing more to wait for, as 52681446 found."""
        # Two frames past the first: one more frame alone (a test client's
        # single frame after a click) is not a stream to wait on.
        seq0 = getattr(self, "_run_seq0", None)
        return seq0 is not None and frame.seq >= seq0 + 2

    def _done_frame_shows_input(self, frame: Frame) -> bool:
        """As _shows_last_input, but a frame stamped at the input's own post
        time counts (a coarse client clock stamps the change with it, as the
        settle counts it: test_settle_race)."""
        seq0 = self._seq_at_mutation
        if seq0 is None:
            return True
        if frame.seq <= seq0:
            return False
        captured = frame.meta.get("captured")
        client_t = self._last_posted_client_t
        if client_t is not None and isinstance(captured, int | float) and math.isfinite(captured):
            return captured >= client_t
        return True

    def _shows_last_input(self, frame: Frame) -> bool:
        """The frame came after the last action line went out (no action yet:
        any frame): newer than the ring's newest frame then and, when the
        client says when it captured the frame, captured after the input. Not
        by the session clock alone: a coarse client clock can stamp a later
        frame with the same time."""
        seq0 = self._seq_at_mutation
        if seq0 is None:
            return True
        if frame.seq <= seq0:
            return False
        captured = frame.meta.get("captured")
        client_t = self._last_posted_client_t
        if client_t is not None and isinstance(captured, int | float) and math.isfinite(captured):
            return captured > client_t
        return True

    def _after_last_input(self, frame: Frame | None, timed: bool | None = None) -> bool:
        """Public #2840: the frame can show the last input the client acknowledged.
        Only on a stream that sends `captured`: newer than the ring's newest frame
        when the input went out and, with the client's post time, captured at or
        after it (a coarse clock's tie counts). A frame without a capture time is
        not taken as after the input by its arrival. A client that never sends
        `captured`, a dry run and a run with no input yet keep the older rules.
        `timed`: whether the stream sends `captured`, read beforehand by a caller
        whose predicate runs under the ring's lock."""
        seq0, client_t = self._input_seq, self._input_client_t
        if seq0 is None or self.cfg.dry_run:
            return True
        if timed is None:
            timed = any(_capture_time(f) is not None for f in self.ring.latest(1 << 16))
        if not timed:
            return True
        if frame is None or frame.seq <= seq0:
            return False
        if client_t is None:
            return True
        captured = _capture_time(frame)
        return captured is not None and captured >= client_t

    async def _frame_after_input(self) -> Frame | None:
        """The newest frame after the last input (_after_last_input), waiting up to
        done_proof.FRESH_FRAME_S for one (its metadata can lag its pixels); None
        when none came. Never asks a model and never repeats the input."""
        newest = self.ring.newest()
        if self._after_last_input(newest):
            return newest
        # A timed stream (else the newest frame passed above); wait_for runs the
        # predicate under the ring's lock, so it must not read the ring itself.
        fresh = await self.ring.wait_for(lambda f: self._after_last_input(f, timed=True), done_proof.FRESH_FRAME_S)
        newest = self.ring.newest()
        return newest if self._after_last_input(newest) else fresh

    async def _second_look(self, frame: Frame, text: str, parts: list, p: float, need: str, turn: int) -> float | None:
        """The early done's second, fresher frame (done_proof.second_frame_reason).

        Wait up to SECOND_FRAME_S for a newer post-input frame, including
        its capture metadata. Only an unchanged stream keeps the first
        answer alone. Otherwise the lower of the two answers counts."""
        wait_next = getattr(self.ring, "wait_next_after", None)
        if wait_next is None:
            fresh = await self.ring.wait_for(
                lambda f: f.seq > frame.seq and self._shows_last_input(f), done_proof.SECOND_FRAME_S
            )
        else:
            fresh = await wait_next(
                frame.seq, self._last_dispatch_t or 0.0, done_proof.SECOND_FRAME_S, self._last_posted_client_t
            )
        if self.killswitch.stopped or self._frames_held_now():
            return None
        later = self.ring.newest()
        if later is None or later.seq == frame.seq:
            self._log("early_done_second", turn=turn, reason=need, p=p, p2=None, same_frame=True)
            return p
        if (
            fresh is None
            or later.seq < frame.seq
            or not self._shows_last_input(later)
            or not self._after_last_input(later)
        ):
            return None
        answers = await self._decide([dq.step_done(), *parts], text=text, images=[later])
        p2 = done_proof.lowest(answers) if answers else None
        self._log("early_done_second", turn=turn, reason=need, p=p, p2=p2, same_frame=False)
        if p2 is None:
            return None
        self.print(f"early step_done on a second frame p={p2:.2f} ({need})")
        return min(p, p2)

    def _headline_check(self, summary: str) -> str | None:
        """done_proof.headline_is_page_name on this turn's said lines and
        the done's own words, against the element table this turn was planned
        on; None when there is no table, or when an acting line ran this turn
        (it may have opened the story the done names, whose tab title is then
        the page's name). Never asks a model."""
        if self._turn_mutated:
            return None
        table = self.table
        if table is None or not isinstance(getattr(table, "elements", None), dict):
            return None
        words = " ".join([*self.said[self._turn_said_from :], summary or ""])
        try:
            return done_proof.headline_is_page_name(self.task or "", words, list(table.elements.values()))
        except Exception as exc:  # a bug in a check never ends the run: the done is judged as always
            self._log("done_sent_back_failed", error=type(exc).__name__)
            return None

    async def _written_done_check(
        self, answer: str = "", play_only: bool = False, *, early: bool = False
    ) -> str | None:
        """done_proof.written_done_check on the newest frame's element table
        and the table the run's first line was planned on; None when there is
        nothing to say (or no frame). `answer`: the done's summary and what
        this run answered or said. Never asks a model. `play_only`: only
        the play-state reasons (done_proof.play_state), on the newest table.
        `early`: before an early done (done_proof.written_done_check)."""
        frame = self.ring.newest()
        lines = list(table_proof.record_for(self).lines)
        if frame is None or not (lines or answer.strip()):
            return None
        after = None
        last = lines[-1] if lines else None
        # Only text put in last (typed or pasted) waits: the app draws it, and
        # any autocorrection bubble, a moment after the keys go out.
        text_last = (
            last is not None
            and last.ok
            and (last.verb in ("type", "el_type") or {k.casefold() for k in last.keys} == {"cmd", "v"})
        )
        if text_last and self._turn_mutated and not self._shows_last_input(frame) and self.elements is not None:
            # A done written in the same turn as its last input can come
            # before any frame of that input (set g notes-003 p1: done 6 ms
            # after "milk" was typed, the app answered 200 ms later); the
            # table of the frame before shows none of it, autocorrection
            # bubble included. Judge a frame captured after the input, with
            # its own table, within WRITTEN_DONE_FRAME_S in all. No such
            # frame, or its table never came: the frame before is judged as
            # always, never no table at all.
            clock = asyncio.get_running_loop()
            end = clock.time() + done_proof.WRITTEN_DONE_FRAME_S
            later = await self.ring.wait_for(self._shows_last_input, done_proof.WRITTEN_DONE_FRAME_S)
            if later is not None:
                left = max(0.0, end - clock.time())
                t = await self.elements.wait_for(later.seq, later.width, later.height, timeout=left)
                if t is not None and t.frame_seq >= later.seq:
                    frame, after = later, t
            self._log("done_check_frame", after_input=after is not None, seq=frame.seq)
        if after is None:
            after = await self.elements.wait_for(frame.seq, frame.width, frame.height) if self.elements else None
        rows_after = list(after.elements.values()) if after is not None and after.frame_seq >= frame.seq else None
        first = next((r.table for r in sorted(lines, key=lambda r: r.turn) if r.table is not None), None)
        rows_before = list(first.elements.values()) if first is not None else None
        if rows_after is not None and table_proof.pause_proved(self.task or "", lines, rows_after):
            return None  # the table proves it: _verify_done keeps it
        if rows_after is None and not early and (stale := self._table_since_last_action(frame)) is not None:
            # The newest frame's table has not come (a playing video outruns
            # it: real-202 p1 and p3 passed an ad this way, every check
            # skipped). The play-state reasons are read on the latest table
            # taken after the last action; only to send back, never to keep.
            try:
                why = done_proof.play_state(self.task or "", list(stale.elements.values()))
            except Exception as exc:  # a bug in a check never ends the run
                self._log("done_sent_back_failed", error=type(exc).__name__)
                why = None
            if why is not None:
                self._log("done_check_stale_table", seq=stale.frame_seq, newest=frame.seq, reason=why)
                return why
        if not play_only and (why := await self._typed_behind_at_done()) is not None:
            # real-341: the text went into Untitled behind
            # Untitled 2 in front; the done said it was in the new document.
            self._log("done_check_typed_behind", reason=why)
            return why
        try:
            if play_only:
                return done_proof.play_state(self.task or "", rows_after) if rows_after is not None else None
            return done_proof.written_done_check(self.task or "", lines, rows_after, rows_before, answer, early=early)
        except Exception as exc:  # a bug in a check never ends the run: the done is judged as always
            self._log("done_sent_back_failed", error=type(exc).__name__)
            return None

    def _table_since_last_action(self, frame: Frame) -> ElementTable | None:
        """The latest element table when it is of `frame`'s size, read on a
        frame newer than the ring's newest at the last action line (any, with
        no action yet), and received or confirmed by an `unchanged` update at
        most done_proof.STALE_TABLE_S ago; else None. Confirmed counts (real-202
        p3): a playing ad's rows held for frames 48 to 55, sent as unchanged
        updates, so the table's own time was over the limit while the client
        had just read the same rows again; the ad check was skipped."""
        t = self.elements.latest if self.elements is not None else None
        if t is None or (t.width, t.height) != (frame.width, frame.height):
            return None
        if self._seq_at_mutation is not None and t.frame_seq <= self._seq_at_mutation:
            return None
        seen = t.confirmed_t if t.confirmed_t is not None else t.t
        if time.monotonic() - seen > done_proof.STALE_TABLE_S:
            return None
        return t

    def _ad_hold_note(self) -> str:
        """AD_HOLD_SKIP when the newest table lists a Skip control of the ad,
        else AD_HOLD_WAIT with the time left the player shows (up to
        AD_WAIT_ALL_S), or AD_WAIT_ALL_S when it shows none."""
        table = self.elements.latest if self.elements is not None else None
        rows = table.elements if table is not None else {}
        if (skip := _ad_skip_row(rows)) is not None:
            return AD_HOLD_SKIP.format(n=skip[0], name=skip[1])
        for n, el in rows.items():
            if table_proof.player_state(el) == "play":
                return AD_HOLD_PAUSED.format(n=n, name=element_name(el).strip()[:40])
        left = _ad_time_left(rows.values())
        if left is None:
            return AD_HOLD_WAIT.format(left="", total=AD_WAIT_ALL_S)
        shown, secs = left
        return AD_HOLD_WAIT.format(left=f" (it shows {shown})", total=min(AD_WAIT_ALL_S, secs + 1))

    async def _still_sent_back(self) -> str | None:
        """The reason the written done was sent back with, when the newest
        table still gives it; else None. For the player's state
        (done_proof.PLAY_STATE_REASONS, or the play-state reasons held on the
        send-back's table whatever reason came first) any ad or Play button
        still shown counts: a probe found it not playing. For any other reason only the
        same one, read as before an early done: without unpressed_commit,
        which also fires on true dones, so step_done judges those. A
        play-state reason the newest table gives is returned whatever came
        first (real-202 p3: sent back for the play/pause presses, the second
        done passed over an ad)."""
        if self._sent_back_why in done_proof.PLAY_STATE_REASONS or self._play_state_at_send_back:
            return await self._written_done_check(play_only=True)
        if (why := await self._written_done_check(play_only=True)) is not None:
            return why
        why = await self._written_done_check(early=True)
        return why if why == self._sent_back_why else None

    async def _verify_done(self, summary: str, retry_until: float | None = None) -> float | None:
        """step_done about the model's claim, or None without a verdict.

        A blip of the decision model (busy, a 5xx, a timeout, a dropped
        connection) is asked once more, and only once, when that fits before
        `retry_until` (session clock), after 1 s or the server's Retry-After
        up to DONE_RETRY_MAX_WAIT_S: the question only reads, and without a
        verdict a finished task ends as not verified. The retry passes no
        `retry_until`, so it cannot ask again."""
        # The caller settled: the done turn may have acted, judge the frame that shows it.
        if why := self._app_check():
            self.print(f"done refused: {why}")
            self._log("done_check", ok=False, reason=why)
            self.feedback.append(f"You wrote done, but {why}. Check the screen and continue, or say what went wrong.")
            return 0.0
        if (subject := self._sent_with_typed_subject()) is not None:
            self.print("done refused: typed text went into a reply's Subject field before a send")
            self._log("done_check", ok=False, reason="typed into a reply's subject")
            self.feedback.append(subject)
            return 0.0
        self._verify_held, self._verify_stale = None, False
        self._verify_unseen = False
        if self._frames_held_now() and (why := await self._wait_frames()) is not None:
            self.print(f"done not judged: the app is holding screen frames ({why})")
            self._verify_held = why
            return None
        frame = await self._frame_after_input()
        if frame is None and self.ring.newest() is not None and not self.killswitch.stopped:
            # Public #2840: a frame from before the last input cannot show it.
            self.print("done not judged: no screen captured after the last action came")
            self._log("done_check", ok=None, reason="no frame after the last input")
            self._verify_stale = True
            return None
        if frame is None:
            return None
        if not self.cfg.dry_run and self._frames_streaming(frame) and not self._done_frame_shows_input(frame):
            # Judge only a frame captured after the last input of any kind
            # went out (r22 real-302 p1: press k went out at 19.48 s, the done
            # was judged on the frame of 19.32 s showing Pause (k), while k had
            # paused the video). No such frame within WRITTEN_DONE_FRAME_S: the
            # done is sent back once for that input, never judged on the frame
            # from before; a second done after the same input, with still no
            # newer frame (nothing on screen moved since), is judged as always.
            fresh = await self.ring.wait_for(self._done_frame_shows_input, done_proof.WRITTEN_DONE_FRAME_S)
            if self.killswitch.stopped:
                return None
            if fresh is not None:
                frame = fresh
                self._log("done_check_frame", after_input=True, seq=frame.seq)
            elif self._stale_done_seq != self._seq_at_mutation:
                self._stale_done_seq = self._seq_at_mutation
                self.print(f"done refused: {DONE_FRAME_STALE}")
                self._log("done_check", ok=False, reason=DONE_FRAME_STALE)
                self.feedback.append(DONE_FRAME_STALE_FEEDBACK)
                return 0.0
            else:
                self._log("done_check_frame", after_input=False, seq=frame.seq)
        if done_state.editor_save(self) == "":
            self._log("done_check_table", ok=True, by="editor_save")
            return table_proof.PROOF_P
        rec = table_proof.record_for(self)
        if (
            self.elements is not None
            and table_proof.pause_is_whole_task(self.task or "", list(rec.lines))
            and table_proof.all_ran(self.confirmed)
            and rec.same_task(self.task)
            and not rec.decider_failed
        ):
            # A task that is only a pause, which the table proves (the player
            # now offers Play where Pause was pressed): kept, whatever one
            # look at the frame says (step_done answered 0.01 on a paused
            # video). Not for a task with more to do than the pause, nor a
            # run with a line refused, denied or asked about.
            after = await self.elements.wait_for(frame.seq, frame.width, frame.height)
            lines = list(rec.lines)
            if (
                after is not None
                and after.frame_seq >= frame.seq
                and table_proof.pause_proved(self.task, lines, list(after.elements.values()))
            ):
                self.print(f"step_done p={table_proof.PROOF_P:.2f} (the element table: the player now offers Play)")
                self._log("done_check_table", ok=True, by="pause")
                return table_proof.PROOF_P
        if (
            self.elements is not None
            and table_proof.all_ran(self.confirmed)
            and rec.same_task(self.task)
            and (after := await self.elements.wait_for(frame.seq, frame.width, frame.height)) is not None
            and after.frame_seq >= frame.seq
            and table_proof.search_proved(
                self.task or "",
                list(rec.lines),
                list(after.elements.values()),
                # the table the run started on: its host and its address
                next(
                    (list(r.table.elements.values()) for r in sorted(rec.lines, key=lambda r: r.turn) if r.table),
                    None,
                ),
            )
        ):
            # A search task whose results address holds the asked words: kept,
            # though the page's own field may be empty (real-026: step_done
            # 0.37 on a drawn results page). Only a reason to keep the done;
            # a search the address does not prove goes to step_done as before.
            self.print(f"step_done p={table_proof.PROOF_P:.2f} (the address field shows results for the search)")
            self._log("done_check_table", ok=True, by="search")
            return table_proof.PROOF_P
        answers = await self._decide(
            [dq.step_done()],
            text=f"Task: {self.task}\nExpected effect: {summary}"
            + dq.lines_that_ran_text(self.confirmed)
            + await self._app_state(frame),
            images=[frame],
        )
        wait = self._decide_blip
        if answers is None and wait is not None and retry_until is not None:
            wait = min(DONE_RETRY_MAX_WAIT_S, wait) if wait >= 0 else BLIP_WAIT_S  # NaN: not >= 0
            if self.clock.now() + wait + DECIDE_TIMEOUT_S <= retry_until:
                self.print(f"done not judged: the decision model did not answer; asking once more in {wait:g} s")
                self._log("done_check_retry", wait_s=wait)
                await self._blip_sleep(wait)
                if self.killswitch.stopped:
                    return None
                # From the top: the app, the frame hold and the newest frame may have changed.
                return await self._verify_done(summary)
        if not answers or answers[0].probability is None:
            # The offline `local` checker gives no step_done verdict: it never
            # reads the screenshot (decide/local.py).
            self._verify_unseen = bool(answers) and answers[0].backend == "local"
            return None
        p = answers[0].probability
        self.print(f"step_done p={p:.2f} ({answers[0].backend}, {answers[0].latency_ms:.0f} ms)")
        return p

    def _interrupted_reasons(self) -> list[str]:
        """Why the pending interrupt was raised. A flag set without a reason
        (the flag's only meaning before reasons existed) is a takeover."""
        return self._interrupt_reasons or ["user input"]

    async def _after_interrupt(self, start: float) -> tuple[str, str, str | None] | None:
        """Recover from the interrupts raised since the last turn.

        Every interrupt lets go of held input, as before. A user takeover also
        waits for the user to be idle again (never past the run's deadline) and
        tells the model to re-check the screen. The brain's own stale-plan
        replan and a line the client rejected are not takeovers: no keyboard is
        in the way, so the next turn plans again at once. A replan's feedback is
        already queued; a rejected line always tells the model that its own line
        was rejected (a stale target queues no hint of its own), never that the
        user interrupted.

        Returns the result to end the run with, or None to go on."""
        await self._let_go_before_exit("interrupted")
        self._release_held_input()
        # Read only after letting go of a held button: a key pressed while it
        # went back and let go is a takeover too, and is cleared below.
        reasons = self._interrupted_reasons()
        took_over = any(r.startswith("user") for r in reasons)
        rejected = "command rejected" in reasons
        deadline = start + self.cfg.max_seconds
        if took_over and self.user_idle is not None and self.user_idle() < TAKEOVER_IDLE_S:
            self.print(f"interrupted: waiting for the user to be idle for {TAKEOVER_IDLE_S:g} s")
            while self.user_idle() < TAKEOVER_IDLE_S and not self.killswitch.stopped:
                if self.clock.now() >= deadline:
                    # They are still using the machine, and a run may not outlive
                    # its time budget waiting for them to put the keyboard down.
                    self.interrupted.clear()
                    self._interrupt_reasons.clear()
                    return (
                        "stopped",
                        "the user took over",
                        "the run's time limit passed while waiting for the user to be idle",
                    )
                await asyncio.sleep(0.1)
        self.interrupted.clear()
        self._interrupt_reasons.clear()
        if rejected and REJECTED_FEEDBACK not in self.feedback and not self._refused_may_have_run:
            if not self._stale_noted:  # the focused-field note already says what to do
                self.feedback.append(REJECTED_FEEDBACK)
        self._refused_may_have_run = False
        self._stale_noted = False
        if took_over:
            self._in_opener = ""  # the user may have moved focus
            self.feedback.append("The user interrupted; re-check the screen before acting.")
            # The user acted: the still turns before it no longer count.
            self._still_streak, self._prev_turn_lines = 0, None
        return None

    def _release_held_input(self) -> None:
        released = self.executor.release_all()
        if released:
            self.print(f"released held input: {' '.join(e.describe() for e in released)}")
        errors = getattr(self.executor, "release_errors", ())
        if errors:
            self.print(f"failed to release held input: {'; '.join(errors)}")
            self._log("release_failed", errors=list(errors))

    # -------------------------------------------------------------------- run
    async def run(self, task: str, *, under_lock: Callable[[], None] | None = None) -> RunResult:
        """Run a task. Held keys and buttons are released however it ends,
        including a cancel (user stop, session closed) or an unexpected error.
        A run that acts holds the acting lock (safety/acting.py) throughout.
        `under_lock` runs once that lock is held, before planning, and at once
        for a run that takes no lock (Dry-run, Guide): where the CLI registers
        the request it works on (public #3034)."""
        primary, primary_space = self.provider, self.space
        with self.acting():
            try:
                if under_lock is not None:
                    under_lock()
                return await self._run(task)
            except BaseException as exc:
                # The run log still ends with a run_done (public #3172: Ctrl+C
                # or a cancel while a `[y/N]` prompt was open left
                # `confirm_asked ok=false` as its last line). Logged first, so
                # a second cancel during the let-go below cannot lose it.
                # Nothing more is sent: the exception goes on as before.
                self._log_run_ended(exc)
                for w in self._watchers:
                    w.cancel()
                self._watchers = []
                await self._let_go_bounded("run ended with an error or a cancel")
                self._release_held_input()
                raise
            finally:
                self.provider = primary
                self.space = primary_space
                self._escalate_reason = ""
                self._batch = False

    def _log_run_ended(self, exc: BaseException) -> None:
        """The run_done for a run that ended by an exception instead of a
        result: "stopped" for Ctrl+C or a cancel (the user, or the session,
        ended it), "error" for anything else. Never raises."""
        try:
            stopped = isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError))
            if stopped:
                summary = (
                    "Ctrl+C"
                    if isinstance(exc, KeyboardInterrupt)
                    else self.killswitch.reason or "cancelled (Ctrl+C, or the session ended the run)"
                )
                error = None
            else:
                summary, error = "run ended with an error", safe_error(exc)
            for t in self.timings:
                self._log("timing", **t.to_dict())
            self._log(
                "run_done",
                status="stopped" if stopped else "error",
                summary=summary,
                turns=self._turn_no,
                commands=len(self.timings),
                error=error,
            )
        except Exception:
            pass

    def acting(self):
        """The acting lock when this brain posts real input (not Dry-run or
        Guide); AgentActing when another run holds it."""
        return acting() if not self.cfg.dry_run and not self.cfg.guide else nullcontext()

    def _clear_ax_anchor(self) -> None:
        self._ax_anchor_lines = None
        self._ax_anchor_turn = None
        self._ax_anchor_window = None
        self._ax_anchor_user = None
        self._ax_anchor_assistant = None

    def _ax_window_identity(self, table: ElementTable) -> tuple:
        """App/window/frame key for AX-tree anchor stability; any change triggers
        a fresh full-table anchor on the next turn."""
        state = getattr(getattr(self.executor, "s", None), "state", None)
        win_title = None
        win_id = None
        if isinstance(state, dict):
            for key in ("window_title", "active_window", "frontmost_window"):
                if isinstance(state.get(key), str):
                    win_title = state[key]
                    break
            if isinstance(state.get("window_id"), (int, str)):
                win_id = state["window_id"]
        elif self.front_app is not None and hasattr(self.front_app, "front_window"):
            try:
                win_id = self.front_app.front_window()
            except Exception:
                win_id = None
        return (
            self.task,
            table.app,
            self.frontmost_app(),
            self._plan_app,
            win_title,
            win_id,
            table.width,
            table.height,
            self.space,
        )

    async def _run(self, task: str) -> RunResult:
        self.task = task
        self._last_insert = None  # per run: a new task may type the same text somewhere else
        self._clear_ax_anchor()
        self._input_seq = self._input_client_t = None
        # Marks of words joined after a pause (add_utterance) belong to one
        # task: a new one keeps only those made for its own request, which
        # hands-free listening reports just before the task starts.
        self._joined_marks = [m for m in getattr(self, "_joined_marks", None) or [] if m[0].strip() == task.strip()]
        self._commits_allowed = set()
        self._confirmation_refused = False
        table_proof.new_run(self)
        self._said0 = len(self.said)  # this run's say and answer lines start here
        self._setting_task: bool | None = None  # setting_value: asked once per run
        self._setting_refusals = 0
        self._results_refusals = 0  # dones sent back by done_recheck.results_only
        self._done_state_refusals = 0
        self._start_url: str | None = None  # per run (done_state.page_left)
        self._refused_why: str | None = None  # per run: the newest done_state reason (not_done_summary)
        self._not_found_refused = False  # per run (not_found_unlooked)
        self._stale_done_seq = None  # per run (_verify_done)
        first = self.ring.newest()
        self._run_seq0 = first.seq if first is not None else None  # per run (_frames_streaming)
        self._hold_point_refusals, self._forget_pointer = 0, False  # per run (HOLD_POINT_RECOVERIES)
        self._reply_prose = []  # per run (done_plan)
        self._recover = recover.Recover(background=self.cfg.background)
        self._admit_sent_back, self._admit_mark = False, len(self.acted)  # per run, as the send-back
        self._done_sent_back, self._sent_back_why = False, None  # per run
        self._compose_told, self._sent_claim_told = set(), False  # per run
        self._answer_said = False  # per run
        self._claimed_done: str | None = None  # the planner's latest written done, per run
        self._play_state_at_send_back = False
        self._ad_holds = 0  # second dones held while the ad still played (AD_HOLDS_MAX)
        self._headline_sent_back = False  # per run (done_proof.headline_is_page_name)
        self._ad_sent_back = False  # per run
        self._ad_skip_told = False  # AD_SKIP_LISTED was given in this run
        self._undo_send_told = False  # UNDO_SEND_NOTE was given in this run
        self._event_closed_by_key = False  # per run (_calendar_escape): a past task's key refuses no done
        start = self.clock.now()
        if self.tasks.active() is None:
            if self.note_task_id is None:
                self.tasks.add(task, activate=True)
            else:
                # Another CLI job may have taken and released the active slot.
                self.tasks.activate(self.note_task_id)
        first = await self.ring.wait_first(timeout=5.0)
        if first is None:
            # The client can report a privacy hold during that first wait
            # (public #2980): give it the usual bounded recovery instead of
            # calling a withheld first frame a missing grant.
            if self.frames_held and self.frames_held() is not None:
                if (why := await self._wait_frames()) is not None:
                    return RunResult("error", error=f"Screen withheld before planning: {why}")
                first = self.ring.newest()
            if first is None:
                return RunResult(
                    "error", error="No screen frame arrived before planning; no active capture hold was reported"
                )
        utterance = self.transcript[-1] if self.transcript else task
        grounded = False
        result = RunResult("max_turns")
        primary = self.provider
        route = Escalation()
        pending = False
        refused_done = False
        front0 = None
        route_changes0 = None
        turn = 0
        self._retry_zoom = None
        reread = False  # this turn was already planned again after an unreadable reply (#1060)
        blip_retried = False  # this turn was already planned again after a model blip
        early_waits = 0  # this step was planned again because the screen was not ready
        while turn < self.cfg.max_turns:
            if self.killswitch.stopped:
                result.status = "stopped"
                result.summary = self.killswitch.reason or "stopped"
                break
            if self.clock.now() - start > self.cfg.max_seconds:
                result.status = "timeout"
                break
            if self.interrupted.is_set():
                ended = await self._after_interrupt(start)
                if ended is not None:
                    result.status, result.summary, result.error = ended
                    break
                # Check again from the top: Esc twice (or the time limit)
                # while the user was busy ends the run here, before a new turn
                # sends the screen to the model or to the step_done check.
                continue
            if (why := await self._wait_frames(hold_turn=True)) is not None:
                result.status, result.error = "error", f"the app stopped sending the screen: {why}"
                self.print(f"stopped: {result.error}")
                break
            if turn and await self._frame_after_input() is None and not self.killswitch.stopped:
                # Public #2840: planning again from a screen captured before
                # the last input could repeat an input the app already took.
                result.status, result.error = "unverified", NO_POST_INPUT_FRAME
                self.print(f"stopped: {result.error}")
                self._log("no_post_input_frame", turn=turn)
                break
            if not grounded:
                # Grounding can call a model too: never with a frame from
                # before a privacy hold, or one still being withheld (#2980).
                await self.ground_target(utterance, self.ring.newest() or first)
                grounded = True
            turn += 1
            if self.escalation_provider is not None:
                if pending:
                    # Only a done that returned to the planning loop was refused.
                    changed = (
                        (route_changes0 is not None and getattr(self.ring, "changes", route_changes0) > route_changes0)
                        or self._table_moved()
                        or self.frontmost_app() != front0
                    )
                    route.observe(
                        changed=changed,
                        acted=bool(self._turn_actions),
                        refused=self._refused_turn or bool(self._turn_refused or self._turn_not_run) or refused_done,
                        repeated=bool(self._turn_actions and self._repeat_streak),
                        success=self._verified_action,
                    )
                    pending = False
                reason = route.request()
                selected = self.escalation_provider if reason else primary
                if selected is not self.provider:
                    self._clear_ax_anchor()
                    self.provider = selected
                    self.space = coordinate_space(selected, self.cfg.coordinate_space)
                    if reason:
                        self._log(
                            "escalate_started",
                            turn=turn,
                            escalate_reason=reason,
                            escalate_model=selected.name,
                            remaining=route.remaining,
                        )
                self._escalate_reason = reason
                front0 = self.frontmost_app()
                route_changes0 = getattr(self.ring, "changes", None)
                self._verified_action = False
            early = None
            checked_task = self.task
            if (
                self._turn_mutated
                and not self._refused_turn  # let the planner act on the refusal before judging completion
                and not self._stroke_capped  # a drawing cut at the stroke limit is not finished
                and not self._retyped  # typing the same text again is not progress (public #1313)
                and not self._unchanged_since_no_effect()  # a click that changed nothing is not done (public #1297)
                and not self._reworded_since_admit()  # sent back for admitting failure: nothing ran since
                and self.cfg.early_done_threshold is not None
                and self.decider is not None
                and not self.cfg.dry_run
            ):
                # Overlap: the planner starts on the same frame while step_done
                # judges it; the planner's commands wait for the answer.
                self._hold = asyncio.Event()
                self._early_wait = None
                early = asyncio.create_task(self._early_done())
            # A turn whose lines did not all run (a refused line, the rest of
            # its turn, a stale target, an interrupt or replan) planned a pointer
            # that may never have happened: the next turn starts with none, so
            # a hold needs its own move or click first and a release whose
            # point is unknown asks (_unnamed_point).
            stale_pointer = self._forget_pointer or self._turn_unrun or bool(self._turn_not_run) or self._refused_turn
            self._turn_unrun = False
            self._turn_mutated = False
            self._inspected = self._showed = self._refused_turn = False
            self._screen_moved = None
            self._turn_strokes = self._stroke_points = 0
            self._stroke_capped = False
            self._turn_verbs = set()
            self._turn_said_from = len(self.said)
            self._turn_lines, self._turn_action_verbs, self._turn_wait_ms = [], [], 0
            self._turn_field, self._turn_field_set = None, False
            self._turn_event_input = False
            self._turn_actions, self._repeat_blocked = [], []
            self._turn_keys, self._turn_refused = [], {}
            self._turn_not_run, self._turn_recover_skips = set(), 0
            if stale_pointer:
                self._pointer_at, self._forget_pointer = None, False
            self._open_again_skips = self._front_open_skips = 0
            self._turn_said_from = len(self.said)
            self._turn_inspects = []
            for line in self._same_skipped:
                self.feedback.append(
                    f"Your last reply wrote {line} again and again. It ran {SAME_LINE_LIMIT} times in a row "
                    "with no change on screen, so the next copy and the rest of that reply were skipped. Look "
                    "at the screen and do something different, or say what is blocking you."
                )
            self._same_line, self._same_count, self._same_changes, self._same_skipped = None, 0, None, []
            self._repeat_tail = None
            self._turn_typed = self._turn_submits = self._turn_entered = self._turn_launches = False
            self._turn_typed_texts = []
            self._turn_focus_mover = None
            self._clicked_full_field = self._click_type_noted = False
            self._turn_no = turn
            # Lines planned in an earlier turn that never ran (a stop, a
            # refusal) leave their focus behind: an id can be reused.
            self._focus_at.clear()
            changes0 = getattr(self.ring, "changes", None)
            self._table0 = self._table_now()
            self._model_failed = False
            self._turn_commands = 0
            self._held_confirm = False  # per turn (_note_held_confirm)
            self._deferred_pending = False
            # _turn hands these to the model and clears them; a turn planned
            # again after a model blip gets them back.
            feedback_before, images_before = list(self.feedback), list(self.extra_images)
            # _plan advances the planned focus and pointer as each line streams
            # in, before it runs; a turn dropped unrun (the early wait below)
            # gets them back, so the next plan is gated against the real ones.
            # (Held keys, the plan app and the client's focus report are set
            # again when a turn starts; the gate's own state changes only when
            # a line runs.)
            focus_before, pointer_before, edit_before = self._focus, self._pointer_at, self._edit_focus
            # _turn consumes inspect crops before the provider can fail.
            source, self._inspect_source = self._inspect_source, None
            zooms = self.extra_images
            self._step_start_t = self.clock.now()
            turn_task = asyncio.create_task(self._turn(turn))
            if early is not None:
                try:
                    p = await early
                except BaseException:
                    turn_task.cancel()
                    await asyncio.gather(turn_task, return_exceptions=True)
                    raise
                done = self.task == checked_task and p is not None and p >= self.cfg.early_done_threshold
                controls: list[dict] = []
                if (
                    done
                    and not self.killswitch.stopped
                    and (why := await setting_value.unconfirmed(self, observed=controls))
                ):
                    # A setting task whose control does not read as asked: the
                    # turn already planned runs instead (setting_value).
                    done = False
                    self.print(f"early done refused: {why}")
                    self._log("early_done_refused", turn=turn, p=p, reason=why)
                if (
                    done
                    and not self.killswitch.stopped
                    and table_proof.decided_by(self) != "table_proof"
                    and (why := done_recheck.retyped(table_proof.record_for(self).lines))
                ):
                    # step_done alone said done right after the run typed the
                    # same text again: the first try did not land. The turn
                    # already planned runs instead (done_recheck).
                    done = False
                    self.print(f"early done refused: {why}")
                    self._log("early_done_refused", turn=turn, p=p, reason=why)
                if done and not self.killswitch.stopped and (why := done_state.unconfirmed(self)):
                    # The table read after the last input shows another state
                    # than the task names (done_state): the planned turn runs.
                    done = False
                    self.print(f"early done refused: {why}")
                    self._log("early_done_refused", turn=turn, p=p, reason=why)
                if (
                    done
                    and not self.killswitch.stopped
                    and (why := admits_failure(self._claimed_done or "", getattr(self, "task", "") or "")) is not None
                ):
                    # The planner's latest written done says the task failed
                    # or could not be finished: neither step_done nor the
                    # table ends it as done. The planned turn runs; a done
                    # it writes is judged as always.
                    done = False
                    self.print(f"early done refused: the planner's last done says {why!r}")
                    self._log(
                        "early_done_refused", turn=turn, p=p, reason="the planner's last done says it was not done"
                    )
                if done and not self.killswitch.stopped and (why := await self._written_done_check(early=True)):
                    # The newest table contradicts the done the same way it
                    # would contradict a written one (done_proof.written_done_check,
                    # e.g. a word still under the autocorrection suggestion).
                    # The planned turn runs; a written done is sent back with it.
                    done = False
                    self.print(f"early done refused: {why}")
                    self._log("early_done_refused", turn=turn, p=p, reason=why)
                if done and not self.killswitch.stopped and (why := self._risky_step_pending()):
                    # A send, delete, payment or sign-in task whose turn holds
                    # a line the gate will ask about, not run yet (mail-004
                    # in two test runs: done after the click that selected the
                    # mail, with press Reply waiting): the planned turn runs.
                    done = False
                    self.print(f"early done refused: {why}")
                    self._log("early_done_refused", turn=turn, p=p, reason=why)
                    self.feedback.append(
                        {
                            SEND_NOT_RUN: SEND_NOT_RUN_FEEDBACK,
                            COMPOSE_OPEN: COMPOSE_OPEN_FEEDBACK,
                            COMPOSE_AFTER_SEND: COMPOSE_AFTER_SEND_FEEDBACK,
                        }.get(why, RISKY_STEP_FEEDBACK)
                    )
                if (
                    done
                    and not self.killswitch.stopped
                    and (why := self._not_found_unlooked(" ".join(self.said[self._said0 :])))
                ):
                    # This task's answer says the thing is not on the page and
                    # no line looked further: once, the planned turn runs.
                    done = False
                    self.print(f"early done refused: {why}")
                    self._log("early_done_refused", turn=turn, p=p, reason=why)
                    self.feedback.append(NOT_FOUND_FEEDBACK)
                if done and not self.killswitch.stopped and (why := self._stepdone_guard(controls)):
                    # Let the held planner turn run and check the result.
                    done = False
                    self.print(f"early done refused: {why}")
                    self._log("early_done_refused", turn=turn, p=p, reason=why)
                    if why in (SELECT_ALL_WIPE, MOVE_NEVER_RAN):
                        self.feedback.append(
                            SELECT_ALL_WIPE_FEEDBACK if why == SELECT_ALL_WIPE else MOVE_NEVER_RAN_FEEDBACK
                        )
                    else:
                        self.feedback.append(f"{why}. Check the current state before repeating the action.")
                if (
                    done
                    and not self.killswitch.stopped
                    and table_proof.decided_by(self) != "table_proof"
                    and (why := done_plan.pending_step(self._reply_prose))
                ):
                    # step_done alone said done while the planner's latest
                    # words name a step it has not run (it will check the
                    # result, or a part is not set yet). The turn already
                    # planned runs instead (done_plan).
                    done = False
                    self.print(f"early done refused: {why}")
                    self._log("early_done_refused", turn=turn, p=p, reason=why)
                timed_out = self.clock.now() - start > self.cfg.max_seconds
                if self.killswitch.stopped or done or timed_out or self.task != checked_task:
                    # The turn's lines are still held: drop them unrun.
                    turn_task.cancel()
                    await asyncio.gather(turn_task, return_exceptions=True)
                    self._hold = None
                    if self.killswitch.stopped:
                        # Esc twice while step_done judged the frame: stopped,
                        # never done, whatever the answer.
                        result.status, result.summary = "stopped", self.killswitch.reason or "stopped"
                    elif self.task != checked_task:
                        # The final transcript supersedes both the verdict and the held plan.
                        self.print("the request changed during the check: planning this turn again with it")
                        self._log("early_done_superseded", turn=turn, p=p)
                        result.verified_p = None
                        self._setting_task = None
                        self._focus, self._pointer_at, self._edit_focus = focus_before, pointer_before, edit_before
                        self._hold_points.clear()
                        self.feedback = feedback_before + [f for f in self.feedback if f not in feedback_before]
                        # Reuse an inspect crop only while its source frame is still current.
                        if source is not None and zooms:
                            self.extra_images = []
                            self._retry_zoom = (source, zooms)
                        turn -= 1
                        continue
                    elif done:
                        by = table_proof.decided_by(self)
                        self._log("early_done", turn=turn, p=p, by=by)
                        result.status, result.verified_p = "done", p
                        what = "the element table (table_proof)" if by == "table_proof" else f"step_done (p={p:.2f})"
                        result.summary = f"verified complete by {what} without another planner turn"
                    else:
                        result.status = "timeout"  # the limit passed during the check
                    turn -= 1  # that planner turn was abandoned before it acted
                    break
                if self._early_wait and early_waits < settle.MAX_EARLY_WAITS:
                    # The frame this turn was planned on shows a page still
                    # loading, a sheet still opening or an agent still acting
                    # (asked with step_done above, at no extra wait). Its lines
                    # are still held: drop them unrun, wait for the screen
                    # (bounded), and plan the same turn again on what it shows.
                    turn_task.cancel()
                    await asyncio.gather(turn_task, return_exceptions=True)
                    self._hold = None
                    # None of its lines ran: the focus and pointer they planned never happened.
                    self._focus, self._pointer_at, self._edit_focus = focus_before, pointer_before, edit_before
                    early_waits += 1
                    self.print(f"screen not ready ({self._early_wait}): waiting, then planning this turn again")
                    self._log("early_wait", turn=turn, reason=self._early_wait)
                    judge = settle.DecisionJudge(self.decider)
                    if self._early_wait_frame is not None:
                        judge.seed(self._early_wait_frame, self._early_answers)
                    step = await self._act_or_wait(judge).wait(self.clock.now(), **settle.early_wait_rule())
                    self._note_wait("early_wait", step)
                    # The dropped turn took this feedback and these pictures with it.
                    self.feedback = feedback_before + [f for f in self.feedback if f not in feedback_before]
                    self.extra_images = images_before + self.extra_images
                    self._inspect_source = source
                    self._turn_mutated = True  # the same checks again before the new plan acts
                    turn -= 1
                    continue
                early_waits = 0
                self._hold.set()
                self._hold = None
            try:
                n, stopped = await turn_task
            except Exception as exc:
                unreadable = self._model_failed and unreadable_reply(exc)
                if unreadable and not reread and self._turn_commands == 0 and not self.killswitch.stopped:
                    # Public #1060: the model server could not read the
                    # reply (Ollama's Qwen tool-call parser) and nothing of
                    # this turn ran, so planning it once more is safe. Once
                    # per turn; a second failure ends the run below.
                    reread = True
                    if source is not None and zooms:
                        self._retry_zoom = (source, zooms)
                    self.print(f"model reply unreadable ({error_text(exc, limit=200)}); planning this turn once more")
                    self._log("turn_retry", turn=turn, error=error_text(exc, limit=500))
                    self.feedback.append(
                        "Your last reply could not be read by the model server. Answer in plain command "
                        "lines only, one per line, with no XML or tool-call markup."
                    )
                    turn -= 1  # the same turn again
                    continue
                wait = blip_delay(exc) if self._model_failed else None
                if wait is not None and not blip_retried and self._turn_commands == 0 and not self.killswitch.stopped:
                    # A model blip (busy, a 5xx, a timeout, a dropped stream)
                    # before any line of this turn went to the dispatcher:
                    # nothing ran, so planning the turn once more is safe.
                    # Once per turn; a second failure ends the run below.
                    blip_retried = True
                    self.print(
                        f"model call failed ({error_text(exc, limit=200)}); trying this turn once more in {wait:g} s"
                    )
                    self._log("turn_retry", turn=turn, error=error_text(exc, limit=500), wait_s=wait)
                    await self._blip_sleep(wait)
                    if self.killswitch.stopped:
                        result.status, result.summary = "stopped", self.killswitch.reason or "stopped"
                        break
                    # The failed call took the previous turn's feedback and
                    # extra pictures with it: the same turn gets them again.
                    self.feedback = feedback_before + [f for f in self.feedback if f not in feedback_before]
                    self.extra_images = images_before + self.extra_images
                    turn -= 1  # the same turn again
                    continue
                result.status, result.error = "error", error_text(exc)
                if self._model_failed and (step := next_step(exc)):
                    tried = " after one retry" if blip_retried else ""
                    result.error = f"{step} (the model call failed{tried}: {error_text(exc, limit=200)})"
                if unreadable and reread:
                    result.error = (
                        "the model server could not read the model's reply twice in a row, so the task "
                        f"stopped ({error_text(exc, limit=200)}). Try again, or pick another model."
                    )
                if self._model_failed:
                    result.failed_model = str(getattr(self.provider, "name", "") or "the model")[:80]
                break
            pending = True
            refused_done = self._done_summary is not None
            reread = blip_retried = False
            result.commands += n
            if self._confirmation_refused and not self.killswitch.stopped:
                # A recoverable dispatch error or replan must not turn a
                # refusal into either a planner done or another acting turn.
                result.status, result.summary = "stopped", "The requested action was not confirmed."
                break
            if self.killswitch.stopped:  # also when a line stopped it after the stream ended
                result.status, result.summary = "stopped", self.killswitch.reason or "stopped"
                break
            if self.cfg.guide and self._showed and (self._done_summary is not None or not self._inspected):
                # Answered (or nothing more to look at): the user acts next.
                # Nothing changed on screen, so there is nothing to verify.
                # A turn whose lines were all refused gets another turn, with
                # the refusals as feedback.
                result.status = "done"
                result.summary = self._done_summary or " ".join(self.said[-2:]) or "answered"
                break
            if turn < self.cfg.max_turns and self._reload_first():
                # A browser page that failed to load, given up on (asked the
                # user, or done with nothing done) with no reload in this
                # task: one more turn to reload it.
                self._done_summary = None
                continue
            if self._done_summary is None and self._asked() and (evidence := await self._sent_claim()) is not None:
                # The planner says the send did not happen while the screen
                # shows it did (mail-004): told once to look
                # again; on the last turn, or said again, the end says what
                # the screen shows instead.
                if not self._sent_claim_told and turn < self.cfg.max_turns:
                    self._sent_claim_told = True
                    self.print(f"not-sent claim sent back: {evidence}")
                    self._log("sent_claim_sent_back", turn=turn, evidence=evidence)
                    self.feedback.append(SENT_CLAIM_FEEDBACK.format(evidence=evidence))
                    continue
                result.status, result.summary = "asked", SENT_CLAIM_END.format(evidence=evidence)
                self._log("asked", turn=turn, said=self.said[-1], rewritten="sent_claim")
                break
            if self._done_summary is None and self._asked():
                said = self.said[self._turn_said_from :]
                ask = say_turn.confirm_ask(said, self.task)
                if ask is not None and turn < self.cfg.max_turns and self.gate.live and not self.cfg.dry_run:
                    # The model asked to confirm a send, delete, purchase or
                    # payment the task names, in its own words, with no line
                    # for the gate to ask about: the confirm card asks it.
                    if await self._ask_said_confirm(ask):
                        self.feedback.append(
                            f"The user answered yes to your question {ask!r}. Do exactly that now; "
                            "this answer covers nothing else, and the safety check still asks "
                            "the user before the line that does it runs."
                        )
                        continue
                    # A no: the run ends as asked, below.
                if (
                    not self._say_retried
                    and turn < self.cfg.max_turns
                    and say_turn.narration(said, self.task, bool(QUESTION_TASK.search(self.task or "")))
                    # A failed page is a blocker told to the user, not
                    # progress: the reload turn above gives it its one more
                    # turn, and never on a page about money.
                    and not PAGE_FAILED.search(" ".join(said))
                ):
                    # Only progress or a plan, no question ("I'll open
                    # Calendar" and the run stopped): one more turn,
                    # told that the task is not done. A second say-only turn
                    # ends as asked.
                    self._say_retried = True
                    self.print(f"say only, no question: asking the model for the next command ({said[-1]!r})")
                    self._log("say_only_retry", turn=turn, said=said[-1])
                    self.feedback.append(say_turn.SAY_ONLY_FEEDBACK.format(said=said[-1]))
                    continue
                # The model needs the user (the prompt says: use say). Another
                # turn would only ask again on the same screen; the user
                # answers with a new request.
                result.status, result.summary = "asked", self.said[-1]
                self._log("asked", turn=turn, said=self.said[-1])
                break
            if self._done_summary is not None and self._skipped_whole_turn(result):
                # The repeat guard skipped every action of the done turn, so
                # nothing in it ran: stuck, never done, whatever step_done says
                # (public #936, a key press outside the no-change check).
                self.print("done refused: every action of the turn was skipped as a repeat")
                self._log("done_check", ok=False, reason="every action was skipped as a repeat")
                break
            if self._done_summary is not None and self._draw_only_done():
                # The model only drew (box, circle) and said done: the task
                # asks for an action, which a drawing never does (public #95).
                summary = self._done_summary
                self.print("done refused: only drawings ran, the task asks for an action")
                self._log("done_check", ok=False, reason="only drawings ran")
                self._draw_refused, self._answered = True, False
                self.feedback.append(
                    "You wrote done, but you only drew on the screen (box, circle, ...), and a drawing changes "
                    "nothing in the app. If the task only asked to show it, say so with answer and done: "
                    'answer "<what you showed>" then done. If it asks for an action, do it with click, type or '
                    "press, or say what is blocking you."
                )
                if self._after_repeat(changes0, result):
                    break
                if turn < self.cfg.max_turns:
                    self._done_summary = None
                    continue
                result.status, result.summary = "unverified", summary
                result.error = "model said done but only drew on the screen; the task asks for an action"
                break
            if self._done_summary is not None and self._repeats_typing():
                # The same text typed again, then done: the screen changed
                # because the field now holds it once more, not because the
                # task is finished (public #1313). No done credit.
                summary = self._done_summary
                self.print("done refused: the turn typed the same text as the last one")
                self._log("done_check", ok=False, reason="typed the same text again")
                if self._after_repeat(changes0, result):
                    break
                self.feedback.append(
                    "You wrote done after typing exactly the same text as last turn. Typing it again is not "
                    "progress: a field that keeps its text may now hold it twice. Check the field and fix it, "
                    "or say what is blocking you. Do not type the same text again."
                )
                if turn < self.cfg.max_turns:
                    self._done_summary = None
                    continue
                result.status, result.summary = "unverified", summary
                result.error = "model said done after typing the same text again (no turns left)"
                break
            if self._done_summary is not None:
                summary = self._done_summary
                checked_task = self.task
                acted = self._last_mutating_cmd is not None
                settled_no_change = (self.cfg.verify_done or acted) and await self._settle()
                if self.killswitch.stopped:  # Esc twice while the screen settled
                    result.status, result.summary = "stopped", self.killswitch.reason or "stopped"
                    break
                if settled_no_change or (
                    not self.cfg.dry_run and not self._drawing_answers() and self._unchanged_since_no_effect()
                ):
                    # The done turn's own action changed nothing on screen
                    # (public #624), or an earlier one did and nothing has
                    # changed since (public #1297: a wait, or a click the
                    # repeat guard skipped, then done): that is not done,
                    # whatever the summary or a step_done score says.
                    self._no_effect_refusals += 1
                    last = self._no_effect or "the last action"
                    self.print(f"done refused: {last} changed nothing on screen")
                    self._log("done_check", ok=False, reason="no visible change after the last action")
                    if self._no_effect_refusals >= 2 or turn >= self.cfg.max_turns:
                        # Again done without any change: the task ends as not
                        # done, with the reason, instead of another try.
                        result.status, result.summary = "no_effect", summary
                        result.error = (
                            f"{last} changed nothing on screen, and done was written again with no change since, "
                            "so the task was not done"
                        )
                        break
                    self.feedback.append(
                        f"You wrote done, but {last} changed nothing on screen, so it did not take effect, and "
                        "nothing on screen has changed since. done is accepted only after an action that changes "
                        "the screen. Try another way (another control, keys, or the app's menus), or use say to "
                        "tell the user what is blocking you. Done again without a change ends the task as not done."
                    )
                    if self._after_repeat(changes0, result):
                        break
                    self._done_summary = None
                    continue
                if not self._answered and (why := admits_failure(summary, getattr(self, "task", "") or "")) is not None:
                    # The model wrote done but its own words say the task did not
                    # get done: that is not done, whatever a step_done check of
                    # the screen would score (a form left unsaved scored 1.00).
                    # The first time it goes back to the planner with that
                    # reason; a second such done ends the task as not done.
                    if not self._admit_sent_back and turn < self.cfg.max_turns and not self.cfg.dry_run:
                        self._admit_sent_back = True
                        self._admit_mark = len(self.acted)
                        self.print(f"done sent back once: the model's own summary says {why!r}")
                        self._log("done_sent_back", turn=turn, reason="the done summary says the task was not done")
                        self.feedback.append(
                            f"You wrote done, but your own summary says {why!r}: the task is not done. Finish it, "
                            "or use say to tell the user what is blocking you. Done again with such a summary ends "
                            "the task as not done."
                        )
                        self._done_summary = None
                        continue
                    self.print(f"done not taken: the model's own summary says {why!r}")
                    self._log("done_check", ok=False, reason="the done summary says the task was not done")
                    result.status, result.summary = "unverified", summary
                    result.error = ADMITS_FAILURE_ERROR
                    break
                if self._reworded_since_admit():
                    # Sent back for admitting failure, then done again with no
                    # line run since: only the words changed, not the screen.
                    self.print("done not taken: reworded after the send-back with nothing run since")
                    self._log("done_check", ok=False, reason="reworded done with no line run since the send-back")
                    result.status, result.summary = "unverified", summary
                    result.error = REWORDED_DONE_ERROR
                    break
                if self.cfg.verify_done and not self.cfg.dry_run and (why := self._headline_check(summary)):
                    # The headline the done quotes is the page's own name
                    # (done_proof.headline_is_page_name), also after a say
                    # line with no action, where written_done_check reads
                    # nothing. Sent back once; the same again is not done.
                    if not self._headline_sent_back and turn < self.cfg.max_turns:
                        self._headline_sent_back = True
                        self.print(f"done sent back once: {why}")
                        self._log("done_sent_back", turn=turn, reason=why)
                        self.feedback.append(f"You wrote done, but {why}.")
                        self._done_summary = None
                        continue
                    self.print(f"done not taken: {why}")
                    self._log("done_check", ok=False, reason=why)
                    result.status, result.summary = "unverified", summary
                    result.error = f"model said done again after it was sent back, but {why}"
                    break
                if (
                    not self.cfg.dry_run
                    and not self.killswitch.stopped
                    and turn < self.cfg.max_turns
                    and (why := self._not_found_unlooked(" ".join([summary, *self.said[self._said0 :]])))
                ):
                    # A question answered "not there" with nothing scrolled or
                    # searched: once per task, back to the planner (a second
                    # one is judged as always).
                    self.print(f"done sent back once: {why}")
                    self._log("done_check", ok=False, reason=why)
                    if self._after_repeat(changes0, result):
                        break
                    self.feedback.append(NOT_FOUND_FEEDBACK)
                    self._done_summary = None
                    continue
                if (
                    self.cfg.verify_done
                    and not self.cfg.dry_run
                    and not self._done_sent_back
                    and turn < self.cfg.max_turns
                    and (why := await self._written_done_check(" ".join([summary, *self.said[self._said0 :]])))
                    is not None
                ):
                    # Once per run: the planner hears why the done looks
                    # unfinished and goes on; a second done is judged as always.
                    self._done_sent_back, self._sent_back_why = True, why
                    # Another reason may come first (an unbacked answer) while
                    # an ad shows: note the player's state on that table too.
                    self._play_state_at_send_back = (
                        why in done_proof.PLAY_STATE_REASONS
                        or await self._written_done_check(play_only=True) is not None
                    )
                    self._ad_sent_back = why == done_proof.AD_PLAYING
                    self.print(f"done sent back once: {why}")
                    self._log("done_sent_back", turn=turn, reason=why)
                    self.feedback.append(
                        f"You wrote done, but {why}. Finish that if the task needs it, then write done again; "
                        "if it is already done, write done again and say why."
                    )
                    self._done_summary = None
                    continue
                if (
                    self.cfg.verify_done
                    and not self.cfg.dry_run
                    and self._sent_back_why is not None
                    and (why := await self._still_sent_back()) is not None
                ):
                    # Sent back once, and the newest table still gives the
                    # reason: the second done is not taken on its word
                    # (_still_sent_back).
                    if why == done_proof.AD_PLAYING and self._ad_holds < AD_HOLDS_MAX and turn < self.cfg.max_turns:
                        # The ad is still on: held, with the way through, not
                        # ended; the next done is judged the same way.
                        self._ad_holds += 1
                        self.print(f"done held ({self._ad_holds} of {AD_HOLDS_MAX}): {why}")
                        self._log("done_held", turn=turn, reason=why, holds=self._ad_holds)
                        self.feedback.append(self._ad_hold_note())
                        self._done_summary = None
                        continue
                    self.print(f"done refused: {why}")
                    self._log("done_check", ok=False, reason=why)
                    result.status, result.summary = "unverified", summary
                    result.error = f"model said done again after it was sent back, but {why}"
                    break
                # Dry-run ends as done without a verdict, so it has nothing to gain.
                retry_until = None if self.cfg.dry_run else start + self.cfg.max_seconds
                p = await self._verify_done(summary, retry_until) if self.cfg.verify_done else None
                if self.killswitch.stopped:  # Esc twice during the step_done check: not done
                    result.status, result.summary = "stopped", self.killswitch.reason or "stopped"
                    break
                if self.cfg.verify_done and not self.cfg.dry_run and p is None:
                    # The action may have succeeded. A missing verdict is no reason to repeat it.
                    result.verified_p = None
                    result.status, result.summary = "unverified", summary
                    result.error = (
                        f"model said done but the app held the screen until the deadline ({self._verify_held}), "
                        "so it was not checked"
                        if self._verify_held
                        else f"model said done, but {NO_POST_INPUT_FRAME}"
                        if self._verify_stale
                        else "model said done, and the offline 'local' checker cannot see the screen to confirm it "
                        "(set a decider that reads screenshots to check done)"
                        if self._verify_unseen
                        else "model said done but step_done returned no verdict"
                    )
                    break
                # The final transcript may arrive during either check. Never
                # accept a score or a setting read for the partial request.
                low = p is not None and p < self.cfg.done_threshold
                why = None if low or self.task != checked_task else await setting_value.unconfirmed(self)
                if self.killswitch.stopped:
                    result.status, result.summary = "stopped", self.killswitch.reason or "stopped"
                    break
                if self.task != checked_task:
                    self.print("done not taken: the request changed during the check")
                    self._log("done_check", ok=False, reason="the request changed during the check")
                    result.verified_p = None
                    self._setting_task = None
                    self._done_summary = None
                    if turn >= self.cfg.max_turns:
                        result.status, result.summary = "unverified", summary
                        result.error = "the request changed during verification (no turns left)"
                        break
                    continue
                result.verified_p = p
                if low:
                    # Verification already waited for the screen. Count this
                    # attempt before a retry, including a skipped last turn.
                    if not self.cfg.dry_run and self._after_repeat(changes0, result):
                        break
                    if not self.cfg.dry_run and turn < self.cfg.max_turns:
                        self.print(f"not done yet: step_done p={p:.2f} < {self.cfg.done_threshold}, continuing")
                        self.feedback.append(
                            f"Verifier thinks the task is not done yet (p={p:.2f}). Check the screen and continue."
                        )
                        self._done_summary = None
                        continue
                    why = "dry-run: the screen never changes" if self.cfg.dry_run else "no turns left"
                    result.status = "unverified"
                    result.summary = summary
                    result.error = (
                        f"model said done but step_done p={p:.2f} < {self.cfg.done_threshold} "
                        f"(the latest screenshot does not show the claimed effect; {why})"
                    )
                    break
                if why:
                    # The control the task sets does not read as asked, also
                    # for a done that says it already was (setting_value).
                    self._setting_refusals += 1
                    self.print(f"done refused: {why}")
                    self._log("done_check", ok=False, reason=why)
                    if self._setting_refusals <= setting_value.SENT_BACK and turn < self.cfg.max_turns:
                        if self._after_repeat(changes0, result):
                            break
                        shown = self.table.elements if self.table is not None else None
                        self.feedback.append(
                            setting_value.FEEDBACK.format(why=why) + setting_value.row_hint(why, shown)
                        )
                        self._done_summary = None
                        continue
                    result.status, result.summary = "unverified", summary
                    result.error = f"could not confirm the change: {why}"
                    break
                if (
                    not self.killswitch.stopped
                    and self._results_refusals < done_recheck.SENT_BACK
                    and turn < self.cfg.max_turns
                    and (why := done_recheck.results_only(self.task, summary))
                ):
                    # The done says only search results show, for a task that
                    # asks for one thing: once back to the planner (done_recheck).
                    self._results_refusals += 1
                    self.print(f"done refused: {why}")
                    self._log("done_check", ok=False, reason=why)
                    if self._after_repeat(changes0, result):
                        break
                    self.feedback.append(done_recheck.FEEDBACK.format(why=why))
                    self._done_summary = None
                    continue
                if not self.killswitch.stopped and (
                    why := done_state.switch_result(self) or done_state.unconfirmed(self)
                ):
                    # The table read after the last input shows another state
                    # than the task names (done_state), whatever step_done said.
                    self._done_state_refusals += 1
                    self.print(f"done refused: {why}")
                    self._log("done_check", ok=False, reason=why)
                    if self._done_state_refusals <= done_state.SENT_BACK and turn < self.cfg.max_turns:
                        if self._after_repeat(changes0, result):
                            break
                        self.feedback.append(done_state.feedback(why))
                        self._done_summary = None
                        continue
                    result.status, result.summary = "unverified", summary
                    result.error = f"the app does not show the task done: {why}"
                    break
                result.status, result.summary = "done", summary
                break
            # Let the screen react before the next observation.
            await self._settle()
            if self._after_repeat(changes0, result):
                break
        if self.interrupted.is_set():
            # The loop ended with an interrupt still pending: no turn was left to
            # plan again. A takeover ends the run as the user stopping it; saying
            # it ran out of turns would hide what happened (and exit 0 in the CLI).
            if result.status == "max_turns" and any(r.startswith("user") for r in self._interrupted_reasons()):
                result.status, result.summary = "stopped", "the user took over"
                self._log("takeover", turns=turn)
            self.interrupted.clear()
            self._interrupt_reasons.clear()
        result.turns = turn
        # Clocks still waiting for a screen change are not worth waiting for.
        for w in self._watchers:
            w.cancel()
        await asyncio.gather(*self._watchers, return_exceptions=True)
        self._watchers = []
        await self._let_go_before_exit(f"run ended: {result.status}")
        self._release_held_input()
        result.timings = self.timings
        for t in self.timings:
            self._log("timing", **t.to_dict())
        if (honest := not_done_summary(result.status, result.error, self._refused_why)) is not None:
            # A done a check contradicted: the user reads what the check
            # found, not the planner's claim (real-401 ended with
            # "Do Not Disturb is turned on." while Focus read 0). The claim
            # stays in the log; the status is unchanged.
            self._log("summary_not_done", claimed=result.summary)
            result.claim, result.summary = result.claim or result.summary, honest
        else:
            # Any other done the loop did not accept: not finished, and why
            # (settle_unaccepted_done), never the claim.
            settle_unaccepted_done(result)
        settle_no_done_end(result)
        self._log(
            "run_done",
            status=result.status,
            summary=result.summary,
            claim=result.claim,
            turns=turn,
            commands=result.commands,
            error=result.error,
        )
        return result


def _capture_time(frame: Frame) -> float | None:
    """The frame's client capture time, when it is a finite number."""
    t = frame.meta.get("captured")
    if isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t):
        return None
    return float(t)


# The errors of an unverified end where a check contradicted the done, by
# the text before the check's reason.
CONTRADICTED_PREFIXES = (
    "model said done again after it was sent back, but ",
    "could not confirm the change: ",
    "the app does not show the task done: ",
)


def not_done_summary(status: str, error: str | None, refused: str | None = None) -> str | None:
    """ "Not done: <the check's reason>" for an unverified run whose done a
    check contradicted (CONTRADICTED_PREFIXES), else None. Wording only. A
    setting check counts only when it read the control in another state
    (setting_value.NOT_STATE), not when it could not read it:
    real-401 and real-245 passed with "no control with a
    readable value is on screen".

    A no_effect end whose newest done_state read refused the done (`refused`)
    says that reason too: calendar-002 ended no_effect with the
    planner's "Coffee with Sam ... is set" while the popover was still open."""
    if status == "no_effect" and isinstance(refused, str) and refused.strip():
        return f"Not done: {refused.strip()}"
    if status != "unverified" or not isinstance(error, str):
        return None
    for prefix in CONTRADICTED_PREFIXES:
        if error.startswith(prefix) and (why := error[len(prefix) :].strip()):
            if prefix == "could not confirm the change: " and not why.endswith(setting_value.NOT_STATE):
                return None
            return f"Not done: {why}"
    return None


def timing_table(timings: list[ActionTiming]) -> str:
    return "\n".join([timing_header(), *(t.table_row() for t in timings)])
