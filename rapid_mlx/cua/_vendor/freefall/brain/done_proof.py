"""What a step_done early done needs besides the decision model's yes.

After a turn that acted, the loop asks the decision model whether the whole
task is complete (Brain._early_done) and ends the task without another
planner turn when it says so (p >= 0.8). When the element table proves the
task (table_proof) that answer is known. Otherwise the yes is one look at one
frame, and it can be wrong: the task is reported done when it is not. The
run's own lines often show the task is not done:

- a question the task asks, with no answer said (a say or answer line):
  ending the run gives the user no answer;
- a last turn whose only lines opened an app (as table_proof): the app may
  still be opening and nothing in it was done yet (Calculator opened for
  "add 2 and 2", its display showing an earlier result);
- a last turn that typed again what an earlier turn typed: the first try
  did not land (a search typed and submitted again and again);
- a switch or checkbox the run pressed an even number of times: it is back
  where it started (24-hour time on, then off);
- a text field whose value holds the typed text glued to text that was
  there (Exposure "0.01.0" after typing 1.0 into "0.0");
- a count on screen that is not the one number the task names ("add two
  blue mugs", the page reading "Added. Count: 6" after extra presses);
- the switch or checkbox the task turns on (or off) reading the other way
  in the table ("Automatically hide and show the Dock" = 0 after "turn on");
- a player's button still offering what the task asked ("Pause keyboard
  shortcut k" after "pause the video": a second press set it playing);
- a step of the task ("open Calculator and add 2 and 2") that names nothing
  this run acted on, when every line of the run named what it acted on (a
  press, typing, a key, an app it opened): the screen may show an earlier
  result (a 4 left on Calculator's display).

Any one of these and the early done is not taken (`contradicts`): the
planner's turn, already started on the same frame, runs, and a done it
writes is judged as before (Brain._verify_done). Never a new ask, never a
new done: it only removes early dones.

Before any of this the frame judged must come after the last input
(Brain._shows_last_input, waiting up to FRESH_FRAME_S for one): a frame from
before shows a press that has not landed. A task of several parts gets one
step_done question per part (`part_questions`) and the lowest answer counts.

The rest need a second, fresher frame (`second_frame_reason`): a run whose
last acting turn ended on Return, an open, or a link press (a page or app may
still be loading), or that acted by pointer or by a shortcut (nothing names
what it changed). The loop then waits SECOND_FRAME_S and judges the newest
frame again; the early done holds only if that frame also says done, or if no
new frame came (the screen did not change).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from ..commands import SHOW_VERBS, element_names
from ..decide.base import Question
from ..named_press import AD_MARK
from ..safety.gate import has_line_break
from . import table_proof

# Maximum wait for a fresh frame after the one already judged.
SECOND_FRAME_S = 1.0
# How long a written done's check waits for a frame captured after the turn's
# last input when the newest one came before it (loop._written_done_check).
WRITTEN_DONE_FRAME_S = 1.5

# A planner's words that what it sent was not sent (mail-004:
# "The reply draft was not sent; the Send command had no effect"; another test run:
# "the last actions didn't confirm a send").
NOT_SENT_CLAIM = re.compile(
    r"\b(?:not|never|wasn'?t|isn'?t|didn'?t|did\s+not|failed\s+to)\s+(?:been\s+|g[eo]t\s+|go\s+)?sen[dt]\b"
    r"|\b(?:didn'?t|did\s+not|couldn'?t|could\s+not|can'?t|cannot)\s+(?:confirm|see|find|verify)\s+"
    r"(?:a\s+|any\s+|the\s+|that\s+)?(?:send|sent)\b"
    r"|\b(?:had|has|have|with)\s+no\s+effect\b|\bdid\s+nothing\b|\bnothing\s+happened\b",
    re.I,
)
# Mail's buttons that open a compose window for the selected message.
COMPOSE_OPENERS = ("reply", "reply all", "forward")


def sent_evidence(lines: list[Any], rows_after: list[dict]) -> str | None:
    """What the screen shows of a send, or None: the run's last line that
    ran was a confirmed press on a Send button, and the table read after it
    no longer lists a Send button where it was (its compose window closed).
    Never from the planner's words."""
    last = next((r for r in reversed(lines) if r.ok), None)
    el = getattr(last, "element", None)
    if last is None or not last.asked or last.verb != "el_press" or not isinstance(el, dict):
        return None
    if _name(el).strip().casefold() != "send" or not isinstance(el.get("x"), int | float):
        return None

    def at(r: dict) -> bool:
        x, y = r.get("x"), r.get("y")
        return (
            isinstance(x, int | float)
            and isinstance(y, int | float)
            and abs(x - el["x"]) <= 4
            and abs(y - el.get("y", 0)) <= 4
        )

    if any(_name(r).strip().casefold() == "send" and at(r) for r in rows_after):
        return None
    undo = any(_name(r).strip().casefold() == "undo send" for r in rows_after)
    return "Send was pressed and its compose window is gone from the screen" + (", and Undo Send shows" if undo else "")


# The oldest the latest element table may be (received, seconds) when the
# newest frame's own table has not come yet: the play-state reasons are read
# on it (loop._written_done_check). A playing video changes every frame, so
# the newest frame outruns its table (real-202: tables 0.6-0.9 s behind).
STALE_TABLE_S = 2.0
# How long the early done waits for a frame captured after the last input.
FRESH_FRAME_S = 1.0
PART_PREFIX = "step_done_part_"
TOGGLE_ROLES = frozenset({"AXCheckBox", "AXSwitch", "AXToggle", "checkbox", "switch", "toggle"})
FIELD_ROLES = frozenset({"AXTextField", "AXSearchField", "AXComboBox", "field", "combobox", "searchfield"})
LINK_ROLES = frozenset({"AXLink", "link"})
RETURN_KEYS = frozenset({"return", "enter"})
# Lines whose effect no name tells: a pointer action or a key chord.
POINTER_VERBS = frozenset({"click", "double", "drag", "scroll", "hold"})
_ALNUM = re.compile(r"\w", re.UNICODE)
_GLUE_WORDS = ("and", "then")


def _strip_glue(text: str) -> str:
    """`text` without trailing spaces, commas, semicolons, dots and the words
    "and" and "then" ("open Notes, and then " -> "open Notes"). A plain
    scan from the end, no regex: this runs on the event loop, and an
    anchored pattern tried at every position of a long run of spaces or
    dots takes quadratic (or, nested, exponential) time."""
    end = len(text)
    while end:
        if text[end - 1].isspace() or text[end - 1] in ",;.":
            end -= 1
            continue
        for w in _GLUE_WORDS:
            start = end - len(w)
            if start >= 0 and text[start:end].lower() == w and (start == 0 or not text[start - 1].isalnum()):
                end = start
                break
        else:
            break
    return text[:end]


# Keys a part may name; a part that names only keys shows nothing on screen.
KEY_NAMES = frozenset(
    "return enter tab escape esc space delete backspace cmd command ctrl control alt option shift fn key keys".split()
)
# Words that place a control rather than name it ("open the second result").
POSITIONS = frozenset(
    "first second third fourth fifth sixth seventh eighth ninth tenth last next previous top bottom".split()
)


def _key(el: dict) -> tuple:
    """The same control across turns: its role and names, and where it sits
    (16 px cells, so two unnamed checkboxes in one pane stay apart)."""
    x, y, w, h = (el.get(k) for k in ("x", "y", "w", "h"))
    cell = (
        (round((x + w / 2) / 16), round((y + h / 2) / 16))
        if all(isinstance(v, int | float) for v in (x, y, w, h))
        else None
    )
    return (el.get("role"), *(el.get(k) for k in ("title", "label", "id")), cell)


def _glued(text: str, value: str) -> bool:
    """The field's value holds `text` only with a letter or digit right
    against it: typed into what was there, not replacing it."""
    text, value = text.strip(), value.strip()
    if not text or not value or text.casefold() == value.casefold() or text not in value:
        return False
    i = value.find(text)
    while i >= 0:
        before = value[i - 1] if i > 0 else ""
        after = value[i + len(text)] if i + len(text) < len(value) else ""
        if not (before and _ALNUM.match(before)) and not (after and _ALNUM.match(after)):
            return False
        i = value.find(text, i + 1)
    return True


def _only_opens(task: str, lines: list[Any]) -> bool:
    """Every word of the task a screen could show names an app the run
    opened: the task is the open ("open Safari", "launch the Calculator")."""
    opened: set[str] = set()
    for r in lines:
        if r.verb == "open":
            opened.update(table_proof.words(r.text))
    words = [w for w in table_proof.words(task) if w not in table_proof.SKIP and w not in table_proof.STEP_VERBS]
    return bool(words) and all(w in opened for w in words)


# Words of an app-switch task that name no app: "switch to Notes with Command
# Tab", "bring Safari to the front", "go back to Mail" (app_switch_task).
SWITCH_WORDS = frozenset(
    "switch switching command cmd tab bring front forward back app application apps switcher keyboard "
    "shortcut using".split()
)
SWITCH_VERBS = frozenset("switch go open use launch show".split())  # step verbs that only bring an app forward
# Navigation inside an app; not an app switch unless in one of SWITCH_PHRASES.
IN_APP_WORDS = frozenset("tab tabs back page pages window windows".split())
SWITCH_PHRASES = re.compile(r"\b(?:command|cmd)\s*[-+]?\s*tab\b|\bback\s+to\b|\bto\s+the\s+front\b", re.I)


def app_switch_task(task: str, apps: list[str]) -> bool:
    """The task only brings an app forward: every word of it a screen could
    show, app-switch words aside, names one of `apps` (the app in front, the
    apps the run opened). "Switch to dark mode" is not one: dark and mode
    name no app."""
    names = {w for a in apps if isinstance(a, str) for w in table_proof.words(a)}
    # "Go back in Safari" and "switch tabs in Chrome" move inside the app, they
    # do not bring it forward; "back to Mail" and "Command Tab" do.
    if any(w in IN_APP_WORDS for w in table_proof.words(SWITCH_PHRASES.sub(" ", task))):
        return False
    if any(w in table_proof.STEP_VERBS and w not in SWITCH_VERBS for w in table_proof.words(task)):
        return False  # a step of its own ("switch to Notes and write a list")
    words = [
        w
        for w in table_proof.words(task)
        if w not in table_proof.SKIP and w not in table_proof.STEP_VERBS and w not in SWITCH_WORDS
    ]
    return bool(words) and bool(names) and all(w in names for w in words)


def unnamed(r: Any) -> bool:
    """A line whose effect no name tells: a pointer action, a key chord
    (anything but plain keys), or a press of an element with no name."""
    if r.verb in POINTER_VERBS:
        return True
    if r.verb == "press" and len(r.keys) > 1:
        return True
    return r.verb == "el_press" and r.element is not None and not element_names(r.element)


def covered(lines: list[Any]) -> set[str]:
    """Words the run acted on: typed text, keys, opened apps, the names of
    elements it pressed, typed into or focused."""
    out: set[str] = set()
    for r in lines:
        out.update(table_proof.words(r.text))
        out.update(k.casefold() for k in r.keys)
        if r.element is not None:
            for name in element_names(r.element):
                out.update(table_proof.words(name))
    return out


def split_parts(task: str) -> list[str]:
    """The task's parts, cut where a step starts ("open Calculator and add
    2 and 2" -> "open Calculator", "add 2 and 2"); [] for a task of one part."""
    tokens = list(re.finditer(r"\S+", task))
    lower = [table_proof.words(m.group())[:1] for m in tokens]
    flat = [w[0] if w else "" for w in lower]
    cuts = []
    for i, w in enumerate(flat):
        named = (i > 0 and flat[i - 1] in table_proof.ARTICLES) or (
            i + 1 < len(flat) and flat[i + 1] in table_proof.KINDS
        )
        if w in table_proof.STEP_VERBS and not named and not (cuts and cuts[-1] == i - 1):  # "press Play": its object
            cuts.append(i)
    if len(cuts) < 2:
        return []
    parts = []
    for a, b in zip(cuts, [*cuts[1:], len(tokens)]):
        text = task[tokens[a].start() : tokens[b - 1].end()] if b > a else ""
        text = _strip_glue(text).strip()
        if text and _shows_something(text):
            parts.append(text)
    return parts if len(parts) > 1 else []


def _shows_something(part: str) -> bool:
    """A part names something a screenshot can show: a word after its verb
    that is not glue or a key name ("press return" and a bare "search for"
    show nothing; asked about, they would only answer no). A later step verb
    is a name ("press Play")."""
    return any(w not in table_proof.SKIP and w not in KEY_NAMES for w in table_proof.words(part)[1:])


def part_questions(task: str) -> list[Question]:
    """One step_done question per part of a task of several parts (none for
    one part): the early done counts the lowest answer, so a yes about the
    whole cannot hide a part the frame does not show."""
    return [
        Question(
            name=f"{PART_PREFIX}{i}",
            kind="predicate",
            instructions=(
                f"Looking at the latest screenshot, is this one part of the task in the text complete? Part: {part}"
            ),
        )
        for i, part in enumerate(split_parts(task), 1)
    ]


def lowest(answers: list[Any]) -> float | None:
    """The lowest probability among the whole-task answer and the part
    answers; None when the whole-task answer has none. A part with no answer
    counts as no."""
    if not answers or answers[0].probability is None:
        return None
    return min(a.probability if a.probability is not None else 0.0 for a in answers)


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}  # fmt: skip
_NUMBER = r"(\d{1,3}|" + "|".join(_NUMBER_WORDS) + r")"
_TASK_NUMBER = re.compile(r"\b" + _NUMBER + r"\b", re.IGNORECASE)
# The number is a quantity to add: "add two blue mugs", "buy 3 apples",
# "quantity 2". Not "a timer for 5 minutes", "the iPhone 15", "font size 14".
_TASK_QUANTITY = re.compile(
    r"\b(?:add|buy|order|put|get|quantity|qty)\s+(?:of\s+|to\s+)?"
    + _NUMBER
    + r"\b(?!\s*(?:%|:|minutes?|hours?|days?|px|pt))",
    re.IGNORECASE,
)
# A count the page shows: "Added. Count: 6", "Quantity: 3", "Qty: 2". Not a
# cart badge ("Cart (5)"): it counts what was there before the run too. Not
# "Word count" or "Row count".
_SHOWN_COUNT = re.compile(
    r"(?<!word )(?<!row )(?<!character )\b(count|quantity|qty)\s*[:=]\s*(\d[\d,]*)(?![\d.])", re.IGNORECASE
)


def _counts(rows: list[dict]) -> dict[str, list[tuple[int, str]]]:
    """Each count label the rows show ("count", "quantity", "qty"): every
    number shown for it, with the text it was read from, in table order."""
    out: dict[str, list[tuple[int, str]]] = {}
    for row in rows:
        for v in row.values():
            if isinstance(v, str):
                for m in _SHOWN_COUNT.finditer(v):
                    out.setdefault(m.group(1).casefold(), []).append((int(m.group(2).replace(",", "")), m.group(0)))
    return out


def count_mismatch(task: str, rows: list[dict], before: list[dict] | None = None) -> str | None:
    """The task adds one quantity ("add two blue mugs") and a count the
    element table shows moved, but not by that much ("Added. Count: 6"):
    why, or None. `before`: the rows the run's first line was planned on; a
    count missing there started at 0, so "add 2" with 1 there and
    "Quantity: 3" now is done. A count that did not move (a spreadsheet's
    "Count: 57" status) is not about the task. Every row of a label counts,
    whatever its order: a cart's unchanged "Qty: 1" row listed first does
    not hide the moved one (#3623). A value that moved must be one that went
    away plus the task's number, or, on a row the label did not have
    before, the number itself. A task
    with no number, more than one, or a number that is not a quantity to
    add is left alone."""
    named = {int(m) if m.isdigit() else _NUMBER_WORDS[m.casefold()] for m in _TASK_NUMBER.findall(task)}
    if before is None or len(named) != 1 or not _TASK_QUANTITY.search(task):
        return None  # no table from before the run: where a count started is unknown
    want = named.pop()
    start = _counts(before)
    for label, shown in _counts(rows).items():
        gone = [n for n, _ in start.get(label, [])]
        new_rows = len(shown) - len(gone)  # rows the label gained: they started at 0
        moved = []
        for now, text in shown:
            if now in gone:
                gone.remove(now)  # the same value still there: that row did not move
            else:
                moved.append((now, text))
        for now, text in moved:
            if now - want in gone:
                gone.remove(now - want)
            elif now == want and new_rows > 0:
                new_rows -= 1
            else:
                return f"the screen shows {text!r}, not the {want} the task asks for"
    return None


# Not plain "check": "check whether dark mode is on" asks, it does not set.
_GOAL_ON = re.compile(r"\b(?:turn|switch|toggle)\s+on\b|\b(?:enable|activate)\b", re.IGNORECASE)
_GOAL_OFF = re.compile(r"\b(?:turn|switch|toggle)\s+off\b|\b(?:disable|deactivate|uncheck)\b", re.IGNORECASE)
_ON_VALUES = frozenset({"1", "on", "true", "checked", "yes"})
_OFF_VALUES = frozenset({"0", "off", "false", "unchecked", "no"})
_WORD = re.compile(r"[a-z0-9]{3,}")
_NAME_STOP = frozenset({"the", "and", "for", "with", "when", "show", "use", "turn", "switch"})


def toggle_against_goal(task: str, rows: list[dict]) -> str | None:
    """The task turns a switch or checkbox on (or off) and the table shows
    the one it names reading the other way: why, or None (settings-003: a
    second press turned the Dock setting back off, then done passed). The
    named toggle is the one whose name shares the most words with the task,
    at least two and most of its own words; a task asking both ways, or
    neither, is left alone."""
    on, off = bool(_GOAL_ON.search(task)), bool(_GOAL_OFF.search(task))
    if on == off:
        return None
    task_words = set(_WORD.findall(task.casefold()))
    best: tuple[int, dict] | None = None
    for row in rows:
        if row.get("role") not in TOGGLE_ROLES:
            continue
        name = " ".join(str(row.get(k) or "") for k in ("title", "label", "name"))
        words = set(_WORD.findall(name.casefold())) - _NAME_STOP
        shared = len(words & task_words)
        if shared >= 2 and shared * 2 > len(words) and (best is None or shared > best[0]):
            best = (shared, row)
    if best is None:
        return None
    value = str(best[1].get("value") or "").strip().casefold()
    if (on and value in _OFF_VALUES) or (off and value in _ON_VALUES):
        name = best[1].get("title") or best[1].get("label") or "the switch"
        return f'"{name}" reads {"off" if on else "on"}, and the task turns it {"on" if on else "off"}'
    return None


def media_against_goal(task: str, rows: list[dict]) -> str | None:
    """The task pauses a video or song and the player's button still offers
    Pause ("Pause keyboard shortcut k": it is playing): why, or None.
    A second press of the play/pause button can set it playing again, and
    the early done then passed. Only pausing: a "Play" button after "play
    the video titled ..." can be a page still loading, so a play task is
    left alone, as is a task naming both."""
    if not table_proof.PAUSE_TASK.search(task) or table_proof.UNPAUSE_TASK.search(task):
        return None
    if any(table_proof.player_state(row) == "pause" for row in rows):
        return "the player's button still says Pause: it is playing"
    return None


_AD_NEAR = 120  # points from the player's button


def ad_playing(task: str, rows: list[dict]) -> str | None:
    """A play task whose player shows an ad: a "Sponsored", "Skip ad" or
    "Ad 1 of 2" row next to the player's play/pause button. The button then
    belongs to the ad, and the video itself has not started. Why, or None."""
    if not table_proof.UNPAUSE_TASK.search(task) or table_proof.PAUSE_TASK.search(task):
        return None
    if _PRESS_PLAYER_TASK.search(task):
        return None
    buttons = [el for el in rows if table_proof.player_state(el) is not None]
    for b in buttons:
        bx, by = b.get("x"), b.get("y")
        if not isinstance(bx, int | float) or not isinstance(by, int | float):
            continue
        for el in rows:
            x, y = el.get("x"), el.get("y")
            text = str(el.get("value") or el.get("title") or el.get("label") or "")
            if (
                isinstance(x, int | float)
                and isinstance(y, int | float)
                and abs(x - bx) <= _AD_NEAR
                and abs(y - by) <= _AD_NEAR
                and AD_MARK.match(text)
            ):
                return AD_PLAYING
    return None


AD_PLAYING = "an ad is playing in the player (a sponsored mark next to its button), not the video"
NOT_STARTED = "the player's button still says Play: it is not playing"
PLAY_STATE_REASONS = frozenset({AD_PLAYING, NOT_STARTED})


def play_state(task: str, rows: list[dict]) -> str | None:
    """The play-state reasons alone (ad_playing, player_not_started): what
    the loop reads again on a done after a play-state send-back."""
    return ad_playing(task, rows) or player_not_started(task, rows)


_PRESS_PLAYER_TASK = re.compile(r"\b(?:press|click|hit|tap|push)\s+(?:the\s+|on\s+)?[\"'“]?(?:play|pause)\b", re.I)


def player_not_started(task: str, rows: list[dict]) -> str | None:
    """A play task whose table has a player button offering Play and none
    offering Pause: the video or song is not playing. Why, or None. For a
    written done only: the planner wrote "already playing" over a Play
    button (Safari had not started the video). An early done is left alone,
    as media_against_goal says: the page may still be starting it."""
    if not table_proof.UNPAUSE_TASK.search(task) or table_proof.PAUSE_TASK.search(task):
        return None
    if _PRESS_PLAYER_TASK.search(task):
        return None
    states = {table_proof.player_state(el) for el in rows}
    if "play" in states and "pause" not in states:
        return NOT_STARTED
    return None


def player_toggle(task: str, lines: list[Any]) -> str | None:
    """A play or pause task whose presses on the player's play/pause button
    leave it the other way: why, or None. The button's name when it was
    pressed says the state before ("Pause (k)": it was playing), and each
    press on that button (same role, within a few points, Pause/Play name)
    flips it. A press that paused a video already playing on its own, or a
    second press that undid the first, both read here."""
    pause_goal = table_proof.PAUSE_TASK.search(task) and not table_proof.UNPAUSE_TASK.search(task)
    play_goal = table_proof.UNPAUSE_TASK.search(task) and not table_proof.PAUSE_TASK.search(task)
    if not (pause_goal or play_goal) or _PRESS_PLAYER_TASK.search(task):
        # "then press Play": the press is what is asked, not a state after it
        return None
    presses = [r for r in lines if r.ok and r.verb == "el_press" and table_proof.player_state(r.element) is not None]
    if not presses:
        return None
    first = presses[0].element

    def near(el: dict) -> bool:
        return all(
            isinstance(el.get(k), int | float)
            and isinstance(first.get(k), int | float)
            and abs(el[k] - first[k]) <= table_proof._NEAR
            for k in ("x", "y")
        ) and el.get("role") == first.get("role")

    same = [r for r in presses if near(r.element)]
    if len(same) != len(presses):
        return None  # presses on two players: not one button to follow
    was_playing = table_proof.player_state(first) == "pause"
    playing = was_playing != (len(same) % 2 == 1)
    if (pause_goal and playing) or (play_goal and not playing):
        before = "playing" if was_playing else "paused"
        now = "playing" if playing else "paused"
        return f"the play/pause button was pressed {len(same)} time(s) on a video that was {before}: it is {now}"
    return None


def contradicts(
    task: str,
    lines: list[Any],
    after: Any = None,
    *,
    spoke: bool = False,
    question: bool = False,
    acting_turn: int | None = None,
) -> str | None:
    """Why the run's own lines say the task is not done, or None.

    `lines`: the run's action lines (table_proof.Ran); `after`: the element
    table for the judged frame, or None; `spoke`: a say or answer line ran;
    `question`: the task asks a question (loop.QUESTION_TASK);
    `acting_turn`: the turn whose effect the frame shows."""
    if question and not spoke:
        return "the task asks a question and no answer was said"
    ok = [r for r in lines if r.ok]
    acting = [r for r in ok if r.turn == acting_turn] if acting_turn is not None else []
    front = getattr(after, "app", None) if after is not None else None
    if (
        acting
        and all(r.verb == "open" for r in acting)
        and not _only_opens(task, ok)
        # The app the task asks to switch to is in front now, and the run
        # opened it ("switch to Notes with Command Tab", then open "Notes"):
        # that open was the task (multi-002).
        and not (
            isinstance(front, str)
            and any(table_proof.words(front) == table_proof.words(r.text) for r in acting)
            and app_switch_task(task, [front])
        )
    ):
        # As table_proof: the app may still be opening, and nothing the task
        # asks of it was done yet. A task that only names the app it opened
        # ("open Safari") still gets the second look (second_frame_reason).
        return "the last turn only opened an app"
    earlier = {r.text.strip().casefold() for r in ok if r.turn != acting_turn and r.verb in ("type", "el_type")}
    if any(r.verb in ("type", "el_type") and r.text.strip() and r.text.strip().casefold() in earlier for r in acting):
        return "the last turn typed again what an earlier turn typed: the first try did not land"
    if after is not None and (why := find_bar_section(task, ok, list(after.elements.values()))) is not None:
        return why
    if (why := address_not_submitted(task, ok)) is not None:
        return why
    if (why := name_not_committed(task, ok)) is not None:
        return why
    presses = Counter(
        _key(r.element)
        for r in ok
        if r.verb == "el_press" and r.element is not None and r.element.get("role") in TOGGLE_ROLES
    )
    if any(n >= 2 and n % 2 == 0 for n in presses.values()):
        return "a switch was pressed an even number of times: it may be back where it started"
    if after is not None:
        rows = list(getattr(after, "elements", {}).values())
        for r in ok:
            el = r.element
            if r.verb != "el_type" or el is None or el.get("role") not in FIELD_ROLES or not r.text.strip():
                continue
            same = [row for row in rows if _key(row) == _key(el)]
            if same and all(isinstance(v := row.get("value"), str) and _glued(r.text, v) for row in same):
                return "a field holds the typed text glued to what was there"
        first = next((r.table for r in sorted(lines, key=lambda r: r.turn) if getattr(r, "table", None)), None)
        before = list(first.elements.values()) if first is not None else None
        why = (
            count_mismatch(task, rows, before)
            or toggle_against_goal(task, rows)
            or media_against_goal(task, rows)
            or ad_playing(task, rows)
            or address_unchanged(task, rows, before)
            or off_results_page(task, rows)
        )
        if why is not None:
            return why
    # After the table reads: the button now on screen says more than a count.
    if (why := player_toggle(task, ok)) is not None:
        return why
    if any(unnamed(r) for r in ok):
        return None  # a pointer action or a chord may have done any step
    have = covered(ok)
    for verb, own in table_proof.steps(table_proof.words(task))[1]:
        named = set(own) - POSITIONS  # "the second result": a place, not a name a control carries
        if named and not named & have:
            return f'the step "{verb}" names nothing this run acted on'
    return None


def second_frame_reason(lines: list[Any], acting_turn: int) -> str | None:
    """Why the yes must hold on a second, fresher frame too, or None."""
    acting = [r for r in lines if r.turn == acting_turn and r.ok]
    if not acting:
        return None
    last = acting[-1]
    if last.verb == "press" and set(last.keys) <= RETURN_KEYS:
        return "the last turn ended on Return"
    if last.verb in ("type", "el_type") and has_line_break(last.text):
        return "the last turn ended on Return"  # a line break typed into a field presses Return
    if last.verb == "open":
        return "the last turn ended on an open"
    if last.verb == "el_press" and last.element is not None and last.element.get("role") in LINK_ROLES:
        return "the last turn ended on a link"
    if any(unnamed(r) for r in acting):
        return "the last turn acted by pointer or shortcut"
    return None


# -- a written done: model-free checks that send the run back once ----------

# A task that sends what it typed: a search, a message, a post, a reply.
# Also a page to open: "go to 127.0.0.1:8080/news.html", "visit example.com".
_SEND_TASK = re.compile(
    r"\b(?:search|send|submit|post|reply|comment|message|chat|ask|look\s+up|google|go\s+to|visit|navigate\s+to)\b"
    r"|\b[\w-]+(?:\.[\w-]+)+(?::\d+)?/",
    re.I,
)
# "draft a reply", "drafts the message": the thing drafted, not a send.
_DRAFT_NOUN = re.compile(r"\bdrafts?\b(?:\s+(?:a|an|the|my|your|this|that))?\s+(?:reply|message|post|comment)\b", re.I)
_SAVE_TASK = re.compile(r"\bsave\b", re.I)
_SAVE_NAMES = re.compile(r"\bsave\b", re.I)
# A button a run's own steps can raise and leave unpressed (a sheet or form).
# Not Send, Submit, Post or Reply: the run is never nudged to send.
_COMMIT_NAMES = re.compile(r"^\s*(?:save|ok|done|apply|add|create|confirm|continue|insert|replace)\s*$", re.I)
SEND_KEYS = frozenset({"return", "enter"})


def _name(el: dict | None) -> str:
    return str((el or {}).get("title") or (el or {}).get("label") or "")


def unsent_text(task: str, lines: list[Any], rows_after: list[dict]) -> str | None:
    """A send or search task whose last typing is still in its box: no
    Return and no button press came after it, and the field there still
    holds the typed text. Why, or None. A drafted reply, message, post or
    comment ("draft a reply ...") is left in its box on purpose: only the
    rest of the task is asked whether it sends."""
    if not _SEND_TASK.search(_DRAFT_NOUN.sub(" ", task)):
        return None
    ok = [r for r in lines if r.ok]
    typed = [i for i, r in enumerate(ok) if r.verb == "el_type" and r.element is not None and r.text.strip()]
    if not typed:
        return None
    i = typed[-1]
    r = ok[i]
    if has_line_break(r.text):
        return None  # the line break pressed Return
    for later in ok[i + 1 :]:
        if later.verb == "el_press" or later.verb in POINTER_VERBS:
            return None
        if later.verb == "press" and set(later.keys) & SEND_KEYS:
            return None
    text = r.text.strip().casefold()
    same = [el for el in rows_after if _key(el) == _key(r.element)]
    if same and any(text in str(el.get("value") or "").casefold() for el in same):
        name = _name(r.element) or "the field"
        return f'the text typed into "{name}" is still in its box: it was not sent'
    return None


# "go to 127.0.0.1:8080/news.html", "open a browser and go to example.com".
_GOTO_TASK = re.compile(
    r"\b(?:go\s+to|visit|navigate\s+to|open)\b.*?(?:https?://|\b[\w-]+(?:\.[\w-]+)+(?::\d+)?(?:/|\b))", re.I
)


def address_not_submitted(task: str, lines: list[Any]) -> str | None:
    """A go-to task whose last typing (the address, after cmd+L or into
    the address field) had no Return, press or click after it: the page was
    not asked for. Why, or None. From the lines alone, so typed text masked
    in a log still counts."""
    if not _GOTO_TASK.search(task):
        return None
    ok = [r for r in lines if r.ok]
    typed = [i for i, r in enumerate(ok) if r.verb in ("type", "el_type") and r.text.strip()]
    if not typed:
        return None
    i = typed[-1]
    if has_line_break(ok[i].text) or not _is_address_typing(ok, i):
        return None
    for later in ok[i + 1 :]:
        if later.verb in ("el_press", "open") or later.verb in POINTER_VERBS:
            return None
        if later.verb == "press" and set(later.keys) & SEND_KEYS:
            return None
    return "the address was typed and Return was never pressed: the page was not asked for"


_ADDRESS_CHORDS = ({"cmd", "l"}, {"ctrl", "l"}, {"control", "l"}, {"command", "l"}, {"alt", "d"}, {"f6"})


def _is_address_typing(ok: list[Any], i: int) -> bool:
    """Line `i` typed into a browser's address field: an element line on a
    field named for the address, or a type line after the address chord
    (cmd+L, ctrl+L, alt+D, F6) with no click or press in between."""
    r = ok[i]
    if r.verb == "el_type":
        name = _name(r.element).casefold()
        return any(k in name for k in ("address", "smart search", "url", "location"))
    for earlier in reversed(ok[:i]):
        if earlier.verb == "press" and {k.casefold() for k in earlier.keys} in _ADDRESS_CHORDS:
            return True
        if earlier.verb in ("el_press", "el_focus", "open") or earlier.verb in POINTER_VERBS:
            return False
    return False


# "Make a new folder called Taxes in Documents", "rename the file to notes.txt".
_NAME_TASK = re.compile(r"\bnew\s+folder\b|\brename[ds]?\b|\b(?:folder|file)\s+(?:called|named)\b", re.I)
_NAME_FIELD_ROLES = FIELD_ROLES | {"AXTextArea", "textfield", "textarea"}


def name_not_committed(task: str, lines: list[Any]) -> str | None:
    """A task that names a new folder or renames something, whose last
    typing went into a field with no Return, press or click after it: the
    name is still being edited (Finder keeps "untitled folder" until
    Return). Why, or None."""
    if not _NAME_TASK.search(task):
        return None
    ok = [r for r in lines if r.ok]
    typed = [i for i, r in enumerate(ok) if r.verb in ("type", "el_type") and r.text.strip()]
    if not typed:
        return None
    i = typed[-1]
    r = ok[i]
    if r.verb == "el_type" and (r.element is None or r.element.get("role") not in _NAME_FIELD_ROLES):
        return None
    if has_line_break(r.text):
        return None
    for later in ok[i + 1 :]:
        if later.verb in ("el_press", "open") or later.verb in POINTER_VERBS:
            return None
        if later.verb == "press" and set(later.keys) & (SEND_KEYS | {"tab", "escape"}):
            return None
    return "the name was typed and Return was never pressed: it is still being edited"


def revision_task(task: str) -> bool:
    """A screenshot alone cannot distinguish the saved copy from an edited buffer."""
    return bool(
        re.search(r"\b(?:save|duplicate|revise|revision|overwrite)\b", task, re.I)
        or re.search(r"\b(?:edit|update|change|replace)\b", task, re.I)
        and re.search(r"\b(?:file|document|original|copy|textedit|editor|version)\b|\.\w{2,5}\b", task, re.I)
    )


def unsaved(task: str, lines: list[Any]) -> str | None:
    """A task that asks to save, and no line of the run saved: no cmd+s or
    ctrl+s, no press on a control named Save. Why, or None."""
    if not _SAVE_TASK.search(task):
        return None
    for r in lines:
        if not r.ok:
            continue
        if r.verb == "press" and "s" in r.keys and set(r.keys) & {"cmd", "ctrl", "command", "control"}:
            return None
        if r.verb == "menu" and r.text.split(">")[-1].strip() == "Save":
            return None
        if r.verb == "el_press" and _SAVE_NAMES.search(_name(r.element)):
            return None
        if r.verb in POINTER_VERBS:
            return None  # a click may have pressed Save: nothing names it
    return "the task asks to save and no line of this run saved"


def unpressed_commit(
    lines: list[Any], rows_after: list[dict], rows_before: list[dict] | None, task: str = ""
) -> str | None:
    """A button such as Save, OK, Add or Send that the run's own steps raised
    (not on the table its first line was planned on) and nobody pressed.
    Why, or None."""
    if rows_before is None:
        return None
    before = {(el.get("role"), _name(el).strip().casefold()) for el in rows_before}
    pressed = {_name(r.element).strip().casefold() for r in lines if r.ok and r.verb == "el_press"}
    if any(r.ok and r.verb in POINTER_VERBS for r in lines[-1:]):
        return None
    for el in rows_after:
        name = _name(el)
        if el.get("role") in ("AXButton", "button") and _COMMIT_NAMES.match(name):
            if _SAVE_NAMES.search(name) and not _SAVE_TASK.search(task):
                continue  # a map's or a page's Save (a bookmark) when the task saves nothing
            key = (el.get("role"), name.strip().casefold())
            if key not in before and key[1] not in pressed and not el.get("disabled"):
                return f'a "{name.strip()}" button came up and was not pressed'
    return None


_WORD_TYPED = re.compile(r"[^\W\d_][\w'-]*")


def autocorrect_pending(lines: list[Any], rows_after: list[dict]) -> str | None:
    """The word typed last is still under the system's autocorrection
    suggestion: the table read after the last input shows the suggestion
    bubble, a disabled static text that is that word (ignoring case) with a
    small "close" button beside it. Until the suggestion is dismissed or the
    caret moves on, the word stays uncommitted: Accessibility reads it in the
    field, but the app has not stored it. Found when "milk" was typed at the
    end of a note and Notes kept "Milk ×" open; the note never held "milk".
    The close button keeps the word as typed, as Escape does; a click after
    the text or a space takes the suggestion ("Milk") instead."""
    typed = [r for r in lines if r.ok and r.verb in ("type", "el_type") and r.text.strip()]
    if not typed:
        return None
    words = _WORD_TYPED.findall(typed[-1].text)
    if not words:
        return None
    word = words[-1].casefold()
    closes = [
        el
        for el in rows_after
        if el.get("role") == "AXButton"
        and str(el.get("label") or el.get("title") or "").casefold() == "close"
        and (el.get("w") or 99) <= 16
        and (el.get("h") or 99) <= 16
    ]
    for el in rows_after:
        if el.get("role") != "AXStaticText" or el.get("enabled") is not False:
            continue
        if str(el.get("value") or el.get("title") or "").strip().casefold() != word:
            continue
        x, y = el.get("x"), el.get("y")
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            continue
        if any(
            isinstance(c.get("x"), (int, float))
            and isinstance(c.get("y"), (int, float))
            and 0 <= c["x"] - x <= 80
            and abs(c["y"] - y) <= 20
            for c in closes
        ):
            return (
                "the word typed last is still under the system's autocorrection suggestion, so the app has "
                "not taken it: press the small close button just right of the word (press #N on it) to keep the "
                "word as typed, then check"
            )
    return None


# An either-or question ("Is this Mac in light or dark mode?"): the two
# options. Words that are states, not names on screen, are left out: "is
# Wi-Fi on or off" is read from a switch's value, not from a row named "on".
_EITHER_OR = re.compile(r"\b([^\W\d_][\w-]*)\s+or\s+([^\W\d_][\w-]*)\b", re.IGNORECASE)
STATE_WORDS = frozenset(
    {
        "on",
        "off",
        "yes",
        "no",
        "not",
        "true",
        "false",
        "enabled",
        "disabled",
        "open",
        "closed",
        "checked",
        "unchecked",
        "both",
        "neither",
        "either",
        "none",
        "more",
        "less",
    }
)
# Rows whose value 1/0 says which option is selected.
CHOICE_ROLES = frozenset({"AXRadioButton", "AXCheckBox", "AXButton", "AXCell", "AXRow", "AXTab", "AXMenuItem"})
_ANSWER_WORD = re.compile(r"[^\W_][\w-]*")


def _answer_words(text: str) -> set[str]:
    return set(_ANSWER_WORD.findall(text.casefold()))


def _row_words(el: dict) -> set[str]:
    return _answer_words(" ".join(str(el.get(k) or "") for k in ("title", "label", "value", "help")))


def answer_unbacked(task: str, answer: str, rows_after: list[dict]) -> str | None:
    """An either-or question answered with one option that the table read
    after the last input does not back: no row there names that option (the
    answer came from somewhere else, such as a look at the screenshot), or
    the option's row reads unselected while the other option's reads
    selected. Why, or None. An answer naming both options or neither, and a
    table that names the option with no selection state, are left alone.
    settings-006: "This Mac is in dark mode", answered from Finder's dark
    menu bar; the setting read Light."""
    if not task.rstrip().endswith("?") or not answer.strip():
        return None
    m = _EITHER_OR.search(task)
    if m is None:
        return None
    options = (m.group(1).casefold(), m.group(2).casefold())
    if options[0] == options[1] or set(options) & STATE_WORDS:
        return None
    said = _answer_words(answer)
    named = [o for o in options if o in said]
    if len(named) != 1:
        return None
    pick = named[0]
    other = options[1] if pick == options[0] else options[0]
    shown = [el for el in rows_after if pick in _row_words(el)]
    if not shown:
        return f'the answer says "{pick}", and nothing on screen shows "{pick}": open the place that shows it and read it there'

    def state(word: str) -> str | None:
        """The 1/0 value of a choice row named by this word alone, or None."""
        values = {
            str(el.get("value"))
            for el in rows_after
            if el.get("role") in CHOICE_ROLES
            and _answer_words(_name(el)) == {word}
            and str(el.get("value")) in ("0", "1")
        }
        return values.pop() if len(values) == 1 else None

    if state(pick) == "0" and state(other) == "1":
        return f'the answer says "{pick}", but "{pick}" reads unselected on screen and "{other}" selected'
    return None


# A task that copies something into a place: "copy the first headline into
# a new note", "copy the code to the form".
_COPY_INTO = re.compile(r"\bcopy\b.+?\b(?:into|to|in|onto)\b", re.IGNORECASE | re.DOTALL)
_SPACES = re.compile(r"\s+")
COMPARED_CHARS = 60  # how much of the copied text must be found in a field after the paste


def _flat(text: Any) -> str:
    return _SPACES.sub(" ", str(text or "")).strip().casefold()


def _copy_description(copied: str) -> str:
    """Reasons reach the planner and logs. Never include clipboard content."""
    length = len(_SPACES.sub(" ", copied).strip())
    return f"the copied {length} characters"


def _row_texts(el: dict) -> list[str]:
    return [t for t in (_flat(el.get(k)) for k in ("title", "label", "value")) if t]


# A task that puts something in a new document: "into a new TextEdit document".
_NEW_DOCUMENT_TASK = re.compile(r"\bnew\s+(?:[\w-]+\s+){0,2}(?:document|file)\b", re.I)
# macOS's description of a window's green zoom button: a window's title row sits on its line.
_ZOOM_BUTTON = "this button also has an action to zoom the window"
_WINDOW_STEP = 14  # px: how far one window's offset to its text view may drift from the next's
TEXT_IN_OLDER_DOCUMENT = (
    "the text is in another document than the new one in front, which is still empty: put it in the new "
    "document, then check it there before you write done"
)


def _xy(el: dict) -> tuple[float, float] | None:
    x, y = el.get("x"), el.get("y")
    return (x, y) if isinstance(x, (int, float)) and isinstance(y, (int, float)) else None


def document_windows(rows: list[dict]) -> list[tuple[dict, dict]] | None:
    """The app's documents as (text view, window title) pairs, oldest first,
    or None when the table cannot pair them surely. The rows carry no window
    field: a window's title is the static text on its zoom button's line, and
    the k-th text area goes with the k-th title. That pairing is trusted only
    when there are as many titles as text areas, two or more, and every text
    area sits at the same offset from its title (cascaded windows), within a
    few points. Newest is the title lowest on screen (macOS cascades a new
    window down and right)."""
    zooms = [
        p
        for r in rows
        if r.get("role") == "AXButton"
        and str(r.get("label") or r.get("title") or "").strip().casefold() == _ZOOM_BUTTON
        and (p := _xy(r)) is not None
    ]
    titles = [
        r
        for r in rows
        if r.get("role") == "AXStaticText"
        and r.get("enabled") is not False
        and re.search(r"\w", str(r.get("value") or r.get("title") or ""))
        and (p := _xy(r)) is not None
        and any(abs(p[1] - zy) <= 3 and p[0] > zx for zx, zy in zooms)
    ]
    views = [r for r in rows if r.get("role") == "AXTextArea" and _xy(r) is not None]
    if len(views) < 2 or len(views) != len(titles):
        return None
    offsets = [(_xy(v)[0] - _xy(t)[0], _xy(v)[1] - _xy(t)[1]) for v, t in zip(views, titles)]
    dx, dy = offsets[0]
    if any(abs(ox - dx) > _WINDOW_STEP or abs(oy - dy) > _WINDOW_STEP for ox, oy in offsets):
        return None
    return sorted(zip(views, titles), key=lambda vt: _xy(vt[1])[1])


def text_in_older_document(task: str, lines: list[Any], rows_after: list[dict] | None) -> str | None:
    """A new-document task whose run pressed cmd+n, and the table after it
    shows two or more documents where the newest one's text view is empty
    while an older one holds text. Found on set g real-341 p2: "open
    TextEdit" opened Untitled, cmd+n made Untitled 2 in front, and the text
    was typed into Untitled's view behind it (type #29); the new document
    stayed empty and the done passed. Not judged when the table cannot pair
    views with windows surely (document_windows)."""
    if not _NEW_DOCUMENT_TASK.search(task or "") or rows_after is None:
        return None
    if not any(r.ok and r.verb == "press" and {k.casefold() for k in r.keys} == {"cmd", "n"} for r in lines):
        return None
    docs = document_windows(rows_after)
    if docs is None:
        return None
    newest = docs[-1][0]
    if str(newest.get("value") or "").strip():
        return None
    if any(str(v.get("value") or "").strip() for v, _ in docs[:-1]):
        return TEXT_IN_OLDER_DOCUMENT
    return None


def _copy_row_key(el: dict) -> tuple[Any, tuple[str, ...], tuple[float, float] | None]:
    return (el.get("role"), tuple(_row_texts(el)), _xy(el))


def copy_not_pasted(task: str, lines: list[Any], rows_after: list[dict] | None) -> str | None:
    """A copy-into task whose last copy (the text the client read from the
    clipboard after the run's own copy chord) is only the start of a longer
    row of the table it was copied from (a selection cut short), or is in no
    row of the table read after the last input (it never arrived). Why, or
    None. multi-005: "Local library" copied by a drag that stopped short of
    "Local library opens late". A row after the paste that is the copy's own
    source, unchanged (same role, text and position, counted per source row),
    is not where it arrived: an empty Memo beside the still-visible Reference
    it was copied from is not done (#3624)."""
    if not _COPY_INTO.search(task):
        return None
    copies = [r for r in lines if r.ok and getattr(r, "copied", "")]
    if not copies:
        return None
    r = copies[-1]
    copied = _flat(r.copied)
    if not copied:
        return None
    source = getattr(r.table, "elements", None)
    texts = (
        [t for el in source.values() if isinstance(el, dict) for t in _row_texts(el)]
        if isinstance(source, dict)
        else []
    )
    if copied not in texts and any(t.startswith(copied + " ") for t in texts):
        return (
            f"the copy is only the start of a longer line on the screen it came from ({_copy_description(r.copied)}): "
            "select all of it and copy again"
        )
    unchanged = (
        Counter(_copy_row_key(el) for el in source.values() if isinstance(el, dict))
        if isinstance(source, dict)
        else Counter()
    )
    # Table values come capped (the client keeps 120 characters): look for the start only.
    start = copied[:COMPARED_CHARS]
    if rows_after is not None:
        arrived = False
        for el in rows_after:
            key = _copy_row_key(el)
            if unchanged[key]:
                unchanged[key] -= 1
                continue
            if any(start in t for t in _row_texts(el)):
                arrived = True
                break
        if not arrived:
            return f"no field after the paste holds {_copy_description(r.copied)}: paste it where the task asks"
    return None


# A task that asks to jump to a part of a page ("jump to the part about her
# death"), done after a Find-bar search with no section in the address
# (real-317 p1: Find stopped on "Cause of death" in the infobox; the passing
# runs pressed the Death entry in the contents, so the address had #Death).
_SECTION_TASK = re.compile(
    r"\b(?:jump|go|scroll|skip|move)\s+(?:down\s+|straight\s+)?to\s+(?:the\s+)?"
    r"(?:part|section|bit|paragraph|heading|chapter)\b",
    re.I,
)
FIND_KEYS = (frozenset({"cmd", "f"}), frozenset({"ctrl", "f"}), frozenset({"control", "f"}))
# Keys that move between find matches: Return, Shift+Return, Cmd+G, Shift+Cmd+G.
_FIND_STEP_KEYS = RETURN_KEYS | {"shift", "cmd", "ctrl", "control", "g"}
# Lines that change nothing on the page: before the find in its turn, they
# still let its planned-on table stand in for the address.
FIND_INERT_VERBS = frozenset({"wait", "inspect"})
FIND_BAR_SECTION = (
    "the page was searched with the Find bar, and a find match is not the section: press the section's "
    "entry in the page's contents, or its heading link, so the page opens at that section"
)


def find_bar_section(task: str, lines: list[Any], rows: list[dict]) -> str | None:
    """Why a done on a jump-to-a-section task looks unfinished: the run's
    last acting turn searched with the page's Find bar (Cmd+F or Ctrl+F,
    then only typing and match keys) and the browser address names no
    section (no #fragment). None otherwise, and when no address field is
    read. Only ever a reason to send a done back."""
    if not isinstance(task, str) or not _SECTION_TASK.search(task):
        return None
    ok = [r for r in lines if r.ok]
    finds = [i for i, r in enumerate(ok) if r.verb == "press" and frozenset(r.keys) in FIND_KEYS]
    if not finds:
        return None
    after = ok[finds[-1] + 1 :]
    if not after or any(r.verb not in ("type", "el_type", "press") for r in after):
        return None  # a click, press or open after the search: the page was reached another way
    if any(r.verb == "press" and not set(r.keys) <= _FIND_STEP_KEYS for r in after):
        return None
    last_turn = max(r.turn for r in ok)
    if not any(r.turn == last_turn for r in after):
        return None  # the find search was not the last acting turn
    addresses = [v for el in rows if (v := table_proof._address_value(el)) is not None]
    if not addresses:
        # Chrome lists only the Find bar and a few rows while it is open
        # (real-317 p1: 10 rows, no address field): the address on the
        # table the find line itself was planned on stands in, and only when
        # nothing acted before it in its turn. A turn that went to another
        # page first (cmd+l, type, Return, cmd+f) planned on the old page,
        # whose address says nothing about the page searched: no stand-in.
        find = ok[finds[-1]]
        if any(r.turn == find.turn and r.verb not in FIND_INERT_VERBS for r in ok[: finds[-1]]):
            return None
        table = getattr(find, "table", None)
        els = table.elements.values() if table is not None else ()
        addresses = [v for el in els if (v := table_proof._address_value(el)) is not None]
    if not addresses or any("#" in v for v in addresses):
        return None
    return FIND_BAR_SECTION


_MENU_OPENERS = ("AXMenuBarItem", "AXMenuButton", "AXPopUpButton")
MENU_OPEN = "an app menu is still open: close it, then check the result on screen before you write done"


def menu_open(lines: list[Any], rows_after: list[dict] | None) -> str | None:
    """The table read after the last input still shows an open app menu
    (rows in layer "menu"), and the last line did not press one of its items.
    Found on set g notes-002 p3: the run opened Notes' View Options menu,
    typed the note behind it, and step_done took the done while the menu was
    still open; the note list showed it, the check found no such note.
    table_proof already refuses with an open menu; this covers step_done and
    written dones. A press on a menu item runs it (the menu closes, or opens
    its submenu), and a last line that opened the menu (a menu bar item, a
    menu button or a pop-up button pressed, or the client saying a menu
    opened) may be what the task asked: neither is judged."""
    if not any(r.get("layer") == "menu" for r in rows_after or []):
        return None
    acting = [r for r in lines if r.ok and r.verb not in SHOW_VERBS]
    last = acting[-1] if acting else None
    if last is None:
        return MENU_OPEN
    if getattr(last, "menu", "") == "opened":
        return None  # the last line opened this menu: a task may end on it ("open the File menu")
    element = getattr(last, "element", None)
    if last.verb == "el_press" and isinstance(element, dict):
        if element.get("role") in _MENU_OPENERS:
            return None  # the last line opened a menu on purpose
        if element.get("role") == "AXMenuItem" or element.get("layer") == "menu":
            return None  # the last line ran an item of the menu
    return MENU_OPEN


# A new note the task names: "a new note called Headline", "make a note titled
# Milk that says ...". Not "the note called Old note" (one that exists).
_NEW_NOTE_NAMED = re.compile(
    r"\b(?:new\s+note|(?:make|create|write|start)\s+(?:a\s+)?(?:new\s+)?note)\s+(?:called|named|titled)\s+"
    r"[\"'“‘]?(?P<name>[^\n\"'”’,.;:]+?)[\"'”’]?(?=\s+(?:that|with|which|saying|containing|and)\b|[\n\"'”’,.;:]|$)",
    re.I,
)
NOTE_TITLE_WRONG = (
    "the note's title is not the name the task gives: put that name alone on the first line, then a line break, "
    "then the rest"
)


def _inside(el: dict, box: dict) -> bool:
    x, y, bx, by = el.get("x"), el.get("y"), box.get("x"), box.get("y")
    if not all(isinstance(v, (int, float)) for v in (x, y, bx, by)):
        return False
    return bx <= x <= bx + (box.get("w") or 0) and by <= y <= by + (box.get("h") or 0)


def note_list_titles(rows: list[dict]) -> list[str] | None:
    """The titles Notes' note list shows, top row first (each list cell's
    first line of text), or None: not a Notes table (no New Note button or
    no note list)."""
    if not any(el.get("role") == "AXButton" and _name(el) == "New Note" for el in rows):
        return None
    cells = sorted(
        (el for el in rows if el.get("role") == "AXCell" and el.get("id") == "ICMNoteListCell"),
        key=lambda el: (el.get("y") or 0, el.get("x") or 0),
    )
    titles = []
    for cell in cells:
        texts = sorted(
            (el for el in rows if el.get("role") == "AXStaticText" and el.get("value") and _inside(el, cell)),
            key=lambda el: (el.get("y") or 0, el.get("x") or 0),
        )
        if texts:
            titles.append(str(texts[0]["value"]))
    return titles or None


def note_title_wrong(task: str, lines: list[Any], rows_after: list[dict] | None) -> str | None:
    """A task that makes a new note with a name ("a new note called
    Headline"), and the newest Notes table of the run (the table after the
    last input, else the last one a line was planned on: the done may come
    with another app in front) lists no note with that title: Notes takes a
    note's first line as its title. Found when the headline was pasted on the
    first line and the name typed below it, and when the name and the paste
    ran together on one line. No Notes table, or no name: not judged. A table
    a line was planned on counts only when it was read after the last line
    that typed or pasted in Notes (a later turn): one read before it does not
    show what was typed. A list title cut with an ellipsis matches by its
    start ("Shopping list for the w...")."""
    m = _NEW_NOTE_NAMED.search(task or "")
    if not m:
        return None
    want = " ".join(m.group("name").split()).casefold()
    titles = note_list_titles(rows_after) if rows_after is not None else None
    if titles is None:
        notes = [(r, t) for r in lines if r.table is not None and (t := note_list_titles(_rows(r.table))) is not None]
        typed = [r.turn for r, _ in notes if r.ok and _edits_text(r)]
        last = next(((r, t) for r, t in reversed(notes)), None)
        if last is None or (typed and last[0].turn <= max(typed)):
            return None
        titles = last[1]
    return None if any(_title_is(t, want) for t in titles) else NOTE_TITLE_WRONG


def _rows(table: Any) -> list[dict]:
    return list(getattr(table, "elements", {}).values())


def _edits_text(r: Any) -> bool:
    """A line that types or pastes text."""
    if r.verb in ("type", "el_type"):
        return True
    keys = {str(k).casefold() for k in getattr(r, "keys", ()) or ()}
    return r.verb == "press" and "v" in keys and bool(keys & {"cmd", "ctrl", "command", "control"})


def _title_is(title: str, want: str) -> bool:
    """`title` (as the note list shows it) is `want`; a title cut with an
    ellipsis matches by its start."""
    shown = " ".join(title.split()).casefold()
    if shown == want:
        return True
    for cut in ("…", "..."):
        if shown.endswith(cut) and (start := shown[: -len(cut)].rstrip()):
            return want.startswith(start)
    return False


# A task that pauses (not "resume", "unpause" or "un-pause").
_PAUSE_TASK = re.compile(r"\bpause\b", re.I)
_RESUME_TASK = re.compile(r"\b(?:un-?pause|resume)\b", re.I)
PAUSE_KEYS = frozenset({"k", "space", "playpause"})
_PAUSE_NAMES = re.compile(r"pause|play", re.I)
NOT_PAUSED = (
    "the task asks to pause and no line of this run pressed pause (the player's Pause button, k or Space on the player)"
)


def pause_never_pressed(task: str, lines: list[Any]) -> str | None:
    """A task that asks to pause, and no line of the run that ran could have
    paused: no k, Space or media key, no press on an element named pause or
    play, and no pointer click, double click, drag or held button (any may
    land on the video). Found when "pause the YouTube video in the other
    window" pressed only a tab twice and step_done said done at 0.98; the
    table listed the page's large Play button, which stays while the video
    plays."""
    if not _PAUSE_TASK.search(task or "") or _RESUME_TASK.search(task or ""):
        return None
    for r in lines:
        if not r.ok:
            continue
        if r.verb in ("click", "double", "drag", "hold"):
            return None
        if r.verb == "press" and {str(k).casefold() for k in r.keys} & PAUSE_KEYS:
            return None
        if r.verb == "el_press" and _PAUSE_NAMES.search(_name(r.element)):
            return None
    return NOT_PAUSED


# A question about a page's headline: "what's the first headline", "the top story".
_HEADLINE_TASK = re.compile(r"\b(?:headlines?|top\s+stor(?:y|ies)|first\s+(?:item|story|article|post|entry))\b", re.I)
# A task that opens the story: once open, its own tab title is the right name,
# also on a done written a turn after the click.
_OPENS_STORY = re.compile(r"\b(?:open|click|tap|go\s+to|visit|follow|read)\b", re.I)
_QUOTED = re.compile(r"[\"“”‘’']([^\"“”‘’'\n]{1,160})[\"“”‘’']")
# An address as a browser's address field shows it: "127.0.0.1:8080/news.html", "https://x.org/a/b".
_ADDRESS_VALUE = re.compile(r"^(?:[a-z][\w+.-]*://)?[\w.-]+(?::\d+)?(/[^\s?#]*)?(?:[?#]\S*)?$", re.I)
# What follows a page name in a tab or window title: " - Site", " — Site", " | Site", " · Site".
_TITLE_SUFFIX = re.compile(r"\s+[-–—|·:]\s+")
HEADLINE_IS_PAGE_NAME = "the headline it names is the page's own name, not a headline: name the first headline under it"


def _norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def page_names(rows: list[dict]) -> set[str]:
    """The page's own names in a browser table: the stem of the address's
    last path part ("news" for /news.html), and the selected tab's title
    with and without a site suffix ("News - Example" gives both)."""
    names = set()
    for el in rows:
        value = str(el.get("value") or "")
        if el.get("role") in ("AXTextField", "AXComboBox", "AXSearchField") and (m := _ADDRESS_VALUE.match(value)):
            last = (m.group(1) or "").rstrip("/").rsplit("/", 1)[-1]
            stem = last.rsplit(".", 1)[0] if "." in last else last
            if stem:
                names.add(_norm(stem.replace("-", " ").replace("_", " ")))
        if el.get("role") == "AXRadioButton" and str(el.get("value")) == "1":
            title = _name(el)
            if title:
                names.add(_norm(title))
                names.add(_norm(_TITLE_SUFFIX.split(title, 1)[0]))
    names.discard("")
    return names


def headline_is_page_name(task: str, said: str, rows: list[dict]) -> str | None:
    """A question about a page's headline, and the answer quotes the page's
    own name (page_names) as the headline while the table lists other text
    on the page. Found when "What's the first headline on this page?" on
    /news.html was answered with "News", the page heading above the first
    headline; the same table gave the right answer on two other runs. A page
    that shows only its name, an answer that quotes nothing, or a headline
    that only shares a word with the page name: not judged."""
    if not _HEADLINE_TASK.search(task or "") or _OPENS_STORY.search(task or ""):
        return None
    quotes = {_norm(q) for q in _QUOTED.findall(said or "")} - {""}
    names = page_names(rows) if quotes else set()
    hit = quotes & names
    if not hit:
        return None
    others = [
        el
        for el in rows
        if el.get("role") == "AXStaticText" and _norm(el.get("value") or el.get("title") or "") not in ("", *hit)
    ]
    return HEADLINE_IS_PAGE_NAME if others else None


def written_done_check(
    task: str,
    lines: list[Any],
    rows_after: list[dict] | None,
    rows_before: list[dict] | None,
    answer: str = "",
    *,
    early: bool = False,
) -> str | None:
    """Why a written done looks unfinished, from the run's own lines and the
    element table alone (no model), or None. The loop sends the run back to
    the planner once with this reason; a second done is judged as always.
    `answer`: the done's summary and what the run answered or said.
    `early`: asked before an early done (step_done or the table accepting
    the whole task with no planner done); unpressed_commit is left out there,
    as it refused true early dones in the replays (a Calculator Add button
    that the result did not need)."""
    ok = [r for r in lines if r.ok]
    rows = rows_after or []
    if rows_after is not None and (why := answer_unbacked(task, answer, rows)) is not None:
        return why  # an answer is checked whatever ran, also when nothing did
    if not any(r.verb not in SHOW_VERBS for r in ok):
        return None  # nothing ran, or a show task ("mark the Save button"): it drew, it did not act
    for why in (
        unsent_text(task, lines, rows) if rows_after is not None else None,
        unsaved(task, lines),
        address_not_submitted(task, lines),
        name_not_committed(task, lines),
        autocorrect_pending(lines, rows) if rows_after is not None else None,
        copy_not_pasted(task, lines, rows_after),
        menu_open(lines, rows_after),
        text_in_older_document(task, lines, rows_after),
        note_title_wrong(task, lines, rows_after),
        pause_never_pressed(task, lines),
        even_chord(task, lines),
        same_page(task, rows_after, rows_before) if rows_after is not None else None,
        address_unchanged(task, rows_after, rows_before) if rows_after is not None else None,
        off_results_page(task, rows) if rows_after is not None else None,
        ad_playing(task, rows) if rows_after is not None else None,
        player_not_started(task, rows) if rows_after is not None else None,
        # arithmetic_mismatch is left out: a passing Calculator run's table
        # showed "0", as the false one did, so the table alone cannot tell.
        count_mismatch(task, rows, rows_before) if rows_after is not None else None,
        toggle_against_goal(task, rows) if rows_after is not None else None,
        media_against_goal(task, rows) if rows_after is not None else None,
        player_toggle(task, ok),
        unpressed_commit(lines, rows, rows_before, task) if rows_after is not None and not early else None,
        find_bar_section(task, lines, rows) if rows_after is not None else None,
    ):
        if why is not None:
            return why
    # No step-by-step coverage here: a step's words ("fill the form", "play
    # the song", "run the installer") rarely name what a line acted on, so
    # it sent true dones back and caught no false one in the replays.
    return None


# A toggle a key chord flips: "show hidden files" (cmd+shift+.), "hide the Dock".
_TOGGLE_TASK = re.compile(r"\b(?:show|hide|toggle|turn\s+on|turn\s+off|enable|disable)\b", re.I)


def even_chord(task: str, lines: list[Any]) -> str | None:
    """A show/hide task whose run pressed one key chord an even number of
    times and no other: it may be back where it started (real-045:
    cmd+shift+. four times). Why, or None."""
    if not _TOGGLE_TASK.search(task):
        return None
    chords = Counter(tuple(r.keys) for r in lines if r.ok and r.verb == "press" and len(r.keys) > 1)
    if len(chords) == 1:
        ((keys, n),) = chords.items()
        if n >= 2 and n % 2 == 0:
            return f"{'+'.join(keys)} was pressed {n} times: it may be back where it started"
    return None


_BACK_TASK = re.compile(r"\bgo\s+back\b|\bprevious\s+page\b|\bback\s+to\s+the\s+(?:last|previous)\b", re.I)
_PAGE_ROLES = frozenset({"AXWebArea", "webarea"})


_SWITCH_TAB = re.compile(
    r"\b(?:switch(?:\s+(?:back\s+)?to)?|go\s+(?:back\s+)?to|open|select)\s+"
    r"(?!(?:a\s+)?new\s+tab\b)(?P<target>(?:(?!command\b|cmd\b|in\b)\S+\s+){0,8})tabs?\b",
    re.I,
)
_PREFERENCE = re.compile(
    r"\b(hidden files|(?:all )?file extensions|natural scrolling|dark mode|light mode|24[- ]hour time|"
    r"dock magnification|automatically hide and show the dock|reduce motion|night shift|do not disturb)\b",
    re.I,
)
_SET_PREF = re.compile(r"\b(?:show|hide|turn|toggle|enable|disable|switch|change|set|use|activate|deactivate)\b", re.I)
TAB_CHECK = "verify the requested tab is still active before finishing"
PREFERENCE_UNREAD = "the requested preference was not verified after the action"


def tab_target(task: str) -> str | None:
    match = _SWITCH_TAB.search(task)
    if not match:
        return None
    target = match["target"].casefold().strip().removeprefix("the ").strip('"“”')
    return "" if target in {"next", "previous", "first", "last", "other", "browser"} else target


def switch_task(task: str) -> bool:
    return bool(_SWITCH_TAB.search(task) or (_SET_PREF.search(task) and _PREFERENCE.search(task)))


def switch_unconfirmed(task: str, after: list[dict], controls: list[dict] | None = None) -> str | None:
    """Only for an early step_done. A shortcut or a confident screenshot does not prove a switch."""
    if _SWITCH_TAB.search(task):
        # Chrome can briefly report the requested URL and selected radio
        # button during a switch. Let the next planner turn verify the tab.
        return TAB_CHECK
    if not _SET_PREF.search(task) or not (prefs := _PREFERENCE.findall(task)):
        return None
    # Without an explicit direction (toggle), the planner must compare states.
    if len(prefs) != 1:
        return PREFERENCE_UNREAD
    name = prefs[0].casefold().replace("-", " ")
    values = [
        str(r.get("value", "")).strip().casefold()
        for r in controls or after
        if r.get("role") in TOGGLE_ROLES
        and not r.get("covered")
        and not r.get("offscreen")
        and _name(r).strip().casefold().replace("-", " ") in {name, "show " + name, "use " + name}
    ]
    on, off = bool(_GOAL_ON.search(task)), bool(_GOAL_OFF.search(task))
    if not (on or off):
        off = bool(re.search(r"\b(?:hide|off)\b", task, re.I))
        on = bool(re.search(r"\b(?:show|use|on)\b", task, re.I))
    if on == off or len(values) != 1 or values[0] not in (_ON_VALUES if on else _OFF_VALUES):
        return PREFERENCE_UNREAD
    return None


def _page(rows: list[dict]) -> tuple[str, ...]:
    """What names the page shown: the address fields' values and the web areas' titles."""
    out = []
    for el in rows:
        role = el.get("role")
        name = _name(el).casefold()
        if role in FIELD_ROLES and ("address" in name or "smart search" in name):
            out.append(str(el.get("value") or ""))
        elif role in _PAGE_ROLES:
            out.append(_name(el))
    return tuple(v for v in out if v)


def same_page(task: str, rows_after: list[dict], rows_before: list[dict] | None) -> str | None:
    """A go-back task whose page reads the same as on the table the run's
    first line was planned on (safari-012). Why, or None."""
    if not _BACK_TASK.search(task) or rows_before is None:
        return None
    before, after = _page(rows_before), _page(rows_after)
    if before and before == after:
        return "the page is the same one the run started on: it did not go back"
    return None


# A task that asks for another web page: "show me a random Wikipedia
# article", "open the latest release of the rust-lang/rust repo", "go to
# 127.0.0.1:8080/news.html".
_NAV_TASK = re.compile(
    r"\b(?:open|go\s+to|visit|navigate\s+to|show\s+me|take\s+me\s+to|bring\s+up)\b.*"
    r"\b(?:page|article|release|site|website|link|url|repo|wiki|post|profile|thread|issue)s?\b"
    r"|\b(?:go\s+to|visit|navigate\s+to|open)\s+(?:https?://)?[\w-]+(?:\.[\w-]+)+",
    re.I,
)


def _address(rows: list[dict]) -> tuple[str, ...]:
    """The browser address fields' values (no page titles: a title can stay
    the same on another page)."""
    return tuple(
        str(el.get("value") or "")
        for el in rows
        if el.get("role") in FIELD_ROLES
        and ("address" in _name(el).casefold() or "smart search" in _name(el).casefold())
        and el.get("value")
    )


# "search Google for the population of Canada": the engine named, and the
# results page each one shows.
_SEARCH_ENGINE_TASK = re.compile(r"\bsearch\s+(?:on\s+)?(google|bing|duckduckgo|youtube|wikipedia)\b", re.I)
_RESULTS_PAGE = {
    "google": re.compile(r"google\.[a-z.]+/search\?", re.I),
    "bing": re.compile(r"bing\.com/search\?", re.I),
    "duckduckgo": re.compile(r"duckduckgo\.com/\?(?:.*&)?q=", re.I),
    "youtube": re.compile(r"youtube\.com/results\?", re.I),
    "wikipedia": re.compile(r"wikipedia\.org/(?:w/index\.php\?search=|wiki/)", re.I),
}


def off_results_page(task: str, rows_after: list[dict]) -> str | None:
    """A task that only searches a named engine ("search Google for X", no
    second part) whose browser address is not that engine's results page:
    the run went on to another page or tab. Why, or None."""
    m = _SEARCH_ENGINE_TASK.search(task)
    if m is None or table_proof._JOINER.search(task):
        return None
    engine = m.group(1).casefold()
    addresses = _address(rows_after)
    if not addresses or any(_RESULTS_PAGE[engine].search(a) for a in addresses):
        return None
    return f"the browser shows {addresses[0][:80]}, not the {engine.title()} results page the task searched"


def address_unchanged(task: str, rows_after: list[dict], rows_before: list[dict] | None) -> str | None:
    """A task that asks for another web page, whose browser address reads
    the same as on the table the run's first line was planned on: the
    presses did not navigate. Why, or None. A run with no address field
    either time (not a browser) says nothing."""
    if not _NAV_TASK.search(task) or rows_before is None:
        return None
    from . import done_state

    before, after = _address(rows_before), _address(rows_after)
    if before and before == after and done_state.open_target(task) is not None:
        # A browser can show only the host. A different page title or
        # document URL still has to match the target in navigation_reason.
        if done_state.active_page(rows_before) != done_state.active_page(rows_after):
            return None
    if before and before == after:
        return f"the address is still {after[0][:80]}, where the run started: no other page was opened"
    return None


_NUM = r"(\d+(?:[.,]\d+)?)"
_SUM = re.compile(rf"\b(?:add|plus|sum\s+of)\s+{_NUM}\s+(?:and|\+|plus|to)\s+{_NUM}|{_NUM}\s*\+\s*{_NUM}", re.I)
_PRODUCT = re.compile(
    rf"{_NUM}\s*(?:times|fois|mal|por|x|\*|×)\s*{_NUM}|\bmultiply\s+{_NUM}\s+(?:and|by)\s+{_NUM}", re.I
)
_CALC_TASK = re.compile(r"\bcalcul|\brechner|\bcalculadora", re.I)
_DISPLAY_ROLES = frozenset({"AXStaticText", "statictext"})


def _numbers(m: re.Match) -> list[float]:
    return [float(g.replace(",", ".")) for g in m.groups() if g is not None]


def arithmetic_mismatch(task: str, rows: list[dict]) -> str | None:
    """A Calculator task with one sum or product ("add 2 and 2", "12 fois 3")
    whose display shows a number that is not the result. Why, or None. No
    number on display, or a display already holding the result, says nothing."""
    if not _CALC_TASK.search(task):
        return None
    sums, products = list(_SUM.finditer(task)), list(_PRODUCT.finditer(task))
    if len(sums) + len(products) != 1:
        return None
    a, b = _numbers((sums or products)[0])
    want = a + b if sums else a * b
    shown = []
    for el in rows:
        if el.get("role") in _DISPLAY_ROLES:
            v = str(el.get("value") or el.get("title") or "").replace("\u202f", "").replace(" ", "").replace(",", ".")
            if re.fullmatch(r"-?\d+(?:\.\d+)?", v):
                shown.append(float(v))
    if not shown or any(abs(n - want) < 1e-9 for n in shown):
        return None
    return f"Calculator shows {shown[-1]:g}, not {want:g}"
