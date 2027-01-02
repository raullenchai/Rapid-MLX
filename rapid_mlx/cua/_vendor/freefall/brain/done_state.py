"""A done that the element table read after the last input contradicts.

The screenshot judge (step_done) and the planner can both pass a done that
the app's own text says is wrong. These rules read the client's element
table for a frame captured after the last action line went out and refuse
the done when it shows a different state from the one the task names. They
apply to the early done (step_done about the whole task) and to a done the
planner writes. A matching editor readback can also prove a save before
the screenshot judge runs.

- A timer or countdown of a duration ("set a timer for 5 minutes"): the
  table shows a remaining time (m:ss or h:mm:ss), and none of the times it
  shows is the asked duration or a little under it (a running timer counts
  down). Found when "5" was typed into Clock's timer name field, then
  Start: a 15:00 timer ran and step_done said 1.00.
- Opening a settings pane ("open the Wi-Fi settings"): a search field holds
  a query, search-result rows are listed, and no heading is the pane's name.
- A reminder at a day or time ("remind me ... tomorrow at 9 am"): Reminders'
  Scheduled list counts 0 reminders, so no reminder has a date; or the
  reminder shows another day than the one the task schedules for.
- An event ("put Dentist in my calendar the day after tomorrow at 15:00"):
  Calendar's new-event popover is still open, or text sits in the open
  Quick Event field, so the event is not stored.
- An event the task gives a length ("for 30 minutes"): the open event's
  title field, or an event in the calendar, still holds those words (Quick
  Event keeps them in the title).

A named web destination requires positive evidence of navigation. Other
checks only veto a done when the app contradicts it.
"""

from __future__ import annotations

import datetime
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..elements import ElementTable
    from . import loop

SENT_BACK = 2  # planner dones sent back before the task ends as could not confirm

_TIMER_TASK = re.compile(r"\b(?:timer|countdown|count\s+down)\b", re.IGNORECASE)
_NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "forty-five": 45,
    "sixty": 60,
    "ninety": 90,
}
_UNIT_S = {"h": 3600, "m": 60, "s": 1}
_DURATION = re.compile(
    r"(?<![\w.:])(\d+(?:\.\d+)?|" + "|".join(sorted(map(re.escape, _NUMBER_WORDS), key=len, reverse=True)) + r")"
    r"(?:\s*|-)(h|hrs?|hours?|m|mins?|minutes?|s|secs?|seconds?)\b",
    re.IGNORECASE,
)
_HALF_HOUR = re.compile(r"\bhalf\s+an?\s+hour\b", re.IGNORECASE)
# A remaining time: "4:59", "15:00", "0:05:00", "00:15:00". A time of day
# ("12:04 PM", "Fri 12:04") has words around it and is not matched.
_TIME_LEFT = re.compile(r"^\s*(?:(\d{1,2}):)?(\d{1,3}):([0-5]\d)\s*$")
TEXT_KEYS = ("title", "label", "value")
# A field's value is what was typed into it, not a time the app counts down:
# Clock's timer name field can hold "00:05:00" while a 15:00 timer runs.
TYPED_ROLES = {"AXTextField", "AXTextArea", "AXSearchField", "AXComboBox"}


def asked_duration(task: str) -> int | None:
    """The duration in seconds a timer task names, or None: not a timer
    task, or no duration in it."""
    if not task or not _TIMER_TASK.search(task):
        return None
    total = 1800 if _HALF_HOUR.search(task) else 0
    for number, unit in _DURATION.findall(_HALF_HOUR.sub(" ", task)):
        n = float(number) if number[0].isdigit() else _NUMBER_WORDS[number.lower()]
        total += round(n * _UNIT_S[unit[0].lower()])
    return total or None


def times_left(rows: list[dict]) -> list[tuple[int, str]]:
    """Every remaining-time reading in the rows: (seconds, the text). Never
    the value of a field one types into (TYPED_ROLES)."""
    out = []
    for row in rows:
        for k in TEXT_KEYS:
            if k == "value" and row.get("role") in TYPED_ROLES:
                continue
            text = row.get(k)
            if not isinstance(text, str) or not (m := _TIME_LEFT.match(text)):
                continue
            h, mins, secs = (int(g) if g else 0 for g in m.groups())
            out.append((h * 3600 + mins * 60 + secs, text.strip()))
    return out


TYPED_TIME_ONLY = "no timer shows a time; a time typed into a field is not a timer"


def typed_time(rows: list[dict]) -> bool:
    """Whether a field one types into (TYPED_ROLES) holds a time-shaped value."""
    return any(
        row.get("role") in TYPED_ROLES and isinstance(row.get("value"), str) and _TIME_LEFT.match(row["value"])
        for row in rows
    )


def _say(seconds: int) -> str:
    if seconds % 3600 == 0:
        n, unit = seconds // 3600, "hour"
    elif seconds % 60 == 0:
        n, unit = seconds // 60, "minute"
    else:
        n, unit = seconds, "second"
    return f"{n} {unit}{'' if n == 1 else 's'}"


def timer_mismatch(task: str, rows: list[dict]) -> str | None:
    """The task sets a timer of a duration and no time the table shows is
    that duration or a little under it: why, or None."""
    asked = asked_duration(task)
    if asked is None:
        return None
    shown = times_left(rows)
    if not shown:
        # Only a typed field holds a time ("00:15:00" in the timer's name
        # field, nothing started): no timer shows it. The reason never
        # quotes the typed text.
        return TYPED_TIME_ONLY if typed_time(rows) else None
    # A running timer counts down from the asked time: a few seconds under it
    # at a done right after Start, more for a short run that waited.
    slack = max(60, asked // 2)
    if any(asked - slack <= s <= asked + 1 for s, _ in shown):
        return None
    texts = ", ".join(dict.fromkeys(t for _, t in shown))
    return f"the timer reads {texts}, not {_say(asked)}"


# "open the Wi-Fi settings", "Open the Wallpaper pane": the pane's name.
_OPEN_PANE = re.compile(r"\bopen\s+(?:the\s+)?(.+?)\s+(?:settings|preferences|pane|section)\b", re.IGNORECASE)
_HYPHENS = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-"})


def _flat(text: str) -> str:
    return " ".join(text.translate(_HYPHENS).casefold().split())


def pane_asked(task: str) -> str | None:
    """The settings pane a task opens ("Wi-Fi" in "open the Wi-Fi settings"), or None."""
    m = _OPEN_PANE.search(task or "")
    return m.group(1).strip() if m else None


def search_results_not_pane(task: str, rows: list[dict]) -> str | None:
    """The task opens a settings pane, and the window shows search results
    instead: a search field holds a query, result rows are listed (their
    identifier names a settings extension and a match inside it, "...extension&
    Advanced&..."), and no heading (static text with no identifier) is the
    pane's name. Found when "Wi-Fi" was searched in System Settings: the
    sidebar listed results, the pane stayed on General, and the done passed."""
    pane = pane_asked(task)
    if not pane:
        return None
    query = any(r.get("role") == "AXSearchField" and str(r.get("value") or "").strip() for r in rows)
    results = any("extension&" in str(r.get("id") or "") for r in rows)
    if not (query and results):
        return None
    want = _flat(pane)
    for r in rows:
        if r.get("role") == "AXStaticText" and not r.get("id"):
            if any(isinstance(r.get(k), str) and _flat(r[k]) == want for k in TEXT_KEYS):
                return None
    return f"the window lists search results, and no {pane} pane is open"


# A reminder task that names when: "tomorrow at 9 am", "on Friday", "at noon".
_REMINDER_TASK = re.compile(r"\bremind(?:er)?\b", re.IGNORECASE)
_WHEN = re.compile(
    r"\b(?:today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|noon|midnight|"
    r"next\s+week|morning|evening|afternoon|at\s+\d{1,2}(?::\d\d)?|\d{1,2}(?::\d\d)?\s*[ap]\.?m\b)",
    re.IGNORECASE,
)
_NONE_SCHEDULED = re.compile(r"^\s*Scheduled,\s*0\s+reminders?\s*$", re.IGNORECASE)


def reminder_undated(task: str, rows: list[dict]) -> str | None:
    """The task asks for a reminder at a day or time, and Reminders' own
    Scheduled list counts 0 reminders: no reminder has a date. Found when the
    whole request was typed into a new reminder's title; the date field stayed
    empty and the done passed. A dated reminder always counts in Scheduled,
    so a table that shows another count is not judged."""
    if not _REMINDER_TASK.search(task or "") or not _WHEN.search(task or ""):
        return None
    for r in rows:
        if any(isinstance(r.get(k), str) and _NONE_SCHEDULED.match(r[k]) for k in TEXT_KEYS):
            return "no reminder has a date or time: Reminders shows Scheduled, 0 reminders"
    return None


_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
# The day a task schedules for: today, tonight, tomorrow or the day after
# tomorrow as whole words, or on, next or this before a weekday. Never a
# possessive ("Monday's report"), and a bare weekday ("about Monday", "for
# Friday") is not a schedule. "The day after tomorrow" is read whole, so its
# last word is never taken for tomorrow.
_DAY_AFTER_TOMORROW = r"(?:the\s+)?day\s+after\s+tomorrow"
_RELATIVE_DAY = re.compile(rf"\b({_DAY_AFTER_TOMORROW}|today|tonight|tomorrow)\b(?!['’]s\b)", re.IGNORECASE)
_ON_WEEKDAY = re.compile(r"\b(?:on|next|this)\s+(" + "|".join(_DAYS) + r")\b(?!['’]s\b)", re.IGNORECASE)


def _day_word(text: str) -> str:
    """One spelling for a matched day: "Day after  tomorrow" -> "the day after tomorrow"."""
    return "the day after tomorrow" if re.fullmatch(_DAY_AFTER_TOMORROW, text, re.IGNORECASE) else text.casefold()


def asked_day(task: str) -> str | None:
    """The one day word the task schedules for, or None: none, or two
    different days (nothing is judged then)."""
    found = {_day_word(m.group(1)) for m in _RELATIVE_DAY.finditer(task or "")}
    found |= {m.group(1).casefold() for m in _ON_WEEKDAY.finditer(task or "")}
    if "tonight" in found and "today" in found:
        found.discard("tonight")  # the same day
    return found.pop() if len(found) == 1 else None


# A reminder's own day, as its row ("Incomplete, call mum, Reminders, Today at
# 9:00 AM") or its date field ("Today") shows it; a date in digits is not read.
_SHOWN_DAY = re.compile(r"^\s*(today|tomorrow|yesterday|" + "|".join(_DAYS) + r")\b", re.IGNORECASE)
_REMINDER_ROW = re.compile(r"^\s*(?:Incomplete|Completed),", re.IGNORECASE)


def _day_of(word: str, today: datetime.date) -> int | None:
    """The weekday (0 = Monday) a day word names, counted from `today`."""
    word = word.casefold()
    if word in ("today", "tonight"):
        return today.weekday()
    if word == "tomorrow":
        return (today + datetime.timedelta(days=1)).weekday()
    if word == "the day after tomorrow":
        return (today + datetime.timedelta(days=2)).weekday()
    if word == "yesterday":
        return (today - datetime.timedelta(days=1)).weekday()
    return _DAYS.index(word) if word in _DAYS else None


def shown_days(rows: list[dict]) -> list[str]:
    """The day words the reminders' rows and date fields show (never a
    suggestions popover's rows, which carry the dialog they sit in)."""
    out = []
    for r in rows:
        if r.get("dialog"):
            continue
        if r.get("role") == "AXTextField" and str(r.get("placeholder") or "") == "Add Date":
            texts = [r.get("value")]
        elif r.get("role") == "AXCell" and _REMINDER_ROW.match(str(r.get("label") or "")):
            texts = str(r["label"]).split(",")[1:]
        else:
            continue
        for text in texts:
            if isinstance(text, str) and (m := _SHOWN_DAY.match(text)):
                out.append(m.group(1))
    return out


def reminder_wrong_day(task: str, rows: list[dict], today: datetime.date | None = None) -> str | None:
    """The task asks for a reminder on a day ("tomorrow", "on Friday"), the
    reminders shown name a day, and none of them is that day. Found when
    "remind me to call mum tomorrow at 9 am" set the time and left the date
    on Today ("Today at 9:00 AM"). A date shown in digits, or no day shown,
    is not judged. The reason names only the asked day word."""
    if not _REMINDER_TASK.search(task or "") or not (asked := asked_day(task)):
        return None
    today = today or datetime.date.today()
    shown = shown_days(rows)
    if not shown or any(_day_of(s, today) == _day_of(asked, today) for s in shown):
        return None
    return f"the reminder shows another day than {asked}"


# The time a task asks for: "at 9 am", "9:30pm", "at 21:00", noon, midnight.
# Start the AM/PM alternative at "at" too, or the 24-hour alternative
# consumes "at 9:30" before the matcher reaches the "PM" in "at 9:30 PM".
# Only the groups are read, never the span of the match.
_ASKED_TIME = re.compile(
    r"\b(?:at\s+)?(\d{1,2})(?::(\d\d))?\s*([ap])\.?\s*m\b\.?|\bat\s+(\d{1,2}):(\d\d)\b|\b(noon|midnight)\b",
    re.IGNORECASE,
)
# A time as Reminders shows it: "9:00 AM", "21:00".
_SHOWN_TIME = re.compile(r"\b(\d{1,2}):(\d\d)(?:\s*([AP])\.?M\b)?", re.IGNORECASE)


def _hm(h: int, m: int, ap: str | None) -> tuple[int, int] | None:
    if ap:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if ap.lower() == "p" else 0)
    return (h, m) if 0 <= h < 24 and 0 <= m < 60 else None


def asked_time(task: str) -> tuple[int, int] | None:
    """The one time of day the task asks for, or None: none, or two
    different times."""
    found = set()
    for m in _ASKED_TIME.finditer(task or ""):
        if m.group(6):
            found.add((12, 0) if m.group(6).casefold() == "noon" else (0, 0))
        elif m.group(4):
            found.add(_hm(int(m.group(4)), int(m.group(5)), None))
        else:
            found.add(_hm(int(m.group(1)), int(m.group(2) or 0), m.group(3)))
    found.discard(None)
    return found.pop() if len(found) == 1 else None


def shown_times(rows: list[dict]) -> list[tuple[int, int]]:
    """The times the reminders' rows (after the title) and time fields show
    (never a suggestions popover's rows)."""
    out = []
    for r in rows:
        if r.get("dialog"):
            continue
        if r.get("role") == "AXTextField" and str(r.get("placeholder") or "") == "Add Time":
            texts = [r.get("value")]
        elif r.get("role") == "AXCell" and _REMINDER_ROW.match(str(r.get("label") or "")):
            texts = str(r["label"]).split(",")[2:]
        else:
            continue
        for text in texts:
            for m in _SHOWN_TIME.finditer(text if isinstance(text, str) else ""):
                if (hm := _hm(int(m.group(1)), int(m.group(2)), m.group(3))) is not None:
                    out.append(hm)
    return out


def reminder_wrong_time(task: str, rows: list[dict], today: datetime.date | None = None) -> str | None:
    """The task asks for a reminder at a time, the reminders shown name a
    time, and none of them is that time (r21-R p3 real-402: done over a
    reminder set at another time than 9:00 AM tomorrow). The title is never
    read as a time ("Incomplete, 9:00 AM, Tomorrow" is titled 9:00 AM). The
    asked time on another reminder never clears the asked one
    (asked_reminder_off_time)."""
    if not _REMINDER_TASK.search(task or "") or not (asked := asked_time(task)):
        return None
    shown = shown_times(rows)
    if not shown or (asked in shown and not asked_reminder_off_time(task, rows, asked, today)):
        return None
    h, m = asked
    return f"the reminder shows another time than {(h % 12) or 12}:{m:02d} {'PM' if h >= 12 else 'AM'}"


# What a reminder task asks to be reminded of: "remind me to call mum
# tomorrow at 9 am" -> "call mum", up to the first word of when.
_REMINDER_WHAT = re.compile(
    r"\bremind\s+(?:me\s+)?(?:to|about|that)\s+(.+?)"
    rf"(?=\s+(?:{_DAY_AFTER_TOMORROW}|today|tonight|tomorrow|on|next|this|at|by|in|every|each|from)\b|\s*[.,;!?]|\s*$)",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
# Function words a title need not repeat ("buy milk and eggs" is titled
# "Buy milk & eggs", "email Bob about the report" "Email Bob re: report").
_FILLER = frozenset(
    {"the", "a", "an", "my", "our", "your", "and", "or", "to", "about", "for", "with", "re", "of"}
    | {"at", "on", "in", "by", "from", "me", "remind"}
)
_SAME_WORD = {"mom": "mum"}


def _fold(word: str) -> str:
    """One spelling for a content word: case, mum/mom, a plural s."""
    w = _SAME_WORD.get(word.casefold(), word.casefold())
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _content(text: str) -> list[str]:
    return [_fold(w) for w in _WORD.findall(text) if w.casefold() not in _FILLER]


def reminder_words(task: str) -> list[str]:
    """The content words a reminder task asks the reminder to say (folded:
    _fold), or []."""
    m = _REMINDER_WHAT.search(task or "")
    return _content(m.group(1)) if m else []


def _titled(words: list[str], title: str) -> bool:
    """Most of the task's content words, at least two thirds rounded up,
    are in the title."""
    have = set(_content(title))
    return sum(w in have for w in words) >= -(-2 * len(words) // 3)


def asked_reminder_off_time(
    task: str, rows: list[dict], asked: tuple[int, int], today: datetime.date | None = None
) -> bool:
    """The asked reminder's own rows show only other times than `asked`:
    rows titled with the task's words (on the asked day, when one is asked)
    are listed, each shows a time, and none is `asked`. Public #3619: "call
    mum tomorrow at 9 am" stood over "Call mum, Tomorrow at 10:00 AM"
    because "Gym, Tomorrow at 9:00 AM" was listed too. False (the pooled
    times decide) when the task names no title, a time field shows `asked`
    (the reminder being edited), no row is the asked reminder, or one of
    them shows no time."""
    if not (words := reminder_words(task)):
        return False
    if asked in shown_times([r for r in rows if r.get("role") == "AXTextField"]):
        return False
    today = today or datetime.date.today()
    want = _day_of(day, today) if (day := asked_day(task)) else None
    own = []
    for r in rows:
        label = str(r.get("label") or "")
        if r.get("dialog") or r.get("role") != "AXCell" or not _REMINDER_ROW.match(label):
            continue
        parts = [p.strip() for p in label.split(",")[1:]]
        if not parts or not _titled(words, parts[0]):
            continue
        if want is not None and not any(
            (m := _SHOWN_DAY.match(p)) and _day_of(m.group(1), today) == want for p in parts[1:]
        ):
            continue
        own.append(shown_times([r]))
    return bool(own) and all(times and asked not in times for times in own)


def reminder_untitled(task: str, rows: list[dict], today: datetime.date | None = None) -> str | None:
    """The task asks for a reminder of something on a day, reminders on that
    day are listed, and none has the task's words in its title. Found when
    "remind me to call mum tomorrow at 9 am" was taken as done over a
    reminder already there, titled "9:00 AM" ("Incomplete, 9:00 AM,
    Tomorrow"), with no line run after opening Reminders. Rows that show no
    day are not judged; the reason names the missing title."""
    if not _REMINDER_TASK.search(task or "") or not (asked := asked_day(task)) or not (words := reminder_words(task)):
        return None
    today = today or datetime.date.today()
    want = _day_of(asked, today)
    on_day = []
    for r in rows:
        label = str(r.get("label") or "")
        if r.get("dialog") or r.get("role") != "AXCell" or not _REMINDER_ROW.match(label):
            continue
        parts = [p.strip() for p in label.split(",")[1:]]
        if any((m := _SHOWN_DAY.match(p)) and _day_of(m.group(1), today) == want for p in parts[1:]):
            on_day.append(parts[0] if parts else "")
    if not on_day or any(_titled(words, title) for title in on_day):
        return None
    return f'no reminder for {asked} has "{" ".join(words)}" in its title'


# A task that may add or change a calendar event: it names one, or a day or time.
_EVENT_TASK = re.compile(r"\b(?:calendar|event|appointment|meeting)s?\b", re.IGNORECASE)
_LAYERS = ("popover", "sheet", "dialog")
EVENT_UNSAVED = "the new item is not saved yet: its popover is still open"
QUICK_EVENT_UNSENT = "the new event is not created yet: its text is still in the Quick Event field"
# A length as a task or Quick Event text says it: "for 30 minutes", "for an
# hour", "for 1 hour 30 minutes". Calendar's Quick Event reads the day and
# start time but keeps such words in the title.
EVENT_LENGTH = re.compile(
    r"\s*\bfor\s+(?:about\s+)?(?:\d+(?:[.,]\d+)?|an?|one|two|three|half\s+an?)\s*-?\s*"
    r"(?:minutes?|mins?|hours?|hrs?|h)\b(?:\s*(?:and\s+)?\d+\s*(?:minutes?|mins?|m)\b)?",
    re.IGNORECASE,
)
EVENT_TITLE_LENGTH = 'the event\'s title still holds the length "{length}"'
# Where Calendar shows an event's title: the open event's title field (its
# id, or its "New Event" placeholder when a read gives no id), and the grid's
# event text ("Coffee with Sam for 30 minutes. Starts on ...").
_TITLE_FIELD_IDS = frozenset({"title-field"})


def event_title_length(task: str, rows: list[dict]) -> str | None:
    """The task gives an event a length ("for 30 minutes"), and the open
    event's title field, or an event the calendar shows, holds those very
    words: Quick Event kept them in the title. Found in calendar-002: "Coffee
    with Sam for 30 minutes", 11 AM to 12 PM, and the done claimed the asked
    event. Refuse-only: it never passes a done. Text still in the Quick Event
    field is not judged here (event_unsaved says it is not created)."""
    if not (_EVENT_TASK.search(task or "") or _WHEN.search(task or "")):
        return None
    m = EVENT_LENGTH.search(task or "")
    if m is None:
        return None
    want = _flat(m.group())
    for r in rows:
        if r.get("id") == "QuickEventCell":
            continue
        if r.get("id") in _TITLE_FIELD_IDS or (r.get("role") == "AXTextField" and r.get("placeholder") == "New Event"):
            texts = [r.get("value")]
        elif r.get("role") == "AXStaticText":
            texts = [r.get(k) for k in TEXT_KEYS]
        else:
            continue
        if any(isinstance(t, str) and want in _flat(t) for t in texts):
            return EVENT_TITLE_LENGTH.format(length=m.group().strip())
    return None


def event_unsaved(task: str, rows: list[dict]) -> str | None:
    """Calendar's new-event popover is still open: its Event / Reminder switch
    sits at the top of the popover. Until the popover closes by a click
    elsewhere or Return in its title, Calendar has not stored the event
    (Escape throws it away), though the grid already draws it. Found when a
    Quick Event left "Dentist" on the right day and time with the popover
    open, and the calendar held no such event. An open committed event shows
    no such switch, and is not judged. The Quick Event field (cmd+N) still
    open with text in it is not saved either: Calendar makes nothing until
    Return in that field."""
    if not (_EVENT_TASK.search(task or "") or _WHEN.search(task or "")):
        return None
    opened = [r for r in rows if r.get("layer") in _LAYERS or r.get("dialog")]
    # The switch counts in or out of a popover layer: Calendar's new-item
    # popover is its own window, which some reads list with no layer (set g
    # real-237 p2). The two radios together show nowhere else in Calendar; its
    # toolbar segments are Calendars, Inbox, Day, Week, Month and Year.
    switch = {
        str(r.get("label") or r.get("title") or "").strip().casefold() for r in rows if r.get("role") == "AXRadioButton"
    }
    quick = any(
        (r.get("id") == "QuickEventCell" or str(r.get("label") or "").strip() == "New Quick Event")
        and str(r.get("value") or "").strip()
        for r in opened
    )
    if quick:
        return QUICK_EVENT_UNSENT
    if {"event", "reminder"} <= switch:
        return EVENT_UNSAVED
    return EVENT_UNSAVED if expanded_new_event(rows) else None


def expanded_new_event(rows: list[dict]) -> bool:
    """The new event popover in its expanded form (after a press on its date
    button), which lists no Event / Reminder switch: its title field and its
    All-day checkbox, both in an open popover, sheet or dialog (real-237:
    step_done alone took the done there and the event was not saved)."""
    opened = [r for r in rows if r.get("layer") in _LAYERS or r.get("dialog")]
    ids = {str(r.get("id") or "") for r in opened}
    title = any(
        r.get("id") == "title-field" or (r.get("role") == "AXTextField" and r.get("placeholder") == "New Event")
        for r in opened
    )
    return title and "allday-checkbox" in ids


RULES = (
    timer_mismatch,
    search_results_not_pane,
    reminder_undated,
    reminder_wrong_day,
    reminder_wrong_time,
    reminder_untitled,
    event_title_length,
    event_unsaved,
)


# A task about the page on screen ("skip to 2 minutes into this video"): its
# done stands only on that page. real-204: a press on the
# channel link left the watch page, the channel trailer played, "press 5"
# put it at 2:03 and step_done said 0.90.
_THIS_PAGE = re.compile(r"\bthis\s+(video|page|tab|site|website)\b", re.IGNORECASE)
_VIDEO_PATH = re.compile(r"^/(?:shorts|embed|live)/([\w-]{6,})")
PAGE_LEFT = "the browser left the page the task started on"


# A task that asks to leave the page ("open the docs link on this page", "go
# to the channel of this video") is done somewhere else: never judged.
_LEAVES_PAGE = re.compile(
    r"\b(?:link|links|open|opens|go\s+to|visit|follow|navigate|channel|next|another|other)\b", re.IGNORECASE
)


def this_page(task: str) -> str | None:
    """The kind of page the task names ("video", "page", "tab", "site"), or
    None (also for a task that asks to go to another page)."""
    m = _THIS_PAGE.search(task or "")
    if not m or _LEAVES_PAGE.search(task or ""):
        return None
    return m.group(1).casefold().replace("website", "site")


def page_url(rows: list[dict]) -> str | None:
    """The browser address field's value, or None when none reads."""
    from .table_proof import _address_value

    return next((v for el in rows if (v := _address_value(el))), None)


# Opening a named web destination needs a change to the browser itself.
# A README link or inline preview on a repository root is not the file.
_OPEN_WEB = re.compile(r"\bopen\s+(?:(?:the|a|an)\s+)?(.+)", re.I)
_OPEN_KIND = re.compile(r"\b(?:file|page|link|article|website|url)\b", re.I)
_NAV_UNREAD = "the active browser URL or page title could not be compared after the action"
_NAV_SAME = "the active browser URL and page title did not change after the action"
_NAV_WRONG = "the changed browser URL or page title does not name the requested destination"


def open_target(task: str) -> str | None:
    """The named part of 'open the README file of this repository',
    'open the installation guide page' or 'open the file called x.py'."""
    m = _OPEN_WEB.search(task)
    if not m:
        return None
    if url := re.match(r"https?://([^?#\s]+)", m[1], re.I):
        return url[1].casefold().rstrip("./")
    phrase = re.split(r"\s+(?:and|then|on|from|in|of|using)\s+|[,;]", m[1], maxsplit=1, flags=re.I)[0]
    if kind := _OPEN_KIND.search(phrase):
        phrase = phrase[: kind.start()].strip() or re.sub(
            r"^(?:called|named|to|for)\s+", "", phrase[kind.end() :].strip(), flags=re.I
        )
    elif not re.search(r"\b(?:readme|license|changelog|contributing)\b|\w\.\w", phrase, re.I):
        return None
    return phrase.strip(" \"'`“”‘’.!?").casefold() or ""


def explicit_address(task: str) -> str | None:
    """The host and path of an http(s) address the task opens ("open
    https://docs.example.org/team/guide"), in the form active_page reads:
    lower-case host with no www., decoded path, no trailing slash, query or
    fragment. None for a named destination or no open."""
    from urllib.parse import unquote, urlsplit

    m = _OPEN_WEB.search(task or "")
    url = re.match(r"https?://[^\s]+", m[1], re.I) if m else None
    if not url:
        return None
    try:
        page = urlsplit(url[0].rstrip(".,;:!?)\"'”’"))
        host = page.hostname
    except ValueError:
        return None
    if not host or page.username:
        return None
    return _address_key(host + unquote(page.path).rstrip("/"))


def _address_key(address: str) -> str:
    return address.casefold().removeprefix("www.")


def active_page(rows: list[dict]) -> tuple[str, str]:
    """Only the focused browser window, or a single unambiguous address
    and web area on older clients. Never a link, background tab or query."""
    from urllib.parse import unquote, urlsplit
    from ..safety.gate import browser_address_bar

    visible = [r for r in rows if not r.get("covered") and not r.get("offscreen")]
    bars = [r for r in visible if r.get("page_rect")]
    if bars:
        if len(bars) != 1:
            return "", ""
        url, title = bars[0].get("page_url"), bars[0].get("page_title")
    else:
        addresses = [r.get("value") for r in visible if browser_address_bar(r, marked=False)]
        titles = [r.get("title") or r.get("label") for r in visible if r.get("role") in ("AXWebArea", "webarea")]
        url = addresses[0] if len(addresses) == 1 else ""
        title = titles[0] if len(titles) == 1 else ""
    address = ""
    if isinstance(url, str) and url and " " not in url:
        try:
            page = urlsplit(url if "://" in url else "https://" + url)
            if page.scheme in ("https", "http") and page.hostname and not page.username:
                address = page.hostname + unquote(page.path).rstrip("/")
        except ValueError:
            pass
    return address, _flat(str(title or ""))


def navigation_reason(brain: loop.Brain) -> str | None:
    from . import table_proof

    target = open_target(brain.task or "")
    if target is None or brain.cfg.dry_run or brain.elements is None:
        return None
    lines = table_proof.record_for(brain).lines
    if not lines:
        return None
    action = next(
        (
            r
            for r in reversed(lines)
            if r.ok and r.verb in ("el_press", "click", "double", "press", "open", "type", "el_type")
        ),
        None,
    )
    # A browser name alone gives no starting page to compare. Once we
    # have a baseline, a missing read after the action still blocks done.
    before = (action or lines[-1]).table
    old = active_page(list(before.elements.values())) if before else ("", "")
    if not any(old):
        return None
    if action is None:
        return _NAV_UNREAD
    generic = not target or target in ("first", "second", "third", "last", "this", "that")
    if generic:
        target = (action.element or {}).get("title") or (action.element or {}).get("label") or ""
    if action.verb in ("type", "el_type") and not any(k in action.text for k in ("\n", "\r")):
        return _NAV_UNREAD
    frame = brain.ring.newest()
    rows = rows_after_input(brain)
    if rows is None or frame is None or not brain._shows_last_input(frame):
        return _NAV_UNREAD
    new = active_page(rows)
    pairs = [(a, b) for a, b in zip(old, new) if a and b]
    if not pairs:
        return _NAV_UNREAD
    changed = [b for a, b in pairs if a != b]
    if not changed:
        return _NAV_SAME
    if (address := explicit_address(brain.task or "")) is not None:
        # An explicit address names one page: its host and its path in
        # order. A title or an address that holds the same words elsewhere
        # (another host, a reversed path, a subpage) is another page.
        if not new[0]:
            return _NAV_UNREAD
        return None if _address_key(new[0]) == address else _NAV_WRONG
    words = set(re.findall(r"[^\W_]+", target.casefold()))
    if generic and not words:
        return None  # An unnamed click has only the page change to verify.
    if not words or not any(words <= set(re.findall(r"[^\W_]+", value.casefold())) for value in changed):
        return _NAV_WRONG
    return None


def page_identity(url: str | None, kind: str) -> str | None:
    """What makes the page the same page: for "this video", a YouTube
    video's id when it has one, else host and path; for "this page", "this
    tab" and "this site", the host alone (a form on the page posts to
    another path: real-021 "reserve the cheapest room on this page" passed
    on /e2e/form). None: unreadable."""
    from urllib.parse import parse_qs, urlsplit

    if not url or " " in url.strip():
        return None
    try:
        parts = urlsplit(url.strip() if "://" in url else "https://" + url.strip())
        host = (parts.hostname or "").casefold()
        query = parse_qs(parts.query)
    except ValueError:
        return None
    host = host.removeprefix("www.").removeprefix("m.")
    if "." not in host:
        return None
    if kind != "video":
        return host
    if host in ("youtube.com", "music.youtube.com", "youtu.be"):
        if host == "youtu.be" and len(parts.path.strip("/")) >= 6:
            return "video:" + parts.path.strip("/")
        if parts.path.rstrip("/") == "/watch" and query.get("v"):
            return "video:" + query["v"][0]
        if m := _VIDEO_PATH.match(parts.path):
            return "video:" + m.group(1)
    return host + (parts.path.rstrip("/") or "/")


def page_left(task: str, start_url: str | None, rows: list[dict]) -> str | None:
    """PAGE_LEFT (with the start address) when a task about the page on
    screen is done on another page. Never a reason when the start or the
    current address does not read."""
    kind = this_page(task)
    if kind is None:
        return None
    start = page_identity(start_url, kind)
    now = page_identity(page_url(rows), kind)
    if start is None or now is None or start == now:
        return None
    return f"{PAGE_LEFT} ({start_url})"


def judged(task: str) -> bool:
    """Whether any rule reads the table for this task."""
    task = task or ""
    return bool(
        asked_duration(task)
        or this_page(task)
        or pane_asked(task)
        or (_REMINDER_TASK.search(task) and (_WHEN.search(task) or asked_day(task)))
        or _EVENT_TASK.search(task)
        or _WHEN.search(task)
    )


def against_task(task: str, rows: list[dict]) -> str | None:
    """Why the rows contradict the task's done, or None."""
    return next((why for rule in RULES if (why := rule(task, rows))), None)


def _table_after_input(brain: loop.Brain) -> ElementTable | None:
    """The element table for the newest frame size, read after the
    last action line went out (no action yet: any table). None: no table,
    or only one from before the last input."""
    els, frame = brain.elements, brain.ring.newest()
    if els is None or frame is None:
        return None
    table = els.for_frame(frame.width, frame.height)
    if table is None or not isinstance(getattr(table, "elements", None), dict):
        return None
    seq0 = brain._seq_at_mutation
    if seq0 is not None and table.frame_seq <= seq0:
        return None
    return table


def rows_after_input(brain: loop.Brain) -> list[dict] | None:
    table = _table_after_input(brain)
    return list(table.elements.values()) if table else None


# Setting a value in a document is an edit, not a settings switch. Keep
# positive proof narrow: one named top-level JSON property and one save.
_JSON_EDIT = re.compile(
    r'(?:set|change) ["\x27`]?([\w.-]+)["\x27`]? to (true|false|-?\d+) in ([\w.-]+\.json) and save(?: it)?[.!]?',
    re.I,
)
_DIRTY = "the active editor document still has unsaved changes"
_READBACK = "the saved editor document does not show the requested value"
_SAVE_UNKNOWN = "the editor has not confirmed the save in the requested document"
_SIBLINGS = "the saved editor document lost or changed settings the task did not ask to change"


def json_edit(task: str) -> re.Match | None:
    return _JSON_EDIT.fullmatch(" ".join(task.split()))


def editor_save(brain: loop.Brain) -> str | None:
    """Empty string for a proven edit, a reason to refuse, None to leave
    verification alone. Never infer a save from a shortcut or title alone."""
    import json
    from . import table_proof

    task = brain.task or ""
    if brain.cfg.dry_run or not re.search(r"\bsave\b", task, re.I):
        return None
    rec = table_proof.record_for(brain)
    frame = brain.ring.newest()
    rows = rows_after_input(brain)
    # A follow-up can start in a duplicate while an earlier save was
    # interrupted. A replacement in that copy does not prove the original.
    replacement = re.search(r"""\b(?:change|replace)\s+['"]([^'"]+)['"]\s+(?:to|with)\s+['"]([^'"]+)['"]""", task, re.I)
    original = re.search(r"\b(?:editable )?original\b", task, re.I)
    version = re.search(r"\bversion of (?:[^\s]+/)?([^/\s]+\.\w+) to (v\d+)\b", task, re.I)
    revision = bool(version or (replacement and original))
    if not rec.lines:
        return _SAVE_UNKNOWN if revision else None
    before = rec.lines[-1].table
    known_editor = before and any(r.get("editor_file") for r in before.elements.values())
    fields = [r for r in rows or [] if r.get("editor_file") and not r.get("covered")]
    if not rows or len(fields) != 1 or frame is None or not brain._shows_last_input(frame):
        return _SAVE_UNKNOWN if revision or (known_editor and json_edit(task)) else None
    field = fields[0]
    if field.get("editor_dirty") is True:
        return _DIRTY
    if revision:
        if field.get("editor_dirty") is not False or not rec.same_task(task) or rec.changed:
            return _SAVE_UNKNOWN
        value = field.get("value") or ""
        if version and (field["editor_file"] != version[1] or version[2] not in value.split()):
            return _READBACK
        if replacement and original:
            # Never guess the original from a copy's title or the file
            # mentioned only in a "leave untouched" instruction.
            initial = rec.lines[0].table
            sources = [r for r in initial.elements.values() if r.get("editor_file")] if initial else []
            if len(sources) != 1 or sources[0]["editor_file"] != field["editor_file"]:
                return _SAVE_UNKNOWN
            old = sources[0].get("value") or ""
            if replacement[1] not in old or value != old.replace(replacement[1], replacement[2]):
                return _READBACK
    edit = json_edit(task)
    if not edit:
        return None
    last = rec.lines[-1]
    if (
        last.verb != "press"
        or set(last.keys) not in ({"cmd", "s"}, {"command", "s"})
        or not rec.same_task(task)
        or rec.decider_failed
        or not table_proof.all_ran(brain.confirmed)
        or any(not r.ok or r.asked for r in rec.lines)
        or not any(r.verb in ("type", "el_type") for r in rec.lines)
        or field.get("editor_dirty") is not False
        or field["editor_file"] != edit[3]
        or any(r.get("layer") or r.get("dialog") for r in rows)
    ):
        return _SAVE_UNKNOWN
    baseline = _edited_document(rec.lines, edit[3])
    if baseline is None:
        return _SAVE_UNKNOWN
    try:
        # Keep duplicate keys: two different values cannot prove the edit.
        text = field.get("value", "")
        if not text.startswith("{"):
            return _SAVE_UNKNOWN
        items = json.loads(text, object_pairs_hook=lambda pairs: pairs)
        values = [value for key, value in items if key == edit[1]]
        wanted = json.loads(edit[2].lower())
        saved, start = json.loads(text), json.loads(baseline)
    except (ValueError, TypeError):
        return _SAVE_UNKNOWN
    if len(values) != 1 or type(values[0]) is not type(wanted) or values[0] != wanted:
        return _READBACK
    # The task names one setting: every other one the document showed
    # before the first edit is still there with the same value. Key order
    # and whitespace do not count.
    if not isinstance(start, dict) or not isinstance(saved, dict):
        return _SAVE_UNKNOWN
    if any(k != edit[1] and (k not in saved or _typed(saved[k]) != _typed(v)) for k, v in start.items()):
        return _SIBLINGS
    return ""


# Keys that select, move or delete inside the document. Any other line
# (a click, a tab or window shortcut, Return in a dialog) may change which
# document the editor shows, so it cannot sit between the edit and the save.
_IN_DOCUMENT_KEYS = frozenset(
    "cmd command ctrl control shift alt option a z left right up down home end pageup pagedown "
    "backspace delete forwarddelete".split()
)


def _stays_in_document(line) -> bool:
    if line.verb in ("type", "el_type"):
        return True
    return line.verb == "press" and bool(line.keys) and {k.casefold() for k in line.keys} <= _IN_DOCUMENT_KEYS


def _edited_document(lines: list, file: str) -> str | None:
    """The requested document's text as the first typing line saw it, when
    that line, every line after it up to the closing save, and every line
    before it in its own turn could not have switched to another document,
    and each typing line and the save were planned on a table whose one
    editor shows the requested file. None: the edit or the save may have
    gone to another document."""
    typed = [i for i, r in enumerate(lines) if r.verb in ("type", "el_type")]
    if not typed:
        return None
    first, save = typed[0], len(lines) - 1
    if not all(_stays_in_document(r) for r in lines[first:save]):
        return None
    if not all(_stays_in_document(r) for r in lines[:first] if r.turn == lines[first].turn):
        return None
    shown = None
    for i in [*typed, save]:
        table = lines[i].table
        rows = [r for r in table.elements.values() if r.get("editor_file") and not r.get("covered")] if table else []
        if len(rows) != 1 or rows[0]["editor_file"] != file:
            return None
        if i == first:
            shown = rows[0].get("value")
    return shown if isinstance(shown, str) else None


def _typed(value: object) -> object:
    """A JSON value compared by type as well: 1, 1.0 and true differ."""
    if isinstance(value, dict):
        return ("object", sorted((k, _typed(v)) for k, v in value.items()))
    if isinstance(value, list):
        return ("array", [_typed(v) for v in value])
    return (type(value).__name__, value)


def new_event_popover(rows: list[dict]) -> bool:
    """Calendar's new-event popover is listed: its Event / Reminder switch
    (the two radios together show nowhere else in Calendar), or its expanded
    form (expanded_new_event)."""
    switch = {
        str(r.get("label") or r.get("title") or "").strip().casefold() for r in rows if r.get("role") == "AXRadioButton"
    }
    return {"event", "reminder"} <= switch or expanded_new_event(rows)


EVENT_CLOSED_UNSAVED = "the new event's popover was closed by a key before the event was saved, so it may be gone"
EVENT_CLOSED_FEEDBACK = (
    "You wrote done, but {why}. Look for the event in the calendar view; if it is not there, add it again, and "
    "save it by clicking an empty part of the calendar. Then check it before you write done."
)


_TAB_CONTENT = "the requested tab's page content is not visible"
FINDER_APPS = {"finder", "com.apple.finder"}
FINDER_TOGGLE = {"cmd", "shift", "."}
_FINDER_EVEN = "an even number of Finder toggles may have restored the original visibility"
_FINDER_OFF = "Finder's hidden file preference is off"
_FINDER_UNKNOWN = "Finder's hidden file preference could not be read in a focused window"
_FINDER_HIDDEN = "Finder has not shown any hidden files"
_SHOW_HIDDEN = re.compile(r"\b(?:show|display|reveal) (?:all )?hidden files\b", re.I)


_TRASH_MOVE = re.compile(r"move (.+?) (?:on|from) (?:the )?desktop to (?:the )?trash[.!]?", re.I)
_LINES = re.compile(r"\bwith (.+?) on separate lines\b", re.I)
_LINES_UNREAD = "the TextEdit document does not show the requested items with their exact spelling and case"
_TAB_LIST = re.compile(r"\bopen (?:the )?(.+?) pages of (\S+) in (\w+) (?:separate )?tabs\b", re.I)
_TABS_UNREAD = "the requested pages could not be verified in distinct browser tabs"
_MAP_3D = re.compile(r"\b(?:show|view|display) (?:me )?(?:the )?(.+?) in 3d in (?:apple )?maps\b", re.I)
_MAP_UNREAD = "Maps does not show the requested place with 3D active"


def finder_setting(task: str) -> bool:
    return bool(_SHOW_HIDDEN.search(task) and re.search(r"\bfinder\b", task, re.I))


def trash_moved(brain: loop.Brain) -> bool:
    """A confirmed Finder move is a file operation, not a settings switch."""
    from ..draw import ALL_DRAW_VERBS
    from . import table_proof

    task = brain.task or ""
    if not (move := _TRASH_MOVE.fullmatch(task.strip())) or (brain.frontmost_app() or "").casefold() not in FINDER_APPS:
        return False
    record = table_proof.record_for(brain)
    if not record.same_task(task) or brain._confirmation_refused:
        return False
    actions = [r for r in record.lines if r.verb not in ALL_DRAW_VERBS]
    if len(actions) < 2:
        return False
    select, delete = actions[-2:]
    if not (
        select.ok
        and select.verb == "el_press"
        and select.element
        and delete.ok
        and delete.asked
        and delete.verb == "press"
        and set(delete.keys) in ({"cmd", "backspace"}, {"cmd", "delete"})
        and delete.table
        and (delete.table.app or "").casefold() in FINDER_APPS
    ):
        return False
    name = _flat(move[1].strip('"'))

    def named(row: dict) -> bool:
        return any(_flat(str(row.get(k) or "")) == name for k in TEXT_KEYS)

    after = _table_after_input(brain)
    if not after or after.truncated or (after.app or "").casefold() not in FINDER_APPS:
        return False
    if not named(select.element) or any(named(row) for row in after.elements.values()):
        return False

    def desktop(table: ElementTable) -> set[tuple[int, int]]:
        return {
            (r["x"], r["y"])
            for r in table.elements.values()
            if r.get("role") == "AXStaticText" and _flat(str(r.get("value") or "")) == "desktop"
        }

    return bool(desktop(delete.table) & desktop(after))


def _items(text: str) -> list[str]:
    return [s.strip() for s in re.split(r",|\band\b", text, flags=re.I) if s.strip()]


def _tab_pages(brain: loop.Brain, match: re.Match, rows: list[dict]) -> bool:
    from urllib.parse import unquote, urlsplit
    from ..instant import is_browser
    from . import table_proof

    names = {_flat(name) for name in _items(match[1])}
    # One page name per requested tab: "User Guide" and "User-Guide" name
    # the same page, so one URL would answer both.
    pages = {_page_name(name) for name in names}
    count = match[3].casefold()
    expected = int(count) if count.isdecimal() and len(count) <= 2 else _NUMBER_WORDS.get(count)
    front = brain.frontmost_app()
    if not is_browser(front) or len(names) != expected or len(pages) != len(names):
        return False
    # A page link or a prior visit is not a tab. Require distinct current
    # tabs and a matching browser address observed for each destination.
    tabs = {
        _flat(str(r.get("title") or r.get("label") or "")) for r in rows if r.get("role") in {"AXRadioButton", "AXTab"}
    }
    if not names <= tabs:
        return False
    host = match[2].casefold().removeprefix("https://").removeprefix("http://").rstrip("/")
    seen = set()
    record = table_proof.record_for(brain)
    if not record.same_task(brain.task or ""):
        return False
    previous = (r.table.elements.values() for r in record.lines if r.table and r.table.app == front)
    for table in [rows, *previous]:
        bars = [e for e in table if e.get("page_rect") and not e.get("covered") and not e.get("offscreen")]
        if len(bars) != 1 or not bars[0].get("page_url"):
            continue
        try:
            url = urlsplit(bars[0]["page_url"])
        except ValueError:
            continue
        if url.scheme in {"http", "https"} and url.netloc.casefold() == host:
            page = unquote(url.path.rstrip("/").rsplit("/", 1)[-1]).casefold()
            seen.add(_page_name(page.removesuffix(".html").removesuffix(".htm")))
    return pages <= seen


def _page_name(text: str) -> str:
    """A tab title or URL basename as words: "User Guide", "user-guide",
    "user_guide" and "User%20Guide" (decoded) are the same page name."""
    return " ".join(re.split(r"[\s_-]+", _flat(text).strip(" _-")))


def content_result(brain: loop.Brain) -> str | None:
    """Require the result, not a successful input or a still-available action."""
    from . import table_proof

    task = brain.task or ""
    lines = _LINES.search(task) if "textedit" in task.casefold() else None
    tabs = _TAB_LIST.search(task)
    place = _MAP_3D.search(task)
    if not (lines or tabs or place) or brain.cfg.dry_run or brain.gate.platform != "macos":
        return None
    rows = [e for e in rows_after_input(brain) or [] if not e.get("covered") and not e.get("offscreen")]
    front = (brain.frontmost_app() or "").casefold()
    if lines:
        # Finder may be frontmost after checking the saved file. Use only
        # the last TextEdit table. AX flattens line breaks to spaces.
        editors = {"textedit", "com.apple.textedit"}
        if front not in editors:
            if front not in FINDER_APPS or not rows:
                return _LINES_UNREAD
            last = next(
                (
                    r.table
                    for r in reversed(table_proof.record_for(brain).lines)
                    if r.table and (r.table.app or "").casefold() in editors
                ),
                None,
            )
            rows = (
                [r for r in last.elements.values() if not r.get("covered") and not r.get("offscreen")] if last else []
            )
        values = {e["value"] for e in rows if e.get("role") == "AXTextArea" and e.get("value")}
        return None if values == {" ".join(_items(lines[1]))} else _LINES_UNREAD
    if tabs:
        return None if _tab_pages(brain, tabs, rows) else _TABS_UNREAD
    if place:
        buttons = {
            _flat(str(e.get("title") or e.get("label") or "")): e.get("value")
            for e in rows
            if e.get("role") == "AXButton"
        }
        active = "2d mode" in buttons or buttons.get("3d mode") in {"1", "on", "true"}
        selected = any(
            e.get("role") == "AXSearchField" and _flat(str(e.get("value") or "")) == _flat(place[1]) for e in rows
        )
        if front not in {"maps", "com.apple.maps"} or not active or not selected or "directions" not in buttons:
            return _MAP_UNREAD
    return None


def switch_result(brain: loop.Brain) -> str | None:
    """Check a written done against the active app after the switch."""
    from ..instant import is_browser
    from . import done_proof, table_proof

    if brain.cfg.dry_run or brain.gate.platform != "macos":
        return None
    task = brain.task or ""
    target = done_proof.tab_target(task)
    finder = finder_setting(task)
    if target is None and not finder:
        return None
    front = brain.frontmost_app()
    rows = [e for e in rows_after_input(brain) or [] if not e.get("covered") and not e.get("offscreen")]
    if finder:
        # The shortcut toggles either way. Do not infer the result from a
        # posted key, or ask for another toggle on an unreadable window.
        toggles = sum(
            1
            for r in table_proof.record_for(brain).lines
            if r.ok
            and r.verb == "press"
            and set(r.keys) == FINDER_TOGGLE
            and (not r.table or not r.table.app or r.table.app.casefold() in FINDER_APPS)
        )
        if toggles and toggles % 2 == 0:
            return _FINDER_EVEN
        states = [e["finder_shows_hidden"] for e in rows if "finder_shows_hidden" in e]
        if len(states) != 1 or (front or "").casefold() not in FINDER_APPS:
            return _FINDER_UNKNOWN
        if states[0] is not True:
            return _FINDER_OFF
        if any(
            e.get("role") in {"AXImage", "AXCell", "AXRow", "AXStaticText"}
            and any(re.match(r"^\.[^.\s]", str(e.get(k) or "")) for k in TEXT_KEYS)
            for e in rows
        ):
            return None
        return _FINDER_HIDDEN

    # A browser's selected radio and address can both change while the
    # page is still missing. A fresh web area or matching document heading
    # supplies the independent evidence. Ignore tabs inside other apps.
    rec = table_proof.record_for(brain)
    before = next((r.table for r in reversed(rec.lines) if r.ok and r.table), None)
    if not is_browser(front):
        # A failed tab click can lead the planner to a similarly named
        # section in a different app. Keep the original browser context.
        return _TAB_CONTENT if any(r.table and is_browser(r.table.app) for r in rec.lines) else None
    focus = brain.client_focus() or {}
    areas = [e for e in rows if e.get("role") in {"AXWebArea", "webarea"}]
    if focus.get("role") == "AXWebArea":
        areas = [focus]
    if target:

        def matches(e: dict) -> bool:
            return any(_flat(str(e.get(k) or "")) == target for k in TEXT_KEYS)

        if areas:
            return None if len(areas) == 1 and matches(areas[0]) else _TAB_CONTENT
        # On Chrome the table can omit the web area itself. A page heading
        # below the address bar must agree with the active document.
        from ..safety.gate import browser_address_bar

        bars = [e for e in rows if browser_address_bar(e, marked=False)]
        url, title = active_page(rows)
        if len(bars) != 1 or not re.search(r"(?<!\w)" + re.escape(target) + r"(?!\w)", _flat(url + " " + title)):
            return _TAB_CONTENT
        bottom = bars[0]["y"] + bars[0]["h"]
        if any(e.get("role") in {"AXStaticText", "AXHeading"} and e.get("y", 0) > bottom and matches(e) for e in rows):
            return None
        return _TAB_CONTENT
    old = active_page(list(before.elements.values())) if before else ("", "")
    if areas and any(a and b and a != b for a, b in zip(old, active_page(rows))):
        return None
    return _TAB_CONTENT


def revision_dependency(previous: bool, task: str) -> bool:
    """Only carry an unfinished edit into a step that depends on its output."""
    return previous and bool(re.search(r"\b(?:that saved|editable original|frozen copy|that revision)\b", task, re.I))


def unconfirmed(brain: loop.Brain) -> str | None:
    """Why the table read after the last input contradicts the done, or None
    when the done stands."""
    if getattr(brain, "unfinished_revision", False):
        return "an earlier revision required by this step did not finish. Check the original and its saved copy"
    if why := navigation_reason(brain) or editor_save(brain) or content_result(brain):
        brain._log("done_state", ok=False, why=why)
        brain._refused_why = why
        return why
    if brain.cfg.dry_run or not judged(brain.task or ""):
        return None
    if getattr(brain, "_event_closed_by_key", False):
        # calendar-002: a key closed the new event's popover in the reply
        # that wrote done; the event was never stored, and the table after it
        # shows no popover, so nothing below would refuse the done.
        brain._log("done_state", ok=False, why=EVENT_CLOSED_UNSAVED)
        return EVENT_CLOSED_UNSAVED
    rows = rows_after_input(brain)
    if rows is None:
        brain._log("done_state", ok=None, why="no table read after the last input")
        return None
    task = brain.task or ""
    why = against_task(task, rows) or page_left(task, getattr(brain, "_start_url", None), rows)
    brain._log("done_state", ok=why is None, **({"why": why} if why else {}))
    # The newest state read for the run's end (loop.not_done_summary).
    brain._refused_why = why
    return why


FEEDBACK = (
    "You wrote done, but the app does not show it: {why}. Set the duration in the timer's own hours, "
    "minutes and seconds controls (not its name or label field), start it, and check the time it shows "
    "before you write done."
)
PANE_FEEDBACK = (
    "You wrote done, but the app does not show it: {why}. Click the pane itself (its row in the sidebar, "
    "or its search result) and check its heading before you write done."
)
REMINDER_FEEDBACK = (
    "You wrote done, but the app does not show it: {why}. Set the day and time in the reminder's own date "
    "and time fields (its details), not in its title, and check them before you write done."
)
REMINDER_TITLE_FEEDBACK = (
    "You wrote done, but the app does not show it: {why}. Check the reminder's title and fix it in its own field "
    "if it is not the task's, then check it before you write done."
)
# Never Escape here: it throws the new event away. Return in the title closed
# the popover in some runs and not in others (calendar-002, real-237: two
# Returns each, still open), so the click comes first.
EVENT_FEEDBACK = (
    "You wrote done, but the new item is not saved yet: its popover is still open. Click an empty part of the "
    "calendar, away from the popover and any event, to save it (Return in its title does not always close it), "
    "then check it in the calendar view before you write done."
)
EVENT_TITLE_FEEDBACK = (
    "You wrote done, but the app does not show it: {why}; Calendar's Quick Event kept those words in the title. "
    "Put only the title in the event's title field (open the event if it is closed, select all in the title "
    "field, type the title), then click an empty part of the calendar to save it, and say in done the times "
    "the event shows. Check the event in the calendar view before you write done."
)
QUICK_EVENT_FEEDBACK = (
    "You wrote done, but the new event is not created yet: its text is still in the Quick Event field. Press "
    "Return in that field to create it, then check it in the calendar view before you write done."
)

PAGE_FEEDBACK = (
    "You wrote done, but the browser is no longer on the page the task is about: it started on {start}. Go back "
    "to that page and check the task there; if it is already done, write done."
)


def feedback(why: str) -> str:
    """The note to the planner for a done a rule sent back."""
    if why == _MAP_UNREAD:
        return "Keep the place card open and check that Maps now offers 2D mode. Repeated clicks may undo the change."
    if why == _LINES_UNREAD:
        return "Check each TextEdit line against the request, including capitalization. Correct any changes and save again."
    if why == _TABS_UNREAD:
        return "Check each requested page in its own tab. Verify the addresses, including the page names, before finishing."
    if why == _TAB_CONTENT:
        return "Check the page content in the requested tab. If it is missing, click the tab itself and check again."
    if why == _FINDER_OFF:
        return "Finder reports hidden files are off. Focus a folder window, toggle once and check again."
    if why in (_FINDER_HIDDEN, _FINDER_EVEN, _FINDER_UNKNOWN):
        return "Inspect the Home folder in Finder for dotfiles. Do not repeat the toggle without checking its state."
    if why in (_DIRTY, _READBACK, _SAVE_UNKNOWN):
        return f"Save is not confirmed: {why}. Check the active file, the requested edit and any save dialog."
    if why in (_NAV_UNREAD, _NAV_SAME, _NAV_WRONG):
        return f"Navigation is not confirmed: {why}. Open the target itself and check the active address or title."
    if why.startswith("the window lists search results"):
        return PANE_FEEDBACK.format(why=why)
    if why.startswith(("no reminder has a date", "the reminder shows another day", "the reminder shows another time")):
        return REMINDER_FEEDBACK.format(why=why)
    if why.startswith("no reminder for ") and why.endswith(" in its title"):
        return REMINDER_TITLE_FEEDBACK.format(why=why)
    if why == EVENT_UNSAVED:
        return EVENT_FEEDBACK
    if why == QUICK_EVENT_UNSENT:
        return QUICK_EVENT_FEEDBACK
    if why.startswith(PAGE_LEFT):
        return PAGE_FEEDBACK.format(start=why[len(PAGE_LEFT) :].strip(" ()"))
    if why == EVENT_CLOSED_UNSAVED:
        return EVENT_CLOSED_FEEDBACK.format(why=why)
    if why.startswith("the event's title still holds"):
        return EVENT_TITLE_FEEDBACK.format(why=why)
    return FEEDBACK.format(why=why)
