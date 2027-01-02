"""Task lists: several tasks in one request, run one after another.

The user writes a numbered or bulleted list, in the app's input, over MCP
(`freefall_run_task`) or with `--text` once per task on the CLI:

    1. open Notes and make a note "milk"
    2. open Safari at example.com
    keep going if one fails

Freefall runs the tasks in order, one at a time. Each one is a task of its
own: its own planner run, its own done check, and every confirmation rule
exactly as for a single task (a fresh brain per task, so nothing one task
was allowed counts for the next). What an earlier task sent does count: a
later send asks first, as a second send in one task does (public #95). A
stop (Esc twice), or a task stopped because the user declined a
confirmation, stops the task running and every task after it, even with
keep going. A task that fails or is refused as it starts is reported, and
the next one starts only when the list says so ("keep going if one fails");
otherwise the list stops there and the rest wait for the user. A task that
ends on a question for the user also stops the list, unless the user typed
a request while the list ran: that request is the answer, and runs next.

Splitting is deliberately strict: two or more list lines, and nothing else
but the keep-going line and an optional heading that only says it is a list
of separate tasks ("Do these:", "Tasks:", "To-dos:"). Any other heading
("Steps:", "In order:", "Make a note with:", "In Mail:") means the list is
the steps, the content or the context of one task, so the text is one task,
planned whole, as before. The keep-going line is a whole line that says only
that ("keep going if one fails"), never a request that mentions errors.

A pasted Markdown checklist is a list too (public #3324): "- [ ] read
new" is the task "read new", and an item already checked ("- [x] ...") is
done, so it is not run again. It still counts as a list line, so a
checklist with one open item runs that item alone, and one with every item
checked runs nothing (the caller says so), even if it has only one line.

A list line indented under an item belongs to that item (public #3528):
"1. make a note with:" and its indented "- milk", "- eggs" (or its own
"1. Open Settings", "2. Select Wi-Fi") are one task, the note with its
lines, and the next outer item ("2. Open Calendar") is a task of its own.
An indented box ("  - [ ] milk") is still an item of its own, so an open
item under a checked parent runs. Indented prose is not a list line: the
text stays one task, as before.

Indentation alone does not make a line content. Clients trim a request, so
a pasted list whose every line was indented arrives with only its first line
at the margin. A deeper line is still the next task when its number is the
one after the item's ("1. Open Notes", "  2. Open Mail"), unless the item
has numbered lines of its own at that depth. macOS writes a bulleted list as
TAB, bullet, TAB, so after a first line that starts "•", TAB, a line with
that TAB still in front is the next task too. Other bullets under a bullet
can be either, and stay with the item.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

MAX_ITEMS = 20
ITEM = re.compile(r"^\s*(?:(?P<number>\d{1,2})[.)]|[-*•])\s+(?P<text>\S.*?)\s*$")
# A Markdown task-list box at the start of an item: "[ ]" open, "[x]" done.
BOX = re.compile(r"^\[(?P<mark>[ xX])\]\s+(?P<text>\S.*)$")
# Said when every item of a checklist is already checked (public #3324).
ALL_CHECKED = "nothing to do: every task in the list is already checked off"


class AllChecked(ValueError):
    """A checklist with every item checked: no task to start. The brain
    answers it with error `nothing_to_do`, so a client ends the request at
    once instead of waiting for a task that never starts (public #3591)."""

    def __init__(self, message: str = ALL_CHECKED):
        super().__init__(message)


# A heading that only says "here are separate tasks": nothing in it a task
# would need. "Steps:" or "In order:" introduce one procedure: not a list.
HEADING = re.compile(
    r"^\s*(?:please[,\s]+)?(?:(?:do|run)\s+(?:these|the following)(?:\s+(?:tasks|things))?"
    r"|(?:my\s+)?(?:tasks|to-?dos|todo list|to do list))"
    r"(?:\s+(?:in order|one (?:after|by) (?:another|one)|for me))?\s*:\s*$",
    re.I,
)
# A compact number such as 1、 or （２） is also common in the contents
# of a note. Only accept it under a heading that names a list of tasks.
CJK_HEADING = re.compile(r"(?:任务清单|任务列表|任務清單|任務列表|タスク一覧|タスクリスト)\s*[:：]")
CJK_NUMBER = r"(?:[0-9０-９]{1,2}|[一二三四五六七八九十]{1,2})"
CJK_ITEM = re.compile(rf"(?:（(?P<wrapped>{CJK_NUMBER})）|(?P<plain>{CJK_NUMBER})[、．.）)])\s*(?P<text>\S.*)")
CJK_PAIRS = (("“", "”"), ("‘", "’"), ("「", "」"), ("『", "』"), ("《", "》"), ("〈", "〉"), ("(", ")"), ("（", "）"))
HAN_NUMBERS = {
    label: i
    for i, label in enumerate(
        "一 二 三 四 五 六 七 八 九 十 十一 十二 十三 十四 十五 十六 十七 十八 十九 二十".split(), 1
    )
}
# Common links between lines are reasons to keep the original context.
CJK_DEPENDENCY = re.compile(
    r"^(?:如果|若|假如|仅当|僅當|只有|除非|否则|否則|然后|然後|才|もし|ただし)"
    r"|[后後]\s*(?:[,，、;；]|$|再|才|请|請|方可|发[送给]|發[送給]|下单|下單|に)"
    r"|[时時]\s*(?:才|のみ|だけ|[,，、])|的[话話](?:[,，、]|就|才|$)|方可|前(?:请勿|請勿|不要|不得|不能)"
    r"|場合|たら|なら|れば|てから|までは"
    r"|\b(?:if|unless|when|then|otherwise)\b",
    re.I,
)
# A numbered line can introduce the next lines as content, even without
# a colon. Keep the whole request when an instruction needs that context.
CJK_COUNT = r"[0-9０-９一二三四五六七八九十两兩]{1,2}\s*"
CJK_REFERENCE = re.compile(
    r"下列|如下|下記|上記|原样|原樣|上一[行条條项項]|前の行"
    # Require a count for 点/點 (points) so a price limit followed by 点赞 (likes)
    # still splits, and exclude clock times such as 下面2点半 or 后面3点钟.
    rf"|(?:下面|[后後]面|以下)的?\s*{CJK_COUNT}[点點](?![钟鐘半整0-9０-９])"
    rf"|(?:下面|[后後]面|以下|次の|下の)(?:的|の)?\s*(?:{CJK_COUNT})?"
    r"(?:[行句条條项項段文]|内容|內容|テキスト|リスト|$)"
)

# The whole line is the switch, and only the switch: "keep going if one
# fails", "continue even if a task fails", "don't stop on errors". A request
# such as "continue fixing the errors" is a task.
KEEP_GOING = re.compile(
    r"^\s*(?:please[,\s]+)?(?:keep going|continue|carry on|go on|(?:do not|don'?t|never) stop)"
    r"(?:\s+even)?\s+(?:if|when|on|after)"
    r"(?:\s+(?:one|a task|any task|one of them|any of them|a step|any|anything|something|it))?"
    r"\s+(?:fails?|failed|errors?|failures?|goes wrong|is refused|gets refused|refusals?)[\s.!]*$",
    re.I,
)

# How a task of a list ended, from its run's status.
OK = "done"
SKIPPED = "skipped"  # the user dismissed or finished it from the list before it started
ASKED = "asked"
STOPPED = "stopped"
FAILED = "failed"


@dataclass
class TaskList:
    items: list[str]
    keep_going: bool = False  # the list itself says to go on after a failed or refused task
    checked: list[str] = field(default_factory=list)  # checklist items already done: not run


def _cjk_list(lines: list[str], *, japanese: bool) -> TaskList | None:
    """Chinese or Japanese tasks, numbered from one or marked with bullet checkboxes."""
    items = []
    checked = []
    bullets = bool(lines) and lines[0].lstrip().startswith(("-", "*", "•"))
    for expected, line in enumerate(lines, 1):
        match = (ITEM if bullets else CJK_ITEM).fullmatch(line.strip())
        if not match:
            return None
        box = BOX.match(match["text"])
        if bullets:
            if match["number"] or not box:
                return None
        else:
            number = match["wrapped"] or match["plain"]
            # int accepts full-width digits without changing the task text.
            if (int(number) if number.isdecimal() else HAN_NUMBERS.get(number)) != expected:
                return None
        text = box["text"] if box else match["text"]
        # A version number (1.2) or a quoted fragment is not an instruction.
        if not text[0].isalpha() or text.endswith((":", "：", ",", "，", "、")):
            return None
        # Chinese 再 can join two steps. It also begins ordinary Japanese
        # words such as 再生リスト (playlist) and 再起動 (restart).
        if text.startswith("再") and not (japanese and re.search(r"[ぁ-ゖァ-ヺ]", text)):
            return None
        if CJK_DEPENDENCY.search(text) or CJK_REFERENCE.search(text):
            return None
        # A quoted passage spanning several numbered lines stays together.
        if text.count('"') % 2 or text.count("`") % 2 or any(text.count(a) != text.count(b) for a, b in CJK_PAIRS):
            return None
        (checked if box and box["mark"] != " " else items).append(text)
    if checked:
        if len(items) > MAX_ITEMS:
            raise ValueError(f"a task list has at most {MAX_ITEMS} tasks")
    elif not 2 <= len(items) <= MAX_ITEMS:
        return None
    return TaskList(items, checked=checked)


def split(text: str) -> TaskList | None:
    """The tasks of a list request, or None when `text` is one task. Its
    `items` can be empty: a checklist with every item checked. Refuse an
    oversized list containing checked items rather than scheduling them."""
    items: list[str] = []
    checked: list[str] = []
    keep_going = False
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    if lines and CJK_HEADING.fullmatch(lines[0].strip()):
        return _cjk_list(lines[1:], japanese=lines[0].lstrip().startswith("タスク"))
    owner: list[str] | None = None  # the list the last task-starting item went to
    owner_indent = 0
    owner_number: int | None = None
    steps_indent: int | None = None  # the least indent of the numbered lines inside that item
    trimmed_bullets = bool(lines) and lines[0].startswith("•\t")  # a macOS list without its first TAB
    for i, line in enumerate(lines):
        if m := ITEM.match(line):
            indent = len(line) - len(line.lstrip())
            number = int(m["number"]) if m["number"] else None
            box = BOX.match(m["text"])
            follows = (
                number is not None
                and owner_number is not None
                and number == owner_number + 1
                and (steps_indent is None or indent < steps_indent)
            ) or (trimmed_bullets and line.startswith("\t•\t"))
            if owner is not None and indent > owner_indent and not box and not follows:
                # A list line indented under an item is that item's content
                # (public #3528): the bullets of its note, the steps it writes
                # down. A box is a task of its own, so an open one under a
                # checked parent still runs.
                owner[-1] += "\n" + line.rstrip()
                if number is not None:
                    steps_indent = indent if steps_indent is None else min(steps_indent, indent)
                continue
            if box:
                owner = items if box["mark"] == " " else checked
                owner.append(box["text"])
            else:
                owner = items
                owner.append(m["text"])
            owner_indent, owner_number, steps_indent = indent, number, None
        elif KEEP_GOING.match(line):
            keep_going = True
        elif i == 0 and HEADING.match(line):
            continue
        else:
            return None
    # None hands the entire request to the planner. Never put a checked
    # item back into that text. First let any surrounding prose rule out a list.
    if checked:
        if len(items) > MAX_ITEMS:
            raise ValueError(f"a task list has at most {MAX_ITEMS} tasks")
    elif not 2 <= len(items) <= MAX_ITEMS:
        return None
    return TaskList(items, keep_going, checked)


def from_texts(texts: list[str]) -> TaskList:
    """The CLI's `--text`, once per task. Any text may itself be a list
    (split above), also next to other texts (public #3480): its tasks, its
    checked items and its keep-going line count as if typed as `--text`s.
    A `--text "keep going if one fails"` is the list's own say, not a task.
    At least one item when any text is given, unless every text that is not
    the keep-going line is a checklist with every item checked."""
    texts = [t for t in texts if t and t.strip()]
    if len(texts) == 1:
        return split(texts[0]) or TaskList([texts[0].strip()])
    items: list[str] = []
    checked: list[str] = []
    keep = False
    for t in texts:
        if KEEP_GOING.match(t):
            keep = True
        elif (sub := split(t)) is not None:
            items.extend(sub.items)
            checked.extend(sub.checked)
            keep = keep or sub.keep_going
        else:
            items.append(t.strip())
    return TaskList(items, keep_going=keep and len(items) > 1, checked=checked)


def outcome(status: str) -> str:
    """OK, SKIPPED, ASKED, STOPPED or FAILED for a run status (brain RunResult.status)."""
    if status == "done":
        return OK
    if status == "skipped":
        return SKIPPED
    if status == "asked":
        return ASKED
    if status == "stopped":
        return STOPPED
    return FAILED  # error, unverified, timeout, max_turns, refused ...


@dataclass
class ListResult:
    ran: list[tuple[str, str]] = field(default_factory=list)  # (task, outcome) in order
    not_run: list[str] = field(default_factory=list)  # tasks that never started
    why: str = ""  # why the list ended early ("" = every task ran)

    @property
    def ok(self) -> bool:
        return not self.not_run and all(o in (OK, SKIPPED) for _, o in self.ran)


async def run_list(
    tasks: TaskList,
    run_one: Callable[[int, str], Awaitable[str]],
    stopped: Callable[[], bool],
    answers: Callable[[int], bool] = lambda i: False,
) -> ListResult:
    """Run each task with `run_one(index, text)` (it returns the run status),
    in order. Ends early on a stop, a question for the user (unless
    `answers(i)`: task i is a request the user typed while the list ran, so
    it is the answer), or a failure the list does not allow past."""
    out = ListResult()
    for i, text in enumerate(tasks.items):
        if stopped():
            out.not_run = tasks.items[i:]
            out.why = "stopped"
            break
        result = outcome(await run_one(i, text))
        out.ran.append((text, result))
        rest = tasks.items[i + 1 :]
        if not rest:
            break
        if result == STOPPED or stopped():
            out.not_run, out.why = rest, "stopped"
            break
        if result == ASKED and not answers(i + 1):
            out.not_run, out.why = rest, f"task {i + 1} asked you a question"
            break
        if result == FAILED and not tasks.keep_going:
            out.not_run, out.why = rest, f"task {i + 1} did not finish"
            break
    return out


def report(result: ListResult, total: int) -> str:
    """One plain line for the end of a list."""
    done = sum(o == OK for _, o in result.ran)
    head = f"task list: {done} of {total} done"
    if dismissed := [t for t, o in result.ran if o == SKIPPED]:
        head += f"; dismissed: {'; '.join(dismissed)}"
    if not result.not_run:
        failed = [t for t, o in result.ran if o not in (OK, SKIPPED)]
        return head + (f"; not finished: {'; '.join(failed)}" if failed else "")
    rest = "; ".join(result.not_run)
    if result.why == "stopped":
        return f"{head}; stopped, not started: {rest}"
    hint = "" if result.why.endswith("question") else ' (add "keep going if one fails" to the list to go on)'
    return f"{head}; {result.why}, so these did not start: {rest}. Run them again when ready{hint}"
