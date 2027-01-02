"""Per-run bridge from the streaming planner to an acknowledging client."""

import asyncio
import base64
import json
import math
import os
import re
import time
import uuid
from urllib.parse import urlsplit
from contextlib import suppress
from io import BytesIO

from PIL import Image
from .. import activity, draw
from ..act.quartz import DryRunBackend
from ..act.events import sync_held
from ..act.executor import Executor, ExecResult, take_copied_text
from ..brain import done_proof, done_state, loop as loop_mod
from ..brain.loop import (
    NO_ACKNOWLEDGEMENT,
    QUESTION_TASK,
    STOPPED_BEFORE_SEND,
    TASK_COMMIT_ASK,
    Brain,
    global_shortcut,
    stepped_focus,
)
from ..brain.done_proof import _NAME_TASK as NAME_TASK
from ..brain.say_turn import SAID_CONFIRM
from ..brain.prompt import BACKGROUND_HINT
from ..clock import ActionTiming
from ..commands import (
    COORD_VERBS,
    ELEMENT_REF_VERBS,
    GUIDE_VERBS,
    MAX_ACT_LINES,
    MUTATING,
    Command,
    describe_command,
    parse_line,
    quote,
)
from ..config import split_spec
from ..open_links import SCHEME, planner_link
from ..elements import _clean_text
from ..redact import redact
from ..typed_text import scrub as scrub_typed
from ..platforms import resolve_platform
from ..act.keys import normalize_key
from ..safety.gate import (
    FLOOR_UNASKED_NOTE,
    MODIFIER_KEYS,
    TEXT_VERBS,
    SafetyGate,
    _unside,
    floor_unasked,
    secure_field,
)
from ..tasks.routines import Recording


def target(cmd, frame):
    if cmd.verb in ELEMENT_REF_VERBS:
        el = cmd.args["element"]
        return dict(x=el["x"] + el["w"] // 2, y=el["y"] + el["h"] // 2, display=frame.meta.get("display", 0))
    if cmd.verb not in COORD_VERBS:
        return None
    a = cmd.args
    return dict(
        x=a.get("x", a.get("x1")),
        y=a.get("y", a.get("y1")),
        display=frame.meta.get("display", 0),
    )


CLIPBOARD_NOTICE = "I copied a picture to your clipboard. It replaced what you had copied before."

# Windows Drive types one character per SendInput call with a 15 ms pause
# (keys.rs TYPE_GAP_MS, public #939, #1129): 1,000 characters take about 15 s,
# inside the 30 s the brain waits for a command. A longer line is refused here
# before it gets a command id, and the model is told to split it.
WINDOWS_DRIVE_TYPE_CHARS = 1_000


def type_too_long(cmd: Command, mode: str, platform: str | None) -> str | None:
    """The refusal for a Windows Drive `type` line over
    WINDOWS_DRIVE_TYPE_CHARS characters, else None."""
    if cmd.verb != "type" or mode != "drive" or resolve_platform(platform) != "windows":
        return None
    n = len(cmd.args.get("text", ""))
    if n <= WINDOWS_DRIVE_TYPE_CHARS:
        return None
    return (
        f"type of {n} characters refused: Windows Drive types at most {WINDOWS_DRIVE_TYPE_CHARS} "
        f"characters in one type line. Nothing was typed. Split the text into type lines of at most "
        f"{WINDOWS_DRIVE_TYPE_CHARS} characters each."
    )


def crop_png(frame, a):
    """`copy X Y W H`: that region of `frame` as a base64 PNG with its size,
    clipped to the frame, or None when nothing of it is inside."""
    try:
        img = Image.open(BytesIO(frame.jpeg))
        box = (max(0, a["x"]), max(0, a["y"]), min(img.width, a["x"] + a["w"]), min(img.height, a["y"] + a["h"]))
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            return None
        crop = img.crop(box).convert("RGB")
        buf = BytesIO()
        crop.save(buf, "PNG")
    except Exception:
        return None
    return dict(png=base64.b64encode(buf.getvalue()).decode("ascii"), width=crop.width, height=crop.height)


# Coordinate lines that post no input and read the turn's own frame (the
# brain crops inspect's zoom from it before the client runs the line): a
# screen that changed since cannot make them act on the wrong thing.
READS_ITS_FRAME = frozenset({"inspect"})


def stale(cmd, frame, latest, now):
    if cmd.verb in ELEMENT_REF_VERBS:
        return False  # the client re-reads the element itself before acting
    if cmd.verb in READS_ITS_FRAME:
        return False  # posts no input; its zoom comes from the turn's own frame (public #938)
    point = target(cmd, frame)
    if not point or latest is frame:
        return False
    # Clients map coordinates using the original frame. Even an identical
    # JPEG can now cover a different part of the desktop after a window moves.
    if (frame.width, frame.height) != (latest.width, latest.height):
        return True
    if any(frame.meta.get(k) != latest.meta.get(k) for k in ("display", "scale", "region")):
        return True
    if now - frame.t <= 1.5 or frame.jpeg == latest.jpeg:
        return False
    x, y = point["x"], point["y"]
    u, v = cmd.args.get("x2", x), cmd.args.get("y2", y)
    box = (min(x, u) - 8, min(y, v) - 8, max(x, u) + 9, max(y, v) + 9)

    def pixels(f):
        with Image.open(BytesIO(f.jpeg)) as im:
            return im.crop(box).tobytes()

    return pixels(frame) != pixels(latest)


def _reported_name(name: str) -> str:
    """A client's held-key name as the gate names it: mouse_left -> mouse,
    ctrl -> control, alt -> option, win -> cmd, rightctrl -> control. A name
    normalize_key does not know stays as sent, lowercased."""
    k = name.strip().lower()
    if k.startswith("mouse"):
        return "mouse"
    return _unside(normalize_key(k) or k)


class WireGate(SafetyGate):
    def __init__(self, session, decider):
        self.s = session
        cfg = session.cfg
        live = session.mode != "dry-run"
        super().__init__(
            decider,
            live=live,
            confirm=self.ask,
            threshold=cfg.risk_threshold,
            timeout_s=cfg.risk_timeout_s,
            # risk_check = "off" only applies to dry runs. In background and
            # drive mode, sends, deletes, purchases, payments and credentials
            # are always risk-checked, whatever the config file says; they ask
            # first unless the user turned confirmations off in the app.
            mode=cfg.risk_check if not live else "mutating",
            confirmations=getattr(session, "confirmations", True),
            platform=getattr(session, "platform", None),
            fast_path=cfg.risk_fast_path,
            profile=getattr(cfg, "gate_profile", "main"),
        )

        self.held = session.held
        self.line = session.typed_line

    async def _decider_failed(self, cls: str) -> None:
        # The offline check scores the line, as before; the user hears once
        # per session that the online check is unavailable (decide/failure.py).
        await super()._decider_failed(cls)
        told = getattr(self.s, "decider_unavailable", None)
        if told is not None:
            try:
                await told(cls)
            except Exception:  # noqa: BLE001 - a closed socket: the verdict must not change
                pass

    async def _decider_refused(self, cls: str) -> None:
        # The gate asks, as before; the user reads once per session why.
        await super()._decider_refused(cls)
        told = getattr(self.s, "decider_refused", None)
        if told is not None:
            try:
                await told(cls)
            except Exception:  # noqa: BLE001 - a closed socket: the verdict must not change
                pass

    def target_app(self):
        """The session's target app: element tables come from it only."""
        target = getattr(self.s, "target_app", None)
        return target if isinstance(target, str) else None

    def reported_held(self) -> set[str]:
        """Keys the client says are down (client.state `held`), named as the
        gate names them (mouse_left is the mouse). The Windows and Linux
        clients send ctrl, alt and win, the gate's rules say control, option
        and cmd, so each name goes through normalize_key and loses its side
        (rightctrl is control). A report the gate cannot read counts as every
        modifier held."""
        if "held" not in self.s.state:
            return set()
        names = self.s.state["held"]
        if not isinstance(names, list) or not all(isinstance(k, str) for k in names):
            return set(MODIFIER_KEYS)
        return {_reported_name(k) for k in names}

    # The gate's own held set holds only keys it approved; the client
    # reports what is really down. After a desync (a reconnect with cmd
    # still down, the set cleared on Paused or Listening) either can miss a
    # key, so a key either one holds counts: `press delete` under a reported
    # cmd asks like `press cmd+delete`.
    def held_keys(self, held=()):
        return super().held_keys(set(held) | self.reported_held())

    def mouse_held(self, held=()):
        return super().mouse_held(set(held) | self.reported_held())

    asked_cmd = None  # the last command the user was asked about

    async def ask(self, cmd, verdict):
        s = self.s
        self.asked_cmd = s.cmd_id
        key = uuid.uuid4().hex
        await s.label("Waiting for you")
        # A floor on the target names what the line lands on: `press space
        # (button "Delete selected")`, `press #2 (button "OK" in dialog ...)`.
        target = (
            verdict.reason.removeprefix("target is ")
            if verdict.reason.startswith("target is ")
            else (verdict.reason if verdict.reason.startswith("the focused element") else "")
        )
        what = f"{cmd.raw} ({target})" if target else describe_command(cmd)
        said = verdict.reason.startswith(SAID_CONFIRM)
        if said:
            # The model asked to confirm in its own words (Brain._ask_said_confirm):
            # its question is the card's line.
            what = verdict.reason.removeprefix(SAID_CONFIRM)
        if verdict.reason.startswith(TASK_COMMIT_ASK):
            # The task-level confirmation (Brain._blind_commit_verdict): the
            # user answers about the send or submit itself, not this click.
            what = verdict.reason
        # Credentials, a signature, a payment or a second send: say which, it
        # asks even with confirmations off.
        if verdict.force and verdict.reason != target and not said:
            what += f" ({verdict.reason})"
        live = getattr(s, "live", None)
        if live is not None and hasattr(live, "enter_safety_pause"):
            await live.enter_safety_pause(reason="confirm")
        approved = None
        try:
            approved = await s.request(
                key,
                "confirm.request",
                60,
                confirm_id=key,
                cmd_id=s.cmd_id,
                summary=what + (" (held: " + ", ".join(sorted(self.held)) + ")" if self.held else ""),
                countdown_s=60,
            )
        finally:
            if live is not None and hasattr(live, "exit_safety_pause"):
                await live.exit_safety_pause(approved=approved is True)
        await s.label("Working")
        return approved is True

    async def finalize(self, cmd, v):
        v = self.in_order_verdict(cmd, v)
        s = self.s
        await s.emit(
            "computer.safety.finished",
            cmd_id=s.cmd_id,
            outcome="block" if v.action == "deny" else v.action,
            risk=v.risk,
            reason=v.reason,
        )
        return await super().finalize(cmd, v)


class DryRunOnly(ValueError):
    """A scripted (fake:) planner asked to act outside dry-run."""

    MESSAGE = (
        "The Demo model is scripted and runs in dry-run only. "
        "Switch to Dry-run, or pick a real model for Background or Drive."
    )

    def __init__(self, message: str = MESSAGE):
        super().__init__(message)


# How the apps name each keyed vendor (Settings > Models).
VENDOR_NAMES = {
    "openrouter": "OpenRouter",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "gemini": "Gemini",
    "deepseek": "DeepSeek",
    "vercel": "Vercel AI Gateway",
    "typesafe": "Typesafe",
}


class MissingKey(ValueError):
    """The chosen model needs an API key that is not set (code `missing_key`).

    The message leads with "No key for <provider>." so it survives the Mac
    overlay's 40 characters."""

    def __init__(self, vendor: str, env: str, platform: str | None = None):
        """`platform`: the client's, from session.create (the Mac app sends macos; older apps sent none)."""
        self.vendor, self.env = vendor, env
        name = VENDOR_NAMES.get(vendor, vendor)
        if os.environ.get("FREEFALL_APP_KEYS") is not None:
            # Freefall.app started this brain (cli.APP_KEYS_ENV) and strips
            # inherited keys from it: a variable would never reach it.
            if vendor == "anthropic":
                super().__init__(
                    f"No key for {name}. Settings > Models. A Claude subscription does not include API access."
                )
            else:
                super().__init__(f"No key for {name}. Paste it in Settings > Models.")
        elif platform == "windows":
            # The Windows client has no settings screen. The brain keeps the
            # user's environment, and setx keeps the key for every later start.
            super().__init__(f"No key for {name}. Run setx {env} <your key> in a terminal, then start Freefall again.")
        elif platform == "linux":
            super().__init__(f"No key for {name}. Run export {env}=<your key>, then start Freefall from that terminal.")
        else:
            super().__init__(f"No key for {name}. Add it in Settings > Models, or export {env}=<your key>.")


SCRIPTED_VENDORS = {"fake"}


def scripted(spec: str | None) -> bool:
    """True for providers that replay a fixed script instead of looking at the screen."""
    return (spec or "").partition(":")[0].strip().lower() in SCRIPTED_VENDORS


def demo_planner(spec) -> bool:
    """The scripted Demo model (`fake:demo`, the first run's dry run)."""
    vendor, model = split_spec(str(spec or ""))
    return vendor == "fake" and model.lower() == "demo"


def must_say(text: str) -> bool:
    """A say line the user sees even in a turn that acts: it puts a question
    to them (a choice, a yes). Any language: the question mark is the sign."""
    return any(q in text for q in ("?", "¿", "？"))


def question_task(task: str) -> bool:
    """The user asked something rather than gave a task: English question
    words (the brain's QUESTION_TASK), or a request in any language that
    ends in a question mark. Its answer is shown as it comes."""
    t = (task or "").strip()
    return bool(QUESTION_TASK.search(t)) or t.endswith(("?", "？"))


# How a quiet run's held say lines end (SessionBrain._show_needed): an ask
# shows its lines; a blocker its last one; a done only when no action ran.
QUIET_BLOCKED = frozenset({"stuck", "max_turns", "timeout", "error"})


class WireSink(Executor):
    def __init__(self, session, scripted=False, *, provider=None):
        super().__init__(DryRunBackend(), session.clock)
        self.s = session
        # Set when a scripted planner drives this sink: its lines leave dry-run
        # only where `Session.scripted_ok` allows that planner. `provider` is
        # the task's own pick, which can differ from the session's (public #3124).
        self.scripted = scripted
        self.provider = provider
        self.clipboard_said = False
        # The brain's stop check (SessionBrain sets it): asked again after the
        # last await before a line is posted.
        self.stopping = lambda: False
        self.releasing = lambda: False
        # (task_id, request_id) while a Drive ask's yes holds for the running
        # task (SessionBrain.ask_drive): its lines go out as Drive lines.
        self.drive_task = None
        # Drive: True when a key line would go to an app other than the one
        # its task types into (SessionBrain.keys_elsewhere); an open's result.
        self.keys_elsewhere = None
        self.before_send = None
        self.opened = lambda result: None
        # An `open "App"` the brain skipped because the table shows App in
        # front (Brain._already_in_front): keys go to App from now on
        # (SessionBrain._key_app_kept).
        self.kept_front = lambda app: None
        # Words of a streaming say line are on the client's card, and its
        # complete `say` has not been sent yet (SayStream).
        self.say_open = False
        self._sending: set[asyncio.Task] = set()
        # Write only when it must: while a planned task runs
        # quiet (SessionBrain.run), its say lines wait here instead of
        # reaching the overlay, and the brain shows the ones the user needs
        # when the run ends (an ask, an answer, a blocker). The planner and
        # its prompt are unchanged; only what the user sees is.
        self.quiet = False
        self.held_says: list[str] = []

    async def partial(self, text: str) -> None:
        """SayStream: the words of a say line the model is still writing."""
        if self.quiet:
            return  # held lines show whole or not at all
        self.say_open = True
        with suppress(Exception):  # never fails the turn: the line still comes whole
            await self.s.emit("say.partial", text=text)

    def withdraw(self) -> None:
        """SayStream: the streamed words' line will not run; the client takes them back.
        Sync, so a stopped or cancelled turn can call it on its way out."""
        if self.say_open:
            self.say_open = False
            task = asyncio.ensure_future(self._withdrawn())
            self._sending.add(task)
            task.add_done_callback(self._sending.discard)

    async def _withdrawn(self) -> None:
        with suppress(Exception):  # a closed connection has no card left to clear
            await self.s.emit("say.partial", text="", withdrawn=True)

    def item_mode(self) -> str:
        """The mode a line goes out in: Drive while a Drive ask's yes holds
        for the running task, else the session's."""
        return "drive" if self.drive_task is not None else self.s.mode

    async def execute(self, cmd, frame):
        s = self.s
        if self.scripted and not s.scripted_ok(self.item_mode(), self.provider):
            return ExecResult(cmd, error="dry_run_only")
        if s.mode == "guide" and cmd.verb not in GUIDE_VERBS:
            # The brain refuses these first; this holds even if a caller skips it.
            return ExecResult(cmd, error="guide_mode: Guide never acts")
        if cmd.verb == "say":
            self.say_open = False  # the complete line replaces the streamed words
            if self.quiet and not must_say(cmd.args["text"]):
                self.held_says.append(cmd.args["text"])
            else:
                await s.emit("say", text=cmd.args["text"])
        if s.local:
            s.sent_cmd_id = s.cmd_id  # runs here, in the brain: not withdrawn
            res = await super().execute(cmd, frame)
            if cmd.verb == "scroll" and res.error is None:
                s.last_scroll = (s.clock.now(), cmd.args["dx"], cmd.args["dy"])
            return res
        latest = s.ring.newest()
        if cmd.verb in COORD_VERBS and latest is not frame:
            # Do not compare a partial mapping with a complete one. Older
            # clients may send only JPEGs, with no metadata for either frame.
            if frame.meta.get("meta_received") != latest.meta.get("meta_received"):
                if not await s.wait_for_frame_meta(frame, latest) or s.ring.newest() is not latest:
                    return ExecResult(cmd, error="stale_target")
        mode = self.item_mode()
        try:
            s.validate_mode(mode)  # Drive asks for the app's consent (drive_consent) here too
        except ValueError:
            if self.drive_task is None:
                raise
            # Drive was turned off (or went away) during a task on a Drive
            # ask's yes: nothing is sent, and the task ends (mode_unavailable).
            return ExecResult(cmd, error="mode_unavailable: Drive is no longer allowed")
        if stale(cmd, frame, latest, s.clock.now()):
            return ExecResult(cmd, error="stale_target")
        if self.keys_elsewhere is not None and await self.keys_elsewhere(cmd):
            # Drive: another app is in front of the one this task types into
            # (it took focus, or the app opened is still launching). Never
            # posted: the keys would land in that app.
            return ExecResult(cmd, error="stale_target")
        if cmd.verb == "inspect":
            await s.emit("ink.draw", shape="rect", params=cmd.args, color="#4285ff", ttl_ms=1200)
        item = dict(
            cmd_id=s.cmd_id,
            line=cmd.raw,  # a bare domain is its link already (as_sent)
            seq=frame.seq,
            frame_seq=frame.seq,
            mode=mode,
        )
        if self.drive_task is not None:
            item["task_id"] = self.drive_task[0]  # the app runs a Drive line only for the task it allowed
        if point := target(cmd, frame):
            item["target"] = point
        if cmd.verb == "open" and s.mode == "background" and getattr(s, "activate_open", False):
            # The final step of a task that is only opening an app
            # (Session.run_instant): bring it forward once (docs/PROTOCOL.md).
            item["activate"] = True
        if cmd.verb == "copy":
            # The picture is cut from the frame the model looked at, so it is
            # exactly what it asked for and nothing the client did not send.
            image = crop_png(frame, cmd.args)
            if image is None:
                return ExecResult(cmd, error="bad_command: nothing to copy in that region")
            item["image"] = image
        if cmd.verb in ELEMENT_REF_VERBS:
            if cmd.args.get("table") is None:
                return ExecResult(cmd, error="no element table")
            # The client resolves #N in this table and re-reads the element.
            item["element"] = dict(table=cmd.args["table"], n=cmd.args["el"])
            if cmd.args.get("ax_only"):
                # The line took the gate's fast path: no click or keys at the
                # element's centre if AX focus fails (ax_focus_failed).
                item["ax_only"] = True
        if cmd.verb == "menu" and cmd.args.get("local_menu"):
            item["local_menu"] = True
        if cmd.args.get("confirmed"):
            # The user said yes to this line: the client types into a
            # password field only then.
            item["confirmed"] = True
        if cmd.verb == "el_press" and cmd.args.get("toggle"):
            # The task asks to complete or uncomplete a to-do: a press on a
            # reminder's row may change its done state (docs/PROTOCOL.md).
            item["toggle"] = True
        if isinstance(cmd.args.get("expect_focus"), dict):
            # The gate judged this line on the focus read on demand: the
            # client reads the focused element again right before the key
            # and posts nothing (stale_target) if it is another one.
            item["expect_focus"] = dict(cmd.args["expect_focus"])
        decided = s.clock.now()
        await s.label("Working")
        if self.stopping():
            # A stop or interrupt landed while the label went out: post nothing.
            return ExecResult(cmd, error=STOPPED_BEFORE_SEND)
        if cmd.verb != "release" and not self.releasing() and s.frame_hold(frame) is not None:
            # A hold can arrive during the gate, confirmation or label. Even
            # after recovery this line still belongs to its pre-hold frame.
            return ExecResult(cmd, error=s.held_message())
        if self.before_send is not None and (why := self.before_send(cmd)):
            return ExecResult(cmd, error=why)
        s.sent_cmd_id = s.cmd_id
        reply = await s.request(s.cmd_id, "computer.commands", 30, cmds=[item])
        if reply is None:
            # Sent, and the app never answered: it may have run. The planner is
            # told that, not "it failed", so it checks the screen instead of
            # repeating a click that already happened.
            return ExecResult(cmd, error=NO_ACKNOWLEDGEMENT)
        if not isinstance(reply, dict) or reply.get("ok") is not True:
            error = reply.get("error") if isinstance(reply, dict) else None
            refused = ExecResult(cmd, error=error or "refused by the app")
            observed = reply.get("observed") if isinstance(reply, dict) else None
            if isinstance(observed, dict) and isinstance(observed.get("detail"), str):
                refused.refusal_detail = observed["detail"][:200]
            return refused
        if cmd.verb in MUTATING:
            acked = s.clock.now()
            s.acted.append((acked, cmd.verb, cmd.raw))
            s.action_times.append(
                dict(
                    line=cmd.raw,
                    frame_t=frame.t,
                    decided_t=decided,
                    posted_t=client_to_session(reply.get("at"), s.ring.newest()),
                    acked_t=acked,
                )
            )
        if cmd.verb == "copy" and s.mode != "dry-run" and not self.clipboard_said:
            # The picture replaced whatever the user had copied: say so, once per task.
            self.clipboard_said = True
            await s.emit("say", text=CLIPBOARD_NOTICE)
        if cmd.verb == "scroll":  # "again" / "a little more" repeat it (instant.py)
            s.last_scroll = (s.clock.now(), cmd.args["dx"], cmd.args["dy"])
        at = reply.get("at")
        client_t = (
            float(at) if isinstance(at, (int, float)) and not isinstance(at, bool) and math.isfinite(at) else None
        )
        observed = reply.get("observed")
        # The clipboard text after the agent's own copy chord: never left in `observed`.
        copied = take_copied_text(cmd.verb, observed)
        unconfirmed = isinstance(observed, dict) and observed.get("confirm") == "unconfirmed"
        result = ExecResult(cmd, posted_t=s.clock.now(), posted_client_t=client_t, unconfirmed=unconfirmed)
        result.copied_text = copied
        if isinstance(observed, dict):
            result.observed = observed
        if isinstance(observed, dict) and isinstance(observed.get("via"), str):
            result.via = observed["via"][:32]
        if cmd.verb in TEXT_VERBS and isinstance(observed, dict) and observed.get("verified") is False:
            # Typed, but the client could not read the text back (public #3454).
            why = observed.get("unverified")
            result.unverified = why if isinstance(why, str) and UNVERIFIED_CODE.fullmatch(why) else "unknown"
        if cmd.verb == "open" and isinstance(observed, dict) and observed.get("open") in OPEN_KINDS:
            result.opened_kind = observed["open"]
        if cmd.verb == "open":
            s.opened_kind = result.opened_kind  # the instant open's front check reads it
        switches = (  # only an open can move the target, and only on the client's say-so
            cmd.verb == "open"
            and s.mode == "background"
            and "target.switch" in getattr(s, "capabilities", ())
            and not s.private_capture
        )
        # A Background open the client brought forward (`activate`) names the
        # app too, so the front check matches a translated or bundle-id name.
        brought = s.mode == "background" and getattr(s, "activate_open", False)
        if cmd.verb == "open" and (mode == "drive" or switches or brought) and isinstance(observed, dict):
            display = observed.get("opened_app")
            if isinstance(display, str) and display.isprintable() and len(display) <= 256:
                result.opened_app = display
        if switches and result.opened_app and isinstance(observed, dict) and observed.get("retargeted") is True:
            # Background with a shared app on screen capture: the app opened
            # another app and moved its target there, instead of refusing it
            # as off_target_app. Never in Private mode (one shared app only).
            before, s.target_app = s.target_app, result.opened_app
            if s.telemetry and before != s.target_app:
                s.telemetry.event("retargeted", task_id=str(s.current), from_app=before, to_app=s.target_app)
        if cmd.verb == "open":
            self.opened(result)
        return result


# Client refusals the planner can work around. Nothing was posted for any of
# them, so another turn is safe. A safety denial, a failed post or anything
# unknown still stops the task, and so does every refusal in Drive mode, where
# the real pointer and keyboard are in play, but DRIVE_RECOVERABLE and
# DRIVE_RETRYABLE.
# What a client's `observed.open` may say an `open` opened (docs/PROTOCOL.md).
OPEN_KINDS = frozenset({"app", "folder", "url", "draft"})
# What a client's `observed.unverified` may be: a short code (docs/PROTOCOL.md), never text.
UNVERIFIED_CODE = re.compile(r"[a-z_]{1,32}")

# input_not_focused with keyboard focus on a slider or a stepper (STEPPED_FOCUS,
# brain/loop.py). Such a control takes keys, not typed text: Clock's timer
# duration is three sliders once focused, and every typed digit was refused
# there. Digit keys only in a native app: on a web player's progress bar, also
# a slider, a digit seeks the video.
STEPPED_FOCUS_HINT = (
    "That control is a slider or stepper: it takes key presses, not typed text. With it focused, press up or "
    "down to step it by one; in a native app, press one digit key to set a value under 10 (each digit replaces "
    "the value). Then read its value."
)
# Its own first words, in place of the text-field hint (the client's
# text-field advice is already cut from the error, brain/loop.py).
STEPPED_FOCUS_NOT_TYPED = "the text was not typed: keyboard focus is on a control that takes no typed text."

RECOVERY_HINTS = {
    "input_not_focused": "the text was not typed: no text field had keyboard focus, focus was in a different "
    "field than the one clicked, or the app does not say which field has focus. Click inside the text field itself "
    "(or use type #N with the field's id), then type again; if that cannot work, use say to ask the user to type it.",
    "no_target_app": 'no app is receiving input yet. Write open "App name" for the app you need, or click '
    "inside one of its windows first; system-wide shortcuts such as Spotlight do not work here.",
    "open_not_found": "no app or folder has that name on this computer. Use the exact app name, or do the job "
    "in an app that is already open.",
    "off_target_app": "this session is limited to one app, so another app or a folder cannot be opened. Do the "
    "task inside the shared app, or tell the user with say what you need them to share.",
    # Mac, Background mode: a click in a Chrome or Electron page that found
    # nothing with a press action; nothing was posted.
    "background_web_click": "the page did not take that click: in this browser a Background click works only on a "
    "link, button, field or other element with a press action. Click one of those, use press #N or keys such as "
    "Tab and Return, or ask the user with say to switch to Drive mode.",
    "element_disabled": "that element is disabled right now. Look at the screenshot for what must happen first.",
    # Mac: press #N on page text that sits inside a link, button or other
    # control; a click there would press that control. Nothing was clicked.
    "inside_control": "that text sits inside a control, so clicking it would press the control; nothing was "
    'clicked. Press the control itself (its #N in the list, or press "Name" with the control\'s own name) if '
    "the task needs it, or pick another element.",
    "off_target_element": "that element is not in the app you are working in. Use the elements listed this turn.",
    "read_only_field": "nothing was typed: that text area shows text but cannot be edited (a message's header, a "
    "label). In a Mail compose window the body is not in the element list: focus Subject, press tab, then type; never "
    "click a point. Elsewhere, type into an editable field from this turn's elements.",
    "not_selected": "the file is not selected: pressing its name selected nothing. Click the file's icon by its "
    "position instead, and check on the screenshot that it is highlighted before you copy, move or open it.",
    "system_prompt_in_front": "a macOS permission prompt is in front of the app, and nothing was pressed. Never "
    "answer it yourself: use say to tell the user what it asks and that they must answer it, then look again.",
    "background_focus": "focusing that element would bring its app to the front, which Background mode never "
    "does. Click it by its position, or type into it with type #N; for a password field, click it, then type "
    '(type "text", not type #N); if it really needs focus, say so with say and ask the user to switch to Drive '
    "mode.",
    # Mac, Background mode: an Open or Save window drawn by the panel service
    # is over the app; nothing was sent.
    "file_window_unreachable": "a file window (Open or Save) is open there and Background mode cannot click or "
    "type in it, so nothing was sent. Do the rest of the task without it if you can; otherwise ask the user with "
    "say to close or use that window, or to switch to Drive mode.",
    # Mac, Background mode with the whole screen shared: another app's window
    # is over the app at that point; nothing was clicked.
    "covered_by_window": "another app's window is over that place, so nothing was clicked. Use a listed element "
    "(press #N, type #N), which works behind other windows, or ask the user with say to move that window.",
    # Windows, Background mode: refused before anything was sent to the app.
    "element_no_press": "that control has no press action, so nothing was pressed. Click it by its position, use "
    "another listed element that leads to the same place, or say so with say.",
    "element_read_only": "that field cannot be written to, so nothing was typed. Look for another way to change it, "
    "or say so with say.",
    "background_drag": "the mouse button cannot be held down in Background mode on Windows, so nothing was drawn, "
    "selected or moved. Use the listed elements, menus or single keys instead, or say so with say.",
}
# The Windows client says these as bad_command, before it sends anything.
WINDOWS_REFUSALS = {
    "bad_command: element has no press action": "element_no_press",
    "bad_command: the field is read-only": "element_read_only",
    "bad_command: could not read the current field value": "element_read_only",
    "bad_command: no point for the click": "background_drag",
}
MAX_RECOVERIES = 2  # refusals in a row before the task stops
FOCUS_REPORT_LAG_S = 1.2  # a client.state this long after a focus move reflects it
# Finder's own text fields, by the name the Mac client gives in a line's
# observed.focus_name: the field that renames a file, and Go to Folder's path.
# Drive keys there that cannot do what the planner means are refused, with
# feedback (refuse only: a stale or missing name never lets a line run that
# would not run otherwise).
FINDER_BUNDLE = "com.apple.finder"
FINDER_FIELDS = {"ShrinkToFit Text Field": "rename", "PathTextField": "path"}
FINDER_CLIP_KEYS = (
    frozenset({"cmd", "c"}),
    frozenset({"cmd", "x"}),
    frozenset({"cmd", "v"}),
    frozenset({"cmd", "option", "v"}),
)
FILE_EXTENSION = re.compile(r"\.[A-Za-z0-9]{1,6}\s*$")
FINDER_RENAME_CLIP = (
    "{line} did not run: Finder is renaming a file (a click on the name of a selected file starts a rename), "
    "so it would copy or paste the name's text, not the file. Press escape, then select the file by "
    "pressing its icon or its #N."
)
FINDER_RENAME_EXTENSION = (
    "{line} did not run: Finder's rename field selected only the name before the extension, so the name "
    "typed with its extension now ends in the extension twice. Press cmd+a, type the full name again, "
    "then press return."
)
RETURN_KEYS = (frozenset({"return"}), frozenset({"enter"}))
# Focus on Finder's file view (icon, list, column view): no name field is
# open, so cmd+a there selects every file, and Return then renames nothing.
FINDER_FILE_VIEW_ROLES = frozenset({"AXList", "AXOutline", "AXBrowser", "AXTable"})
SELECT_ALL_KEYS = frozenset({"cmd", "a"})
# A task about more than one file ("put all the files on the Desktop into a
# new folder called Old"): there cmd+a in the file view is the right step.
MANY_FILES_TASK = re.compile(r"\b(?:all|every|everything|both|files|folders|items)\b", re.I)
FINDER_SELECT_ALL_FILES = (
    "{line} did not run: focus is Finder's file list, not a name field, so cmd+a would select every file "
    "in the folder, and Return renames nothing while more than one is selected. To rename a file, click it "
    "once so it is the only one selected, press return to open its name field, then press cmd+a, type the "
    "full new name and press return."
)
FINDER_PATH_RELATIVE = (
    "{line} did not run: Go to Folder needs a full path that starts with ~/ or /, such as "
    '~/Documents/Reports. Or write open "~/Documents/Reports".'
)
# After the app in front changes (the user switched, or an app came forward on
# its own, with no line of the brain's to mark focus as moved), the report
# that first names the new app still carries the focus read before the
# switch: the Mac client sends the read its state timer started on the tick
# before (0.5 s). A report counts only once its client.state arrived this
# long after the change, so that tick's read is never taken for the new
# app's: a Finder list read while Mail came forward let a Return there run
# on the score alone.
FRONT_STALE_S = 0.4
# The Mac client's settled focus report comes FOCUS_REPORT_LAG_S + 0.3 s after
# a command ends (ClientSession's settled report delay); with time to read
# focus and reach the brain, a line that needs focus waits until this long
# after the line that moved it, and at most FOCUS_WAIT_S (SessionBrain.await_focus).
FOCUS_SETTLED_S = FOCUS_REPORT_LAG_S + 0.6
FOCUS_WAIT_S = 0.6
# How long the brain waits for an on-demand focus read (SessionBrain.
# read_focus_now). The Mac client reads twice, 80 ms apart, at least 150 ms
# after the command finished, and answers only when both reads agree.
FOCUS_READ_S = 0.45
# A read that got no answer in FOCUS_READ_S is asked once more, within this
# much of the first ask. Safari's Find banner (real-116): right after text is
# typed into it, Safari searches the page and its Accessibility answers late,
# so 5 of 7 reads there had no answer at 0.45 s and the Return asked. No
# answer to the second read either: the line asks, as before.
FOCUS_READ_LIMIT_S = 1.2
FOCUS_READ_RETRY_MIN_S = 0.3  # less time than this left: no second read


def _focus_read_refused(f, sent) -> str:
    """Why an on-demand focus answer does not count, or "" when it does."""
    if not isinstance(f, dict):
        return "no answer"
    if f.get("after_cmd") != sent:
        return "another command"
    if _report_element(f) is None:
        return "no role"
    if not _same_app(f.get("bundle"), f.get("keys_bundle")):
        return "read in another app"
    return ""


def _report_element(f: dict) -> dict | None:
    """An ax_focus report as the gate's element: {role, title?, dialog?,
    chrome_ui?}. `chrome_ui` is the client's chrome marker (Mac client: the
    walk up the element's parents reached the window with no AXWebArea), only
    when it is a real boolean; a page cannot set it."""
    role, title, context = (_clean_text(f.get(k)) for k in ("role", "title", "context"))
    if not role:
        return None
    el = {"role": role[:64]}
    if title:
        el["title"] = title
    if context:
        el["dialog"] = context
    if isinstance(f.get("chrome"), bool):
        el["chrome_ui"] = f["chrome"]
    return el


def _same_app(read_in, front) -> bool:
    """Two bundle ids name the same app (case-blind, as macOS treats them)."""
    ok = all(isinstance(b, str) and 0 < len(b) <= 255 for b in (read_in, front))
    return ok and read_in.casefold() == front.casefold()


def _cmd_serial(cmd_id) -> int:
    """c_000000000012 -> 12; 0 for anything else (no command run yet)."""
    if isinstance(cmd_id, str) and cmd_id.startswith("c_") and cmd_id[2:].isdigit() and len(cmd_id) <= 24:
        return int(cmd_id[2:])
    return 0


def refusal_reason(cmd, error, denied=None) -> str:
    """Why a refused line stopped the task, for the stop note, History,
    brain.log and the model's memory of the task (public #928, #1297): the
    line and the client's or the safety check's reason, instead of only
    "command failed or denied". Text the model typed is never quoted: such a
    line shows as its verb, and its reason as the code before the colon.

    `denied` is the safety check's reason for a line it denied (nothing was
    sent): a confirmation nobody answered says so (public #2596, #1849), with
    the check's reason, typed values scrubbed."""
    secret = "text" in cmd.args and cmd.verb != "open"
    line = f"{cmd.verb} [redacted]" if secret else cmd.raw
    if not (isinstance(error, str) and error.strip()) and isinstance(denied, str) and denied.strip():
        core = " ".join(scrub_typed(denied).split())
        if core.endswith("(not confirmed)"):
            core = core.removesuffix("(not confirmed)").strip()
            why = f"it needed your confirmation and was not confirmed ({core}). Nothing was sent"
        else:
            why = f"the safety check refused it ({core}). Nothing was sent"
        return redact(f"{line} did not run: {why}")[:280]
    why = " ".join(str(error).split()) if isinstance(error, str) and error.strip() else "denied"
    if secret:
        why = why.split(":")[0].strip() or "denied"
    # The client sent the keys but the field does not show the text (public
    # #1368): the line ran and failed, so the task stops; it did not "not run".
    did = "failed" if why.startswith(POSTED_BUT_FAILED) else "did not run"
    return redact(f"{line} {did}: {why}")[:280]


POSTED_BUT_FAILED = ("typed_text_not_seen", "type_not_delivered")


def _host(link: str) -> str:
    """https://www.claude.ai/new -> claude.ai (lowercase, no www., no port)."""
    host = (urlsplit(link).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def as_sent(cmd, front=None):
    """`cmd` as it runs: a planner's `open "youtube.com"` as the https link it
    means (planner_link), else unchanged. SessionBrain swaps it in after the
    risk check read the planner's own line and before the loop records what
    opened: the loop then knows a site opened, not an app called
    "youtube.com" (its done check and its open-again guard read that). The
    repeat guards keep the planner's line (`source`). `front`: the app the
    client reports in front (Finder makes "logo.ai" a file)."""
    if cmd.verb == "open" and (link := planner_link(cmd.args.get("text", ""), front)):
        link_line = "open " + quote(link)
        return Command(cmd.verb, {**cmd.args, "text": link}, link_line, cmd.index, cmd.as_written, cmd.comment)
    return cmd


# The one refusal Drive recovers from: the client looked the name up, found no
# app or folder and opened nothing, before any pointer or key event. Ending the
# task there stopped "open VS Code" and the like on the first wrong name. It
# gets one recovery turn, for the app's right name only: never a web search, a
# link or a download instead (SessionBrain.refuses_link_after_not_found).
DRIVE_RECOVERABLE = frozenset({"open_not_found"})

# Background, a step only Drive can do (drive.request, capability drive.ask):
# what the client refused, as the reason the ask gives. A system shortcut
# (app search, the app switcher) is refused by the brain itself: "keys".
DRIVE_NEEDS = {
    "background_web_click": "pointer",  # a web page that only the real pointer can click
    "background_drag": "pointer",
    "background_focus": "keys",
}
# Background: a click or Return posted to the process that changed nothing on
# screen this many times in one task asks Drive (reason pointer, SessionBrain._settle).
NO_EFFECT_ASKS = 2
DRIVE_ASK_TIMEOUT_S = 60  # no answer in time is a no, as with confirmations
DRIVE_ASKS = {
    "keys": "This task needs control of your keyboard. Allow Drive for this task?",
    "pointer": "This task needs control of your mouse. Allow Drive for this task?",
}
DRIVE_YES = frozenset(
    {"yes", "yeah", "yep", "sure", "ok", "okay", "allow", "allow it", "yes please", "do it", "oui", "vas-y", "d'accord"}
)
DRIVE_NO = frozenset({"no", "nope", "no thanks", "don't", "do not", "deny", "not now", "non"})


def drive_answer(text) -> bool | None:
    """A yes or a no to the open Drive ask, typed or spoken; None when the
    words are anything else (they are a new request, not an answer)."""
    if not isinstance(text, str) or len(text) > 40:
        return None
    words = " ".join(text.casefold().replace("’", "'").strip(" .!?,").split())
    if words in DRIVE_YES:
        return True
    if words in DRIVE_NO:
        return False
    return None


def drive_step(cmd) -> str:
    """The step left undone, in plain words, never the typed text."""
    if cmd.verb in ("press", "hold"):
        keys = cmd.args.get("keys") or cmd.args.get("key")
        if isinstance(keys, (list, tuple)):
            keys = "+".join(str(k) for k in keys)
        return f"pressing {keys}" if isinstance(keys, str) and keys else "pressing keys"
    return {"type": "typing", "drag": "a drag", "open": "opening an app"}.get(cmd.verb, "a click")


def drive_refused(cmd, consent: bool) -> str:
    """Why the task stopped (the stop adds its own "Task stopped:")."""
    if not consent:
        return (
            "This task needs Drive (control of your keyboard and mouse), and Drive is not allowed in "
            f"Freefall on this computer. Left undone: {drive_step(cmd)} and the rest of the task."
        )
    return (
        "This task needs control of your keyboard and mouse (Drive), which was not allowed. "
        f"Left undone: {drive_step(cmd)} and the rest of the task."
    )


DRIVE_HINTS = {
    "open_not_found": "no app or folder has that name on this computer. You get one more try: write open with "
    "the app's exact name if you know it (a spelling fix or its full name). Do not search the web, open a link or "
    "download anything instead. If it is not installed, tell the user with say and end with done.",
}


def error_code(error) -> str:
    """The code of a client refusal: "open_not_found: ..." -> open_not_found."""
    if not isinstance(error, str):
        return ""
    return next(
        (code for text, code in WINDOWS_REFUSALS.items() if error.startswith(text)), error.split(":")[0]
    ).strip()


def did_you_mean(error) -> str | None:
    """The client's one guess on a final miss ("open_not_found:
    did_you_mean=Visual Studio Code", after its app-opening ladder found
    nothing): one printable line, quotes stripped, at most 80 characters.
    Untrusted app text; None without a guess."""
    if error_code(error) != "open_not_found":
        return None
    _, sep, guess = error.partition("did_you_mean=")
    text = (_clean_text(guess) or "").strip("\"'“”‘’ ") if sep else ""
    return text[:80] or None


def guess_hint(guess: str | None) -> str:
    """The planner's recovery hint for the client's guess ("" without one)."""
    if not guess:
        return ""
    return f' The app looked for a close match: did you mean "{guess}"? If that is the app the user meant, write open "{guess}".'


def not_installed(name: str, guess: str | None = None) -> str:
    """The stop reason when a Drive `open` found no app, even after its recovery turn."""
    shown = name.strip()[:80] or "that app"
    if guess:
        return (
            f"I could not find an app called “{shown}”; did you mean “{guess}”? "
            "Freefall does not search the web or download apps for it."
        )
    return f"No app named “{shown}” is on this Mac. Freefall does not search the web or download apps for it."


def recoverable(error, mode):
    """The planner hint for a client refusal it may recover from, else None."""
    if not isinstance(error, str) or mode not in ("background", "dry-run", "drive"):
        return None
    code = error_code(error)
    if mode == "drive":
        if code in DRIVE_RECOVERABLE:
            return DRIVE_HINTS.get(code)
        return RECOVERY_HINTS.get(code) if code in DRIVE_RETRYABLE else None
    return RECOVERY_HINTS.get(code)


# Drive-mode refusals after which another turn is still safe: the client
# typed nothing (input_not_focused; at most it clicked the same, already
# approved point again to focus the field; read_only_field, refused before any
# focus or key; not_selected, at most one click at the centre of the file name
# the line was approved for, which selected nothing), or posted nothing at all
# (inside_control: refused before the click). They keep their RECOVERY_HINTS
# hint; DRIVE_RECOVERABLE is the open-not-found path with its own hint.
DRIVE_RETRYABLE = frozenset({"input_not_focused", "read_only_field", "inside_control", "not_selected"})


def in_parts(cmd):
    """The Windows app sends these as several messages and looks for another
    window over the point before each, so a refused one may be half done. A
    text with a Return or Tab in it may be sent the same way."""
    return (
        cmd.verb in ("click", "double", "drag")
        or (cmd.verb == "scroll" and cmd.args["dx"] and cmd.args["dy"])
        or (cmd.verb == "type" and any(c in cmd.args["text"] for c in "\n\r\t"))
    )


def covered(error, cmd, session):
    """The feedback for a Background line the Windows app refused because
    another window is in front there, else None. Not for a drag, which may have
    let go in the wrong place. The Mac app says "off_target_window: ..." for other causes."""
    if error != "off_target_window" or session.mode != "background" or session.platform != "windows":
        return None
    if cmd.verb == "drag":
        return None
    instead = (
        "Use a listed element (press #N, type #N) where there is one: that works behind other windows. "
        "If there is none, ask the user with say to bring the window back."
    )
    if in_parts(cmd):
        return (
            f"{cmd.raw} was refused: another window is over that place. It may have been partly done, so look at "
            f"the new screenshot before you try again. {instead}"
        )
    return f"{cmd.raw} did not run: another window is in front there, or the app's window is minimized. {instead}"


def held_back(error, session, frame):
    """A line that did not run because the client holds its pictures: the brain
    kept it, or the client refused it while the window was out of view."""
    return isinstance(error, str) and (
        error.startswith("held:")
        or (error in ("stale_target", "off_target_window") and session.frame_hold(frame) is not None)
    )


def posted_nothing(error, cmd, session):
    """A refusal after which the app has surely done nothing. Not for a place
    that changed while the model thought (stale_target): three of those in a
    row, beside a blinking caret, must not end the task as refused."""
    if error == "off_target_window" and in_parts(cmd):
        return False
    return held_back(error, session, None) or bool(covered(error, cmd, session) or recoverable(error, session.mode))


def client_to_session(at, frame):
    """A client-clock time on the session clock, offset by the newest frame
    (its client timestamp vs when it reached the brain; on loopback the
    upload time, a few ms, is the error). None without both."""
    client_ts = frame.meta.get("client_ts") if frame is not None else None
    if not isinstance(at, (int, float)) or not isinstance(client_ts, (int, float)):
        return None
    return at + (frame.t - client_ts)


# The reason Brain.run gives _let_go_bounded for a run cancelled or failed.
RUN_ENDED = "run ended with an error or a cancel"


def task_mode(brain) -> str:
    """The mode a brain's lines run in: Drive after its Drive ask's yes, else
    the session's. (A plain function: helpers also run on stand-in brains.)"""
    item_mode = getattr(brain.executor, "item_mode", None)
    return item_mode() if callable(item_mode) else brain.executor.s.mode


class SessionBrain(Brain):
    recording: Recording | None = None
    _recoveries = 0
    _refused_line = None  # the last action line, when the client refused it
    stops_on_refused_line = False  # _dispatch below stops or recovers on each line
    # Planner turns of the last refused line and of the last line that ran:
    # a turn whose last line was refused counts as refused even when a line
    # before it ran, or the limit is never reached by a batch that ends in a
    # refusal every turn (type, then open a folder that is not there).
    _refused_turn_no = 0
    _ran_turn_no: int | None = None
    # Drive: the planner turn and the name of an `open` that found no app,
    # until a line runs (one recovery turn, refuses_link_after_not_found).
    _not_found: tuple[int, str] | None = None
    _guess: str | None = None  # the client's did_you_mean for that name, if it sent one
    # Background: the Drive ask (drive.request) of this task, once at most,
    # and its yes: (task_id, request_id) while Drive holds for this task. A
    # new task gets a new brain, so the yes never outlives its task.
    _drive_asked = False
    drive_grant: tuple | None = None
    drive_end_why: str | None = None
    _no_effect_posts = 0  # Background lines posted to the process that changed nothing (NO_EFFECT_ASKS)

    def effective_mode(self) -> str:
        return task_mode(self)

    def drive_can_ask(self) -> bool:
        """A Background planner task on an app that takes the Drive ask
        (capability drive.ask), not yet asked in this task. Never in Guide,
        dry-run, Private mode (one shared app only), a local session, a
        stopped task, or for a scripted planner (its lines are blind to the
        screen)."""
        s = self.executor.s
        return (
            isinstance(self.executor, WireSink)
            and not self.executor.scripted
            and not self.killswitch.stopped
            and not s.local
            and s.mode == "background"
            and "drive.ask" in s.capabilities
            and not getattr(s, "private_capture", False)
            and s.planning is self
            and not self._drive_asked
            and self.drive_grant is None
            and not self.cfg.guide
            and not self.cfg.dry_run
        )

    async def ask_drive(self, reason: str, cmd) -> None:
        """Ask once whether this task may run in Drive. Not a confirmation
        of any action: after a yes, every line is gated as before, and a risky
        one still asks. Yes: the rest of this task runs in Drive (the step is
        planned again on a fresh screen, never replayed). No, a timeout or no
        Drive consent: the task stops and says what was left undone."""
        s = self.executor.s
        self._drive_asked = True
        s.drive_serial += 1
        rid = f"d_{s.drive_serial:04d}"
        task_id = str(s.current)  # a string on the wire, as the app's task.updated id is read
        self._log("drive_asked", task_id=task_id, request_id=rid, reason=reason, verb=cmd.verb)
        loop = asyncio.get_running_loop()
        # The wait is the user's: the task's time limit (the session's and
        # this brain's own turn clock) stops while the ask is open and goes on
        # with what was left after it.
        deadline = s.task_deadline
        left = None
        if deadline is not None and not deadline.expired() and deadline.when() is not None:
            left = max(0.0, deadline.when() - loop.time())
            deadline.reschedule(None)
        asked_at = loop.time()
        s.drive_open = rid
        try:
            answer = await s.request(
                rid,
                "drive.request",
                DRIVE_ASK_TIMEOUT_S,
                request_id=rid,
                task_id=task_id,
                reason=reason,
                summary=DRIVE_ASKS[reason],
                countdown_s=DRIVE_ASK_TIMEOUT_S,
            )
        finally:
            s.drive_open = None
            if left is not None and not deadline.expired():
                deadline.reschedule(loop.time() + left)
            self.cfg.max_seconds += loop.time() - asked_at  # this task's brain only
        by = s.drive_by.pop(rid, None) or ("button" if answer is not None else "timeout")
        consent = bool(s.consent) and "drive" in s.modes
        approved = answer is True and consent
        self._log("drive_answered", task_id=task_id, request_id=rid, approved=approved, by=by)
        if not approved:
            self._log("drive_ended", task_id=task_id, request_id=rid, why="refused")
            self.killswitch.trigger(drive_refused(cmd, consent))
            return
        self._hold_drive((task_id, rid))
        await s.emit("drive.task", task_id=task_id, request_id=rid, active=True)
        self.feedback.append(
            "The user allowed Drive for this task: your lines now move the real pointer and keyboard, in the "
            "app in front. The screen may have changed while they answered: look at it again and do that step."
        )

    def _hold_drive(self, grant: tuple) -> None:
        self.drive_grant = grant
        self.executor.drive_task = grant
        self.cfg.background = False  # system shortcuts are Drive lines now; the gate still checks each
        for hints in (self.hints, self.private_hints):
            while BACKGROUND_HINT in hints:
                hints.remove(BACKGROUND_HINT)

    def carry_drive(self, replayed) -> None:
        """A routine handing off to the planner (Session.plan, only there):
        it is the same task, so its Drive ask, and a yes to it, carry over.
        The task is never asked twice, and Drive ends with the task."""
        self._drive_asked = replayed._drive_asked
        if replayed.drive_grant is not None:
            grant, replayed.drive_grant = replayed.drive_grant, None
            replayed.executor.drive_task = None
            self._hold_drive(grant)

    async def asks_drive_first(self, cmd, timing, frame, assessment) -> bool:
        """Background refuses a system shortcut itself (Brain.refuses). With
        the Drive ask, that refusal becomes the ask: the line is not run, keys
        held for it are let go first (as after any refused shortcut), and
        after a yes the planner writes it again on a fresh screen."""
        if not (
            self.cfg.background
            and not self._releasing
            and not self._refused_turn
            and not self.interrupted.is_set()  # a line the brain is dropping: its plan is stale
            and self.drive_can_ask()
            and global_shortcut(cmd, self.cfg.platform, held=self.gate.held_keys())
        ):
            return False
        self._not_run(cmd)
        if assessment is not None:
            assessment.cancel()
        timing.dispatched_t = self.clock.now()
        timing.extra["verdict"] = "deny"
        timing.extra["drive_asked"] = True
        self._finish_timing(timing)
        self._refused_turn = True
        await self._release_held_keys(timing, frame)  # a split hold cmd + press space: cmd goes up in Background
        self.interrupt("drive asked")
        await self.ask_drive("keys", cmd)
        return True

    async def _settle(self) -> bool:
        """Background: a click or Return posted to the app's process that
        changes nothing on screen, twice in one task, becomes the Drive ask
        (reason pointer). The app may ignore input it gets in the background;
        only the real pointer and keyboard can do that step. The same check
        as the "No visible screen change" feedback; AX lines never count."""
        cmd, via = self._last_mutating_cmd, self._last_mutating_via
        no_change = await super()._settle()
        if no_change and cmd is not None and via == "pid-events" and self.cfg.background:
            self._no_effect_posts += 1
            if (
                self._no_effect_posts >= NO_EFFECT_ASKS
                and self._turn_no < self.cfg.max_turns  # a yes needs a turn left to use it
                and self.drive_can_ask()
                and not self.killswitch.stopped
            ):
                self._log("drive_no_effect", count=self._no_effect_posts, verb=cmd.verb)
                await self.ask_drive("pointer", cmd)
        return no_change

    def _posted_nothing(self, cmd, error):
        return posted_nothing(error, cmd, self.executor.s)

    def carry_not_found(self, replayed) -> None:
        """A routine handing off to the planner (Session.plan, only there):
        the name its step did not find carries over, so its one recovery
        turn and the link block hold in the new brain. The next task of a
        task list starts clean."""
        self._not_found = getattr(replayed, "_not_found", None)

    def link_front(self):
        """The app a one-dot name is judged against (planner_link): the
        shared app in Background, else the client's front-app report only
        when it is fresh, under client_focus's rules (it arrived
        FOCUS_REPORT_LAG_S after the last line that moved focus, and its
        `after_cmd` is not older than that line). None when unknown."""
        s = self.executor.s
        if task_mode(self) == "background":
            return getattr(s, "target_app", None)
        if getattr(s, "state_t", 0.0) < getattr(s, "focus_moved_t", 0.0) + FOCUS_REPORT_LAG_S:
            return None
        focus = s.state.get("ax_focus")
        after = _cmd_serial(focus.get("after_cmd")) if isinstance(focus, dict) else 0
        if after < getattr(s, "focus_moved_serial", 0) or after > s.serial:
            return None
        return self.frontmost_app()

    async def _let_go_bounded(self, why: str) -> None:
        """A run that ends on an error or a cancel lets go of the mouse
        (Brain). When the brain shuts down (SIGTERM, Ctrl+C: Hub.stop_sessions)
        it also lets go of the keys the agent holds, while the app is still
        connected: `release shift` and the like, so no modifier stays down in
        an app that keeps running (public #1931). Not on a user stop (Esc
        twice, a takeover): the app already let go of everything, and the
        stop runs in the receive loop, which could not read the replies."""
        await super()._let_go_bounded(why)
        if why != RUN_ENDED or not getattr(self.executor.s, "shutting_down", False):
            return
        frame = self.ring.newest()
        if frame is None or not (self.gate.held - {"mouse"}):
            return
        now = self.clock.now()
        timing = ActionTiming(0, 0, f"release keys  [{why}]", frame.t, now, now, now, now)
        try:
            async with asyncio.timeout(loop_mod.LET_GO_TIMEOUT_S):
                await self._release_held_keys(timing, frame)
        except BaseException:
            pass  # best effort, like the mouse: the client releases its own keys as it stops

    def _ended_unrefused(self):
        """The refusals in a row start over once an earlier planner turn ran
        a line and ended without a refusal after the last refused one."""
        if self._ran_turn_no is not None and self._refused_turn_no < self._ran_turn_no < self._turn_no:
            self._recoveries = 0

    def _count_refusal(self):
        """A refused line. Instant commands and routine steps (no planner
        turn) count as before. Returns the refusals in a row before this one."""
        if self._turn_no >= 1:
            self._ended_unrefused()
            self._refused_turn_no = self._turn_no
        return self._recoveries

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.executor, WireSink):
            self.executor.stopping = self._stopping
            self.executor.releasing = lambda: self._releasing
            self.executor.keys_elsewhere = self.keys_elsewhere
            self.executor.before_send = self._check_before_send
            self.executor.opened = self._key_app_opened
            self.executor.kept_front = self._key_app_kept

    def _check_before_send(self, cmd: Command) -> str | None:
        if self._promoted_stale(cmd):
            self._promoted_aborted = True
            return "stale_target"
        return None

    def _may_have_sent(self, cmd, error):
        """A line the Windows app refused for another window in front, after
        it may have sent part of it (a Return in a typed text can have gone
        out): a send in it counts as sent, so the next send there asks."""
        if super()._may_have_sent(cmd, error):
            return True
        return bool(covered(error, cmd, self.executor.s)) and in_parts(cmd)

    def frontmost_app(self):
        """The client's last report (client.state); None in Private mode when
        another app is in front, or before the first report."""
        name = self.executor.s.state.get("frontmost_app")
        return name if isinstance(name, str) else None

    def state_hints(self) -> list[str]:
        """Read each turn: the client's latest report (client.state) as one
        untrusted line, without ax_focus (app text, for the gate only) and
        drive_consent. And when the report says the page in front shows its
        content to no Accessibility reader while frames still go out
        (page_unreadable, the Mac app in Mail), the planner is told, in the
        brain's own words, never the client's."""
        state = self.executor.s.state
        out = []
        shown = {k: v for k, v in state.items() if k not in ("ax_focus", "drive_consent")}
        if shown:
            out.append("Client state (untrusted): " + json.dumps(shown)[:1024])
        if state.get("page_unreadable") is True:
            out.append(loop_mod.PAGE_UNREADABLE_HINT)
        return out

    async def window_now(self):
        """Unknown: Drive clients report no window title or URL with focus
        (the Mac app names only a dialog or sheet around the field), and a
        window this process reads may not be the client's. So an unnamed
        click after typing always counts as a possible send here (public
        #3417)."""
        return None

    def notes_app(self):
        """The target app when the session has one (input goes only there),
        else the app the client reports in front."""
        return self.executor.s.target_app or self.frontmost_app()

    async def target_windows(self, frame):
        """Rects of every window that can put something in front of the target
        app (the frontmost app without one): the `covers` of a fresh
        windows-only ax.query, when the client sends them and its frame size
        is `frame`'s. None otherwise, also when the client sends only its
        normal-layer `windows`: those miss alerts and system prompts, so the
        replan check then counts any change."""
        s = self.executor.s
        if "ax.query" not in getattr(s, "capabilities", ()):
            return None
        try:
            reply = await s.window_query()
        except Exception:
            return None
        covers = reply.get("covers") if isinstance(reply, dict) else None
        if not isinstance(covers, list) or reply.get("frame") != [frame.width, frame.height]:
            return None
        return [
            r
            for r in covers
            if isinstance(r, list) and len(r) == 4 and all(type(v) is int for v in r) and r[2] > 0 and r[3] > 0
        ]

    def can_query_controls(self):
        return "ax.query" in getattr(self.executor.s, "capabilities", ())

    async def read_controls(self):
        """The app's controls with their values, from the client's own
        accessibility read (`ax.query`: the target app, or the frontmost app
        without one). None when the client has no `ax.query`, no answer, or
        read no app (Private mode with nothing bound) or another app than the
        one in front (a session bound to its target while the task works in
        another app): nothing was read about the app on screen."""
        s = self.executor.s
        if "ax.query" not in getattr(s, "capabilities", ()):
            return None
        try:
            elements = await s.ax_query()
        except Exception:
            return None
        app = getattr(s, "ax_app", None)
        front = (getattr(s, "state", None) or {}).get("frontmost_app")
        # An open menu bar panel (Control Center, a menu extra) is read in
        # place of the app in front, which it never is: its answer counts when
        # the whole-screen table was read from the same app.
        store = getattr(self, "elements", None)
        latest = store.latest if store else None
        shown = getattr(latest, "app", None)
        if elements is None or not app or (front and app != front and app != shown):
            return None
        return elements

    def supports_ocr_named(self) -> bool:
        return "ax.ocr" in getattr(self.executor.s, "capabilities", ())

    async def find_named_controls(self, name: str, frame):
        """Full-tree named lookup past the 150-row table cap (`ax.query` with
        `name`). Returns an ElementTable backed by the client's registered
        table id so `press #N` executes with the same safety gate and re-check,
        or None when unsupported or empty."""
        from ..elements import parse_table

        s = self.executor.s
        if "ax.query" not in getattr(s, "capabilities", ()):
            return None
        try:
            reply = await s.named_query(name)
        except Exception:
            return None
        if not isinstance(reply, dict):
            return None
        table_id = reply.get("table")
        els = reply.get("elements")
        if not isinstance(table_id, str) or not table_id or not isinstance(els, list) or not els:
            return None
        if reply.get("frame") != [frame.width, frame.height]:
            return None
        try:
            return parse_table(
                {
                    "table": table_id,
                    "frame_seq": frame.seq,
                    "frame": [frame.width, frame.height],
                    "app": reply.get("app"),
                    "elements": els,
                }
            )
        except ValueError:
            return None

    def clicks_keep_app(self):
        """Keys go to the target's process whatever a click hits: Background
        mode with a target app, or Private capture (Drive posts keys to the
        target's pid there). In Drive with Screen capture, or without a
        target, keys follow the app in front or the app last pointed at, and a
        click on a covered part of a window moves them."""
        s = self.executor.s
        return bool(s.target_app) and (task_mode(self) == "background" or bool(s.private_capture))

    async def front_bundle(self):
        return self._reported_app(self.executor.s.serial)

    def last_front_bundle(self):
        bundle = self.executor.s.state.get("frontmost_bundle")
        return bundle if isinstance(bundle, str) else None

    def plan_app_now(self):
        """front_bundle for a line planned after the turn began: fresh after
        the last line sent (the dispatcher has already numbered the line it
        plans, _start_cmd, so s.serial is that line's and no report names it)."""
        return self._reported_app(_cmd_serial(getattr(self.executor.s, "sent_cmd_id", None)))

    async def app_after_last_line(self):
        """The app in front after the last line sent ran (Brain._with_reported_app):
        the client.state `frontmost_bundle` of a report whose focus was read
        after that line (`after_cmd` is it, so no line ran after the read
        began), that arrived FOCUS_REPORT_LAG_S after the last line that may
        have brought another app forward ran (Brain._app_left_t), with no
        change of the app in front since that line. Waits for such a report
        as await_focus does (FOCUS_SETTLED_S after the line, at most
        FOCUS_WAIT_S from now). None when none counts: the line then asks."""
        s = self.executor.s
        serial = _cmd_serial(getattr(s, "sent_cmd_id", None))
        if not serial:
            return None
        t0 = time.monotonic()
        moved = max(self._app_left_t, getattr(s, "focus_moved_t", 0.0))
        deadline = min(moved + FOCUS_SETTLED_S, t0 + FOCUS_WAIT_S)
        while (app := self._app_report(serial)) is None and time.monotonic() < deadline and not self._stopping():
            await asyncio.sleep(0.05)
        self._log("app_report_wait", waited_s=round(time.monotonic() - t0, 3), found=app is not None)
        return app

    def _app_report(self, serial):
        s = self.executor.s
        bundle = s.state.get("frontmost_bundle")
        focus = s.state.get("ax_focus")
        if not isinstance(bundle, str) or not bundle or len(bundle) > 255:
            return None
        if not isinstance(focus, dict) or _cmd_serial(focus.get("after_cmd")) != serial:
            return None
        state_t = getattr(s, "state_t", 0.0)
        if state_t < self._app_left_t + FOCUS_REPORT_LAG_S:
            return None  # may predate the switch that line caused
        if getattr(s, "front_changed_t", 0.0) > self._app_left_t:
            return None  # another app came forward since: not this rule's case
        return bundle

    def _reported_app(self, serial):
        """The bundle id the client reports for the app input goes to
        (client.state `frontmost_bundle`: in Private mode the target's, only
        while it is in front). Trusted only from a report whose focus was read
        after the last command this session sent finished (`after_cmd` is that
        command): an older one may name Notes while a scroll since sent keys
        to Slack (a move or scroll does not mark focus as moved). No report
        that fresh: None, and Return asks."""
        s = self.executor.s
        bundle = s.state.get("frontmost_bundle")
        if not isinstance(bundle, str) or len(bundle) > 255 or self.client_focus() is None:
            return None
        focus = s.state.get("ax_focus")
        if not isinstance(focus, dict) or _cmd_serial(focus.get("after_cmd")) != serial:
            return None
        return bundle

    def _note_focus_moved(self):
        if self._keys_refused:
            # keys_elsewhere refused the line: it was never posted, so focus
            # did not move, and no client report will ever name its id.
            self._keys_refused = False
            return
        # Kept on the session, not this brain: each task (and each Insert)
        # gets a new brain, and the client's report may predate any of them.
        super()._note_focus_moved()
        s = self.executor.s
        s.focus_moved_t = self._focus_moved_t
        s.focus_moved_serial = s.serial

    def _focus_stayed(self, cmd, res):
        # With a shared app the client may bring it forward before it refuses
        # a click as a stale target (frontBeforePress): focus may have moved.
        return not self.executor.s.target_app and super()._focus_stayed(cmd, res)

    def client_focus(self):
        """The focused element of the target app (the frontmost app without
        one) from the client's last client.state `ax_focus`: {role, title,
        context?}, where context is the title and text of the dialog around
        it. Untrusted app text, read only by the safety gate.

        None when the report may predate the last line that moved focus.
        `after_cmd` names the last command the client had run when it started
        reading focus; a focus-moving line with a later id makes the report
        stale however recently it arrived (a slow read reports old focus).
        A report without `after_cmd` counts only before any line moved focus.
        Also, a report counts only once it arrived FOCUS_REPORT_LAG_S after
        that line ran, and FRONT_STALE_S after the app in front changed (the
        first report naming a new app carries the read from the app before)."""
        s = self.executor.s
        if getattr(s, "state_t", 0.0) < getattr(s, "focus_moved_t", 0.0) + FOCUS_REPORT_LAG_S:
            return None
        if self._read_in_another_app():
            return None
        f = s.state.get("ax_focus")
        if not isinstance(f, dict):
            return None
        after = _cmd_serial(f.get("after_cmd"))
        if after < getattr(s, "focus_moved_serial", 0) or after > s.serial:
            # Older than the last focus move, or naming a command this
            # session never sent (c_999999999999): not a report to trust.
            return None
        return _report_element(f)

    def _reported_secure_focus(self):
        """A post-move `ax_focus` report naming a password field, even before
        FOCUS_REPORT_LAG_S elapses: fails closed when bundle IDs are missing,
        ignoring only reports that positively name a different app."""
        s = self.executor.s
        f = s.state.get("ax_focus")
        if not isinstance(f, dict):
            return None
        el = _report_element(f)
        if el is None or not secure_field(el):
            return None
        after = _cmd_serial(f.get("after_cmd"))
        if after < getattr(s, "focus_moved_serial", 0) or after > s.serial:
            return None
        rb, kb = f.get("bundle"), s.state.get("keys_bundle")
        if isinstance(rb, str) and rb and isinstance(kb, str) and kb and not _same_app(rb, kb):
            return None
        return el

    def _focus_after_last_command(self) -> bool:
        s = self.executor.s
        sent = getattr(s, "sent_cmd_id", None)
        focus = s.state.get("ax_focus")
        return sent is not None and isinstance(focus, dict) and focus.get("after_cmd") == sent

    def _focus_report_pending(self) -> bool:
        """True when the client reports `ax_focus`, the last sent command moved
        focus, and the latest `ax_focus` report still predates that command."""
        s = self.executor.s
        moved = getattr(s, "focus_moved_serial", 0)
        if not moved or moved != _cmd_serial(getattr(s, "sent_cmd_id", None)):
            return False
        f = s.state.get("ax_focus")
        if not isinstance(f, dict):
            return False
        return _cmd_serial(f.get("after_cmd")) < moved

    async def _await_promotion_focus(self, limit_s: float = 1.1) -> None:
        """Wait for a post-move `ax_focus` report before deciding whether a bare
        `type` can safely promote (covers the Mac client's 0.5 s async read +
        next-tick publish cycle, waking immediately once a post-move report or
        empty focus arrives)."""
        if not self._focus_report_pending():
            return
        s = self.executor.s
        sent = getattr(s, "sent_cmd_id", None)
        t0 = time.monotonic()
        deadline = min(getattr(s, "focus_moved_t", 0.0) + FOCUS_SETTLED_S, t0 + limit_s)
        while time.monotonic() < deadline and not self._stopping():
            await asyncio.sleep(0.05)
            if not self._focus_report_pending() or getattr(s, "sent_cmd_id", None) != sent:
                break

    def _read_in_another_app(self) -> bool:
        """The last focus report may have been read in another app than the
        one keys go to now. A client with `focus.bundle` names the app it read
        (`ax_focus.bundle`) and the app keys go to (`keys_bundle`): they must
        match (in Background mode keys go to the target, which may be
        behind). Any other client: the report that first names a new front
        app carries the read from the app before, so a report counts only
        once its client.state arrived FRONT_STALE_S after the change."""
        s = self.executor.s
        if "focus.bundle" in getattr(s, "capabilities", ()):
            f = s.state.get("ax_focus")
            return isinstance(f, dict) and not _same_app(f.get("bundle"), s.state.get("keys_bundle"))
        return getattr(s, "state_t", 0.0) < getattr(s, "front_changed_t", 0.0) + FRONT_STALE_S

    def _focus_unknown_after_switch(self) -> bool:
        """Focus is unknown (every line that needs it asks) when either:

        - the last report would count but for _read_in_another_app (it came
          FOCUS_REPORT_LAG_S after the last focus-moving line and names a
          command no older than it): it is held back as possibly read in the
          app before, so neither it nor the plan may stand in for focus;
        - another app came to the front after a line last planned focus, by
          no line of the brain's, and no report counts yet: the planned focus
          was in the app before.

        A change within FOCUS_REPORT_LAG_S of the brain's own last
        focus-moving line, with no report that would count, is that line's
        (an open, a click into another window): its plan stands, as before."""
        if self._report_held_back():
            return True
        s = self.executor.s
        changed = getattr(s, "front_changed_t", 0.0)
        if changed <= self._focus_planned_t:
            return False
        if abs(changed - getattr(s, "focus_moved_t", 0.0)) < FOCUS_REPORT_LAG_S:
            return False
        return self.client_focus() is None

    def _report_held_back(self) -> bool:
        """The last focus report passes every check client_focus makes but
        _read_in_another_app (so a client without that rule would use it)."""
        s = self.executor.s
        if getattr(s, "state_t", 0.0) < getattr(s, "focus_moved_t", 0.0) + FOCUS_REPORT_LAG_S:
            return False
        f = s.state.get("ax_focus")
        if not isinstance(f, dict) or _report_element(f) is None:
            return False
        after = _cmd_serial(f.get("after_cmd"))
        if after < getattr(s, "focus_moved_serial", 0) or after > s.serial:
            return False
        return self._read_in_another_app()

    def _report_element(self) -> dict | None:
        f = self.executor.s.state.get("ax_focus")
        return _report_element(f) if isinstance(f, dict) else None

    def _focus_read_elsewhere(self) -> bool:
        return self._read_in_another_app()

    def focus_due(self) -> bool:
        """A focus report is on its way and none counts yet: the client
        reports focus (an `ax_focus` came before), the last line sent moved
        focus, and client_focus is None, until FOCUS_SETTLED_S after it ran.
        The last line sent, not s.serial: the dispatcher numbers a line
        (_start_cmd) before it plans it, so s.serial is already that line's."""
        s = self.executor.s
        moved = getattr(s, "focus_moved_serial", 0)
        if not moved or moved != _cmd_serial(getattr(s, "sent_cmd_id", None)) or "ax_focus" not in s.state:
            return False
        if time.monotonic() >= getattr(s, "focus_moved_t", 0.0) + FOCUS_SETTLED_S:
            return False
        return self.client_focus() is None

    async def await_focus(self, limit_s: float = FOCUS_WAIT_S) -> None:
        """Wait, briefly, for the focus report a line needs when one is due.

        Due: the client reports focus (an `ax_focus` came before), the last
        line sent moved focus, and no report counts for it yet (client_focus
        is None). The wait ends when one counts, at the latest when the
        client's settled report should have come (FOCUS_SETTLED_S after that
        line ran, Mac client), and never later than `limit_s` from now (Windows
        and Linux send no settled report). It only delays planning the line:
        the gate then decides on whatever focus is known, as without a wait."""
        if not self.focus_due():
            return
        s = self.executor.s
        sent = getattr(s, "sent_cmd_id", None)
        t0 = time.monotonic()
        deadline = min(getattr(s, "focus_moved_t", 0.0) + FOCUS_SETTLED_S, t0 + limit_s)
        while time.monotonic() < deadline and not self._stopping():
            await asyncio.sleep(0.05)
            if self.client_focus() is not None or getattr(s, "sent_cmd_id", None) != sent:
                break
        self._log("focus_wait", waited_s=round(time.monotonic() - t0, 3), fresh=self.client_focus() is not None)

    def focus_hint(self) -> dict | None:
        """The focused element as the client's last report names it, for the
        planner's "(keyboard focus)" mark on a table row only, never for the
        gate (which uses client_focus): a report read after the last line
        that moved focus finished (`after_cmd` names it or a later line), in
        the app keys go to. Unlike client_focus it does not wait out
        FOCUS_REPORT_LAG_S. Only a report already in hand when the turn is
        planned counts: the brain never waits for one."""
        s = self.executor.s
        f = s.state.get("ax_focus")
        if not isinstance(f, dict) or self._read_in_another_app():
            return None
        after = _cmd_serial(f.get("after_cmd"))
        if after < getattr(s, "focus_moved_serial", 0) or after > s.serial:
            return None
        return _report_element(f)

    async def read_focus_now(self):
        """The keyboard focus read by the client on demand, after the last
        line sent finished (`ax.query` with `focus`, clients with the
        `ax.focus` capability): (element, bundle id keys go to), or None.

        Fail closed: None when the client lacks the capability, nothing was
        sent yet, it does not answer within FOCUS_READ_S nor to one more ask
        within FOCUS_READ_LIMIT_S of the first, the answer names
        another command than the last one sent, it was read in another app
        than the one keys go to (`bundle` against `keys_bundle`, both read
        with it), or, where keys stay with the bound target app (Background,
        Private capture), another app than that one. A password field comes
        back as AXSecureTextField whatever role the client named."""
        s = self.executor.s
        if "ax.focus" not in getattr(s, "capabilities", ()) or self._stopping():
            return None
        sent = getattr(s, "sent_cmd_id", None)
        serial = _cmd_serial(sent)
        if not serial or serial > s.serial:
            return None
        t0 = time.monotonic()
        try:
            f = await s.focus_query(sent, FOCUS_READ_S)
        except Exception:
            f = None
        retried = False
        if f is None and not self._stopping() and getattr(s, "sent_cmd_id", None) == sent:
            # No answer (late, or the client could not read focus yet): ask
            # once more, still about the same line. A line sent meanwhile or
            # a stop ends it; the answer then counts only as the first would.
            left = FOCUS_READ_LIMIT_S - (time.monotonic() - t0)
            if left >= FOCUS_READ_RETRY_MIN_S:
                retried = True
                try:
                    f = await s.focus_query(sent, left)
                except Exception:
                    f = None
        why = _focus_read_refused(f, sent)
        if not why and self.clicks_keep_app() and not _same_app(f.get("keys_bundle"), s.state.get("keys_bundle")):
            why = "not the bound app"
        if not why and getattr(s, "sent_cmd_id", None) != sent:
            why = "a line was sent meanwhile"
        self._log("focus_read", waited_s=round(time.monotonic() - t0, 3), ok=not why, why=why or None, retried=retried)
        if why:
            return None
        el = _report_element(f)
        if f.get("standard_no_default") is True:
            el["standard_no_default"] = True
        if f.get("secure") is True:
            el["role"] = "AXSecureTextField"
        # As the client read it, for its check right before the key goes out
        # (`expect_focus`): it compares its own read, not this cleaned copy.
        self._read_raw = {"role": str(f.get("role") or "")[:128], "title": str(f.get("title") or "")[:256]}
        return el, f["keys_bundle"]

    async def _start_cmd(self, cmd, frame):
        s = self.executor.s
        s.serial += 1
        s.cmd_id = f"c_{s.serial:012d}"
        # Where the line will act, so the overlay can fly there while the gate
        # decides (feedback only: nothing is posted before the gate allows it,
        # and a denied or stopped line never reaches the client).
        preview = target(cmd, frame) if cmd.verb in MUTATING and cmd.verb != "copy" and s.mode != "guide" else None
        if preview:
            await s.emit("computer.safety.started", cmd_id=s.cmd_id, target=preview, frame_seq=frame.seq)
        else:
            await s.emit("computer.safety.started", cmd_id=s.cmd_id)
        return preview

    async def _start_retry(self, cmd, frame) -> None:
        await self._start_cmd(cmd, frame)

    def _task_cmd(self, cmd):
        super()._task_cmd(cmd)
        if cmd.args["op"] in ("activate", "done") and self.tasks.get(cmd.args["id"]) is not None:
            # An accepted activate or done is the task's newest state: an
            # earlier stop or unanswered question no longer describes it
            # (public #3595, from public PR #461).
            s = self.executor.s
            s.stopped.discard(cmd.args["id"])
            s.asked.discard(cmd.args["id"])

    async def _dispatch(self, cmd, timing, frame, assessment=None, plan=None):
        if await self.asks_drive_first(cmd, timing, frame, assessment):
            return
        if cmd.verb == "point" or self.refuses(cmd):
            # Not sent to the client: the pointer lane returns lines, and each
            # one comes back through this method (cmd id, gate, client ack).
            # Guide mode refuses acting lines before they get a command id.
            return await Brain._dispatch(self, cmd, timing, frame, assessment, plan)
        s = self.executor.s
        if (self.interrupted.is_set() or self.killswitch.stopped) and not self._releasing:
            self._not_run(cmd)
            if assessment:
                assessment.cancel()
            return
        if self.refuses_draw(cmd, timing, assessment):
            return  # over a limit or not drawable on this client: no command id, the run goes on
        if self.skips_past_stroke_limit(cmd, timing, assessment):
            return  # past this turn's mouse-drawing limit: no command id, the run goes on next turn
        if self.refuses_long_type(cmd, timing, assessment):
            return  # too long for Windows Drive: no command id, the model splits it next turn
        if self.refuses_link_after_not_found(cmd, timing, assessment):
            return  # Drive: a name not found never turns into a web page or a download
        if not s.local:
            sync_held(self.executor.held, s.state.get("held", []))
        preview = await self._start_cmd(cmd, frame)
        try:
            # The risk check already read the planner's line; from here on
            # the line is what the client runs (a bare domain as its link).
            await super()._dispatch(as_sent(cmd, self.link_front()), timing, frame, assessment, plan)
        finally:
            if preview and s.sent_cmd_id != s.cmd_id:
                # It showed where it would act but never went out (blocked,
                # declined, stale target, repeat guard, stopped): the client
                # takes the overlay back instead of leaving it on that target.
                with suppress(Exception):
                    await s.emit("computer.safety.finished", cmd_id=s.cmd_id, withdrawn=True)
        timing.extra["cmd_id"] = s.cmd_id
        await self.report(timing)
        if timing.extra.get("repeat_skipped") and self._refused_line == cmd.as_written:
            # The app refused this same line last time: skipping it now and
            # taking the `done` after it would end the task as if it had run.
            self._done_summary = None
            self.killswitch.trigger("command failed or denied")
            return
        if timing.extra.get("repeat_skipped") or timing.extra.get("skipped"):
            # The repeat guard skipped it, or a stop landed while it was gated
            # and it was never sent: the stop or interrupt already in force
            # decides what happens next.
            return
        error = timing.extra.get("error")
        if error and (cmd.verb in draw.ALL_DRAW_VERBS or cmd.verb in READS_ITS_FRAME):
            # A drawing the client could not show (over a password field, too
            # many on screen, drawing paused), or an inspect the client failed:
            # the model gets the feedback line, nothing was acted on, the run
            # goes on. Interrupting here dropped the turn's `done` (public #938).
            return
        if error or timing.extra.get("verdict") == "deny":
            self._done_summary = None
            # A previous click may have succeeded. Its screen cannot verify the refused step.
            self._refused_turn = True
            self._refused_line = cmd.as_written
            if (
                self._turn_actions
                and self._turn_actions[-1] == self._action_entry(cmd)
                and self.gate.asked_cmd != s.cmd_id
                and posted_nothing(error, cmd, s)
            ):
                # Trying it again is no repeat. A line the user had to approve
                # still is: on a screen that stays the same they are not asked
                # a third time.
                self._turn_actions.pop()
            self.interrupt("command rejected")
            if timing.extra.get("focus_not_text") and self._count_refusal() < MAX_RECOVERIES:
                # A type line refused because the focus read named a button or
                # another control that takes no text (Brain._refuse_not_text):
                # nothing was typed, the model was told to type into the field
                # by its row, and the next turn tries that (case real-311).
                self._recoveries += 1
            elif (
                not error and floor_unasked(timing.extra.get("deny_reason")) and self._count_refusal() < MAX_RECOVERIES
            ):
                # Floor: a sign-in or payment press the task never mentions.
                # Nothing ran and the rest of the turn is dropped; the planner
                # reads why and plans without it. Past MAX_RECOVERIES refusals
                # in a row the task stops as for any other refused line.
                self._recoveries += 1
                self.feedback.append(f"{cmd.raw} was not run: {FLOOR_UNASKED_NOTE}.")
            elif not error and timing.extra.get("hold_needs_point") and self._count_refusal() < MAX_RECOVERIES:
                # `hold mouse` with no known point, refused by the brain before
                # the gate judged it: the button never went down. The rest of
                # the turn is dropped; the planner reads the brain's feedback
                # (move to the start point, then hold). Past MAX_RECOVERIES
                # refusals in a row the task stops as for any other refused line.
                self._recoveries += 1
            elif held_back(error, s, frame):
                pass  # the next turn waits for the pictures, at most frames_held_max_s
            elif error == "stale_target":
                if not await s.ring.wait_for(lambda f: f.seq > frame.seq, 5):
                    self.killswitch.trigger("no fresh frame")
            elif (why := covered(error, cmd, s)) and self._count_refusal() < MAX_RECOVERIES:
                self._recoveries += 1
                self.feedback.append(why)
                self._refused_may_have_run = in_parts(cmd)
                seen = s.ring.newest()
                if in_parts(cmd) and not await s.ring.wait_for(lambda f: f.seq > seen.seq, 5):
                    self.killswitch.trigger("no fresh frame")
            elif task_mode(self) == "drive" and error_code(error) in DRIVE_RECOVERABLE:
                # Drive: one recovery turn per name not found, never a loop.
                if self._not_found is None and self._count_refusal() < MAX_RECOVERIES:
                    self._not_found = (self._turn_no, cmd.args.get("text", ""))
                    self._guess = did_you_mean(error)
                    self._recoveries += 1
                    self.feedback.append(
                        f"{cmd.raw} did not run (open_not_found): {recoverable(error, task_mode(self))}"
                        + guess_hint(self._guess)
                    )
                else:
                    name = self._not_found[1] if self._not_found else cmd.args["text"]
                    self.killswitch.trigger(not_installed(name, did_you_mean(error) or self._guess))
            elif self.drive_can_ask() and (reason := DRIVE_NEEDS.get(error_code(error))):
                # Background: only Drive can do this step. Ask once for this
                # task; the step is planned again after a yes, never replayed.
                await self.ask_drive(reason, cmd)
            elif self.drive_grant is not None and error_code(error) == "mode_unavailable":
                # The app took Drive back (Stop, Esc twice, a takeover).
                self.drive_end_why = "mode_unavailable"
                self.killswitch.trigger(
                    f"Drive for this task ended before it was done. Left undone: {drive_step(cmd)} and the rest "
                    "of the task."
                )
            elif (hint := recoverable(error, task_mode(self))) and self._count_refusal() < MAX_RECOVERIES:
                # The client refused the line and posted nothing: tell the
                # planner why and let it try another way on the next turn.
                self._recoveries += 1
                if stepped := stepped_focus(error):
                    # A slider or stepper: never "click inside the text field"
                    # (it sent a Clock run to the timer's label field instead).
                    hint = STEPPED_FOCUS_NOT_TYPED
                note = f"{cmd.raw} did not run ({error.split(':')[0]}): {hint}"
                if error.startswith("input_not_focused:"):
                    # Which field had focus instead (role and name, never a value).
                    note += f" The app said: {' '.join(error.split(':', 1)[1].split())[:240]}"
                    if stepped:
                        note += " " + STEPPED_FOCUS_HINT
                elif error.startswith("inside_control:"):
                    # The control the text sits in, role and name (untrusted app text).
                    inside = " ".join(error.split(":", 1)[1].split())[:120]
                    if inside.startswith("could not read"):
                        note += " The app could not read what the text sits in, so it was not clicked."
                    else:
                        note += f" The text is inside: {inside}."
                self.feedback.append(note)
            elif self._repeat_blocked and (why or hint):
                # The repeat guard already skipped a line of this turn, a third
                # copy of the last two: the turn ends as stuck with its reason.
                pass
            else:
                self.killswitch.trigger(
                    timing.extra.get("stop_reason") or refusal_reason(cmd, error, timing.extra.get("deny_reason"))
                )
        elif cmd.verb in ("note", "task"):
            await s.publish_tasks()
        elif cmd.verb in MUTATING:
            if self._turn_no >= 1:
                self._ended_unrefused()
                self._ran_turn_no = self._turn_no  # starts the count over once its turn ends unrefused
            else:
                self._recoveries = 0
            self._refused_line = None
            self._not_found = None  # a line ran: a later name not found gets its own recovery turn
            if self.recording is not None and timing.extra.get("verdict") in ("allow", "confirm"):
                if cmd.args.get("promoted"):
                    self.recording.eligible = False
                else:
                    hit = None
                    if cmd.verb in COORD_VERBS:
                        x, y = ("x1", "y1") if cmd.verb == "drag" else ("x", "y")
                        hit = self._hit(cmd.args[x], cmd.args[y])
                    self.recording.acknowledge(cmd, hit)

    def refuses_link_after_not_found(self, cmd, timing, assessment) -> bool:
        """Drive, after `open "Name"` found no app: until a line runs, an
        `open` of a link (a web search, a site, a download page) is refused
        before it gets a command id, and the task stops with the plain
        reason. The recovery turn is for the app's right name only. When the
        name not found was itself a bare domain ("claude.ai" read as a file
        next to Finder), its own site is what was meant: https to that same
        host stays open, any other link is still refused."""
        if self._not_found is None or task_mode(self) != "drive" or cmd.verb != "open":
            return False
        text = cmd.args.get("text", "")
        link = planner_link(text, self.link_front()) or (text.strip() if SCHEME.match(text.strip()) else None)
        if not link:
            return False
        # planner_link with no front app: a file-like name ("invoice.zip",
        # "main.tf") has no site of its own, only a real bare domain does.
        missed = planner_link(self._not_found[1])
        if missed and _host(missed) == _host(link) and link.startswith("https://"):
            return False
        self._not_run(cmd)
        if assessment is not None:
            assessment.cancel()
        timing.dispatched_t = self.clock.now()
        timing.extra["verdict"] = "deny"
        timing.extra["link_after_not_found"] = True
        self.print(f"  REFUSED {cmd.raw}: a link after no app was found")
        self._log("link_after_not_found")
        self._finish_timing(timing)
        self._done_summary = None
        self._refused_turn = True
        self.interrupt("command rejected")
        self.killswitch.trigger(not_installed(self._not_found[1], self._guess))
        return True

    def refuses_long_type(self, cmd, timing, assessment) -> bool:
        """A Windows Drive `type` line over WINDOWS_DRIVE_TYPE_CHARS is refused
        before it gets a command id or reaches the gate. The rest of the turn
        is skipped (a Return after it must not submit half a text) and the
        model is told to split the line; refused too often in a row, the task
        stops, as for a client refusal."""
        s = self.executor.s
        why = type_too_long(cmd, task_mode(self), s.platform)
        if why is None:
            return False
        self._not_run(cmd)
        if assessment is not None:
            assessment.cancel()
        timing.dispatched_t = self.clock.now()
        timing.extra["verdict"] = "deny"
        timing.extra["type_too_long"] = True
        self.confirmed.append(f"type ({len(cmd.args['text'])} characters) (refused: too long for Windows Drive)")
        self.print(f"  REFUSED type of {len(cmd.args['text'])} characters: over {WINDOWS_DRIVE_TYPE_CHARS}")
        self._log("type_too_long", chars=len(cmd.args["text"]))
        self._finish_timing(timing)
        self._done_summary = None
        self._refused_turn = True
        self.interrupt("command rejected")
        if self._recoveries < MAX_RECOVERIES:
            self._recoveries += 1
            self.feedback.append(why)
        else:
            self.killswitch.trigger(
                f"type ({len(cmd.args['text'])} characters) did not run: too long for Windows Drive"
            )
        return True

    async def model_called(self, *, turn, timing, images):
        """`model.call` for the app's activity log, only to an app that asked
        (`activity.log`): shipped Windows and Linux clients end their session
        on an event they do not know. Counts and names only (activity.py)."""
        s = self.executor.s
        if "activity.log" not in getattr(s, "capabilities", ()) or getattr(s, "local", False):
            return
        name = getattr(self.provider, "name", "")
        if not name or name == "instant":  # instant commands never call a model
            return
        # Ids are given at dispatch, which is over by the end of the turn; a
        # line refused in the brain before it got one is not a sent command.
        cmd_ids = [t.extra["cmd_id"] for t in self.timings if t.turn == turn and t.extra.get("cmd_id")]
        current = getattr(s, "current", None)
        record = activity.model_call(
            source="planner",
            provider_name=name,
            timing=timing,
            images=images,
            task_id=current,
            turn=turn,
            cmd_ids=cmd_ids,
        )
        with suppress(Exception):  # the log never stops a task
            await s.emit("model.call", **record)

    async def report(self, timing):
        cmd_id = timing.extra.get("cmd_id")
        if cmd_id is None:
            # Refused in the brain before it got a command id (a system
            # shortcut in Background mode, guide mode, a drawing past its
            # limit): the client never ran it, so there is nothing to time.
            # Outside dry-run such a line still gets an app-response watcher,
            # and report_updates used to crash the task here (public #1226).
            return
        c = timing.clocks()
        await self.executor.s.emit(
            "clock.report",
            cmd_id=cmd_id,
            obs=c["observation"],
            net=c["transport"],
            inf=c["inference"],
            line=c["line"],
            disp=c["dispatch"],
            app=c["app_response"],
            fb=c["feedback"],
        )

    async def report_updates(self):
        """Re-send clocks that gained app response or feedback since."""
        for t in self.timings:
            if t.app_response_t is not None and t.extra.get("reported") != (
                t.app_response_t,
                t.feedback_t,
            ):
                await self.report(t)
                t.extra["reported"] = (t.app_response_t, t.feedback_t)

    # Drive: the app this task's key lines go to. The session's target app
    # when it has one; else the app in front when the task's first turn
    # started, then the app each open line brought up (opened_app). None: the
    # next fresh report names it (a link or a folder opened, no report yet).
    _key_app: str | None = None
    # After a link or a draft the client did not name the app of (`opened_app`):
    # the app in front before it, which the browser or Mail may not have
    # replaced yet. A report naming it does not give the key app.
    _key_left: str | None = None
    _key_anchored = False
    _keys_refused = False  # the last key line was refused here (_note_focus_moved)
    # The Finder field (FINDER_FIELDS) the last line's result said focus is
    # in, else None: cleared by any line that may move focus without naming a
    # field, and whenever Finder is not in front.
    _finder_field: str | None = None
    # A name typed with its extension ran in the rename field, which had only
    # the part before the extension selected: the field now ends in it twice.
    _rename_doubled = False

    def _note_line_result(self, cmd, res):
        if res.error is not None and res.posted_t is None:
            return  # never posted (refused here or by the client): focus is where it was
        before = self._finder_field
        observed = res.observed if res.error is None and isinstance(res.observed, dict) else {}
        name = observed.get("focus_name")
        if isinstance(name, str) and self.executor.s.state.get("frontmost_bundle") == FINDER_BUNDLE:
            self._finder_field = FINDER_FIELDS.get(name)
        elif loop_mod.moves_focus(cmd) or cmd.verb in ("open", "scroll", "move"):
            self._finder_field = None
        if self._finder_field != "rename":
            self._rename_doubled = False
        elif cmd.verb == "type" and before == "rename":
            # Only a type straight into the field as it opened: after cmd+a
            # (which names no field) the whole name was selected.
            self._rename_doubled = bool(FILE_EXTENSION.search(str(cmd.args.get("text", ""))))

    def _finder_field_refused(self, cmd) -> bool:
        """Drive keys Finder cannot use as meant, refused with feedback:
        copy, cut or paste while a file name is being renamed (the clipboard
        gets the name's text, not the file), Return after a name typed with
        its extension straight into the rename field (the field had only the
        part before the extension selected, so it would commit the extension
        twice), and a path that is not a full one in Go to Folder. Only while Finder is in
        front; a fresh focus report of a plain text field in Finder also
        counts as renaming for copy and paste, unless the last named field
        was Go to Folder's."""
        s = self.executor.s
        if s.state.get("frontmost_bundle") != FINDER_BUNDLE:
            self._finder_field = None
            return False
        field = self._finder_field
        why = None
        keys = frozenset(cmd.args.get("keys", ())) if cmd.verb == "press" else frozenset()
        if keys in FINDER_CLIP_KEYS:
            focus = s.state.get("ax_focus")
            text_focus = isinstance(focus, dict) and focus.get("role") == "AXTextField"
            if field == "rename" or (text_focus and field != "path" and self.fresh_front() is not None):
                why = FINDER_RENAME_CLIP
        elif keys in RETURN_KEYS and field == "rename" and self._rename_doubled:
            # The name typed with its extension went in after the part the
            # field had selected: Return would commit "name.txt.txt".
            why = FINDER_RENAME_EXTENSION
        elif keys == SELECT_ALL_KEYS and field is None and self._finder_file_view_focused():
            # In a task that names or renames something, the planner means
            # the name's text; a fresh report says the file view has focus.
            task = str(getattr(self, "task", "") or "")
            if NAME_TASK.search(task) and not MANY_FILES_TASK.search(task):
                why = FINDER_SELECT_ALL_FILES
        elif (
            cmd.verb == "type" and field == "path" and not str(cmd.args.get("text", "")).lstrip().startswith(("/", "~"))
        ):
            why = FINDER_PATH_RELATIVE
        if why is None:
            return False
        # The field kind and the verb only: never the typed text.
        self._log("finder_field_refused", verb=cmd.verb, field=field or "text")
        self.feedback.append(why.format(line=cmd.raw))
        self._keys_refused = True  # never posted: focus did not move (_note_focus_moved)
        return True

    def _finder_file_view_focused(self) -> bool:
        """A fresh focus report (read after the last line that may move
        focus) is Finder's file view. A stale or missing one: False."""
        focus = self.executor.s.state.get("ax_focus")
        if not isinstance(focus, dict) or focus.get("role") not in FINDER_FILE_VIEW_ROLES:
            return False
        return self.fresh_front() is not None

    def fresh_front(self):
        """The front app the client reported after the last line that moved
        focus ran, else None. A report's `ax_focus.after_cmd` names the last
        line the client had run when it read the screen: at or past that
        line, the report is fresh (it can arrive just before that line's
        result). A report without one counts only when it arrived after that
        line's result. With a target app the client names only the target,
        and None means another app is in front."""
        s = self.executor.s
        name = s.state.get("frontmost_app")
        if not isinstance(name, str):
            return None
        focus = s.state.get("ax_focus")
        after = focus.get("after_cmd") if isinstance(focus, dict) else None
        if after is not None:
            serial = _cmd_serial(after)
            if serial < getattr(s, "focus_moved_serial", 0) or serial > s.serial:
                return None
        elif getattr(s, "state_t", 0.0) <= getattr(s, "focus_moved_t", 0.0):
            return None
        return name

    def _key_app_opened(self, result):
        if task_mode(self) != "drive":
            return
        left, self._key_left = self._key_app, None
        if result.opened_app:
            self._key_app = result.opened_app
        elif result.opened_kind in ("url", "draft"):
            # Handed to a browser or Mail the client could not name: it can
            # come forward after the client's next report, which then still
            # names the app the task was in. Keys wait for another app.
            self._key_app, self._key_left = None, left
        elif result.opened_kind == "app":
            # A cold launch: the client names the opened app only once it is
            # in the running list, which lags just after a launch. Expect the
            # name asked for (a case-blind match); the first fresh report
            # that names it gives its real name.
            self._key_app = _clean_text(result.command.args.get("text", ""))[:80] or None
        else:
            self._key_app = None  # a folder: the next fresh report names the app

    def _key_app_kept(self, app):
        """An `open "App"` was skipped because App is already in front: the
        planner meant App, so key lines now expect App. multi-005 (a test
        run): open "Notes" left Safari in front, a cmd+c was refused with
        "write open Safari", that open was skipped as already in front, and
        the keys still expected Notes for three turns. Only where keys follow
        the opens (Drive, no target app). This names what key lines expect,
        never where they go: each still runs only when a fresh report names
        that app in front (keys_elsewhere)."""
        if task_mode(self) != "drive" or self.executor.s.target_app or not isinstance(app, str):
            return
        app = _clean_text(app)[:80]
        if app:
            self._key_app, self._key_left = app, None

    async def keys_elsewhere(self, cmd) -> bool:
        """Drive: a press, type or key hold goes to the app in front. True
        (refuse the line, as a stale target) unless a fresh client report names
        the app this task types into. A late report is waited for, up to
        FOCUS_REPORT_LAG_S, as a stale element press waits for its frame.
        Only clients that report the front app (the Mac app): Windows and
        Linux send no front app, and their lines run as before. A release
        always runs."""
        s = self.executor.s
        self._keys_refused = False  # asked for every line sent: only this line's refusal counts
        keys = (
            cmd.verb in ("type", "press")
            or (cmd.verb == "el_type" and cmd.args.get("promoted"))
            or (cmd.verb == "hold" and cmd.args.get("key") != "mouse")
        )
        if (
            not keys
            or task_mode(self) != "drive"
            or getattr(s, "platform", None) in ("windows", "linux")
            or "frontmost_app" not in s.state
        ):
            return False
        expected = s.target_app or self._key_app
        t0 = time.monotonic()
        deadline = t0 + FOCUS_REPORT_LAG_S
        while True:
            front = self.fresh_front()
            left = self._key_left if expected is None else None
            if (
                front is not None
                and (expected is None or front.casefold() == expected.casefold())
                and not (left and front.casefold() == left.casefold())
            ):
                if not s.target_app:
                    self._key_app, self._key_left = front, None
                # App names and the verb only: never the line (typed text).
                self._log(
                    "keys_front",
                    verb=cmd.verb,
                    expected=expected,
                    front=front,
                    waited_s=round(time.monotonic() - t0, 3),
                )
                return self._finder_field_refused(cmd)
            if time.monotonic() >= deadline or self._stopping():
                break
            await asyncio.sleep(0.05)
        name = s.state.get("frontmost_app")
        shown = _clean_text(name)[:80] if isinstance(name, str) else ""  # the client's text, for the planner only
        self._log("keys_front", verb=cmd.verb, expected=expected, front=front, reported=shown, refused=True)
        self._keys_refused = True
        expected = _clean_text(expected)[:80] if expected else ""
        if expected and shown and shown.casefold() != expected.casefold():
            self.feedback.append(
                f"{cmd.raw} did not run: {shown} is in front, not {expected}, so its keys would have gone to "
                f'{shown}. Write open "{expected}" to go back first, or open "{shown}" if that is the app you need.'
            )
        elif self._key_left and shown and shown.casefold() == self._key_left.casefold():
            self.feedback.append(
                f"{cmd.raw} did not run: {shown} is still in front, and the app the link opened in has not come "
                "forward yet. Look at the screen, and open the app you mean before typing."
            )
        else:
            self.feedback.append(
                f"{cmd.raw} did not run: the app in front is not known yet. Look at the screen, and open the "
                "app you mean before typing."
            )
        return True

    async def _turn(self, turn):
        if not self._key_anchored:
            # The app the first turn plans for: the fresh report, else the
            # last one the client sent (what the planner's screen shows).
            # Never left to the first report after the task's own input, which
            # may already name an app that took focus meanwhile.
            self._key_anchored = True
            name = self.executor.s.state.get("frontmost_app")
            self._key_app = self.fresh_front() or (name if isinstance(name, str) else None)
        sink = self.executor
        if isinstance(sink, WireSink) and sink.quiet and sink.held_says:
            # Another turn starts, so the last one's say lines were narration:
            # never shown. Only the last turn's lines can be the run's question
            # or blocker (_show_needed). The planner is told nothing about it.
            self._log("say_quiet", before_turn=turn, held=len(sink.held_says))
            sink.held_says = []
        result = await super()._turn(turn)
        await self.report_updates()
        return result

    async def run(self, task, **kw):
        sink = self.executor
        # Not held: Guide (it answers in writing), a question's answer, and
        # the Demo model, whose say line is the first run's own disclosure
        # ("This is a dry run ... post nothing").
        quiet = (
            isinstance(sink, WireSink)
            and not self.cfg.guide
            and not question_task(task)
            and not demo_planner(sink.provider)
        )
        # A new brain owns each follow-up. Record the dependency before
        # awaiting the planner, so cancellation cannot erase an unfinished save.
        session = sink.s if isinstance(sink, WireSink) and not self.cfg.dry_run and not self.cfg.guide else None
        if session is not None:
            self.unfinished_revision = done_state.revision_dependency(session.revision_pending, task)
            session.revision_pending = self.unfinished_revision or done_proof.revision_task(task)
        if quiet:
            sink.quiet, sink.held_says = True, []
        try:
            result = await super().run(task, **kw)
            if session is not None and result.status == "done" and session.planning is self:
                session.revision_pending = False
        finally:
            if quiet:
                sink.quiet = False
        if quiet:
            await self._show_needed(result)
        await self.report_updates()
        return result

    async def _show_needed(self, result) -> None:
        """The held say lines the user must read, once the run has ended:
        all of an ask (the run needs the user), the last one of a blocker
        (stuck, out of turns or time, an error), and on done only when the
        run did nothing else (it answered). A stop, an unverified done, or a
        done after the work shows none: the task ended, nothing to add."""
        sink = self.executor
        held, sink.held_says = sink.held_says, []
        if result.status == "asked":
            shown = held
        elif result.status in QUIET_BLOCKED:
            shown = held[-1:]
        elif result.status == "done" and not self._ran_action and not self._answered:
            shown = held
        else:
            shown = []
        for text in shown:
            await sink.s.emit("say", text=text)
        if held:
            self._log("say_quiet", status=result.status, held=len(held), shown=len(shown))

    async def raw(self, lines, untasked=True, *, frame=None, check=None):
        """Run command lines the caller wrote (MCP act, Live act, Insert,
        Instant) through the gate and the client. `untasked`: no task text
        stands behind them, so a pixel line on no known element asks when the
        offline check scores it (gate.assess); Instant passes False, the
        user's own spoken command at their pointer. `frame`: the frame the
        lines were mapped on (Instant's pointer), else the newest. `check`:
        called with the element table the lines were parsed with, before any
        line runs; it raises to send none of them (an instant named press
        whose control the table no longer names alone)."""
        if frame is None:
            frame = self.ring.newest()
        if not frame or not lines:
            raise ValueError("need a frame and at least one command")
        if any(not isinstance(line, str) for line in lines):
            # A batch is text. Refuse a number or a null here, where the caller
            # can see which of its lines was not a string, instead of letting the
            # line parser fail with an AttributeError deep in the call.
            raise ValueError("invalid command batch: every line must be a string")
        if len(lines) > MAX_ACT_LINES:
            # Refused before any line is parsed or posted: running only the first
            # few and reporting on them would make the caller retry the batch and
            # repeat what already ran.
            raise ValueError(
                f"invalid command batch: {len(lines)} lines; one act call takes at most {MAX_ACT_LINES} and none ran"
            )
        # The table read for this frame, as a planner turn waits for it
        # (BrainLoop._turn): the client sends it just after the frame.
        table = await self.elements.wait_for(frame.seq, frame.width, frame.height) if self.elements else None
        if check is not None:
            check(table)
        commands = [parse_line(line, width=frame.width, height=frame.height, elements=table) for line in lines]
        if any(not isinstance(c, Command) or "\n" in line or "\r" in line for c, line in zip(commands, lines)):
            raise ValueError("invalid command batch")
        self.task = "Direct commands"
        self._step_start_t = self.clock.now()  # a `wait` in this batch counts from its own lines
        # The gate names what a pixel click lands on from this table (a
        # password field, a Pay button), as in a model turn.
        self.table, self._table_for = table, frame.seq
        # Keys an earlier act holds down turn these lines into chords, as in a turn.
        self._planned_held = set(self.gate.held)
        # A direct batch never read the app at a turn start: its lines keep it
        # unknown, as on main (no later reading in _plan).
        self._plan_app_lost = True
        # No task text stands behind these lines (gate.assess, `untasked`);
        # cleared when the batch ends.
        self.gate.untasked = untasked
        # untasked=False is Instant: the user's own command at their pointer
        # (UNNAMED_POINT does not ask it); cleared when the batch ends.
        self._user_pointed = not untasked
        with self.acting():
            try:
                for i, cmd in enumerate(commands, 1):
                    if self.elements:
                        # The gate names what a pixel click lands on from this
                        # table (`_plan`, then the name and dialog floors). A
                        # direct command has no task words for the offline
                        # decider to score, so without it a click on Send ran
                        # as an ordinary click (public #1573). Each line reads
                        # the table for the newest frame: an earlier line of
                        # the batch may have opened a dialog.
                        newest = self.ring.newest() or frame
                        self.table = await self.elements.wait_for(newest.seq, frame.width, frame.height)
                        self._table_for = newest.seq
                    t = self.clock.now()
                    # The whole batch is known. `i` counts from 1, so
                    # commands[i:] is every line after this one.
                    self._lines_after = lambda i=i: list(commands[i:])
                    await self._dispatch(cmd, ActionTiming(1, i, cmd.raw, frame.t, t, t, t, t), frame)
                    last = self.timings[-1].extra
                    if self.interrupted.is_set() or last["verdict"] == "deny" and not last.get("soft"):
                        break
            finally:
                self._lines_after = loop_mod.no_remaining_lines
                # MCP act, Live act and Insert end here, and the caller then goes
                # back to Listening: never leave the mouse button down.
                await self._let_go_bounded("direct commands ended")
                self.gate.untasked = False
                self._user_pointed = False
        return self.confirmed

    async def _release_after_stalled_move(self):
        """The move back stalled: send `release mouse` without waiting for
        its acknowledgement. The client runs lines in order, so the button
        goes up after the move, where it went down."""
        s = self.executor.s
        frame = self.ring.newest()
        if s.local or frame is None:
            return
        s.serial += 1
        s.cmd_id = f"c_{s.serial:012d}"
        item = dict(
            cmd_id=s.cmd_id, line="release mouse", seq=frame.seq, frame_seq=frame.seq, mode=self.executor.item_mode()
        )
        if self.executor.drive_task is not None:
            item["task_id"] = self.executor.drive_task[0]
        await s.emit("computer.commands", cmds=[item])
        s.sent_cmd_id = s.cmd_id  # sent: a report from before it is not fresh (plan_app_now)
