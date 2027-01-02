"""Live input injection on Windows via SendInput (ctypes, no new dependencies).

Every event carries OUR_TAG in dwExtraInfo so the low-level input hook can
tell agent input from real user input, like kCGEventSourceUserData on macOS.
"""

from __future__ import annotations

import ctypes
import re
import time
from ctypes import wintypes

from .._win32 import OUR_TAG, ensure_dpi_aware
from .events import OSEvent, _clusters

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x1000
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004

WHEEL_DELTA = 120

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


def _mouse_input(flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_MOUSE
    inp.mi = MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, OUR_TAG)
    return inp


def _key_input(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    inp.ki = KEYBDINPUT(vk, scan, flags, 0, OUR_TAG)
    return inp


def normalize_absolute(x: float, y: float, left: int, top: int, width: int, height: int) -> tuple[int, int]:
    """Virtual-screen pixel -> SendInput ABSOLUTE 0..65535 coordinates."""

    def axis(value: float, origin: int, span: int) -> int:
        if span <= 1:
            return 0
        scaled = round((value - origin) * 65535 / (span - 1))
        return max(0, min(65535, int(scaled)))

    return axis(x, left, width), axis(y, top, height)


# Pause between typed characters, each in its own SendInput call. The value the
# Windows client measured exact in 30 of 30 runs on Windows 11 Notepad
# (clients/windows/src/keys.rs TYPE_GAP_MS, public #939).
TYPE_GAP_S = 0.015

# Canonical key names from act/keys.py -> Windows virtual-key codes.
VK_NAMES: dict[str, int] = {}
for _ch in "abcdefghijklmnopqrstuvwxyz":
    VK_NAMES[_ch] = ord(_ch.upper())
for _ch in "0123456789":
    VK_NAMES[_ch] = ord(_ch)
VK_NAMES.update(
    {
        "=": 0xBB,
        "+": 0xBB,
        "-": 0xBD,
        "[": 0xDB,
        "]": 0xDD,
        "'": 0xDE,
        ";": 0xBA,
        "\\": 0xDC,
        ",": 0xBC,
        "/": 0xBF,
        ".": 0xBE,
        "`": 0xC0,
        "return": 0x0D,
        "tab": 0x09,
        "space": 0x20,
        "delete": 0x08,
        "escape": 0x1B,
        "forwarddelete": 0x2E,
        "home": 0x24,
        "end": 0x23,
        "pageup": 0x21,
        "pagedown": 0x22,
        "left": 0x25,
        "up": 0x26,
        "right": 0x27,
        "down": 0x28,
        "help": 0x2F,
        "capslock": 0x14,
        "f1": 0x70,
        "f2": 0x71,
        "f3": 0x72,
        "f4": 0x73,
        "f5": 0x74,
        "f6": 0x75,
        "f7": 0x76,
        "f8": 0x77,
        "f9": 0x78,
        "f10": 0x79,
        "f11": 0x7A,
        "f12": 0x7B,
        "volumeup": 0xAF,
        "volumedown": 0xAE,
        "mute": 0xAD,
        # Meta/Super is called cmd in the shared grammar; option is Alt.
        "cmd": 0x5B,
        "shift": 0xA0,
        "option": 0xA4,
        "control": 0xA2,
        "rightcmd": 0x5C,
        "rightshift": 0xA1,
        "rightoption": 0xA5,
        "rightcontrol": 0xA3,
    }
)

EXTENDED_VKS = frozenset(
    {0x2D, 0x2E, 0x24, 0x23, 0x21, 0x22, 0x25, 0x26, 0x27, 0x28, 0x90, 0x2C, 0x91, 0x5B, 0x5C, 0xA3, 0xA5}
)

# Modifier virtual keys a key_down can leave held (left/right Shift, Ctrl, Alt, Win).
MODIFIER_VKS = frozenset({0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0x5B, 0x5C})
# Generic Shift, Ctrl, Alt and the two Win keys, read from the live OS state.
LIVE_MODIFIER_VKS = (0x10, 0x11, 0x12, 0x5B, 0x5C)
VK_SHIFT = 0x10
MAPVK_VK_TO_VSC = 0
MAPVK_VK_TO_CHAR = 2
# ToUnicodeEx wFlags bit 2: do not change the keyboard state (Windows 10 1607+),
# so probing a dead key does not arm it.
TOUNICODE_KEEP_STATE = 0x0004
# Primary languages whose layouts usually run an IME: Chinese, Japanese, Korean.
CJK_PRIMARY_LANGS = frozenset({0x04, 0x11, 0x12})

BUTTON_DOWN = {"left": MOUSEEVENTF_LEFTDOWN, "right": MOUSEEVENTF_RIGHTDOWN, "middle": MOUSEEVENTF_MIDDLEDOWN}
BUTTON_UP = {"left": MOUSEEVENTF_LEFTUP, "right": MOUSEEVENTF_RIGHTUP, "middle": MOUSEEVENTF_MIDDLEUP}


def virtual_key(key: str | None) -> int:
    vk = VK_NAMES.get(key or "")
    if vk is None:
        raise ValueError(f"unavailable key on Windows: {key!r}")
    return vk


# A line break or tab is always its own press: _clusters would glue one onto
# a joiner before it or a combining mark after it.
_KEY_BREAKS = re.compile(r"([\n\r\t])")


def typing_clusters(text: str) -> list[str]:
    """What one SendInput call types each: a whole grapheme cluster (ZWJ
    emoji, flag, skin tone, keycap, accented letter; events._clusters), or a
    lone line break or tab (public #3609, #3626)."""
    out: list[str] = []
    for part in _KEY_BREAKS.split(text):
        if part in ("\n", "\r", "\t"):
            out.append(part)
        elif part:
            out.extend(_clusters(part))
    return out


class WindowsBackend:
    name = "sendinput"
    # The longest `type` line it takes: one character per TYPE_GAP_S makes
    # 1,000 characters about 15 s, the Windows client's limit
    # (server/dispatch.py WINDOWS_DRIVE_TYPE_CHARS). Executor refuses longer.
    max_type_chars = 1_000

    def __init__(self) -> None:
        ensure_dpi_aware()
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        self._user32.SendInput.restype = wintypes.UINT
        self._user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
        self._user32.MapVirtualKeyW.restype = wintypes.UINT
        self._user32.MapVirtualKeyExW.argtypes = [wintypes.UINT, wintypes.UINT, wintypes.HKL]
        self._user32.MapVirtualKeyExW.restype = wintypes.UINT
        self._user32.GetForegroundWindow.argtypes = []
        self._user32.GetForegroundWindow.restype = wintypes.HWND
        self._user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self._user32.GetWindowThreadProcessId.restype = wintypes.DWORD
        self._user32.GetKeyboardLayout.argtypes = [wintypes.DWORD]
        self._user32.GetKeyboardLayout.restype = wintypes.HKL
        self._user32.VkKeyScanExW.argtypes = [wintypes.WCHAR, wintypes.HKL]
        self._user32.VkKeyScanExW.restype = ctypes.c_short
        self._user32.GetKeyState.argtypes = [ctypes.c_int]
        self._user32.GetKeyState.restype = ctypes.c_short
        self._user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self._user32.GetAsyncKeyState.restype = ctypes.c_short
        self._user32.ToUnicodeEx.argtypes = [
            wintypes.UINT,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_ubyte),
            wintypes.LPWSTR,
            ctypes.c_int,
            wintypes.UINT,
            wintypes.HKL,
        ]
        self._user32.ToUnicodeEx.restype = ctypes.c_int
        self._held_vks: set[int] = set()

    def _dispatch(self, inputs: list[INPUT]) -> None:
        if not inputs:
            return
        array = (INPUT * len(inputs))(*inputs)
        sent = self._user32.SendInput(len(inputs), array, ctypes.sizeof(INPUT))
        if sent != len(inputs):
            err = ctypes.get_last_error()
            raise OSError(
                err or 1,
                f"SendInput failed ({sent}/{len(inputs)} events); the target window may be elevated (UIPI)",
            )

    def _virtual_screen(self) -> tuple[int, int, int, int]:
        metrics = self._user32.GetSystemMetrics
        return (
            metrics(SM_XVIRTUALSCREEN),
            metrics(SM_YVIRTUALSCREEN),
            metrics(SM_CXVIRTUALSCREEN),
            metrics(SM_CYVIRTUALSCREEN),
        )

    def _move_inputs(self, x: float, y: float) -> list[INPUT]:
        left, top, width, height = self._virtual_screen()
        nx, ny = normalize_absolute(x, y, left, top, width, height)
        return [_mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, nx, ny)]

    def _vk_inputs(self, vk: int, up: bool) -> list[INPUT]:
        scan = int(self._user32.MapVirtualKeyW(vk, 0)) & 0xFF  # MAPVK_VK_TO_VSC
        flags = KEYEVENTF_KEYUP if up else 0
        if vk in EXTENDED_VKS:
            flags |= KEYEVENTF_EXTENDEDKEY
        return [_key_input(vk=vk, scan=scan, flags=flags)]

    def _foreground_hkl(self) -> int | None:
        """The keyboard layout of the foreground window's thread, or None."""
        get_fg = getattr(self._user32, "GetForegroundWindow", None)
        get_tid = getattr(self._user32, "GetWindowThreadProcessId", None)
        get_hkl = getattr(self._user32, "GetKeyboardLayout", None)
        if not (get_fg and get_tid and get_hkl):
            return None
        hwnd = get_fg()
        tid = get_tid(hwnd, None) if hwnd else 0
        hkl = get_hkl(tid)
        return int(hkl) if hkl else None

    def _caps_lock_on(self) -> bool:
        get_key_state = getattr(self._user32, "GetKeyState", None)
        if get_key_state is None:
            return False
        return bool(int(get_key_state(VK_NAMES["capslock"])) & 1)

    def _modifier_held(self, e: OSEvent) -> bool:
        """True when any modifier is down: held by this agent (the event's flags
        or a key_down this backend sent) or by the user (live OS state)."""
        if e.flags or getattr(self, "_held_vks", None):
            return True
        get_async = getattr(self._user32, "GetAsyncKeyState", None)
        if get_async is None:
            return False
        return any(int(get_async(vk)) & 0x8000 for vk in LIVE_MODIFIER_VKS)

    @staticmethod
    def _ime_layout(hkl: int) -> bool:
        """A CJK layout (e.g. Microsoft Pinyin 0x08040804) or an IME HKL
        (high nibble 0xE): real key events would start a composition."""
        return (hkl & 0x3FF) in CJK_PRIMARY_LANGS or (hkl >> 28) & 0xF == 0xE

    def _dead_key(self, vk: int, shift_state: int, hkl: int) -> bool:
        """True when vk (with Shift if shift_state says so) is a dead key on hkl.
        VkKeyScanExW returns a plain code for dead keys (Spanish ´ ` ^ ¨,
        US-International ` ^ ~ ' "), so ask ToUnicodeEx, which returns < 0 for
        one, with wFlags 0x0004 so the probe leaves the dead-key state alone.
        MapVirtualKeyExW's high bit is a second check for unshifted dead keys.
        If neither call is available, treat the key as dead: the UTF-16 path
        is always safe."""
        to_unicode = getattr(self._user32, "ToUnicodeEx", None)
        map_ex = getattr(self._user32, "MapVirtualKeyExW", None)
        if to_unicode is None or map_ex is None:
            return True
        if not shift_state and int(map_ex(vk, MAPVK_VK_TO_CHAR, hkl)) & 0x80000000:
            return True
        scan = int(map_ex(vk, MAPVK_VK_TO_VSC, hkl)) & 0xFF
        state = (ctypes.c_ubyte * 256)()
        if shift_state & 1:
            state[VK_SHIFT] = 0x80
            state[VK_NAMES["shift"]] = 0x80
        buf = ctypes.create_unicode_buffer(8)
        return int(to_unicode(vk, scan, state, buf, len(buf), TOUNICODE_KEEP_STATE, hkl)) < 0

    def _real_key_inputs(self, ch: str, hkl: int | None) -> list[INPUT] | None:
        """Real virtual-key events for ch, or None to type it as UTF-16 units.
        Windows 11 Notepad coalesces queued VK_PACKET (KEYEVENTF_UNICODE)
        records into the latest character when its UI thread stalls, and real
        key events do not (public #2493, #3566). Only a plain or Shift
        character on a non-IME layout takes this path."""
        vk_scan = getattr(self._user32, "VkKeyScanExW", None)
        if hkl is None or vk_scan is None or len(ch) != 1:
            return None
        code = ord(ch)
        # Control characters ("\b", "\x1b", DEL) would press a real Backspace
        # or Escape; non-BMP characters have no virtual key.
        if code < 0x20 or code == 0x7F or code > 0xFFFF or self._ime_layout(hkl):
            return None
        res = int(vk_scan(ch, hkl))
        if res == -1:
            return None
        vk = res & 0xFF
        shift_state = (res >> 8) & 0xFF
        # AltGr (Ctrl+Alt) and Ctrl characters would send synthetic Ctrl and Alt,
        # which trigger application shortcuts.
        if shift_state not in (0, 1) or self._dead_key(vk, shift_state, hkl):
            return None
        inputs: list[INPUT] = []
        if shift_state:
            inputs += self._vk_inputs(VK_NAMES["shift"], up=False)
        inputs += self._vk_inputs(vk, up=False) + self._vk_inputs(vk, up=True)
        if shift_state:
            inputs += self._vk_inputs(VK_NAMES["shift"], up=True)
        return inputs

    def post(self, e: OSEvent) -> None:
        if e.kind == "sleep":
            time.sleep(e.ms / 1000.0)
            return
        if e.kind in {"mouse_move", "mouse_drag", "mouse_down", "mouse_up", "scroll"}:
            inputs: list[INPUT] = []
            # Mouse down/up and scroll act at the cursor: position it first when
            # the event carries coordinates, matching QuartzBackend's placement.
            if e.x is not None and e.y is not None:
                inputs += self._move_inputs(e.x, e.y)
            if e.kind == "mouse_down":
                if e.button not in BUTTON_DOWN:
                    raise ValueError(f"unknown mouse button {e.button!r}")
                inputs.append(_mouse_input(BUTTON_DOWN[e.button]))
            elif e.kind == "mouse_up":
                if e.button not in BUTTON_UP:
                    raise ValueError(f"unknown mouse button {e.button!r}")
                inputs.append(_mouse_input(BUTTON_UP[e.button]))
            elif e.kind == "scroll":
                # OSEvent scroll deltas are CGEvent line units: vertical negative
                # = down (Windows wheel negative = down), horizontal positive =
                # left (Windows HWHEEL positive = right).
                if e.dy:
                    inputs.append(_mouse_input(MOUSEEVENTF_WHEEL, data=e.dy * WHEEL_DELTA))
                if e.dx:
                    inputs.append(_mouse_input(MOUSEEVENTF_HWHEEL, data=-e.dx * WHEEL_DELTA))
            self._dispatch(inputs)
            return
        if e.kind in {"key_down", "key_up"}:
            vk = virtual_key(e.key)
            self._dispatch(self._vk_inputs(vk, up=e.kind == "key_up"))
            if vk in MODIFIER_VKS:
                held = self.__dict__.setdefault("_held_vks", set())
                if e.kind == "key_down":
                    held.add(vk)
                else:
                    held.discard(vk)
            return
        if e.kind == "unicode":
            # Line breaks and tabs go as VK_RETURN / VK_TAB: most Windows controls
            # ignore a KEYEVENTF_UNICODE LF or TAB. Everything else is UTF-16 units.
            # One character per SendInput call, TYPE_GAP_S apart (public #1260, as
            # the Windows client since public #939): one burst of KEYEVENTF_UNICODE
            # records dropped and repeated characters in Windows 11 Notepad while
            # SendInput accepted every record. A grapheme cluster of several code
            # points (ZWJ emoji, flag, skin tone, combining accent) stays in one
            # call, as a surrogate pair does (public #3609, #3626); it never takes
            # the real-key path, which needs a single BMP character.
            # Plain and Shift characters go as real virtual keys where that is
            # safe (_real_key_inputs); never with Caps Lock on, which would
            # invert letter case, nor while any modifier is held.
            text = (e.text or "").replace("\r\n", "\n")
            hkl = None if self._caps_lock_on() else self._foreground_hkl()
            for n, cluster in enumerate(typing_clusters(text)):
                if n:
                    time.sleep(TYPE_GAP_S)
                inputs = []
                vk = VK_NAMES["return"] if cluster in ("\n", "\r") else VK_NAMES["tab"] if cluster == "\t" else None
                if vk is not None:
                    inputs.extend(self._vk_inputs(vk, up=False))
                    inputs.extend(self._vk_inputs(vk, up=True))
                elif hkl is not None and not self._modifier_held(e) and (real := self._real_key_inputs(cluster, hkl)):
                    inputs = real
                else:
                    units = cluster.encode("utf-16-le")
                    for i in range(0, len(units), 2):
                        code_unit = units[i] | (units[i + 1] << 8)
                        inputs.append(_key_input(scan=code_unit, flags=KEYEVENTF_UNICODE))
                        inputs.append(_key_input(scan=code_unit, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
                self._dispatch(inputs)
            if text:
                time.sleep(0.004)
            return
        raise ValueError(f"unknown event kind {e.kind}")
