"""System session and power items: lock, sleep, log out, restart, shut down
and force quit.

Each one ends or freezes the session the user is watching, or kills an app
with whatever it had unsaved, and none of them can be undone from inside
Freefall. A planner line that would trigger one (a click or AX press on the
Apple menu's Lock Screen, Windows' Start menu Sign out, a menu pick of
Restart, the Force Quit window's Force Quit button, or a key chord such as
Control+Cmd+Q) runs only when the user's own request names that action, and
then only after the user says yes (SafetyGate.system_check):

- the request does not name it: refused, nothing is pressed, and the
  planner is told why;
- the request names it ("lock my screen"): asks once, in every mode and
  with confirmations off. A yes runs it; nothing else does.

The request is the user's own task text, never screen text or planner text.

Element items match by AX identifier or action selector (Lock Screen is
`_lockScreenRequested:`) anywhere, and by title, the whole title, in every
language the app ships (audio/languages.py), but only in a system context:
the Apple menu, the system's own windows (the Force Quit window, the
shut-down and log-out dialogs, the Dock, Control Center), and the Windows
and Linux shells and session menus (system_context). A Restart button in a
web game or Keynote's Arrange > Lock is the app's own and runs as before.
Titles are matched on the readings the risk check uses (case folded,
compatibility forms folded, marks stripped), so the Latin patterns below are
written without accents. Fields, cells and plain text never match by title:
only what can be pressed.
"""

from __future__ import annotations

import re

from ..decide.local import normalize, readings

# What each action does, as the planner and the confirmation read it.
EFFECTS = {
    "log out": "logs the user out",
    "lock": "locks the screen",
    "sleep": "puts the computer to sleep",
    "restart": "restarts the computer",
    "shut down": "shuts the computer down",
    "force quit": "force quits an app",
}
SYSTEM_ACTIONS = tuple(EFFECTS)

# Element kinds whose title never names a system item (gate._kind).
NOT_PRESSED = {"cell", "text", "field"}


def _compile(parts: dict[str, list[str]], whole: bool) -> dict[str, re.Pattern]:
    # The pattern text goes through the same normalization as the text it
    # is matched on: NFKC splits a few Devanagari letters (फ़, ड़) into a
    # letter and a mark, and folds "…" to "...".
    out = {}
    for action, alts in parts.items():
        body = "|".join(normalize(a) for a in alts)
        out[action] = re.compile(rf"(?:{body})" if whole else body)
    return out


# Whole titles (after trailing dots, ellipses and quotes are trimmed).
# `.+` stands for a user name ("Log Out Jane Appleseed…").
_TITLES = {
    "log out": [
        r"log ?out(?: .+)?",
        r"log ?off",
        r"(?:.+ )?abmelden",  # de
        r"fermer la session(?: de .+)?",
        r"se deconnecter",
        r"deconnexion",  # fr
        r"cerrar (?:la )?sesion(?: de .+)?",  # es
        r"(?:encerrar|terminar) (?:a )?sessao(?: de .+)?",
        r"sair da sessao",  # pt
        r"logout(?: (?:di|da) .+)?",
        r"esci dall'account",
        r"disconnetti",  # it
        r"log (?:.+ )?uit",
        r"afmelden",  # nl
        r"wyloguj(?: sie)?(?::? .+)?",  # pl
        r"(?:.+ )?oturumu(?:nu)? kapat",
        r"c[iı]k[iı]s yap",  # tr
        r"завершить сеанс(?: .+)?",
        r"выйти из системы",
        r"выход из системы",  # ru
        r"вийти з системи",
        r"вийти з облікового запису(?: .+)?",
        r"вийти: .+",
        r"завершити сеанс(?: .+)?",  # uk
        r"تسجيل (?:ال)?خروج(?: .+)?",  # ar
        r"(?:.+ )?लॉग आउट(?: करें)?",
        r"साइन आउट(?: करें)?",  # hi
        r"退出登录.*",
        r"注销.*",
        r"登出.*",
        r"註銷.*",  # zh
        r".*をログアウト",
        r"ログアウト",
        r"サインアウト",  # ja
        r"(?:.+ )?로그아웃",  # ko
    ],
    "lock": [
        r"lock(?: (?:the )?(?:screen|computer|pc))?",
        r"(?:bildschirm )?sperren",  # de
        r"verrouiller(?: l'ecran)?",  # fr
        r"bloquear(?: (?:la |a |o )?(?:pantalla|tela|ecra))?",  # es, pt
        r"blocca(?: schermo)?",  # it
        r"vergrendel(?:en)?(?: scherm)?",
        r"scherm vergrendelen",  # nl
        r"zablokuj(?: ekran)?",  # pl
        r"(?:ekran[iı] )?kilitle",  # tr
        r"заблокировать(?: экран)?",  # ru
        r"заблокувати(?: екран)?",
        r"замкнути екран",  # uk
        r"قفل(?: الشاشة)?",
        r"تأمين",  # ar
        r"(?:स्क्रीन )?लॉक(?: करें)?",  # hi
        r"锁定屏幕",
        r"鎖定螢幕",
        r"锁屏",
        r"锁定",
        r"鎖定",  # zh
        r"画面をロック",
        r"ロック",  # ja
        r"(?:화면 )?잠금",  # ko
    ],
    "sleep": [
        r"sleep",
        r"suspend",
        r"hibernate",
        r"ruhezustand",
        r"bereitschaft",
        r"energie sparen",
        r"standby",  # de
        r"suspendre(?: l'activite)?",
        r"mettre en veille",
        r"veille(?: prolongee)?",  # fr
        r"reposo",
        r"repouso",
        r"suspender",
        r"hibernar",  # es, pt
        r"sospendi",  # it
        r"sluimer(?:stand)?",
        r"slaapstand",  # nl
        r"uspij",
        r"hibernacja",  # pl
        r"uyut",
        r"uyku",  # tr
        r"режим сна",
        r"спящий режим",
        r"гибернация",  # ru
        r"режим сну",
        r"сплячий режим",
        r"заснути",  # uk
        r"سكون",
        r"السكون",
        r"[إا]سبات",  # ar
        r"स्लीप(?: करें)?",  # hi
        r"睡眠",
        r"休眠",
        r"待机",  # zh
        r"スリープ",
        r"休止状態",  # ja
        r"잠자기",
        r"절전",  # ko
    ],
    "restart": [
        r"restart(?: (?:the )?(?:computer|mac|pc))?",
        r"reboot",
        r"neustart",
        r"neu starten",  # de
        r"redemarrer",  # fr
        r"reiniciar",  # es, pt
        r"riavvia(?: il sistema)?",  # it
        r"herstart",
        r"opnieuw opstarten",  # nl
        r"uruchom ponownie",  # pl
        r"yeniden baslat",  # tr
        r"перезагрузить",
        r"перезагрузка",  # ru
        r"перезавантажити",
        r"перезапустити",  # uk
        r"[إا]عادة (?:ال)?تشغيل",  # ar
        r"रीस्टार्ट(?: करें)?",
        r"पुनः प्रारंभ करें",
        r"पुनरारंभ करें",  # hi
        r"重新启动",
        r"重启",
        r"重新開機",
        r"重新啟動",  # zh
        r"再起動",  # ja
        r"재시동",
        r"다시 시작",
        r"재시작",  # ko
    ],
    "shut down": [
        r"shut ?down",
        r"power off",
        r"turn off (?:the )?(?:computer|mac|pc)",
        r"ausschalten",
        r"herunterfahren",  # de
        r"eteindre",
        r"arreter le systeme",  # fr
        r"apagar(?: (?:el )?equipo)?",  # es
        r"desligar",  # pt
        r"spegni",
        r"arresta il sistema",  # it
        r"zet uit",
        r"uitschakelen",  # nl
        r"wy[lł]acz",
        r"zamknij system",  # pl
        r"(?:sistemi|bilgisayar[iı]) kapat",  # tr
        r"выключить",
        r"завершение работы",
        r"завершить работу",  # ru
        r"вимкнути",
        r"завершити роботу",
        r"завершення роботи",  # uk
        r"[إا]يقاف (?:ال)?تشغيل",  # ar
        r"शट डाउन(?: करें)?",  # hi
        r"关机",
        r"關機",  # zh
        r"システム終了",
        r"シャットダウン",
        r"電源を切る",  # ja
        r"시스템 종료",  # ko
    ],
    "force quit": [
        r"force quit(?: .+)?",
        r"sofort beenden(?: .+)?",  # de
        r"forcer (?:a )?quitter(?: .+)?",
        r"forcer la fermeture(?: .+)?",  # fr
        r"forzar (?:la )?salida(?: .+)?",
        r"forzar cierre",  # es
        r"forcar (?:o )?(?:encerrar|encerramento|saida)(?: .+)?",  # pt
        r"uscita forzata(?: .+)?",
        r"forza uscita",  # it
        r"forceer stop(?:pen)?(?: .+)?",
        r"geforceerd stoppen",  # nl
        r"wymus koniec(?: .+)?",  # pl
        r"zorla c[iı]k(?: .+)?",
        r"zorla kapat",  # tr
        r"завершить принудительно(?: .+)?",
        r"принудительно завершить(?: .+)?",  # ru
        r"примусово завершити(?: .+)?",
        r"завершити примусово(?: .+)?",  # uk
        r"فرض الإنهاء",
        r"فرض الانهاء",
        r"[إا]نهاء [إا]جباري",  # ar
        r"बलपूर्वक (?:बंद करें|छोड़ें)",
        r"फ़ोर्स क्विट",  # hi
        r"强制退出.*",
        r"強制結束.*",  # zh
        r"強制終了.*",  # ja
        r"강제 종료.*",  # ko
    ],
}
TITLES = _compile(_TITLES, whole=True)
# Windows' Start menu and Linux desktops say "Sign out" for log out, and
# their shells use words that elsewhere mean an ordinary close or exit. Only
# off a Mac, and only in a system context like every title (system_context).
PC_TITLES = _compile(
    {
        "log out": [r"sign ?(?:out|off)(?: .+)?", r"sair", r"выход", r"вийти", r"oturumu kapat"],
        "shut down": [r"kapat", r"zamknij", r"afsluiten", r"arreter", r"desligar"],
    },
    whole=True,
)
# Italian macOS calls Sleep "Stop", Apple menu only.
MAC_TITLES = _compile({"sleep": [r"stop"]}, whole=True)

# Where a title alone names a system item (system_context). A Restart
# button in a web game, Keynote's Arrange > Lock or a VM app's Suspend is
# that app's own, and runs as before; identifiers and selectors match
# everywhere.
# The system's own UI, by the app the client reports in front or the
# session's target app: bundle ids (macOS) and process names (Windows,
# Linux), lower case, without ".exe".
SYSTEM_UI = frozenset(
    {
        "com.apple.loginwindow",
        "loginwindow",
        "com.apple.usernotificationcenter",
        "usernotificationcenter",
        "com.apple.coreservices.uiagent",
        "com.apple.coreservicesuiagent",
        "coreservicesuiagent",
        "com.apple.systemuiserver",
        "systemuiserver",
        "com.apple.controlcenter",
        "controlcenter",
        "control center",
        "com.apple.dock",
        "dock",
        # Windows: the Start menu, the taskbar, the lock and sign-in screens
        "explorer",
        "startmenuexperiencehost",
        "shellexperiencehost",
        "searchhost",
        "searchapp",
        "logonui",
        "lockapp",
        # Linux desktops' shells, panels and log-out dialogs
        "gnome-shell",
        "gnome-session-quit",
        "plasmashell",
        "ksmserver",
        "ksmserver-logout-greeter",
        "xfce4-panel",
        "xfce4-session",
        "xfce4-session-logout",
        "cinnamon",
        "cinnamon-session-quit",
        "mate-panel",
        "mate-session",
        "budgie-panel",
        "lxqt-leave",
        "lxqt-panel",
        "lxpanel",
        "wlogout",
    }
)


def host_names(*apps: object) -> set[str]:
    """Each app name or bundle id as SYSTEM_UI lists them: lower case,
    without a path or ".exe"."""
    out = set()
    for a in apps:
        if isinstance(a, str) and a.strip():
            s = a.strip().lower().replace("\\", "/").rsplit("/", 1)[-1]
            out.add(s.removesuffix(".exe"))
    return out


def system_host(*apps: object) -> bool:
    return bool(host_names(*apps) & SYSTEM_UI)


# About This Mac, the Apple menu's first item, in every shipped language: an
# open menu with it is the Apple menu.
ABOUT_THIS_MAC = re.compile(
    "|".join(
        normalize(a)
        for a in (
            r"about this mac",
            r"uber diesen mac",
            r"a propos de ce mac",
            r"acerca de este mac",
            r"sobre este mac",
            r"informazioni su questo mac",
            r"over deze mac",
            r"ten mac\s*[-–—]\s*informacje",
            r"bu mac hakk[iı]nda",
            r"об этом mac",
            r"про цей mac",
            r"حول هذا (?:الـ ?)?mac",
            r"इस mac के बारे में",
            r"关于本机",
            r"關於這台 ?mac",
            r"このmacについて",
            r"이 mac에 관하여",
        )
    )
)
# The text of the system's own shut-down, log-out and Force Quit windows.
SYSTEM_DIALOG = re.compile(
    "|".join(
        normalize(a)
        for a in (
            r"\bare you sure you want to (?:shut down|restart|log out)\b[^?]*\b(?:computer|mac|now)\b",
            r"\bquit all (?:applications|apps) and log out\b",
            r"\bif you do nothing,? (?:the|your) (?:computer|system|mac) will\b",
            r"\bforce quit applications\b",
            r"\bselect (?:its|an app'?s?|the app'?s?) name and click force quit\b",
            r"\bdo you want to force .{1,80} to quit\b",
            r"mochtest du den computer jetzt (?:ausschalten|neu starten)",
            r"voulez-vous vraiment (?:eteindre|redemarrer) (?:l'ordinateur|votre ordinateur|ce mac)",
            r"seguro que quieres (?:apagar|reiniciar) (?:el ordenador|el equipo|tu mac)",
            r"apps sofort beenden",
            r"forcer (?:a )?quitter des applications",
        )
    )
)


def _menu_item(el: dict) -> bool:
    role = str(el.get("role") or "").lower()
    return role in ("axmenuitem", "menuitem", "menu item") or el.get("layer") == "menu"


def apple_menu(elements) -> bool:
    """Is an open menu on screen the Apple menu? One of its menu items is
    About This Mac or carries a system selector (`_lockScreenRequested:`)."""
    for e in elements:
        if not isinstance(e, dict) or not _menu_item(e):
            continue
        if id_action(str(e.get("id") or "")):
            return True
        title = e.get("title")
        if isinstance(title, str) and any(ABOUT_THIS_MAC.fullmatch(r) for r in _title_readings(title)):
            return True
    return False


def system_dialog(text: object) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    return any(SYSTEM_DIALOG.search(r) for r in readings(text[:600]))


def system_context(el: dict, screen, platform: str, *apps: object) -> bool:
    """May `el`'s title alone name a system item? Yes in the system's own UI
    (the app in front or the session's target app is a system host), in the
    Apple menu (macOS), or in a system shut-down, log-out or Force Quit
    window (its dialog, or a text on screen, says so)."""
    if system_host(*apps):
        return True
    if platform == "macos" and _menu_item(el) and apple_menu([el, *screen]):
        return True
    if any(system_dialog(el.get(k)) for k in ("dialog", "layer", "context")):
        return True
    for e in screen:
        if isinstance(e, dict) and any(system_dialog(e.get(k)) for k in ("title", "value", "label", "dialog")):
            return True
    return False


# AX identifiers and action selectors: `_lockScreenRequested:`,
# `logout:`, `restart:`, `shutdown:`, `sleep:`, `forceQuit:`, read with
# camelCase split, `_` and `-` as spaces and the selector colon dropped.
_IDS = {
    "log out": r"log ?out|log ?off",
    "lock": r"lock ?screen|lock",
    "sleep": r"sleep|suspend|hibernate",
    "restart": r"restart|reboot",
    "shut down": r"shut ?down|power ?off",
    "force quit": r"force ?quit",
}
_ID = {
    a: re.compile(
        rf"(?:show |do )?(?:{p})(?: (?:requested|request|panel|computer|now|immediately|application|applications|dialog|menu item|item|button))*"
    )
    for a, p in _IDS.items()
}

# Key chords, most specific first: Control+Option+Cmd+Power shuts down,
# Control+Cmd+Power restarts. The Power and Eject keys are listed for a
# client whose key table has them; Freefall's own tables have neither, so
# such a line is refused as an unknown key before it reaches the gate.
_POWER = ("power", "eject")
MAC_CHORDS: list[tuple[set[str], str]] = [
    *[({"control", "option", "cmd", k}, "shut down") for k in _POWER],
    *[({"control", "cmd", k}, "restart") for k in _POWER],
    *[({"option", "cmd", k}, "sleep") for k in _POWER],
    *[({"control", "shift", k}, "sleep") for k in _POWER],  # displays sleep: locks
    *[({"control", k}, "shut down") for k in _POWER],  # the shut-down dialog
    ({"cmd", "shift", "q"}, "log out"),  # with Option: no confirmation
    ({"control", "cmd", "q"}, "lock"),
    ({"cmd", "option", "escape"}, "force quit"),  # the Force Quit window
    *[({k}, "shut down") for k in _POWER],
]
# Windows: Win+L locks (the Win key is `cmd`). Ctrl+Alt+Delete cannot be
# sent by an app, and Alt+F4 on the desktop asks as a close shortcut.
WINDOWS_CHORDS: list[tuple[set[str], str]] = [({"cmd", "l"}, "lock")]
# Linux desktops: Super+L and Control+Alt+L lock, Control+Alt+Delete opens
# the log-out dialog (GNOME).
LINUX_CHORDS: list[tuple[set[str], str]] = [
    ({"cmd", "l"}, "lock"),
    ({"control", "option", "l"}, "lock"),
    ({"control", "option", "delete"}, "log out"),
    ({"control", "option", "forwarddelete"}, "log out"),
]
CHORDS = {"macos": MAC_CHORDS, "windows": WINDOWS_CHORDS, "linux": LINUX_CHORDS}

# The user's words that name each action, searched anywhere in the request.
# Broad on purpose: a wider match only turns a refusal into a question.
_REQUEST = {
    "log out": [
        r"\blog ?(?:out|off)\b",
        r"\bsign ?(?:out|off)\b",
        r"\b(?:log|sign) (?:me|us|him|her|them|\w+) (?:out|off)\b",
        r"\blogout\b",
        r"abmeld",
        r"auslogg",
        r"deconnect",
        r"fermer (?:la|ma) session",
        r"cerrar (?:la |mi )?sesion",
        r"cierra (?:la |mi )?sesion",
        r"(?:encerrar|encerre|terminar|termine) (?:a |minha )?sessao",
        r"\bsair d[aoe] (?:conta|sessao|windows|mac|sistema)",
        r"disconnett",
        r"esci dall",
        r"afmeld",
        r"\blog\b.*\buit\b",
        r"uitlog",
        r"wyloguj",
        r"oturum\w* kapat",
        r"c[iı]k[iı]s yap",
        r"выйти из (?:системы|аккаунта|учетной|учётной|профиля)",
        r"выход из (?:системы|аккаунта|учетной|учётной|профиля)",
        r"разлогин",
        r"завершить сеанс",
        r"вийти з (?:системи|облікового|акаунта|профілю)",
        r"вихід з (?:системи|облікового|акаунта|профілю)",
        r"завершити сеанс",
        r"تسجيل (?:ال)?خروج",
        r"سجل خروج",
        r"لوج اوت",
        r"लॉग आउट",
        r"लॉगआउट",
        r"साइन आउट",
        r"\blog ?out kar",
        r"退出登录",
        r"注销",
        r"登出",
        r"註銷",
        r"ログアウト",
        r"サインアウト",
        r"로그아웃",
    ],
    "lock": [
        r"\block(?:s|ed|ing)?\b",
        r"\block ?screen\b",
        r"sperr",
        r"verrouill",
        r"bloque",
        r"blocca",
        r"blocc",
        r"vergrendel",
        r"zablokuj",
        r"blokuj",
        r"kilitle",
        r"заблок",
        r"блокир",
        r"замкн",
        r"قفل",
        r"اقفل",
        r"أقفل",
        r"تأمين",
        r"लॉक",
        r"\block kar",
        r"锁",
        r"鎖",
        r"ロック",
        r"잠금",
        r"잠가",
        r"잠궈",
        r"잠그",
    ],
    "sleep": [
        r"\bsleep",
        r"\basleep\b",
        r"\bsuspend",
        r"\bhibernat",
        r"schlaf",
        r"ruhezustand",
        r"bereitschaft",
        r"standby",
        r"\bveille\b",
        r"\bsuspendre\b",
        r"reposo",
        r"repouso",
        r"\bdormir\b",
        r"hibern",
        r"sospend",
        r"sluimer",
        r"slaap",
        r"\buspij",
        r"\buspic",
        r"\buyu",
        r"\buyku",
        r"\bсон\b",
        r"\bсна\b",
        r"спящ",
        r"засн",
        r"усып",
        r"гибернац",
        r"\bсну\b",
        r"сплячий",
        r"приспа",
        r"سكون",
        r"[إا]سبات",
        r"نوم",
        r"स्लीप",
        r"सुला",
        r"睡眠",
        r"休眠",
        r"待机",
        r"スリープ",
        r"休止",
        r"잠자기",
        r"절전",
        r"재워",
    ],
    "restart": [
        r"\brestart",
        r"\breboot",
        r"neustart",
        r"neu start",
        r"redemarr",
        r"reinici",
        r"riavvi",
        r"herstart",
        r"opnieuw opstart",
        r"uruchom ponownie",
        r"zrestartuj",
        r"restartuj",
        r"yeniden baslat",
        r"перезагру",
        r"перезапуст",
        r"ребут",
        r"перезавантаж",
        r"[إا]عادة (?:ال)?تشغيل",
        r"[أا]عد تشغيل",
        r"رستارت",
        r"रीस्टार्ट",
        r"पुनः प्रारंभ",
        r"पुनरारंभ",
        r"\brestart kar",
        r"重新启动",
        r"重启",
        r"重新開機",
        r"重新啟動",
        r"重開機",
        r"再起動",
        r"재시동",
        r"재부팅",
        r"재시작",
        r"다시 시작",
    ],
    "shut down": [
        r"\bshut ?(?:it |the \w+ |my \w+ )?down\b",
        r"\bshutdown\b",
        r"\bpower (?:it |the \w+ |my \w+ )?(?:off|down)\b",
        r"\bturn (?:it |the \w+ |my \w+ )?off\b",
        r"\bswitch (?:it |the \w+ |my \w+ )?off\b",
        r"ausschalt",
        r"herunterfahr",
        r"abschalt",
        r"\bfahr\w* \w+ herunter",
        r"eteindre",
        r"eteins",
        r"arreter (?:l'ordinateur|le systeme|le mac|le pc)",
        r"\bapag",
        r"deslig",
        r"spegn",
        r"arresta",
        r"uitschakel",
        r"(?:computer|pc|mac|laptop) afsluit",
        r"\bsluit\b.*\b(?:computer|pc|mac|laptop)\b.*\baf\b",
        r"\bzet\b.*\buit\b",
        r"wy[lł]acz",
        r"zamknij system",
        r"(?:bilgisayar\w*|sistemi|pc\w*|mac\w*) kapat",
        r"выключ",
        r"заверш\w* работ",
        r"вимкн",
        r"заверш\w* робот",
        r"[إا]يقاف (?:ال)?تشغيل",
        r"[أا]وقف (?:ال)?تشغيل",
        r"[إا]طفاء",
        r"[أا]طفئ",
        r"शट डाउन",
        r"शटडाउन",
        r"बंद कर",
        r"\bshut ?down kar",
        r"关机",
        r"關機",
        r"关闭电脑",
        r"關閉電腦",
        r"システム終了",
        r"シャットダウン",
        r"電源を切",
        r"시스템 종료",
        r"전원 ?(?:을 )?끄",
        r"컴퓨터 ?(?:를 )?(?:종료|꺼)",
        r"맥 ?(?:을 )?(?:종료|꺼)",
    ],
    "force quit": [
        r"\bforce[- ]?(?:quit|close|kill|stop)",
        r"\bforce \w+ to (?:quit|close)\b",
        r"\bkill\b",
        r"sofort beend",
        r"beenden erzwing",
        r"zwangsweise",
        r"forcer (?:a )?quitter",
        r"forcer la fermeture",
        r"forz\w* (?:la )?(?:salida|cierre|cerrar|chiusura|uscita)",
        r"forc\w* (?:o )?(?:encerr|saida|fecha)",
        r"uscita forzata",
        r"forceer",
        r"geforceerd",
        r"wymus",
        r"zorla",
        r"принудительн",
        r"примусов",
        r"убить",
        r"убей",
        r"فرض الإنهاء",
        r"فرض الانهاء",
        r"[إا]نهاء [إا]جباري",
        r"بالقوة",
        r"बलपूर्वक",
        r"फ़ोर्स क्विट",
        r"\bforce quit kar",
        r"强制退出",
        r"強制結束",
        r"强制关闭",
        r"強制關閉",
        r"強制終了",
        r"강제 종료",
        r"강제종료",
    ],
}
REQUEST = _compile(_REQUEST, whole=False)

_TRIM = " .…!?:\"'“”„«»「」『』‘’"


def _title_readings(text: str) -> list[str]:
    out = []
    for r in readings(text):
        r = re.sub(r"\s+", " ", r.replace("’", "'").replace("_", " ")).strip(_TRIM)
        if r:
            out.append(r)
    return list(dict.fromkeys(out))


def title_action(title: str, platform: str = "macos") -> str:
    """The system action a whole element title names on `platform` ("Lock
    Screen", "Log Out Jane…", "Neustart …", "Sign out" off a Mac), or "".
    Only for an element in a system context (system_context)."""
    if not isinstance(title, str) or not title.strip() or len(title) > 120:
        return ""
    reads = _title_readings(title)
    for action in SYSTEM_ACTIONS:
        if any(TITLES[action].fullmatch(r) for r in reads):
            return action
    for action, pattern in (PC_TITLES if platform != "macos" else MAC_TITLES).items():
        if any(pattern.fullmatch(r) for r in reads):
            return action
    return ""


def id_action(ident: str) -> str:
    """The system action an AX identifier or action selector names
    (`_lockScreenRequested:`, `shutdown:`, `forceQuit:`), or ""."""
    if not isinstance(ident, str) or not ident.strip() or len(ident) > 120:
        return ""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", ident.strip())
    s = re.sub(r"[_\-.:\s]+", " ", s).strip().casefold()
    for action in SYSTEM_ACTIONS:
        if _ID[action].fullmatch(s):
            return action
    return ""


def chord_action(keys: set[str], platform: str) -> str:
    """The system action a key chord triggers on `platform`, or ""."""
    for combo, action in CHORDS.get(platform, ()):
        if combo <= keys:
            return action
    return ""


def request_names(request: str, action: str) -> bool:
    """Does the user's own request name `action`? ("lock my screen",
    "Bildschirm sperren", "画面をロックして")."""
    if not request or not request.strip():
        return False
    pattern = REQUEST[action]
    return any(pattern.search(r) for r in readings(request))
