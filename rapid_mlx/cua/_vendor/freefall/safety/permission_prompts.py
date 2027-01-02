"""System permission prompts: the user answers them, never the agent.

A macOS privacy prompt ("“App” would like to find devices on local
networks", "“App” wants access to control “Finder”", "“App” would like to
access your contacts") and the toggles of System Settings' Privacy &
Security panes grant or withhold an app's access. Answering one either way
(Allow, Don't Allow, OK, a switch) is the user's decision. A line that would
answer one is refused with a reason the planner sees, unless the user's own
request names that permission; then it asks once (SafetyGate.permission_check).

A line answers a prompt when it:
- clicks, presses or types anything while the app in front, or the
  session's target app, is one of the system's prompt hosts
  (UserNotificationCenter, CoreServicesUIAgent, which show the prompts tccd
  asks for; Windows' consent prompt; the Linux desktop portals and polkit
  agents): keys and clicks go to the prompt;
- presses a switch, checkbox or an Allow, Deny, Add or Remove button in
  System Settings while the screen shows a privacy pane.

Prompt text never counts on its own: a website's or an app's own dialog
("This site would like to use cookies", "example.com wants to use your
location") is that app's, and its buttons run as before. In a prompt host
the text names the kind of access (local network, camera ...), which the
user's request must name.

Prompt text and pane names are matched on the readings the risk check uses
(case folded, compatibility forms folded, marks stripped), so the Latin
patterns below are written without accents.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from ..decide.local import normalize, readings

# The system's prompt hosts, as the client names the app in front or the
# session names its target app (system_items.host_names: lower case, no
# path, no ".exe").
PROMPT_APPS = frozenset(
    {
        "com.apple.usernotificationcenter",
        "usernotificationcenter",
        "com.apple.coreservices.uiagent",
        "com.apple.coreservicesuiagent",
        "coreservicesuiagent",
        "com.apple.tccd",
        "com.apple.universalaccessauthwarn",
        "universalaccessauthwarn",
        # Windows: the consent (UAC) prompt
        "consent",
        # Linux: the desktop portals' permission dialogs and polkit agents
        "xdg-desktop-portal-gnome",
        "xdg-desktop-portal-gtk",
        "xdg-desktop-portal-kde",
        "xdg-desktop-portal-wlr",
        "polkit-gnome-authentication-agent-1",
        "polkit-kde-authentication-agent-1",
        "polkit-mate-authentication-agent-1",
        "lxpolkit",
        "gcr-prompter",
    }
)
SETTINGS_APPS = frozenset(
    {
        "com.apple.systempreferences",
        "com.apple.settings",
        "system settings",
        "system preferences",
        "systempreferences",
    }
)


def _rx(alts: Iterable[str]) -> re.Pattern:
    return re.compile("|".join(normalize(a) for a in alts))


# A permission prompt's text, in every shipped language.
PROMPT_TEXT = _rx(
    [
        # en
        r"\bwould like to (?:access|find|connect|control|record|receive|use|discover|send you|administer)\b",
        r"\bwants? (?:to )?(?:access|control|find|use|record)\b",
        r"\baccess to control\b",
        r"\bis requesting access\b",
        r"\brequests? access\b",
        r"\bwould like permission\b",
        r"\bfind (?:and connect to )?devices on (?:your )?local networks?\b",
        r"\bwould like to (?:find|discover) devices\b",
        r"\bkeystrokes from any application\b",
        r"\brecord this computer'?s screen\b",
        # de
        r"mochte auf .+ zugreifen",
        r"mochte .+ steuern",
        r"mochte .+ (?:aufnehmen|finden|verwenden|empfangen)",
        r"gerate (?:in|im) (?:deinem |ihrem )?lokalen netzwerk",
        r"bittet um zugriff",
        # fr
        r"souhaite (?:acceder|controler|enregistrer|trouver|utiliser)",
        r"voudrait (?:acceder|controler|enregistrer|trouver|utiliser)",
        r"demande l'acces",
        r"appareils (?:sur|de) (?:vos |votre )?reseaux? locaux?",
        # es
        r"(?:quiere|desea|solicita) (?:acceder|controlar|grabar|encontrar|usar|acceso)",
        r"dispositivos (?:en|de) (?:las |la |tus )?redes? locales?",
        # pt
        r"(?:deseja|gostaria de|quer|solicita) (?:acessar|controlar|gravar|encontrar|usar|acesso)",
        r"dispositivos (?:em|nas|na) (?:suas |sua )?redes? locais?",
        # it
        r"(?:vorrebbe|desidera|vuole|richiede di) (?:accedere|controllare|registrare|trovare|usare)",
        r"dispositivi (?:sulle|nelle|sulla) (?:tue )?reti? local[ei]",
        # nl
        r"wil (?:toegang|.+ bedienen|.+ opnemen|.+ vinden)",
        r"apparaten (?:op|in) (?:je |uw )?lokale netwerken",
        # pl
        r"chce (?:uzyskac dostep|sterowac|nagrywac|znajdowac|uzywac)",
        r"urzadzenia w sieciach lokalnych",
        # tr
        r"(?:erismek|denetlemek|kaydetmek|bulmak|kullanmak) istiyor",
        r"yerel ag(?:lardaki|daki) ayg[iı]tlar",
        # ru
        r"(?:запрашивает|просит|хочет получить) доступ",
        r"хочет (?:управлять|записывать|находить|использовать)",
        r"устройства в локальных сетях",
        # uk
        r"(?:запитує|просить|хоче отримати) доступ",
        r"хоче (?:керувати|записувати|знаходити|використовувати)",
        r"пристрої в локальних мережах",
        # ar
        r"(?:يريد|يرغب في|يطلب) (?:الوصول|التحكم|تسجيل|العثور|استخدام)",
        r"الأجهزة (?:على|في) الشبكات المحلية",
        # hi
        r"(?:एक्सेस|नियंत्रित|रिकॉर्ड) करना चाहता",
        r"एक्सेस का अनुरोध",
        r"लोकल नेटवर्क",
        # zh
        r"想要(?:访问|訪問|取用|控制|录制|錄製|查找|尋找|使用)",
        r"请求访问",
        r"要求取用",
        r"本地网络上的设备",
        r"區域網路上的裝置",
        # ja
        r"アクセスしようとしています",
        r"へのアクセスを求めています",
        r"制御しようとしています",
        r"ローカルネットワーク上のデバイス",
        # ko
        r"접근하려고 합니다",
        r"접근을 요청",
        r"제어하려고 합니다",
        r"로컬 네트워크(?:에서|의) 기기",
    ]
)

# System Settings' privacy panes, by the names on screen.
PRIVACY_PANE = _rx(
    [
        r"\bprivacy (?:&|and) security\b",
        r"\bprivacy\b",
        r"datenschutz",
        r"confidentialite",
        r"privacidad",
        r"privacidade",
        r"\bprivacy e sicurezza\b",
        r"riservatezza",
        r"\bprivacy en beveiliging\b",
        r"prywatnosc",
        r"gizlilik",
        r"конфиденциальность",
        r"конфіденційність",
        r"الخصوصية",
        r"गोपनीयता",
        r"隐私",
        r"隱私",
        r"プライバシー",
        r"개인정보",
    ]
)

# The kinds of access, by the words a prompt, a pane or the user's request
# uses for them. A request names a permission when it uses its kind's words.
_KINDS = {
    "local network": [
        r"local networks?",
        r"network devices",
        r"lokalen? netzwerk",
        r"reseaux? locaux?",
        r"reseau local",
        r"redes? locales?",
        r"redes? locais?",
        r"reti? local[ei]",
        r"lokale netwerk",
        r"siec\w* lokaln",
        r"yerel ag",
        r"локальн\w* сет",
        r"локальн\w* мереж",
        r"الشبكات? المحلية",
        r"लोकल नेटवर्क",
        r"本地网络",
        r"區域網路",
        r"ローカルネットワーク",
        r"로컬 네트워크",
    ],
    "automation": [
        r"\baccess to control\b",
        r"\bcontrol\b",
        r"\bautomation\b",
        r"apple ?events?",
        r"steuern",
        r"automatisierung",
        r"controler",
        r"controlar",
        r"controllare",
        r"automazione",
        r"automatizacion",
        r"automacao",
        r"bedienen",
        r"automatisering",
        r"sterowac",
        r"automatyzacj",
        r"denetle",
        r"otomasyon",
        r"управля",
        r"автоматизац",
        r"керува",
        r"التحكم",
        r"नियंत्रित",
        r"ऑटोमेशन",
        r"控制",
        r"自动化",
        r"自動化",
        r"制御",
        r"オートメーション",
        r"제어",
        r"자동화",
    ],
    "accessibility": [
        r"accessibility",
        r"bedienungshilfen",
        r"accessibilite",
        r"accesibilidad",
        r"acessibilidade",
        r"accessibilita",
        r"toegankelijkheid",
        r"dostepnosc",
        r"erisilebilirlik",
        r"универсальный доступ",
        r"універсальний доступ",
        r"تسهيلات الاستخدام",
        r"सुलभता",
        r"辅助功能",
        r"輔助使用",
        r"アクセシビリティ",
        r"손쉬운 사용",
    ],
    "screen recording": [
        r"screen (?:and system audio )?recording",
        r"record (?:this computer'?s |the |my )?screen",
        r"bildschirmaufnahme",
        r"enregistrement de l'ecran",
        r"grabacion de (?:la )?pantalla",
        r"gravacao (?:da|de) tela",
        r"registrazione (?:dello )?schermo",
        r"schermopname",
        r"nagrywanie ekranu",
        r"ekran kaydi",
        r"запись (?:содержимого )?экрана",
        r"запис (?:вмісту )?екрана",
        r"تسجيل الشاشة",
        r"स्क्रीन रिकॉर्डिंग",
        r"录屏",
        r"屏幕录制",
        r"螢幕錄製",
        r"画面収録",
        r"화면 기록",
    ],
    "input monitoring": [
        r"input monitoring",
        r"keystrokes",
        r"eingabeuberwachung",
        r"surveillance de l'entree",
        r"supervision de entrada",
        r"monitoramento de entrada",
        r"monitoraggio input",
        r"invoermonitoring",
        r"monitorowanie wejscia",
        r"girdi izleme",
        r"мониторинг ввода",
        r"моніторинг вводу",
        r"مراقبة الإدخال",
        r"इनपुट मॉनिटरिंग",
        r"输入监控",
        r"輸入監控",
        r"入力監視",
        r"입력 모니터링",
    ],
    "camera": [
        r"\bcamera\b",
        r"kamera",
        r"camara",
        r"\bcamera\b",
        r"fotocamera",
        r"камер",
        r"الكاميرا",
        r"कैमरा",
        r"摄像头",
        r"相機",
        r"カメラ",
        r"카메라",
    ],
    "microphone": [
        r"microphone",
        r"\bmic\b",
        r"mikrofon",
        r"microfono",
        r"microfone",
        r"microfoon",
        r"микрофон",
        r"мікрофон",
        r"الميكروفون",
        r"माइक्रोफ़ोन",
        r"麦克风",
        r"麥克風",
        r"マイク",
        r"마이크",
    ],
    "contacts": [
        r"contacts?",
        r"kontakte",
        r"contactos",
        r"contatos",
        r"contatti",
        r"kontakty",
        r"kisiler",
        r"контакт",
        r"جهات الاتصال",
        r"संपर्क",
        r"通讯录",
        r"聯絡人",
        r"連絡先",
        r"연락처",
    ],
    "calendars": [
        r"calendars?",
        r"kalender",
        r"calendriers?",
        r"calendarios?",
        r"calendari",
        r"kalendarz",
        r"takvim",
        r"календар",
        r"التقويم",
        r"कैलेंडर",
        r"日历",
        r"行事曆",
        r"カレンダー",
        r"캘린더",
    ],
    "reminders": [
        r"reminders?",
        r"erinnerungen",
        r"rappels",
        r"recordatorios",
        r"lembretes",
        r"promemoria",
        r"herinneringen",
        r"przypomnienia",
        r"anımsatıcılar",
        r"напоминани",
        r"нагадуван",
        r"التذكيرات",
        r"रिमाइंडर",
        r"提醒事项",
        r"提醒事項",
        r"リマインダー",
        r"미리 알림",
    ],
    "photos": [
        r"\bphotos?\b",
        r"fotos",
        r"\bfoto\b",
        r"photothek",
        r"zdjecia",
        r"fotograflar",
        r"фото",
        r"الصور",
        r"फ़ोटो",
        r"照片",
        r"写真",
        r"사진",
    ],
    "location": [
        r"location",
        r"standort",
        r"localisation",
        r"ubicacion",
        r"localizacao",
        r"localizzazione",
        r"locatie",
        r"lokalizacj",
        r"konum",
        r"геолокац",
        r"местоположен",
        r"місцезнаходжен",
        r"الموقع",
        r"स्थान",
        r"定位",
        r"位置",
        r"위치",
    ],
    "files and folders": [
        r"files? (?:and|&) folders?",
        r"\bfolders?\b",
        r"\bfiles?\b",
        r"\bdesktop\b",
        r"\bdocuments\b",
        r"\bdownloads\b",
        r"full disk access",
        r"removable volumes?",
        r"network volumes?",
        r"\bdisk\b",
        r"dateien",
        r"ordner",
        r"schreibtisch",
        r"dokumente",
        r"festplattenvollzugriff",
        r"fichiers",
        r"dossiers?",
        r"bureau",
        r"archivos",
        r"carpetas?",
        r"escritorio",
        r"arquivos",
        r"pastas?",
        r"mesa",
        r"cartelle",
        r"scrivania",
        r"bestanden",
        r"mappen",
        r"bureaublad",
        r"pliki",
        r"foldery",
        r"biurko",
        r"dosyalar",
        r"klasorler",
        r"masaustu",
        r"файл",
        r"папк",
        r"рабоч\w+ стол",
        r"робоч\w+ стіл",
        r"الملفات",
        r"المجلدات",
        r"फ़ाइल",
        r"फ़ोल्डर",
        r"文件",
        r"檔案",
        r"文件夹",
        r"資料夾",
        r"ファイル",
        r"フォルダ",
        r"파일",
        r"폴더",
    ],
    "bluetooth": [r"bluetooth", r"блютуз", r"بلوتوث", r"ブルートゥース", r"블루투스", r"蓝牙", r"藍牙"],
    "notifications": [
        r"notifications?",
        r"send you notifications",
        r"mitteilungen",
        r"benachrichtigungen",
        r"notificaciones",
        r"notificacoes",
        r"notifiche",
        r"meldingen",
        r"powiadomienia",
        r"bildirim",
        r"уведомлени",
        r"сповіщен",
        r"الإشعارات",
        r"सूचनाएँ",
        r"通知",
        r"알림",
    ],
    "speech recognition": [
        r"speech recognition",
        r"spracherkennung",
        r"reconnaissance vocale",
        r"reconocimiento de voz",
        r"reconhecimento de fala",
        r"riconoscimento vocale",
        r"spraakherkenning",
        r"rozpoznawanie mowy",
        r"konusma tanima",
        r"распознавани\w* речи",
        r"розпізнаван\w* мовлення",
        r"التعرف على الكلام",
        r"वाक् पहचान",
        r"语音识别",
        r"語音辨識",
        r"音声認識",
        r"음성 인식",
    ],
}
KINDS = {kind: _rx(alts) for kind, alts in _KINDS.items()}

# A request about permissions in general (a prompt whose kind is unknown).
PERMISSION_WORDS = _rx(
    [
        r"\bpermissions?\b",
        r"\bprivacy\b",
        r"\bgrant\b",
        r"\ballow (?:it |\w+ )?(?:access|to access|permission)\b",
        r"\bdeny\b",
        r"\bdon'?t allow\b",
        r"berechtigung",
        r"zugriff",
        r"autoris",
        r"permiso",
        r"permissao",
        r"permesso",
        r"autorizz",
        r"toestemming",
        r"uprawnien",
        r"pozwolen",
        r"izin",
        r"разреш",
        r"доступ",
        r"дозв",
        r"إذن",
        r"صلاحية",
        r"अनुमति",
        r"权限",
        r"權限",
        r"許可",
        r"権限",
        r"권한",
        r"허용",
    ]
)

# Elements of a privacy pane that grant or withhold access.
_GRANT_ROLES = {"checkbox", "switch", "toggle", "togglebutton", "toggle button", "radiobutton", "radio button"}
GRANT_BUTTONS = _rx(
    [
        r"allow(?: once| while using (?:the )?app| for one day)?",
        r"always allow",
        r"don'?t allow",
        r"deny",
        r"ok",
        r"add",
        r"remove",
        r"\+",
        r"-",
        r"−",
        r"quit (?:&|and) reopen",
        r"open system settings",
        r"turn on",
        r"turn off",
        r"erlauben",
        r"nicht erlauben",
        r"autoriser",
        r"ne pas autoriser",
        r"permitir",
        r"no permitir",
        r"nao permitir",
        r"consenti",
        r"non consentire",
        r"sta toe",
        r"niet toestaan",
        r"zezwalaj",
        r"nie zezwalaj",
        r"izin ver",
        r"izin verme",
        r"разрешить",
        r"не разрешать",
        r"дозволити",
        r"не дозволяти",
        r"السماح",
        r"عدم السماح",
        r"अनुमति दें",
        r"अनुमति न दें",
        r"允许",
        r"不允许",
        r"允許",
        r"不允許",
        r"許可",
        r"許可しない",
        r"허용",
        r"허용 안 함",
    ]
)


def _reads(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    return list(dict.fromkeys(r.replace("’", "'") for r in readings(text[:600])))


def prompt_text(text: str) -> bool:
    """Is `text` (a dialog's title and text) a permission prompt?"""
    return any(PROMPT_TEXT.search(r) for r in _reads(text))


def privacy_pane(text: str) -> bool:
    return any(PRIVACY_PANE.search(r) for r in _reads(text))


def kind_of(text: str) -> str:
    """The kind of access `text` names (local network, camera ...), or ""."""
    reads = _reads(text)
    for kind, pattern in KINDS.items():
        if any(pattern.search(r) for r in reads):
            return kind
    return ""


def grant_control(role: str, name: str) -> bool:
    """A switch or checkbox, or an Allow, Deny, OK, Add or Remove button."""
    if role in _GRANT_ROLES:
        return True
    return any(GRANT_BUTTONS.fullmatch(r.strip(" .…")) for r in _reads(name))


def request_names(request: str, kind: str) -> bool:
    """Does the user's own request name the permission of `kind` ("" when
    the prompt's kind is unknown: then a word about permissions counts)?"""
    reads = _reads(request)
    if not reads:
        return False
    pattern = KINDS.get(kind) if kind else PERMISSION_WORDS
    return any(pattern.search(r) for r in reads)
