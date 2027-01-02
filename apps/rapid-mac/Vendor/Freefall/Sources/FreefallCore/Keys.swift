import Foundation

/// Key names -> macOS virtual key codes (ANSI layout) and modifier flags.
/// Mirrors `freefall/act/keys.py`.
public enum Keys {
    public static let codes: [String: UInt16] = [
        // letters
        "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
        "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "o": 31, "u": 32,
        "i": 34, "p": 35, "l": 37, "j": 38, "k": 40, "n": 45, "m": 46,
        // digits
        "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "9": 25, "7": 26, "8": 28, "0": 29,
        // punctuation
        "=": 24, "+": 24, "-": 27, "]": 30, "[": 33, "'": 39, ";": 41, "\\": 42, ",": 43, "/": 44,
        ".": 47, "`": 50,
        // named keys
        "return": 36, "tab": 48, "space": 49, "delete": 51, "escape": 53,
        "forwarddelete": 117, "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
        "left": 123, "right": 124, "down": 125, "up": 126, "help": 114, "capslock": 57,
        "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
        "f9": 101, "f10": 109, "f11": 103, "f12": 111,
        "volumeup": 72, "volumedown": 73, "mute": 74,
        // modifiers
        "cmd": 55, "shift": 56, "option": 58, "control": 59, "fn": 63,
        "rightcmd": 54, "rightshift": 60, "rightoption": 61, "rightcontrol": 62,
    ]

    public static let aliases: [String: String] = [
        "command": "cmd", "meta": "cmd", "super": "cmd", "win": "cmd", "⌘": "cmd",
        "alt": "option", "opt": "option", "⌥": "option",
        "ctrl": "control", "ctl": "control", "⌃": "control",
        "⇧": "shift",
        "enter": "return", "ret": "return", "↩": "return",
        "esc": "escape",
        "backspace": "delete", "bksp": "delete", "del": "forwarddelete",
        "pgup": "pageup", "pgdn": "pagedown", "page_up": "pageup", "page_down": "pagedown",
        "arrowleft": "left", "arrowright": "right", "arrowup": "up", "arrowdown": "down",
        "spacebar": "space", "minus": "-", "equal": "=", "equals": "=", "comma": ",",
        "period": ".", "slash": "/", "backslash": "\\", "semicolon": ";", "quote": "'",
        "backtick": "`", "grave": "`", "plus": "+",
    ]

    /// CGEventFlags raw values.
    public static let modifierFlags: [String: UInt64] = [
        "shift": 0x0002_0000, "control": 0x0004_0000, "option": 0x0008_0000, "cmd": 0x0010_0000,
        "fn": 0x0080_0000,
        "rightshift": 0x0002_0000, "rightcontrol": 0x0004_0000, "rightoption": 0x0008_0000, "rightcmd": 0x0010_0000,
    ]

    public static var modifiers: Set<String> { Set(modifierFlags.keys) }

    public static func isModifier(_ key: String) -> Bool { modifierFlags[key] != nil }

    public static let escapeKeyCode: UInt16 = 53

    public static func normalize(_ name: String) -> String? {
        let k = name.trimmingCharacters(in: .whitespaces).lowercased()
        if k.isEmpty { return nil }
        if k.count == 1, codes[k] != nil { return k }
        let a = aliases[k] ?? k
        return codes[a] != nil ? a : nil
    }

    /// "cmd+shift+t" -> ["cmd", "shift", "t"]; nil if any key is unknown.
    public static func parseCombo(_ combo: String) -> [String]? {
        let text = combo.trimmingCharacters(in: .whitespaces)
        if text == "+" { return nil }
        var parts = text.replacingOccurrences(of: " ", with: "").components(separatedBy: "+")
        if parts.count >= 2, parts.last == "", text.hasSuffix("++") {
            parts = Array(parts.dropLast(2)) + ["+"]
        }
        var keys: [String] = []
        for p in parts {
            if p.isEmpty { return nil }
            guard let n = normalize(p) else { return nil }
            keys.append(n)
        }
        return keys.isEmpty ? nil : keys
    }

    public static func flags<S: Sequence>(for keys: S) -> UInt64 where S.Element == String {
        keys.reduce(0) { $0 | (modifierFlags[$1] ?? 0) }
    }
}
