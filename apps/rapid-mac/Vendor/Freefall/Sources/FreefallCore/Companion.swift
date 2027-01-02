import Foundation

/// Companion settings: shortcuts, microphone, memory. Stored as one JSON
/// value in UserDefaults so a new field never breaks older saved settings.
/// Launch at login is not stored here: SMAppService is the source of truth.
public struct CompanionSettings: Codable, Equatable, Sendable {
    /// Hold to talk.
    public var talk = Shortcut.defaultTalk
    /// An extra stop shortcut. Esc twice always stops too and cannot be turned off.
    public var stop: Shortcut?
    /// Opens the command box from any app (default ⇧⌘Space; nil = none). It
    /// is how the box opens when the menu-bar icon hides behind the notch.
    public var open: Shortcut? = Shortcut.defaultOpen
    /// Core Audio device UID of the chosen microphone; nil = system default.
    public var microphoneUID: String?
    /// Remember recent tasks and stated preferences (~/.freefall/memory.json).
    public var memoryEnabled = true

    public init() {}

    public static let defaultsKey = "companion"

    public static func load(from d: UserDefaults) -> CompanionSettings {
        guard let data = d.data(forKey: defaultsKey) else { return CompanionSettings() }
        return (try? JSONDecoder().decode(CompanionSettings.self, from: data)) ?? CompanionSettings()
    }

    /// Set once the ⌃Space clash was handled on this Mac, so a user who then
    /// picks ⌃Space on purpose keeps it (with the note in Settings).
    public static let talkMovedKey = "talkMovedOffControlSpace"

    /// The settings for this Mac. When macOS switches the input source on
    /// ⌃Space here (`SystemShortcuts.holds`), a talk shortcut of ⌃Space, the
    /// default or one saved before the clash was known, becomes ⌃⇧Space, once.
    /// `moved` is true when a saved ⌃Space was changed: the app says so.
    public static func load(from d: UserDefaults, symbolicHotKeys: [String: Any]?,
                            keyboardSources: Int) -> (settings: CompanionSettings, moved: Bool) {
        var s = load(from: d)
        let stored = d.data(forKey: defaultsKey) != nil
        if !stored {
            if SystemShortcuts.holds(s.talk, symbolicHotKeys: symbolicHotKeys, keyboardSources: keyboardSources) {
                s.talk = SystemShortcuts.fallbackTalk
                if s.stop == s.talk { s.stop = nil }
            }
            return (s, false)
        }
        guard !d.bool(forKey: talkMovedKey), s.talk == Shortcut.defaultTalk,
              SystemShortcuts.holds(s.talk, symbolicHotKeys: symbolicHotKeys, keyboardSources: keyboardSources)
        else { return (s, false) }
        s.talk = SystemShortcuts.fallbackTalk
        if s.stop == s.talk { s.stop = nil }
        s.save(to: d)
        d.set(true, forKey: talkMovedKey)
        return (s, true)
    }

    public func save(to d: UserDefaults) {
        if let data = try? JSONEncoder().encode(self) { d.set(data, forKey: Self.defaultsKey) }
    }

    enum CodingKeys: String, CodingKey { case talk, stop, open, microphoneUID, memoryEnabled }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        talk = (try? c.decodeIfPresent(Shortcut.self, forKey: .talk)) ?? Shortcut.defaultTalk
        stop = try? c.decodeIfPresent(Shortcut.self, forKey: .stop)
        // Settings saved before the open shortcut existed get the default;
        // an explicit "none" (null) stays none.
        open = c.contains(.open) ? (try? c.decodeIfPresent(Shortcut.self, forKey: .open)) ?? nil : Shortcut.defaultOpen
        microphoneUID = try? c.decodeIfPresent(String.self, forKey: .microphoneUID)
        memoryEnabled = (try? c.decodeIfPresent(Bool.self, forKey: .memoryEnabled)) ?? true
        // A saved shortcut that became unsafe (rules tightened) falls back.
        if !ShortcutRules.allowed(talk) { talk = Shortcut.defaultTalk }
        if let s = stop, !ShortcutRules.allowed(s, other: talk) { stop = nil }
        if let o = open, !ShortcutRules.allowed(o, others: [talk, stop].compactMap { $0 }) { open = nil }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(talk, forKey: .talk)
        try c.encodeIfPresent(stop, forKey: .stop)
        try c.encode(open, forKey: .open)  // null when turned off, so it is not reset to the default
        try c.encodeIfPresent(microphoneUID, forKey: .microphoneUID)
        try c.encode(memoryEnabled, forKey: .memoryEnabled)
    }
}

/// One audio input device as Core Audio lists it. Listing devices never opens one.
public struct AudioInputDevice: Equatable, Sendable, Identifiable {
    public var id: UInt32  // AudioDeviceID
    public var uid: String
    public var name: String
    public init(id: UInt32, uid: String, name: String) {
        self.id = id
        self.uid = uid
        self.name = name
    }
}

public enum MicrophoneChoice {
    /// The device to open: the saved one when it is connected, else nil (system default).
    public static func resolve(uid: String?, in devices: [AudioInputDevice]) -> AudioInputDevice? {
        guard let uid else { return nil }
        return devices.first { $0.uid == uid }
    }

    /// What Settings shows for the saved choice.
    public static func label(uid: String?, in devices: [AudioInputDevice]) -> String {
        guard let uid else { return "System default" }
        return resolve(uid: uid, in: devices)?.name ?? "Not connected, using the system default"
    }
}

extension String {
    /// At most `n` Unicode scalars. The brain counts Python code points, which
    /// are Unicode scalars; Swift's `count` counts grapheme clusters, so an
    /// emoji-heavy text of 2000 Characters can be far over 2000 code points.
    public func prefixScalars(_ n: Int) -> String {
        guard unicodeScalars.count > n else { return self }
        var v = String.UnicodeScalarView()
        v.append(contentsOf: unicodeScalars.prefix(n))
        return String(v)
    }
}

/// Wire limits shared with the brain (Python), in Unicode scalars.
public enum WireLimits {
    /// `memory.set` text (MAX_MEMORY_CHARS in server/session.py).
    public static let memoryChars = 2_000
    /// `answer.insert` text and one `type` line (MAX_TYPE_CHARS in commands.py).
    public static let typeChars = CommandParser.maxTypeChars
}

/// The answer Freefall gave in words, made ready to copy or insert.
public enum AnswerText {
    /// What Insert types: one line, so typing never presses Return (which
    /// sends in chat apps), whitespace collapsed, and Unicode control and
    /// format characters (bidi overrides, zero-width marks, escapes) removed.
    /// Copy keeps the exact text. The brain applies the same rule.
    public static func forInsert(_ text: String) -> String? {
        let words = text.components(separatedBy: .whitespacesAndNewlines).map { w -> String in
            var s = String.UnicodeScalarView()
            s.append(contentsOf: w.unicodeScalars.filter {
                $0.properties.generalCategory != .control && $0.properties.generalCategory != .format
            })
            return String(s)
        }
        let t = words.filter { !$0.isEmpty }.joined(separator: " ")
        guard !t.isEmpty else { return nil }
        return t.prefixScalars(CommandParser.maxTypeChars)
    }

    /// The command line the brain runs for Insert (same quoting as the parser reads).
    public static func typeLine(_ text: String) -> String? {
        guard let t = forInsert(text) else { return nil }
        let q = t.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        return "type \"\(q)\""
    }
}
