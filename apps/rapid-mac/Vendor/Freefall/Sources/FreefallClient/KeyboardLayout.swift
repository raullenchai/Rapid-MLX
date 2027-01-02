import Carbon
import Foundation
import FreefallCore

public struct KeyStroke: Equatable, Sendable {
    public let code: UInt16
    public let flags: UInt64

    public init(code: UInt16, flags: UInt64 = 0) {
        self.code = code
        self.flags = flags
    }
}

/// Maps characters to virtual key codes and required modifier flags for the
/// user's current keyboard layout. Virtual key codes are positions, not letters:
/// on AZERTY, code 0 is "q", so `press cmd+a` must not send code 0 blindly
/// (that would be cmd+q). On ISO layouts punctuation like "=", "/", "[", "]"
/// and "`" needs Shift or Option on main keyboard keys rather than ANSI
/// positions or numeric keypad codes.
///
/// Carbon's TIS APIs assert that they run on the main thread, while `Executor`
/// runs on a background queue (`freefall.exec`). We therefore populate and
/// refresh the lookup table exclusively on the main thread (on warm-up and
/// whenever `kTISNotifySelectedKeyboardInputSourceChanged` fires) and read the
/// cached table lock-safely from any thread.
public final class KeyboardLayout {
    public static let shared = KeyboardLayout()

    private var cache: [String: KeyStroke] = [:]
    private var layoutID = ""
    private var warmed = false
    private let lock = NSLock()
    private var observer: NSObjectProtocol?

    private init() {
        let noteName = Notification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String)
        observer = DistributedNotificationCenter.default().addObserver(
            forName: noteName,
            object: nil,
            queue: .main
        ) { [weak self] _ in
            self?.refreshOnMain()
        }
        if Thread.isMainThread {
            refreshOnMain()
        } else {
            DispatchQueue.main.async { [weak self] in self?.refreshOnMain() }
        }
    }

    deinit {
        if let observer { DistributedNotificationCenter.default().removeObserver(observer) }
    }

    /// Ensure the layout table is populated on the main thread before background execution.
    public func warmUp() {
        if Thread.isMainThread {
            refreshOnMain()
        } else {
            DispatchQueue.main.sync { self.refreshOnMain() }
        }
    }

    /// Key stroke (code + layer modifiers) that types `char` on the current
    /// layout, or nil when no single key does. Safe to call from any thread.
    public func stroke(for char: String) -> KeyStroke? {
        if Thread.isMainThread {
            refreshOnMain()
        } else {
            lock.lock()
            let needsWarm = !warmed
            lock.unlock()
            if needsWarm { DispatchQueue.main.sync { self.refreshOnMain() } }
        }
        lock.lock()
        defer { lock.unlock() }
        return cache[char.lowercased()]
    }

    /// Key code that types `char` (lowercase) on the current layout, or nil when unavailable.
    public func keyCode(for char: String) -> UInt16? {
        stroke(for: char)?.code
    }

    /// Resolve a grammar key name to its virtual key code and layer modifiers:
    /// single-character keys go through the active layout; named keys keep fixed codes.
    public func resolveStroke(_ key: String) -> KeyStroke? {
        if key.count == 1 { return stroke(for: key) }
        return Keys.codes[key].map { KeyStroke(code: $0) }
    }

    /// Resolve a grammar key name: character keys go through the layout,
    /// named keys (return, tab, arrows, F-keys, modifiers) keep their fixed codes.
    public func resolve(_ key: String) -> UInt16? {
        resolveStroke(key)?.code
    }

    private func refreshOnMain() {
        dispatchPrecondition(condition: .onQueue(.main))
        let kbdType = UInt32(LMGetKbdType())
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue() else {
            lock.lock()
            cache.removeAll()
            layoutID = ""
            warmed = true
            lock.unlock()
            return
        }
        let id = (TISGetInputSourceProperty(source, kTISPropertyInputSourceID)).map {
            Unmanaged<CFString>.fromOpaque($0).takeUnretainedValue() as String
        } ?? ""

        lock.lock()
        let unchanged = warmed && id == layoutID && !cache.isEmpty
        lock.unlock()
        if unchanged { return }

        var next = Self.table(for: source, kbdType: kbdType)
        // For non-Latin layouts (e.g. Cyrillic/Kazakh), merge ASCII-capable
        // fallback keys so Latin shortcuts like `cmd+c` / `cmd+l` still resolve.
        if let ascii = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue() {
            for (k, v) in Self.table(for: ascii, kbdType: kbdType) where next[k] == nil {
                next[k] = v
            }
        }

        lock.lock()
        layoutID = id
        cache = next
        warmed = true
        lock.unlock()
    }

    static func buildTable(probe: (UInt16, UInt32) -> String?) -> [String: KeyStroke] {
        let shiftMod = UInt32((shiftKey >> 8) & 0xff)
        let optionMod = UInt32((optionKey >> 8) & 0xff)
        let shiftFlag = Keys.modifierFlags["shift"] ?? 0
        let optionFlag = Keys.modifierFlags["option"] ?? 0
        let layers: [(ucMod: UInt32, cgFlags: UInt64)] = [
            (0, 0),
            (shiftMod, shiftFlag),
            (optionMod, optionFlag),
            (shiftMod | optionMod, shiftFlag | optionFlag),
        ]
        // Scan main keyboard keys across unshifted/Shift/Option layers before
        // keypad/extended codes so keypad keys never shadow shifted punctuation
        // (e.g. KeypadEquals vs Shift+0 on ISO layouts).
        let mainCodes: [UInt16] = Array(0...50) + [93, 94]
        let auxCodes: [UInt16] = Array(65..<128)
        var out: [String: KeyStroke] = [:]
        for codes in [mainCodes, auxCodes] {
            for layer in layers {
                for code in codes {
                    guard let s = probe(code, layer.ucMod)?.lowercased(),
                          s.count == 1, let u = s.unicodeScalars.first, u.value >= 0x20,
                          out[s] == nil else { continue }
                    out[s] = KeyStroke(code: code, flags: layer.cgFlags)
                }
            }
        }
        return out
    }

    static func table(for source: TISInputSource, kbdType: UInt32) -> [String: KeyStroke] {
        guard let raw = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return [:] }
        let data = Unmanaged<CFData>.fromOpaque(raw).takeUnretainedValue() as Data
        return data.withUnsafeBytes { (buf: UnsafeRawBufferPointer) -> [String: KeyStroke] in
            guard let layout = buf.baseAddress?.assumingMemoryBound(to: UCKeyboardLayout.self) else { return [:] }
            return buildTable { code, ucMod in
                var dead: UInt32 = 0
                var chars = [UniChar](repeating: 0, count: 4)
                var len = 0
                let err = UCKeyTranslate(layout, code, UInt16(kUCKeyActionDown), ucMod, kbdType,
                                         OptionBits(kUCKeyTranslateNoDeadKeysMask), &dead, chars.count, &len, &chars)
                guard err == noErr, len == 1 else { return nil }
                return String(utf16CodeUnits: chars, count: len)
            }
        }
    }

    public var currentLayoutID: String {
        if Thread.isMainThread {
            refreshOnMain()
        } else {
            lock.lock()
            let needsWarm = !warmed
            lock.unlock()
            if needsWarm { DispatchQueue.main.sync { self.refreshOnMain() } }
        }
        lock.lock()
        defer { lock.unlock() }
        return layoutID
    }
}
