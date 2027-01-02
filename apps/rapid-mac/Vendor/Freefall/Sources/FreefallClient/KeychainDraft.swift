import Foundation

/// Editable state for a credential form. The submitted text is retained until
/// the Keychain accepts the replacement.
public struct KeychainDraft {
    public var value = ""
    public private(set) var replacing = false
    public private(set) var saveFailed = false

    public init() {}

    public var canSave: Bool { !trimmedValue.isEmpty }

    public mutating func beginReplacement() {
        replacing = true
        saveFailed = false
    }

    @discardableResult
    public mutating func save(using persist: (String) -> Bool) -> Bool {
        let key = trimmedValue
        guard !key.isEmpty else { return false }
        guard persist(key) else {
            saveFailed = true
            return false
        }
        self = KeychainDraft()
        return true
    }

    private var trimmedValue: String {
        value.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
