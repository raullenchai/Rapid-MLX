import CryptoKit
import Foundation

/// This Mac's identity with the cloud account service.
///
/// The private key never leaves the Mac. The browser page binds the public
/// half to an account, and every account request is signed with the private
/// half, so no password or API key passes through the app's sign-in.
struct CloudDeviceKey: Sendable {
    static let scheme = "qsp-device-v1"

    private let privateKey: Curve25519.Signing.PrivateKey

    init() { privateKey = Curve25519.Signing.PrivateKey() }

    init?(stored: String) {
        guard let raw = Data(base64Encoded: stored),
              let key = try? Curve25519.Signing.PrivateKey(rawRepresentation: raw) else { return nil }
        privateKey = key
    }

    /// Keychain form. Never logged or shown.
    var stored: String { privateKey.rawRepresentation.base64EncodedString() }

    /// 43 characters of unpadded base64url.
    var publicKey: String { privateKey.publicKey.rawRepresentation.base64URLEncodedString() }

    static func signedText(
        method: String, path: String, body: Data, timestamp: Int, nonce: String
    ) -> String {
        let digest = SHA256.hash(data: body).map { String(format: "%02x", $0) }.joined()
        return [scheme, method, path, String(timestamp), nonce, digest].joined(separator: "\n")
    }

    static func newNonce() -> String {
        SymmetricKey(size: .bits128).withUnsafeBytes { Data($0) }.base64URLEncodedString()
    }

    func headers(
        method: String, path: String, body: Data, timestamp: Int, nonce: String = newNonce()
    ) throws -> [String: String] {
        let text = Self.signedText(
            method: method, path: path, body: body, timestamp: timestamp, nonce: nonce
        )
        return [
            "X-QSP-Device-Key": publicKey,
            "X-QSP-Timestamp": String(timestamp),
            "X-QSP-Nonce": nonce,
            "X-QSP-Signature": try privateKey.signature(for: Data(text.utf8)).base64URLEncodedString(),
        ]
    }
}

extension Data {
    func base64URLEncodedString() -> String {
        base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }
}

/// Keeps the device key in the Keychain.
struct CloudDeviceKeyStore: Sendable {
    static let account = "quicksilver-device-key"

    enum Failure: Error, Equatable {
        /// The Keychain is locked or refused. The key may still be there, so
        /// making a new one would silently sign this Mac out.
        case keychainUnavailable
    }

    /// Two first sign-ins at once must end up with the same key.
    private static let creation = NSLock()

    let keychain: any KeychainStoring

    init(keychain: any KeychainStoring = SystemKeychain()) { self.keychain = keychain }

    /// The saved key, or nil when this Mac never started a sign-in.
    func existing() throws -> CloudDeviceKey? {
        switch keychain.readWithoutUserInteraction(account: Self.account) {
        case .found(let value): return CloudDeviceKey(stored: value)
        case .missing: return nil
        case .unavailable: throw Failure.keychainUnavailable
        }
    }

    func existingOrNew() throws -> CloudDeviceKey {
        try Self.creation.withLock {
            if let key = try existing() { return key }
            return try replace()
        }
    }

    /// A revoked key can never be connected again, so the next sign-in needs
    /// a new one.
    @discardableResult
    func replace() throws -> CloudDeviceKey {
        let key = CloudDeviceKey()
        guard keychain.write(account: Self.account, secret: key.stored) else {
            throw Failure.keychainUnavailable
        }
        return key
    }

    /// The next sign-in makes a new key.
    @discardableResult
    func remove() -> Bool { keychain.delete(account: Self.account) }
}
