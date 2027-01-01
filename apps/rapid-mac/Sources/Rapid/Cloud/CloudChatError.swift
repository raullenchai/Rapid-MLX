import Foundation

/// Why a cloud answer did not arrive, in terms of what the person can do.
enum CloudChatError: Error, Equatable, Sendable {
    case signIn
    /// The person turned the cloud off in Settings.
    case turnedOff
    case outOfCredit
    /// The free credit does not cover this model; added credit does.
    case needsAddedCredit
    /// Too many requests, or the model is at capacity.
    case busy
    /// The model is no longer offered: read the account again.
    case modelUnavailable
    /// Offline or a passing service problem. The message is kept.
    case temporary
    case notAvailableYet
    case failed(code: String)
}

extension CloudChatError {
    init(_ error: CloudAccountError) {
        self = switch error {
        case .notConnected, .revoked: .signIn
        case .notAvailableYet: .notAvailableYet
        case .offline, .tryAgain: .temporary
        case .clockIsOff: .failed(code: "clock_skew")
        case .accountUnavailable: .failed(code: "account_unavailable")
        case .unexpected(let code): .failed(code: code)
        }
    }

    /// What the harness reports when the service refused or broke off a turn.
    /// Nil for a failure that has nothing to do with the service.
    init?(harnessCode: String?) {
        switch harnessCode {
        case "cloud_key_rejected": self = .signIn
        case "cloud_out_of_credit": self = .outOfCredit
        case "cloud_needs_added_credit": self = .needsAddedCredit
        case "cloud_busy": self = .busy
        case "cloud_model_unavailable": self = .modelUnavailable
        case "cloud_unavailable": self = .temporary
        case "cloud_refused": self = .failed(code: "refused")
        default: return nil
        }
    }
}
