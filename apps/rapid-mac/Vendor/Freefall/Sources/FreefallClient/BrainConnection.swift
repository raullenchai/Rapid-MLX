import Foundation
import FreefallCore

/// One WebSocket to the brain (`/v1/session`). Text frames are JSON
/// envelopes, binary frames are media. Callbacks arrive on the main queue.
public final class BrainConnection: NSObject, URLSessionWebSocketDelegate {
    public let url: URL
    public var onEvent: ((Envelope) -> Void)?
    public var onMedia: ((MediaFrame) -> Void)?
    public var onOpen: (() -> Void)?
    public var onClose: ((String) -> Void)?
    var task: URLSessionWebSocketTask?
    lazy var session = URLSession(configuration: .ephemeral, delegate: self, delegateQueue: nil)
    public private(set) var isOpen = false
    public private(set) var sentFrames = 0
    public private(set) var sentEvents = 0

    public init(url: URL) { self.url = url }

    public func connect() {
        let t = session.webSocketTask(with: url)
        t.maximumMessageSize = 16 << 20
        task = t
        t.resume()
        receive()
    }

    public func close() {
        task?.cancel(with: .normalClosure, reason: nil)
        isOpen = false
    }

    /// Tests read outgoing events here (no socket needed).
    var sentTap: ((Envelope) -> Void)?

    public func send(_ env: Envelope) {
        guard let text = try? env.encoded() else { return }
        sentEvents += 1
        sentTap?(env)
        task?.send(.string(text)) { [weak self] err in
            if let err { self?.closed("send failed: \(err.localizedDescription)") }
        }
    }

    public func send(media: MediaFrame) {
        sentFrames += 1
        task?.send(.data(media.encoded())) { [weak self] err in
            if let err { self?.closed("send failed: \(err.localizedDescription)") }
        }
    }

    func receive() {
        guard let t = task else { return }
        t.receive { [weak self] result in
            guard let self else { return }
            switch result {
            case .failure(let e):
                // This usually comes before didCloseWith: keep the close code (public #3540).
                self.closed(Self.dropReason(code: t.closeCode, reason: t.closeReason, error: e.localizedDescription))
            case .success(let msg):
                if case .string(let s) = msg, let env = try? Envelope.decode(s) {
                    DispatchQueue.main.async { self.onEvent?(env) }
                } else if case .data(let d) = msg, let m = try? MediaFrame.decode(d) {
                    DispatchQueue.main.async { self.onMedia?(m) }
                }
                self.receive()
            }
        }
    }

    func closed(_ why: String) {
        guard isOpen || task != nil else { return }
        isOpen = false
        task = nil
        DispatchQueue.main.async { self.onClose?(why) }
    }

    public func urlSession(_ session: URLSession, webSocketTask: URLSessionWebSocketTask, didOpenWithProtocol protocol: String?) {
        isOpen = true
        DispatchQueue.main.async { self.onOpen?() }
    }

    public func urlSession(_ session: URLSession, webSocketTask: URLSessionWebSocketTask,
                           didCloseWith closeCode: URLSessionWebSocketTask.CloseCode, reason: Data?)
    {
        closed(Self.dropReason(code: closeCode, reason: reason, error: nil))
    }

    /// Why the socket went, for the notices (public #3540): the brain's close
    /// code and reason when it sent a close frame, else the error and that no
    /// close frame came. Only those: the reason is the brain's close text, on
    /// one line, at most 123 characters (a close frame's limit).
    static func dropReason(code: URLSessionWebSocketTask.CloseCode, reason: Data?, error: String?) -> String {
        guard code != .invalid else {
            let e = error?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return (e.isEmpty ? "the connection dropped" : e) + " (no close frame)"
        }
        let text = reason.map { String(decoding: $0, as: UTF8.self) } ?? ""
        let line = String(text.split(whereSeparator: \.isNewline).joined(separator: " ").prefix(123))
            .trimmingCharacters(in: .whitespaces)
        return "closed by the brain (\(code.rawValue))" + (line.isEmpty ? "" : ": " + line)
    }
}
