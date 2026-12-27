import Foundation
import Network
import os
import Testing
@testable import Rapid

@Suite("Web-search redirects")
struct WebSearchRedirectTests {
    @Test("Same-host and cross-host redirects throw without sending the key to the target",
          arguments: ["127.0.0.1", "localhost"])
    func refusesRedirect(targetHost: String) async throws {
        let target = try #require(LoopbackHTTPReply(status: "200 OK"))
        defer { target.stop() }
        let targetURL = try #require(URL(string: "http://\(targetHost):\(target.port)/target"))
        let origin = try #require(LoopbackHTTPReply(
            status: "302 Found", headers: "Location: \(targetURL.absoluteString)\r\n"
        ))
        defer { origin.stop() }

        var request = try #require(BraveSearchClient.buildRequest(query: "test", apiKey: "test-key", count: 1))
        request.url = URL(string: "http://127.0.0.1:\(origin.port)/search")
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }

        try await ToolNetworkSession.$current.withValue(session) {
            // Confirm the target is reachable with a separate keyless request.
            let (_, response) = try await cappedData(for: URLRequest(url: targetURL), deadline: 5)
            #expect((response as? HTTPURLResponse)?.statusCode == 200)
            #expect(target.requestCount == 1)

            let error = await #expect(throws: NSError.self) {
                _ = try await cappedData(for: request, deadline: 5)
            }
            #expect(error?.domain == "RapidWebSearch")
            #expect(error?.code == 302)
            #expect(error?.localizedDescription.contains("redirect") == true)
            #expect(origin.requestCount == 1)
            #expect(target.requestCount == 1, "The target received a request after the redirect")
        }
    }
}

private final class LoopbackHTTPReply {
    private let listener: NWListener
    private let requests = OSAllocatedUnfairLock(initialState: 0)
    let port: UInt16

    var requestCount: Int { requests.withLock { $0 } }

    init?(status: String, headers: String = "") {
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: .any)
        guard let listener = try? NWListener(using: parameters) else { return nil }
        self.listener = listener
        let ready = DispatchSemaphore(value: 0)
        let queue = DispatchQueue(label: "WebSearchRedirectTests.loopback")
        let response = Data("HTTP/1.1 \(status)\r\n\(headers)Content-Length: 0\r\nConnection: close\r\n\r\n".utf8)
        listener.newConnectionHandler = { [requests] connection in
            connection.start(queue: queue)
            Self.readHeaders(from: connection) {
                requests.withLock { $0 += 1 }
                connection.send(content: response, completion: .contentProcessed { _ in connection.cancel() })
            }
        }
        listener.stateUpdateHandler = { state in
            switch state {
            case .ready, .failed: ready.signal()
            default: break
            }
        }
        listener.start(queue: queue)
        guard ready.wait(timeout: .now() + 2) == .success, let port = listener.port else {
            listener.cancel()
            return nil
        }
        self.port = port.rawValue
    }

    func stop() { listener.cancel() }

    private static func readHeaders(
        from connection: NWConnection, buffered: Data = Data(), onRequest: @escaping @Sendable () -> Void
    ) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 8192) { data, _, isComplete, error in
            let received = buffered + (data ?? Data())
            if received.range(of: Data("\r\n\r\n".utf8)) != nil {
                onRequest()
            } else if isComplete || error != nil || received.count >= 8192 {
                connection.cancel()
            } else {
                readHeaders(from: connection, buffered: received, onRequest: onRequest)
            }
        }
    }
}
