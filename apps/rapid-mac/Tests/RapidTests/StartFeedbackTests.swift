import Foundation
import Testing

@testable import Rapid

/// The first start after an install checks the engine for seconds before a
/// process exists. The window must say the model is starting in that time.
@MainActor
@Suite("Start feedback")
struct StartFeedbackTests {
    @Test func anAcceptedStartShowsAsStartingBeforeTheEngineRuns() async throws {
        let engine = FileManager.default.temporaryDirectory.appendingPathComponent("rapid-slow-engine-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: engine) }
        try "#!/bin/sh\nexec sleep 30\n".write(to: engine, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: engine.path)
        let server = ServerManager(testingState: .stopped, binaryPath: engine)
        server.memorySnapshotProvider = { nil }

        let start = Task { await server.start(alias: "qwen3.5-4b-4bit") }
        let deadline = Date().addingTimeInterval(5)
        while server.readinessState(for: "qwen3.5-4b-4bit") == .stopped, Date() < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(server.readinessState(for: "qwen3.5-4b-4bit") == .starting(alias: "qwen3.5-4b-4bit"))
        #expect(server.state == .stopped)

        // Giving up during the checks brings Start back.
        start.cancel()
        await start.value
        #expect(server.readinessState(for: "qwen3.5-4b-4bit") == .stopped)
    }
}
