import Foundation
import Testing
@testable import Rapid

@MainActor
@Suite("GitHub star value-moment policy")
struct PromptSchedulerTests {
    @Test("The first card follows 10 successful outcomes, not app launches")
    func initialWorkloadGate() {
        let defaults = isolatedDefaults()
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .zero,
            presentationActive: true
        )

        for _ in 0..<(PromptScheduler.initialWorkloadThreshold - 1) {
            prompt.productValueDelivered(.chatReply)
        }
        #expect(!prompt.isPresented)

        prompt.productValueDelivered(.generatedImage)
        #expect(prompt.isPresented)
        #expect(defaults.integer(forKey: EffectiveUse.Keys.total) == 10)
    }

    @Test("Busy work and competing surfaces preserve the invitation until quiet")
    func waitsForCalmWorkspace() {
        let defaults = isolatedDefaults()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .zero,
            presentationActive: true
        )

        prompt.updatePresentationContext(.init(isBusy: true, hasBlockingSurface: false))
        prompt.productValueDelivered(.dictationTranscript)
        #expect(!prompt.isPresented)

        prompt.updatePresentationContext(.init(isBusy: false, hasBlockingSurface: true))
        #expect(!prompt.isPresented)

        prompt.updatePresentationContext(.ready)
        #expect(prompt.isPresented)

        prompt.updatePresentationContext(.init(isBusy: false, hasBlockingSurface: true))
        #expect(!prompt.isPresented, "a new dialog temporarily tucks away an already-visible card")
        prompt.updatePresentationContext(.ready)
        #expect(!prompt.isPresented, "a shown card is not presented twice in one launch")
    }

    @Test("Later applies a three-day floor and doubles subsequent workload")
    func exponentialDeferral() {
        var currentDate = Date(timeIntervalSince1970: 1_800_000_000)
        let defaults = isolatedDefaults()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let prompt = PromptScheduler(
            defaults: defaults,
            now: { currentDate },
            quietWindow: .zero,
            presentationActive: true
        )

        prompt.productValueDelivered(.chatReply)
        #expect(prompt.isPresented)
        prompt.deferPrompt()
        #expect(!prompt.isPresented)
        #expect(defaults.integer(forKey: PromptScheduler.Keys.baselineSuccessfulActions) == 10)
        #expect(defaults.integer(forKey: PromptScheduler.Keys.nextWorkloadThreshold) == 20)

        for _ in 0..<19 { prompt.productValueDelivered(.chatReply) }
        currentDate.addTimeInterval(PromptScheduler.deferralInterval - 1)
        prompt.productValueDelivered(.chatReply)
        #expect(!prompt.isPresented, "workload alone cannot bypass the cooldown")

        currentDate.addTimeInterval(1)
        let nextLaunch = PromptScheduler(defaults: defaults, now: { currentDate }, quietWindow: .zero, presentationActive: true)
        nextLaunch.startMonitoringUserActivity()
        #expect(nextLaunch.isPresented)
        nextLaunch.deferPrompt()
        #expect(defaults.integer(forKey: PromptScheduler.Keys.nextWorkloadThreshold) == 40)
    }

    @Test("Opening GitHub completes the invitation without account probing")
    func completionIsDurable() {
        let defaults = isolatedDefaults()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .zero,
            presentationActive: true
        )

        prompt.productValueDelivered(.chatReply)
        prompt.repositoryOpened()
        #expect(defaults.bool(forKey: PromptScheduler.Keys.completed))
        #expect(!prompt.isPresented)

        for _ in 0..<500 { prompt.productValueDelivered(.generatedImage) }
        #expect(!prompt.isPresented)
        #expect(defaults.integer(forKey: EffectiveUse.Keys.total) == 510)
    }

    @Test("A successful gh CLI star completes the invitation without a browser handoff")
    func directStarCompletesLocally() async {
        let defaults = isolatedDefaults()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let recorder = DirectStarRecorder()
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .zero,
            presentationActive: true,
            starExecutor: { url in
                await recorder.record(url)
            }
        )

        prompt.productValueDelivered(.chatReply)
        #expect(prompt.isPresented)

        #expect(await prompt.attemptDirectStar() == .starred)
        #expect(await recorder.recordedURL() == GitHubCommunity.repositoryURL)
        #expect(defaults.bool(forKey: PromptScheduler.Keys.completed))
        #expect(!prompt.isPresented)
        #expect(!prompt.isStarring)
    }

    @Test("A failed direct star preserves the browser invitation")
    func directStarFailureFallsBackLater() async {
        let defaults = isolatedDefaults()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .zero,
            presentationActive: true,
            starExecutor: { _ in
                throw GitHubStarCLIError.commandFailed
            }
        )

        prompt.productValueDelivered(.chatReply)
        #expect(prompt.isPresented)

        let directStarResult = await prompt.attemptDirectStar()
        #expect(directStarResult == .unavailable)
        #expect(!defaults.bool(forKey: PromptScheduler.Keys.completed))
        #expect(prompt.isPresented)
        #expect(!prompt.isStarring)
    }

    @Test("A direct star finishing after deferral does not override cadence")
    func deferredDirectStarDoesNotCompleteInvitation() async {
        let defaults = isolatedDefaults()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let promptReference = PromptReference()
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .zero,
            presentationActive: true,
            starExecutor: { _ in
                await promptReference.deferPrompt()
            }
        )
        promptReference.prompt = prompt

        prompt.productValueDelivered(.chatReply)
        #expect(prompt.isPresented)

        let directStarResult = await prompt.attemptDirectStar()
        #expect(directStarResult == .unavailable)
        #expect(!defaults.bool(forKey: PromptScheduler.Keys.completed))
        #expect(!prompt.isPresented)
    }

    @Test("A successful direct star completes after transient hiding")
    func transientlyHiddenDirectStarCompletesLocally() async {
        let defaults = isolatedDefaults()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let promptReference = PromptReference()
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .zero,
            presentationActive: true,
            starExecutor: { _ in
                await promptReference.hidePrompt()
            }
        )
        promptReference.prompt = prompt

        prompt.productValueDelivered(.chatReply)
        #expect(prompt.isPresented)

        let directStarResult = await prompt.attemptDirectStar()
        #expect(directStarResult == .starred)
        #expect(defaults.bool(forKey: PromptScheduler.Keys.completed))
        #expect(!prompt.isPresented)
    }

    @Test("The gh star request pins the canonical host and authenticated-user route")
    func ghStarArgumentsAreCanonical() {
        #expect(GitHubStarCLI.apiArguments() == [
            "api", "--method", "PUT", "--silent",
            "--hostname", "github.com",
            "user/starred/raullenchai/Rapid-MLX"
        ])
        #expect(GitHubStarCLI.trustedExecutablePaths == [
            "/opt/homebrew/bin/gh",
            "/usr/local/bin/gh",
            "/usr/bin/gh"
        ])
    }

    @Test("The default gh executor launches, waits, and reports command status")
    func ghStarExecutorRunsTheSubprocess() async {
        await #expect(throws: Never.self) {
            try await GitHubStarCLI.star(
                GitHubCommunity.repositoryURL,
                executableURL: URL(fileURLWithPath: "/usr/bin/true")
            )
        }

        await #expect(throws: GitHubStarCLIError.commandFailed) {
            try await GitHubStarCLI.star(
                GitHubCommunity.repositoryURL,
                executableURL: URL(fileURLWithPath: "/usr/bin/false")
            )
        }
    }

    @Test("A hung gh child is force-stopped at the configured timeout")
    func ghStarTimeoutKillsHungChild() async throws {
        let executable = FileManager.default.temporaryDirectory
            .appendingPathComponent("rapid-star-hung-gh-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: executable) }
        try Data("#!/bin/sh\nsleep 30\n".utf8).write(to: executable)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755],
            ofItemAtPath: executable.path
        )

        let clock = ContinuousClock()
        let start = clock.now
        await #expect(throws: GitHubStarCLIError.timedOut) {
            try await GitHubStarCLI.star(
                GitHubCommunity.repositoryURL,
                executableURL: executable,
                timeout: .milliseconds(100)
            )
        }
        #expect(clock.now - start < .seconds(3))
    }

    @Test("A timeout stays a timeout when the killed child's exit wins the task group")
    func ghStarTimeoutKeepsCauseWhenExitWins() async throws {
        let executable = FileManager.default.temporaryDirectory
            .appendingPathComponent("rapid-star-timeout-race-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: executable) }
        try Data("#!/bin/sh\nexec /bin/sleep 30\n".utf8).write(to: executable)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755],
            ofItemAtPath: executable.path
        )

        await #expect(throws: GitHubStarCLIError.timedOut) {
            try await GitHubStarCLI.star(
                GitHubCommunity.repositoryURL,
                executableURL: executable,
                timeout: .milliseconds(100),
                afterTimeoutSignal: {
                    // Keep the timeout task from winning by returning first;
                    // the real process-exit waiter must publish its result.
                    try? await Task.sleep(for: .milliseconds(50))
                }
            )
        }
    }

    @Test("Cancelling a gh star request terminates and reaps its child")
    func ghStarCancellationKillsHungChild() async throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("rapid-star-cancel-\(UUID().uuidString)")
        let executable = directory.appendingPathComponent("gh")
        let pidFile = directory.appendingPathComponent("pid")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data("#!/bin/sh\nsleep 30 &\necho \"$$ $!\" > '\(pidFile.path)'\nwait\n".utf8)
            .write(to: executable)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755],
            ofItemAtPath: executable.path
        )

        let request = Task {
            try await GitHubStarCLI.star(
                GitHubCommunity.repositoryURL,
                executableURL: executable,
                timeout: .seconds(30)
            )
        }
        let clock = ContinuousClock()
        let pidDeadline = clock.now.advanced(by: .seconds(3))
        var pids: [pid_t]?
        while pids == nil, clock.now < pidDeadline {
            if let pidText = try? String(contentsOf: pidFile, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines) {
                let fields = pidText.split(separator: " ")
                let parsed = fields.compactMap { pid_t($0) }
                if fields.count == 2, parsed.count == 2 {
                    pids = parsed
                    break
                }
            }
            try await Task.sleep(for: .milliseconds(10))
        }
        request.cancel()
        await #expect(throws: CancellationError.self) {
            try await request.value
        }
        let recordedPIDs = try #require(
            pids,
            "the helper must publish both the shell and descendant PIDs before cancellation"
        )

        let reapDeadline = clock.now.advanced(by: .seconds(3))
        while recordedPIDs.contains(where: { kill($0, 0) == 0 }), clock.now < reapDeadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        for pid in recordedPIDs {
            #expect(kill(pid, 0) == -1 && errno == ESRCH)
        }
    }

    @Test("A second direct star cannot start while the first is in flight")
    func directStarReentryIsRejected() async {
        let defaults = isolatedDefaults()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let gate = DirectStarGate()
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .zero,
            presentationActive: true,
            starExecutor: { _ in
                await gate.wait()
            }
        )

        prompt.productValueDelivered(.chatReply)
        #expect(prompt.isPresented)

        let firstAttempt = Task { await prompt.attemptDirectStar() }
        await gate.waitUntilEntered()
        #expect(await prompt.attemptDirectStar() == .unavailable)
        await gate.release()
        let firstAttemptResult = await firstAttempt.value
        #expect(firstAttemptResult == .starred)
        #expect(!prompt.isStarring)
    }

    @Test("Cancelling a direct star does not trigger browser fallback")
    func directStarCancellationIsDistinctFromFailure() async {
        let defaults = isolatedDefaults()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .zero,
            presentationActive: true,
            starExecutor: { _ in throw CancellationError() }
        )

        prompt.productValueDelivered(.chatReply)
        let result = await prompt.attemptDirectStar()

        #expect(result == .cancelled)
        #expect(prompt.isPresented)
        #expect(!prompt.isStarring)
        #expect(!defaults.bool(forKey: PromptScheduler.Keys.completed))
    }

    @Test("Closing the window suspends presentation and reopening earns a new quiet window")
    func windowLifecycleRestartsQuietWindow() async {
        let defaults = isolatedDefaults()
        let quietWindow = QuietWindowGate()
        defaults.set(9, forKey: EffectiveUse.Keys.total)
        let prompt = PromptScheduler(
            defaults: defaults,
            quietWindow: .seconds(1),
            presentationActive: true,
            waitForQuietWindow: { _ in await quietWindow.wait() }
        )

        prompt.productValueDelivered(.dictationTranscript)
        await settle { quietWindow.pendingCount == 1 }
        #expect(quietWindow.pendingCount == 1)
        prompt.stopMonitoringUserActivity()
        quietWindow.releaseNext()
        for _ in 0..<50 { await Task.yield() }
        #expect(!prompt.isPresented, "an absent window cannot consume the quiet window offscreen")

        prompt.startMonitoringUserActivity()
        await settle { quietWindow.pendingCount == 1 }
        #expect(quietWindow.pendingCount == 1)
        #expect(!prompt.isPresented, "reopening must start a fresh quiet window")
        quietWindow.releaseNext()
        await settle { prompt.isPresented }
        #expect(prompt.isPresented)
        prompt.stopMonitoringUserActivity()
    }

    /// One yield does not promise that the scheduler's own task has run.
    private func settle(until done: () -> Bool) async {
        for _ in 0..<1_000 where !done() { await Task.yield() }
    }

    private func isolatedDefaults() -> UserDefaults {
        let name = "PromptSchedulerTests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: name)!
        defaults.removePersistentDomain(forName: name)
        defaults.set(true, forKey: PromptScheduler.PromoKeys.newsletterCompleted)
        defaults.set(2, forKey: EffectiveUse.Keys.distinctDays)
        defaults.set(Calendar.current.startOfDay(for: Date()), forKey: EffectiveUse.Keys.lastDay)
        return defaults
    }
}

@MainActor
private final class QuietWindowGate {
    private var waiters: [CheckedContinuation<Void, Never>] = []

    var pendingCount: Int { waiters.count }

    func wait() async {
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    func releaseNext() {
        waiters.removeFirst().resume()
    }
}

private actor DirectStarRecorder {
    private var url: URL?

    func record(_ newValue: URL) {
        url = newValue
    }

    func recordedURL() -> URL? {
        url
    }
}

private final class PromptReference: @unchecked Sendable {
    var prompt: PromptScheduler?

    func deferPrompt() async {
        await MainActor.run { prompt?.deferPrompt() }
    }

    func hidePrompt() async {
        await MainActor.run {
            prompt?.updatePresentationContext(.init(isBusy: true, hasBlockingSurface: false))
        }
    }
}

private actor DirectStarGate {
    private var entered = false
    private var continuations: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        entered = true
        await withCheckedContinuation { continuation in
            continuations.append(continuation)
        }
    }

    func waitUntilEntered() async {
        while !entered {
            await Task.yield()
        }
    }

    func release() {
        continuations.forEach { $0.resume() }
        continuations.removeAll()
    }
}
