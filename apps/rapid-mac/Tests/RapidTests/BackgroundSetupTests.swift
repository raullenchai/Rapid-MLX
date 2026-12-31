import Foundation
import Testing
@testable import Rapid

@Suite("First-run setup in the background")
struct BackgroundSetupTests {
    private let choice = QuickstartCoordinator.defaultChoice
    private var alias: String { choice.alias }

    private func step(
        cached: Bool = false, started: Bool = false, selected: String? = nil,
        download: DownloadManager.Job.Status? = nil, server: ServerState = .idle
    ) -> BackgroundSetup.Step {
        BackgroundSetup(choice: choice, isCached: cached, engineStarted: started)
            .step(selectedAlias: selected ?? alias, download: download, server: server)
    }

    @Test("The model starts once, after its download or straight away when it is already here")
    func startsOnce() {
        #expect(step(download: .running) == .wait)
        #expect(step(download: .completed) == .start)
        #expect(step(started: true, download: .completed) == .wait)
        #expect(step(cached: true) == .start)
        #expect(step(download: nil) == .wait)
        #expect(step(started: true, server: .starting(alias: alias)) == .wait)
        #expect(step(started: true, server: .ready(alias: alias)) == .finish)
    }

    @Test("A failed download can be retried; stopping it or picking another model ends setup")
    func userTakesOver() {
        #expect(step(download: .failed(message: "no network")) == .wait)
        #expect(step(download: .cancelled) == .abandon)
        #expect(step(selected: "other", download: .completed) == .abandon)
        #expect(step(download: .completed, server: .ready(alias: "other")) == .abandon)
        #expect(step(download: .running, server: .starting(alias: "other")) == .abandon)
    }

    @Test("Setup owns only its own model's start")
    func ownsStart() {
        #expect(BackgroundSetup(choice: choice, isCached: false).startsModel(alias))
        #expect(!BackgroundSetup(choice: choice, isCached: false).startsModel("other"))
        #expect(BackgroundSetup(choice: choice, isCached: false, engineStarted: true).startsModel(alias))
    }

    @Test("Choosing another model cancels a start that has not launched; a launched one is left alone")
    @MainActor
    func abandonCancelsPendingStart() async {
        for launched in [false, true] {
            let coordinator = QuickstartCoordinator()
            defer { coordinator._testingReset() }
            coordinator.beginBackgroundSetup(isCached: true)
            let start = Task<Void, Never> { while !Task.isCancelled { await Task.yield() } }
            coordinator.backgroundSetupStartedEngine(start)
            if launched { coordinator.backgroundStartReported() }
            coordinator.abandonBackgroundSetup()
            #expect(start.isCancelled == !launched)
            #expect(coordinator.backgroundSetup == nil)
            #expect(!coordinator.done)
            start.cancel()
        }
    }

    @Test("Setup counts as done only once the model is ready")
    @MainActor
    func finishingMarksDone() {
        let coordinator = QuickstartCoordinator()
        defer { coordinator._testingReset() }
        coordinator.beginBackgroundSetup(isCached: false)
        #expect(!coordinator.done)
        coordinator.finishBackgroundSetup()
        #expect(coordinator.done)
        #expect(coordinator.backgroundSetup == nil)
    }

    @Test("The welcome screen says what it will download, or that nothing is needed")
    func detail() {
        let download = QuickstartView.startChattingDetail(for: choice, isCached: false)
        #expect(download.contains(choice.displayName))
        #expect(download.contains(QuickstartView.sizeText(for: choice)))
        #expect(!QuickstartView.startChattingDetail(for: choice, isCached: true).contains("ownload"))
    }

    @Test("A queued message leaves the start to setup, then sends on ready")
    func queueDoesNotStartTwice() {
        let conversation = UUID()
        var intent = StartAndSendIntent()
        intent.begin(conversationID: conversation, alias: alias, wait: .download)
        func resolve(_ readiness: ModelReadiness, owned: Bool) -> StartAndSendIntent.Resolution {
            intent.resolve(
                readiness: readiness, conversationID: conversation, selectedAlias: alias,
                isStreaming: false, isImportingFiles: false,
                downloadStatus: .completed, startsAfterDownload: owned
            )
        }
        #expect(resolve(.needsStart(alias: alias), owned: true) == .wait)
        // Setup has claimed the start but the engine has not reported yet.
        #expect(resolve(.starting(alias: alias, detail: nil), owned: true) == .wait)
        #expect(resolve(.ready(alias: alias), owned: false) == .send)
    }
}
