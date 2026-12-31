import SwiftUI

/// First-run setup that carries on while the user is already in Chat.
///
/// "Start chatting" leaves the welcome screen straight away: the download runs
/// in the background and the model starts by itself when it lands. The wizard
/// is unmounted by then, so this record and its driver finish the job.
struct BackgroundSetup: Equatable {
    let choice: QuickstartModelChoice
    /// The weights were already here, so there is no download to wait for.
    let isCached: Bool
    var engineStarted = false

    enum Step: Equatable { case wait, start, finish, abandon }

    /// What to do next. A failed download waits, because Retry reuses the same
    /// record. A cancelled one, or another model being picked, ends it: the
    /// user has taken over.
    func step(
        selectedAlias: String, download: DownloadManager.Job.Status?, server: ServerState
    ) -> Step {
        guard selectedAlias == choice.alias else { return .abandon }
        switch server {
        case .ready(let alias): return alias == choice.alias ? .finish : .abandon
        case .starting(let alias): return alias == choice.alias ? .wait : .abandon
        default: break
        }
        if engineStarted { return .wait }
        switch download {
        case .completed: return .start
        case .cancelled: return .abandon
        case .running, .failed: return .wait
        case nil: return isCached ? .start : .wait
        }
    }

    /// Setup owns this model's start until it is ready, so the composer's
    /// queued message must not start it as well. That includes the moment
    /// after ``engineStarted``, before the server reports that it is starting.
    func startsModel(_ alias: String) -> Bool { alias == choice.alias }
}

/// Drives ``BackgroundSetup`` from the window, which outlives the wizard.
struct BackgroundSetupDriver: ViewModifier {
    let coordinator: QuickstartCoordinator
    let downloads: DownloadManager
    let server: ServerManager
    let selectedAlias: String
    let catalogEntry: ModelEntry?
    let catalogGeneration: UInt

    private struct Key: Equatable {
        let setup: BackgroundSetup?
        let selectedAlias: String
        let download: DownloadManager.Job.Status?
        let server: ServerState
    }

    func body(content: Content) -> some View {
        content.onChange(of: Key(
            setup: coordinator.backgroundSetup,
            selectedAlias: selectedAlias,
            download: coordinator.backgroundSetup.flatMap { downloads.job(for: $0.choice.alias)?.status },
            server: server.state
        )) { old, new in advance(from: old.download, new) }
    }

    private func advance(from oldDownload: DownloadManager.Job.Status?, _ key: Key) {
        guard let setup = key.setup else { return }
        if key.download != oldDownload { reportDownload(key.download, alias: setup.choice.alias) }
        switch setup.step(selectedAlias: key.selectedAlias, download: key.download, server: key.server) {
        case .wait:
            if case .starting = key.server { coordinator.backgroundStartReported() }
        case .finish: coordinator.finishBackgroundSetup()
        case .abandon: coordinator.abandonBackgroundSetup()
        case .start:
            let token = coordinator.done ? nil : coordinator.desktopFunnelFlowToken
            let hint = catalogEntry.map {
                ServerManager.CatalogEntryHint(entry: $0, generation: catalogGeneration)
            }
            coordinator.backgroundSetupStartedEngine(Task { @MainActor in
                await QuickstartView.startOnboardingEngine(
                    server: server, flowToken: token, alias: setup.choice.alias,
                    hfPath: setup.choice.hfRepo, catalogEntryHint: hint
                )
            })
        }
    }

    /// The same first-run milestones the wizard's own download step sends.
    private func reportDownload(_ status: DownloadManager.Job.Status?, alias: String) {
        let token = coordinator.done ? nil : coordinator.desktopFunnelFlowToken
        switch status {
        case .completed:
            DesktopFunnelReporter.enqueue(.modelDownloadCompleted, flowToken: token)
        case .failed(let message):
            guard let job = downloads.job(for: alias) else { return }
            let failure = QuickstartView.downloadFailure(of: job, message: message)
            DesktopFunnelReporter.enqueue(
                .modelDownloadFailed,
                detail: .download(failure.cause, source: DesktopFunnelReporter.DownloadSourceTag(job.source)),
                flowToken: token
            )
        default: break
        }
    }
}
