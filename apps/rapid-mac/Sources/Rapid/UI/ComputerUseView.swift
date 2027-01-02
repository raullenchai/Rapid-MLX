import SwiftUI

/// Hosts Rapid's Freefall-backed Skydive Voice & Vision Computer Use workspace.
///
/// Supersedes the legacy goal-form CUA surface while preserving the initializer
/// signature expected by snapshot helpers and tests.
struct ComputerUseView: View {
    @Environment(FreefallCUASession.self) private var freefallSession: FreefallCUASession?
    @Bindable var cuaServer: CUAServerManager
    let cuaViewModel: CUAViewModel?

    init(
        cuaServer: CUAServerManager,
        cuaViewModel: CUAViewModel? = nil
    ) {
        self.cuaServer = cuaServer
        self.cuaViewModel = cuaViewModel
    }

    var body: some View {
        if let freefallSession {
            FreefallCUASection(session: freefallSession)
        } else {
            VStack(spacing: RapidTheme.Space.md) {
                ProgressView().controlSize(.small)
                Text("Preparing Computer Use…")
                    .font(RapidFont.secondary)
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(RapidTheme.surfaceCanvas)
            .accessibilityIdentifier("ComputerUse.Panel")
        }
    }
}
