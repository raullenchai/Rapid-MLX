import AppKit
import FreefallClient
import Observation
import SwiftUI

/// Interactive, nonactivating floating Skydive voice capsule (`NSPanel`).
///
/// Stays unobtrusively at the bottom-center of the screen while Rapid's main
/// window steps out of the way, showing live voice waveform / current action
/// and accepting Pause/Resume, Mic Mute, Expand Window, and Stop clicks
/// without stealing focus from the controlled app.
///
/// Sets `sharingType = .none` so ScreenCaptureKit never captures this HUD as
/// part of the user's desktop frames.
@MainActor
final class LiveCUAHUD {
    enum Phase: Equatable, Sendable {
        case ready
        case thinking
        case working
        case confirming
        case paused
        case stopped
        case failed
    }

    struct State: Equatable {
        var phase: Phase = .ready
        var targetSummary: String = ""
        var statusLine: String = ""
        var partialTranscript: String = ""
        var voicePhase: LiveVoiceSession.Phase = .off
        var voiceLevel: Float = 0
        var isMuted: Bool = false
        var isAssistantSpeaking: Bool = false
        var pauseReason: String? = nil
    }

    struct Actions {
        var onTogglePause: () -> Void
        var onToggleMute: () -> Void
        var onShowWindow: () -> Void = {}
        var onStop: () -> Void
    }

    private static let panelSize = NSSize(width: 476, height: 60)

    private var panel: NSPanel?
    private let model = LiveHUDModel()

    func show(state: State, actions: Actions) {
        model.state = state
        model.actions = actions
        guard panel == nil else { return }

        let hosting = NSHostingView(rootView: LiveCUAHUDView(model: model))
        // Prevent NSHostingView intrinsic-size feedback from resizing NSPanel
        // around maxY on every state tick, which otherwise creeps origin.y upward.
        hosting.sizingOptions = []
        hosting.frame = NSRect(origin: .zero, size: Self.panelSize)

        let panel = NSPanel(
            contentRect: hosting.frame,
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        panel.contentView = hosting
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .statusBar
        panel.ignoresMouseEvents = false
        panel.isMovableByWindowBackground = true
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        panel.isFloatingPanel = true
        // Hide the HUD from ScreenCaptureKit so the vision model never sees or
        // tries to click Rapid's own floating bar.
        panel.sharingType = .none
        OwnWindows.setKind(panel.windowNumber, "voice HUD")

        positionBottomCenter(panel)
        panel.orderFrontRegardless()
        self.panel = panel
    }

    func update(_ state: State) {
        guard model.state != state else { return }
        model.state = state
    }

    var currentFrameForTesting: NSRect? {
        panel?.frame
    }

    func hide() {
        panel?.orderOut(nil)
        panel = nil
    }

    private func positionBottomCenter(_ panel: NSPanel) {
        guard let screen = NSScreen.main ?? NSScreen.screens.first else { return }
        let frame = screen.visibleFrame
        panel.setFrame(
            NSRect(
                x: frame.midX - Self.panelSize.width / 2,
                y: frame.minY + 36,
                width: Self.panelSize.width,
                height: Self.panelSize.height
            ),
            display: false
        )
    }
}

@MainActor
@Observable
private final class LiveHUDModel {
    var state = LiveCUAHUD.State()
    @ObservationIgnored var actions = LiveCUAHUD.Actions(
        onTogglePause: {},
        onToggleMute: {},
        onStop: {}
    )
}

private struct LiveCUAHUDView: View {
    @Bindable var model: LiveHUDModel

    var body: some View {
        HStack(spacing: 12) {
            orbIndicator

            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(phaseTitle)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(.white)
                    if !model.state.targetSummary.isEmpty {
                        Text("· \(model.state.targetSummary)")
                            .font(.system(size: 11.5, weight: .medium))
                            .foregroundStyle(Color.white.opacity(0.65))
                            .lineLimit(1)
                    }
                }
                if !subtitleText.isEmpty {
                    Text(subtitleText)
                        .font(.system(size: 11.5))
                        .foregroundStyle(Color.white.opacity(0.84))
                        .lineLimit(1)
                }
            }

            Spacer(minLength: 8)

            HStack(spacing: 6) {
                if model.state.voicePhase != .off {
                    hudCircleButton(
                        systemName: model.state.isMuted ? "mic.slash.fill" : "mic.fill",
                        tint: model.state.isMuted ? Color.red : Color.white.opacity(0.92),
                        background: Color.white.opacity(0.12),
                        help: model.state.isMuted ? String(localized: "Unmute microphone") : String(localized: "Mute microphone"),
                        accessibilityID: "ComputerUse.HUD.Mute"
                    ) {
                        model.actions.onToggleMute()
                    }
                }

                hudCircleButton(
                    systemName: model.state.phase == .paused ? "play.fill" : "pause.fill",
                    tint: .white,
                    background: Color.white.opacity(0.12),
                    help: model.state.phase == .paused ? String(localized: "Resume") : String(localized: "Pause"),
                    accessibilityID: "ComputerUse.HUD.Pause"
                ) {
                    model.actions.onTogglePause()
                }

                hudCircleButton(
                    systemName: "arrow.up.left.and.arrow.down.right",
                    tint: Color.white.opacity(0.88),
                    background: Color.white.opacity(0.10),
                    help: String(localized: "Show Rapid window"),
                    accessibilityID: "ComputerUse.HUD.ShowWindow"
                ) {
                    model.actions.onShowWindow()
                }

                hudCircleButton(
                    systemName: "xmark",
                    tint: .white,
                    background: Color.red.opacity(0.85),
                    help: String(localized: "Stop"),
                    accessibilityID: "ComputerUse.HUD.Stop"
                ) {
                    model.actions.onStop()
                }
            }
        }
        .padding(.leading, 12)
        .padding(.trailing, 10)
        .frame(width: 468, height: 50)
        .background(
            Capsule(style: .continuous)
                .fill(Color(nsColor: .init(white: 0.08, alpha: 0.94)))
        )
        .overlay(
            Capsule(style: .continuous)
                .strokeBorder(Color.white.opacity(0.14), lineWidth: 1)
        )
        .frame(width: 476, height: 60)
    }

    @ViewBuilder
    private var orbIndicator: some View {
        ZStack {
            Circle()
                .fill(orbGradient)
                .frame(width: 32, height: 32)
            if model.state.phase == .ready
                && !model.state.isAssistantSpeaking
                && (model.state.voicePhase == .listening || model.state.voicePhase == .speakingToAgent) {
                LiveHUDLevelBars(level: model.state.voiceLevel)
            } else {
                Image(systemName: orbSymbol)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(.white)
            }
        }
    }

    private func hudCircleButton(
        systemName: String,
        tint: Color,
        background: Color,
        help: String,
        accessibilityID: String,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(tint)
                .frame(width: 28, height: 28)
                .background(Circle().fill(background))
        }
        .buttonStyle(.plain)
        .help(help)
        .accessibilityIdentifier(accessibilityID)
    }

    private var phaseTitle: String {
        switch model.state.phase {
        case .ready:
            if model.state.isAssistantSpeaking {
                return String(localized: "Speaking…")
            }
            if model.state.voicePhase == .transcribing {
                return String(localized: "Transcribing…")
            }
            return model.state.voicePhase == .speakingToAgent
                ? String(localized: "Listening…")
                : String(localized: "Listening")
        case .thinking:
            return String(localized: "Thinking…")
        case .working:
            return String(localized: "Working…")
        case .confirming:
            return String(localized: "Confirm action")
        case .paused:
            return String(localized: "Paused")
        case .stopped:
            return String(localized: "Stopped")
        case .failed:
            return String(localized: "Error")
        }
    }

    private var subtitleText: String {
        if !model.state.partialTranscript.isEmpty {
            return "“\(model.state.partialTranscript)”"
        }
        if !model.state.statusLine.isEmpty {
            return model.state.statusLine
        }
        return String(localized: "Speak anytime or press Esc twice to stop")
    }

    private var orbSymbol: String {
        switch model.state.phase {
        case .ready:
            if model.state.isAssistantSpeaking { return "speaker.wave.2.fill" }
            if model.state.voicePhase == .transcribing { return "ellipsis" }
            return "waveform"
        case .thinking, .working: return "sparkles"
        case .confirming: return "checkmark.shield.fill"
        case .paused: return "pause.fill"
        case .stopped: return "stop.fill"
        case .failed: return "exclamationmark"
        }
    }

    private var orbGradient: LinearGradient {
        let colors: [Color]
        switch model.state.phase {
        case .ready:
            colors = model.state.voicePhase == .speakingToAgent
                ? [Color.cyan, Color.teal]
                : [Color.teal, Color.blue]
        case .thinking, .working:
            colors = [Color.blue, Color.indigo]
        case .confirming:
            colors = [Color.orange, Color.amberHighlight]
        case .paused:
            colors = [Color.orange, Color.yellow.opacity(0.85)]
        case .stopped, .failed:
            colors = [Color.gray, Color.gray.opacity(0.7)]
        }
        return LinearGradient(colors: colors, startPoint: .topLeading, endPoint: .bottomTrailing)
    }
}

private extension Color {
    static let amberHighlight = Color(red: 0.96, green: 0.68, blue: 0.14)
}

private struct LiveHUDLevelBars: View {
    let level: Float
    private let bars = 4

    var body: some View {
        HStack(alignment: .center, spacing: 2) {
            ForEach(0..<bars, id: \.self) { index in
                let normalized = CGFloat(min(1, max(0, level)))
                let boosted = max(0.22, pow(normalized, 0.45))
                let wave = 0.6 + 0.4 * sin(CGFloat(index) / CGFloat(max(1, bars - 1)) * .pi)
                Capsule()
                    .fill(Color.white.opacity(0.95))
                    .frame(width: 2.3, height: max(4, boosted * 15 * wave))
            }
        }
        .frame(height: 16)
    }
}
