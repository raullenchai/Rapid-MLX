import AppKit
import SwiftUI

/// The chat box's microphone. While it listens, it becomes a meter with
/// "Done", which sends what was said. Esc keeps it in the chat box instead.
struct VoiceInputButton: View {
    let session: VoiceInputSession
    let start: () -> Void
    let send: () -> Void

    var body: some View {
        Button {
            if session.isActive { session.finish(onlyIfHeard: true, then: send) } else { start() }
        } label: {
            if session.isActive {
                HStack(spacing: 6) {
                    if session.phase == .listening {
                        VoiceLevelMeter(level: session.level)
                    } else {
                        ProgressView().controlSize(.mini)
                    }
                    Text("Done").font(.system(size: 12, weight: .semibold))
                }
                .foregroundStyle(RapidTheme.onBrandPrimary)
                .padding(.horizontal, 10)
                .frame(height: 28)
                .background(Capsule().fill(RapidTheme.brandPrimary))
            } else {
                Image(systemName: "mic")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Color.primary)
                    .frame(width: 28, height: 28)
                    .background(Circle().fill(Color.primary.opacity(0.06)))
            }
        }
        .buttonStyle(.plain)
        .disabled(session.phase == .finishing)
        .help(session.isActive
            ? String(localized: "Stop and send") : String(localized: "Speak instead of typing"))
        .accessibilityLabel(session.isActive
            ? String(localized: "Finish voice input") : String(localized: "Voice input"))
        .accessibilityIdentifier("ChatView.VoiceInput")
        .onChange(of: session.phase) { old, new in
            if new == .listening { VoiceOverAnnouncer.announce(String(localized: "Listening")) }
            if new == .idle, old != .idle { VoiceOverAnnouncer.announce(String(localized: "Voice input finished")) }
        }
    }
}

/// Ends a recording when the user types, opens another chat or leaves this one.
struct VoiceInputLifecycle: ViewModifier {
    let session: VoiceInputSession
    let draft: String
    let conversationID: UUID

    func body(content: Content) -> some View {
        content
            .onChange(of: draft) { _, text in session.draftChanged(to: text) }
            .onChange(of: conversationID) { _, _ in
                session.cancel()
                session.dismissNotice()
            }
            .onDisappear { session.cancel() }
    }
}

/// Says why voice input did not work, with the one step that fixes it.
struct VoiceInputNotice: View {
    let session: VoiceInputSession

    var body: some View {
        switch session.notice {
        case .microphoneDenied:
            InlineNotice(
                message: String(localized: "Rapid can't use the microphone yet. Turn it on for Rapid-MLX Desktop in System Settings."),
                tone: .warning,
                actionTitle: String(localized: "Open Settings"),
                actionIdentifier: "ChatView.VoiceInput.OpenSettings",
                action: {
                    session.dismissNotice()
                    if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
                        NSWorkspace.shared.open(url)
                    }
                }
            )
        case .nothingHeard:
            InlineNotice(
                message: String(localized: "Didn't hear anything. Check that the right microphone is selected, then try again."),
                tone: .info
            )
        case .failed:
            InlineNotice(
                message: String(localized: "Voice input stopped unexpectedly. Try again."),
                tone: .error
            )
        case .languageUnavailable(let language):
            InlineNotice(
                message: String(localized: "Couldn't download \(VoiceLanguagePacks.name(of: language)). Check your internet connection and try again."),
                tone: .warning
            )
        case nil:
            if let language = session.fetching {
                InlineNotice(
                    message: String(localized: "Downloading \(VoiceLanguagePacks.name(of: language)). This happens once; you can keep talking."),
                    tone: .info
                )
            }
        }
    }
}

struct VoiceLevelMeter: View {
    let level: Float

    var body: some View {
        HStack(spacing: 2) {
            ForEach([0.55, 1, 0.75], id: \.self) { weight in
                Capsule()
                    .frame(width: 2.5, height: 4 + 10 * min(1, CGFloat(level) * 2.5) * weight)
            }
        }
        .frame(height: 14)
        .accessibilityHidden(true)
    }
}
