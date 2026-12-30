import Observation
import SwiftUI

/// Talking with the model hands-free: it listens, sends after a pause, reads
/// the reply aloud, and listens again until the user ends it or stays silent.
///
/// It only decides what comes next. ``VoiceInputSession`` listens,
/// ``ReplySpeaker`` speaks and the chat sends, all as they do without it, and
/// this follows what they are doing. The microphone is never open while a
/// reply is read, so the app does not answer itself.
@MainActor
@Observable
final class VoiceConversation {
    enum Phase: Equatable { case off, listening, waiting, speaking }

    /// How long without a new word ends a turn. Recognized words arrive in
    /// steps of about 0.3 s and lag after silence, so a pause for thought of
    /// 1.5 s shows up here as nearly 2.4 s.
    static let pause: Duration = .milliseconds(2500)

    private(set) var phase: Phase = .off
    var isOn: Bool { phase != .off }

    @ObservationIgnored private var listen: @MainActor () -> Void = {}

    /// - Parameter listen: opens the microphone and sends after a pause.
    func start(listen: @escaping @MainActor () -> Void) {
        guard !isOn else { return }
        self.listen = listen
        phase = .listening
        listen()
    }

    func stop() {
        phase = .off
        listen = {}
    }

    /// The microphone closed: either what was said is on its way, or nothing
    /// was said, the user typed, or listening failed.
    func listeningEnded(sent: Bool) {
        guard phase == .listening else { return }
        if sent { phase = .waiting } else { stop() }
    }

    /// The turn ended. `read` starts reading; without it there is no reply
    /// worth going on from.
    func turnEnded(read: (@MainActor () -> Void)?) {
        guard phase == .waiting else { return }
        guard let read else { return stop() }
        phase = .speaking
        read()
    }

    /// The reply was read, or the user cut it short to answer.
    func readingEnded() {
        guard phase == .speaking else { return }
        phase = .listening
        listen()
    }
}

/// Tells the conversation what the chat, the microphone and the voice are doing.
struct VoiceConversationLifecycle: ViewModifier {
    let conversation: VoiceConversation
    let voice: VoiceInputSession
    let speaker: ReplySpeaker
    let chat: ChatViewModel

    func body(content: Content) -> some View {
        content
            .onChange(of: voice.isActive) { _, active in
                if !active { conversation.listeningEnded(sent: chat.isStreaming) }
            }
            .onChange(of: chat.isStreaming) { _, streaming in
                if !streaming { turnEnded() }
            }
            .onChange(of: speaker.messageID) { _, id in
                if id == nil { conversation.readingEnded() }
            }
            .onChange(of: chat.activeConversationID) { _, _ in conversation.stop() }
            .onDisappear { conversation.stop() }
    }

    private func turnEnded() {
        guard let reply = chat.messages.last, reply.role == .assistant, reply.status == .complete else {
            return conversation.turnEnded(read: nil)
        }
        conversation.turnEnded {
            speaker.toggle(reply.id, text: SelectTextSheet.selectableText(for: reply.content))
        }
    }
}

/// Starts a voice conversation; while one runs, shows its turn and ends it.
struct VoiceConversationButton: View {
    let conversation: VoiceConversation
    let level: Float
    let start: () -> Void
    let end: () -> Void

    var body: some View {
        Button(action: conversation.isOn ? end : start) {
            if conversation.isOn {
                HStack(spacing: 6) {
                    switch conversation.phase {
                    case .speaking: Image(systemName: "speaker.wave.2.fill").font(.system(size: 11))
                    case .waiting: ProgressView().controlSize(.mini)
                    case .listening, .off: VoiceLevelMeter(level: level)
                    }
                    Text("End").font(.system(size: 12, weight: .semibold))
                }
                .foregroundStyle(RapidTheme.onBrandPrimary)
                .padding(.horizontal, 10)
                .frame(height: 28)
                .background(Capsule().fill(RapidTheme.brandPrimary))
            } else {
                Image(systemName: "waveform")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(Color.primary)
                    .frame(width: 28, height: 28)
                    .background(Circle().fill(Color.primary.opacity(0.06)))
            }
        }
        .buttonStyle(.plain)
        .help(conversation.isOn
            ? String(localized: "End the voice conversation")
            : String(localized: "Talk with the model: it answers out loud and listens again"))
        .accessibilityLabel(conversation.isOn
            ? String(localized: "End the voice conversation") : String(localized: "Voice conversation"))
        .accessibilityIdentifier("ChatView.VoiceConversation")
    }
}
