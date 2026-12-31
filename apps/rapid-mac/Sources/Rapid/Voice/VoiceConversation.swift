import Observation
import SwiftUI

/// Talking with the model hands-free: it listens, sends after a pause, reads
/// the reply aloud, and listens again until the user ends it or stays silent.
///
/// It only decides what comes next. ``VoiceInputSession`` listens,
/// ``ReplySpeaker`` speaks and the chat sends, all as they do without it. The
/// microphone is never open while a reply is read, so the app does not answer
/// itself.
@MainActor
@Observable
final class VoiceConversation {
    enum Phase: Equatable { case off, listening, waiting, speaking }

    /// What the conversation needs from the chat window.
    struct Chat {
        /// Opens the microphone, and sends after a pause.
        var listen: @MainActor () -> Void
        var isListening: @MainActor () -> Bool
        var stopListening: @MainActor () -> Void
        /// Identifies the user's latest message in this chat; it changes when
        /// one is sent.
        var lastSent: @MainActor () -> UUID?
        var isReplying: @MainActor () -> Bool
        /// The reply cannot go on until the user answers a question on screen.
        var isAsking: @MainActor () -> Bool
        /// Says that out loud: the user may not be looking at the screen.
        var announceQuestion: @MainActor () -> Void
        /// Starts reading the finished reply; false when there is none.
        var read: @MainActor () -> Bool
        var isReading: @MainActor () -> Bool
        /// The user wrote something themselves, or left for another chat.
        var isTakenOver: @MainActor () -> Bool
    }

    /// How long without a new word ends a turn. Recognized words arrive in
    /// steps of about 0.3 s and lag after silence, so a pause for thought of
    /// 1.5 s shows up here as nearly 2.4 s.
    static let pause: Duration = .milliseconds(2500)

    private(set) var phase: Phase = .off
    var isOn: Bool { phase != .off }
    @ObservationIgnored private var task: Task<Void, Never>?

    func start(_ chat: Chat) {
        guard !isOn else { return }
        phase = .listening
        task = Task { [weak self] in
            await self?.run(chat)
            // A stopped conversation may already have been followed by another.
            if !Task.isCancelled { self?.phase = .off }
        }
    }

    func stop() {
        task?.cancel()
        task = nil
        phase = .off
    }

    /// Asks for the current state at each step instead of waiting to be told
    /// of a change, so a microphone that fails at once or a very short turn
    /// cannot be missed and leave the conversation hanging.
    private func run(_ chat: Chat) async {
        while !Task.isCancelled {
            phase = .listening
            let before = chat.lastSent()
            chat.listen()
            // A reply that starts meanwhile is a Retry, not this conversation.
            guard await wait(while: { chat.isListening() && !chat.isReplying() }) else { return }
            guard !chat.isListening() else { return chat.stopListening() }
            guard chat.lastSent() != before else { return }
            phase = .waiting
            while chat.isReplying() {
                guard await wait(while: { chat.isReplying() && !chat.isAsking() }) else { return }
                guard chat.isReplying() else { break }
                chat.announceQuestion()
                guard await wait(while: { chat.isReplying() && chat.isAsking() }) else { return }
            }
            guard chat.read() else { return }
            phase = .speaking
            // Also ends when the user cuts the reading short to answer.
            guard await wait(while: chat.isReading), !chat.isTakenOver() else { return }
        }
    }

    /// False once the conversation was stopped.
    private func wait(while condition: @MainActor () -> Bool) async -> Bool {
        while !Task.isCancelled, condition() { try? await Task.sleep(for: .milliseconds(50)) }
        return !Task.isCancelled
    }
}

/// Another chat, another model, a model that stopped, or leaving the chat ends
/// the conversation: it was started for what was on screen then.
struct VoiceConversationLifecycle: ViewModifier {
    let conversationID: UUID
    let alias: String
    let canSend: Bool
    let end: () -> Void

    func body(content: Content) -> some View {
        content
            .onChange(of: conversationID) { _, _ in end() }
            .onChange(of: alias) { _, _ in end() }
            .onChange(of: canSend) { _, canSend in if !canSend { end() } }
            .onDisappear(perform: end)
    }
}

/// Starts a voice conversation; while one runs, shows its turn and ends it.
struct VoiceConversationButton: View {
    let conversation: VoiceConversation
    let level: Float
    let hasDraft: Bool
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
            : hasDraft
            ? String(localized: "Send or clear your message to start a voice conversation")
            : String(localized: "Talk with the model: it answers out loud and listens again"))
        .accessibilityLabel(conversation.isOn
            ? String(localized: "End the voice conversation") : String(localized: "Voice conversation"))
        .accessibilityIdentifier("ChatView.VoiceConversation")
    }
}
