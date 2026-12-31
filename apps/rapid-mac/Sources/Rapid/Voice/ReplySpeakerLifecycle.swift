import SwiftUI

/// Reading stops when its Stop button goes away, and when the microphone
/// opens, which would otherwise hear it.
struct ReplySpeakerLifecycle: ViewModifier {
    let speaker: ReplySpeaker
    let isReplyShown: Bool
    let isListening: Bool

    func body(content: Content) -> some View {
        content
            .onChange(of: isReplyShown) { _, shown in if !shown { speaker.stop() } }
            .onChange(of: isListening) { _, listening in if listening { speaker.stop() } }
            .onDisappear { speaker.stop() }
    }
}
