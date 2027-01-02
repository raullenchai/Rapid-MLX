import AVFoundation
import Foundation

/// Connection parameters for speaking short assistant replies through Rapid's
/// co-loaded local neural TTS lane (`/v1/audio/speech`, e.g. `qwen3-tts-4bit`).
struct NeuralTTSRoute: Equatable, Sendable {
    let modelAlias: String
    let port: Int
    let bearer: String?
    let speed: Double

    init(modelAlias: String, port: Int, bearer: String?, speed: Double = 1.05) {
        self.modelAlias = modelAlias
        self.port = port
        self.bearer = bearer
        self.speed = speed
    }
}

/// Speech engine that upgrades assistant replies from robotic macOS system
/// speech to Rapid's co-loaded local neural TTS (`Qwen3-TTS`, ~550 ms warm on
/// Apple Silicon) whenever a cached TTS model is available alongside the active
/// loopback server, with instant barge-in cancellation and seamless automatic
/// fallback to ``SystemSpeechEngine``.
@MainActor
final class HybridVoiceSpeechEngine: NSObject, ReplySpeaker.Engine, AVAudioPlayerDelegate {
    typealias SynthesizeHandler = @Sendable (
        _ text: String,
        _ voice: String,
        _ route: NeuralTTSRoute
    ) async throws -> Data

    /// Keep neural synthesis crisp for interactive voice feedback; very long
    /// paragraphs fall back to streaming system speech so playback starts right away.
    static let maxNeuralCharacters = 360

    private let routeProvider: @MainActor () -> NeuralTTSRoute?
    private let fallback: any ReplySpeaker.Engine
    private let synthesize: SynthesizeHandler

    private var generation = 0
    private var synthTask: Task<Void, Never>?
    private var player: AVAudioPlayer?
    private var activePlayerID: ObjectIdentifier?
    private var onFinish: (@MainActor () -> Void)?

    init(
        routeProvider: @escaping @MainActor () -> NeuralTTSRoute?,
        fallback: any ReplySpeaker.Engine = SystemSpeechEngine(),
        synthesize: @escaping SynthesizeHandler = HybridVoiceSpeechEngine.defaultSynthesize
    ) {
        self.routeProvider = routeProvider
        self.fallback = fallback
        self.synthesize = synthesize
        super.init()
    }

    func speak(_ passages: [ReplySpeechText.Passage], onFinish: @escaping @MainActor () -> Void) {
        stop()
        generation += 1
        let gen = generation
        self.onFinish = onFinish

        let joined = passages
            .map(\.text)
            .joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)

        guard !joined.isEmpty,
              joined.count <= Self.maxNeuralCharacters,
              let route = routeProvider() else {
            speakFallback(passages, generation: gen)
            return
        }

        let voice = Self.preferredVoice(for: passages, joinedText: joined)
        let synth = self.synthesize

        synthTask = Task { @MainActor [weak self] in
            guard let self else { return }
            do {
                let wavData = try await synth(joined, voice, route)
                guard !Task.isCancelled, self.generation == gen else { return }
                guard !wavData.isEmpty else {
                    self.speakFallback(passages, generation: gen)
                    return
                }
                try self.playAudio(wavData, generation: gen)
            } catch {
                guard !Task.isCancelled, self.generation == gen else { return }
                self.speakFallback(passages, generation: gen)
            }
        }
    }

    func stop() {
        generation += 1
        synthTask?.cancel()
        synthTask = nil
        if let player {
            player.delegate = nil
            player.stop()
            self.player = nil
        }
        activePlayerID = nil
        onFinish = nil
        fallback.stop()
    }

    /// Selects a natural bilingual Qwen3-TTS speaker (`Serena` for Mandarin/mixed
    /// CJK-English utterances, `Ryan` for English).
    static func preferredVoice(for passages: [ReplySpeechText.Passage], joinedText: String) -> String {
        let hasChinese = passages.contains { ($0.language ?? "").hasPrefix("zh") }
            || joinedText.unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) }
        return hasChinese ? "Serena" : "Ryan"
    }

    private func playAudio(_ data: Data, generation gen: Int) throws {
        let audioPlayer = try AVAudioPlayer(data: data)
        audioPlayer.delegate = self
        guard audioPlayer.prepareToPlay(), audioPlayer.play() else {
            throw CocoaError(.fileReadCorruptFile)
        }
        self.player = audioPlayer
        self.activePlayerID = ObjectIdentifier(audioPlayer)
    }

    private func speakFallback(_ passages: [ReplySpeechText.Passage], generation gen: Int) {
        guard self.generation == gen else { return }
        let finish = self.onFinish
        fallback.speak(passages) { [weak self] in
            guard let self, self.generation == gen else { return }
            self.onFinish = nil
            finish?()
        }
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        let finishedID = ObjectIdentifier(player)
        Task { @MainActor [weak self] in
            guard let self, self.activePlayerID == finishedID else { return }
            self.player = nil
            self.activePlayerID = nil
            let finish = self.onFinish
            self.onFinish = nil
            finish?()
        }
    }

    nonisolated func audioPlayerDecodeErrorDidOccur(_ player: AVAudioPlayer, error: (any Error)?) {
        let finishedID = ObjectIdentifier(player)
        Task { @MainActor [weak self] in
            guard let self, self.activePlayerID == finishedID else { return }
            self.player = nil
            self.activePlayerID = nil
            let finish = self.onFinish
            self.onFinish = nil
            finish?()
        }
    }

    private static let sharedAudioClient = AudioClient()

    private static func defaultSynthesize(
        text: String,
        voice: String,
        route: NeuralTTSRoute
    ) async throws -> Data {
        let result = try await sharedAudioClient.synthesize(
            text: text,
            model: route.modelAlias,
            voice: voice,
            speed: route.speed,
            port: route.port,
            bearer: route.bearer
        )
        return result.data
    }
}
