import Foundation
import Observation

@MainActor
@Observable
final class AudioViewModel {
    private struct ActiveOperation {
        let id: UUID
        let snapshot: AudioReadinessState.ActivitySnapshot
    }

    struct TranscriptionModelDetails: Equatable, Sendable {
        let displayName: String
        let badge: String
        let summary: String
        let isRecommended: Bool
    }

    enum Mode: String, CaseIterable, Identifiable {
        case dictation
        case speech

        var id: String { rawValue }
        var label: String {
            switch self {
            case .dictation: return String(localized: "Speech to Text")
            case .speech: return String(localized: "Text to Speech")
            }
        }

        /// The AX identifier suffix, kept separate from ``label`` so the
        /// harness never has to quote a control name: the golden flows address
        /// controls by identifier as bare shell words, and the labels now carry
        /// spaces ("Speech to Text").
        var axName: String {
            switch self {
            case .dictation: return "Dictation"
            case .speech: return "Speech"
            }
        }
    }

    var mode: Mode = .dictation
    var audioModels: [ModelEntry] = []
    var catalogLoaded = false
    var selectedTranscriptionAlias = ""
    var selectedSpeechAlias = ""

    var speechText = ""
    var voices: [String] = []
    var selectedVoice = ""
    var speed = 1.0
    var synthesizedAudio: SynthesizedAudio?

    var activeOperation: AudioReadinessState.ActivitySnapshot? {
        activeOperations.last?.snapshot
    }

    func activeOperation(for alias: String) -> AudioReadinessState.ActivitySnapshot? {
        activeOperations.reversed().first { $0.snapshot.alias == alias }?.snapshot
    }
    private(set) var previewingVoice: String?
    var errorMessage: String?
    private var activeOperations: [ActiveOperation] = []

    private let server: ServerManager
    private let client: AudioClient
    private let artifactStore: AudioArtifactStore
    private let onProductValueDelivered: @MainActor (ProductValueKind) -> Void

    init(server: ServerManager, client: AudioClient = AudioClient(),
         artifactStore: AudioArtifactStore = AudioArtifactStore(),
         onProductValueDelivered: @escaping @MainActor (ProductValueKind) -> Void = { _ in }) {
        self.server = server
        self.client = client
        self.artifactStore = artifactStore
        self.onProductValueDelivered = onProductValueDelivered
    }

    var transcriptionModels: [ModelEntry] {
        Self.deduplicatedTranscriptionModels(transcriptionSelectionModels)
    }

    /// Selection uses stable deduplicated entries. An invalid selection defaults
    /// to the recommended model, then a cached Whisper model in quality order,
    /// then the first cached or first available model. Valid selections are kept.
    private var transcriptionSelectionModels: [ModelEntry] {
        let candidates = ModelSelectionPurpose.speechToText.entries(in: audioModels).filter {
            ModelCatalog.isDesktopAudioAliasVisible($0.alias)
        }
        return Self.stablyDeduplicatedTranscriptionModels(candidates)
    }

    var speechModels: [ModelEntry] {
        // The signed desktop sidecar intentionally bundles the compact MLX
        // audio core, not Kokoro's spaCy/espeak language stack or F5 cloning.
        // Qwen3 CustomVoice is reference-free, has real named speakers, and
        // runs entirely on dependencies in the desktop audio extra.
        ModelSelectionPurpose.textToSpeech.entries(in: audioModels)
    }

    var isBusy: Bool {
        !activeOperations.isEmpty
    }

    var isLoadingVoices: Bool {
        activeOperations.contains { $0.snapshot.activity == .loadingVoices }
    }

    var isSynthesizing: Bool {
        activeOperations.contains { $0.snapshot.activity == .synthesizing }
    }

    func refreshCatalog(
        entriesProvider: (URL) async -> [ModelEntry] = { await ModelCatalog.audioEntries(binary: $0) }
    ) async {
        guard !Task.isCancelled else { return }
        guard let binary = server.binaryPath else {
            audioModels = []
            catalogLoaded = true
            return
        }
        let entries = await entriesProvider(binary)
        guard !Task.isCancelled else { return }
        audioModels = entries
        catalogLoaded = true
        resolveSelections()
    }

    func selectSpeechModel(_ alias: String) {
        guard alias != selectedSpeechAlias else { return }
        selectedSpeechAlias = alias
        voices = []
        selectedVoice = ""
        synthesizedAudio = nil
        errorMessage = nil
    }

    func loadVoices() async -> Bool {
        guard !isBusy,
              let entry = speechModels.first(where: { $0.alias == selectedSpeechAlias }) else {
            return false
        }
        let operationID = beginOperation(alias: entry.alias, activity: .loadingVoices)
        errorMessage = nil
        defer { finishOperation(operationID) }
        guard await ensureVoiceLane(
            alias: entry.alias,
            hfPath: entry.hfRepo
        ) else {
            errorMessage = "The speech model couldn't start. Audio support may be unavailable in this app build."
            return false
        }
        do {
            let loaded = try await client.voices(
                model: entry.alias,
                port: server.activePort,
                bearer: server.activeBearer
            )
            guard !loaded.isEmpty else {
                errorMessage = "This model did not report any available voices."
                return false
            }
            voices = loaded
            if !loaded.contains(selectedVoice) { selectedVoice = loaded[0] }
            return true
        } catch {
            errorMessage = Self.message(for: error)
            return false
        }
    }

    func synthesize() async {
        let trimmed = speechText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !isBusy, !trimmed.isEmpty,
              let entry = speechModels.first(where: { $0.alias == selectedSpeechAlias }) else {
            return
        }
        if voices.isEmpty {
            guard await loadVoices() else { return }
        }
        guard !selectedVoice.isEmpty else { return }

        let operationID = beginOperation(alias: entry.alias, activity: .synthesizing)
        errorMessage = nil
        synthesizedAudio = nil
        defer { finishOperation(operationID) }
        guard await ensureVoiceLane(
            alias: entry.alias,
            hfPath: entry.hfRepo
        ) else {
            errorMessage = "The speech model is no longer running. Load its voices and try again."
            return
        }
        do {
            let audio = try await client.synthesize(
                text: trimmed,
                model: entry.alias,
                voice: selectedVoice,
                speed: speed,
                port: server.activePort,
                bearer: server.activeBearer
            )
            guard !Task.isCancelled, !audio.data.isEmpty else { return }
            synthesizedAudio = audio
            artifactStore.insert(
                audio, text: trimmed, voice: selectedVoice, modelAlias: entry.alias
            )
            onProductValueDelivered(.synthesizedSpeech)
        } catch {
            errorMessage = Self.message(for: error)
        }
    }

    func previewVoice(_ voice: String) async -> SynthesizedAudio? {
        guard !isBusy, voices.contains(voice),
              let entry = speechModels.first(where: { $0.alias == selectedSpeechAlias }) else {
            return nil
        }

        previewingVoice = voice
        let operationID = beginOperation(alias: entry.alias, activity: .previewingVoice)
        errorMessage = nil
        defer {
            previewingVoice = nil
            finishOperation(operationID)
        }

        guard await ensureVoiceLane(
                  alias: entry.alias,
                  hfPath: entry.hfRepo
              ),
              !Task.isCancelled else {
            if !Task.isCancelled {
                errorMessage = "The speech model is no longer running. Load its voices and try again."
            }
            return nil
        }

        do {
            return try await client.synthesize(
                text: Self.previewText(for: voice),
                model: entry.alias,
                voice: voice,
                speed: speed,
                port: server.activePort,
                bearer: server.activeBearer
            )
        } catch {
            if !Task.isCancelled {
                errorMessage = Self.message(for: error)
            }
            return nil
        }
    }

    static func voiceDetails(for voice: String) -> String {
        switch voice.lowercased() {
        case "vivian", "serena": return String(localized: "Chinese · Female")
        case "uncle_fu": return String(localized: "Chinese · Male")
        case "dylan": return String(localized: "Chinese · Beijing · Male")
        case "eric": return String(localized: "Chinese · Sichuan · Male")
        case "ryan", "aiden": return String(localized: "English · Male")
        case "ono_anna": return String(localized: "Japanese · Female")
        case "sohee": return String(localized: "Korean · Female")
        default: return String(localized: "Multilingual")
        }
    }

    private func beginOperation(
        alias: String,
        activity: AudioReadinessState.Activity
    ) -> UUID {
        let id = UUID()
        activeOperations.append(.init(
            id: id,
            snapshot: .init(alias: alias, activity: activity)
        ))
        return id
    }

    private func finishOperation(_ id: UUID) {
        activeOperations.removeAll { $0.id == id }
    }

    /// Product-facing guidance for the Speech to Text picker. The engine's
    /// alias catalog is deliberately technical; this layer answers the user's
    /// actual question: which model fits my language and speed/quality needs?
    /// Keep the fallback useful so a newly added engine alias never lands in
    /// the UI as an unexplained name.
    nonisolated static func transcriptionDetails(
        alias: String,
        family: String?
    ) -> TranscriptionModelDetails {
        let normalized = alias.lowercased()
        switch normalized {
        case DictationController.builtInAlias:
            return .init(
                displayName: "TinyASR",
                badge: String(localized: "Chinese + English"),
                summary: String(localized: "Text appears as soon as you stop talking. Handles Chinese and English in one sentence. Included with Rapid."),
                isRecommended: true
            )
        case "whisper", "whisper-1", "whisper-large-v3":
            return .init(
                displayName: "Whisper Large v3",
                badge: String(localized: "best quality"),
                summary: String(localized: "Highest-accuracy Whisper model. Supports 99+ languages and difficult accents."),
                isRecommended: false
            )
        case "whisper-large-v3-turbo":
            return .init(
                displayName: "Whisper Large v3 Turbo",
                badge: String(localized: "balanced"),
                summary: String(localized: "Near Large v3 accuracy with much faster transcription. Supports 99+ languages."),
                isRecommended: true
            )
        case "whisper-medium":
            return .init(
                displayName: "Whisper Medium",
                badge: String(localized: "multilingual"),
                summary: String(localized: "Good multilingual accuracy with lower memory use than the Large models."),
                isRecommended: false
            )
        case "whisper-small":
            return .init(
                displayName: "Whisper Small",
                badge: String(localized: "fast"),
                summary: String(localized: "Fast, lightweight multilingual transcription for everyday dictation."),
                isRecommended: false
            )
        case "whisper-base":
            return .init(
                displayName: "Whisper Base",
                badge: String(localized: "low memory"),
                summary: String(localized: "A compact multilingual model for older Macs. Faster, with lower accuracy."),
                isRecommended: false
            )
        case "parakeet-v3", "parakeet-tdt-0.6b-v3":
            return .init(
                displayName: "Parakeet TDT v3",
                badge: String(localized: "25 languages"),
                summary: String(localized: "Fast transcription across 25 European languages with automatic language detection. Chinese is not supported."),
                isRecommended: false
            )
        case "parakeet", "parakeet-tdt-0.6b", "parakeet-tdt-0.6b-v2":
            return .init(
                displayName: "Parakeet TDT v2",
                badge: String(localized: "English"),
                summary: String(localized: "English-only transcription. Very fast with strong punctuation and capitalization."),
                isRecommended: false
            )
        case "qwen3-asr", "qwen3-asr-1.7b":
            return .init(
                displayName: "Qwen3 ASR 1.7B",
                badge: String(localized: "code-switching"),
                summary: String(localized: "Strong Chinese and English code-switching, punctuation, and custom vocabulary hints."),
                isRecommended: false
            )
        case "qwen3-asr-0.6b":
            return .init(
                displayName: "Qwen3 ASR 0.6B",
                badge: String(localized: "fast"),
                summary: String(localized: "A smaller, faster Chinese and English model with a modest accuracy tradeoff."),
                isRecommended: false
            )
        case "sensevoice", "sensevoice-small":
            return .init(
                displayName: "SenseVoice Small",
                badge: String(localized: "Asian languages"),
                summary: String(localized: "Fast Chinese, Cantonese, Japanese, Korean, and English recognition with sound-event tags."),
                isRecommended: false
            )
        case "granite-speech", "granite-speech-5.0-470m-turboctc":
            return .init(
                displayName: "Granite Speech 5.0",
                badge: String(localized: "fast"),
                summary: String(localized: "Very fast transcription with punctuation for English, French, German, Spanish, Portuguese, Italian, and Japanese. Chinese is not supported."),
                isRecommended: false
            )
        case "firered-asr2", "fireredasr2-aed":
            return .init(
                displayName: "FireRedASR2",
                badge: String(localized: "Chinese"),
                summary: String(localized: "High-accuracy Mandarin and Chinese dialect transcription with English code-switching. Output has no punctuation."),
                isRecommended: false
            )
        case "nemotron-asr", "nemotron-3.5-asr-streaming-0.6b":
            return .init(
                displayName: "Nemotron ASR 0.6B",
                badge: String(localized: "40 languages"),
                summary: String(localized: "Fast multilingual transcription with punctuation across 40 languages."),
                isRecommended: false
            )
        default:
            let familyName = family?
                .replacingOccurrences(of: "_", with: " ")
                .capitalized ?? String(localized: "Speech")
            return .init(
                displayName: alias,
                badge: familyName,
                summary: String(localized: "Local speech-to-text model. Runs offline after its first download."),
                isRecommended: false
            )
        }
    }

    /// The engine exposes compatibility aliases for API and CLI callers, but
    /// a visual picker should not show the same checkpoint three times. Group
    /// by HF repo and keep the explicit product alias where one exists.
    static func deduplicatedTranscriptionModels(_ entries: [ModelEntry]) -> [ModelEntry] {
        let deduplicated = stablyDeduplicatedTranscriptionModels(entries)
        let position = Dictionary(
            uniqueKeysWithValues: deduplicated.enumerated().map {
                let key = transcriptionModelKey($1)
                return (key, $0)
            }
        )
        return deduplicated.sorted { lhs, rhs in
            let lhsRecommended = transcriptionDetails(
                alias: lhs.alias, family: lhs.audioFamily
            ).isRecommended
            let rhsRecommended = transcriptionDetails(
                alias: rhs.alias, family: rhs.audioFamily
            ).isRecommended
            if lhsRecommended != rhsRecommended { return lhsRecommended }
            if lhs.cached != rhs.cached { return lhs.cached }
            let lhsKey = transcriptionModelKey(lhs)
            let rhsKey = transcriptionModelKey(rhs)
            return position[lhsKey, default: .max] < position[rhsKey, default: .max]
        }
    }

    static func stablyDeduplicatedTranscriptionModels(
        _ entries: [ModelEntry]
    ) -> [ModelEntry] {
        var order: [[String]] = []
        var representative: [[String]: ModelEntry] = [:]

        for entry in entries {
            let key = transcriptionModelKey(entry)
            guard let current = representative[key] else {
                order.append(key)
                representative[key] = entry
                continue
            }
            var chosen = transcriptionAliasPriority(entry.alias)
                < transcriptionAliasPriority(current.alias) ? entry : current
            chosen.searchAliases = current.searchAliases.union(entry.searchAliases)
                .union([current.alias, entry.alias]).subtracting([chosen.alias])
            representative[key] = chosen
        }
        return order.compactMap { representative[$0] }
    }

    private static func transcriptionModelKey(_ entry: ModelEntry) -> [String] {
        ["\(entry.kind)", entry.hfRepo?.lowercased() ?? "alias:\(entry.alias.lowercased())",
         entry.sourceSubfolder ?? ""]
    }

    private static func transcriptionAliasPriority(_ alias: String) -> Int {
        switch alias.lowercased() {
        case "whisper-large-v3", "parakeet", "parakeet-v3", "qwen3-asr", "sensevoice",
             "granite-speech", "firered-asr2", "nemotron-asr":
            return 0
        case "whisper", "whisper-1", "parakeet-tdt-0.6b",
             "parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v3",
             "qwen3-asr-1.7b", "sensevoice-small", "granite-speech-5.0-470m-turboctc",
             "fireredasr2-aed", "nemotron-3.5-asr-streaming-0.6b":
            return 2
        default:
            return 1
        }
    }

    static func previewText(for voice: String) -> String {
        switch voice.lowercased() {
        case "vivian", "serena", "uncle_fu", "dylan", "eric":
            return "你好，这是我的声音，很高兴认识你。"
        case "ono_anna":
            return "こんにちは、私の声を聞いてください。"
        case "sohee":
            return "안녕하세요, 제 목소리를 들어 보세요."
        default:
            return "Hello, this is a preview of my voice."
        }
    }

    /// Ensure a server is reachable for a voice (STT/TTS) request, reusing the
    /// app's primary LLM/VLM process so speech co-loads alongside the chat
    /// model instead of replacing it.
    ///
    /// See ``ServerManager.ensureVoiceLane`` for the co-load-or-fallback
    /// contract. Returns false only when no server can be brought up at all
    /// (e.g. the voice model's weights couldn't start), mirroring the old swap
    /// contract so call sites can keep their error messaging.
    func ensureVoiceLane(alias: String, hfPath: String?) async -> Bool {
        await server.ensureVoiceLane(alias: alias, hfPath: hfPath)
    }

    func resolveSelections() {
        if !transcriptionSelectionModels.contains(where: {
            $0.alias == selectedTranscriptionAlias
        }) {
            selectedTranscriptionAlias = defaultTranscriptionAlias(from: transcriptionSelectionModels)
        }
        if !speechModels.contains(where: { $0.alias == selectedSpeechAlias }) {
            selectedSpeechAlias = defaultSpeechAlias(from: speechModels)
        }
    }

    private func defaultTranscriptionAlias(from entries: [ModelEntry]) -> String {
        if let recommended = entries.first(where: {
            Self.transcriptionDetails(alias: $0.alias, family: $0.audioFamily).isRecommended
        }) { return recommended.alias }
        let whisperQualityOrder = [
            "whisper-large-v3-turbo", "whisper-large-v3", "whisper-medium", "whisper-small", "whisper-base",
        ]
        for alias in whisperQualityOrder where entries.contains(where: { $0.alias == alias && $0.cached }) {
            return alias
        }
        return entries.first(where: { $0.cached })?.alias ?? entries.first?.alias ?? ""
    }

    /// Speech selection is not persisted, so prefer cached models on each launch.
    private func defaultSpeechAlias(from entries: [ModelEntry]) -> String {
        if let cached = entries.first(where: { $0.cached }) { return cached.alias }
        for alias in ["qwen3-tts-4bit", "qwen3-tts-6bit", "qwen3-tts"] where entries.contains(where: { $0.alias == alias }) { return alias }
        return entries.first?.alias ?? ""
    }

    private static func message(for error: Error) -> String {
        if let localized = error as? LocalizedError, let message = localized.errorDescription {
            return message
        }
        return error.localizedDescription
    }
}
