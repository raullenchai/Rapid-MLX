import Foundation

/// One dictation through the bundled engine: it listens while the user speaks,
/// so the text is ready almost as soon as they stop.
struct VoiceDictationRecording: Sendable {
    typealias Make = @MainActor (
        _ terms: [String], _ onEvent: @escaping @Sendable (VoiceTranscriptEvent) -> Void
    ) throws -> any VoiceTranscriber

    let transcriber: any VoiceTranscriber
    private let events: AsyncStream<VoiceTranscriptEvent>
    private let continuation: AsyncStream<VoiceTranscriptEvent>.Continuation

    @MainActor
    init(terms: [String], make: Make) throws {
        let (events, continuation) = AsyncStream.makeStream(of: VoiceTranscriptEvent.self)
        self.events = events
        self.continuation = continuation
        transcriber = try make(terms) { continuation.yield($0) }
    }

    enum Outcome: Equatable {
        case complete(String)
        /// The engine failed or took too long; this is what it had heard by then.
        case partial(String)
        /// The spoken language (a code) could not be downloaded.
        case unavailable(String)
    }

    /// - Parameter onFetching: the language being downloaded, then nil.
    @MainActor
    func finish(
        within limit: Duration = .seconds(10), onFetching: (String?) -> Void = { _ in }
    ) async -> Outcome {
        transcriber.finish()
        func expire(after limit: Duration) -> Task<Void, Never> {
            Task { [continuation] in
                try? await Task.sleep(for: limit)
                if !Task.isCancelled { continuation.finish() }
            }
        }
        var watchdog = expire(after: limit)
        var fetching: String?
        defer {
            watchdog.cancel()
            transcriber.cancel()
        }
        var heard = ""
        for await event in events {
            switch event {
            case .text(let text):
                heard = text
                guard fetching != nil else { continue }
                fetching = nil
                onFetching(nil)
                watchdog.cancel()
                watchdog = expire(after: limit)
            case .fetching(let language):
                fetching = language
                onFetching(language)
                watchdog.cancel()
                watchdog = expire(after: VoiceInputSession.fetchLimit)
            case .unavailable(let language): return .unavailable(language)
            case .finished(let text): return .complete(text)
            case .failed: return .partial(heard)
            }
        }
        if let fetching { return .unavailable(fetching) }
        return .partial(heard)
    }

    func cancel() {
        transcriber.cancel()
        continuation.finish()
    }

    /// The samples of a recording made by ``DictationRecorder``, as the engine reads them.
    static func samples(fromWAV wav: Data) -> Data {
        var samples = [Float]()
        samples.reserveCapacity(wav.count / 2)
        let body = [UInt8](wav.dropFirst(44))
        for index in stride(from: 0, to: body.count - 1, by: 2) {
            samples.append(Float(Int16(littleEndian: Int16(body[index]) | Int16(body[index + 1]) << 8)) / 32_768)
        }
        return samples.withUnsafeBytes { Data($0) }
    }

    /// The bundled engine, or nil in a build without it.
    static func bundled(_ installation: VoiceEngineInstallation? = .bundled) -> Make? {
        guard let installation else { return nil }
        return { terms, onEvent in
            try VoiceHelperTranscriber(
                installation: installation,
                languageHint: VoiceEngineInstallation.languageHint(),
                terms: terms + VoiceEngineInstallation.commonTerms.filter { !terms.contains($0) },
                onEvent: onEvent
            )
        }
    }
}
