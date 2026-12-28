import Foundation

/// Turns one recording into text while it is being spoken.
///
/// The app only knows this interface: 16 kHz mono samples in, text out. The
/// engine behind it is a separate program and can be replaced, or left out of
/// a build, without touching the interface that uses it.
protocol VoiceTranscriber: AnyObject, Sendable {
    /// 16 kHz mono 32-bit float samples. Safe to call from the audio thread.
    func append(_ samples: Data)
    /// No more audio is coming. ``VoiceTranscriptEvent/finished(_:)`` follows.
    func finish()
    /// Abandon the recording. No further events matter.
    func cancel()
}

enum VoiceTranscriptEvent: Equatable, Sendable {
    /// The whole transcript so far. It may still be revised.
    case text(String)
    case finished(String)
    case failed(String)
}

/// Where the bundled voice engine lives, or nil in a build without it.
struct VoiceEngineInstallation: Equatable, Sendable {
    let executable: URL
    let models: URL

    static let bundled = locate(
        in: Bundle.main.bundleURL.appendingPathComponent("Contents", isDirectory: true)
    )

    static func locate(in contents: URL) -> VoiceEngineInstallation? {
        let found = VoiceEngineInstallation(
            executable: contents.appendingPathComponent("Helpers/rapid-voice-input"),
            models: contents.appendingPathComponent("Resources/voice-input", isDirectory: true)
        )
        let files = FileManager.default
        guard files.isExecutableFile(atPath: found.executable.path),
              files.fileExists(atPath: found.models.path) else { return nil }
        return found
    }

    /// The first guess at the spoken language; the engine corrects it from the
    /// audio. Any Chinese in the user's languages also picks the script.
    static func languageHint(preferred: [String] = Locale.preferredLanguages) -> String {
        guard let chinese = preferred.first(where: { $0.hasPrefix("zh") }) else { return "en" }
        let traditional = ["Hant", "-TW", "-HK", "-MO"].contains { chinese.contains($0) }
        return traditional && !chinese.contains("Hans") ? "zh-Hant" : "zh-Hans"
    }

    /// Terms people say to a chat model that sound like ordinary words.
    static let commonTerms = [
        "PR", "main", "merge", "API", "GitHub", "Claude", "ChatGPT", "Qwen", "Python", "JSON", "Docker", "MLX",
    ]
}

/// Runs the bundled engine for one recording, as a child process. Nothing
/// stays in memory between recordings, and a crash there cannot take the app
/// with it.
final class VoiceHelperTranscriber: VoiceTranscriber, @unchecked Sendable {
    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    /// Serializes writes, so the audio thread never waits on the pipe.
    private let writer = DispatchQueue(label: "ai.rapidmlx.voice-input", qos: .userInitiated)
    private var inputClosed = false

    init(
        installation: VoiceEngineInstallation,
        languageHint: String,
        terms: [String],
        onEvent: @escaping @Sendable (VoiceTranscriptEvent) -> Void
    ) throws {
        process.executableURL = installation.executable
        process.arguments = [installation.models.path, languageHint] + terms
        process.environment = [:]
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        // A helper that died must surface as a write error, not as SIGPIPE.
        _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        try process.run()

        let reader = output.fileHandleForReading
        DispatchQueue.global(qos: .userInitiated).async {
            var pending = Data()
            var ended = false
            while !ended {
                let chunk = reader.availableData
                if chunk.isEmpty { break }
                pending.append(chunk)
                while let newline = pending.firstIndex(of: 0x0A) {
                    let event = Self.event(from: pending[pending.startIndex..<newline])
                    pending = Data(pending[pending.index(after: newline)...])
                    guard let event else { continue }
                    onEvent(event)
                    if case .text = event { continue }
                    ended = true
                    break
                }
            }
            if !ended { onEvent(.failed("the voice engine stopped")) }
        }
    }

    func append(_ samples: Data) {
        writer.async { [self] in
            guard !inputClosed else { return }
            do { try input.fileHandleForWriting.write(contentsOf: samples) } catch { closeInput() }
        }
    }

    func finish() {
        writer.async { [self] in closeInput() }
    }

    func cancel() {
        // It holds nothing worth saving, and may be stuck.
        if process.isRunning { kill(process.processIdentifier, SIGKILL) }
        writer.async { [self] in closeInput() }
    }

    private func closeInput() {
        guard !inputClosed else { return }
        inputClosed = true
        try? input.fileHandleForWriting.close()
    }

    static func event(from line: Data) -> VoiceTranscriptEvent? {
        struct Message: Decodable {
            let type: String
            var committed: String?
            var tentative: String?
            var text: String?
            var message: String?
        }
        guard let message = try? JSONDecoder().decode(Message.self, from: line) else { return nil }
        switch message.type {
        case "text": return .text((message.committed ?? "") + (message.tentative ?? ""))
        case "done": return .finished(message.text ?? "")
        case "error": return .failed(message.message ?? "")
        default: return nil
        }
    }
}
