import CryptoKit
import Foundation

/// Speech models for languages the app does not include, each downloaded the
/// first time someone speaks one of its languages.
actor VoiceLanguagePacks {
    static let shared = VoiceLanguagePacks()

    /// SHA-256 of each file, by name.
    static let files = [
        "fr-de.tzf": "18d414e8063fc51930fde88790432d1072043f8a23962c494371471d3cdbb4dc",
        "ja.tzf": "a26b9d0a81371d26fd8bb53feff6488051496d9843da86a74f5838dc560b6da8",
        "yue.tzf": "a1976fee77ded43003a17bfd6c77645b264c79b3d09543e2bb07d26fa648132c",
        "ko.tzf": "e35c44fd5da9f41daed7a7a2f18ef5cf3c00946a828de698258a28dce367dc4b",
        "en-es-it-pt.tzf": "93d31b5893148bc52012611ad0075fd84d1b51eee5b32bac8fca39fa1c8afdf3",
        "nl-sv-no-da-is-af.tzf": "e1e95c3cee91f2c3f812ef772588260b91312858924b791976af831baa1604be",
    ]
    private static let version = "tinyasr-39021c5"

    typealias Download = @Sendable (URL) async throws -> URL

    nonisolated let directory: URL
    private let files: [String: String]
    private let download: Download
    private var running: [String: Task<Bool, Never>] = [:]

    init(
        directory: URL = ApplicationSupportLocator.applicationSupportRoot()
            .appendingPathComponent("Voice/\(version)", isDirectory: true),
        files: [String: String] = files,
        download: @escaping Download = { url in
            let (file, response) = try await URLSession.shared.download(from: url)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
            return file
        }
    ) {
        self.directory = directory
        self.files = files
        self.download = download
    }

    /// Puts `name` into ``directory``, complete and verified, or returns false.
    /// It keeps going when the recording that asked for it is given up, so the
    /// next one finds the file.
    func fetch(_ name: String) async -> Bool {
        guard let sha256 = files[name],
              let url = URL(string: "https://github.com/raullenchai/rapid-voice-models/releases/download/\(Self.version)/\(name)")
        else { return false }
        if let task = running[name] { return await task.value }
        let task = Task.detached { [directory, download] in
            do {
                let destination = directory.appendingPathComponent(name)
                if FileManager.default.fileExists(atPath: destination.path) { return true }
                let file = try await download(url)
                defer { try? FileManager.default.removeItem(at: file) }
                let digest = SHA256.hash(data: try Data(contentsOf: file, options: .mappedIfSafe))
                guard digest.map({ String(format: "%02x", $0) }).joined() == sha256 else { return false }
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                // The engine starts reading as soon as the name exists.
                try FileManager.default.moveItem(at: file, to: destination)
                return true
            } catch {
                return false
            }
        }
        running[name] = task
        let done = await task.value
        running[name] = nil
        return done
    }

    /// "German" for "de", in the language of the app.
    static func name(of language: String) -> String {
        Locale.current.localizedString(forLanguageCode: language) ?? language
    }
}
