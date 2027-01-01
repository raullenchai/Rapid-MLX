import Foundation

/// Resolves the engine shipped inside the current desktop app.
/// `RAPID_BIN` remains an explicit developer/test override. Legacy writable
/// runtime-override installations are never discovered automatically: their
/// VERSION files do not authenticate the launcher or its Python imports.
/// Current releases ship the engine inside the signed app's resource seal.
/// A missing bundle requires reinstalling the full desktop app, or setting
/// RAPID_BIN explicitly for a developer build.
enum ServerLocator {
    struct Resolution: Equatable, Sendable {
        let binary: URL
        let source: ResolvedSource
        let version: String?
    }

    /// Resolve the executable together with the provenance decided by the
    /// same resolution decision. Callers that surface diagnostics
    /// must use this instead of trying to reconstruct a winning slot from a
    /// symlink-resolved path (#1712).
    static func locate() -> Resolution? {
        locate(environment: ProcessInfo.processInfo.environment)
    }

    static func locate(environment: [String: String]) -> Resolution? {
        locate(
            environment: environment,
            bundleResourceURL: Self.defaultBundleResourceURL,
            applicationSupportURL: Self.defaultApplicationSupportURL(environment: environment)
        )
    }

    /// Returns the absolute path to `rapid-mlx`, or `nil` if no candidate
    /// resolves to a regular executable file.
    static func find() -> URL? {
        locate()?.binary
    }

    /// Test seam: `bundleResourceURL` and `applicationSupportURL` are
    /// injected so tests can stand up fixtures without touching the
    /// real `Bundle.main` or `~/Library/Application Support`.
    static func find(
        environment: [String: String],
        bundleResourceURL: URL?,
        applicationSupportURL: URL?,
        authenticateBundle: (URL) -> Bool = DesktopRuntimeTrust.authenticate
    ) -> URL? {
        locate(
            environment: environment,
            bundleResourceURL: bundleResourceURL,
            applicationSupportURL: applicationSupportURL,
            authenticateBundle: authenticateBundle
        )?.binary
    }

    static func locate(
        environment: [String: String],
        bundleResourceURL: URL?,
        applicationSupportURL: URL?,
        authenticateBundle: (URL) -> Bool = DesktopRuntimeTrust.authenticate
    ) -> Resolution? {
        // 1. ``RAPID_BIN`` — test/dev override. GUI golden flows
        // use this to swap in ``scripts/fake-rapid-mlx.sh`` so the
        // lifecycle tests run without model inference. Power users can
        // point this at their own dev checkout of rapid-mlx.
        if let override = environment["RAPID_BIN"],
           !override.isEmpty,
           let resolved = executableURL(path: override, allowRelative: true) {
            return Resolution(
                binary: resolved,
                source: .rapidBin,
                version: sidecarVersion(forBinary: resolved)
            )
        }

        // Only the bundled engine is app-managed. A writable VERSION file
        // must never allow a legacy runtime-override to replace this payload.
        guard let bundled = bundleResourceURL?
            .appendingPathComponent("rapid-mlx/bin/rapid-mlx"),
              executableURL(path: bundled.path, allowRelative: false) != nil,
              authenticateBundle(bundled) else {
            return nil
        }
        return Resolution(
            binary: bundled.standardizedFileURL,
            source: .bundled,
            version: sidecarVersion(forBinary: bundled)
        )
    }

    /// Read `<sidecar-root>/VERSION` for a `.../bin/rapid-mlx` candidate.
    private static func sidecarVersion(forBinary binary: URL) -> String? {
        let versionFile = binary
            .deletingLastPathComponent() // bin/
            .deletingLastPathComponent() // rapid-mlx/
            .appendingPathComponent("VERSION")
        guard let data = try? Data(contentsOf: versionFile),
              let raw = String(data: data, encoding: .utf8) else {
            return nil
        }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func executableURL(path: String, allowRelative: Bool) -> URL? {
        guard let normalized = normalizedPath(path, allowRelative: allowRelative) else {
            return nil
        }
        var isDirectory: ObjCBool = false
        let fm = FileManager.default
        guard fm.fileExists(atPath: normalized, isDirectory: &isDirectory),
              !isDirectory.boolValue,
              fm.isExecutableFile(atPath: normalized) else {
            return nil
        }
        return URL(fileURLWithPath: normalized).resolvingSymlinksInPath()
    }

    /// Origin labels for current resolutions and legacy diagnostic paths.
    /// `locate()` only returns rapidBin or bundled; runtimeOverride remains
    /// available to classify historical paths supplied to diagnostics.
    enum ResolvedSource: String, Equatable, Sendable {
        case rapidBin
        case runtimeOverride
        case bundled
        case unknown

        /// Human-readable origin label for the About panel. Kept short
        /// enough to render in a status pill or chip next to a path.
        var displayLabel: String {
            switch self {
            case .rapidBin:               return String(localized: "RAPID_BIN override")
            case .runtimeOverride:        return String(localized: "App-managed override")
            case .bundled:                return String(localized: "Bundled with app")
            case .unknown:                return String(localized: "Unknown origin")
            }
        }
    }

    /// Production default bundle resource URL — `nil` when running
    /// outside the app bundle (e.g. unit tests linking the package
    /// directly). Tests inject a real path via the explicit overload.
    private static var defaultBundleResourceURL: URL? {
        Bundle.main.resourceURL
    }

    /// `~/Library/Application Support/Rapid` (created by the in-app
    /// updater when it writes the override). We do NOT mkdir here —
    /// just compute the URL — so a missing directory simply falls
    /// through to the next candidate.
    private static func defaultApplicationSupportURL(environment: [String: String]) -> URL? {
        // Delegate to the canonical locator (#419/#420 consolidation).
        // We keep the Optional-returning shape because the existing
        // ``find()`` callers branch on absence — even though the new
        // helper has a defensive fallback, callers that want to
        // distinguish "couldn't resolve HOME" from "got a real path"
        // still get nil here when HOME is absent / non-absolute.
        guard let home = environment["HOME"], home.hasPrefix("/") else {
            return nil
        }
        _ = home
        return ApplicationSupportLocator.applicationSupportRoot(environment: environment)
    }

    private static func normalizedPath(_ path: String, allowRelative: Bool) -> String? {
        if path.hasPrefix("/") {
            return URL(fileURLWithPath: path).standardizedFileURL.path
        }
        guard allowRelative else { return nil }
        return URL(fileURLWithPath: path).standardizedFileURL.path
    }
}
