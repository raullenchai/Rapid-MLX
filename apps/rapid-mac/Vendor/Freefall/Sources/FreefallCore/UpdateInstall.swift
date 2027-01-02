import Foundation
import Security

/// Built-in updates, the install half (design: src/freefall/update.py): stage the verified
/// DMG's app next to the running one, check its code signature, swap the
/// bundle keeping the old one, and go back if the new brain fails.
/// The brain has already proved the DMG (signed manifest + SHA-256).
public enum UpdateInstall {
    // MARK: - Code signatures

    public struct Signature: Equatable, Sendable {
        public var valid: Bool
        public var teamID: String?
        public var adhoc: Bool
        public var identifier: String?
        public init(valid: Bool, teamID: String?, adhoc: Bool, identifier: String? = nil) {
            self.valid = valid
            self.teamID = teamID
            self.adhoc = adhoc
            self.identifier = identifier
        }
        public static let unsigned = Signature(valid: false, teamID: nil, adhoc: false)
    }

    /// Reads a bundle's signature. Tests inject a fake.
    public protocol SignatureChecking {
        /// `team`: when given, `valid` is true only if the signature also
        /// chains to Apple as a Developer ID certificate of that team
        /// (`developerIDRequirement`). A team ID read from a signature alone
        /// proves nothing: any self-made certificate can carry one.
        func signature(of bundle: URL, team: String?) -> Signature
    }

    /// The designated requirement for "Developer ID Application, this team":
    /// Apple's anchor, the Developer ID leaf marker, and the team in the leaf.
    /// nil for anything that is not a 10-character team ID, so nothing can be
    /// injected into the requirement text.
    public static func developerIDRequirement(team: String) -> String? {
        guard team.count == 10, team.allSatisfy({ $0.isASCII && ($0.isUppercase || $0.isNumber) }) else { return nil }
        return "anchor apple generic and certificate leaf[field.1.2.840.113635.100.6.1.13] "
            + "and certificate leaf[subject.OU] = \"\(team)\""
    }

    /// The real checker: SecStaticCodeCheckValidity (strict, every
    /// architecture, nested code, and the Developer ID requirement when a
    /// team is given), then the team ID and ad-hoc flag.
    public struct SecSignatureChecker: SignatureChecking {
        public init() {}
        public func signature(of bundle: URL, team: String?) -> Signature {
            var code: SecStaticCode?
            guard SecStaticCodeCreateWithPath(bundle as CFURL, [], &code) == errSecSuccess, let code else { return .unsigned }
            var requirement: SecRequirement?
            if let team {
                guard let text = UpdateInstall.developerIDRequirement(team: team),
                      SecRequirementCreateWithString(text as CFString, [], &requirement) == errSecSuccess
                else { return .unsigned }
            }
            let flags = SecCSFlags(rawValue: kSecCSCheckAllArchitectures | kSecCSStrictValidate | kSecCSCheckNestedCode)
            let valid = SecStaticCodeCheckValidity(code, flags, requirement) == errSecSuccess
            var info: CFDictionary?
            guard SecCodeCopySigningInformation(code, SecCSFlags(rawValue: kSecCSSigningInformation), &info) == errSecSuccess,
                  let dict = info as? [String: Any] else { return Signature(valid: false, teamID: nil, adhoc: false) }
            let team = dict[kSecCodeInfoTeamIdentifier as String] as? String
            let codeFlags = (dict[kSecCodeInfoFlags as String] as? NSNumber)?.uint32Value ?? 0
            let adhoc = codeFlags & SecCodeSignatureFlags.adhoc.rawValue != 0
            return Signature(valid: valid, teamID: team, adhoc: adhoc,
                             identifier: dict[kSecCodeInfoIdentifier as String] as? String)
        }
    }

    public enum Trust: Equatable, Sendable {
        /// `note`: what the user should know (ad-hoc builds: not notarized,
        /// permissions asked again).
        case accept(note: String?)
        case refuse(String)
    }

    public static let adhocNote = "This build is not notarized. Freefall checked the signed update manifest and the "
        + "download's SHA-256 instead. After the restart, macOS will ask you to allow Screen Recording, "
        + "Accessibility and Microphone again."

    public static let runningBroken = "Your installed Freefall's signature does not verify; reinstall from the releases page."

    /// The rule: a running Developer ID build accepts only the same team ID,
    /// and the signed manifest must name that team too. A running ad-hoc build
    /// relies on the signed manifest plus SHA-256 and says so, but only when
    /// its own signature verifies: a tampered install has no rule to trust by.
    public static func trust(running: Signature, candidate: Signature, manifestTeamID: String?) -> Trust {
        guard running.valid else { return .refuse(runningBroken) }
        guard candidate.valid else {
            return .refuse("The downloaded app's code signature is broken, so it was not installed.")
        }
        if let team = running.teamID, !team.isEmpty, !running.adhoc {
            guard candidate.teamID == team, !candidate.adhoc else {
                return .refuse("The downloaded app is signed by a different developer (\(candidate.teamID ?? "none")), "
                    + "so it was not installed.")
            }
            guard manifestTeamID == team else {
                return .refuse("The signed manifest names another developer (\(manifestTeamID ?? "none")), so the "
                    + "update was not installed.")
            }
            return .accept(note: nil)
        }
        return .accept(note: adhocNote)
    }

    // MARK: - Install location

    /// Why the running Freefall.app cannot be swapped in place. Checked before
    /// the download (about 140 MB), before staging and before the swap, so an
    /// app that can never be replaced fails at once and downloads nothing.
    public enum LocationProblem: Equatable, Sendable {
        /// Gatekeeper runs a quarantined app from a random read-only copy.
        case translocated
        /// Running from a read-only volume, such as the mounted Freefall DMG.
        case readOnlyVolume
        /// The folder that holds Freefall.app (its path) is not writable by this user.
        case folderNotWritable(String)

        public var message: String {
            switch self {
            case .translocated:
                return "macOS is running Freefall from a temporary copy. Move Freefall to Applications, open it "
                    + "from there, then check again."
            case .readOnlyVolume:
                return "Freefall is running from a read-only disk, such as its disk image. Move Freefall to "
                    + "Applications, open it from there, then check again."
            case .folderNotWritable(let folder):
                let next = folder == "/Applications"
                    ? "Ask an administrator to install the update, or download it from the releases page."
                    : "Move Freefall to Applications, open it from there, then check again."
                return "Freefall cannot replace itself because you cannot change the folder \(folder). \(next)"
            }
        }
    }

    /// The real read-only probe: the volume flag of the folder holding the app.
    /// A writable external disk is fine; only a read-only one is refused.
    public static func volumeIsReadOnly(_ folder: URL) -> Bool {
        (try? folder.resourceValues(forKeys: [.volumeIsReadOnlyKey]))?.volumeIsReadOnly == true
    }

    /// nil when `runningApp` can be replaced in place. The swap
    /// (FileManager.replaceItemAt) renames the bundle inside its folder, so
    /// the folder, not the bundle, must be writable. Tests inject both probes.
    public static func locationProblem(
        runningApp: URL,
        volumeIsReadOnly readOnly: (URL) -> Bool = UpdateInstall.volumeIsReadOnly,
        folderIsWritable writable: (String) -> Bool = { FileManager.default.isWritableFile(atPath: $0) }
    ) -> LocationProblem? {
        let app = runningApp.standardizedFileURL
        if app.path.contains("/AppTranslocation/") { return .translocated }
        let folder = app.deletingLastPathComponent()
        if readOnly(folder) { return .readOnlyVolume }
        if !writable(folder.path) { return .folderNotWritable(folder.path) }
        return nil
    }

    // MARK: - Disk images

    public protocol DiskImageMounting {
        /// Returns the image's disk device (/dev/diskN) when known, for detach.
        func attach(_ dmg: URL, at mountPoint: URL) throws -> String?
        func detach(_ mountPoint: URL, device: String?)
    }

    /// hdiutil, read-only, not shown in Finder, nothing opened. Detaches by
    /// device, so an image whose volume is already unmounted is released too.
    public struct Hdiutil: DiskImageMounting {
        public init() {}
        public func attach(_ dmg: URL, at mountPoint: URL) throws -> String? {
            let (status, out) = Self.run(["attach", "-nobrowse", "-readonly", "-noautoopen", "-plist",
                                          "-mountpoint", mountPoint.path, dmg.path])
            if status != 0 { throw Failure("The downloaded disk image could not be opened (hdiutil \(status)).") }
            return Self.wholeDisk(plist: out)
        }
        public func detach(_ mountPoint: URL, device: String?) {
            let target = device ?? mountPoint.path
            if Self.run(["detach", target, "-quiet"]).0 != 0 {
                _ = Self.run(["detach", target, "-force", "-quiet"])
            }
        }
        /// The whole-disk entry (/dev/disk7, not /dev/disk7s1) in `hdiutil attach -plist` output.
        static func wholeDisk(plist: Data) -> String? {
            guard let root = try? PropertyListSerialization.propertyList(from: plist, format: nil) as? [String: Any],
                  let entities = root["system-entities"] as? [[String: Any]] else { return nil }
            return entities.compactMap { $0["dev-entry"] as? String }
                .filter { $0.hasPrefix("/dev/disk") }.min { $0.count < $1.count }
        }
        static func run(_ args: [String]) -> (Int32, Data) {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
            p.arguments = args
            let out = Pipe()
            p.standardOutput = out
            p.standardError = FileHandle.nullDevice
            do { try p.run() } catch { return (-1, Data()) }
            let data = out.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            return (p.terminationStatus, data)
        }
    }

    public struct Failure: Error, Equatable, CustomStringConvertible {
        public let message: String
        public init(_ message: String) { self.message = message }
        public var description: String { message }
    }

    // MARK: - State kept across the restart

    /// profile/update-state.json: what was installed over what, and how
    /// the new build's brain has done since.
    public struct State: Codable, Equatable, Sendable {
        public var fromVersion: String
        public var toVersion: String
        public var appPath: String
        public var previousPath: String
        public var launches = 0
        public var brainFailures = 0
        public var healthy = false
    }

    public enum Health: Equatable, Sendable {
        case nothingPending
        case confirmed
        case watching(failures: Int)
        /// The new build's brain failed twice in a row: offer to go back.
        case offerRollback(to: String)
    }

    public static let failuresBeforeRollback = 2
}

/// Stages, installs and rolls back. `profile` is the app's own folder
/// (~/Library/Application Support/Freefall, or a test folder): the DMG
/// mount point, the previous app and the state live there.
public final class UpdateInstaller {
    public let profile: URL
    public var signatures: UpdateInstall.SignatureChecking
    public var mounter: UpdateInstall.DiskImageMounting
    let fm = FileManager.default

    public init(profile: URL, signatures: UpdateInstall.SignatureChecking = UpdateInstall.SecSignatureChecker(),
                mounter: UpdateInstall.DiskImageMounting = UpdateInstall.Hdiutil()) {
        self.profile = profile
        self.signatures = signatures
        self.mounter = mounter
    }

    public var updatesDir: URL { profile.appendingPathComponent("Updates") }
    public var previousApp: URL { profile.appendingPathComponent("Freefall-previous.app") }
    public var stateURL: URL { profile.appendingPathComponent("update-state.json") }
    public static func stagedApp(next running: URL) -> URL {
        running.deletingLastPathComponent().appendingPathComponent(".Freefall-update.app")
    }

    public struct Staged: Equatable {
        public var app: URL
        public var version: String
        /// Shown in the "Restart and install?" dialog.
        public var note: String?
        public var manifestTeamID: String?
    }

    func prepareProfile() throws {
        try fm.createDirectory(at: updatesDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
    }

    public static func bundleInfo(_ app: URL) -> (id: String?, version: String?) {
        guard let d = NSDictionary(contentsOf: app.appendingPathComponent("Contents/Info.plist")) else { return (nil, nil) }
        return (d["CFBundleIdentifier"] as? String, d["CFBundleShortVersionString"] as? String)
    }

    /// Mount the DMG read-only, copy its Freefall.app next to the running
    /// app as .Freefall-update.app, detach, then check the copy: same bundle
    /// id, the version the manifest promised, a signature we trust.
    public func stage(dmg: URL, runningApp: URL, expectedVersion: String, manifestTeamID: String?) throws -> Staged {
        // Nothing is created or mounted for an app that can never be replaced.
        if let problem = UpdateInstall.locationProblem(runningApp: runningApp) {
            throw UpdateInstall.Failure(problem.message)
        }
        try prepareProfile()
        let mount = updatesDir.appendingPathComponent("mount-\(UUID().uuidString.prefix(8))")
        try fm.createDirectory(at: mount, withIntermediateDirectories: true)
        let staged = Self.stagedApp(next: runningApp)
        if fm.fileExists(atPath: staged.path) { try fm.removeItem(at: staged) }
        do {
            let device = try mounter.attach(dmg, at: mount)
            defer {
                mounter.detach(mount, device: device)
                try? fm.removeItem(at: mount)
            }
            let source = mount.appendingPathComponent("Freefall.app")
            // attributesOfItem does not follow a final symlink (lstat): a link
            // named Freefall.app pointing anywhere else is refused, not copied.
            guard let type = (try? fm.attributesOfItem(atPath: source.path))?[.type] as? FileAttributeType else {
                throw UpdateInstall.Failure("The disk image has no Freefall.app, so nothing was installed.")
            }
            guard type == .typeDirectory else {
                throw UpdateInstall.Failure("The disk image's Freefall.app is a link or a file, not an app, so nothing was installed.")
            }
            try fm.copyItem(at: source, to: staged)
        } catch let f as UpdateInstall.Failure {
            try? fm.removeItem(at: mount)
            throw f
        } catch {
            try? fm.removeItem(at: staged)
            throw UpdateInstall.Failure("Could not copy the new version next to Freefall: \(error.localizedDescription)")
        }
        do {
            try check(staged: staged, runningApp: runningApp, expectedVersion: expectedVersion,
                      manifestTeamID: manifestTeamID)
        } catch {
            try? fm.removeItem(at: staged)
            throw error
        }
        let (running, candidate) = signaturePair(runningApp: runningApp, staged: staged)
        let note: String?
        if case .accept(let n) = UpdateInstall.trust(running: running, candidate: candidate,
                                                      manifestTeamID: manifestTeamID) { note = n } else { note = nil }
        return Staged(app: staged, version: expectedVersion, note: note, manifestTeamID: manifestTeamID)
    }

    func check(staged: URL, runningApp: URL, expectedVersion: String, manifestTeamID: String?) throws {
        let new = Self.bundleInfo(staged), old = Self.bundleInfo(runningApp)
        guard let id = new.id, id == old.id else {
            throw UpdateInstall.Failure("The downloaded app is not Freefall (\(new.id ?? "no bundle id")), so it was not installed.")
        }
        guard new.version == expectedVersion else {
            throw UpdateInstall.Failure("The downloaded app is version \(new.version ?? "?"), not \(expectedVersion), so it was not installed.")
        }
        if let current = old.version, !UpdateCheck.isNewer(expectedVersion, than: current) {
            throw UpdateInstall.Failure("The update would go back to an older version, so it was not installed.")
        }
        let (running, candidate) = signaturePair(runningApp: runningApp, staged: staged)
        switch UpdateInstall.trust(running: running, candidate: candidate, manifestTeamID: manifestTeamID) {
        case .accept: return
        case .refuse(let why): throw UpdateInstall.Failure(why)
        }
    }

    /// The running app counts as a Developer ID build of team T only when its
    /// own signature satisfies the Apple-anchored requirement for T; then the
    /// candidate must satisfy that same requirement. Otherwise the running
    /// app has no team (the ad-hoc rule: signed manifest plus SHA-256).
    func signaturePair(runningApp: URL, staged: URL) -> (UpdateInstall.Signature, UpdateInstall.Signature) {
        var running = signatures.signature(of: runningApp, team: nil)
        if let team = running.teamID, !running.adhoc, !signatures.signature(of: runningApp, team: team).valid {
            running.teamID = nil
        }
        guard let team = running.adhoc ? nil : running.teamID else {
            return (running, signatures.signature(of: staged, team: nil))
        }
        let anchored = signatures.signature(of: staged, team: team)
        if anchored.valid { return (running, anchored) }
        // Not a Developer ID of our team. Another valid signature keeps its own
        // team, so the refusal names it; our team ID without Apple's anchor is broken.
        var plain = signatures.signature(of: staged, team: nil)
        if plain.teamID == team { plain.valid = false }
        return (running, plain)
    }

    /// Swap the bundle in place (FileManager.replaceItemAt, same folder, same
    /// name), keep the old one as Freefall-previous.app in the profile, and
    /// record the state the new build reads on launch.
    @discardableResult
    public func install(_ staged: Staged, runningApp: URL) throws -> UpdateInstall.State {
        if let problem = UpdateInstall.locationProblem(runningApp: runningApp) {
            throw UpdateInstall.Failure(problem.message)
        }
        try prepareProfile()
        let fromVersion = Self.bundleInfo(runningApp).version ?? "?"
        // Check again right before the swap: the staged copy sat on disk.
        try check(staged: staged.app, runningApp: runningApp, expectedVersion: staged.version,
                  manifestTeamID: staged.manifestTeamID)
        if fm.fileExists(atPath: previousApp.path) { try fm.removeItem(at: previousApp) }
        let backupName = ".Freefall-previous.app"
        let backup = runningApp.deletingLastPathComponent().appendingPathComponent(backupName)
        if fm.fileExists(atPath: backup.path) { try fm.removeItem(at: backup) }
        do {
            _ = try fm.replaceItemAt(runningApp, withItemAt: staged.app, backupItemName: backupName,
                                     options: [.withoutDeletingBackupItem])
        } catch {
            throw UpdateInstall.Failure("Could not replace Freefall (\(error.localizedDescription)). Nothing was changed.")
        }
        if fm.fileExists(atPath: backup.path) { try fm.moveItem(at: backup, to: previousApp) }
        let state = UpdateInstall.State(fromVersion: fromVersion, toVersion: staged.version, appPath: runningApp.path,
                                        previousPath: previousApp.path)
        try save(state)
        return state
    }

    public func load() -> UpdateInstall.State? {
        guard let d = try? Data(contentsOf: stateURL) else { return nil }
        return try? JSONDecoder().decode(UpdateInstall.State.self, from: d)
    }

    func save(_ s: UpdateInstall.State) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(s).write(to: stateURL, options: .atomic)
        try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: stateURL.path)
    }

    /// The launch marker: the new build counts its launches.
    public func recordLaunch(version: String) {
        guard var s = load(), s.toVersion == version, !s.healthy else { return }
        s.launches += 1
        try? save(s)
    }

    /// The brain's health after an update: one good start confirms it; two
    /// failures in a row offer the previous version. Builds that were not
    /// just installed by the updater are left alone.
    public func recordBrain(ok: Bool, version: String) -> UpdateInstall.Health {
        guard var s = load(), s.toVersion == version else { return .nothingPending }
        if s.healthy { return .confirmed }
        if ok {
            s.healthy = true
            s.brainFailures = 0
            try? save(s)
            return .confirmed
        }
        s.brainFailures += 1
        try? save(s)
        guard s.brainFailures >= UpdateInstall.failuresBeforeRollback,
              fm.fileExists(atPath: s.previousPath) else { return .watching(failures: s.brainFailures) }
        return .offerRollback(to: s.fromVersion)
    }

    public var rollbackVersion: String? {
        guard let s = load(), !s.healthy, s.brainFailures >= UpdateInstall.failuresBeforeRollback,
              fm.fileExists(atPath: s.previousPath) else { return nil }
        return s.fromVersion
    }

    /// Go back: swap Freefall-previous.app into the app's place. The failed
    /// build is deleted and the state cleared.
    public func rollback(runningApp: URL) throws {
        guard let s = load(), fm.fileExists(atPath: s.previousPath) else {
            throw UpdateInstall.Failure("The previous version is no longer on this Mac.")
        }
        let previous = URL(fileURLWithPath: s.previousPath)
        let staged = Self.stagedApp(next: runningApp)
        if fm.fileExists(atPath: staged.path) { try fm.removeItem(at: staged) }
        try fm.copyItem(at: previous, to: staged)
        do {
            _ = try fm.replaceItemAt(runningApp, withItemAt: staged)
        } catch {
            try? fm.removeItem(at: staged)
            throw UpdateInstall.Failure("Could not go back (\(error.localizedDescription)). Nothing was changed.")
        }
        try? fm.removeItem(at: previous)
        try? fm.removeItem(at: stateURL)
    }

    /// Remove a downloaded DMG and any staged copy (after an install or "Later").
    public func cleanDownloads(runningApp: URL) {
        try? fm.removeItem(at: updatesDir)
        try? fm.removeItem(at: Self.stagedApp(next: runningApp))
    }
}
