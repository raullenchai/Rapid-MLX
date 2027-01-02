import AppKit
import FreefallCore
import Security

/// Exact names published by the application, including those for locales
/// other than the current user's. No substring or frontmost-app fallback.
enum ApplicationNames {
    /// How a name matched a bundle. `identity`: its filename, bundle
    /// identifier, or a name in its own Info.plist. `localized`: only a
    /// translated name from one of its InfoPlist.strings.
    enum Match: Equatable { case identity, localized }

    static func match(_ query: String, url: URL) -> Match? {
        func equal(_ candidate: String?) -> Bool {
            candidate?.caseInsensitiveCompare(query) == .orderedSame
        }
        if equal(url.lastPathComponent) || equal(url.deletingPathExtension().lastPathComponent) { return .identity }
        guard let bundle = Bundle(url: url) else { return nil }
        if equal(bundle.bundleIdentifier) { return .identity }
        let keys = ["CFBundleDisplayName", "CFBundleName"]
        if keys.contains(where: { equal(bundle.infoDictionary?[$0] as? String) }) { return .identity }
        for key in keys {
            for tag in bundle.localizations {
                let value: String?
                if #available(macOS 15.4, *), tag != "Base" {
                    value = bundle.localizedString(forKey: key, value: nil, table: "InfoPlist",
                                                   localizations: [Locale.Language(identifier: tag)])
                } else {
                    value = bundle.url(forResource: tag, withExtension: "lproj")
                        .flatMap { Bundle(url: $0) }?.localizedString(forKey: key, value: nil, table: "InfoPlist")
                }
                if value != key, equal(value) { return .localized }
            }
        }
        return nil
    }

    static func matches(_ query: String, url: URL) -> Bool { match(query, url: url) != nil }

    /// Fallback when the ordinary filename and running-app lookups miss.
    /// A localized name never wins over another app's identity: when any
    /// bundle matches by filename, bundle identifier or Info.plist name, only
    /// those count. Multiple matches must pass the version checks below.
    /// The app `open` names on this Mac: the standard folders, then a
    /// Spotlight lookup of the exact name. Throws `DidYouMean` when no tier
    /// found an app and one installed app's name is close.
    static func find(_ name: String) throws -> OpenTarget? {
        try find(name, directories: OpenTarget.appDirectories(home: FileManager.default.homeDirectoryForCurrentUser.path),
                 search: spotlight)
    }

    /// `installed`, and on a plain miss (no tier matched at all) the one
    /// close name `guess` finds. A tier that matched two apps is not a miss:
    /// it ends the lookup with no guess ("Notes" twice never suggests Nodes).
    static func find(_ name: String, directories: [String],
                     signingTeamID: (URL) -> String? = ApplicationNames.signingTeamID,
                     search: (String) -> [URL] = { _ in [] }) throws -> OpenTarget? {
        let apps = candidates(in: directories)
        switch lookUp(name, in: apps, signingTeamID: signingTeamID, search: search) {
        case .one(let url): return .app(path: url.path)
        case .ambiguous: return nil
        case .none:
            if let close = guess(name, in: apps) { throw DidYouMean(name: close) }
            return nil
        }
    }

    /// No app has the name asked for and this installed app's is close.
    /// `open` never opens it: it only names it in its refusal,
    /// `open_not_found: did_you_mean=<name>`.
    struct DidYouMean: Error, Equatable { let name: String }

    /// Names people and planners use for an app that has another name.
    static let aliases: [String: String] = [
        "vs code": "Visual Studio Code", "vscode": "Visual Studio Code",
        "system preferences": "System Settings",
    ]

    /// Resolves `name` to one app, tier by tier; a tier with two or more
    /// hits is ambiguous and opens nothing (a looser tier is never tried),
    /// unless they are versions of one app (`version`):
    /// 1. the file name, bundle id or Info.plist name, then a translated name;
    /// 2. a known other name (`aliases`);
    /// 3. the file name but for case, accents, spaces, hyphens, underscores
    ///    and apostrophes (`normalized`: "text edit" is TextEdit);
    /// 4. every word of the name is a whole word of one app's name
    ///    ("word" is Microsoft Word, "settings" System Settings);
    /// 5. `search` (Spotlight in the app; nothing in tests), exact names only.
    /// Apps in `directories` and one folder level below them count
    /// (/Applications/Setapp/, /Applications/Microsoft Office/).
    static func installed(_ name: String, directories: [String],
                          signingTeamID: (URL) -> String? = ApplicationNames.signingTeamID,
                          search: (String) -> [URL] = { _ in [] }) -> OpenTarget? {
        guard case .one(let url) = lookUp(name, in: candidates(in: directories), signingTeamID: signingTeamID,
                                          search: search) else { return nil }
        return .app(path: url.path)
    }

    /// The tiers of `installed`, in order. The first tier that matched
    /// anything decides: one app, or ambiguous.
    static func lookUp(_ name: String, in apps: [URL], signingTeamID: (URL) -> String?,
                       search: (String) -> [URL]) -> Hit {
        let query = name.trimmingCharacters(in: .whitespaces)
        guard !query.isEmpty, !query.contains("/"), !query.hasPrefix("~") else { return .none }
        var hit = exact(query, in: apps, signingTeamID: signingTeamID)
        if hit == .none, let other = aliases[query.lowercased()] {
            hit = exact(other, in: apps, signingTeamID: signingTeamID)
        }
        if hit == .none { hit = normalized(query, in: apps, signingTeamID: signingTeamID) }
        if hit == .none { hit = byWord(query, in: apps, signingTeamID: signingTeamID) }
        if hit == .none { hit = exact(query, in: search(query).filter(isStandalone), signingTeamID: signingTeamID) }
        return hit
    }

    // MARK: - A name written a little differently

    /// The app's file name as `open` can send it back: no control or format
    /// characters (WhatsApp's file name starts with an invisible mark) and no
    /// double quotes, which a quoted `open "…"` line cannot carry.
    /// Apostrophes stay: `open "Baldur's Gate"` reads back.
    static func shownName(_ url: URL) -> String {
        let dropped = CharacterSet.controlCharacters.union(CharacterSet(charactersIn: "\"“”„‟«»"))
        let kept = url.deletingPathExtension().lastPathComponent.unicodeScalars.filter { !dropped.contains($0) }
        var text = ""
        text.unicodeScalars.append(contentsOf: kept)
        return text.trimmingCharacters(in: .whitespaces)
    }

    /// `name` without case, accents, whitespace, hyphens, underscores,
    /// apostrophes and one final ".app". Every other character stays, "."
    /// above all: "notes.txt" is a file name, not NotesTxt. Nil with fewer
    /// than 4 letters and digits left, too few to tell apps apart.
    static func folded(_ name: String) -> [Character]? {
        var text = name.folding(options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive], locale: nil)
        if text.hasSuffix(".app") { text.removeLast(4) }
        let ignored: Set<Character> = ["-", "\u{2010}", "\u{2011}", "_", "'", "\u{2018}", "\u{2019}", "\u{02BC}"]
        let kept = text.filter { !$0.isWhitespace && !ignored.contains($0) }
        return kept.filter { $0.isLetter || $0.isNumber }.count >= 4 ? Array(kept) : nil
    }

    /// Tier 3: the same name but for what `folded` ignores ("text edit" is
    /// TextEdit, "free form" Freeform). Two such apps are ambiguous.
    static func normalized(_ query: String, in apps: [URL],
                           signingTeamID: (URL) -> String? = ApplicationNames.signingTeamID) -> Hit {
        guard let want = folded(query) else { return .none }
        return single(apps.filter { folded(shownName($0)) == want }, signingTeamID: signingTeamID)
    }

    /// The most a guessed name may have: the brain keeps 80 characters, and
    /// a cut name would not open the app.
    static let guessLimit = 80

    /// The one app a name no tier matched was probably meant to be, typed or
    /// heard a little wrong ("Calculatr", "goole chrome"). Compared `folded`:
    /// the same first character, the same number of "." ("notes.c" is not
    /// Notes), and at most one edit, two from 8 characters. Only the closest
    /// app counts, and only when it is one app: copies with the same name or
    /// bundle id are one. Nil for a name `open` could not send back.
    static func guess(_ name: String, in apps: [URL]) -> String? {
        let query = name.trimmingCharacters(in: .whitespaces)
        guard !query.contains("/"), !query.hasPrefix("~"), let want = folded(query),
              want.count <= guessLimit + 2 else { return nil }
        func dots(_ s: [Character]) -> Int { s.reduce(0) { $1 == "." ? $0 + 1 : $0 } }
        var best = want.count >= 8 ? 2 : 1
        var closest: [URL] = []
        for url in apps {
            guard let have = folded(shownName(url)), have.first == want.first, dots(have) == dots(want),
                  let edits = distance(want, have, atMost: best) else { continue }
            if edits < best { closest = [] }
            best = edits
            closest.append(url)
        }
        guard let first = closest.min(by: { shownName($0) < shownName($1) }) else { return nil }
        let name = shownName(first)
        func id(_ url: URL) -> String? { Bundle(url: url)?.bundleIdentifier?.lowercased() }
        let firstID = id(first)
        let oneApp = closest.allSatisfy { url in
            shownName(url).caseInsensitiveCompare(name) == .orderedSame || (firstID?.isEmpty == false && id(url) == firstID)
        }
        guard oneApp, !name.isEmpty, name.count <= guessLimit,
              name.rangeOfCharacter(from: CharacterSet(charactersIn: "/:~").union(.newlines)) == nil else { return nil }
        return name
    }

    /// Edits from `a` to `b` (insert, delete, replace, or swap two
    /// neighbours: optimal string alignment), or nil when more than `limit`.
    static func distance(_ a: [Character], _ b: [Character], atMost limit: Int) -> Int? {
        guard abs(a.count - b.count) <= limit else { return nil }
        if a.isEmpty || b.isEmpty { return max(a.count, b.count) }
        var d = [[Int]](repeating: [Int](repeating: 0, count: b.count + 1), count: a.count + 1)
        for i in 0...a.count { d[i][0] = i }
        for j in 0...b.count { d[0][j] = j }
        for i in 1...a.count {
            for j in 1...b.count {
                let cost = a[i - 1] == b[j - 1] ? 0 : 1
                d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
                if i > 1, j > 1, a[i - 1] == b[j - 2], a[i - 2] == b[j - 1] {
                    d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
                }
            }
        }
        return d[a.count][b.count] <= limit ? d[a.count][b.count] : nil
    }

    enum Hit: Equatable { case none, one(URL), ambiguous }

    static func single(_ urls: [URL], signingTeamID: (URL) -> String? = ApplicationNames.signingTeamID) -> Hit {
        guard let first = urls.first else { return .none }
        if urls.count == 1 { return .one(first) }
        return version(of: urls, signingTeamID: signingTeamID).map(Hit.one) ?? .ambiguous
    }

    /// Only compare copies with one nonempty bundle ID and a common signing team,
    /// unless all copies are in the system-wide application folders. A single
    /// running copy wins even a tie. Otherwise require a unique newest running
    /// version, or a unique newest installed version when none are running.
    static func version(of urls: [URL], isRunning: (URL) -> Bool = ApplicationNames.isRunning,
                        signingTeamID: (URL) -> String? = ApplicationNames.signingTeamID) -> URL? {
        let ids = urls.map { Bundle(url: $0)?.bundleIdentifier?.lowercased() }
        guard let id = ids.first ?? nil, !id.isEmpty, ids.allSatisfy({ $0 == id }) else { return nil }
        return preferredCopy(of: urls, isRunning: isRunning, signingTeamID: signingTeamID) {
            Bundle(url: $0)?.infoDictionary?["CFBundleShortVersionString"] as? String
        }
    }

    static func preferredCopy(of urls: [URL], isRunning: (URL) -> Bool,
                              signingTeamID: (URL) -> String?, number: (URL) -> String?) -> URL? {
        let inApplications = urls.allSatisfy { url in
            let path = url.resolvingSymlinksInPath().path
            return path.hasPrefix("/Applications/") || path.hasPrefix("/System/Applications/")
        }
        if !inApplications {
            let teams = urls.map(signingTeamID)
            guard let team = teams.first ?? nil, !team.isEmpty, teams.allSatisfy({ $0 == team }) else { return nil }
        }
        let running = urls.filter(isRunning)
        if running.count == 1 { return running[0] }
        let pool = running.isEmpty ? urls : running
        let ranked = pool.map { ($0, Version(number($0))) }.sorted { $0.1.compare($1.1) == .orderedDescending }
        guard ranked.count > 1, ranked[0].1.compare(ranked[1].1) == .orderedDescending else { return nil }
        return ranked[0].0
    }

    static func hasValidSignature(_ code: SecStaticCode) -> Bool {
        SecStaticCodeCheckValidity(code, SecCSFlags(rawValue: kSecCSDoNotValidateResources), nil) == errSecSuccess
    }

    // Check the certificate chain, main executable and sealed Info.plist before
    // reading the team ID. Skip hashing the potentially multi-GB resource tree.
    static func signingTeamID(_ url: URL) -> String? {
        var code: SecStaticCode?
        var info: CFDictionary?
        guard SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess, let code,
              hasValidSignature(code),
              SecCodeCopySigningInformation(code, SecCSFlags(rawValue: kSecCSSigningInformation), &info) == errSecSuccess,
              let dict = info as? [String: Any] else { return nil }
        return dict[kSecCodeInfoTeamIdentifier as String] as? String
    }

    /// Numeric versions outrank unknown ones. Ignore trailing zeros and build
    /// metadata. For the same numeric version, a release outranks any prerelease.
    private struct Version {
        let components: [Int]
        let suffix: String

        init(_ value: String?) {
            let trimmed = (value ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            var rest = trimmed.prefix { $0 != "+" }
            var parts: [Int] = []
            while let first = rest.first, first.isNumber {
                let digits = rest.prefix(while: \.isNumber)
                guard let part = Int(digits) else { break }
                parts.append(part)
                rest = rest.dropFirst(digits.count)
                if rest.first != "." { break }
                rest = rest.dropFirst()
            }
            while parts.count > 1 && parts.last == 0 { parts.removeLast() }
            components = parts
            suffix = parts.isEmpty ? "" : String(rest.drop(while: { $0 == "-" || $0.isWhitespace }))
        }

        func compare(_ other: Self) -> ComparisonResult {
            if components != other.components {
                return components.lexicographicallyPrecedes(other.components) ? .orderedAscending : .orderedDescending
            }
            if suffix.isEmpty != other.suffix.isEmpty { return suffix.isEmpty ? .orderedDescending : .orderedAscending }
            return suffix.compare(other.suffix, options: [.caseInsensitive, .numeric])
        }
    }

    static func isRunning(_ url: URL) -> Bool {
        let path = url.resolvingSymlinksInPath().path
        return NSWorkspace.shared.runningApplications.contains { $0.bundleURL?.resolvingSymlinksInPath().path == path }
    }

    /// Apps in each directory and in its subfolders one level down, each
    /// once (/Applications/Utilities is both).
    static func candidates(in directories: [String]) -> [URL] {
        let fm = FileManager.default
        func list(_ dir: URL) -> [URL] {
            (try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isDirectoryKey],
                                         options: [.skipsHiddenFiles])) ?? []
        }
        var seen = Set<String>(), out: [URL] = []
        func add(_ url: URL) {
            if seen.insert(url.resolvingSymlinksInPath().standardizedFileURL.path).inserted { out.append(url) }
        }
        for dir in directories {
            for url in list(URL(fileURLWithPath: dir)) {
                if url.pathExtension.lowercased() == "app" {
                    add(url)
                } else if (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                    for inner in list(url) where inner.pathExtension.lowercased() == "app" { add(inner) }
                }
            }
        }
        return out
    }

    static func exact(_ query: String, in apps: [URL],
                      signingTeamID: (URL) -> String? = ApplicationNames.signingTeamID) -> Hit {
        var identity: [URL] = [], localized: [URL] = []
        for url in apps {
            switch match(query, url: url) {
            case .identity?: identity.append(url)
            case .localized?: localized.append(url)
            case nil: break
            }
        }
        return single(identity.isEmpty ? localized : identity, signingTeamID: signingTeamID)
    }

    static func words(_ s: String) -> [String] {
        s.lowercased().split(whereSeparator: { $0.isWhitespace || $0 == "-" || $0 == "_" }).map(String.init)
    }

    /// Every word of `query` is a whole word of the app's file name, and one
    /// of them is its last word (numbers aside): "word" is Microsoft Word,
    /// "settings" System Settings, but "find" is not Find My and "time" not
    /// Time Machine. Short queries ("a", "go") never match by word.
    static func byWord(_ query: String, in apps: [URL],
                      signingTeamID: (URL) -> String? = ApplicationNames.signingTeamID) -> Hit {
        let want = words(query)
        guard !want.isEmpty, want.joined().count >= 3 else { return .none }
        return single(apps.filter { url in
            let name = words(url.deletingPathExtension().lastPathComponent)
            guard let last = name.last(where: { !$0.allSatisfy(\.isNumber) }) else { return false }
            return want.allSatisfy(Set(name).contains) && want.contains(last)
        }, signingTeamID: signingTeamID)
    }

    /// An app bundle on its own: not one inside another app (helpers), not
    /// in the Trash.
    static func isStandalone(_ url: URL) -> Bool {
        let parts = url.standardizedFileURL.pathComponents
        guard url.pathExtension.lowercased() == "app", !parts.contains(".Trash") else { return false }
        return !parts.dropLast().contains { $0.lowercased().hasSuffix(".app") }
    }

    /// Where Spotlight looks: the app folders, any depth, and the system's
    /// own apps. Never a mounted disk image, Downloads or build output.
    static func spotlightRoots(home: String) -> [String] {
        ["/Applications", "/System/Applications", "/System/Library/CoreServices", home + "/Applications"]
    }

    static func spotlightArguments(_ name: String, home: String) -> [String] {
        spotlightRoots(home: home).flatMap { ["-onlyin", $0] }
            + ["kMDItemContentType == \"com.apple.application-bundle\" && "
                + "(kMDItemDisplayName == \"\(name)\"cd || kMDItemFSName == \"\(name).app\"cd)"]
    }

    /// Spotlight's apps with exactly this name, for one deeper in the app
    /// folders. Names with query-language characters are not searched;
    /// mdfind gets 1 s.
    static func spotlight(_ name: String) -> [URL] {
        guard !name.isEmpty, name.count <= 100,
              name.rangeOfCharacter(from: CharacterSet(charactersIn: "\"\\*?'").union(.controlCharacters)) == nil
        else { return [] }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/mdfind")
        p.arguments = spotlightArguments(name, home: FileManager.default.homeDirectoryForCurrentUser.path)
        let out = Pipe()
        p.standardOutput = out
        p.standardError = FileHandle.nullDevice
        let done = DispatchSemaphore(value: 0)
        p.terminationHandler = { _ in done.signal() }
        guard (try? p.run()) != nil else { return [] }
        if done.wait(timeout: .now() + 1) == .timedOut {
            p.terminate()
            return []
        }
        let text = String(data: out.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        return text.split(separator: "\n").prefix(20).map { URL(fileURLWithPath: String($0)) }
    }
}
