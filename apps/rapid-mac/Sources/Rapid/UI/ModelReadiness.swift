import Foundation

/// The single authoritative answer to two questions the app was
/// previously answering in four different places, inconsistently:
///
///   1. Can the user send a message right now?
///   2. If not — what is happening, and what should they do about it?
///
/// ## Why this type exists
///
/// Before this, readiness was re-derived per surface and the surfaces
/// disagreed. ``ChatView`` decided the empty-state subtitle from
/// ``ServerState`` alone; the composer's Send button consulted only
/// whether the draft was non-empty; ``ConnectToolsView`` rendered *two*
/// readiness sentences at once with two different verbs ("start a chat"
/// in the header, "Start a model" in the body); and the model picker
/// showed a cache glyph that said nothing about whether anything was
/// running. A user could see "Choose a model", a bright enabled Send
/// button, and — on pressing it — a transcript row reading
/// "Couldn't start ." with an empty model name.
///
/// ``ModelReadiness`` collapses all of that into one value derived once
/// per render from one set of inputs. Every surface that talks about
/// readiness reads its copy off this type, so they cannot drift.
///
/// ## The lifecycle it models
///
///     choose  →  download (if needed)  →  start  →  ready  →  send
///
/// The cases below are exactly the user-visible steps of that sequence,
/// plus the two ways out of it (``failed``, ``engineMissing``). Note
/// that ``needsDownload`` and ``needsStart`` are distinct: "chosen but
/// not on disk" and "on disk but not running" are different situations
/// with different costs (minutes vs seconds) and different copy, and
/// conflating them is most of why users could not tell choosing from
/// downloading from starting.
///
/// ## Sending and Start & Send
///
/// ``sendAllowed`` remains true only in ``ready``. The composer alone also
/// offers Start & Send in ``needsStart``: it uses the existing guarded Start
/// action, then submits the current draft once the same model is ready.
/// Cancelled or failed starts leave the draft untouched. Models that need
/// downloading or have unknown availability still require an explicit action.
///
/// Pure and free of SwiftUI so the whole truth table is unit-testable
/// without standing up a view host or a live subprocess.
enum ModelReadiness: Equatable {
    /// The engine binary is missing — setup never finished. Terminal
    /// until the user reinstalls; ``ContentView`` owns this screen.
    case engineMissing
    /// Share Compute owns exclusive residency, including preparation and teardown.
    case sharingCompute
    /// No model chosen yet (empty alias, or an internal placeholder
    /// that ``ModelDisplayName`` refuses to treat as a name).
    case noModel
    /// A real alias is chosen but its weights are not on disk.
    case needsDownload(alias: String, sizeText: String?)
    /// A real alias is chosen and cached, but nothing is serving it.
    case needsStart(alias: String)
    /// A real alias is chosen, nothing is serving it, and the catalog has
    /// finished loading WITHOUT listing it — a custom model name the user
    /// typed into "Type a model name…".
    ///
    /// Distinct from ``needsStart`` in exactly one respect, and it is the
    /// reason the case exists: we have no evidence the weights are on
    /// disk, so the copy must not claim they are. ``needsStart``'s detail
    /// ("It's already downloaded") was being shown for these aliases,
    /// contradicting the picker's own unknown-model glyph in the same row.
    /// The action is identical — ``ServerManager`` pulls on demand — so
    /// this changes only what the user is told, not what the button does.
    case unknownModel(alias: String)
    /// Weights are being pulled. ``detail`` carries bytes/speed/ETA when
    /// the byte monitor has a signal; ``fraction`` drives a determinate bar.
    case downloading(alias: String, detail: String?, fraction: Double?)
    /// Weights are on disk and the child is loading them into Metal.
    case starting(alias: String, detail: String?)
    /// Serving. The only state in which ``sendAllowed`` is true.
    case ready(alias: String)
    /// The last start or turn failed. ``action`` is the recovery step.
    case failed(alias: String?, message: String, action: Action?)

    // MARK: - Recovery / next-step actions

    /// The one concrete thing the user can do from a given state.
    ///
    /// ``chooseModel`` is the empty-state recovery route into the existing
    /// RAM-aware chooser. The nearby composer picker remains available for
    /// experienced users; the explicit action keeps first-time discovery from
    /// depending on recognizing an unresolved pop-up control.
    enum Action: Equatable {
        case chooseModel
        // Download-only. Fetches the weights without loading them, so the
        // button names exactly one step: get it onto the disk. Once it is
        // cached the readiness state flips to ``needsStart`` and the button
        // becomes ``start`` — the user decides when to actually load it (and
        // pays the memory guard then, not on a "download" they may have meant
        // only as a fetch). Two single-purpose buttons instead of the old
        // combined "Download & start" verb.
        case download(alias: String)
        case start(alias: String)
        case retry(alias: String)
        case restart(alias: String)
        case openStartupLog
        case openModelManagement

        var title: String {
            switch self {
            case .chooseModel:      return String(localized: "Choose a model")
            case .download:         return String(localized: "Download")
            case .start:            return String(localized: "Start")
            case .retry:            return String(localized: "Retry")
            case .restart:          return String(localized: "Restart")
            case .openStartupLog:   return String(localized: "Open Startup Log")
            case .openModelManagement: return String(localized: "Open Model Management")
            }
        }

        var systemImage: String {
            switch self {
            case .chooseModel:      return "square.stack.3d.up"
            case .download:         return "icloud.and.arrow.down"
            case .start:            return "play.fill"
            case .retry:            return "arrow.clockwise"
            case .restart:          return "arrow.clockwise"
            case .openStartupLog:   return "terminal"
            case .openModelManagement: return "square.stack.3d.up"
            }
        }

        /// Every public action is executable and renders as a real button.
        var isRenderable: Bool {
            true
        }

        /// The alias this action operates on, when it has one.
        var alias: String? {
            switch self {
            case .chooseModel, .openStartupLog, .openModelManagement:
                return nil
            case .download(let a), .start(let a), .retry(let a), .restart(let a):
                return a
            }
        }
    }

    /// Which status token the surface should paint. Mirrors the four
    /// roles ``ServerStatusPill`` already maps ``ServerState`` onto, so
    /// "amber means working, green means ready, red means broken" stays
    /// one fact about the app rather than a per-view convention.
    enum StatusRole: Equatable {
        case idle
        case working
        case ready
        case error
    }

    // MARK: - Inputs

    /// A pure snapshot of ``DownloadProgress`` taken at render time.
    /// Passing a snapshot rather than the `@Observable` object keeps
    /// ``resolve`` callable from tests and off the main actor.
    struct ProgressSnapshot: Equatable {
        var activity: DownloadProgress.StartupActivity
        var subtitle: String?
        var fraction: Double?
        /// Bytes on disk, only once the cache monitor has really observed
        /// them. The composer formats "1.7 GB of 2.9 GB" from these rather
        /// than re-parsing ``subtitle``.
        var bytesDownloaded: Int64?
        var totalBytes: Int64?
        /// ``DownloadProgress/etaText`` — already withheld until the rate
        /// estimate is stable, so a present value is one we may show.
        var etaText: String?

        init(
            activity: DownloadProgress.StartupActivity,
            subtitle: String? = nil,
            fraction: Double? = nil,
            bytesDownloaded: Int64? = nil,
            totalBytes: Int64? = nil,
            etaText: String? = nil
        ) {
            self.activity = activity
            self.subtitle = subtitle
            self.fraction = fraction
            self.bytesDownloaded = bytesDownloaded
            self.totalBytes = totalBytes
            self.etaText = etaText
        }
    }

    /// What the app knows about the chosen alias' weights.
    ///
    /// A four-state value rather than a `Bool?` because "we don't know"
    /// has two meanings with opposite consequences for the copy, and
    /// collapsing them into `nil` is what let an unknown custom alias be
    /// told "It's already downloaded":
    ///
    ///   * ``catalogPending`` is transient — the answer is seconds away,
    ///     and guessing "not downloaded" would flash a scary
    ///     multi-gigabyte warning at a model that is probably on disk.
    ///   * ``notInCatalog`` is permanent for as long as the alias stays
    ///     unknown. Nothing will arrive to correct it, so the copy has to
    ///     be honest about not knowing.
    enum CacheState: Equatable, Sendable {
        /// The catalog lists this alias and its weights are on disk.
        case onDisk
        /// The catalog lists this alias and its weights are not on disk.
        case notOnDisk
        /// The catalog has not answered yet. Transient.
        case catalogPending
        /// The catalog has loaded and does not list this alias.
        case notInCatalog
    }

    /// A chat-level failure worth surfacing as a readiness problem.
    /// Only consulted when the server is not itself in flight — an
    /// in-progress start always outranks a stale error from the turn
    /// that triggered it.
    struct Failure: Equatable {
        var message: String
        var kind: FailureDiagnosis.Kind?
        var alias: String?

        init(message: String, kind: FailureDiagnosis.Kind? = nil, alias: String? = nil) {
            self.message = message
            self.kind = kind
            self.alias = alias
        }
    }

    // MARK: - Resolution

    /// Derive readiness from live state.
    ///
    /// Precedence, highest first — the ordering is the contract:
    ///
    ///   1. ``engineMissing`` — nothing else is meaningful without a binary.
    ///   2. In-flight start (``downloading`` / ``starting``). Beats a
    ///      stale failure: the user pressed Retry and it is working.
    ///   3. ``ready``.
    ///   4. A crashed child, which carries its own diagnostic message.
    ///   5. A chat-level failure.
    ///   6. No model chosen.
    ///   7. Chosen but not cached → ``needsDownload``.
    ///   8. Chosen but absent from a loaded catalog → ``unknownModel``.
    ///   9. Otherwise → ``needsStart``.
    ///
    /// - Parameter cacheState: what we know about the weights. Both
    ///   "don't know" states resolve to a start rather than a download —
    ///   claiming a multi-gigabyte pull is required when we cannot prove
    ///   it is the more misleading error, and the Start action behaves
    ///   identically either way (``ServerManager`` pulls on demand). They
    ///   differ only in the copy: ``catalogPending`` keeps
    ///   ``needsStart``'s "it's already downloaded" (in a second the
    ///   catalog will confirm it, and for the launch model it is nearly
    ///   always true), while ``notInCatalog`` gets ``unknownModel``,
    ///   which promises nothing about the disk.
    static func resolve(
        serverState: ServerState,
        alias: String,
        cacheState: CacheState,
        sizeText: String? = nil,
        progress: ProgressSnapshot? = nil,
        failure: Failure? = nil,
        startupFailure: SidecarStartupFailure? = nil,
        // True while a download-only job (the ``download`` action, not a
        // serve) is fetching this alias. Lets the banner show progress for a
        // "Download" tap even though the server stays ``.idle`` — the serve
        // path's progress rides ``serverState == .starting`` instead.
        downloadInFlight: Bool = false
    ) -> ModelReadiness {
        if case .missing = serverState { return .engineMissing }

        // A live serve-state describes the SERVING model. It may speak for
        // the current pick only under the rules below — otherwise a user who
        // selects B while A is still serving would see B's surface driven by
        // A. `.starting` uses the permissive rule (it never enables Send, so
        // the only harm is a name, and at launch the picker breadcrumb
        // legitimately lags the auto-started model); `.ready` uses the strict
        // rule because it is the one Send-enabling state and must never light
        // up against a model the dispatch path isn't holding. (#1505 follow-up.)
        if case .starting(let starting) = serverState,
           serveStateSpeaksForSelection(serving: starting, selected: alias) {
            // Defensive fallback rather than `?? starting`: if BOTH the
            // serving alias and the picker's are placeholders, echoing
            // the raw string would render "Starting Loading" or, worse,
            // "Starting " with a trailing space. ``ModelDisplayName``
            // already uses this phrase for the same situation.
            let name = displayable(starting) ?? displayable(alias) ?? String(localized: "your local model")
            let activity = progress?.activity ?? .starting
            if case .downloading = activity {
                return .downloading(
                    alias: name,
                    detail: progress?.subtitle,
                    fraction: progress?.fraction
                )
            }
            return .starting(alias: name, detail: startingDetail(for: activity, subtitle: progress?.subtitle))
        }

        if case .ready(let serving) = serverState,
           readyDescribesSelection(serving: serving, selected: alias),
           let name = displayable(serving) {
            return .ready(alias: name)
        }

        // A failure belongs to the model that FAILED, not to whatever the
        // picker holds now.
        //
        // Both branches below used to fire unconditionally, so once
        // `kimi-k2.6` crashed the banner was pinned to it: choosing
        // `bonsai-1.7b-2bit` — or anything else — kept rendering Kimi's
        // failure, its Retry, and its name in the placeholder and the
        // tooltip. The chat-level branch was worse than stale, it was
        // wrong: it read `failure.alias ?? alias`, so a failure with no
        // recorded alias got re-attributed to the newly chosen model and
        // accused it of an error it never had.
        //
        // Neither branch mutates ``ServerManager`` or drops the failed
        // turn from the transcript. The child really did crash and the
        // user really should still see that message in their history;
        // what changes is only whether the failure is still THIS
        // selection's problem.
        let selected = displayable(alias)

        if case .crashed(let crashed, let message) = serverState {
            let name = displayable(crashed)
            if failureApplies(failedAlias: name, selectedAlias: selected) {
                if let startupFailure {
                    return .failed(
                        alias: name,
                        message: startupFailure.message,
                        action: .openStartupLog
                    )
                }
                return .failed(
                    alias: name,
                    message: crashMessage(raw: message, alias: name),
                    action: name.map { ModelReadiness.Action.retry(alias: $0) }
                )
            }
        }

        if let failure {
            let name = displayable(failure.alias)
            if failureApplies(failedAlias: name, selectedAlias: selected) {
                return .failed(
                    alias: name,
                    message: failureMessage(failure),
                    action: failureAction(kind: failure.kind, alias: name)
                )
            }
        }

        guard let name = selected else { return .noModel }

        switch cacheState {
        case .notOnDisk:
            // A download-only job in flight shows as work, not as a fresh
            // "Download" call to action — otherwise the button would sit
            // unchanged while bytes stream and read as unresponsive.
            if downloadInFlight {
                return .downloading(
                    alias: name,
                    detail: progress?.subtitle,
                    fraction: progress?.fraction
                )
            }
            return .needsDownload(alias: name, sizeText: normalizedSize(sizeText))
        case .notInCatalog:
            return .unknownModel(alias: name)
        case .onDisk, .catalogPending:
            return .needsStart(alias: name)
        }
    }

    /// Preserve the recovery policy already defined by `FailureDiagnoser`
    /// instead of flattening every readiness failure into Retry.
    private static func failureAction(
        kind: FailureDiagnosis.Kind?,
        alias: String?
    ) -> Action? {
        guard let kind else { return alias.map(Action.retry) }
        switch FailureDiagnoser.diagnosis(for: kind, modelAlias: alias).action {
        case .openModelManagement:
            return .openModelManagement
        case .restart:
            return alias.map(Action.restart)
        case .retry:
            return alias.map(Action.retry)
        case .switchDownloadSource, .openWebSearchSettings, .none:
            // These actions belong to their originating surfaces, not the
            // readiness banner. Preserve its legacy Retry contract.
            return alias.map(Action.retry)
        }
    }

    // MARK: - Derived presentation

    /// True only when a message can actually be sent right now.
    var sendAllowed: Bool {
        if case .ready = self { return true }
        return false
    }

    var isReady: Bool { sendAllowed }

    /// True when the state is a fault the user has to act on, as opposed
    /// to a step they have not taken yet or work already in flight.
    var isFailure: Bool {
        switch self {
        case .failed, .engineMissing: return true
        default:                      return false
        }
    }

    var statusRole: StatusRole {
        switch self {
        case .engineMissing, .failed:      return .error
        case .sharingCompute, .noModel, .needsDownload,
             .needsStart, .unknownModel:   return .idle
        case .downloading, .starting:      return .working
        case .ready:                       return .ready
        }
    }

    /// True while work is in flight, so a status dot knows to pulse.
    var isWorking: Bool {
        switch self {
        case .downloading, .starting: return true
        default:                      return false
        }
    }

    /// The alias this state is about, when it has one.
    var alias: String? {
        switch self {
        case .engineMissing, .sharingCompute, .noModel:
            return nil
        case .needsDownload(let a, _), .needsStart(let a), .unknownModel(let a),
             .downloading(let a, _, _), .starting(let a, _), .ready(let a):
            return a
        case .failed(let a, _, _):
            return a
        }
    }

    /// Determinate progress, when a fraction is genuinely known.
    var progressFraction: Double? {
        if case .downloading(_, _, let fraction) = self { return fraction }
        return nil
    }

    var action: Action? {
        switch self {
        case .engineMissing, .sharingCompute:   return nil
        case .noModel:                          return .chooseModel
        case .needsDownload(let a, _):          return .download(alias: a)
        case .needsStart(let a),
             .unknownModel(let a):              return .start(alias: a)
        case .downloading, .starting, .ready:   return nil
        case .failed(_, _, let action):         return action
        }
    }

    // MARK: - Copy
    //
    // One vocabulary, used by every surface (item 4 of the Phase 1
    // brief): you CHOOSE a model, DOWNLOAD it if needed, START it, and
    // then it is READY. No surface may invent a fifth verb — the old
    // "start a chat to generate the key" in Connect Tools is exactly the
    // drift this section exists to prevent.

    /// Short status line — the bold half of the readiness banner.
    var headline: String { headline(displayName: nil) }

    func headline(displayName: String?) -> String {
        let name = displayName?.trimmingCharacters(in: .whitespacesAndNewlines)
        func shown(_ alias: String) -> String { name.flatMap { $0.isEmpty ? nil : $0 } ?? ModelDisplayName.name(for: alias) }
        switch self {
        case .sharingCompute: return String(localized: "Local chat paused for sharing")
        case .engineMissing:
            return String(localized: "Setup didn't finish")
        case .noModel:
            return String(localized: "No model chosen")
        case .needsDownload(let alias, _):
            let a = shown(alias)
            return String(localized: "\(a) isn't downloaded yet")
        case .needsStart(let alias), .unknownModel(let alias):
            let a = shown(alias)
            return String(localized: "\(a) isn't running")
        case .downloading(let alias, _, _):
            let a = shown(alias)
            return String(localized: "Downloading \(a)")
        case .starting(let alias, _):
            let a = shown(alias)
            return String(localized: "Starting \(a)")
        case .ready(let alias):
            let a = shown(alias)
            return String(localized: "Ready — \(a)")
        case .failed(let name, _, _):
            guard let name else { return String(localized: "Something went wrong") }
            let a = shown(name)
            return String(localized: "Couldn't start \(a)")
        }
    }

    /// The explanation under the headline. This is the "clearly explain
    /// why sending is unavailable" half of the contract.
    var detail: String? {
        switch self {
        case .sharingCompute: return String(localized: "Stop sharing in Share Compute and wait for it to finish before starting a local model.")
        case .engineMissing:
            return String(localized: "Rapid-MLX can't find its engine. Reopen the app to run setup again.")
        case .noModel:
            // Points at the picker rather than duplicating it as a button.
            return String(localized: "Choose a model in the box below to get started.")
        case .needsDownload(_, let sizeText):
            if let sizeText {
                return String(localized: "It downloads once (\(sizeText)), then starts in seconds.")
            }
            return String(localized: "It downloads once, then starts in seconds.")
        case .needsStart:
            return String(localized: "It's already downloaded — starting takes a few seconds.")
        case .unknownModel:
            // Deliberately promises nothing. We cannot say it is
            // downloaded (the old copy did), we cannot quote a size, and
            // we must not promise a download either: ``ServerManager``
            // pulls on demand only for a name it accepts, and this one
            // came from free text. State the one thing that is true —
            // that we do not know — and let Start report the rest.
            return String(localized: "Rapid doesn't know this one, so it can't say whether it's already on your Mac.")
        case .downloading(_, let detail, _):
            return detail ?? String(localized: "Starting the download…")
        case .starting(_, let detail):
            return detail ?? String(localized: "Loading the model into memory…")
        case .ready:
            return nil
        case .failed(_, let message, _):
            return message
        }
    }

    /// Placeholder for the compose field. Terse — it names the blocking
    /// step rather than repeating the banner's full sentence, so the two
    /// are complementary instead of redundant.
    var composerPlaceholder: String {
        switch self {
        case .sharingCompute: return String(localized: "Stop sharing to use local chat")
        case .engineMissing:            return String(localized: "Setup didn't finish")
        case .noModel:                  return String(localized: "Choose a model first")
        case .needsDownload(let a, _):  return String(localized: "Download \(ModelDisplayName.name(for: a)) first")
        case .needsStart(let a),
             .unknownModel(let a):      return String(localized: "Start \(ModelDisplayName.name(for: a)) first")
        // The composer's load status already names the model and the step
        // directly above the field; the placeholder says the other half —
        // that typing is fine now.
        case .downloading, .starting:   return String(localized: "You can type while the model gets ready…")
        case .ready:                    return String(localized: "Send a message…")
        case .failed:                   return String(localized: "Retry to continue")
        }
    }

    /// Only a known, downloaded, stopped model can start from the composer.
    var startAndSendAlias: String? {
        if case .needsStart(let alias) = self { return alias }
        return nil
    }

    /// What a message pressed now would wait for, when the model is already
    /// on its way. The composer holds the draft and sends it on ready, so the
    /// user can press Send once and stop watching a download.
    var queuedSendWait: StartAndSendIntent.Wait? {
        switch self {
        case .downloading: return .download
        case .starting:    return .load
        default:           return nil
        }
    }

    /// Explain the empty draft before offering to start and send.
    func composerSendTooltip(hasDraft: Bool) -> String {
        if case .needsStart(let a) = self, !hasDraft {
            return String(localized: "Type a message, then Start & Send to start \(ModelDisplayName.name(for: a)).")
        }
        if hasDraft, queuedSendWait != nil { return String(localized: "Send when ready") }
        return startAndSendAlias == nil ? sendTooltip : String(localized: "Start & Send")
    }

    /// Keep ready sends silent; announce why a gated or empty send is disabled.
    func composerSendHint(hasDraft: Bool) -> String {
        if startAndSendAlias != nil {
            return hasDraft ? "" : composerSendTooltip(hasDraft: hasDraft)
        }
        if hasDraft, queuedSendWait != nil { return "" }
        return sendAllowed ? "" : sendTooltip
    }

    /// Send-button tooltip. Doubles as the VoiceOver announcement when a
    /// gated send is attempted, so both channels say the same thing.
    var sendTooltip: String {
        switch self {
        case .sharingCompute: return String(localized: "Stop sharing to use local chat")
        case .engineMissing:
            return String(localized: "Rapid-MLX can't find its engine yet.")
        case .noModel:
            return String(localized: "Choose a model before sending.")
        case .needsDownload(let a, _):
            return String(localized: "Download \(ModelDisplayName.name(for: a)) before sending.")
        case .needsStart(let a), .unknownModel(let a):
            return String(localized: "Start \(ModelDisplayName.name(for: a)) before sending.")
        case .downloading(let a, _, _):
            return String(localized: "\(ModelDisplayName.name(for: a)) is still downloading.")
        case .starting(let a, _):
            return String(localized: "\(ModelDisplayName.name(for: a)) is still starting.")
        case .ready:
            return String(localized: "Send")
        case .failed(let a, _, _):
            return a.map { String(localized: "\(ModelDisplayName.name(for: $0)) isn't running — retry to continue.") }
                ?? String(localized: "Not ready to send yet.")
        }
    }

    /// The line under "Ask anything" on the chat hero. Preserves the two
    /// strings the approved empty state already shipped ("Choose a model
    /// to start", "Chatting with <alias>") and extends the same voice to
    /// the states that previously had none.
    var emptyStateSubtitle: String {
        switch self {
        case .sharingCompute: return String(localized: "Local chat paused for sharing")
        case .engineMissing:
            return String(localized: "Setup didn't finish")
        case .noModel:
            return String(localized: "Choose a model to start")
        case .needsDownload(let a, _):
            return String(localized: "Download \(ModelDisplayName.name(for: a)) to start")
        case .needsStart(let a), .unknownModel(let a):
            return String(localized: "Start \(ModelDisplayName.name(for: a)) to begin")
        case .downloading:
            return String(localized: "Downloading your local model…")
        case .starting:
            return String(localized: "Preparing your local model…")
        case .ready(let a):
            return String(localized: "Chatting with \(ModelDisplayName.name(for: a))")
        case .failed(let a, _, _):
            return a.map { String(localized: "Couldn't start \(ModelDisplayName.name(for: $0))") } ?? String(localized: "Something went wrong")
        }
    }

    /// The quieter third line on the hero. Nil whenever the subtitle
    /// already says everything — an empty state should not stack three
    /// sentences that mean the same thing.
    var emptyStateHint: String? {
        switch self {
        case .needsDownload(_, let sizeText):
            guard let sizeText else { return nil }
            return String(localized: "First download is about \(sizeText).")
        case .downloading(_, let detail, _):
            return detail
        case .failed(_, let message, _):
            return message
        default:
            return nil
        }
    }

    /// Composed VoiceOver label for the readiness banner. Comma-joined
    /// tokens are how AppKit consumes a composed label.
    var accessibilityLabel: String { accessibilityLabel(displayName: nil) }

    func accessibilityLabel(displayName: String?) -> String {
        var parts = [headline(displayName: displayName)]
        if let detail { parts.append(detail) }
        return parts.joined(separator: ", ")
    }

    /// Is a recorded failure still the CURRENT selection's problem?
    ///
    /// Three cases, and the asymmetry between the last two is the point:
    ///
    ///   * Nothing chosen — show the failure. It is the most useful thing
    ///     on screen, and there is no other model to describe instead.
    ///   * A model is chosen and the failure names a model — show it only
    ///     when they are the same model.
    ///   * A model is chosen and the failure names nothing — suppress it.
    ///     We cannot prove the failure is about this model, and blaming
    ///     the user's fresh pick for an unattributable error is the worse
    ///     of the two mistakes. The selection's own state is shown
    ///     instead, which is always true.
    ///
    /// ``static`` so the rule can be pinned directly by tests rather than
    /// only through the eight-case resolve matrix.
    static func failureApplies(failedAlias: String?, selectedAlias: String?) -> Bool {
        guard let selectedAlias else { return true }
        guard let failedAlias else { return false }
        return failedAlias == selectedAlias
    }

    /// Permissive rule for a NON-Send-enabling serve-state (``.starting``):
    /// may the in-flight start describe the current pick?
    ///
    ///   * serving real, selected real → only when they are the same model.
    ///   * serving real, selection not synced yet (placeholder) → yes: the
    ///     launch frame where the picker breadcrumb lags the auto-started
    ///     model. Show the real serving name.
    ///   * serving is a placeholder (an engine "Loading" with no alias) →
    ///     yes ONLY when the selection is also unresolved. If a *real* model
    ///     B is selected we must NOT claim "Starting B" and suppress B's
    ///     Start — we cannot prove the placeholder start is B's, so resolve
    ///     B's own state instead. (#1505; codex r2.)
    static func serveStateSpeaksForSelection(serving: String, selected: String) -> Bool {
        switch (displayable(serving), displayable(selected)) {
        case (.some(let servingName), .some(let selectedName)):
            return servingName == selectedName
        case (.some, .none):
            return true
        case (.none, .none):
            return true
        case (.none, .some):
            return false
        }
    }

    /// Strict rule for the Send-enabling ``.ready`` state: it may describe
    /// the selection ONLY when a real serving model equals a real selected
    /// model. If a different model is serving, or nothing is really selected
    /// yet, ``.ready`` must NOT win — resolving the selection's own state
    /// keeps Send gated instead of enabling it against an alias the dispatch
    /// path (``ChatView.send(_:alias:)``) isn't holding. (#1505.)
    static func readyDescribesSelection(serving: String, selected: String) -> Bool {
        guard let servingName = displayable(serving),
              let selectedName = displayable(selected) else { return false }
        return servingName == selectedName
    }

    /// Whether a turn-level error attributed to ``failureAlias`` should
    /// still show in the composer once the currently-selected model is
    /// ready. An unattributed error (a generic 500 with no alias recorded)
    /// always shows; an attributed one shows only for the model it came
    /// from — so switching to a healthy model does not inherit the previous
    /// model's error banner. Distinct from ``failureApplies`` (which
    /// suppresses an unattributed *readiness* failure): a turn error with no
    /// alias is about the turn the user just took, so it is shown. (#1505.)
    static func turnErrorApplies(failureAlias: String?, selectedAlias: String?) -> Bool {
        guard let failureAlias else { return true }
        return failureAlias == selectedAlias
    }

    // MARK: - Pure helpers

    /// A name we are willing to show a user, or `nil`. Routed through
    /// ``ModelDisplayName`` so an internal placeholder ("Loading",
    /// "Starting", "") can never be interpolated into copy as if it
    /// were a model — the defect behind "Couldn't start .".
    private static func displayable(_ alias: String?) -> String? {
        guard let alias else { return nil }
        return ModelDisplayName.configValue(alias: alias)
    }

    /// Treat an empty size string (``ModelSizing`` has no estimate for
    /// this alias) as absent rather than rendering "(  )".
    private static func normalizedSize(_ sizeText: String?) -> String? {
        guard let sizeText, !sizeText.trimmingCharacters(in: .whitespaces).isEmpty else {
            return nil
        }
        return sizeText
    }

    /// Copy for the ``starting`` detail line, keyed off the same
    /// ``StartupActivity`` the picker's own progress subtitle uses so
    /// the two can never claim different phases.
    private static func startingDetail(
        for activity: DownloadProgress.StartupActivity,
        subtitle: String?
    ) -> String? {
        switch activity {
        case .warmingUp:  return String(localized: "Warming up…")
        case .loading:    return subtitle ?? String(localized: "Loading the model into memory…")
        case .starting:   return subtitle ?? String(localized: "Starting the model…")
        case .downloading: return subtitle
        }
    }

    /// A crashed child's raw message is engine output. Prefer the
    /// classified sentence; fall back to the raw text only when it is
    /// short enough to already read as prose.
    private static func crashMessage(raw: String, alias: String?) -> String {
        let kind = FailureDiagnoser.modelLoadFailureKind(raw: raw)
        return FailureDiagnoser.diagnosis(for: kind, modelAlias: alias).message
    }

    /// Prefer the structured diagnosis over the display string. This is
    /// what puts ``ChatViewModel.lastFailureKind`` to work — it was
    /// computed and discarded before.
    private static func failureMessage(_ failure: Failure) -> String {
        if let kind = failure.kind {
            return FailureDiagnoser.diagnosis(for: kind, modelAlias: failure.alias).message
        }
        return failure.message
    }
}

/// Pure intent state; ChatViewModel owns it so rebuilding ChatView cannot
/// lose an outstanding start or permit a second Send. It never owns drafts.
struct StartAndSendIntent: Equatable {
    /// The step a pending message is waiting on.
    enum Wait: Equatable {
        /// The composer asked for this start itself.
        case start
        /// The weights are still arriving; a start follows them.
        case download
        /// Somebody else's start is already under way.
        case load
    }

    struct Pending: Equatable {
        let id: UUID
        var conversationID: UUID
        let alias: String
        var wait: Wait = .start
        /// Chat is off screen while the message waits, so it is text only.
        var composerAway = false
        var startAttemptFinished = false
        /// The download has landed. Its row leaves the list soon after, which
        /// must not lose the message.
        var downloadFinished = false
    }

    /// ``start`` asks the caller to start the model: the download the message
    /// was waiting on has landed, and a download never loads on its own.
    enum Resolution { case wait, start, send, cancel }
    private(set) var pending: Pending?

    @discardableResult
    mutating func begin(conversationID: UUID, alias: String, wait: Wait = .start) -> UUID? {
        guard pending == nil else { return nil }
        let request = Pending(id: UUID(), conversationID: conversationID, alias: alias, wait: wait)
        pending = request
        return request.id
    }

    /// Leaving Chat drops a start the composer owns. A message waiting on a
    /// download outlives the visit to another tab, because that is the point
    /// of queueing it. Attachments live in the view and do not, so a message
    /// that has any is taken back rather than sent without them.
    mutating func composerDisappeared(hasAttachments: Bool) {
        if hasAttachments || pending?.wait == .start { pending = nil }
        pending?.composerAway = true
    }

    /// Someone with no history yet can only come back through New Chat, which
    /// hands the same unsent draft to a new conversation. The queue goes with
    /// it. New Chat pressed inside Chat still starts clean.
    func following(emptyChatTo conversationID: UUID) -> StartAndSendIntent {
        guard var moved = pending, moved.composerAway else { return StartAndSendIntent() }
        moved.conversationID = conversationID
        var intent = StartAndSendIntent()
        intent.pending = moved
        return intent
    }

    /// Told by the window even while Chat is off screen. Once the model has
    /// begun loading for any reason, finding it stopped again means someone
    /// stopped it, and the queue must not start it a second time.
    mutating func modelBecame(_ readiness: ModelReadiness) {
        guard let pending, pending.wait == .download, readiness.alias == pending.alias else { return }
        switch readiness {
        case .starting, .ready: self.pending?.wait = .load
        default: break
        }
    }

    /// Told by the window even while Chat is off screen. A message belongs to
    /// the download it was queued behind: once that one is stopped or fails, a
    /// later download of the same model must not send it. An automatic
    /// reconnect is still the same download and keeps reporting `.running`.
    mutating func downloadBecame(_ status: DownloadManager.Job.Status?) {
        guard let waiting = pending, waiting.wait == .download, let status else { return }
        switch status {
        case .completed: pending?.downloadFinished = true
        case .running where !waiting.downloadFinished: break
        default: pending = nil
        }
    }

    mutating func finishStartAttempt(_ id: UUID, served: Bool) {
        guard pending?.id == id else { return }
        guard served else {
            pending = nil
            return
        }
        pending?.startAttemptFinished = true
    }

    mutating func resolve(
        readiness: ModelReadiness, conversationID: UUID, selectedAlias: String,
        isStreaming: Bool, isImportingFiles: Bool,
        downloadStatus: DownloadManager.Job.Status? = nil,
        startsAfterDownload: Bool = false
    ) -> Resolution {
        pending?.composerAway = false
        guard let pending else { return .wait }
        guard pending.conversationID == conversationID, pending.alias == selectedAlias else {
            self.pending = nil
            return .cancel
        }
        switch readiness {
        case .ready(let alias) where alias == pending.alias:
            guard !isStreaming, !isImportingFiles else { return .wait }
            self.pending = nil // Consume before the caller enters the normal send path.
            return .send
        case .downloading(let alias, _, _) where alias == pending.alias && pending.wait != .start:
            return .wait
        case .starting(let alias, _) where alias == pending.alias:
            // From here a return to ``needsStart`` means the load was declined.
            modelBecame(readiness)
            return .wait
        case .needsStart(let alias) where alias == pending.alias && pending.wait == .download:
            // ``needsStart`` also covers a catalog that is being re-read, so
            // only this model's finished download may start it. A stopped one
            // must never come back on its own.
            switch pending.downloadFinished ? .completed : downloadStatus {
            case .running: return .wait
            // First-run setup starts its own model; a second start would race it.
            case .completed where startsAfterDownload: return .wait
            case .completed:
                self.pending?.wait = .start
                return .start
            default:
                self.pending = nil
                return .cancel
            }
        case .needsStart(let alias) where alias == pending.alias && pending.wait == .load:
            self.pending = nil
            return .cancel
        case .needsStart(let alias) where alias == pending.alias && !pending.startAttemptFinished:
            return .wait
        default:
            self.pending = nil
            return .cancel
        }
    }
}
