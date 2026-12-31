import Foundation
import Observation

/// Estimates denoising time from reported step-start transitions, not a wall clock.
///
/// The HUD redraws many times while one diffusion step is running. Recomputing
/// from that live clock makes "time left" grow on every redraw until the next
/// step arrives. This sampler changes only when the engine reports new work,
/// and deliberately waits for two observations before claiming an ETA.
struct ImageDenoiseETA {
    private(set) var secondsRemaining: TimeInterval?
    private var lastStep: Int?
    private var lastElapsed: TimeInterval?
    private var secondsPerStep: TimeInterval?

    mutating func observe(step: Int, total: Int, elapsed: TimeInterval) {
        guard step > 0, total >= step else {
            if step > total, total > 0 { secondsRemaining = nil }
            return
        }
        guard elapsed.isFinite, elapsed >= 0 else { return }

        guard let previousStep = lastStep,
              let previousElapsed = lastElapsed,
              step > previousStep else {
            if lastStep == nil || step > (lastStep ?? 0) {
                lastStep = step
                lastElapsed = elapsed
            }
            if let secondsPerStep {
                secondsRemaining = secondsPerStep * Double(total - step + 1)
            }
            return
        }

        let completedSteps = step - previousStep
        let interval = (elapsed - previousElapsed) / Double(completedSteps)
        if interval.isFinite, interval > 0 {
            // A small exponential smoothing window reacts to sustained speed
            // changes without making every slightly noisy step jerk the HUD.
            secondsPerStep = secondsPerStep.map { $0 * 0.75 + interval * 0.25 } ?? interval
            // The engine reports `step = t + 1` when that step starts. The
            // current step therefore still belongs in the remaining-work count.
            secondsRemaining = secondsPerStep.map { $0 * Double(total - step + 1) }
        }
        lastStep = step
        lastElapsed = elapsed
    }

    mutating func reset() {
        self = Self()
    }
}

/// State + orchestration for the Images tab. Mirrors ``ChatViewModel``:
/// an ``@Observable`` store the view binds to, owning the image client and
/// the results, and reading ``ServerManager.activePort`` / ``activeBearer``
/// at request time (never caching — they change across a reload).
@MainActor
@Observable
final class ImageGenViewModel {
    /// Aspect ratio stays independent from output resolution so changing one
    /// never silently resets the other.
    enum Aspect: String, CaseIterable, Identifiable {
        case square, portrait, landscape
        var id: String { rawValue }
        var label: String {
            switch self {
            case .square: return "1:1"
            case .portrait: return "3:4"
            case .landscape: return "4:3"
            }
        }
        func dimensions(for resolution: Resolution) -> (width: Int, height: Int) {
            switch self {
            case .square: return (resolution.longEdge, resolution.longEdge)
            case .portrait: return (resolution.longEdge * 3 / 4, resolution.longEdge)
            case .landscape: return (resolution.longEdge, resolution.longEdge * 3 / 4)
            }
        }

        func size(for resolution: Resolution) -> String {
            let dimensions = dimensions(for: resolution)
            return "\(dimensions.width)x\(dimensions.height)"
        }
    }

    /// Long-edge output presets. Every aspect maps these values to dimensions
    /// accepted by the server (256...2048 and a multiple of 16).
    enum Resolution: Int, CaseIterable, Identifiable {
        case compact = 512
        case balanced = 768
        case detailed = 1024
        case large = 1280
        case high = 1536
        case maximum = 2048

        var id: Int { rawValue }
        var longEdge: Int { rawValue }
    }

    /// User-visible phases of a render. A completed denoise is not a completed
    /// request: VAE decode, image encoding, transport, and client decode still
    /// happen after the final sampling step.
    enum Phase: Equatable { case preparing, denoising, finalizing }

    static func nextPhase(from current: Phase, progress: ImageClient.ImageProgress) -> Phase {
        if progress.running { return .denoising }
        if progress.total > 0, progress.step >= progress.total {
            return .finalizing
        }
        return .preparing
    }

    /// A few one-tap prompt starters to beat the blank page.
    static let starters: [String] = [
        "A cozy ramen shop at night in the rain, neon, steam, 35mm",
        "Studio portrait of an elderly fisherman, dramatic side light",
        "A minimalist product shot of a ceramic mug on linen",
        "A whale drifting through clouds above a city at dusk",
    ]

    // MARK: - Composed input
    var prompt: String = ""
    var aspect: Aspect = .square
    /// Defaults to the smallest preset: on-device diffusion cost scales with
    /// pixel count, so 512² is the fastest first render and the least likely
    /// to swap on a small-memory Mac. Users who want detail step up explicitly.
    var resolution: Resolution = .compact

    var outputSize: String {
        aspect.size(for: resolution)
    }

    var outputSizeLabel: String {
        outputSize.replacingOccurrences(of: "x", with: " × ")
    }

    // MARK: - Catalog
    /// Every installed/available image model (all image capability rows). The
    /// picker lists these directly — one dropdown that scales to N models,
    /// same shape as the chat picker, rather than a fixed set of boxes.
    var imageModels: [ModelEntry] = []
    var catalogLoaded: Bool = false
    /// The alias the picker points at. Settable directly by the dropdown.
    var selectedAlias: String = ""

    var generationModels: [ModelEntry] {
        ModelSelectionPurpose.imageGeneration.entries(in: imageModels)
    }

    var editModels: [ModelEntry] {
        ModelSelectionPurpose.imageEditing.entries(in: imageModels)
    }

    var selectableModels: [ModelEntry] {
        isEditing ? editModels : generationModels
    }

    // MARK: - Results
    /// Cap on the durable gallery. Each result holds a full-resolution
    /// PNG (multiple MB), so an unbounded list would grow app memory without
    /// limit across a long session; older results roll off the end.
    static let maxResults = ImageArtifactStore.defaultLimit
    /// Newest-first durable gallery (the filmstrip).
    var results: [GeneratedImage] = []
    /// The focal image the stage shows; nil ⇒ newest, or empty state.
    var activeID: GeneratedImage.ID?
    var activeImage: GeneratedImage? {
        if let editSource { return editSource }
        if let activeID, let hit = results.first(where: { $0.id == activeID }) { return hit }
        return results.first
    }

    // MARK: - Run state
    var isGenerating: Bool = false
    var phase: Phase = .preparing
    var progress: ImageClient.ImageProgress?
    var errorMessage: String?
    /// True only for the window between "Cancel pressed" and the run ending.
    private(set) var cancelling: Bool = false
    /// Immutable request target used by progress, status copy, and Cancel while
    /// the picker may still be bound to a different catalog selection.
    private(set) var inFlightAlias: String?
    /// When the current run started — drives a live elapsed clock in the HUD
    /// that keeps moving even during the cold model-load phase.
    private(set) var genStartedAt: Date?
    /// Frozen between reported denoise-step starts so the countdown cannot grow
    /// merely because the HUD redraw clock advanced.
    private(set) var denoiseETASeconds: TimeInterval?
    private var denoiseETA = ImageDenoiseETA()

    /// Steps the bar should assume before the server reports a live total.
    /// Prefer catalog defaults, falling back to engine family defaults.
    var estimatedSteps: Int {
        let alias = inFlightAlias ?? selectedAlias
        return progress?.total ?? imageModels.first { $0.alias == alias }?.imageDefaultSteps ?? Self.seedSteps(for: alias)
    }

    /// Engine family defaults, including the Qwen-Image 2.1 compatibility alias.
    nonisolated static func seedSteps(for alias: String) -> Int {
        if alias.localizedCaseInsensitiveContains("flux3-klein") {
            return alias.localizedCaseInsensitiveContains("base") ? 50 : 16
        }
        // The distilled Qwen-Image 2.1 Turbo checkpoint runs its eight-step schedule.
        if alias.localizedCaseInsensitiveContains("qwen-image-2.1-turbo") { return 8 }
        if alias.lowercased() == "qwen-image"
            || alias.localizedCaseInsensitiveContains("qwen-image-2.1") { return 40 }
        if alias.localizedCaseInsensitiveContains("qwen-image") { return 20 }
        if alias.localizedCaseInsensitiveContains("minimax-h3-image") { return 6 }
        if alias.localizedCaseInsensitiveContains("hidream-o1") { return 28 }
        if alias.localizedCaseInsensitiveContains("sd35")
            || alias.localizedCaseInsensitiveContains("stable-diffusion-3.5") { return 28 }
        if alias.localizedCaseInsensitiveContains("sdxl") { return 30 }
        if alias.localizedCaseInsensitiveContains("bonsai-image") { return 4 }
        return alias.localizedCaseInsensitiveContains("z-image") ? 8 : 4
    }

    /// A readable name for the selected model, shown in the cold-load HUD.
    var selectedDisplayName: String {
        Self.hudDisplayName(for: inFlightAlias ?? selectedAlias)
    }

    /// The friendly catalog name ("Bonsai Image · 4B · 2-bit"); unknown
    /// aliases fall back to the alias itself.
    nonisolated static func hudDisplayName(for alias: String) -> String {
        alias.isEmpty ? String(localized: "the model") : ModelDisplayName.name(for: alias)
    }

    // MARK: - Edit
    private(set) var additionalReferences: [GeneratedImage] = []
    private(set) var pendingReferenceImports = 0
    private var editSessionID = UUID()
    var attributionLabel: String? {
        imageModels.first { $0.alias == selectedAlias }?.imageAttributionLabel
    }

    var maxReferenceImages: Int {
        max(1, min(10, imageModels.first { $0.alias == selectedAlias }?.maxReferenceImages ?? 1))
    }
    func addReference(_ image: GeneratedImage) {
        guard isEditing,
              additionalReferences.count + pendingReferenceImports + 1 < maxReferenceImages else { return }
        additionalReferences.append(image)
    }
    func clearReferences() {
        editSessionID = UUID()
        additionalReferences = []
    }

    /// Reserve the whole selection before scheduling work so submission cannot
    /// race the first import. A session change invalidates both results and errors.
    @discardableResult
    func importEditImages(
        at urls: [URL], addingReference: Bool = false,
        loadPNG: @escaping @MainActor (URL) async throws -> Data = {
            try await EditImageImporter.pngData(from: $0)
        }
    ) -> Task<Void, Never>? {
        guard !urls.isEmpty, !isGenerating else { return nil }
        if addingReference {
            guard isEditing else { return nil }
            guard urls.count + additionalReferences.count + pendingReferenceImports + 1 <= maxReferenceImages else {
                errorMessage = maxReferenceImages == 1
                    ? String(localized: "This model accepts up to 1 reference image.")
                    : String(localized: "This model accepts up to \(maxReferenceImages) reference images.")
                return nil
            }
        } else {
            // Replacing the source also invalidates an earlier source import.
            editSessionID = UUID()
        }
        let sessionID = editSessionID
        pendingReferenceImports += urls.count
        return Task { [self] in
            defer { pendingReferenceImports -= urls.count }
            for url in urls {
                guard editSessionID == sessionID, !Task.isCancelled else { return }
                do {
                    let png = try await loadPNG(url)
                    guard editSessionID == sessionID, !Task.isCancelled else { return }
                    let image = GeneratedImage(
                        pngData: png, prompt: url.deletingPathExtension().lastPathComponent, isEdit: false
                    )
                    if addingReference {
                        guard isEditing, additionalReferences.count + 1 < maxReferenceImages else { return }
                        additionalReferences.append(image)
                    } else {
                        beginEdit(image)
                    }
                } catch {
                    guard editSessionID == sessionID, !Task.isCancelled else { return }
                    errorMessage = String(localized: "Couldn't import the image: \(error.localizedDescription)")
                }
            }
        }
    }

    var editSource: GeneratedImage? {
        didSet { editSessionID = UUID() }
    }
    var isEditing: Bool { editSource != nil }
    private var previousGenerationAlias: String?

    @ObservationIgnored private let artifactStore: ImageArtifactStore
    @ObservationIgnored private var deletedImageIDs: Set<UUID> = []
    @ObservationIgnored private(set) var galleryLoadTask: Task<Void, Never>?

    private let client = ImageClient()
    private let server: ServerManager
    @ObservationIgnored
    private var onProductValueDelivered: @MainActor (ProductValueKind) -> Void = { _ in }
    @ObservationIgnored
    private let catalogLoader: (URL) async -> [ModelEntry]
    @ObservationIgnored
    private var catalogRefreshGeneration: UInt = 0

    init(
        server: ServerManager,
        artifactStore: ImageArtifactStore = ImageArtifactStore(),
        catalogLoader: @escaping (URL) async -> [ModelEntry] = {
            await ModelCatalog.imageEntries(binary: $0)
        }
    ) {
        self.server = server
        self.catalogLoader = catalogLoader
        self.artifactStore = artifactStore
        galleryLoadTask = Task { [weak self, artifactStore] in
            do {
                let loaded = try await artifactStore.load()
                guard let self else { return }
                let existing = Set(self.results.map(\.id))
                self.results = Array((self.results + loaded.filter {
                    !existing.contains($0.id) && !self.deletedImageIDs.contains($0.id)
                }).sorted { $0.createdAt > $1.createdAt }.prefix(Self.maxResults))
            } catch {
                self?.errorMessage = String(localized: "Couldn't load the image gallery: \(error.localizedDescription)")
            }
        }
    }

    private func storageCompletion() -> @Sendable (String?) -> Void {
        { [weak self] message in
            guard let message else { return }
            Task { @MainActor [weak self] in
                self?.errorMessage = String(localized: "Couldn't update the saved image gallery: \(message)")
            }
        }
    }

    func observeProductValue(
        _ observer: @escaping @MainActor (ProductValueKind) -> Void
    ) {
        onProductValueDelivered = observer
    }

    var canSubmit: Bool {
        !isGenerating
            && pendingReferenceImports == 0
            && (!isEditing || additionalReferences.count + 1 <= maxReferenceImages)
            && !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !selectedAlias.isEmpty
            && selectableModels.contains { $0.alias == selectedAlias }
    }

    func use(starter: String) {
        prompt = starter
    }

    func select(_ image: GeneratedImage) {
        activeID = image.id
        if isEditing {
            editSource = image
            prompt = ""
        } else {
            prompt = image.prompt
        }
    }

    /// Remove an image from the durable gallery. Saved copies are
    /// independent files and are deliberately untouched.
    func delete(_ image: GeneratedImage) {
        let wasActive = activeImage?.id == image.id
        let wasEditSource = editSource?.id == image.id
        let removedIndex = results.firstIndex { $0.id == image.id }

        guard removedIndex != nil || wasEditSource else { return }
        if let removedIndex {
            results.remove(at: removedIndex)
            deletedImageIDs.insert(image.id)
            artifactStore.delete(image.id, completion: storageCompletion())
        }
        if wasEditSource {
            cancelEdit()
        }
        guard wasActive else { return }

        let replacement: GeneratedImage?
        if let removedIndex, results.indices.contains(removedIndex) {
            // Prefer the next older image, which now occupies the same slot.
            replacement = results[removedIndex]
        } else if removedIndex != nil {
            replacement = results.last
        } else {
            // Imported edit sources are not gallery entries.
            replacement = results.first
        }
        activeID = replacement?.id
    }

    /// Load the image-gen alias catalog (safe to call repeatedly).
    func refreshCatalog() async {
        catalogRefreshGeneration &+= 1
        let refreshGeneration = catalogRefreshGeneration
        guard let binary = server.binaryPath else { return }
        let loaded = await catalogLoader(binary)
        guard !Task.isCancelled,
              refreshGeneration == catalogRefreshGeneration else { return }
        imageModels = loaded
        catalogLoaded = true
        resolveAlias()
    }

    /// Keep ``selectedAlias`` valid: default to a cached model (so the first
    /// run doesn't force a pull), else the first image model. Only overrides
    /// when the current selection is empty or no longer in the catalog, so a
    /// user's explicit pick survives a refresh.
    private func resolveAlias() {
        let candidates = selectableModels
        let stillValid = candidates.contains { $0.alias == selectedAlias }
        guard selectedAlias.isEmpty || !stillValid else { return }
        selectedAlias = (candidates.first { $0.cached } ?? candidates.first)?.alias ?? ""
    }

    // MARK: - Generate

    func submit() async {
        // Claim the run synchronously (on the MainActor, before any await) so
        // two rapid submits can't both slip past the gate and launch concurrent
        // renders. ``withRequest`` clears it when the run ends.
        guard canSubmit, let target = makeRequestTarget() else { return }
        isGenerating = true
        inFlightAlias = target.alias
        await galleryLoadTask?.value
        if let source = editSource {
            await runEdit(source: source, target: target)
        } else {
            // Snapshot at submission: the composer stays enabled through the
            // (possibly minutes-long) warm-up await, so a later aspect or
            // resolution change must not retarget the in-flight request.
            await runGenerate(prompt: prompt, size: outputSize, target: target) { self.prompt = "" }
        }
    }

    /// What "Make another" would run: the image's own prompt, model and size,
    /// whatever the composer now says. Nil for an edit (its source picture is
    /// not kept) and for a model that is gone from this Mac, because one tap
    /// must not start a download.
    func anotherRequest(for image: GeneratedImage) -> (prompt: String, size: String, target: RequestTarget)? {
        guard !isEditing, !image.isEdit, results.contains(where: { $0.id == image.id }),
              !image.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              let model = generationModels.first(where: { $0.alias == image.modelAlias }), model.cached
        else { return nil }
        return (image.prompt, image.size, Self.requestTarget(for: model))
    }

    /// Run the same prompt again for a different picture. The server draws a
    /// new seed each time; the composer's draft is left alone.
    func makeAnother(of image: GeneratedImage) async {
        guard !isGenerating, let request = anotherRequest(for: image) else { return }
        isGenerating = true
        inFlightAlias = request.target.alias
        await galleryLoadTask?.value
        await runGenerate(prompt: request.prompt, size: request.size, target: request.target)
    }

    /// The in-flight cancel POST, tracked so the next render can wait for it to
    /// land — otherwise a delayed cancel could arrive after this generation
    /// ended and stop the *following* one.
    private var cancelTask: Task<Void, Never>?

    func cancel() {
        guard isGenerating, !cancelling else { return }
        cancelling = true
        let port = server.activePort
        let bearer = server.activeBearer
        guard let model = inFlightAlias else { return }
        cancelTask = Task { await client.cancel(model: model, port: port, bearer: bearer) }
    }

    private func runGenerate(
        prompt: String, size: String, target: RequestTarget, onCompleted: @escaping () -> Void = {}
    ) async {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        await withRequest {
            guard await self.server.ensureServing(
                alias: target.alias,
                hfPath: target.hfPath,
                estimatedMemoryGB: target.estimatedMemoryGB,
                imageMode: .generation,
                imageMinimumMemoryGB: target.minimumMemoryGB,
                residencyEligible: false
            ) else {
                throw ImageClientError.notReady
            }
            guard !self.cancelling else { throw CancellationError() }
            let port = self.server.activePort
            let bearer = self.server.activeBearer
            let poll = self.startPolling(model: target.alias, port: port, bearer: bearer)
            defer { poll.cancel() }
            let images = try await self.client.generate(
                prompt: trimmed, model: target.alias, size: size,
                count: 1, seed: nil, port: port, bearer: bearer
            )
            if !self.cancelling, !Task.isCancelled,
               let first = images.first, !first.pngData.isEmpty {
                self.artifactStore.insert(images, completion: self.storageCompletion())
                self.results.insert(contentsOf: images, at: 0)
                if self.results.count > Self.maxResults {
                    self.results.removeLast(self.results.count - Self.maxResults)
                }
                self.activeID = first.id
                self.onProductValueDelivered(.generatedImage)
            }
            onCompleted()
            // Empty (cancelled before the first image) leaves the gallery as-is.
        }
    }

    private func runEdit(source: GeneratedImage, target: RequestTarget) async {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let references = additionalReferences.map(\.pngData)
        guard !trimmed.isEmpty else { return }
        await withRequest {
            guard await self.server.ensureServing(
                alias: target.alias,
                hfPath: target.hfPath,
                estimatedMemoryGB: target.estimatedMemoryGB,
                imageMode: .editing,
                imageMinimumMemoryGB: target.minimumMemoryGB,
                residencyEligible: false
            ) else {
                throw ImageClientError.notReady
            }
            guard !self.cancelling else { throw CancellationError() }
            let port = self.server.activePort
            let bearer = self.server.activeBearer
            let poll = self.startPolling(model: target.alias, port: port, bearer: bearer)
            defer { poll.cancel() }
            let images = try await self.client.edit(
                imagePNG: source.pngData, additionalImages: references, prompt: trimmed, model: target.alias,
                count: 1, seed: nil, port: port, bearer: bearer
            )
            if !self.cancelling, !Task.isCancelled,
               let first = images.first, !first.pngData.isEmpty {
                self.artifactStore.insert(images, completion: self.storageCompletion())
                self.results.insert(contentsOf: images, at: 0)
                if self.results.count > Self.maxResults {
                    self.results.removeLast(self.results.count - Self.maxResults)
                }
                self.activeID = first.id
                // Continue from the newest result so iterative edits never
                // accidentally reapply to the original source.
                self.editSource = first
                self.clearReferences()
                self.onProductValueDelivered(.editedImage)
            }
            self.prompt = ""
        }
    }

    /// Poll the server's live denoise progress ~3×/second and mirror it into
    /// ``progress`` / ``phase`` so the stage shows a true step bar and ETA.
    private func startPolling(model: String, port: Int, bearer: String?) -> Task<Void, Never> {
        Task { [weak self] in
            while !Task.isCancelled {
                if let snap = await self?.client.fetchProgress(
                    model: model,
                    port: port,
                    bearer: bearer
                ) {
                    guard let self else { return }
                    self.progress = snap
                    self.phase = Self.nextPhase(from: self.phase, progress: snap)
                    if snap.running {
                        self.denoiseETA.observe(
                            step: snap.step,
                            total: snap.total,
                            elapsed: Double(snap.elapsedMs) / 1_000
                        )
                        self.denoiseETASeconds = self.denoiseETA.secondsRemaining
                    }
                }
                try? await Task.sleep(for: .milliseconds(300))
            }
        }
    }

    func beginEdit(_ image: GeneratedImage) {
        if !isEditing { previousGenerationAlias = selectedAlias }
        clearReferences()
        editSource = image
        activeID = image.id
        prompt = ""
        errorMessage = nil
        if !editModels.contains(where: { $0.alias == selectedAlias }) {
            selectedAlias = (editModels.first { $0.cached } ?? editModels.first)?.alias ?? ""
        }
    }

    func cancelEdit() {
        editSource = nil
        clearReferences()
        prompt = ""
        if let previousGenerationAlias,
           generationModels.contains(where: { $0.alias == previousGenerationAlias }) {
            selectedAlias = previousGenerationAlias
        } else {
            selectedAlias = (
                generationModels.first { $0.cached } ?? generationModels.first
            )?.alias ?? ""
        }
        previousGenerationAlias = nil
    }

    /// Shared request wrapper: flips run state, resets progress, and funnels
    /// every failure into ``errorMessage``.
    private func withRequest(_ body: @escaping () async throws -> Void) async {
        // Wait for any prior cancel POST to land before starting, so a delayed
        // cancel can never stop this fresh render.
        await cancelTask?.value
        cancelTask = nil
        isGenerating = true
        cancelling = false
        phase = .preparing
        progress = nil
        genStartedAt = Date()
        denoiseETA.reset()
        denoiseETASeconds = nil
        errorMessage = nil
        defer {
            isGenerating = false
            cancelling = false
            inFlightAlias = nil
            progress = nil
            genStartedAt = nil
            denoiseETA.reset()
            denoiseETASeconds = nil
        }
        do {
            try await body()
        } catch is CancellationError {
            // Cancel during residency loading has no image engine to signal yet;
            // once loading returns, stop locally before sending the render.
        } catch let error as ImageClientError {
            errorMessage = error.errorDescription
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func makeRequestTarget() -> RequestTarget? {
        guard let selected = selectableModels.first(where: { $0.alias == selectedAlias })
        else { return nil }
        return Self.requestTarget(for: selected)
    }

    private static func requestTarget(for selected: ModelEntry) -> RequestTarget {
        RequestTarget(
            alias: selected.alias,
            hfPath: selected.hfRepo,
            estimatedMemoryGB: ModelSizing.imageResidentEstimateGB(
                alias: selected.alias,
                sizeText: selected.sizeOnDisk,
                sizeBytes: selected.sizeBytes,
                minimumMemoryGB: selected.minimumMemoryGB
            ),
            minimumMemoryGB: selected.minimumMemoryGB
        )
    }

    struct RequestTarget: Sendable {
        let alias: String
        let hfPath: String?
        let estimatedMemoryGB: Double
        let minimumMemoryGB: Double?
    }
}
