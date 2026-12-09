import SwiftUI

/// Endpoint-authored memory accounting; the physical RAM denominator is not
/// the engine's admission budget. No allocator/cache counters are added here.
@MainActor
struct MenuBarResourceModel {
    struct Row: Identifiable {
        let id: String
        let name: String
        let memoryLabel: String
        let canUnload: Bool
        let kept: Bool
    }

    let residency: ModelResidencySnapshot?
    let totalBytes: UInt64?
    let status: MetalMemorySnapshot?

    var rows: [Row] {
        (residency?.models ?? []).filter(\.isHoldingMemory).map { model in
            Row(id: model.id, name: ModelDisplayName.name(for: model.displayName()),
                memoryLabel: model.state == "loading" ? String(localized: "Reloading…") : Self.gigabytes(model.displayBytes),
                canUnload: model.state == "resident" && !model.pinned && !model.primary && model.activeRequests == 0,
                kept: model.pinned || model.primary)
        }
    }

    var audioRows: [Row] {
        (residency?.audioLanes ?? []).filter { $0.state == "resident" }.map { lane in
            Row(id: lane.lane, name: SidebarView.audioLaneDisplayName(model: lane.model, lane: lane.lane, catalog: []),
                memoryLabel: "—", canUnload: false, kept: true)
        }
    }

    /// Which of the three card layouts applies. Nothing in memory and not yet
    /// sampled are both a single compact row; only resident models earn the
    /// full card (meter, rows, unload button).
    enum Layout: Equatable { case unknown, empty, loaded }

    var layout: Layout {
        guard residency != nil else { return .unknown }
        return rows.isEmpty && audioRows.isEmpty ? .empty : .loaded
    }

    /// One decimal for this card ("19.3 GB"); `MemoryOverviewFormat` keeps its
    /// two-decimal output for the rest of the app.
    static func gigabytes(_ bytes: UInt64?) -> String {
        guard let gb = MemoryOverviewFormat.gigabytes(bytes) else { return "—" }
        return String(format: "%.1f GB", locale: Locale(identifier: "en_US_POSIX"), gb)
    }

    /// Trailing text of the compact "nothing in memory" row: requests still
    /// running must not be hidden, so activity replaces the RAM figure.
    var emptyTrailingLabel: String { isActive ? activityLabel : ramLabel }

    var ramLabel: String { String(localized: "\(Self.gigabytes(totalBytes)) RAM") }

    var memoryLabel: String {
        String(localized: "\(Self.gigabytes(residency?.memoryUsedBytes)) of \(Self.gigabytes(totalBytes))")
    }

    var unloadAllLabel: String {
        let freed = Self.gigabytes(residency?.memoryUsedBytes ?? 0)
        return rows.count + audioRows.count == 1
            ? String(localized: "Unload model and free \(freed)")
            : String(localized: "Unload all models and free \(freed)")
    }

    var fraction: Double? {
        guard let residency, let totalBytes, totalBytes > 0 else { return nil }
        return min(1, Double(residency.memoryUsedBytes) / Double(totalBytes))
    }

    var safety: ModelSizing.MemorySafety? {
        guard let residency, let totalBytes, totalBytes > 0 else { return nil }
        return ModelSizing.memorySafety(footprintGB: 0, usedBytes: residency.memoryUsedBytes, totalBytes: totalBytes)
    }

    var isActive: Bool {
        residency?.hasActiveRequests == true || (status?.numRunning ?? 0) > 0 || (status?.numWaiting ?? 0) > 0
    }

    var activityLabel: String {
        guard isActive else {
            return residency == nil && status?.numRunning == nil ? "—" : String(localized: "Idle")
        }
        guard let rate = MemoryOverviewFormat.valid(status?.generationTPS), (status?.numRunning ?? 0) > 0 else {
            return String(localized: "Generating")
        }
        let speed = String(localized: "\(String(format: "%.1f", rate)) tok/s")
        return String(localized: "Generating") + " · " + speed
    }

    var canUnloadAll: Bool {
        guard let residency else { return false }
        return (!rows.isEmpty || !audioRows.isEmpty) && !isActive
            && !residency.models.contains(where: \.isTransitioning)
            && !residency.audioLanes.contains { $0.state == "resident" && $0.activeRequests == nil }
    }
}

/// Lives only for one open menu. Capture the runtime before suspension and
/// discard results if it changes, including a restart on the same port.
@MainActor @Observable
final class MenuBarResourceMonitor {
    private(set) var residency: ModelResidencySnapshot?
    private(set) var status: MetalMemorySnapshot?
    private(set) var totalBytes: UInt64?
    private(set) var sampledSession: MemoryOverviewSession?
    var notice: String?
    private(set) var unloading = false
    private let residencyClient: ServerResidencyClient
    private let statusClient: MetalMemoryClient

    init(residencyClient: ServerResidencyClient? = nil, statusClient: MetalMemoryClient = MetalMemoryClient()) {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 3
        config.timeoutIntervalForResource = 3
        self.residencyClient = residencyClient ?? ServerResidencyClient(session: URLSession(configuration: config))
        self.statusClient = statusClient
    }

    static func session(for server: ServerManager) -> MemoryOverviewSession {
        MemoryOverviewSession(sessionID: server.activeServerSessionID, port: server.activePort,
                              bearer: server.activeBearer, model: server.servingAlias)
    }

    /// First render of an opening menu: reuse the server's last-known snapshot
    /// when it lists something in memory, so the card opens at its final
    /// height instead of jumping once the first sample lands. The refresh loop
    /// replaces it within moments.
    func seed(from server: ServerManager) {
        totalBytes = ProcessInfo.processInfo.physicalMemory
        // ServerManager does not record which session its snapshot came from,
        // so only a ready server is trusted; the first refresh corrects it.
        guard case .ready = server.state, residency == nil else { return }
        let known = server.residency
        guard !known.models.isEmpty || !known.audioLanes.isEmpty else { return }
        residency = known
        sampledSession = Self.session(for: server)
    }

    /// Direct injection for previews and layout tests.
    func seed(residency: ModelResidencySnapshot?, totalBytes: UInt64?, server: ServerManager) {
        self.residency = residency
        self.totalBytes = totalBytes
        sampledSession = Self.session(for: server)
    }

    func model(for server: ServerManager) -> MenuBarResourceModel {
        // Only a ready server that has not been sampled yet is "unknown";
        // idle, stopped, starting, crashed and missing hold nothing in memory.
        guard case .ready = server.state else {
            return MenuBarResourceModel(residency: .empty, totalBytes: totalBytes, status: nil)
        }
        guard sampledSession == Self.session(for: server) else {
            return MenuBarResourceModel(residency: nil, totalBytes: totalBytes, status: nil)
        }
        return MenuBarResourceModel(residency: residency, totalBytes: totalBytes, status: status)
    }

    func refresh(server: ServerManager) async {
        let current = Self.session(for: server)
        if sampledSession != current {
            residency = nil
            status = nil
            notice = nil
        }
        totalBytes = ProcessInfo.processInfo.physicalMemory
        guard case .ready = server.state, let bearer = current.bearer else {
            residency = nil
            status = nil
            sampledSession = current
            return
        }
        async let nextResidency = residencyClient.fetch(port: current.port, bearer: bearer)
        async let nextStatus = statusClient.fetch(port: current.port, bearer: bearer)
        let values = await (nextResidency, nextStatus)
        guard !Task.isCancelled, current == Self.session(for: server), case .ready = server.state else { return }
        sampledSession = current
        residency = values.0
        status = values.1
    }

    func unload(id: String?, server: ServerManager) async {
        guard !unloading, !server.isOperating, server.residentLoadsInFlight.isEmpty else { return }
        unloading = true
        defer { unloading = false }
        notice = nil
        await refresh(server: server)
        guard !Task.isCancelled, !server.isOperating, server.residentLoadsInFlight.isEmpty else { return }
        let current = Self.session(for: server)
        let model = model(for: server)
        if let id {
            guard model.rows.contains(where: { $0.id == id && $0.canUnload }) else { return }
            let success = await residencyClient.unload(id: id, port: current.port, bearer: current.bearer)
            guard !Task.isCancelled, current == Self.session(for: server) else { return }
            if !success {
                notice = String(localized: "Rapid couldn't confirm that the models were idle. Wait a moment, then try again.")
            }
            await server.refreshResidency()
        } else {
            guard model.canUnloadAll else { return }
            notice = SidebarView.residentUnloadMessage(for: await server.unloadResidentModelsIfIdle())
        }
        await refresh(server: server)
    }
}

struct MenuBarResourceCard: View {
    static let width: CGFloat = 320
    /// Menu item titles sit this far from the menu's edge.
    private static let inset: CGFloat = 14
    private static let maxVisibleRows = 5

    let server: ServerManager
    let monitor: MenuBarResourceMonitor
    /// Reports the content height whenever it changes so the hosting view can
    /// be resized while the menu is open.
    var onHeightChange: ((CGFloat) -> Void)?

    private var color: Color {
        switch monitor.model(for: server).safety {
        case .safe: .green
        case .tight: .orange
        case .unsafe: .red
        case nil: .secondary
        }
    }

    var body: some View {
        let model = monitor.model(for: server)
        VStack(alignment: .leading, spacing: 8) {
            switch model.layout {
            case .loaded: loaded(model)
            case .empty: compact(String(localized: "No models in memory"), trailing: model.emptyTrailingLabel,
                                      rowID: model.isActive ? "MenuBar.Resources.Activity" : "MenuBar.Resources.Memory")
            case .unknown: compact(String(localized: "Checking…"), trailing: nil)
            }
            if let notice = monitor.notice {
                Text(notice).font(.caption).foregroundStyle(.secondary)
                    .accessibilityIdentifier("MenuBar.Resources.Notice")
            }
        }
        .padding(.horizontal, Self.inset)
        .padding(.vertical, model.layout == .loaded ? 8 : 3)
        .frame(width: Self.width, alignment: .topLeading)
        .fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { onHeightChange?($0) }
    }

    /// One accessibility element carrying both texts, so the row reads the
    /// same whether or not the system flattens the container.
    private func compact(_ title: String, trailing: String?, rowID: String = "MenuBar.Resources.Memory") -> some View {
        HStack {
            Text(title)
            Spacer(minLength: 8)
            if let trailing { Text(trailing).monospacedDigit() }
        }
        .font(.system(size: 13))
        .foregroundStyle(.secondary)
        .frame(minHeight: 16)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier(rowID)
    }

    @ViewBuilder
    private func loaded(_ model: MenuBarResourceModel) -> some View {
        HStack {
            Text("In memory").font(.system(size: 13, weight: .semibold))
            Spacer()
            Text(model.activityLabel).font(.caption).foregroundStyle(model.isActive ? .primary : .secondary)
                .accessibilityIdentifier("MenuBar.Resources.Activity")
        }
        Text(model.memoryLabel)
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("MenuBar.Resources.Memory")
        ProgressView(value: model.fraction ?? 0).tint(color)
            .accessibilityLabel(String(localized: "Memory used"))
            .accessibilityValue(model.memoryLabel)
            .accessibilityIdentifier("MenuBar.Resources.Meter")
        if model.rows.count + model.audioRows.count > Self.maxVisibleRows {
            ScrollView { rowList(model) }.frame(height: CGFloat(Self.maxVisibleRows) * 24 - 6)
        } else {
            rowList(model)
        }
        Button(model.unloadAllLabel) {
            Task { await monitor.unload(id: nil, server: server) }
        }
        .disabled(!model.canUnloadAll || monitor.unloading || server.isOperating || !server.residentLoadsInFlight.isEmpty)
        .accessibilityIdentifier("MenuBar.Resources.UnloadAll")
    }

    private func rowList(_ model: MenuBarResourceModel) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(model.rows) { row in
                HStack {
                    Text(row.name).lineLimit(1).truncationMode(.middle)
                    Spacer(minLength: 4)
                    Text(row.memoryLabel).monospacedDigit().foregroundStyle(.secondary)
                    Button {
                        Task { await monitor.unload(id: row.id, server: server) }
                    } label: {
                        Image(systemName: "eject")
                    }
                    .buttonStyle(.borderless)
                    .disabled(!row.canUnload || monitor.unloading || server.isOperating || !server.residentLoadsInFlight.isEmpty)
                    .help(row.kept ? String(localized: "Kept in memory") : String(localized: "Unload"))
                    .accessibilityLabel(String(localized: "Unload") + " " + row.name)
                    .accessibilityIdentifier("MenuBar.Resources.Unload.\(row.id)")
                }
                .frame(minHeight: 18)
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("MenuBar.Resources.Model.\(row.id)")
            }
            ForEach(model.audioRows) { row in
                HStack {
                    Text(row.name).lineLimit(1)
                    Spacer()
                    Text(row.memoryLabel).foregroundStyle(.secondary)
                }
                .frame(minHeight: 18)
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("MenuBar.Resources.Audio.\(row.id)")
            }
        }
        .font(.caption)
    }
}
