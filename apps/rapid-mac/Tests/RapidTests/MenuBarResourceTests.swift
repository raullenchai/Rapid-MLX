import AppKit
import Foundation
import Testing
@testable import Rapid

@MainActor
struct MenuBarResourceTests {
    private func resident(_ id: String, state: String = "resident", pinned: Bool = false,
                          primary: Bool = false, active: Int = 0, measured: UInt64? = nil) -> ResidentModelStatus {
        ResidentModelStatus(id: id, modelPath: "org/\(id)", aliases: [id], modality: "text",
                            state: state, pinned: pinned, primary: primary, activeRequests: active,
                            estimatedBytes: 2_000_000_000, measuredBytes: measured, idleSeconds: 0)
    }

    private func snapshot(_ models: [ResidentModelStatus], used: UInt64 = 4_000_000_000,
                          activity: ServerActivity? = nil,
                          audio: [ResidentAudioLaneStatus] = []) -> ModelResidencySnapshot {
        ModelResidencySnapshot(memoryLimitBytes: 12_000_000_000, memoryUsedBytes: used,
                               memoryAvailableBytes: nil, idleTTLSeconds: 0, loadsTotal: 0,
                               evictionsTotal: 0, models: models, audioLanes: audio, activity: activity)
    }

    @Test func idleAndUnavailableAreDifferent() {
        let unavailable = MenuBarResourceModel(residency: nil, totalBytes: nil, status: nil)
        #expect(unavailable.memoryLabel == "— of —")
        #expect(unavailable.activityLabel == "—")
        #expect(unavailable.rows.isEmpty)
        #expect(unavailable.safety == nil)
        let idle = MenuBarResourceModel(residency: .empty, totalBytes: 16_000_000_000, status: nil)
        #expect(idle.memoryLabel == "0.0 GB of 16.0 GB")
        #expect(idle.activityLabel == "Idle")
        #expect(!idle.canUnloadAll)
    }

    @Test func oneAndTwoModelsUseEndpointBytesAndPhysicalRAM() {
        for models in [[resident("first")], [resident("first"), resident("second", measured: 3_000_000_000)]] {
            let model = MenuBarResourceModel(residency: snapshot(models), totalBytes: 16_000_000_000, status: nil)
            #expect(model.rows.map(\.id) == models.map(\.id))
            #expect(model.rows.first?.memoryLabel == "2.0 GB")
            #expect(model.memoryLabel == "4.0 GB of 16.0 GB")
            #expect(model.fraction == 0.25)
            #expect(model.canUnloadAll)
            if models.count == 2 { #expect(model.rows.last?.memoryLabel == "3.0 GB") }
        }
    }

    @Test func allCardByteLabelsUseDecimalGigabytes() {
        for used: UInt64 in [0, 2_500_000_000, 3_500_000_000] {
            for count in [0, 1, 2] {
                let models = (0..<count).map { resident("model-\($0)", measured: used) }
                let model = MenuBarResourceModel(residency: snapshot(models, used: used),
                                                 totalBytes: 17_179_869_184, status: nil)
                let amount = MenuBarResourceModel.gigabytes(used)
                #expect(model.memoryLabel == "\(amount) of 17.2 GB")
                // A zero measurement falls back to the endpoint's estimate.
                let rowAmount = MenuBarResourceModel.gigabytes(used == 0 ? 2_000_000_000 : used)
                #expect(model.rows.allSatisfy { $0.memoryLabel == rowAmount })
                let action = count == 1 ? "Unload model" : "Unload all models"
                #expect(model.unloadAllLabel == "\(action) and free \(amount)")
                if used == 3_500_000_000 {
                    #expect(model.unloadAllLabel.hasSuffix("3.5 GB"))
                }
            }
        }
    }

    @Test func onlyMemoryHoldingModelsAppearAndUnloadRespectsServerGuards() {
        let models = [resident("idle"), resident("busy", active: 1), resident("pinned", pinned: true),
                      resident("primary", primary: true), resident("loading", state: "loading"),
                      resident("standby", state: "unloaded"), resident("evicting", state: "evicting")]
        let model = MenuBarResourceModel(residency: snapshot(models), totalBytes: nil, status: nil)
        #expect(model.rows.map(\.id) == ["idle", "busy", "pinned", "primary", "loading"])
        #expect(model.rows.map(\.canUnload) == [true, false, false, false, false])
        #expect(!model.canUnloadAll)
        #expect(model.rows[4].memoryLabel == "Reloading…")
        #expect(model.fraction == nil)
    }

    @Test func thresholdsAreExactlyTheMemoryPreflightThresholds() {
        for used: UInt64 in [94, 95, 100, 101] {
            let model = MenuBarResourceModel(residency: snapshot([], used: used), totalBytes: 100, status: nil)
            #expect(model.safety == ModelSizing.memorySafety(footprintGB: 0, usedBytes: used, totalBytes: 100))
        }
        #expect(MenuBarResourceModel(residency: snapshot([], used: 101), totalBytes: 100, status: nil).fraction == 1)
        #expect(MenuBarResourceModel(residency: .empty, totalBytes: 0, status: nil).safety == nil)
    }

    @Test func generationRateComesFromStatusAndDisappearsWhenIdle() throws {
        let status = try MetalMemoryClient.decodeStatus(Data(#"{"num_running":1,"generation_tps":42.5}"#.utf8))
        #expect(status?.generationTPS == 42.5)
        let active = MenuBarResourceModel(residency: snapshot([], activity: ServerActivity(inFlight: 1, idleSeconds: 0)),
                                          totalBytes: nil, status: status)
        #expect(active.isActive)
        #expect(active.activityLabel.contains("42.5 tok/s"))
        #expect(!active.canUnloadAll)
        let idle = MenuBarResourceModel(residency: .empty, totalBytes: nil,
                                       status: MetalMemorySnapshot(active: nil, cache: nil, peak: nil, numRunning: 0, generationTPS: 42.5))
        #expect(idle.activityLabel == "Idle")
        for rate in [Double.nan, .infinity, -1] {
            let model = MenuBarResourceModel(residency: snapshot([resident("busy", active: 1)]), totalBytes: nil,
                                            status: MetalMemorySnapshot(active: nil, cache: nil, peak: nil, generationTPS: rate))
            #expect(model.activityLabel == "Generating")
        }
    }

    @Test func audioAndExternalRequestsCountAsActivity() {
        let audio = ResidentAudioLaneStatus(lane: "tts", model: "voice", state: "resident", activeRequests: 1)
        let model = MenuBarResourceModel(residency: snapshot([], audio: [audio]), totalBytes: nil, status: nil)
        #expect(model.isActive)
        #expect(!model.canUnloadAll)
        #expect(model.audioRows.count == 1)
        #expect(model.audioRows.first?.memoryLabel == "—")
    }

    @Test func statusOnlyRateIsRetainedAndNegativeRateIsUnavailable() throws {
        let rateOnly = try MetalMemoryClient.decodeStatus(Data(#"{"generation_tps":42.5}"#.utf8))
        #expect(rateOnly != nil)
        #expect(rateOnly?.generationTPS == 42.5)
        let negative = try MetalMemoryClient.decodeStatus(Data(#"{"generation_tps":-1}"#.utf8))
        #expect(negative?.generationTPS == nil)
    }

    @Test func layoutIsUnknownEmptyOrLoaded() {
        #expect(MenuBarResourceModel(residency: nil, totalBytes: 1, status: nil).layout == .unknown)
        #expect(MenuBarResourceModel(residency: .empty, totalBytes: 1, status: nil).layout == .empty)
        // Models that are not holding memory do not earn the full card.
        #expect(MenuBarResourceModel(residency: snapshot([resident("standby", state: "unloaded")]), totalBytes: 1, status: nil).layout == .empty)
        #expect(MenuBarResourceModel(residency: snapshot([resident("a")]), totalBytes: 1, status: nil).layout == .loaded)
        let audio = ResidentAudioLaneStatus(lane: "tts", model: "voice", state: "resident", activeRequests: nil)
        #expect(MenuBarResourceModel(residency: snapshot([], audio: [audio]), totalBytes: 1, status: nil).layout == .loaded)
    }

    @Test func activeRequestsReplaceRamFigureInEmptyLayout() {
        let busy = MenuBarResourceModel(residency: snapshot([], activity: ServerActivity(inFlight: 1, idleSeconds: 0)),
                                        totalBytes: 19_330_000_000, status: nil)
        #expect(busy.layout == .empty)
        #expect(busy.emptyTrailingLabel == "Generating")
        let quiet = MenuBarResourceModel(residency: .empty, totalBytes: 19_330_000_000, status: nil)
        #expect(quiet.emptyTrailingLabel == "19.3 GB RAM")
    }

    @Test func onlyAReadyUnsampledServerIsUnknown() {
        let monitor = MenuBarResourceMonitor()
        for state: ServerState in [.idle, .stopped, .missing, .starting(alias: "x"), .crashed(alias: "x", message: "m")] {
            let server = ServerManager(testingState: state, activePort: 7661, activeBearer: "b")
            #expect(monitor.model(for: server).layout == .empty)
        }
        let ready = ServerManager(testingState: .ready(alias: "x"), activePort: 7661, activeBearer: "b")
        #expect(monitor.model(for: ready).layout == .unknown)
    }

    @Test func cardFiguresUseOneDecimal() {
        #expect(MenuBarResourceModel.gigabytes(19_330_000_000) == "19.3 GB")
        #expect(MenuBarResourceModel.gigabytes(nil) == "—")
        #expect(MenuBarResourceModel(residency: .empty, totalBytes: 19_330_000_000, status: nil).ramLabel == "19.3 GB RAM")
    }

    /// The hosting view is sized from its content, and each layout gets its own height.
    @Test func hostedCardHeightFollowsLayout() {
        let server = ServerManager(testingState: .ready(alias: "chat"), activePort: 7661, activeBearer: "b")
        func height(_ residency: ModelResidencySnapshot?) -> CGFloat {
            let monitor = MenuBarResourceMonitor()
            monitor.seed(residency: residency, totalBytes: 19_330_000_000, server: server)
            return MenuBarController.hostResourceCard(server: server, monitor: monitor).frame.height
        }
        let unknown = height(nil), empty = height(.empty)
        let one = height(snapshot([resident("a")]))
        let three = height(snapshot([resident("a"), resident("b"), resident("c")]))
        let seven = height(snapshot((0..<7).map { resident("m\($0)") }))
        let nine = height(snapshot((0..<9).map { resident("m\($0)") }))
        #expect(empty < 30 && unknown < 30)
        #expect(one > empty && three > one && seven > three)
        #expect(nine == seven)  // scrolls beyond five rows
    }

    @Test func hostedCardResizesWhenContentArrives() async throws {
        let server = ServerManager(testingState: .ready(alias: "chat"), activePort: 7661, activeBearer: "b")
        let monitor = MenuBarResourceMonitor()
        let host = MenuBarController.hostResourceCard(server: server, monitor: monitor)
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 320, height: 400),
                              styleMask: .borderless, backing: .buffered, defer: false)
        window.contentView?.addSubview(host)
        host.layoutSubtreeIfNeeded()
        let compact = host.frame.height
        monitor.seed(residency: snapshot([resident("a"), resident("b")]), totalBytes: 19_330_000_000, server: server)
        for _ in 0..<60 where host.frame.height == compact {
            host.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(50))
        }
        #expect(host.frame.height > compact + 60)
    }
}
