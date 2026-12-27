import Foundation
import Testing
import Darwin
@testable import Rapid

/// Contract for ``PortAllocator`` — the v0.5.6 fix for "rapid-mlx
/// crashed mid-chat because vite/jupyter holds :8000."
///
/// The allocator is intentionally side-effecting (it shells out to
/// ``lsof`` via ``PortSweep`` and binds real sockets), so these tests
/// run against real ephemeral sockets on the test host rather than
/// against a mock. The kernel assigns the test ports to avoid conflicts
/// with services already running on the host.
@Suite("PortAllocator — v0.5.6 fallback contract", .serialized)
final class PortAllocatorTests {

    nonisolated(unsafe) private var createdSuiteNames: [String] = []
    deinit { TestDefaultsScope.cleanup(suiteNames: createdSuiteNames) }

    private func scratchDefaults() -> UserDefaults {
        let suite = TestDefaultsScope.mintSuiteName(prefix: "rapid-port-allocator-test-")
        createdSuiteNames.append(suite)
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return defaults
    }

    private func pin(host: String = "127.0.0.1", reuseAddress: Bool = true) throws -> (port: Int, release: () -> Void) {
        var hints = addrinfo()
        hints.ai_flags = AI_NUMERICHOST | AI_NUMERICSERV
        hints.ai_socktype = SOCK_STREAM
        var result: UnsafeMutablePointer<addrinfo>?
        try #require(getaddrinfo(host, "0", &hints, &result) == 0)
        let info = try #require(result)
        defer { freeaddrinfo(info) }
        let address = info.pointee
        let sock = socket(address.ai_family, SOCK_STREAM, IPPROTO_TCP)
        try #require(sock >= 0)
        do {
            var reuse: Int32 = reuseAddress ? 1 : 0
            let optionSize = socklen_t(MemoryLayout<Int32>.size)
            try #require(setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuse, optionSize) == 0)
            if address.ai_family == AF_INET6 {
                var only: Int32 = 0
                try #require(setsockopt(sock, IPPROTO_IPV6, IPV6_V6ONLY, &only, optionSize) == 0)
            }
            try #require(Darwin.bind(sock, address.ai_addr, address.ai_addrlen) == 0)
            try #require(Darwin.listen(sock, 1) == 0)
            var length = address.ai_addrlen
            try #require(getsockname(sock, address.ai_addr, &length) == 0)
            let port = address.ai_family == AF_INET6
                ? address.ai_addr.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee.sin6_port }
                : address.ai_addr.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee.sin_port }
            return (Int(UInt16(bigEndian: port)), { close(sock) })
        } catch {
            close(sock)
            throw error
        }
    }

    @Test("Empty candidate list returns nil")
    func emptyCandidatesReturnsNil() {
        #expect(PortAllocator.allocate(candidates: [], host: "127.0.0.1") == nil)
    }

    @Test("A free port is bindable and selected")
    func freePortIsSelected() throws {
        let (port, release) = try pin()
        release()
        #expect(PortAllocator.canBind(port: port, host: "127.0.0.1"))
        #expect(PortAllocator.allocate(candidates: [port], host: "127.0.0.1") == port)
    }

    @Test("Foreign-held port is skipped, next port wins", arguments: ["127.0.0.1", "0.0.0.0"])
    func foreignHeldSkips(listenerHost: String) throws {
        let (heldPort, releaseHeld) = try pin(host: listenerHost)
        defer { releaseHeld() }
        let (freePort, releaseFree) = try pin()
        releaseFree()
        let result = PortAllocator.allocate(
            candidates: [heldPort, freePort],
            host: "127.0.0.1"
        )
        #expect(result == freePort)
    }

    @Test("All candidates busy returns nil")
    func allBusyReturnsNil() throws {
        let (first, releaseFirst) = try pin()
        defer { releaseFirst() }
        let (second, releaseSecond) = try pin()
        defer { releaseSecond() }
        let result = PortAllocator.allocate(
            candidates: [first, second],
            host: "127.0.0.1"
        )
        #expect(result == nil)
    }

    @Test("IPv4 and dual-stack listeners block loopback", arguments: ["127.0.0.1", "0.0.0.0", "::"], [false, true])
    func canBindRejectsListener(listenerHost: String, reuseAddress: Bool) throws {
        let (port, release) = try pin(host: listenerHost, reuseAddress: reuseAddress)
        defer { release() }
        #expect(!PortAllocator.canBind(port: port, host: "127.0.0.1"))
    }

    @Test("Default candidate window is 7659..7668 plus 8000..8009 legacy fallback")
    func defaultWindow() {
        // Primary window is the RMLX phone-keypad range; 8000…8009 remains a
        // recovery window. Upgrade compatibility is tested separately below.
        let ports = PortAllocator.resolveCandidatePorts(
            environment: [:],
            defaults: scratchDefaults()
        )
        #expect(ports == Array(7659...7668) + Array(8000...8009))
        #expect(ports.count == 20)
    }

    // MARK: - #455 RAPID_DESKTOP_PORT override (test-harness isolation)

    @Test("RAPID_DESKTOP_PORT pins the candidate window to a single port")
    func envOverridePinsSinglePort() {
        let ports = PortAllocator.resolveCandidatePorts(
            environment: ["RAPID_DESKTOP_PORT": "8505"],
            defaults: scratchDefaults()
        )
        #expect(ports == [8505])
    }

    @Test("RAPID_DESKTOP_PORT surrounding whitespace is tolerated")
    func envOverrideTrimsWhitespace() {
        #expect(
            PortAllocator.resolveCandidatePorts(
                environment: ["RAPID_DESKTOP_PORT": "  9123 "],
                defaults: scratchDefaults()
            ) == [9123]
        )
    }

    @Test("Unset / invalid / out-of-range RAPID_DESKTOP_PORT falls back to the default window")
    func envOverrideFallsBackWhenInvalid() {
        let fallbacks: [[String: String]] = [
            [:],                                        // unset
            ["RAPID_DESKTOP_PORT": ""],                 // empty
            ["RAPID_DESKTOP_PORT": "not-a-number"],     // non-numeric
            ["RAPID_DESKTOP_PORT": "0"],                // below range
            ["RAPID_DESKTOP_PORT": "70000"],            // above 65535
            ["RAPID_DESKTOP_PORT": "-1"],               // negative
        ]
        for env in fallbacks {
            #expect(
                PortAllocator.resolveCandidatePorts(
                    environment: env,
                    defaults: scratchDefaults()
                ) == Array(7659...7668) + Array(8000...8009),
                "invalid override \(env) must fall back to the default window"
            )
        }
    }

    @Test("Existing installs without an override keep the historical port once")
    func existingInstallMigratesTo8000() {
        let defaults = scratchDefaults()

        #expect(PortAllocator.migrateLegacyDefaultIfNeeded(hadPreviousLaunch: true, defaults: defaults))
        #expect(PortAllocator.storedPort(defaults: defaults) == 8_000)
        #expect(defaults.bool(forKey: PortAllocator.legacyDefaultMigrationKey))
        #expect(!PortAllocator.migrateLegacyDefaultIfNeeded(hadPreviousLaunch: true, defaults: defaults))
    }

    @Test("Fresh installs use 7659 and clearing an override does not remigrate")
    func freshInstallAndClearedOverrideUseNewDefault() {
        let defaults = scratchDefaults()

        #expect(!PortAllocator.migrateLegacyDefaultIfNeeded(hadPreviousLaunch: false, defaults: defaults))
        #expect(PortAllocator.storedPort(defaults: defaults) == nil)
        defaults.set(9_123, forKey: PortAllocator.storedPortKey)
        defaults.removeObject(forKey: PortAllocator.storedPortKey)

        #expect(!PortAllocator.migrateLegacyDefaultIfNeeded(hadPreviousLaunch: true, defaults: defaults))
        #expect(
            PortAllocator.resolveCandidatePorts(environment: [:], defaults: defaults)
                == Array(7659...7668) + Array(8000...8009)
        )
    }

    @Test("An existing explicit port is never overwritten")
    func explicitPortSurvivesMigration() {
        let defaults = scratchDefaults()
        defaults.set(9_001, forKey: PortAllocator.storedPortKey)

        #expect(!PortAllocator.migrateLegacyDefaultIfNeeded(hadPreviousLaunch: true, defaults: defaults))
        #expect(PortAllocator.storedPort(defaults: defaults) == 9_001)
    }

    @Test("Invalid port and host inputs return false instead of trapping")
    func invalidProbeInputsReturnFalse() {
        #expect(!PortAllocator.canBind(port: -1, host: "127.0.0.1"))
        #expect(!PortAllocator.canBind(port: 70_000, host: "127.0.0.1"))
        #expect(!PortAllocator.canBind(port: 60_040, host: "not a host"))
    }
}

@Suite("PortSweep — port arg refactor (v0.5.6 prerequisite)")
struct PortSweepPortArgTests {

    @Test("Zero-arg sweep targets the default port")
    func zeroArgUsesDefault() {
        // The zero-arg form is just a one-line shim — the contract
        // we care about is that it routes to ``defaultPort``.
        // Behaviour-test by running it and asserting no crash; the
        // bigger ``isRapidOwnedCommand`` ownership semantics are
        // covered by ``PortSweepTests`` and unaffected here.
        _ = PortSweep.sweep()  // must not throw / crash
        #expect(PortSweep.defaultPort == 7659)
    }

    @Test("Back-compat shim: PortSweep.port == defaultPort")
    func backCompatShim() {
        // ``PortSweep.port`` is kept as a computed property so older
        // call sites that read ``PortSweep.port`` keep working
        // during the v0.5.6 migration window. The shim must point
        // at the same source of truth as ``defaultPort``.
        #expect(PortSweep.port == PortSweep.defaultPort)
    }
}
