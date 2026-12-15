import AppKit
import Testing
@testable import Rapid

@Suite("Connect tool icons")
struct ConnectToolIconTests {
    @Test("Only agents with their own desktop application have bundle candidates")
    func bundleIdentifiers() {
        let mappings = [
            "claude-code": "com.anthropic.claudefordesktop",
            "codex": "com.openai.codex",
            "cursor": "com.todesktop.230313mzl4w4u92",
            "goose": "com.block.goose",
            "opencode": "ai.opencode.desktop"
        ]
        for (id, bundleID) in mappings {
            #expect(ConnectToolIdentity.bundleIdentifiers(for: id) == [bundleID])
        }
        for id in ["pi", "cline", "continue-dev", "kilo-code", "unknown"] {
            #expect(ConnectToolIdentity.bundleIdentifiers(for: id).isEmpty)
        }
    }

    @Test("Monograms preserve agent identities and derive unknown names")
    func monograms() {
        let overrides = [
            "claude-code": "CC", "codex": "Cx", "pi": "Pi", "opencode": "OC",
            "hermes": "H", "goose": "G", "qwen-code": "Q", "crush": "Cr",
            "aider": "Ai", "cline": "Cl", "continue-dev": "Co", "cursor": "Cu",
            "deepseek-harness": "DS", "langchain": "LC", "openhands": "OH",
            "pydanticai": "Pd", "smolagents": "Sm", "kilo-code": "K"
        ]
        for (id, initials) in overrides {
            #expect(ConnectToolIdentity.monogram(for: id, name: "Ignored name") == initials)
            #expect((0..<1).contains(ConnectToolIdentity.hue(for: id)))
        }
        for (name, initials) in [
            ("Agent", "A"), ("Local Agent", "LA"), (" Local Agent Extra ", "LA"),
            ("!!local? @agent!", "LA"), ("... Agent", "A"), ("7 tools", "7T"),
            ("", "?"), (" !!! ", "?")
        ] {
            #expect(ConnectToolIdentity.monogram(for: "unknown", name: name) == initials)
        }
    }

    @Test("Unknown hues are stable and within the color wheel")
    func fallbackHue() {
        let hue = ConnectToolIdentity.hue(for: "unknown-agent")
        #expect(hue == ConnectToolIdentity.hue(for: "unknown-agent"))
        #expect((0..<1).contains(hue))
        // Pin the stable hash across processes, not only repeated calls.
        #expect(hue == 0.965621)
    }

    @MainActor
    @Test("Resolution prefers an installed app icon, then the bundled logo, then the monogram")
    func resolution() {
        let image = NSImage(size: NSSize(width: 28, height: 28))
        var candidates: [String] = []
        let resolved = ConnectToolIcon.resolve(id: "codex", name: "Codex") { bundleID in
            candidates.append(bundleID)
            return image
        }
        #expect(candidates == ["com.openai.codex"])
        if case .app(let actual) = resolved {
            #expect(actual === image)
        } else {
            Issue.record("Expected installed app icon")
        }
        let missing = ConnectToolIcon.resolve(id: "codex", name: "Codex", lookup: { _ in nil }, logo: { _ in nil })
        if case .monogram(let initials) = missing {
            #expect(initials == "Cx")
        } else {
            Issue.record("Expected monogram when neither app nor logo exists")
        }
        var requested: [String] = []
        let bundled = ConnectToolIcon.resolve(
            id: "pi", name: "Pi",
            lookup: { _ in
                Issue.record("CLI agents must not look up an editor application")
                return nil
            },
            logo: { resource in
                requested.append(resource)
                return image
            }
        )
        #expect(requested == ["agent-logo-pi"])
        if case .logo(let actual) = bundled {
            #expect(actual === image)
        } else {
            Issue.record("Expected the bundled logo for a CLI agent")
        }
        let unknown = ConnectToolIcon.resolve(
            id: "kilo-code", name: "Kilo Code", lookup: { _ in nil },
            logo: { _ in
                Issue.record("Agents without a bundled logo must not load one")
                return image
            }
        )
        if case .monogram(let initials) = unknown {
            #expect(initials == "K")
        } else {
            Issue.record("Expected monogram for an agent without a logo")
        }
    }

    @MainActor
    @Test("Every agent on the Connect page ships a decodable logo")
    func bundledLogos() {
        #expect(ConnectToolIdentity.logoAgents == [
            "aider", "claude-code", "cline", "codex", "continue-dev", "crush",
            "cursor", "goose", "hermes", "opencode", "pi", "qwen-code"
        ])
        for id in ConnectToolIdentity.logoAgents.sorted() {
            let resource = ConnectToolIdentity.logoResourceName(for: id)
            #expect(resource == "agent-logo-\(id)")
            let image = resource.flatMap(ConnectToolLogoCache.image)
            #expect(image != nil, "missing logo for \(id)")
            #expect((image?.size.width ?? 0) > 0)
        }
        #expect(ConnectToolIdentity.logoResourceName(for: "kilo-code") == nil)
    }
}
