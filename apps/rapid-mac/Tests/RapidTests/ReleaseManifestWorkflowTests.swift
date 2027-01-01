import Foundation
import Testing

@Suite("Tagged release updater manifest workflow")
struct ReleaseManifestWorkflowTests {
    private static let workflow: String = {
        let here = URL(fileURLWithPath: #filePath)
        let repo = here
            .deletingLastPathComponent() // RapidTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // rapid-mac
            .deletingLastPathComponent() // apps
            .deletingLastPathComponent() // repo root
        return try! String(
            contentsOf: repo.appendingPathComponent(".github/workflows/rapid-mac-release.yml"),
            encoding: .utf8
        )
    }()

    // The DMG/Sparkle build-up and its signing/version guards were extracted into
    // the shared desktop-releasable composite (action.yml) when #2301 moved the
    // build internals out of rapid-mac-release.yml. Those containment guards are
    // asserted against the union of workflow + composite so they follow where the
    // code actually lives; job-ordering assertions below stay on the workflow.
    private static let compositeText: String = {
        let here = URL(fileURLWithPath: #filePath)
        let repo = here
            .deletingLastPathComponent() // RapidTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // rapid-mac
            .deletingLastPathComponent() // apps
            .deletingLastPathComponent() // repo root
        return try! String(
            contentsOf: repo.appendingPathComponent(".github/actions/desktop-releasable/action.yml"),
            encoding: .utf8
        )
    }()

    private static let workflowAction: String = workflow + "\n" + compositeText

    private static let mirrorJob: Substring = {
        let start = workflow.range(of: "  mirror-dist:")!.lowerBound
        let end = workflow.range(of: "  publish-updater-fallback:")!.lowerBound
        return workflow[start..<end]
    }()

    private static let publishJob: Substring = {
        let start = workflow.range(of: "  publish-updater-fallback:")!.lowerBound
        return workflow[start...]
    }()

    @Test("missing distribution config fails instead of silently skipping")
    func missingConfigFailsClosed() throws {
        let job = Self.mirrorJob
        #expect(job.contains("startsWith(github.ref, 'refs/tags/')"))
        #expect(job.contains("github.event_name == 'workflow_dispatch'"))
        #expect(job.contains("inputs.promote_run_id != ''"))
        #expect(job.contains("inputs.promote_sha != ''"))
        #expect(job.contains("tagged releases require updater fallback publishing"))
        #expect(!job.contains("skipping the optional CDN mirror"))
        for requiredSetting in [
            "CLOUDFLARE_API_TOKEN",
            "CLOUDFLARE_ACCOUNT_ID",
            "RAPID_MAC_DIST_R2_BUCKET",
            "RAPID_MAC_DIST_CDN_BASE",
        ] {
            #expect(job.contains("missing+=(\(requiredSetting))"))
        }
        let branchStart = try #require(
            job.range(of: "if (( ${#missing[@]} )); then")
        )
        let branchEnd = try #require(
            job.range(
                of: "          fi",
                range: branchStart.upperBound..<job.endIndex
            )
        )
        let branch = job[branchStart.lowerBound..<branchEnd.upperBound]
        #expect(branch.contains("exit 1"))
        let firstUpload = try #require(job.range(of: "python3 scripts/upload_release_r2.py"))
        #expect(branchEnd.upperBound < firstUpload.lowerBound)
        #expect(job.contains(#"[[ "$R2_BUCKET" == "rapid-desktop-dist" ]]"#))
        #expect(job.contains(#"[[ "$CDN_BASE" == "https://dl.rapidmlx.com" ]]"#))
        #expect(job.contains(#"[[ "$TAG" =~ ^rapid-mac-v[0-9]+\.[0-9]+\.[0-9]+(-rc[1-9][0-9]*)?$ ]]"#))
    }

    @Test("manifest describes the bundled DMG and is committed last")
    func manifestIsPublishedLast() throws {
        let workflow = Self.workflow
        let mirrorJob = Self.mirrorJob
        let publishJob = Self.publishJob
        #expect(workflow.contains("{schema_version: 1, version: $version"))
        #expect(workflow.contains("dmg_sha256: $dmg_sha256, dmg_size: $dmg_size"))
        #expect(!workflow.contains("sidecar_url:"))

        let dmgUpload = try #require(mirrorJob.range(of: #"python3 scripts/upload_release_r2.py "$DMG" "$R2_BUCKET" "$VERSIONED_KEY""#))
        #expect(mirrorJob[dmgUpload.upperBound...].contains("name: rapid-mac-update-manifest"))

        // Only pointer publication is serialized, and every run is queued —
        // native concurrency would replace an intermediate pending tag.
        #expect(publishJob.contains("softprops/turnstyle@afaccda0f3c0136fb7cb4a734b9b96be03599948"))
        #expect(publishJob.contains("token: ${{ github.token }}"))
        #expect(publishJob.contains("same-branch-only: false"))
        #expect(!publishJob.contains("concurrency:"))
        let manifestUpload = try #require(
            publishJob.range(of: "r2 object put \"${R2_BUCKET}/latest.json\"")
        )
        let aliasUpload = try #require(
            publishJob.range(of: "${R2_BUCKET}/rapid-mac/rapid-mlx-desktop.dmg")
        )
        #expect(manifestUpload.lowerBound < aliasUpload.lowerBound)
        #expect(workflow.contains(#"--cache-control "no-cache, must-revalidate""#))
        #expect(workflow.contains("rapid-mlx-desktop-${DMG_SHA256}.dmg"))
        #expect(publishJob.contains("${R2_BUCKET}/rapid-mac/rapid-mlx-desktop.dmg"))
        // The uploader comes from a lock file, never straight from the registry.
        #expect(!workflow.contains("npx"))
        #expect(publishJob.contains("npm ci --ignore-scripts"))
        #expect(publishJob.contains(#""$WRANGLER" r2 object put "${R2_BUCKET}/latest.json""#))
        let rollbackGuard = try #require(publishJob.range(of: "dpkg --compare-versions"))
        #expect(rollbackGuard.lowerBound < manifestUpload.lowerBound)
        #expect(publishJob.contains("Skipping stale updater manifest"))
        #expect(publishJob.contains("The specified key does not exist."))
        #expect(publishJob.contains("No current latest.json; publishing the initial pointer"))
        #expect(publishJob.contains("CLOUDFLARE_ZONE_ID"))
        #expect(publishJob.contains("/purge_cache"))
        #expect(publishJob.contains(".success == true"))
    }

    @Test("Sparkle archive is signed, mirrored, then advertised by the serialized appcast")
    func sparklePublicationOrderAndSigning() throws {
        // Signing + version guards live in the shared composite since #2301
        // extracted the build internals; assert them against workflow + composite.
        let wfac = Self.workflowAction
        let mirrorJob = Self.mirrorJob
        let publishJob = Self.publishJob

        #expect(wfac.contains("SPARKLE_PUBLIC_ED_KEY"))
        #expect(wfac.contains("SPARKLE_ED_PRIVATE_KEY"))
        #expect(wfac.contains("printf '%s' \"$SPARKLE_ED_PRIVATE_KEY\""))
        #expect(wfac.contains("--ed-key-file -"))
        #expect(!wfac.contains("--ed-key-file $SPARKLE_ED_PRIVATE_KEY"))
        #expect(wfac.contains("sparkle:edSignature="))
        #expect(wfac.contains("Rapid-MLX-Desktop-${VERSION}-${ZIP_SHA256}.zip"))
        #expect(wfac.contains(#"-o "$OUT/appcast.xml" "$OUT""#))
        #expect(wfac.contains("APPCAST_VERSION"))
        #expect(wfac.contains("appcast build version does not match the signed app"))
        #expect(wfac.contains("APPCAST_SHORT_VERSION"))
        #expect(wfac.contains("appcast release version does not match the tag"))
        #expect(wfac.contains("APPCAST_URL"))
        #expect(wfac.contains("appcast URL does not match the mirrored Sparkle ZIP"))
        #expect(wfac.contains("PREVIOUS_TAG"))
        #expect(wfac.contains("(( APP_BUILD > PREVIOUS_BUILD ))"))
        #expect(wfac.contains("must exceed ${PREVIOUS_TAG} build"))

        let zipUpload = try #require(
            mirrorJob.range(of: #"python3 scripts/upload_release_r2.py "$SPARKLE_ZIP" "$R2_BUCKET" "$SPARKLE_KEY""#)
        )
        let appcastStaged = try #require(
            mirrorJob.range(of: "name: rapid-mac-sparkle-appcast")
        )
        #expect(zipUpload.lowerBound < appcastStaged.lowerBound)

        let rollbackGuard = try #require(publishJob.range(of: "dpkg --compare-versions"))
        let appcastUpload = try #require(
            publishJob.range(of: #"r2 object put "${R2_BUCKET}/appcast.xml""#)
        )
        let releaseCreation = try #require(
            publishJob.range(of: "Create the GitHub Release (last")
        )
        #expect(rollbackGuard.lowerBound < appcastUpload.lowerBound)
        #expect(appcastUpload.lowerBound < releaseCreation.lowerBound)
        #expect(publishJob.contains(#"--cache-control "no-cache, must-revalidate""#))
    }
}
