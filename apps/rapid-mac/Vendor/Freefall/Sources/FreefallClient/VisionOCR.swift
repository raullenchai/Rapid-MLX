import AppKit
import CoreGraphics
import Foundation
import FreefallCore
import ImageIO
import Vision

/// On-device macOS Apple Vision OCR (`VNRecognizeTextRequest`) fallback for
/// locating visible UI control labels when the Accessibility tree returns zero
/// matches (e.g. canvas, custom-drawn, icon-text, or opaque web controls).
///
/// Design invariants:
/// - 100% local on-device Vision framework; zero cloud calls, zero extra deps.
/// - Bounded to the active window crop to keep latency low (~50-75 ms) and avoid
///   matching labels in unrelated background windows.
/// - Strictly disabled when Secure Input is active, focus is in a password field,
///   or the source app is hidden (password manager / Passwords pane).
/// - Drops any OCR match overlapping or near a known password field rect.
/// - Every returned match carries its full bounding box and confidence and must
///   pass through the brain's full SafetyGate with full-screen table context.
public enum VisionOCR {
    public enum RecognitionMode: String, Sendable {
        case fast
        case accurate
    }

    public struct RawObservation: Equatable, Sendable {
        public let text: String
        /// Bounding box in full-frame pixel coordinates (top-left origin).
        public let shotRect: CGRect
        /// Vision recognition confidence in `0.0...1.0`.
        public let confidence: Float

        public init(text: String, shotRect: CGRect, confidence: Float) {
            self.text = text
            self.shotRect = shotRect
            self.confidence = confidence
        }
    }

    public struct Match: Equatable, Sendable {
        public let text: String
        /// Bounding box in frame pixel coordinates (top-left origin).
        public let shotRect: CGRect
        /// Bounding box in Quartz global points (top-left origin).
        public let globalRect: CGRect
        /// Vision recognition confidence in `0.0...1.0`.
        public let confidence: Float

        public init(text: String, shotRect: CGRect, globalRect: CGRect, confidence: Float) {
            self.text = text
            self.shotRect = shotRect
            self.globalRect = globalRect
            self.confidence = confidence
        }

        public var pixelBounds: (x: Int, y: Int, w: Int, h: Int) {
            (
                x: Int(shotRect.minX.rounded()),
                y: Int(shotRect.minY.rounded()),
                w: max(1, Int(shotRect.width.rounded())),
                h: max(1, Int(shotRect.height.rounded()))
            )
        }

        public var centerShot: (x: Int, y: Int) {
            (x: Int(shotRect.midX.rounded()), y: Int(shotRect.midY.rounded()))
        }

        public var centerGlobal: CGPoint {
            CGPoint(x: globalRect.midX, y: globalRect.midY)
        }
    }

    /// Default minimum recognition confidence for an OCR fallback target.
    public static let defaultMinimumConfidence: Float = 0.5
    /// Safety margin (frame pixels) kept clear around excluded secure fields.
    public static let secureExclusionMargin: CGFloat = 6

    /// Whether OCR fallback is permitted to run for this request.
    /// Strictly fail-closed on Secure Input, focused password fields, or
    /// hidden/redacted apps (password managers, Passwords pane).
    public static func isSafeForOCR(secureInput: Bool, focusedIsSecure: Bool, sourceHidden: Bool) -> Bool {
        !secureInput && !focusedIsSecure && !sourceHidden
    }

    /// True if `rect` overlaps or lies within `margin` pixels of any excluded rect.
    public static func overlapsExcluded(_ rect: CGRect, excluded: [CGRect], margin: CGFloat = secureExclusionMargin) -> Bool {
        guard !excluded.isEmpty else { return false }
        let m = max(0, margin)
        return excluded.contains { ex in
            guard ex.width > 0, ex.height > 0 else { return false }
            return ex.insetBy(dx: -m, dy: -m).intersects(rect)
        }
    }

    /// Convert a Vision normalized bounding box (bottom-left origin, `[0,1]x[0,1]`)
    /// inside `cropRect` (top-left origin in frame pixels) into full-frame pixel
    /// coordinates clamped to `(0, 0, frameWidth, frameHeight)`.
    public static func visionRectToShot(
        _ vnRect: CGRect,
        cropRect: CGRect,
        frameWidth: Int,
        frameHeight: Int
    ) -> CGRect {
        let fw = CGFloat(max(1, frameWidth))
        let fh = CGFloat(max(1, frameHeight))
        let x = cropRect.minX + vnRect.minX * cropRect.width
        let y = cropRect.minY + (1.0 - vnRect.maxY) * cropRect.height
        let w = vnRect.width * cropRect.width
        let h = vnRect.height * cropRect.height
        let clampedX = min(max(0, x), fw - 1)
        let clampedY = min(max(0, y), fh - 1)
        let clampedW = max(1, min(w, fw - clampedX))
        let clampedH = max(1, min(h, fh - clampedY))
        return CGRect(x: clampedX, y: clampedY, width: clampedW, height: clampedH)
    }

    /// Decode a captured frame's JPEG bytes into a `CGImage`.
    public static func decodeCGImage(from data: Data) -> CGImage? {
        guard !data.isEmpty,
              let src = CGImageSourceCreateWithData(data as CFData, nil)
        else { return nil }
        return CGImageSourceCreateImageAtIndex(src, 0, nil)
    }

    /// Determine the active window crop rectangle in frame pixels for `app`,
    /// falling back to the full frame bounds when no focused window frame is
    /// available.
    public static func activeWindowShotRect(of app: NSRunningApplication?, mapping: Mapping) -> CGRect {
        let full = CGRect(x: 0, y: 0, width: mapping.shotW, height: mapping.shotH)
        guard let app else { return full }
        let root = AXNode.application(pid: app.processIdentifier)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        let winFrame = root.node(kAXFocusedWindowAttribute)?.frame
            ?? root.node(kAXMainWindowAttribute)?.frame
            ?? root.windows.first?.frame
        guard let frame = winFrame, frame.width > 1, frame.height > 1,
              let shot = AXSearch.shotRect(frame, mapping)
        else { return full }
        let rect = CGRect(x: shot.x, y: shot.y, width: shot.w, height: shot.h).intersection(full)
        return rect.width >= 16 && rect.height >= 16 ? rect : full
    }

    /// Convert global-point password field rects into frame pixel rects.
    public static func secureFieldShotRects(pid: pid_t, mapping: Mapping) -> [CGRect] {
        SecureFields.rects(pid: pid).compactMap { r in
            guard let s = AXSearch.shotRect(r, mapping) else { return nil }
            return CGRect(x: s.x, y: s.y, width: s.w, height: s.h)
        }
    }

    /// Run on-device `VNRecognizeTextRequest` on `image` (optionally bounded to
    /// `cropRect` in top-left frame pixels).
    public static func recognizeText(
        in image: CGImage,
        cropRect: CGRect? = nil,
        mode: RecognitionMode = .fast,
        minimumConfidence: Float = defaultMinimumConfidence
    ) -> [RawObservation] {
        let full = CGRect(x: 0, y: 0, width: image.width, height: image.height)
        let effectiveCrop: CGRect
        let targetImage: CGImage
        if let cropRect {
            let aligned = cropRect.integral.intersection(full)
            if aligned.width >= 8, aligned.height >= 8, aligned != full,
               let cropped = image.cropping(to: aligned) {
                effectiveCrop = aligned
                targetImage = cropped
            } else {
                effectiveCrop = full
                targetImage = image
            }
        } else {
            effectiveCrop = full
            targetImage = image
        }

        let request = VNRecognizeTextRequest()
        request.recognitionLevel = mode == .accurate ? .accurate : .fast
        request.usesLanguageCorrection = false
        request.minimumTextHeight = 0.01

        let handler = VNImageRequestHandler(cgImage: targetImage, options: [:])
        do {
            try handler.perform([request])
        } catch {
            return []
        }

        guard let results = request.results else { return [] }
        var out: [RawObservation] = []
        for obs in results {
            guard let best = obs.topCandidates(1).first else { continue }
            let conf = best.confidence
            guard conf >= minimumConfidence else { continue }
            let text = best.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { continue }
            let rect = visionRectToShot(obs.boundingBox, cropRect: effectiveCrop,
                                        frameWidth: image.width, frameHeight: image.height)
            out.append(RawObservation(text: text, shotRect: rect, confidence: conf))
        }
        return out
    }

    /// Filter raw OCR observations against a control-name query, confidence
    /// floor, and excluded secure field rects. Pure helper for unit tests.
    public static func matchObservations(
        _ observations: [RawObservation],
        query: String,
        mapping: Mapping,
        excludingShotRects: [CGRect] = [],
        minimumConfidence: Float = defaultMinimumConfidence,
        limit: Int = 12
    ) -> [Match] {
        guard !AXSearch.normalizedName(query).isEmpty else { return [] }
        var matches: [Match] = []
        for obs in observations {
            guard obs.confidence >= minimumConfidence else { continue }
            guard !overlapsExcluded(obs.shotRect, excluded: excludingShotRects) else { continue }
            guard AXSearch.matchesNamedQuery(
                query, title: obs.text, label: "", placeholder: "", help: "", id: ""
            ) else { continue }
            let p0 = mapping.toGlobal(Double(obs.shotRect.minX), Double(obs.shotRect.minY))
            let p1 = mapping.toGlobal(Double(obs.shotRect.maxX), Double(obs.shotRect.maxY))
            let globalRect = CGRect(
                x: p0.x, y: p0.y,
                width: max(1, p1.x - p0.x),
                height: max(1, p1.y - p0.y)
            )
            matches.append(Match(
                text: obs.text,
                shotRect: obs.shotRect,
                globalRect: globalRect,
                confidence: obs.confidence
            ))
        }
        matches.sort { $0.confidence > $1.confidence }
        return Array(matches.prefix(max(0, limit)))
    }

    /// Locate visible controls matching `query` via on-device Vision OCR,
    /// bounded to `cropRect` and excluding any password field rects.
    public static func findNamed(
        query: String,
        in image: CGImage,
        mapping: Mapping,
        cropRect: CGRect? = nil,
        excludingShotRects: [CGRect] = [],
        mode: RecognitionMode = .fast,
        minimumConfidence: Float = defaultMinimumConfidence,
        limit: Int = 12
    ) -> [Match] {
        guard !AXSearch.normalizedName(query).isEmpty else { return [] }
        let raw = recognizeText(in: image, cropRect: cropRect, mode: mode, minimumConfidence: minimumConfidence)
        return matchObservations(
            raw, query: query, mapping: mapping,
            excludingShotRects: excludingShotRects,
            minimumConfidence: minimumConfidence,
            limit: limit
        )
    }

    /// Build a protocol-valid `AXElementInfo` for an OCR-matched label so it
    /// flows through `named_press.resolve` and full `SafetyGate` checks.
    public static func elementInfo(for match: Match, n: Int? = nil) -> AXElementInfo {
        let b = match.pixelBounds
        return AXElementInfo(
            role: "AXButton",
            title: match.text,
            x: b.x, y: b.y, w: b.w, h: b.h,
            n: n
        )
    }
}
