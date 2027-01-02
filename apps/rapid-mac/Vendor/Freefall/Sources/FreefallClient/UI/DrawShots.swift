import AppKit
import FreefallCore
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

/// Offscreen pictures of the drawing layer, for tests and the screenshot
/// tool (`freefall-client draw-shots`). Nothing on screen is read: the background is a
/// picture of FixtureApp that FixtureApp rendered itself.
/// A plain macOS window frame around FixtureApp's offscreen picture.
struct FixtureWindow: View {
    let image: CGImage?
    let scale: CGFloat
    let dark: Bool
    var body: some View {
        VStack(spacing: 0) {
            ZStack {
                HStack(spacing: 8) {
                    ForEach([Color(red: 1, green: 0.37, blue: 0.34), Color(red: 1, green: 0.74, blue: 0.18),
                             Color(red: 0.16, green: 0.79, blue: 0.25)], id: \.self) { c in
                        Circle().fill(c).frame(width: 12, height: 12)
                    }
                    Spacer()
                }
                .padding(.leading, 12)
                Text("FixtureApp").font(.system(size: 13, weight: .semibold)).foregroundStyle(dark ? Color(white: 0.85) : Color(white: 0.25))
            }
            .frame(width: 420, height: 28)
            .background(dark ? Color(white: 0.2) : Color(white: 0.93))
            if let image {
                Image(decorative: image, scale: scale).resizable().frame(width: 420, height: 340)
            } else {
                Rectangle().fill(dark ? Color(white: 0.15) : .white).frame(width: 420, height: 340)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).stroke(Color.black.opacity(0.18), lineWidth: 0.5))
        .shadow(color: .black.opacity(0.28), radius: 18, y: 10)
    }
}

public enum DrawShots {
    @MainActor
    public static func render<V: View>(_ view: V, size: CGSize, scale: CGFloat = 2) -> CGImage? {
        let r = ImageRenderer(content: view.frame(width: size.width, height: size.height))
        r.scale = scale
        r.isOpaque = false
        return r.cgImage
    }

    public static func writePNG(_ image: CGImage, to url: URL) throws {
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw CocoaError(.fileWriteUnknown)
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw CocoaError(.fileWriteUnknown) }
    }

    public static func loadPNG(_ url: URL) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(src, 0, nil)
    }

    /// One screenshot: a desktop, the FixtureApp window (its own offscreen
    /// render) at `windowOrigin`, the drawings at `time`, and optionally the
    /// companion gliding (`flight`: from, to, progress) or resting at a point.
    public struct Scene {
        public var items: [DrawItem]
        public var time: Double
        public var hover: String?
        public var flight: (from: CGPoint, to: CGPoint, progress: Double)?
        public var companion: CGPoint?
        public var dark = false
        public init(items: [DrawItem], time: Double = 3, hover: String? = nil, flight: (from: CGPoint, to: CGPoint, progress: Double)? = nil,
                    companion: CGPoint? = nil, dark: Bool = false) {
            self.items = items
            self.time = time
            self.hover = hover
            self.flight = flight
            self.companion = companion
            self.dark = dark
        }
    }

    @MainActor
    public static func scene(_ s: Scene, fixture: CGImage?, size: CGSize, windowOrigin: CGPoint, scale: CGFloat = 2) -> CGImage? {
        let bounds = CGRect(origin: .zero, size: size)
        var tip: CGPoint?
        var trail: [(CGPoint, CGFloat, Double)] = []
        if let f = s.flight {
            let fl = Flight.plan(from: f.from, to: f.to, at: 0)
            let t = f.progress * fl.duration
            tip = fl.pose(at: t).point
            trail = fl.trail(at: t)
        } else if let c = s.companion {
            tip = c
        }
        let view = ZStack(alignment: .topLeading) {
            LinearGradient(colors: s.dark ? [Color(white: 0.16), Theme.Palette.stratos] : [Color(red: 0.80, green: 0.86, blue: 0.95),
                                                                                         Color(red: 0.97, green: 0.84, blue: 0.75)],
                           startPoint: .topLeading, endPoint: .bottomTrailing)
            FixtureWindow(image: fixture, scale: scale, dark: s.dark)
                .offset(x: windowOrigin.x, y: windowOrigin.y)
            DrawLayerContent(items: s.items, time: s.time, bounds: bounds, hover: s.hover,
                             pointer: CGPoint(x: size.width - 40, y: 40), reduceMotion: false)
            if let tip {
                Canvas { ctx, _ in
                    for (p, d, a) in trail {
                        ctx.fill(Path(ellipseIn: CGRect(x: p.x - d / 2, y: p.y - d / 2, width: d, height: d)),
                                 with: .color(Theme.Palette.canopy.opacity(a)))
                    }
                }
                BuddyView(state: .working, time: s.time)
                    .position(x: tip.x - 3 + 14, y: tip.y - 3 + 14)
            }
        }
        .environment(\.colorScheme, s.dark ? .dark : .light)
        return render(view.frame(width: bounds.width, height: bounds.height), size: size, scale: scale)
    }

    /// Drawings at `time` over `background` (points = background pixels / scale).
    @MainActor
    public static func composite(_ items: [DrawItem], over background: CGImage?, size: CGSize, time: Double, scale: CGFloat = 2,
                                 hover: String? = nil, dark: Bool = false, reduceMotion: Bool = false) -> CGImage? {
        let bounds = CGRect(origin: .zero, size: size)
        let view = ZStack(alignment: .topLeading) {
            if let background {
                Image(decorative: background, scale: scale).resizable().frame(width: size.width, height: size.height)
            } else {
                Rectangle().fill(dark ? Color(white: 0.12) : Color(white: 0.96))
            }
            DrawLayerContent(items: items, time: time, bounds: bounds, hover: hover, pointer: CGPoint(x: size.width - 40, y: 40),
                             reduceMotion: reduceMotion)
        }
        .environment(\.colorScheme, dark ? .dark : .light)
        return render(view, size: size, scale: scale)
    }
}
