import CoreGraphics
import Foundation

// Pure geometry and state for drawings (docs/draw.md). Global coordinates are
// Quartz points: origin at the main display's top-left, Y down, secondary
// displays at their bounds origin (may be negative). Unit tested.

/// Where a drawing lands, in global points.
public struct DrawPlacement: Equatable, Sendable {
    /// Bounds of the shape (a box, the circle's square, the path's bounds).
    public var rect: CGRect
    /// Line and arrow ends, stroke and ink points (absolute).
    public var points: [CGPoint]
    /// Where text, badges and cards attach.
    public var anchor: CGPoint

    public init(rect: CGRect, points: [CGPoint] = [], anchor: CGPoint? = nil) {
        self.rect = rect
        self.points = points
        self.anchor = anchor ?? CGPoint(x: rect.midX, y: rect.maxY)
    }

    public func offsetBy(dx: Double, dy: Double) -> DrawPlacement {
        DrawPlacement(rect: rect.offsetBy(dx: dx, dy: dy), points: points.map { CGPoint(x: $0.x + dx, y: $0.y + dy) },
                      anchor: CGPoint(x: anchor.x + dx, y: anchor.y + dy))
    }
}

public enum DrawGeometry {
    /// Where `spec` lands. `mapping`: the frame the line was written for.
    /// `element`: the element's frame now (global points) for `#N` lines.
    /// `bounds`: the display the drawing is on (arrows to an element start inside it).
    public static func place(_ spec: DrawSpec, mapping: Mapping?, element: CGRect? = nil,
                             bounds: CGRect? = nil) -> DrawPlacement? {
        if let el = element { return placeOnElement(spec, el, bounds: bounds) }
        let n = spec.nums
        if spec.shape == .answer && n.isEmpty { return nil }  // the client picks the place
        guard let m = mapping else { return nil }
        func g(_ x: Int, _ y: Int) -> CGPoint { let p = m.toGlobal(Double(x), Double(y)); return CGPoint(x: p.x, y: p.y) }
        func len(_ dx: Int, _ dy: Int) -> CGSize { let d = m.scaleDelta(Double(dx), Double(dy)); return CGSize(width: d.0, height: d.1) }
        switch spec.shape {
        case .box, .highlight, .ellipse, .erase:
            guard n.count == 4 else { return nil }
            let a = g(n[0], n[1]), s = len(n[2], n[3])
            // toGlobal maps a pixel to its centre; the box starts at its corner.
            let half = len(1, 1)
            let r = CGRect(x: a.x - half.width / 2, y: a.y - half.height / 2, width: s.width, height: s.height)
            return DrawPlacement(rect: r)
        case .circle:
            guard n.count == 3 else { return nil }
            let c = g(n[0], n[1]), r = Double(n[2]) * m.display.widthPt / Double(m.shotW)
            return DrawPlacement(rect: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r))
        case .line, .arrow:
            guard n.count == 4 else { return nil }
            let a = g(n[0], n[1]), b = g(n[2], n[3])
            return DrawPlacement(rect: bounding([a, b]), points: [a, b], anchor: label(forArrowFrom: a, to: b))
        case .stroke:
            let pts = stride(from: 0, to: n.count - 1, by: 2).map { g(n[$0], n[$0 + 1]) }
            return DrawPlacement(rect: bounding(pts), points: pts)
        case .pen, .marker:
            guard n.count >= 4 else { return nil }
            var x = n[0], y = n[1]
            var pts = [g(x, y)]
            for j in stride(from: 2, to: n.count - 1, by: 2) {
                x += n[j]
                y += n[j + 1]
                pts.append(g(x, y))
            }
            return DrawPlacement(rect: bounding(pts), points: pts)
        case .step, .label, .card, .text, .answer:
            guard n.count == 2 else { return nil }
            let p = g(n[0], n[1])
            return DrawPlacement(rect: CGRect(x: p.x - 13, y: p.y - 13, width: 26, height: 26), anchor: p)
        }
    }

    static func placeOnElement(_ spec: DrawSpec, _ el: CGRect, bounds: CGRect?) -> DrawPlacement? {
        let c = CGPoint(x: el.midX, y: el.midY)
        switch spec.shape {
        case .box, .highlight:
            return DrawPlacement(rect: el.insetBy(dx: -4, dy: -4))
        case .ellipse:
            return DrawPlacement(rect: el.insetBy(dx: -10, dy: -8))
        case .circle:
            let r = hypot(el.width, el.height) / 2 + 4
            return DrawPlacement(rect: CGRect(x: c.x - r, y: c.y - r, width: 2 * r, height: 2 * r))
        case .arrow:
            let (a, b) = arrowToElement(el, bounds: bounds)
            return DrawPlacement(rect: bounding([a, b]), points: [a, b], anchor: a)
        case .step:
            // Pinned to the element's left edge, like a margin number.
            let p = CGPoint(x: el.minX - 4, y: el.midY)
            return DrawPlacement(rect: CGRect(x: p.x - 13, y: p.y - 13, width: 26, height: 26), anchor: p)
        case .label:
            return DrawPlacement(rect: el, anchor: CGPoint(x: el.midX, y: el.maxY + 6))
        case .card, .answer:
            return DrawPlacement(rect: el, anchor: CGPoint(x: el.maxX + 12, y: el.minY))
        default:
            return nil
        }
    }

    /// An arrow that comes in from outside the element (up-left first, then
    /// the other corners) and stops just short of its edge.
    public static func arrowToElement(_ el: CGRect, bounds: CGRect?, reach: Double = 90) -> (CGPoint, CGPoint) {
        let c = CGPoint(x: el.midX, y: el.midY)
        let dirs: [(Double, Double)] = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        var start = CGPoint(x: el.minX - reach, y: el.minY - reach * 0.6)
        for (dx, dy) in dirs {
            let s = CGPoint(x: (dx < 0 ? el.minX : el.maxX) + dx * reach, y: (dy < 0 ? el.minY : el.maxY) + dy * reach * 0.6)
            if bounds.map({ $0.insetBy(dx: 12, dy: 12).contains(s) }) ?? true { start = s; break }
        }
        let end = edgePoint(of: el.insetBy(dx: -6, dy: -6), from: start, center: c)
        return (start, end)
    }

    /// Where the segment from `p` to the centre enters `r`.
    public static func edgePoint(of r: CGRect, from p: CGPoint, center c: CGPoint) -> CGPoint {
        let dx = p.x - c.x, dy = p.y - c.y
        guard dx != 0 || dy != 0 else { return c }
        let tx = dx == 0 ? Double.infinity : (r.width / 2) / abs(dx)
        let ty = dy == 0 ? Double.infinity : (r.height / 2) / abs(dy)
        let t = min(tx, ty, 1)
        return CGPoint(x: c.x + dx * t, y: c.y + dy * t)
    }

    static func label(forArrowFrom a: CGPoint, to b: CGPoint) -> CGPoint { a }

    public static func bounding(_ pts: [CGPoint]) -> CGRect {
        guard let f = pts.first else { return .null }
        var minX = f.x, minY = f.y, maxX = f.x, maxY = f.y
        for p in pts.dropFirst() {
            minX = min(minX, p.x); minY = min(minY, p.y); maxX = max(maxX, p.x); maxY = max(maxY, p.y)
        }
        return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
    }

    /// Control point of a curved arrow (quadratic), bending to the side that
    /// points up the screen like the companion's flight; nil when straight.
    public static func arrowControl(from a: CGPoint, to b: CGPoint, straight: Bool = false) -> CGPoint? {
        if straight { return nil }
        let dx = b.x - a.x, dy = b.y - a.y
        let d = hypot(dx, dy)
        guard d > 1 else { return nil }
        var n = CGPoint(x: -dy / d, y: dx / d)
        if n.y > 0 || (n.y == 0 && n.x > 0) { n = CGPoint(x: -n.x, y: -n.y) }
        let bend = min(d * 0.2, 80)
        return CGPoint(x: (a.x + b.x) / 2 + n.x * bend, y: (a.y + b.y) / 2 + n.y * bend)
    }

    /// Direction (radians) the arrow head points: along the curve at its end.
    public static func headAngle(from a: CGPoint, to b: CGPoint, control: CGPoint?) -> Double {
        let from = control ?? a
        return atan2(b.y - from.y, b.x - from.x)
    }

    /// The two back corners of an arrow head at `tip`.
    public static func headCorners(tip: CGPoint, angle: Double, size: Double = 14) -> (CGPoint, CGPoint) {
        let spread = Double.pi / 7
        return (CGPoint(x: tip.x - cos(angle - spread) * size, y: tip.y - sin(angle - spread) * size),
                CGPoint(x: tip.x - cos(angle + spread) * size, y: tip.y - sin(angle + spread) * size))
    }
}

/// Catmull-Rom smoothing: a cubic Bezier per segment through every point.
public enum Smooth {
    public struct Segment: Equatable, Sendable {
        public var c1: CGPoint
        public var c2: CGPoint
        public var end: CGPoint
    }

    public static func segments(_ pts: [CGPoint]) -> [Segment] {
        guard pts.count >= 2 else { return [] }
        var out: [Segment] = []
        for i in 0..<(pts.count - 1) {
            let p0 = pts[max(0, i - 1)], p1 = pts[i], p2 = pts[i + 1], p3 = pts[min(pts.count - 1, i + 2)]
            let c1 = CGPoint(x: p1.x + (p2.x - p0.x) / 6, y: p1.y + (p2.y - p0.y) / 6)
            let c2 = CGPoint(x: p2.x - (p3.x - p1.x) / 6, y: p2.y - (p3.y - p1.y) / 6)
            out.append(Segment(c1: c1, c2: c2, end: p2))
        }
        return out
    }
}

/// A polyline walked by length: ink pacing and the companion following the pen.
public enum Polyline {
    public static func length(_ pts: [CGPoint]) -> Double {
        zip(pts, pts.dropFirst()).reduce(0) { $0 + hypot($1.1.x - $1.0.x, $1.1.y - $1.0.y) }
    }

    /// The point `fraction` (0...1) of the way along.
    public static func point(_ pts: [CGPoint], at fraction: Double) -> CGPoint? {
        guard let first = pts.first else { return nil }
        let total = length(pts)
        guard total > 0 else { return first }
        var left = min(max(fraction, 0), 1) * total
        for (a, b) in zip(pts, pts.dropFirst()) {
            let d = hypot(b.x - a.x, b.y - a.y)
            if left <= d {
                let k = d == 0 ? 0 : left / d
                return CGPoint(x: a.x + (b.x - a.x) * k, y: a.y + (b.y - a.y) * k)
            }
            left -= d
        }
        return pts.last
    }

    /// How long ink takes to draw at `speed` points per second (0.2-6 s).
    public static func duration(_ pts: [CGPoint], speed: Double) -> Double {
        min(max(length(pts) / max(speed, 1), 0.2), 6)
    }
}

/// Colours by name or #RRGGBB[AA], as sRGB components 0...1.
public enum DrawColor {
    public static let names: [String: UInt32] = [
        "red": 0xFF3B30, "orange": 0xFF9500, "yellow": 0xFFCC00, "green": 0x34C759, "mint": 0x00C7BE,
        "teal": 0x30B0C7, "cyan": 0x32ADE6, "blue": 0x007AFF, "indigo": 0x5856D6, "purple": 0xAF52DE,
        "pink": 0xFF2D55, "brown": 0xA2845E, "gray": 0x8E8E93, "white": 0xFFFFFF, "black": 0x000000,
    ]

    public static func rgba(_ s: String?) -> (r: Double, g: Double, b: Double, a: Double)? {
        guard let s = s?.lowercased() else { return nil }
        if let v = names[s] { return comps(v, a: 1) }
        guard s.hasPrefix("#"), s.count == 7 || s.count == 9, let v = UInt64(s.dropFirst(), radix: 16) else { return nil }
        if s.count == 7 { return comps(UInt32(v), a: 1) }
        // Never fainter than the parser's floor, whatever reached the overlay.
        return comps(UInt32(v >> 8), a: Double(max(Int(v & 0xFF), DrawParser.minAlpha)) / 255)
    }

    static func comps(_ v: UInt32, a: Double) -> (r: Double, g: Double, b: Double, a: Double) {
        (Double((v >> 16) & 0xFF) / 255, Double((v >> 8) & 0xFF) / 255, Double(v & 0xFF) / 255, a)
    }
}

/// Words for the history list ("Drew a box \"Save\"").
public enum DrawWords {
    public static func done(_ d: DrawSpec) -> String {
        let what: String
        switch d.shape {
        case .box, .highlight: what = "Highlighted"
        case .circle, .ellipse: what = "Circled"
        case .line: what = "Drew a line"
        case .arrow: what = "Drew an arrow"
        case .stroke, .pen: what = "Drew"
        case .marker: what = "Marked"
        case .step: what = "Showed step \(d.step ?? 1)"
        case .label, .text: what = "Labelled"
        case .card: what = "Showed a note"
        case .erase: return "Erased a drawing"
        case .answer: return "Answered"
        }
        guard let t = d.text, !t.isEmpty, d.shape != .card else { return what }
        return "\(what) \"\(t.prefix(40))\""
    }
}

// MARK: - The board: every drawing on screen, with its limits

public struct DrawItem: Identifiable, Equatable, Sendable {
    public var id: String
    public var spec: DrawSpec
    public var place: DrawPlacement
    public var start: Double
    /// When it starts fading; infinity when kept.
    public var until: Double
    /// Draw-on time (ink: its pace; shapes: a short stroke-in).
    public var drawTime: Double
    /// The window it follows (CGWindowID), if any.
    public var window: UInt32?
    /// Follows an accessibility element (the client re-reads its frame).
    public var onElement = false
    public var name: String? { spec.id }
    public var keep: Bool { until == .infinity }

    public init(id: String = UUID().uuidString, spec: DrawSpec, place: DrawPlacement, start: Double, life: Double = DrawLimits.life,
                drawTime: Double = 0.45, window: UInt32? = nil, onElement: Bool = false) {
        self.id = id
        self.spec = spec
        self.place = place
        self.start = start
        self.until = spec.keep || spec.shape == .answer ? .infinity : start + drawTime + life
        self.drawTime = drawTime
        self.window = window
        self.onElement = onElement
    }

    public static let fadeIn = 0.15, fadeOut = 0.8

    /// 0...1: fades in, holds, fades out over its last 0.8 s.
    public func opacity(at t: Double) -> Double {
        let inK = min(1, max(0, (t - start) / Self.fadeIn))
        let outK = until == .infinity ? 1 : min(1, max(0, (until + Self.fadeOut - t) / Self.fadeOut))
        return inK * outK
    }

    /// 0...1 of the stroke drawn so far (ease-out), 1 with Reduce Motion.
    public func progress(at t: Double, reduceMotion: Bool = false) -> Double {
        if reduceMotion || drawTime <= 0 { return 1 }
        let u = min(1, max(0, (t - start) / drawTime))
        return spec.shape.isInk || spec.shape == .stroke ? u : 1 - pow(1 - u, 3)
    }

    public func gone(at t: Double) -> Bool { t > until + Self.fadeOut }
}

public enum DrawError: Error, Equatable {
    case limit(String)
}

public struct DrawBoard: Equatable, Sendable {
    public private(set) var items: [DrawItem] = []
    public var maxOnScreen = DrawLimits.maxOnScreen
    public var maxKept = DrawLimits.maxKept

    public init() {}

    public var kept: Int { items.filter(\.keep).count }

    /// Add (or replace the drawing with the same @id). Returns the ids of
    /// drawings it pushed out (the oldest ones not kept).
    @discardableResult
    public mutating func add(_ item: DrawItem) throws -> [String] {
        if let name = item.name, let i = items.firstIndex(where: { $0.name == name }) {
            let wasKept = items[i].keep
            if item.keep && !wasKept && kept >= maxKept { throw DrawError.limit("draw_limit: at most \(maxKept) kept drawings") }
            items[i] = item
            return []
        }
        if item.keep && kept >= maxKept { throw DrawError.limit("draw_limit: at most \(maxKept) kept drawings; erase some first") }
        var evicted: [String] = []
        while items.count >= maxOnScreen {
            guard let i = items.firstIndex(where: { !$0.keep }) else {
                throw DrawError.limit("draw_limit: \(maxOnScreen) drawings on screen; clear first")
            }
            evicted.append(items.remove(at: i).id)
        }
        items.append(item)
        return evicted
    }

    @discardableResult
    public mutating func erase(name: String) -> DrawItem? {
        guard let i = items.firstIndex(where: { $0.name == name }) else { return nil }
        return items.remove(at: i)
    }

    /// The eraser: every drawing whose bounds touch `rect` goes.
    @discardableResult
    public mutating func erase(touching rect: CGRect) -> [DrawItem] {
        let hit = items.filter { $0.place.rect.insetBy(dx: -2, dy: -2).intersects(rect) || rect.contains($0.place.anchor) }
        items.removeAll { i in hit.contains { $0.id == i.id } }
        return hit
    }

    @discardableResult
    public mutating func dismiss(id: String) -> DrawItem? {
        guard let i = items.firstIndex(where: { $0.id == id }) else { return nil }
        return items.remove(at: i)
    }

    /// Every drawing on `window`, e.g. the menu's "Erase drawings in this window".
    @discardableResult
    public mutating func dismiss(window: UInt32) -> [DrawItem] {
        let hit = items.filter { $0.window == window }
        items.removeAll { $0.window == window }
        return hit
    }

    @discardableResult
    public mutating func clear() -> Int {
        let n = items.count
        items.removeAll()
        return n
    }

    public mutating func expire(at t: Double) {
        if items.contains(where: { $0.gone(at: t) }) { items.removeAll { $0.gone(at: t) } }
    }

    /// A window moved by (dx, dy): its drawings move with it. Returns their ids.
    @discardableResult
    public mutating func move(window: UInt32, dx: Double, dy: Double) -> [String] {
        var moved: [String] = []
        for i in items.indices where items[i].window == window && !items[i].onElement {
            items[i].place = items[i].place.offsetBy(dx: dx, dy: dy)
            moved.append(items[i].id)
        }
        return moved
    }

    public mutating func setPlace(id: String, _ place: DrawPlacement) {
        if let i = items.firstIndex(where: { $0.id == id }) { items[i].place = place }
    }

    /// The window went away (closed, minimized): its drawings go too.
    @discardableResult
    public mutating func drop(window: UInt32) -> [DrawItem] { dismiss(window: window) }
}

// MARK: - Displays: one overlay panel per display

public enum OverlayGeometry {
    /// AppKit frame (bottom-left origin of the main display) of a display
    /// given in Quartz global points: the frame its overlay panel takes.
    public static func appKitFrame(of d: DisplayGeometry, mainHeight: Double) -> CGRect {
        CGRect(x: d.x, y: mainHeight - (d.y + d.heightPt), width: d.widthPt, height: d.heightPt)
    }

    /// A global point in display `d`'s panel (top-left origin, points).
    public static func local(_ p: CGPoint, in d: DisplayGeometry) -> CGPoint {
        CGPoint(x: p.x - d.x, y: p.y - d.y)
    }

    public static func frame(of d: DisplayGeometry) -> CGRect {
        CGRect(x: d.x, y: d.y, width: d.widthPt, height: d.heightPt)
    }

    /// Displays a drawing touches (its panels draw it; each clips to itself).
    public static func displays(touching r: CGRect, in ds: [DisplayGeometry]) -> [DisplayGeometry] {
        ds.filter { frame(of: $0).intersects(r.insetBy(dx: -1, dy: -1)) }
    }

    /// The display holding `p` (else the nearest one).
    public static func display(for p: CGPoint, in ds: [DisplayGeometry]) -> DisplayGeometry? {
        ds.first { $0.contains(p.x, p.y) } ?? ds.min {
            distance(p, frame(of: $0)) < distance(p, frame(of: $1))
        }
    }

    static func distance(_ p: CGPoint, _ r: CGRect) -> Double {
        let dx = max(r.minX - p.x, 0, p.x - r.maxX), dy = max(r.minY - p.y, 0, p.y - r.maxY)
        return hypot(dx, dy)
    }

    /// Snap a coordinate to the display's pixel grid (crisp 1-device-pixel lines on Retina).
    public static func pixelAligned(_ v: Double, scale: Double) -> Double {
        guard scale > 0 else { return v }
        return (v * scale).rounded() / scale
    }

    /// Keep a `size` box near `anchor` inside `bounds` (16 pt margin): to the
    /// right of the anchor, else left, else below; then clamped.
    public static func placeCard(size: CGSize, near anchor: CGRect?, pointer: CGPoint, in bounds: CGRect,
                                 margin: Double = 16, topInset: Double = 40) -> CGRect {
        let area = CGRect(x: bounds.minX + margin, y: bounds.minY + topInset, width: bounds.width - 2 * margin,
                          height: bounds.height - topInset - margin)
        var r: CGRect
        if let a = anchor {
            let right = CGRect(x: a.maxX + 14, y: a.minY, width: size.width, height: size.height)
            let left = CGRect(x: a.minX - 14 - size.width, y: a.minY, width: size.width, height: size.height)
            let below = CGRect(x: a.minX, y: a.maxY + 14, width: size.width, height: size.height)
            r = [right, left, below].first { area.contains(CGPoint(x: $0.minX, y: $0.minY)) && area.contains(CGPoint(x: $0.maxX, y: $0.minY)) } ?? right
        } else {
            // No target: the top-right corner of the display with the pointer.
            r = CGRect(x: area.maxX - size.width, y: area.minY, width: size.width, height: size.height)
        }
        r.origin.x = min(max(r.minX, area.minX), area.maxX - size.width)
        r.origin.y = min(max(r.minY, area.minY), max(area.minY, area.maxY - size.height))
        return r
    }
}

// MARK: - Capture: which of our own windows the model sees

/// What the full-display capture filter does with Freefall's own windows.
public enum OwnWindowFilter: Equatable, Sendable {
    /// Leave out Freefall's app, except these windows (the drawing layer).
    case excludeApp(except: [UInt32])
    /// Show Freefall's windows, except these.
    case excludeWindows([UInt32])

    /// `includeOwn`: the user lets the model see Freefall (popover, companion).
    /// `drawVisible`: the model sees its own drawings (default on).
    public static func choose(includeOwn: Bool, drawVisible: Bool, drawWindows: [UInt32]) -> OwnWindowFilter {
        switch (includeOwn, drawVisible) {
        case (false, true): return .excludeApp(except: drawWindows)
        case (false, false): return .excludeApp(except: [])
        case (true, true): return .excludeWindows([])
        case (true, false): return .excludeWindows(drawWindows)
        }
    }

    /// True when a window with this id ends up in the frames.
    public func shows(_ id: UInt32, isOurs: Bool) -> Bool {
        switch self {
        case .excludeApp(let except): return !isOurs || except.contains(id)
        case .excludeWindows(let ids): return !ids.contains(id)
        }
    }
}

// MARK: - The answer card's text

/// A small Markdown subset for the written answer: headings, paragraphs,
/// bullets, numbered steps, code blocks and rules. Inline `code` and
/// **bold** are left for the view (AttributedString).
public enum AnswerBlock: Equatable, Sendable {
    case heading(level: Int, text: String)
    case paragraph(String)
    case bullet(String)
    case numbered(n: Int, text: String)
    case code(String)
    case rule

    public static func parse(_ text: String) -> [AnswerBlock] {
        var out: [AnswerBlock] = []
        var para: [String] = []
        var code: [String]?
        func flush() {
            if !para.isEmpty { out.append(.paragraph(para.joined(separator: " "))); para = [] }
        }
        for raw in text.replacingOccurrences(of: "\r\n", with: "\n").components(separatedBy: "\n") {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("```") {
                if let c = code { out.append(.code(c.joined(separator: "\n"))); code = nil } else { flush(); code = [] }
                continue
            }
            if code != nil { code!.append(raw); continue }
            if line.isEmpty { flush(); continue }
            if let m = line.range(of: #"^#{1,3}\s+"#, options: .regularExpression) {
                flush()
                let level = line[m].filter { $0 == "#" }.count
                out.append(.heading(level: level, text: String(line[m.upperBound...])))
            } else if line == "---" || line == "***" {
                flush()
                out.append(.rule)
            } else if let m = line.range(of: #"^[-*•]\s+"#, options: .regularExpression) {
                flush()
                out.append(.bullet(String(line[m.upperBound...])))
            } else if let m = line.range(of: #"^\d{1,3}[.)]\s+"#, options: .regularExpression) {
                flush()
                let n = Int(line[m].prefix { $0.isNumber }) ?? 1
                out.append(.numbered(n: n, text: String(line[m.upperBound...])))
            } else {
                para.append(line)
            }
        }
        if let c = code { out.append(.code(c.joined(separator: "\n"))) }
        flush()
        return out
    }

    /// Plain text for the Copy button: the answer as written.
    public static func plain(_ text: String) -> String { text.trimmingCharacters(in: .whitespacesAndNewlines) }
}
