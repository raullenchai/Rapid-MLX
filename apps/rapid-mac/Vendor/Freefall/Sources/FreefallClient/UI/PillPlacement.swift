import CoreGraphics

/// Where the pill (confirmation or label) sits: under the buddy, but always
/// fully inside the visible frame of one screen, so Cancel and Now stay in
/// reach when the target is near a screen edge (public #2595: the Now button
/// was off-screen until the user moved the target window). Every rect is in
/// Quartz global points (origin top-left of the main display, y down).
enum PillPlacement {
    /// One display: its whole bounds, and the part without the menu bar
    /// (and the notch strip) and the Dock.
    struct Screen: Equatable {
        var bounds: CGRect
        var visible: CGRect
    }

    /// Points kept between the pill and the edge of the visible frame.
    static let margin: CGFloat = 8
    /// Pill centre below the body centre (the old fixed offset).
    static let drop: CGFloat = Theme.Buddy.pillGap + 15
    /// Used until the pill has been measured once.
    static let defaultSize = CGSize(width: 320, height: 34)

    /// `NSScreen.visibleFrame` (AppKit, bottom-left origin) in Quartz points.
    /// `primaryHeight` is the height of the primary screen (`NSScreen.screens[0]`).
    static func quartz(appKit r: CGRect, primaryHeight: CGFloat) -> CGRect {
        CGRect(x: r.minX, y: primaryHeight - r.maxY, width: r.width, height: r.height)
    }

    /// The one screen that shows the pill: the screen the buddy's tip is on
    /// (edges count; where two touch the first listed wins), else the
    /// nearest. Without it a tip near a boundary drew the pill on two screens.
    static func owner(tip: CGPoint, screens: [Screen]) -> Int? {
        if let i = screens.firstIndex(where: { s in
            s.bounds.minX <= tip.x && tip.x <= s.bounds.maxX && s.bounds.minY <= tip.y && tip.y <= s.bounds.maxY
        }) { return i }
        func distance(_ r: CGRect) -> CGFloat {
            let dx = max(r.minX - tip.x, 0, tip.x - r.maxX), dy = max(r.minY - tip.y, 0, tip.y - r.maxY)
            return dx * dx + dy * dy
        }
        return screens.indices.min { distance(screens[$0].bounds) < distance(screens[$1].bounds) }
    }

    /// Pill centre for a buddy body centre `c`: centred under the body; above
    /// it when there is no room below; then moved the least to lie inside
    /// `visible` less `margin`. A pill wider than the screen keeps its right
    /// end, where Cancel and Now are.
    static func center(body c: CGPoint, size: CGSize, visible v: CGRect) -> CGPoint {
        let area = v.insetBy(dx: margin, dy: margin)
        guard area.width > 0, area.height > 0 else { return CGPoint(x: v.midX, y: v.midY) }
        let hw = size.width / 2, hh = size.height / 2
        let x = size.width >= area.width ? area.maxX - hw : min(max(c.x, area.minX + hw), area.maxX - hw)
        var y = c.y + drop
        if y + hh > area.maxY { y = c.y - drop }
        y = size.height >= area.height ? area.minY + hh : min(max(y, area.minY + hh), area.maxY - hh)
        return CGPoint(x: x, y: y)
    }
}
