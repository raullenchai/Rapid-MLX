import CoreGraphics
import Foundation

/// Cheap change detection for screen frames: a dense 256 x 160 luma sample
/// grid per frame (one point every ~5 px of a 1280 px frame); a frame counts
/// as changed when any point moves by more than `threshold`. Returns the
/// changed region in frame pixels. Pure, unit tested.
///
/// The grid used to be 32 x 20 with four points per cell, which missed small
/// changes such as a few typed characters or a label update. ScreenCaptureKit
/// then stops delivering frames for the idle screen, so the brain planned and
/// verified on a frame from before the action until something else moved.
public struct FrameGate {
    public static let cols = 256, rows = 160
    public var threshold: Int
    public private(set) var last: [UInt8]?
    /// Where the last `feed` saw changes, as separate `[x, y, w, h]` rects in
    /// frame pixels. The rect `feed` returns is the box around all of them,
    /// which also covers everything in between. Empty when nothing changed;
    /// nil when unknown (first frame, or too scattered to list), so callers
    /// fall back to the returned rect.
    public private(set) var changedRects: [[Int]]?
    // Range seen in each cell since that cell was last reported.
    private var low: [UInt8] = []
    private var high: [UInt8] = []
    static let maxRects = 512

    public init(threshold: Int = 6) { self.threshold = threshold }

    /// Sample a luma grid from 32-bit BGRA (or RGBA) pixels.
    public static func grid(bytes: UnsafeRawPointer, width: Int, height: Int, bytesPerRow: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: cols * rows)
        let p = bytes.assumingMemoryBound(to: UInt8.self)
        // Sample at cell centers so a cell's point is not always its first pixel.
        let xs = (0..<cols).map { min(width - 1, ($0 * width + width / 2) / cols) * 4 }
        for r in 0..<rows {
            let row = p + min(height - 1, (r * height + height / 2) / rows) * bytesPerRow
            for c in 0..<cols {
                let o = xs[c]
                out[r * cols + c] = UInt8((Int(row[o]) * 29 + Int(row[o + 1]) * 150 + Int(row[o + 2]) * 77) >> 8)
            }
        }
        return out
    }

    /// Feed a grid; returns nil when unchanged, else the changed rect
    /// `[x, y, w, h]` in a `width` x `height` frame.
    public mutating func feed(_ grid: [UInt8], width: Int, height: Int) -> [Int]? {
        guard grid.count == Self.rows * Self.cols else {
            reset()
            return [0, 0, width, height]
        }
        guard last != nil else {
            last = grid
            low = grid
            high = grid
            changedRects = nil
            return [0, 0, width, height]
        }
        // Every last-reported sample is already inside its cell's range.
        // An identical grid cannot extend that range. Keep unreported
        // excursions intact in case the next frame reverses direction.
        if grid == last {
            changedRects = []
            return nil
        }
        var minC = Int.max, minR = Int.max, maxC = -1, maxR = -1
        // Runs of changed cells, row by row; a run directly below one with the
        // same columns extends it. In cells: (first col, last col, first row, last row).
        var runs: [(c0: Int, c1: Int, r0: Int, r1: Int)] = []
        var open: [Int: Int] = [:]  // c0 -> index in `runs` of a run ending on the previous row
        for r in 0..<Self.rows {
            var next: [Int: Int] = [:]
            var start: Int?
            for c in 0...Self.cols {
                if c < Self.cols {
                    let i = r * Self.cols + c
                    let v = grid[i]
                    // A fade or a reversal can span the threshold even if
                    // each sample is close to the original value.
                    if Int(v) - Int(low[i]) > threshold || Int(high[i]) - Int(v) > threshold {
                        low[i] = v
                        high[i] = v
                        if start == nil { start = c }
                        continue
                    }
                    if v < low[i] { low[i] = v }
                    if v > high[i] { high[i] = v }
                }
                // An unchanged cell or the end of the row closes the run.
                guard let c0 = start else { continue }
                start = nil
                let c1 = c - 1
                minC = min(minC, c0); maxC = max(maxC, c1); minR = min(minR, r); maxR = max(maxR, r)
                // Once the fallback is certain only the bounding box matters.
                guard runs.count <= Self.maxRects else { continue }
                if let i = open[c0], runs[i].c1 == c1 {
                    runs[i].r1 = r
                    next[c0] = i
                } else {
                    runs.append((c0, c1, r, r))
                    next[c0] = runs.count - 1
                }
            }
            open = next
        }
        guard maxC >= 0 else {
            changedRects = []
            return nil
        }
        last = grid
        let cw = Double(width) / Double(Self.cols), rh = Double(height) / Double(Self.rows)
        func rect(_ c0: Int, _ c1: Int, _ r0: Int, _ r1: Int) -> [Int] {
            let x = Int(Double(c0) * cw), y = Int(Double(r0) * rh)
            return [x, y, Int(Double(c1 + 1) * cw) - x, Int(Double(r1 + 1) * rh) - y]
        }
        changedRects = runs.count > Self.maxRects ? nil : runs.map { rect($0.c0, $0.c1, $0.r0, $0.r1) }
        return rect(minC, maxC, minR, maxR)
    }

    public mutating func reset() {
        last = nil
        low = []
        high = []
        changedRects = nil
    }
}
