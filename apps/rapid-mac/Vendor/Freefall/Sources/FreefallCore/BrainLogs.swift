import Foundation

/// The brain's stderr goes to ~/Library/Logs/Freefall/brain.log. Each start
/// used to replace that file, including the automatic restart after the
/// brain stopped, so the error that stopped it was gone before anyone could
/// read or send it. Now each start moves the old log aside first:
/// brain.log -> brain.1.log -> brain.2.log -> brain.3.log, and the oldest
/// is deleted. Every file stays readable by this user only (0600).
public enum BrainLogs {
    /// Earlier logs kept next to the current one.
    public static let kept = 3

    /// brain.1.log ... brain.<keep>.log for `log` (brain.log), newest first.
    public static func previous(_ log: URL, keep: Int = kept) -> [URL] {
        guard keep > 0 else { return [] }
        let dir = log.deletingLastPathComponent()
        let stem = log.deletingPathExtension().lastPathComponent
        let ext = log.pathExtension
        return (1...keep).map { i in
            dir.appendingPathComponent(ext.isEmpty ? "\(stem).\(i)" : "\(stem).\(i).\(ext)")
        }
    }

    /// Move `log` aside (when it has anything in it) and start an empty one
    /// with mode 0600. Never throws: a log that cannot be rotated is replaced,
    /// as before, rather than stopping the brain from starting.
    public static func rotate(_ log: URL, keep: Int = kept, fm: FileManager = .default) {
        let older = previous(log, keep: keep)
        let size = (try? fm.attributesOfItem(atPath: log.path)[.size] as? NSNumber)?.intValue ?? 0
        if size > 0, let last = older.last {
            try? fm.removeItem(at: last)
            for i in stride(from: older.count - 1, to: 0, by: -1) where fm.fileExists(atPath: older[i - 1].path) {
                try? fm.moveItem(at: older[i - 1], to: older[i])
            }
            try? fm.moveItem(at: log, to: older[0])
        }
        fm.createFile(atPath: log.path, contents: nil, attributes: [.posixPermissions: 0o600])
        try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: log.path)
    }
}
