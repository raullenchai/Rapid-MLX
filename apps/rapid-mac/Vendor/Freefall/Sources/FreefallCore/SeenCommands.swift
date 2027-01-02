import Foundation

/// The command ids this client has taken in this session, so a command the
/// brain's message delivers again (a resent envelope after a reconnect, the
/// same batch twice) never runs a second time. Ids restart with each session
/// (`c_000000000001` again), so the set is cleared when a session starts.
/// Bounded: the oldest ids are forgotten first.
public struct SeenCommands: Sendable {
    public let capacity: Int
    private var ids = Set<String>()
    private var order: [String] = []
    public private(set) var repeats = 0

    public init(capacity: Int = 512) { self.capacity = max(1, capacity) }

    /// True the first time an id is seen; false for a repeat.
    public mutating func take(_ id: String) -> Bool {
        guard ids.insert(id).inserted else {
            repeats += 1
            return false
        }
        order.append(id)
        if order.count > capacity { ids.remove(order.removeFirst()) }
        return true
    }

    public mutating func reset() {
        ids.removeAll()
        order.removeAll()
    }
}
