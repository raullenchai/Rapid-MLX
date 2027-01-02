/// A delayed transition belongs to the permission page which scheduled it.
public enum PermissionAdvance {
    public static func afterDelay<Page: Equatable>(
        from page: Page, delay: () async throws -> Void, current: () -> Page?
    ) async -> Bool {
        do { try await delay() } catch { return false }
        return !Task.isCancelled && current() == page
    }
}
