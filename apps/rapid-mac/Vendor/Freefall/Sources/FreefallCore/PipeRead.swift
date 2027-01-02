import Foundation

/// One read from a child's pipe, as `FileHandle.availableData` does it, but
/// without its Objective-C exception. `availableData` raises
/// `NSFileHandleOperationException`, which Swift cannot catch, when read(2)
/// fails: for example with EAGAIN ("Resource temporarily unavailable") on a
/// pipe a `readabilityHandler` made non-blocking. That crashed the app (#591).
/// `FileHandle.read(upToCount:)` throws instead, but it waits for the whole
/// count or the end of the file, so a child that prints a line and keeps
/// running (`codex login` with its sign-in link) would not be heard in time.
/// So this is one read(2) call, like `availableData`, with the error kept.
public enum PipeRead: Equatable {
    /// Bytes the child wrote.
    case data(Data)
    /// Nothing to read right now (EAGAIN, EWOULDBLOCK or EINTR): ask again later.
    case notYet
    /// The end of the output, or a read error that waiting will not clear.
    case end

    public static let chunkSize = 64 * 1024

    public static func next(_ handle: FileHandle, max: Int = chunkSize) -> PipeRead {
        next(fd: handle.fileDescriptor, max: max)
    }

    public static func next(fd: Int32, max: Int = chunkSize) -> PipeRead {
        guard max > 0 else { return .notYet }
        var data = Data(count: max)
        let n = data.withUnsafeMutableBytes { read(fd, $0.baseAddress, max) }
        let code = errno
        if n > 0 { return .data(data.prefix(n)) }
        if n == 0 { return .end }
        return code == EAGAIN || code == EWOULDBLOCK || code == EINTR ? .notYet : .end
    }

    /// For a `readabilityHandler`: what the child wrote, or empty data when
    /// there is nothing (the end, nothing yet, or an error). Empty data is
    /// what `availableData` gave at the end, so handlers keep their end case.
    public static func available(_ handle: FileHandle) -> Data {
        if case .data(let d) = next(handle) { return d }
        return Data()
    }

    /// For a reading loop on its own thread: the next chunk, waiting for it
    /// when there is nothing yet; nil at the end. Stands in for
    /// `availableData` in `while let`, which looped until an empty read.
    public static func wait(_ handle: FileHandle, max: Int = chunkSize) -> Data? {
        while true {
            switch next(handle, max: max) {
            case .data(let d): return d
            case .end: return nil
            case .notYet:
                var p = pollfd(fd: handle.fileDescriptor, events: Int16(POLLIN), revents: 0)
                _ = poll(&p, 1, 1000)  // wakes for data, the end or an error; bounded either way
            }
        }
    }
}
