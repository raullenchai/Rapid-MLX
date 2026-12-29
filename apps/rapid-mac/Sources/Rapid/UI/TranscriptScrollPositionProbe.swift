import AppKit
import QuartzCore
import SwiftUI

/// Owns transcript follow-mode at the AppKit layer. User live-scroll gestures
/// pause following until they return to the bottom; document frame changes
/// keep a followed transcript pinned through every stage of SwiftUI layout.
struct TranscriptScrollPositionProbe: NSViewRepresentable {
    @Binding var isPinnedToBottom: Bool
    let bottomResumeSlack: CGFloat
    /// Whether an answer is currently being written. A followed transcript
    /// releases once the new answer grows beyond one viewport, so the reader
    /// can start at its beginning without fighting continuous auto-scroll.
    var isStreaming: Bool = false
    /// Identity and accumulated size distinguish a genuinely growing answer
    /// from layout work still landing for the preceding turn.
    var streamingMessageID: UUID? = nil
    var streamingContentLength: Int = 0
    /// Height of the current assistant row, measured by SwiftUI after layout.
    /// This is authoritative when a message identity is available.
    var streamingAnswerHeight: CGFloat = 0
    /// Bumped by anything outside that wants the transcript moved to the
    /// bottom right now, ``JumpToBottomButton`` being the only caller today.
    ///
    /// Setting ``isPinnedToBottom`` back to true is NOT enough on its own, and
    /// used to be: ``attach`` only anchors on a NEW attachment (#1877), and by
    /// the time the reader presses the button the scroll view has long been
    /// attached. Following then depends entirely on the document-frame
    /// notification, which fires while an answer streams and never again once
    /// it settles — so the button worked mid-stream and did nothing at all on
    /// a finished transcript. A token the caller changes makes the request
    /// explicit rather than a side effect of re-pinning.
    var scrollToBottomRequest: Int = 0
    var earlierRows = EarlierRows()

    /// What the scroll view needs to know about messages above the first row.
    struct EarlierRows {
        /// Changes when rows are added or removed at the top.
        var firstRowID: UUID? = nil
        var available = false
        /// Where the rows are, to keep them in place once others join above.
        var marks: TranscriptRowMarks? = nil
        var load: @MainActor () -> Void = {}
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(
            isPinnedToBottom: $isPinnedToBottom,
            bottomResumeSlack: bottomResumeSlack
        )
    }

    func makeNSView(context: Context) -> NSView {
        let probe = NSView(frame: .zero)
        DispatchQueue.main.async {
            context.coordinator.attach(to: probe)
        }
        return probe
    }

    func updateNSView(_ probe: NSView, context: Context) {
        context.coordinator.update(
            isPinnedToBottom: $isPinnedToBottom,
            bottomResumeSlack: bottomResumeSlack
        )
        context.coordinator.setStreaming(
            isStreaming,
            messageID: streamingMessageID,
            contentLength: streamingContentLength,
            answerHeight: streamingAnswerHeight
        )
        context.coordinator.updateEarlierRows(earlierRows)
        context.coordinator.attach(to: probe)
        // After ``attach``: a first render arrives with the token already at
        // its initial value, and attaching is what anchors that one.
        context.coordinator.honourScrollRequest(scrollToBottomRequest)
    }

    static func dismantleNSView(_ nsView: NSView, coordinator: Coordinator) {
        coordinator.detach()
    }

    @MainActor
    final class Coordinator: NSObject {
        private var isPinnedToBottom: Binding<Bool>
        private var bottomResumeSlack: CGFloat
        private weak var scrollView: NSScrollView?
        private weak var documentView: NSView?
        private var isLiveScrolling = false
        private var bottomScrollScheduled = false
        private var pendingBottomTargetIsAnimated = true
        private var targetScrollOrigin: NSPoint?
        private var displayLink: CADisplayLink?
        /// Last document height handled by ``documentFrameDidChange``. AppKit
        /// can post several frame notifications for one layout pass; equal
        /// heights do not require another follow-to-bottom operation.
        private var lastDocumentHeight: CGFloat?
        /// Last token acted on. Starts at `nil` so the initial value — whatever
        /// it happens to be — is recorded rather than treated as a request.
        private var lastScrollRequest: Int?

        init(
            isPinnedToBottom: Binding<Bool>,
            bottomResumeSlack: CGFloat
        ) {
            self.isPinnedToBottom = isPinnedToBottom
            self.bottomResumeSlack = bottomResumeSlack
        }

        func update(
            isPinnedToBottom: Binding<Bool>,
            bottomResumeSlack: CGFloat
        ) {
            self.isPinnedToBottom = isPinnedToBottom
            self.bottomResumeSlack = bottomResumeSlack
        }

        func attach(to probe: NSView) {
            attachDisplayLink(to: probe)
            guard let enclosingScrollView = probe.enclosingScrollView else { return }
            var attachmentChanged = false
            if enclosingScrollView !== scrollView {
                detachScrollView()
                scrollView = enclosingScrollView
                observeScrollView(enclosingScrollView)
                attachmentChanged = true
            }
            attachmentChanged = observeDocumentViewIfNeeded() || attachmentChanged
            // Only a newly attached document has a trustworthy synchronous
            // stream baseline. On an already-mounted SwiftUI transcript,
            // `setStreaming(true)` can run before the just-appended user row
            // (and deferred markdown from the previous turn) has laid out.
            // Capturing that stale height here makes old layout work look like
            // one viewport of new answer and spuriously releases following.
            // Let the first document-frame notification establish the settled
            // baseline in that case.
            if attachmentChanged, isStreaming, hasSeenStreamingContent,
               documentHeightAtStreamStart == nil {
                documentHeightAtStreamStart = documentView?.bounds.height
            }
            // updateNSView runs for every streamed mutation. Document-frame
            // notifications own steady-state following; only a new attachment
            // needs an explicit initial anchor (#1877).
            if attachmentChanged, isPinnedToBottom.wrappedValue {
                requestScrollToBottom(animated: false)
            }
            if attachmentChanged { checkEarlierRowsAfterLayout() }
        }

        /// Scroll if the caller's token moved since we last looked.
        ///
        /// Deliberately compares rather than tests for non-zero: the token is a
        /// counter the caller owns and may wrap, reset, or start anywhere.
        func honourScrollRequest(_ token: Int) {
            defer { lastScrollRequest = token }
            guard let previous = lastScrollRequest, previous != token else { return }
            requestScrollToBottom()
        }

        func detach() {
            detachScrollView()
            displayLink?.invalidate()
            displayLink = nil
        }

        private func detachScrollView() {
            NotificationCenter.default.removeObserver(self)
            scrollView = nil
            documentView = nil
            isLiveScrolling = false
            bottomScrollScheduled = false
            pendingBottomTargetIsAnimated = true
            lastDocumentHeight = nil
            heldRow = nil
            documentHeightAtStreamStart = nil
            cancelScrollTarget()
        }

        @objc private func liveScrollWillStart(_ notification: Notification) {
            isLiveScrolling = true
            // User intent wins before the first wheel/trackpad delta, so a
            // simultaneous streamed layout cannot pull the gesture back.
            setPinned(false)
        }

        @objc private func liveScrollDidEnd(_ notification: Notification) {
            isLiveScrolling = false
            if isAtBottom { setPinned(true) }
        }

        private var earlierRows = EarlierRows()
        private var isLoadingEarlierRows = false
        /// The row being kept in place, and where its top is in the viewport.
        private var heldRow: (mark: NSView, offset: CGFloat)?
        private var holdsPositionUntil: TimeInterval = 0

        /// Rows can finish their layout over a few passes.
        private static let positionHoldDuration: TimeInterval = 1
        /// How close to the top, in viewports, earlier rows are requested.
        private static let earlierRowsDistance: CGFloat = 1.5

        func updateEarlierRows(_ rows: EarlierRows) {
            let previous = earlierRows
            earlierRows = rows
            rows.marks?.rowDidMove = { [weak self] in self?.keepPosition() }
            guard rows.firstRowID != previous.firstRowID else { return }
            isLoadingEarlierRows = false
            startHoldingPosition()
            checkEarlierRowsAfterLayout()
        }

        /// Rows that do not fill the viewport may never move or resize the
        /// document, so nothing else would ask for more.
        private func checkEarlierRowsAfterLayout() {
            guard earlierRows.available else { return }
            DispatchQueue.main.async { [weak self] in self?.loadEarlierRowsIfNeeded() }
        }

        /// Ask for earlier rows before the reader reaches the first one. Also
        /// covers a window whose rows do not fill the viewport.
        private func loadEarlierRowsIfNeeded() {
            guard earlierRows.available, !isLoadingEarlierRows,
                  let scrollView, let documentView, documentView.isFlipped else { return }
            let clipBounds = scrollView.contentView.bounds
            // A pinned transcript may not have arrived at the bottom yet.
            let top = isPinnedToBottom.wrappedValue
                ? constrainedBottomOrigin()?.y ?? clipBounds.minY
                : clipBounds.minY
            guard clipBounds.height > 0,
                  top - documentView.bounds.minY
                    < clipBounds.height * Self.earlierRowsDistance else { return }
            isLoadingEarlierRows = true
            // Out of the layout pass that brought us here.
            DispatchQueue.main.async { [weak self] in
                guard let self, self.isLoadingEarlierRows else { return }
                self.startHoldingPosition()
                self.holdVisibleRow()
                self.earlierRows.load()
            }
        }

        private func startHoldingPosition() {
            holdsPositionUntil = CACurrentMediaTime() + Self.positionHoldDuration
        }

        /// Remember where the reader is, by the first row that starts on
        /// screen. Rows above it may still be settling.
        private func holdVisibleRow() {
            heldRow = nil
            guard let scrollView, let documentView, let marks = earlierRows.marks else { return }
            let viewport = scrollView.contentView.bounds
            var above: (mark: NSView, offset: CGFloat)?
            for mark in marks.views.allObjects where mark.isDescendant(of: documentView) {
                let offset = TranscriptRowMarks.top(of: mark, in: documentView) - viewport.minY
                if (0..<viewport.height).contains(offset) {
                    if offset < heldRow?.offset ?? .infinity { heldRow = (mark, offset) }
                } else if offset < 0, offset > above?.offset ?? -.infinity {
                    above = (mark, offset)
                }
            }
            heldRow = heldRow ?? above
        }

        private var isHoldingPosition: Bool { CACurrentMediaTime() < holdsPositionUntil }

        /// The document changed: put the held row back where it was, in the
        /// same layout pass. Going by the row rather than by the change in
        /// height leaves out whatever an answer being written adds below.
        private func keepPosition() {
            guard isHoldingPosition, let scrollView else { return }
            if isPinnedToBottom.wrappedValue {
                if let bottom = constrainedBottomOrigin() { applyScroll(to: bottom) }
                return
            }
            guard let heldRow, let documentView,
                  heldRow.mark.isDescendant(of: documentView) else { return }
            let clipView = scrollView.contentView
            var target = clipView.bounds
            target.origin.y = TranscriptRowMarks.top(of: heldRow.mark, in: documentView)
                - heldRow.offset
            applyScroll(to: clipView.constrainBoundsRect(target).origin)
        }

        @objc private func boundsDidChange(_ notification: Notification) {
            defer { loadEarlierRowsIfNeeded() }
            // Our frame-driven movement emits this too; it is not user intent.
            guard !isProgrammaticScroll else { return }
            if isHoldingPosition { holdVisibleRow() }
            // SwiftUI/AppKit can also adjust the clip bounds while an older
            // Markdown row finishes layout. Those notifications have no
            // input event and must not silently disable following. Legacy
            // mouse wheels are the reason this path cannot rely only on the
            // live-scroll bracket, so keep the actual input event types as a
            // second source of user intent.
            let currentEvent = NSApplication.shared.currentEvent
            let eventType = currentEvent?.type
            let hasUnbracketedUserIntent = eventType == .scrollWheel
                || eventType == .leftMouseDragged
                || (eventType == .keyDown
                    && Self.isTranscriptScrollKey(currentEvent?.keyCode))
            // Outside a stream, no document growth is competing with the
            // gesture. Treat an off-bottom bounds change as navigation even
            // when AppKit exposes no originating event (VoiceOver and AX
            // scroll actions take this path).
            guard !isStreaming || isLiveScrolling || hasUnbracketedUserIntent else {
                if isAtBottom { setPinned(true) }
                return
            }
            if !isAtBottom {
                // Any move away from the bottom releases the pin — whether or
                // not AppKit bracketed it. A legacy mouse wheel can post bounds
                // changes with NO willStartLiveScroll/didEndLiveScroll pair, and
                // gating release on ``isLiveScrolling`` meant such a scroll never
                // paused following: the next streamed frame yanked the reader
                // straight back to the bottom.
                setPinned(false)
            } else if !isLiveScrolling {
                // Back at the bottom on an UNBRACKETED scroll: no
                // ``didEndLiveScroll`` is coming, so resume here. Deliberately
                // not done mid-gesture — ``isAtBottom`` is a slack comparison,
                // so re-pinning during a gesture would let a sub-slack gentle
                // scroll be dragged back on every event.
                setPinned(true)
            }
        }

        /// The viewport itself resized (the composer grew from one line to
        /// several, the window was resized). The document frame is unchanged,
        /// so ``documentFrameDidChange`` never fires — yet a shorter viewport
        /// means the newest content has slid out of sight while we still claim
        /// to be following it. Re-anchor.
        @objc private func clipFrameDidChange(_ notification: Notification) {
            guard isPinnedToBottom.wrappedValue else { return }
            requestScrollToBottom()
        }

        @objc private func documentFrameDidChange(_ notification: Notification) {
            guard let documentView else { return }
            let height = documentView.bounds.height
            let previousHeight = lastDocumentHeight
            lastDocumentHeight = height
            guard Self.documentHeightChanged(
                from: previousHeight, to: height
            ) else { return }
            keepPosition()
            defer { loadEarlierRowsIfNeeded() }
            guard isPinnedToBottom.wrappedValue else { return }
            if releaseIfAnswerOutgrewViewport() { return }
            requestScrollToBottom()
        }

        private var didReleaseForCurrentStream = false
        private var isStreaming = false
        private var streamingMessageID: UUID?
        private var hasSeenStreamingContent = false
        private var streamingAnswerHeight: CGFloat = 0
        private var documentHeightAtStreamStart: CGFloat?

        /// AppKit key codes for Home, Page Up, End, Page Down, Down, and Up.
        /// Ordinary typing/navigation in the composer must not look like a
        /// transcript scroll merely because layout happened in the same event.
        static func isTranscriptScrollKey(_ keyCode: UInt16?) -> Bool {
            guard let keyCode else { return false }
            return [115, 116, 119, 121, 125, 126].contains(keyCode)
        }

        func setStreaming(
            _ streaming: Bool,
            messageID: UUID? = nil,
            contentLength: Int = 0,
            answerHeight: CGFloat = 0
        ) {
            let startedNewMessage = streaming && messageID != streamingMessageID
            let changedStreamingState = streaming != isStreaming
            isStreaming = streaming

            if streaming && (changedStreamingState || startedNewMessage) {
                didReleaseForCurrentStream = false
                // The representable update that reports `streaming` can
                // precede SwiftUI's layout for the newly appended user row.
                // A newly attached document is captured in `attach`; an
                // existing one takes its baseline from its next frame change.
                documentHeightAtStreamStart = nil
                hasSeenStreamingContent = false
            } else if !streaming {
                documentHeightAtStreamStart = nil
                hasSeenStreamingContent = false
            }
            streamingMessageID = streaming ? messageID : nil
            streamingAnswerHeight = streaming ? answerHeight : 0

            // Begin measuring only once this answer has real content. Before
            // that, frame changes can only belong to the new user bubble,
            // placeholder row, or deferred layout from the previous turn.
            if streaming, contentLength > 0, !hasSeenStreamingContent {
                hasSeenStreamingContent = true
                documentHeightAtStreamStart = nil
            }
            _ = releaseIfAnswerOutgrewViewport()
        }

        private func releaseIfAnswerOutgrewViewport() -> Bool {
            guard isStreaming, hasSeenStreamingContent,
                  !didReleaseForCurrentStream else { return false }
            guard let scrollView, let documentView else { return false }
            if streamingMessageID != nil {
                guard streamingAnswerHeight > scrollView.contentView.bounds.height else {
                    return false
                }
                return releaseFollowing()
            }
            guard let startingHeight = documentHeightAtStreamStart else {
                // The first frame after a new turn also absorbs layout that
                // was queued before streaming began. It is the first reliable
                // point from which to measure this answer's own growth.
                documentHeightAtStreamStart = documentView.bounds.height
                return false
            }
            let viewportHeight = scrollView.contentView.bounds.height
            guard Self.answerOutgrewViewport(
                documentHeight: documentView.bounds.height,
                documentHeightAtStreamStart: startingHeight,
                viewportHeight: viewportHeight
            ) else { return false }
            return releaseFollowing()
        }

        private func releaseFollowing() -> Bool {
            didReleaseForCurrentStream = true
            cancelScrollTarget()
            if isPinnedToBottom.wrappedValue {
                isPinnedToBottom.wrappedValue = false
            }
            return true
        }

        nonisolated static func answerOutgrewViewport(
            documentHeight: CGFloat,
            documentHeightAtStreamStart: CGFloat,
            viewportHeight: CGFloat
        ) -> Bool {
            viewportHeight > 0
                && documentHeight - documentHeightAtStreamStart > viewportHeight
        }

        /// Frame notifications also cover unchanged-size layout passes. Only
        /// a meaningful height change can move the transcript's trailing edge;
        /// filtering the rest prevents scroll scheduling from becoming part of
        /// the normal streaming redraw loop.
        nonisolated static func documentHeightChanged(
            from previous: CGFloat?, to current: CGFloat, tolerance: CGFloat = 0.5
        ) -> Bool {
            guard let previous else { return true }
            return abs(previous - current) > tolerance
        }

        private func observeScrollView(_ scrollView: NSScrollView) {
            scrollView.contentView.postsBoundsChangedNotifications = true
            scrollView.contentView.postsFrameChangedNotifications = true
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(clipFrameDidChange(_:)),
                name: NSView.frameDidChangeNotification,
                object: scrollView.contentView
            )
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(boundsDidChange(_:)),
                name: NSView.boundsDidChangeNotification,
                object: scrollView.contentView
            )
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(liveScrollWillStart(_:)),
                name: NSScrollView.willStartLiveScrollNotification,
                object: scrollView
            )
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(liveScrollDidEnd(_:)),
                name: NSScrollView.didEndLiveScrollNotification,
                object: scrollView
            )
        }

        @discardableResult
        private func observeDocumentViewIfNeeded() -> Bool {
            guard let nextDocumentView = scrollView?.documentView else { return false }
            guard nextDocumentView !== documentView else { return false }

            if let documentView {
                NotificationCenter.default.removeObserver(
                    self,
                    name: NSView.frameDidChangeNotification,
                    object: documentView
                )
            }
            documentView = nextDocumentView
            lastDocumentHeight = nextDocumentView.bounds.height
            nextDocumentView.postsFrameChangedNotifications = true
            NotificationCenter.default.addObserver(
                self,
                selector: #selector(documentFrameDidChange(_:)),
                name: NSView.frameDidChangeNotification,
                object: nextDocumentView
            )
            return true
        }

        private var isAtBottom: Bool {
            guard let scrollView, let documentView else { return false }
            let clipBounds = scrollView.contentView.bounds
            let distance: CGFloat
            if documentView.isFlipped {
                distance = documentView.bounds.maxY
                    + scrollView.contentInsets.bottom
                    - clipBounds.maxY
            } else {
                distance = clipBounds.minY
                    - (documentView.bounds.minY - scrollView.contentInsets.bottom)
            }
            return distance <= bottomResumeSlack
        }

        /// True while a display frame is driving the clip view, so the
        /// bounds notification it emits is not mistaken for the user moving.
        private var isProgrammaticScroll = false
        /// SwiftUI can resize the document several times for one presented
        /// frame. Collapse those notifications into one target update at the
        /// end of the run loop; the display link owns actual movement.
        private func requestScrollToBottom(animated: Bool = true) {
            if !animated { pendingBottomTargetIsAnimated = false }
            guard !bottomScrollScheduled else { return }
            bottomScrollScheduled = true
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.bottomScrollScheduled = false
                let shouldAnimate = self.pendingBottomTargetIsAnimated
                self.pendingBottomTargetIsAnimated = true
                guard self.isPinnedToBottom.wrappedValue, !self.isLiveScrolling else {
                    return
                }
                self.updateBottomTarget(animated: shouldAnimate)
            }
        }

        private func updateBottomTarget(animated: Bool) {
            guard let target = constrainedBottomOrigin() else { return }
            // A view display link only fires while the window sits on an
            // active display. In a window that is off every display there is
            // nothing to animate on — parking the target would leave the
            // transcript stranded mid-document forever — so land instantly.
            // No window at all stays on the animated path: deterministic
            // tests drive `advanceScrollFrame` directly against unhosted
            // scroll views, and a production view without a window has
            // `attach` re-anchoring it the moment one arrives.
            let window = scrollView?.window
            if !animated || (window != nil && window?.screen == nil) {
                applyScroll(to: target)
                cancelScrollTarget()
                return
            }
            targetScrollOrigin = target
            displayLink?.isPaused = false
        }

        private func constrainedBottomOrigin() -> NSPoint? {
            guard let scrollView, let documentView else { return nil }
            let clipView = scrollView.contentView
            let targetY: CGFloat
            if documentView.isFlipped {
                // SwiftUI's full-size macOS window contributes the transparent
                // titlebar safe area through contentInsets. For a short
                // transcript, zero is therefore below the natural top edge.
                targetY = max(
                    documentView.bounds.minY - scrollView.contentInsets.top,
                    documentView.bounds.maxY
                        + scrollView.contentInsets.bottom
                        - clipView.bounds.height
                )
            } else {
                targetY = documentView.bounds.minY - scrollView.contentInsets.bottom
            }
            // Clamp through AppKit rather than scrolling to the raw target.
            // `constrainBoundsRect` is the scroll view's own answer to "where
            // is this allowed to stop" — it picks up content insets and
            // elasticity, and is defensive against a target that overshoots
            // the document for any reason.
            let proposed = NSRect(
                origin: NSPoint(x: clipView.bounds.minX, y: targetY),
                size: clipView.bounds.size
            )
            return clipView.constrainBoundsRect(proposed).origin
        }

        /// Advance the current scroll target by one display frame. Internal so
        /// deterministic tests can drive the same path without a real screen.
        func advanceScrollFrame(duration: TimeInterval) {
            guard isPinnedToBottom.wrappedValue, !isLiveScrolling,
                  let target = targetScrollOrigin,
                  let scrollView else {
                cancelScrollTarget()
                return
            }
            let clipView = scrollView.contentView
            let current = clipView.bounds.origin
            let nextY = Self.nextScrollOffset(
                current: current.y,
                target: target.y,
                duration: duration
            )
            applyScroll(to: NSPoint(x: target.x, y: nextY))

            if abs(nextY - target.y) <= Self.scrollSnapTolerance {
                applyScroll(to: target)
                cancelScrollTarget()
            }
        }

        nonisolated static func nextScrollOffset(
            current: CGFloat,
            target: CGFloat,
            duration: TimeInterval,
            responseTime: TimeInterval = 0.045
        ) -> CGFloat {
            let distance = target - current
            guard abs(distance) > scrollSnapTolerance else { return target }
            let safeDuration = duration.isFinite && duration > 0
                ? min(duration, 1.0 / 15.0)
                : 1.0 / 60.0
            let progress = 1 - exp(-safeDuration / max(responseTime, 0.001))
            let next = current + distance * CGFloat(progress)
            return abs(target - next) <= scrollSnapTolerance ? target : next
        }

        private nonisolated static let scrollSnapTolerance: CGFloat = 0.5
        private nonisolated static let scrollApplicationTolerance: CGFloat = 0.01

        private func applyScroll(to origin: NSPoint) {
            guard let scrollView else { return }
            let clipView = scrollView.contentView
            guard abs(clipView.bounds.minY - origin.y) > Self.scrollApplicationTolerance
                    || abs(clipView.bounds.minX - origin.x)
                        > Self.scrollApplicationTolerance else {
                return
            }
            isProgrammaticScroll = true
            defer { isProgrammaticScroll = false }
            clipView.scroll(to: origin)
            scrollView.reflectScrolledClipView(clipView)
        }

        private func cancelScrollTarget() {
            targetScrollOrigin = nil
            displayLink?.isPaused = true
        }

        private func attachDisplayLink(to probe: NSView) {
            guard displayLink == nil else { return }
            let link = probe.displayLink(
                target: self,
                selector: #selector(displayLinkDidFire(_:))
            )
            link.isPaused = true
            link.add(to: .main, forMode: .common)
            displayLink = link
        }

        @objc private func displayLinkDidFire(_ link: CADisplayLink) {
            let duration = link.duration > 0
                ? link.duration
                : link.targetTimestamp - link.timestamp
            advanceScrollFrame(duration: duration)
        }

        private func setPinned(_ pinned: Bool) {
            if pinned != isPinnedToBottom.wrappedValue {
                isPinnedToBottom.wrappedValue = pinned
            }
            if pinned {
                requestScrollToBottom()
            } else {
                cancelScrollTarget()
            }
        }
    }
}

/// Finds the transcript's rows in the scroll view's document.
@MainActor
final class TranscriptRowMarks {
    fileprivate let views = NSHashTable<NSView>.weakObjects()
    /// Called as soon as a row has been given another place, still inside the
    /// layout pass that did it.
    fileprivate var rowDidMove: (@MainActor () -> Void)?

    fileprivate static func top(of mark: NSView, in documentView: NSView) -> CGFloat {
        mark.convert(mark.bounds, to: documentView).minY
    }
}

/// Marks the top of a transcript row. Draws nothing.
struct TranscriptRowMark: NSViewRepresentable {
    let marks: TranscriptRowMarks

    func makeNSView(context: Context) -> NSView {
        let view = MarkView()
        view.marks = marks
        marks.views.add(view)
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {}

    /// SwiftUI places a hosted view by moving the wrapper it sits in.
    private final class MarkView: NSView {
        weak var marks: TranscriptRowMarks?

        override func viewDidMoveToSuperview() {
            super.viewDidMoveToSuperview()
            NotificationCenter.default.removeObserver(self)
            guard let superview else { return }
            superview.postsFrameChangedNotifications = true
            NotificationCenter.default.addObserver(
                self, selector: #selector(wrapperDidMove),
                name: NSView.frameDidChangeNotification, object: superview
            )
        }

        @objc private func wrapperDidMove() { marks?.rowDidMove?() }
    }
}
