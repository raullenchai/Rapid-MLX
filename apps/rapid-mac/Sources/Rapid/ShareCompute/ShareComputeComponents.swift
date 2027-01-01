import SwiftUI

// MARK: - Tabs

/// The two top-level surfaces, each answering a different user question.
enum ShareComputeTab: String, CaseIterable, Identifiable, Hashable {
    case share
    /// Was `myContribution`. Renamed with the API-aligned redesign: the tab
    /// answers "what do I earn?", and what QuickSilver pays is API credits.
    case credits
    var id: String { rawValue }

    var title: String {
        switch self {
        case .share: return String(localized: "Share")
        case .credits: return String(localized: "Credits")
        }
    }

    /// Announced by VoiceOver after the tab name, so the purpose of each
    /// surface is available without reading the whole page.
    var accessibilityHint: String {
        switch self {
        case .share: return String(localized: "What can I serve right now?")
        case .credits: return String(localized: "What have I earned?")
        }
    }

    /// The tab a GUI harness asked the module to open on.
    ///
    /// Same contract and same gate as
    /// ``SidebarSection/harnessRequested(environment:)``: inert unless
    /// ``RAPID_GUI_GOLDEN_MODE`` is set, so a normal launch always opens on
    /// Share.
    static func harnessRequested(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ShareComputeTab? {
        guard environment["RAPID_GUI_GOLDEN_MODE"] == "1",
              let name = environment["RAPID_GUI_SHARE_COMPUTE_TAB"] else { return nil }
        return ShareComputeTab(rawValue: name)
    }
}

/// The underlined tab strip.
///
/// Deliberately NOT ``.pickerStyle(.segmented)``, which is what Community
/// Benchmark uses: Paper draws a 36pt row of two equal-width labels over a
/// single hairline, with a 2pt amber rule under the selected one. A segmented
/// control's filled track reads as a heavier control than the page needs and
/// changes width with its longest label, which would let the strip shift
/// between tabs — the handoff forbids exactly that.
///
/// The fixed 360pt width is Paper's, and it is what keeps the strip identical
/// on both surfaces.
struct ShareComputeTabBar: View {
    @Binding var selection: ShareComputeTab

    /// Paper's width. Below it the bar fills whatever it is given so the
    /// narrow layout keeps both tabs rather than truncating one.
    static let preferredWidth: CGFloat = 360
    private static let height: CGFloat = 36

    @Namespace private var underline

    var body: some View {
        HStack(spacing: 0) {
            ForEach(ShareComputeTab.allCases) { tab in
                segment(tab)
            }
        }
        .frame(maxWidth: Self.preferredWidth)
        .overlay(alignment: .bottom) {
            Rectangle()
                .fill(RapidTheme.hairline)
                .frame(height: 1)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("ShareCompute.Tabs")
    }

    private func segment(_ tab: ShareComputeTab) -> some View {
        let isSelected = selection == tab
        return Button {
            selection = tab
        } label: {
            Text(tab.title)
                .font(.rapid(size: 12, weight: isSelected ? .bold : .medium))
                .foregroundStyle(
                    isSelected ? RapidTheme.textPrimary : RapidTheme.textSecondary
                )
                .frame(maxWidth: .infinity)
                .frame(height: UIFontSettings.shared.scaled(Self.height))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .overlay(alignment: .bottom) {
            // Drawn above the strip's own hairline so the selected rule wins
            // where they overlap.
            if isSelected {
                Rectangle()
                    .fill(RapidTheme.brandPrimary)
                    .frame(height: 2)
                    .matchedGeometryEffect(id: "underline", in: underline)
            }
        }
        .accessibilityAddTraits(isSelected ? [.isSelected, .isButton] : .isButton)
        .accessibilityLabel(tab.title)
        .accessibilityHint(tab.accessibilityHint)
        .accessibilityIdentifier("ShareCompute.Tab.\(tab.rawValue)")
    }
}

// MARK: - Workbench chrome

/// An all-caps eyebrow. Tracked open, because small caps set solid read as a
/// single word.
struct ShareComputeEyebrow: View {
    let text: String
    var tone: Color = RapidTheme.brandPrimary
    var size: CGFloat = 10

    var body: some View {
        Text(text.uppercased())
            .font(.rapid(size: size, weight: .bold))
            .tracking(0.06 * size)
            .foregroundStyle(tone)
            .accessibilityLabel(text)
    }
}
