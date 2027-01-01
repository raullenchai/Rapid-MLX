import AppKit
import SwiftUI

/// Settings → Cloud: who is signed in, what is left, and the off switch.
struct CloudSettingsPanel: View {
    @Bindable var account: CloudAccountModel

    var body: some View {
        VStack(alignment: .leading, spacing: RapidTheme.Space.xl) {
            SectionHeader(
                String(localized: "Cloud"),
                subtitle: String(localized: "Cloud conversations are answered by QuickSilver Pro and its model providers, not by this Mac. Only conversations marked Cloud are sent, with the time, time zone and language of this Mac."),
                emphasis: .page
            )
            SettingsSection {
                Toggle(isOn: Binding(get: { !account.isOff }, set: { account.isOff = !$0 })) {
                    SettingsRowLabel(
                        title: String(localized: "Use cloud models"),
                        description: String(localized: "When off, cloud options are hidden and nothing is sent. Your cloud conversations stay readable.")
                    )
                }
                .toggleStyle(TrailingSettingsToggleStyle())
                .accessibilityIdentifier("Settings.Cloud.Toggle")
            }
            if !account.isOff {
                SettingsSection { accountRow }
            }
        }
        .task(id: account.isOff) { await account.refresh() }
    }

    @ViewBuilder
    private var accountRow: some View {
        switch account.state {
        case .signedIn(let signedIn):
            row(title: signedIn.email, detail: String(localized: "Signed in on this Mac"), id: "Email") {
                button("Sign out", id: "SignOut") { Task { await account.signOut() } }
            }
            SettingsRowDivider()
            row(
                title: String(localized: "Credit left: \(Self.amount(signedIn.credit.availableUSD))"),
                detail: CloudNoticeCard.trialNote(for: signedIn.credit), id: "Credit"
            ) {
                button("Add credit", id: "AddCredit") {
                    NSWorkspace.shared.open(CloudAccountModel.topUpPage(for: signedIn))
                }
                button("Manage account", id: "Manage") { NSWorkspace.shared.open(signedIn.links.manage) }
            }
        case .waiting:
            row(title: String(localized: "Finish signing in in your browser"), detail: nil, id: "Waiting") {
                button("Open the page again", id: "OpenAgain") { account.signIn() }
                button("Cancel", id: "Cancel") { account.cancelSignIn() }
            }
        case .signedOut:
            row(title: String(localized: "Not signed in"), detail: Self.reason(account.problem), id: "SignedOut") {
                button("Create account", id: "Create") { account.signIn(signUp: true) }
                button("Sign in", id: "SignIn") { account.signIn() }
            }
        }
    }

    private func row(
        title: String, detail: String?, id: String, @ViewBuilder actions: () -> some View
    ) -> some View {
        HStack(alignment: .center, spacing: RapidTheme.Space.sm) {
            SettingsRowLabel(title: title, description: detail)
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("Settings.Cloud.\(id)")
            Spacer(minLength: RapidTheme.Space.md)
            actions()
        }
    }

    private func button(_ title: LocalizedStringKey, id: String, action: @escaping () -> Void) -> some View {
        Button(title, action: action)
            .buttonStyle(.rapidSecondaryCompact)
            .fixedSize()
            .accessibilityIdentifier("Settings.Cloud.\(id)")
    }

    /// Never rounds a last fraction of a cent down to "nothing left".
    static func amount(_ credit: Decimal, locale: Locale = .current) -> String {
        let style = Decimal.FormatStyle.Currency(code: "USD", locale: locale).precision(.fractionLength(2))
        guard credit > 0, credit < Decimal(string: "0.01")! else { return credit.formatted(style) }
        return String(localized: "less than \(Decimal(string: "0.01")!.formatted(style))")
    }

    /// Being signed out needs no explanation; anything else that stops a
    /// sign-in does.
    static func reason(_ problem: CloudAccountError?) -> String? {
        guard let problem else { return nil }
        let reason = CloudChatError(problem)
        return reason == .signIn ? nil : CloudNoticeCard.content(for: reason, state: .signedOut).title
    }
}
