import AppKit
import SwiftUI

/// Always on screen above a cloud conversation.
struct CloudChatHeader: View {
    var body: some View {
        Label(
            String(localized: "Cloud conversation: sent to QuickSilver Pro and its model providers. Your other chats stay on this Mac."),
            systemImage: "cloud"
        )
        .font(RapidFont.caption)
        .foregroundStyle(.secondary)
        .padding(.horizontal, RapidTheme.Space.md)
        .padding(.vertical, RapidTheme.Space.sm)
        .frame(maxWidth: .infinity)
        .overlay(alignment: .bottom) { Divider() }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("Chat.Cloud.Header")
    }
}

/// Takes the model picker's place: the cloud models, and the way back.
struct CloudModelMenu: View {
    let models: [CloudModel]
    let selectedID: String?
    let name: String
    let onSelect: (String) -> Void
    let onUseThisMac: () -> Void

    var body: some View {
        Menu {
            ForEach(models, id: \.id) { model in
                Toggle(model.displayName, isOn: Binding(
                    get: { model.id == selectedID }, set: { _ in onSelect(model.id) }
                ))
                .accessibilityIdentifier("Chat.Cloud.Menu.Model.\(model.id)")
            }
            Divider()
            Button("New chat on this Mac", action: onUseThisMac)
                .accessibilityIdentifier("Chat.Cloud.Menu.UseThisMac")
        } label: {
            Label(name, systemImage: "cloud").font(RapidFont.secondary)
        }
        .menuStyle(.borderlessButton)
        .fixedSize()
        .accessibilityIdentifier("Chat.Cloud.ModelMenu")
    }
}

/// What a person can do about a cloud message that has no answer yet.
struct CloudNoticeCard: View {
    let model: String
    let problem: CloudChatError?
    let creditWhenStopped: Decimal?
    let account: CloudAccountModel?
    var useThisMacLabel: String = String(localized: "New chat on this Mac")
    let onRetry: () -> Void
    let onUseThisMac: () -> Void

    enum Action: Equatable { case signIn, cancelSignIn, addCredit, retry, useThisMac }

    struct Content: Equatable {
        let title: String
        var detail: String?
        let actions: [Action]
    }

    static func content(
        for problem: CloudChatError?, state: CloudAccountModel.State?, creditWhenStopped: Decimal? = nil,
        model: String = ""
    ) -> Content {
        guard let state else {
            return Content(title: String(localized: "Cloud answers are turned off."), actions: [.useThisMac])
        }
        var credit: CloudAccount.Credit?
        if case .signedIn(let account) = state { credit = account.credit }
        // Credit is added to an account, so without one signing in comes first.
        let needsAccount = credit == nil && (problem == .outOfCredit || problem == .needsAddedCredit)
        switch needsAccount ? .signIn : problem {
        case .signIn where state == .waiting:
            return Content(
                title: String(localized: "Finish signing in in your browser"),
                detail: needsAccount ? nil : String(localized: "Your message is sent as soon as this Mac is connected."),
                actions: [.signIn, .cancelSignIn]
            )
        case .signIn:
            return Content(
                title: String(localized: "Sign in to use \(model)"),
                detail: String(localized: "Signing up is free. Cloud models use credit."),
                actions: [.signIn, .useThisMac]
            )
        case .outOfCredit where (credit?.availableUSD ?? 0) > (creditWhenStopped ?? 0):
            return Content(title: String(localized: "Your account has credit again."), actions: [.retry])
        case .outOfCredit:
            let onlyHadFreeCredit = credit.map { !$0.hasPaid && $0.trialWithheldReason == nil } ?? false
            return Content(
                title: onlyHadFreeCredit
                    ? String(localized: "Your free credit is used up") : String(localized: "You're out of credit"),
                detail: credit.flatMap(trialNote)
                    ?? String(localized: "Add credit to keep using cloud models. Models on this Mac stay free."),
                actions: [.addCredit, .retry, .useThisMac]
            )
        case .needsAddedCredit:
            return Content(
                title: String(localized: "Add credit to use \(model)"),
                detail: String(localized: "Your free credit works with some of the other cloud models."),
                actions: [.addCredit, .retry, .useThisMac]
            )
        case .busy:
            return Content(title: String(localized: "\(model) is busy right now."), actions: [.retry])
        case .temporary:
            return Content(title: String(localized: "The cloud couldn't be reached."), actions: [.retry, .useThisMac])
        case .modelUnavailable:
            return Content(
                title: String(localized: "\(model) isn't available for your account."),
                detail: String(localized: "Choose another cloud model below, then try again."),
                actions: [.retry, .useThisMac]
            )
        case .notAvailableYet:
            return Content(title: String(localized: "Cloud answers aren't available yet."), actions: [.useThisMac])
        case .failed(code: "clock_skew"):
            return Content(
                title: String(localized: "This Mac's clock looks wrong."),
                detail: String(localized: "Turn on automatic date and time in System Settings, then try again."),
                actions: [.retry]
            )
        case .failed(let code):
            return Content(
                title: String(localized: "The cloud couldn't answer this message."),
                detail: String(localized: "Reason: \(code)"), actions: [.retry, .useThisMac]
            )
        case .turnedOff, nil:
            return Content(title: String(localized: "This message has no answer yet."), actions: [.retry, .useThisMac])
        }
    }

    /// A new account that expected free credit is told why there is none.
    static func trialNote(for credit: CloudAccount.Credit) -> String? {
        guard !credit.hasPaid else { return nil }
        switch credit.trialWithheldReason {
        case nil: return nil
        case "already_used": return String(localized: "The free trial credit was already used.")
        case "domain": return String(localized: "This email provider doesn't get free trial credit.")
        case "ip_limit": return String(localized: "Too many trials came from this network, so this account got no free credit.")
        default: return String(localized: "This account didn't get free trial credit.")
        }
    }

    var body: some View {
        let content = Self.content(for: problem, state: account?.isOff == false ? account?.state : nil, creditWhenStopped: creditWhenStopped, model: model)
        VStack(alignment: .leading, spacing: RapidTheme.Space.sm) {
            Text(content.title).font(RapidFont.bodyEmphasis)
            if let detail = content.detail {
                Text(detail).font(RapidFont.secondary).foregroundStyle(.secondary)
            }
            HStack(spacing: RapidTheme.Space.sm) {
                ForEach(Array(content.actions.enumerated()), id: \.offset) { index, action in
                    button(for: action, isFirst: index == 0)
                }
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(RapidTheme.Space.md)
        .background(RapidTheme.surfaceRaised, in: RoundedRectangle(cornerRadius: RapidTheme.Radius.input))
        .overlay {
            RoundedRectangle(cornerRadius: RapidTheme.Radius.input).strokeBorder(RapidTheme.hairlineStrong)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("Chat.Cloud.Card")
        .onChange(of: content.title, initial: true) { _, title in VoiceOverAnnouncer.announce(title) }
    }

    @ViewBuilder
    private func button(for action: Action, isFirst: Bool) -> some View {
        let label = switch action {
        case .signIn: account?.state == .waiting ? String(localized: "Open the page again") : String(localized: "Sign in")
        case .cancelSignIn: String(localized: "Cancel")
        case .addCredit: String(localized: "Add credit")
        case .retry: String(localized: "Try again")
        case .useThisMac: useThisMacLabel
        }
        let button = Button(label) { perform(action) }
            .accessibilityIdentifier("Chat.Cloud.Card.\(action)")
            .fixedSize()
        if isFirst {
            button.buttonStyle(RapidPrimaryButtonStyle(height: RapidTheme.ControlHeight.small))
        } else {
            button.buttonStyle(RapidSecondaryButtonStyle(height: RapidTheme.ControlHeight.small))
        }
    }

    private func perform(_ action: Action) {
        switch action {
        case .signIn: account?.signIn()
        case .cancelSignIn: account?.cancelSignIn()
        case .addCredit: NSWorkspace.shared.open(CloudAccountModel.topUpPage(for: account?.account))
        case .retry: onRetry()
        case .useThisMac: onUseThisMac()
        }
    }
}
