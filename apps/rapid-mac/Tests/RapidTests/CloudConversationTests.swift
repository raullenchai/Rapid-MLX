import Foundation
import Testing
@testable import Rapid

@Suite("Cloud conversations")
@MainActor
struct CloudConversationTests {
    @MainActor
    final class Answers: CloudAnswering {
        enum Reply { case text(String, finish: String), calls([ToolCall]), partial(String, CloudChatError), refuse(CloudChatError) }
        var replies: [Reply]
        private(set) var sent: [[CloudChatClient.Turn]] = []
        private(set) var models: [String] = []
        private(set) var tools: [CloudChatClient.Tools] = []
        private(set) var dates: [String] = []

        init(_ replies: [Reply]) { self.replies = replies }

        func send(
            _ turns: [CloudChatClient.Turn], tools: CloudChatClient.Tools, model: CloudModel,
            onEvent: @escaping @MainActor (ChatStreamClient.Event) -> Void
        ) async throws {
            #expect(turns.first?.role == "system")
            dates.append(turns.first?.content ?? "")
            sent.append(Array(turns.dropFirst()))
            self.tools.append(tools)
            models.append(model.id)
            switch replies.removeFirst() {
            case .text(let text, let finish):
                onEvent(.content(text))
                onEvent(.finished(reason: finish))
            case .calls(let calls):
                onEvent(.toolCalls(calls))
                onEvent(.finished(reason: "tool_calls"))
            case .partial(let text, let error):
                onEvent(.content(text))
                throw error
            case .refuse(let error): throw error
            }
        }
    }

    private let store = CloudDeviceKeyStore(keychain: InMemoryKeychain())

    private func account(
        _ answers: [Result<CloudAccount, CloudAccountError>], connected: Bool = true
    ) throws -> CloudAccountModel {
        if connected { _ = try store.existingOrNew() }
        return CloudAccountModel(
            store: store,
            makeClient: { _ in CloudAccountModelTests.Service(answers) },
            openPage: { _ in }, pause: { _ in throw CancellationError() }
        )
    }

    private func chat(
        _ account: CloudAccountModel?, _ answers: Answers, tools: any ToolRegistry = EmptyToolRegistry()
    ) -> ChatViewModel {
        ChatViewModel(
            tools: tools, toolDefaults: UserDefaults(suiteName: "cloud-tools-\(UUID().uuidString)") ?? .standard,
            persistsConversations: false, cloudAccount: account, cloudAnswers: answers
        )
    }

    @MainActor
    private final class Kit: ToolRegistry {
        var ran: [String] = []
        var whileRunning: (@MainActor () async -> Void)?
        let definitions = ["weather", "web_search", "read_document"].map {
            ToolDefinition(name: $0, description: "d", parameters: .object(["type": .string("object")]))
        }
        func run(_ call: ToolCall) async -> ToolCallResult {
            ran.append(call.function.name)
            await whileRunning?()
            return ToolCallResult(toolCallID: call.id, content: "found \(call.id)")
        }
    }

    private func call(_ id: String, _ name: String = "weather") -> ToolCall { .init(id: id, name: name, arguments: "{}") }

    @Test("A cloud model can have this Mac look things up, and pays for what it found once")
    func usesTools() async throws {
        let kit = Kit()
        let cloud = Answers([
            .calls([call("a"), call("b", "read_document")]), .text("Dry", finish: "stop"), .text("Yes", finish: "stop"),
        ])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud, tools: kit)
        chat.startCloudConversation()
        chat.send("Rain?", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(kit.ran == ["weather"]) // never a document, even when asked for
        #expect(cloud.tools.allSatisfy { $0.definitions.map(\.function.name) == ["weather", "web_search"] && $0.mayCall })
        #expect(cloud.dates.allSatisfy { $0.contains("Today is") })
        #expect(cloud.sent[1].map(\.role) == ["user", "assistant", "tool", "tool"])
        #expect(cloud.sent[1][1].content == nil && cloud.sent[1][1].toolCalls?.map(\.id) == ["a", "b"])
        #expect(cloud.sent[1][2] == .init(role: "tool", content: "found a", toolCallID: "a"))
        #expect(chat.messages.map(\.role) == [.user, .assistant, .tool, .tool, .assistant])
        #expect(chat.messages.last?.content == "Dry" && !chat.isStreaming && chat.cloudProblem == nil)

        chat.send("Sure?", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(cloud.sent[2] == [turn("user", "Rain?"), turn("assistant", "Dry"), turn("user", "Sure?")])
    }

    @Test("A model that never stops asking is told to answer, then ends")
    func toolLimit() async throws {
        let kit = Kit()
        let many = (0...ChatViewModel.maxCloudToolCalls).map { call("c\($0)") }
        let cloud = Answers([.calls(many), .calls([call("z")])])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud, tools: kit)
        chat.startCloudConversation()
        chat.send("Rain?", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(kit.ran.count == ChatViewModel.maxCloudToolCalls)
        #expect(cloud.sent[1].filter { $0.role == "tool" }.count == many.count)
        #expect(cloud.tools.map(\.mayCall) == [true, false])
        #expect(chat.cloudProblem == .failed(code: "tool_limit") && !chat.isStreaming)
        #expect(chat.messages.map(\.content) == ["Rain?"])
    }

    @Test("When the answer after a lookup is refused, the message waits and asks anew")
    func refusedAfterTools() async throws {
        let cloud = Answers([.calls([call("a")]), .refuse(.busy), .text("Dry", finish: "stop")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud, tools: Kit())
        chat.startCloudConversation()
        chat.send("Rain?", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == .busy && chat.messages.map(\.content) == ["Rain?"])
        chat.answerCloudMessageAgain()
        await chat._testingWaitForCurrentTurn()
        #expect(cloud.sent[2] == [turn("user", "Rain?")])
        #expect(chat.messages.map(\.content) == ["Rain?", "Dry"])
    }

    @Test("Stop, or another account, during a lookup sends nothing more", arguments: [true, false])
    func interruptedLookup(stops: Bool) async throws {
        let kit = Kit()
        let cloud = Answers([.calls([call("a")])])
        let account = try account([.success(CloudAccountModelTests.account())])
        let chat = chat(account, cloud, tools: kit)
        kit.whileRunning = {
            if stops { chat.stop() } else {
                await account.signOut()
                account.signIn()
                await account.refresh()
            }
        }
        chat.startCloudConversation()
        chat.send("Rain?", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(cloud.sent.count == 1 && !chat.isStreaming)
        #expect(chat.cloudProblem == (stops ? nil : .temporary))
        #expect(chat.messages.last?.toolCalls == nil && !chat.messages.contains { $0.role == .tool })
    }

    @Test("A tool turned off in Settings is not offered")
    func toolTurnedOff() async throws {
        let cloud = Answers([.text("Hello", finish: "stop")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud, tools: Kit())
        chat.setToolEnabled("web_search", false)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(cloud.tools.first?.definitions.map(\.function.name) == ["weather"])
    }

    private func turn(_ role: String, _ content: String) -> CloudChatClient.Turn {
        .init(role: role, content: content)
    }

    @Test("A cloud conversation is answered by the cloud with its own text only")
    func answers() async throws {
        let cloud = Answers([.text("Hello", finish: "stop"), .text("Sure", finish: "length")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.setConversationInstructions("Private note")
        chat.send("Hi", alias: "local-model")
        await chat._testingWaitForCurrentTurn()
        chat.send("More", alias: "local-model")
        await chat._testingWaitForCurrentTurn()

        #expect(cloud.sent == [
            [turn("user", "Hi")],
            [turn("user", "Hi"), turn("assistant", "Hello"), turn("user", "More")],
        ])
        #expect(chat.messages.map(\.content) == ["Hi", "Hello", "More", "Sure"])
        #expect(chat.messages.last?.contentTruncated == true)
        #expect(chat.cloudProblem == nil && !chat.isStreaming)
        #expect(chat.conversations.first?.cloudModel == "gpt-6-luna")
        #expect(chat.conversations.first?.backend == nil)
    }

    @Test("A message sent before signing in waits, then goes out once")
    func signIn() async throws {
        let cloud = Answers([.text("Hello", finish: "stop")])
        let account = try account([.success(CloudAccountModelTests.account())], connected: false)
        let chat = chat(account, cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.map(\.content) == ["Hi"])
        #expect(chat.cloudProblem == .signIn && chat.lastError == nil)
        #expect(cloud.sent.isEmpty)

        account.signIn()
        await account.refresh()
        chat.answerAfterSignIn()
        await chat._testingWaitForCurrentTurn()
        chat.answerAfterSignIn()
        #expect(chat.messages.map(\.content) == ["Hi", "Hello"])
        #expect(cloud.sent.count == 1 && chat.cloudProblem == nil)
    }

    @Test("Signing in never sends a message from another conversation")
    func signInElsewhere() async throws {
        let cloud = Answers([])
        let account = try account([.success(CloudAccountModelTests.account())], connected: false)
        let chat = chat(account, cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        chat.startCloudConversation()
        account.signIn()
        await account.refresh()
        chat.answerAfterSignIn()
        #expect(!chat.isStreaming && cloud.sent.isEmpty && chat.cloudProblem == nil)
    }

    @Test("A message waiting for one account is not sent under the next one", arguments: [true, false])
    func accountChangedWhileWaiting(nextIsAlreadyIn: Bool) async throws {
        final class Slow: CloudAccountServing, @unchecked Sendable {
            var whileAsked: (@MainActor () async -> Void)?
            func account() async throws -> CloudAccount {
                if let change = whileAsked { whileAsked = nil; await change() }
                return try await CloudAccountModelTests.account()
            }
            func credential() async throws -> CloudCredential { throw CloudAccountError.offline }
            func disconnect() async throws {}
        }
        _ = try store.existingOrNew()
        let service = Slow()
        let account = CloudAccountModel(
            store: store, makeClient: { _ in service }, openPage: { _ in }, pause: { _ in throw CancellationError() }
        )
        service.whileAsked = {
            await account.signOut()
            guard nextIsAlreadyIn else { return }
            account.signIn()
            await account.refresh()
        }
        let cloud = Answers([.text("Hello", finish: "stop")])
        let chat = chat(account, cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        if !nextIsAlreadyIn {
            account.signIn()
            await account.refresh()
        }
        chat.answerAfterSignIn()
        #expect(account.account != nil && cloud.sent.isEmpty && !chat.isStreaming)
        #expect(chat.cloudProblem == .temporary && chat.messages.map(\.content) == ["Hi"])
    }

    @Test("Signing in never pays again for an answered message")
    func deletedWhileSignedOut() async throws {
        let cloud = Answers([.text("First", finish: "stop"), .refuse(.signIn)])
        let account = try account([.success(CloudAccountModelTests.account()), .failure(.notConnected)])
        let chat = chat(account, cloud)
        chat.startCloudConversation()
        chat.send("A", alias: "")
        await chat._testingWaitForCurrentTurn()
        chat.send("B", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == .signIn)
        #expect(chat.deleteMessage(id: try #require(chat.messages.last).id))
        #expect(!chat.cloudMessageIsUnanswered)
        chat.answerAfterSignIn()
        #expect(!chat.isStreaming && cloud.sent.count == 2)
        #expect(chat.messages.map(\.content) == ["A", "First"])
    }

    @Test("A refused key on a Mac that is still connected can be tried again")
    func refusedWhileConnected() async throws {
        let cloud = Answers([.refuse(.signIn), .text("Hello", finish: "stop")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == .temporary)
        chat.answerCloudMessageAgain()
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.map(\.content) == ["Hi", "Hello"])
    }

    @Test("Moving to the cloud takes the draft, and sends it only if Send was pressed")
    func moving() async throws {
        let cloud = Answers([.text("Hello", finish: "stop")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.composerDraft = "Only typed"
        chat.continueInCloud()
        #expect(chat.isCloudChat && chat.composerDraft == "Only typed" && chat.messages.isEmpty)

        chat.newConversation()
        chat.composerDraft = "Sent"
        chat.startAndSendIntent.begin(
            conversationID: chat.activeConversationID, alias: "local-model", wait: .download
        )
        chat.continueInCloud()
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.map(\.content) == ["Sent", "Hello"])
        #expect(chat.composerDraft.isEmpty && chat.startAndSendIntent.pending == nil)
        chat.continueOnThisMac()
        #expect(!chat.isCloudChat && chat.composerDraft.isEmpty)
    }

    @Test("Every offered cloud model can be picked, and changed within the conversation")
    func choosingAModel() async throws {
        let cloud = Answers([.text("One", finish: "stop"), .text("Two", finish: "stop")])
        let json = #"""
        {"email":"a@example.com","device":{"id":"d","name":"Mac"},
         "credit":{"available_usd":"1","has_paid":true},
         "models":[{"id":"gpt-6-luna","display_name":"GPT-6 Luna","default":true},{"id":"new","display_name":"New One"}],
         "links":{"top_up":"https://quicksilverpro.io/t","manage":"https://quicksilverpro.io/m"}}
        """#
        let connected = try JSONDecoder().decode(CloudAccount.self, from: Data(json.utf8))
        let account = try account([.success(connected)])
        let chat = chat(account, cloud)
        #expect(chat.cloudModels == CloudModel.builtIn && chat.cloudModels.filter(\.isDefault).map(\.id) == [CloudModel.standardID])
        chat.changeCloudModel(to: "new")
        #expect(!chat.isCloudChat)

        chat.continueInCloud(model: "claude-haiku-5-5")
        #expect(chat.cloudModelName == "Claude Haiku 5.5")
        await account.refresh()
        #expect(chat.cloudModels.map(\.id) == ["gpt-6-luna", "new"])

        // The account lacks the picked model: nothing goes to another one.
        chat.send("A", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == .modelUnavailable && cloud.sent.isEmpty)

        chat.changeCloudModel(to: "new")
        #expect(chat.cloudModelName == "New One")
        chat.answerCloudMessageAgain()
        await chat._testingWaitForCurrentTurn()
        chat.changeCloudModel(to: "gpt-6-luna")
        chat.send("B", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(cloud.models == ["new", "gpt-6-luna"])
    }

    @Test("Moving to the cloud never overwrites another draft", arguments: ["", "New chat text"])
    func movingKeepsDrafts(waiting: String) async throws {
        let cloud = Answers([.text("Hello", finish: "stop")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        let saved = chat.activeConversationID
        chat.newConversation()
        chat.composerDraft = waiting
        chat.selectConversation(saved)
        chat.composerDraft = "Saved chat text"

        chat.continueInCloud()
        #expect(chat.composerDraft == (waiting.isEmpty ? "Saved chat text" : waiting))
        chat.selectConversation(saved)
        #expect(chat.composerDraft == (waiting.isEmpty ? "" : "Saved chat text"))
    }

    @Test("An unanswered message comes back to this Mac as a draft")
    func back() async throws {
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), Answers([.refuse(.outOfCredit)]))
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        chat.continueOnThisMac()
        #expect(!chat.isCloudChat && chat.messages.isEmpty && chat.composerDraft == "Hi")
    }

    @Test("The card offers what helps", arguments: [
        (CloudChatError.outOfCredit, "0", "null", [CloudNoticeCard.Action.addCredit, .retry, .useThisMac]),
        (.needsAddedCredit, "0.05", "null", [.addCredit, .retry, .useThisMac]),
        (.busy, "1", "null", [.retry]), (.temporary, "1", "null", [.retry, .useThisMac]),
        (.modelUnavailable, "1", "null", [.retry, .useThisMac]), (.notAvailableYet, "1", "null", [.useThisMac]),
        (.failed(code: "clock_skew"), "1", "null", [.retry]), (.failed(code: "x"), "1", "null", [.retry, .useThisMac]),
    ])
    func card(problem: CloudChatError, credit: String, reason: String, actions: [CloudNoticeCard.Action]) throws {
        let state = CloudAccountModel.State.signedIn(try CloudAccountModelTests.account(credit: credit, trialReason: reason))
        #expect(CloudNoticeCard.content(for: problem, state: state).actions == actions)
    }

    @Test("Credit counts as added only when there is more than at the refusal")
    func creditAdded() async throws {
        func state(_ credit: String) throws -> CloudAccountModel.State {
            .signedIn(try CloudAccountModelTests.account(credit: credit))
        }
        let left = try #require(Decimal(string: "0.001"))
        func actions(_ credit: String) throws -> [CloudNoticeCard.Action] {
            CloudNoticeCard.content(for: .outOfCredit, state: try state(credit), creditWhenStopped: left).actions
        }
        #expect(try actions("0.001") == [.addCredit, .retry, .useThisMac])
        #expect(try actions("5") == [.retry])

        // The balance is read again at the refusal, not remembered from sign-in.
        let account = try account([
            .success(CloudAccountModelTests.account(credit: "0.05")),
            .success(CloudAccountModelTests.account(credit: "0.001")),
        ])
        let chat = chat(account, Answers([.refuse(.outOfCredit)]))
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == .outOfCredit && chat.cloudCreditWhenStopped == left)
    }

    @Test("Turning the cloud off sends nothing, keeps the sign-in and is remembered")
    func turnedOff() async throws {
        let defaults = try #require(UserDefaults(suiteName: "cloud-off-\(UUID().uuidString)"))
        _ = try store.existingOrNew()
        let service = CloudAccountModelTests.Service([.success(try CloudAccountModelTests.account())])
        var opened: [URL] = []
        func model() -> CloudAccountModel {
            CloudAccountModel(store: store, makeClient: { _ in service }, openPage: { opened.append($0) }, defaults: defaults)
        }
        let account = model()
        await account.refresh()
        #expect(QuickstartView.offersAccount(account, isCached: false) == false)
        account.isOff = true
        account.signIn()
        #expect(opened.isEmpty)
        let cloud = Answers([.text("Hello", finish: "stop")])
        let chat = chat(account, cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        await account.refresh()
        await #expect(throws: CloudAccountError.notAvailableYet) { try await account.inferenceCredential() }
        #expect(chat.cloudProblem == .turnedOff && cloud.sent.isEmpty && service.log == ["me"])
        #expect(account.account != nil && model().isOff)
        #expect(CloudNoticeCard.content(for: .turnedOff, state: .signedOut).actions == [.retry, .useThisMac])

        account.isOff = false
        chat.answerCloudMessageAgain()
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.last?.content == "Hello" && !model().isOff)
    }

    @Test("A message still waiting for its key is not sent once the cloud is off")
    func turnedOffWhileSending() async throws {
        final class Slow: CloudAccountServing, @unchecked Sendable {
            var whileAsked: @MainActor () -> Void = {}
            func account() async throws -> CloudAccount { try await CloudAccountModelTests.account() }
            func credential() async throws -> CloudCredential {
                await whileAsked()
                return CloudCredential(apiKey: "k", baseURL: URL(string: "https://quicksilverpro.io/v1")!)
            }
            func disconnect() async throws {}
        }
        let defaults = try #require(UserDefaults(suiteName: "cloud-off-\(UUID().uuidString)"))
        _ = try store.existingOrNew()
        let service = Slow()
        let account = CloudAccountModel(store: store, makeClient: { _ in service }, openPage: { _ in }, defaults: defaults)
        await account.refresh()
        _ = try await account.inferenceCredential(for: account.identity)
        service.whileAsked = { account.isOff = true }
        await #expect(throws: CloudAccountError.notConnected) {
            try await account.inferenceCredential(renewing: true, for: account.identity)
        }
        #expect(account.account != nil)
    }

    @Test("Setup offers an account only where the cloud saves a wait")
    func accountPage() throws {
        let account = try account([.failure(.notConnected)], connected: false)
        #expect(QuickstartView.offersAccount(account, isCached: false))
        #expect(!QuickstartView.offersAccount(account, isCached: true))
        #expect(!QuickstartView.offersAccount(nil, isCached: false))
    }

    @Test("Settings names the credit left and what stops a sign-in")
    func settings() throws {
        let us = Locale(identifier: "en_US")
        #expect(CloudSettingsPanel.amount(try #require(Decimal(string: "0.05")), locale: us) == "$0.05")
        #expect(CloudSettingsPanel.amount(0, locale: us) == "$0.00")
        #expect(CloudSettingsPanel.amount(try #require(Decimal(string: "0.004")), locale: us).contains("$0.01"))
        #expect(CloudSettingsPanel.reason(nil) == nil && CloudSettingsPanel.reason(.revoked) == nil)
        #expect(CloudSettingsPanel.reason(.clockIsOff) != nil)
    }

    @Test("The card knows about sign-in, a switched-off cloud and a missing trial")
    func cardStates() throws {
        #expect(CloudNoticeCard.content(for: .signIn, state: .signedOut).actions == [.signIn, .useThisMac])
        #expect(CloudNoticeCard.content(for: .signIn, state: .waiting).actions == [.signIn, .cancelSignIn])
        #expect(CloudNoticeCard.content(for: nil, state: .signedOut).actions == [.retry, .useThisMac])
        #expect(CloudNoticeCard.content(for: .signIn, state: nil).actions == [.useThisMac])
        var notes: Set<String> = []
        for reason in ["\"already_used\"", "\"domain\"", "\"ip_limit\"", "\"new_reason\""] {
            let credit = try CloudAccountModelTests.account(credit: "0", trialReason: reason).credit
            notes.insert(try #require(CloudNoticeCard.trialNote(for: credit)))
        }
        #expect(notes.count == 4)
        #expect(CloudNoticeCard.trialNote(for: try CloudAccountModelTests.account(credit: "0").credit) == nil)
    }

    @Test("Cloud answers are offered unless the build switch removes them")
    func feature() throws {
        let defaults = try #require(UserDefaults(suiteName: "cloud-feature-\(UUID().uuidString)"))
        let account = try #require(CloudFeature.makeAccount(defaults: defaults))
        #expect(account.state == .signedOut && !account.isOff)
        #expect(CloudFeature.makeAnswers() == nil)
        defaults.set(false, forKey: CloudFeature.enabledKey)
        #expect(CloudFeature.makeAccount(defaults: defaults) == nil)
    }

    @Test("A refused message stays and can be asked again")
    func refused() async throws {
        let cloud = Answers([.refuse(.outOfCredit), .text("Hello", finish: "stop")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.map(\.content) == ["Hi"])
        #expect(chat.cloudProblem == .outOfCredit)
        chat.answerCloudMessageAgain()
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.map(\.content) == ["Hi", "Hello"])
        #expect(cloud.sent == [[turn("user", "Hi")], [turn("user", "Hi")]])
    }

    @Test("A broken answer keeps its text and is not asked again by itself")
    func interrupted() async throws {
        let cloud = Answers([.partial("Hel", .temporary)])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.last?.content == "Hel" && chat.messages.last?.status == .failed)
        #expect(chat.messages.last?.failureKind == nil && chat.cloudProblem == .temporary)
        #expect(cloud.sent.count == 1)
    }

    @Test("A failed retry keeps the earlier answer reachable")
    func failedRetry() async throws {
        let cloud = Answers([.text("First", finish: "stop"), .refuse(.busy)])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.retryAssistantMessage(id: chat.messages[1].id, alias: ""))
        await chat._testingWaitForCurrentTurn()
        let failed = try #require(chat.messages.last)
        #expect(failed.status == .failed && chat.cloudProblem == .busy)
        #expect(chat.selectBranch(at: 0, forSiblingOf: failed.id))
        #expect(chat.messages.last?.content == "First")
    }

    @Test("Account problems are told apart from being signed out", arguments: [
        (CloudAccountError.offline, CloudChatError.temporary), (.notConnected, .signIn),
        (.revoked, .signIn), (.notAvailableYet, .notAvailableYet),
    ])
    func accountProblem(problem: CloudAccountError, expected: CloudChatError) async throws {
        let cloud = Answers([])
        let chat = chat(try account([.failure(problem)]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == expected && cloud.sent.isEmpty)
    }

    @Test("Stopping keeps the message and shows no problem")
    func stopping() async throws {
        let cloud = Answers([.text("Hello", finish: "stop")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        let turn = Task { await chat._testingWaitForCurrentTurn() }
        chat.stop()
        await turn.value
        for _ in 0..<50 where chat.isStreaming { await Task.yield() }
        #expect(!chat.isStreaming && chat.cloudProblem == nil && cloud.sent.isEmpty)
        #expect(chat.messages.first?.content == "Hi")
    }

    @Test("A cloud conversation never falls back to this Mac, nor the reverse")
    func neverSwitches() async throws {
        let cloud = Answers([])
        let chat = chat(nil, cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "local-model")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == .notAvailableYet && cloud.sent.isEmpty)
        let first = chat.activeConversationID
        chat.newConversation()
        #expect(!chat.isCloudChat && chat.cloudProblem == nil)
        chat.selectConversation(first)
        #expect(chat.isCloudChat)
    }

    @Test("Attachments are refused before anything is sent")
    func attachments() throws {
        let cloud = Answers([])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "", fileAttachments: [
            try ChatFileAttachment(filename: "a.txt", kind: .txt, extractedText: "secret", sourceByteCount: 6),
        ])
        #expect(chat.messages.isEmpty && chat.lastError != nil)
    }

    @Test("The marker survives saving, and local history never carries it")
    func storage() throws {
        func conversation(_ cloud: String?) -> ChatConversation {
            ChatConversation(
                id: UUID(), title: "t", messages: [ChatMessage(role: .user, content: "Hi", status: .complete)],
                createdAt: .now, updatedAt: .now, cloudModel: cloud
            )
        }
        let saved = try JSONEncoder().encode(conversation("gpt-6-luna"))
        #expect(try JSONDecoder().decode(ChatConversation.self, from: saved).cloudModel == "gpt-6-luna")
        let local = String(decoding: try JSONEncoder().encode(conversation(nil)), as: UTF8.self)
        #expect(!local.contains("cloudModel"))
    }
}
