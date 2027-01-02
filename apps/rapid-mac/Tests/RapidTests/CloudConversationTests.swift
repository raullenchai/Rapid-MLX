import Foundation
import Testing
@testable import Rapid

@Suite("Cloud conversations")
@MainActor
struct CloudConversationTests {
    /// Plays the harness: each turn gets the next reply, as the app would see it.
    @MainActor
    final class Answers: ChatTurnClient {
        enum Reply { case text(String), partial(String, String), refuse(String), stopped(String) }
        var replies: [Reply]
        private(set) var sent: [ChatTurnRequest] = []
        private var cancelled = false

        init(_ replies: [Reply]) { self.replies = replies }

        func supportsCloud() async throws -> Bool { true }
        func supportsTurnTools() async throws -> Bool { true }
        func supportsFromMessage() async throws -> Bool { true }
        func createConversation(workspace: String?) async throws -> ChatWireJSON {
            #expect(workspace == nil)
            return try await conversation(id: "c")
        }
        func conversation(id: String) async throws -> ChatWireJSON {
            .object(["id": .string(id), "branch_id": .string("b"), "branches": .array([
                .object(["id": .string("b"), "revision": .integer(sent.count)]),
            ])])
        }
        func submit(_ request: ChatTurnRequest, after: Int, onEvent: @escaping ChatTurnEventHandler) async throws {
            sent.append(request)
            let n = sent.count
            var events = [#"{"type":"turn.started","message_id":"q\#(n)","branch_id":"b","model":"m","thinking":false}"#]
            func text(_ value: String) { events.append(#"{"type":"text.delta","part_id":"p","text":"\#(value)"}"#) }
            func failed(_ code: String) { events.append(#"{"type":"turn.terminal","outcome":"error","error_code":"\#(code)"}"#) }
            switch replies.removeFirst() {
            case .text(let value):
                text(value)
                events.append(#"{"type":"turn.terminal","outcome":"completed","final_message_id":"a\#(n)"}"#)
            case .partial(let value, let code): text(value); failed(code)
            case .refuse(let code): failed(code)
            case .stopped(let value):
                text(value)
                events.append(#"{"type":"turn.terminal","outcome":"cancelled"}"#)
            }
            for (index, event) in events.enumerated() {
                while event.contains("cancelled"), !cancelled { try await Task.sleep(for: .milliseconds(1)) }
                let frame = #"{"turn_id":"\#(request.turnID)","seq":\#(index + 1),"event":\#(event)}"#
                try await onEvent(JSONDecoder().decode(ChatWireEnvelope.self, from: Data(frame.utf8)))
            }
        }
        private struct Unused: Error {}
        func cancel(turnID: String) async throws -> ChatWireJSON { cancelled = true; return .object([:]) }
        func stream(turnID: String, after: Int, onEvent: @escaping ChatTurnEventHandler) async throws { throw Unused() }
        func turn(turnID: String) async throws -> ChatWireJSON { throw Unused() }
        func uploadAttachment(conversationID: String, name: String, data: Data) async throws -> String { throw Unused() }
        func respond(_ response: ChatPermissionResponse) async throws -> ChatWireJSON { throw Unused() }
        func operation(opID: String) async throws -> ChatWireJSON { throw Unused() }
        func context(_ request: ChatTurnRequest) async throws -> ChatWireContextEvent { throw Unused() }
        func compact(_ request: ChatTurnRequest, instructions: String) async throws -> ChatCompactResponse { throw Unused() }
        func undo(conversationID: String, operationID: String) async throws -> ChatWireJSON { throw Unused() }
    }

    private let store = CloudDeviceKeyStore(keychain: InMemoryKeychain())

    private func account(
        _ answers: [Result<CloudAccount, CloudAccountError>], connected: Bool = true
    ) throws -> CloudAccountModel {
        if connected { _ = try store.existingOrNew() }
        return CloudAccountModel(
            store: store,
            makeClient: { _ in CloudAccountModelTests.Service(answers, credentials: [.success(CloudAccountModelTests.key("key"))]) },
            openPage: { _ in }, pause: { _ in throw CancellationError() }
        )
    }

    private func chat(_ account: CloudAccountModel?, _ answers: Answers) -> ChatViewModel {
        ChatViewModel(ownerClientFactory: { answers }, persistsConversations: false, cloudAccount: account)
    }

    @Test("A cloud model follows the tool settings and never gets connectors")
    func toolSettings() async throws {
        let registry = try await OwnerToolSettingsTests.registry()
        let cloud = Answers([.text("Hello")])
        let chat = ChatViewModel(
            ownerClientFactory: { cloud }, tools: registry.tools, toolDefaults: registry.defaults,
            persistsConversations: false, cloudAccount: try account([.success(CloudAccountModelTests.account())])
        )
        chat.setToolEnabled("weather", false)
        #expect(!registry.tools.mcp.definitions.isEmpty)
        chat.startCloudConversation()
        chat.send("Hi", alias: "local-model")
        await chat._testingWaitForCurrentTurn()
        let request = try #require(cloud.sent.first)
        #expect(request.disabledTools == ["weather"])
        #expect(request.askBeforeFetch == true)
        #expect(request.connectorTools == nil)
        #expect(request.approvedConnectorTools == nil)
    }

    @Test("A cloud conversation is answered by the cloud with its own text only")
    func answers() async throws {
        let cloud = Answers([.text("Hello"), .text("Sure")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.setConversationInstructions("Private note")
        chat.send("Hi", alias: "local-model")
        await chat._testingWaitForCurrentTurn()
        chat.send("More", alias: "local-model")
        await chat._testingWaitForCurrentTurn()

        #expect(cloud.sent.map(\.text) == ["Hi", "More"])
        #expect(cloud.sent.map(\.fromMessageID) == [nil, "a1"])
        let sent = try #require(cloud.sent.last)
        #expect(sent.inferenceURL == "https://api.example/v1" && sent.inferenceAPIKey == "key")
        #expect(sent.model == "gpt-6-luna" && sent.maxTokens == 4096 && sent.reasoningEffort == "none")
        #expect(sent.instructions == nil && sent.earlier == nil && sent.localSearch == nil)
        #expect(chat.messages.map(\.content) == ["Hi", "Hello", "More", "Sure"])
        #expect(chat.cloudProblem == nil && !chat.isStreaming)
        #expect(chat.conversations.first?.cloudModel == "gpt-6-luna")
        #expect(chat.conversations.first?.backend == .ownerV1)
    }

    @Test("Leaving or deleting a chat right after sending is safe", arguments: [true, false])
    func leftAtOnce(deletes: Bool) async throws {
        let cloud = Answers([.text("Hello"), .text("Again")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        // Nothing of the answer has started yet when the chat goes away.
        chat.send("Hi", alias: "local-model")
        if deletes { chat.deleteConversation(chat.activeConversationID) } else { chat.newConversation() }
        #expect(chat.messages.isEmpty)
        for _ in 0..<20 { try await Task.sleep(for: .milliseconds(5)) }
        #expect(cloud.sent.isEmpty)
        #expect(chat.messages.isEmpty)
        #expect(!chat.isStreaming)
        // The next chat works as usual.
        chat.startCloudConversation()
        chat.send("Still there?", alias: "local-model")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.last?.content == "Hello")
    }

    @Test("A message sent before signing in waits, then goes out once")
    func signIn() async throws {
        let cloud = Answers([.text("Hello")])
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

    @Test("A message waiting for one account is not sent under the next one", arguments: [true, false], ["account", "key", "check after a refusal"])
    func accountChangedWhileWaiting(nextIsAlreadyIn: Bool, during: String) async throws {
        final class Slow: CloudAccountServing, @unchecked Sendable {
            var whileAsked: (@MainActor () async -> Void)?
            var whileFetchingKey: (@MainActor () async -> Void)?
            func account() async throws -> CloudAccount {
                if let change = whileAsked { whileAsked = nil; await change() }
                return try await CloudAccountModelTests.account()
            }
            func credential() async throws -> CloudCredential {
                if let change = whileFetchingKey { whileFetchingKey = nil; await change() }
                return await CloudAccountModelTests.key("k")
            }
            func disconnect() async throws {}
        }
        _ = try store.existingOrNew()
        let service = Slow()
        let account = CloudAccountModel(
            store: store, makeClient: { _ in service }, openPage: { _ in }, pause: { _ in throw CancellationError() }
        )
        let change: @MainActor () async -> Void = {
            await account.signOut()
            guard nextIsAlreadyIn else { return }
            account.signIn()
            await account.refresh()
        }
        if during == "account" { service.whileAsked = change }
        if during == "key" { service.whileFetchingKey = change }
        let refused = during == "check after a refusal"
        if refused {
            await account.refresh()
            service.whileAsked = change
        }
        let cloud = Answers(refused ? [.refuse("cloud_key_rejected"), .refuse("cloud_key_rejected")] : [.text("Hello")])
        let chat = chat(account, cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        if !nextIsAlreadyIn {
            account.signIn()
            await account.refresh()
        }
        chat.answerAfterSignIn()
        #expect(account.account != nil && cloud.sent.count == (refused ? 2 : 0) && !chat.isStreaming)
        #expect(chat.cloudProblem == .temporary && chat.messages.map(\.content) == ["Hi"])
    }

    @Test("Signing in never pays again for an answered message")
    func deletedWhileSignedOut() async throws {
        let cloud = Answers([.text("First"), .refuse("cloud_key_rejected"), .refuse("cloud_key_rejected")])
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
        #expect(!chat.isStreaming && cloud.sent.count == 3)
        #expect(chat.messages.map(\.content) == ["A", "First"])
    }

    @Test("A refused key on a Mac that is still connected can be tried again")
    func refusedWhileConnected() async throws {
        let cloud = Answers([.refuse("cloud_key_rejected"), .refuse("cloud_key_rejected"), .text("Hello")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == .temporary)
        chat.answerCloudMessageAgain()
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.map(\.content) == ["Hi", "Hello"])
    }

    @Test("A refused key is replaced once, and the question is not repeated")
    func renewal() async throws {
        let cloud = Answers([.refuse("cloud_key_rejected"), .text("Hello")])
        _ = try store.existingOrNew()
        let service = CloudAccountModelTests.Service(
            [.success(try CloudAccountModelTests.account())],
            credentials: [.success(CloudAccountModelTests.key("one")), .success(CloudAccountModelTests.key("two"))]
        )
        let chat = chat(CloudAccountModel(store: store, makeClient: { _ in service }), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(cloud.sent.map(\.inferenceAPIKey) == ["one", "two"])
        #expect(cloud.sent.map(\.mode) == [.append, .regenerate])
        #expect(chat.messages.map(\.content) == ["Hi", "Hello"] && chat.cloudProblem == nil)
    }

    @Test("Work already paid for is never done again with a new key")
    func rejectedHalfWay() async throws {
        let cloud = Answers([.partial("Hel", "cloud_key_rejected")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(cloud.sent.count == 1 && chat.messages.map(\.content) == ["Hi", "Hel"])
        #expect(chat.cloudProblem == .temporary)
    }

    @Test("Stop while a key is on its way sends nothing more")
    func stoppedWhileRenewing() async throws {
        final class Slow: CloudAccountServing, @unchecked Sendable {
            var asked = 0
            var whileRenewing: @MainActor () -> Void = {}
            func account() async throws -> CloudAccount { try await CloudAccountModelTests.account() }
            func credential() async throws -> CloudCredential {
                asked += 1
                if asked == 2 { await whileRenewing() }
                return await CloudAccountModelTests.key("k")
            }
            func disconnect() async throws {}
        }
        _ = try store.existingOrNew()
        let service = Slow()
        let cloud = Answers([.refuse("cloud_key_rejected")])
        let chat = chat(CloudAccountModel(store: store, makeClient: { _ in service }), cloud)
        service.whileRenewing = { chat.stop() }
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        for _ in 0..<500 where chat.isStreaming || service.asked < 2 { try await Task.sleep(for: .milliseconds(2)) }
        #expect(service.asked == 2 && cloud.sent.count == 1)
        #expect(!chat.isStreaming && chat.cloudProblem == nil)
    }

    @Test("Each refusal says what the person can do", arguments: [
        ("cloud_out_of_credit", CloudChatError.outOfCredit), ("cloud_needs_added_credit", .needsAddedCredit),
        ("cloud_busy", .busy), ("cloud_model_unavailable", .modelUnavailable),
        ("cloud_unavailable", .temporary), ("cloud_refused", .failed(code: "refused")),
        ("generation_failed", .temporary),
    ])
    func refusals(code: String, expected: CloudChatError) async throws {
        let cloud = Answers([.refuse(code)])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == expected && chat.messages.map(\.content) == ["Hi"])
        #expect(cloud.sent.count == 1)
    }

    @Test("No key, no question", arguments: [
        (CloudAccountError.revoked, CloudChatError.signIn), (.offline, .temporary), (.tryAgain(after: 5), .temporary),
        (.clockIsOff, .failed(code: "clock_skew")), (.unexpected(code: "x"), .failed(code: "x")),
        (.accountUnavailable(message: "m"), .failed(code: "account_unavailable")),
    ])
    func keyProblems(problem: CloudAccountError, expected: CloudChatError) async throws {
        _ = try store.existingOrNew()
        let service = CloudAccountModelTests.Service(
            [.success(try CloudAccountModelTests.account())], credentials: [.failure(problem)]
        )
        let cloud = Answers([])
        let chat = chat(CloudAccountModel(store: store, makeClient: { _ in service }), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == expected && cloud.sent.isEmpty)
    }

    @Test("Moving to the cloud takes the draft, and sends it only if Send was pressed")
    func moving() async throws {
        let cloud = Answers([.text("Hello")])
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
        let cloud = Answers([.text("One"), .text("Two")])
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
        #expect(cloud.sent.map(\.model) == ["new", "gpt-6-luna"])
    }

    @Test("Moving to the cloud never overwrites another draft", arguments: ["", "New chat text"])
    func movingKeepsDrafts(waiting: String) async throws {
        let cloud = Answers([.text("Hello")])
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
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), Answers([.refuse("cloud_out_of_credit")]))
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

    @Test("Running out says whether it was the free credit, and what still works")
    func outOfCredit() throws {
        func card(paid: Bool = false, reason: String = "null") throws -> CloudNoticeCard.Content {
            let account = try CloudAccountModelTests.account(credit: "0", trialReason: reason, hasPaid: paid)
            return CloudNoticeCard.content(for: .outOfCredit, state: .signedIn(account))
        }
        #expect(try card().title == "Your free credit is used up")
        #expect(try card().detail == "Add credit to keep using cloud models. Models on this Mac stay free.")
        // Nobody who paid, or never got free credit, is told about free credit.
        #expect(try card(paid: true).title == "You're out of credit")
        #expect(try card(reason: "\"domain\"").title == "You're out of credit")
        #expect(try card(reason: "\"domain\"").detail == "This email provider doesn't get free trial credit.")
    }

    @Test("Signed out, credit cannot be added before signing in", arguments: [CloudChatError.outOfCredit, .needsAddedCredit])
    func outOfCreditSignedOut(problem: CloudChatError) {
        #expect(CloudNoticeCard.content(for: problem, state: .signedOut).actions == [.signIn, .useThisMac])
        let waiting = CloudNoticeCard.content(for: problem, state: .waiting)
        #expect(waiting.actions == [.signIn, .cancelSignIn])
        // This message was already refused, so signing in does not send it.
        #expect(waiting.detail == nil)
    }

    @Test("Adding credit always has a page to open")
    func topUpPage() throws {
        let account = try CloudAccountModelTests.account()
        #expect(CloudAccountModel.topUpPage(for: account) == account.links.topUp)
        #expect(CloudAccountClient.isTrusted(CloudAccountModel.topUpPage(for: nil)))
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
        let chat = chat(account, Answers([.refuse("cloud_out_of_credit")]))
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.cloudProblem == .outOfCredit && chat.cloudCreditWhenStopped == left)
    }

    @Test("Turning the cloud off sends nothing, keeps the sign-in and is remembered")
    func turnedOff() async throws {
        let defaults = try #require(UserDefaults(suiteName: "cloud-off-\(UUID().uuidString)"))
        _ = try store.existingOrNew()
        let service = CloudAccountModelTests.Service(
            [.success(try CloudAccountModelTests.account())], credentials: [.success(CloudAccountModelTests.key("key"))]
        )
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
        let cloud = Answers([.text("Hello")])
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
        #expect(CloudFeature.makeHarness() == nil)
        defaults.set(false, forKey: CloudFeature.enabledKey)
        #expect(CloudFeature.makeAccount(defaults: defaults) == nil)
    }

    @Test("A refused message stays and can be asked again")
    func refused() async throws {
        let cloud = Answers([.refuse("cloud_out_of_credit"), .text("Hello")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.map(\.content) == ["Hi"])
        #expect(chat.cloudProblem == .outOfCredit)
        chat.answerCloudMessageAgain()
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.map(\.content) == ["Hi", "Hello"])
        // The same question again, not a copy of it.
        #expect(cloud.sent.map(\.mode) == [.append, .regenerate])
        #expect(cloud.sent.last?.fromMessageID == "q1")
    }

    @Test("A broken answer keeps its text and is not asked again by itself")
    func interrupted() async throws {
        let cloud = Answers([.partial("Hel", "cloud_unavailable")])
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
        let cloud = Answers([.text("First"), .refuse("cloud_busy")])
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
        let cloud = Answers([.text("Hello")])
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

    @Test("Stopping half way keeps the text and blames nothing")
    func stoppingHalfWay() async throws {
        let cloud = Answers([.stopped("Hel")])
        let chat = chat(try account([.success(CloudAccountModelTests.account())]), cloud)
        chat.startCloudConversation()
        chat.send("Hi", alias: "")
        for _ in 0..<500 where chat.messages.last?.content != "Hel" { try await Task.sleep(for: .milliseconds(2)) }
        chat.stop()
        await chat._testingWaitForCurrentTurn()
        #expect(chat.messages.map(\.content) == ["Hi", "Hel"])
        #expect(!chat.isStreaming && chat.cloudProblem == nil)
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
