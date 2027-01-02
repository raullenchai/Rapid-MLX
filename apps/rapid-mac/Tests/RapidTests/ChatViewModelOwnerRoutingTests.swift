import Foundation
import PDFKit
import Testing
@testable import Rapid

@Suite("Chat view model owner routing") @MainActor
struct ChatViewModelOwnerRoutingTests {
    func config() -> ChatBackendConfig {
        let defaults = UserDefaults(suiteName: UUID().uuidString)!
        return ChatBackendConfig(defaults: defaults)
    }
    func fake() async throws -> FakeChatTurnClient {
        let context = try JSONDecoder().decode(ChatWireContextEvent.self, from: Data(#"{"used_tokens":0,"limit_tokens":512,"system_tools_tokens":0,"conversation_tokens":0,"tool_output_tokens":0,"free_tokens":512,"percent":0}"#.utf8))
        let frame = Data("id: turn-1:1\nevent: turn.terminal\ndata: {\"turn_id\":\"turn-1\",\"seq\":1,\"event\":{\"type\":\"turn.terminal\",\"outcome\":\"completed\"}}\n\n".utf8)
        let client = FakeChatTurnClient(frames: [frame], context: context)
        await client.enableTurnSubstitution()
        return client
    }
    @Test("Only a successful non-empty owner reply advances the connection hint", arguments: ["Hi", "", "   ", "failure"])
    func connectionHintReplySignal(text: String) async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let events = OwnerChatSessionTests()
        await client.setFrames([
            events.frame(#"{"type":"text.delta","part_id":"p","text":"\#(text)"}"#, 1),
            events.frame(text == "failure"
                ? #"{"type":"turn.terminal","outcome":"error","error_code":"internal"}"#
                : #"{"type":"turn.terminal","outcome":"completed"}"#, 2)
        ])
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        #expect(model.successfulReplyCount == 0)
        model.send("hello", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.successfulReplyCount == (text == "Hi" ? 1 : 0))
    }
    @Test func settingsAndInstructionsTravelWithTheTurn() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let defaults = UserDefaults(suiteName: UUID().uuidString)!
        let sampling = SamplingConfig(defaults: defaults)
        sampling.temperature = 0.2
        sampling.topP = 0.5
        sampling.maxTokens = 20_000
        sampling.enableThinking = true
        let instructions = CustomInstructionsConfig.ephemeral()
        instructions.global = "Answer like a pirate."
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, sampling: sampling, customInstructions: instructions, persistsConversations: false)
        model.setConversationInstructions("Keep it to one line.")
        model.send("hello", alias: "model")
        await model._testingWaitForCurrentTurn()
        let sent = await client.calls.compactMap { if case .submit(let request, _) = $0 { request } else { nil } }
        let request = try #require(sent.first)
        #expect(request.thinking)
        #expect(request.temperature == 0.2)
        #expect(request.topP == 0.5)
        #expect(request.maxTokens == 20_000)
        #expect(request.repetitionPenalty == nil)
        let text = try #require(request.instructions)
        #expect(text.contains("Answer like a pirate."))
        #expect(text.contains("Keep it to one line."))
        #expect(!text.contains("Current date"))
    }
    @Test func aLoadedModelReadsWhatTheFirstQuestionBeginsWith() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let instructions = CustomInstructionsConfig.ephemeral()
        instructions.global = "Answer like a pirate."
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, customInstructions: instructions, persistsConversations: false)
        await model.prepareFirstAnswer(alias: "m")
        let ahead = try #require(await client.prepared.first)
        #expect(ahead.text.isEmpty)
        #expect(await client.workspaces.isEmpty)
        model.send("hello", alias: "m"); await model._testingWaitForCurrentTurn()
        let sent = try #require(await lastRequest(client))
        #expect(ahead.instructions?.contains("pirate") == true)
        #expect(ahead.instructions == sent.instructions)
        #expect(ahead.model == sent.model && ahead.inferenceURL == sent.inferenceURL)
        #expect(ahead.thinking == sent.thinking && ahead.disabledTools == sent.disabledTools)

        config.chatBackend = .legacy
        let old = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        await old.prepareFirstAnswer(alias: "m")
        #expect(await client.prepared.count == 1)
    }
    /// Plays one turn whose question and answer the harness calls `user` and `answer`.
    private func play(_ client: FakeChatTurnClient, user: String, answer: String) async {
        let events = OwnerChatSessionTests()
        await client.setFrames([
            events.frame(#"{"type":"turn.started","message_id":"\#(user)","parent_message_id":null,"branch_id":"b","model":"m","thinking":false}"#, 1),
            events.frame(#"{"type":"text.delta","part_id":"p","text":"\#(answer)"}"#, 2),
            events.frame(#"{"type":"turn.terminal","outcome":"completed","final_message_id":"\#(answer)"}"#, 3)
        ])
    }
    private func lastRequest(_ client: FakeChatTurnClient) async -> ChatTurnRequest? {
        await client.calls.compactMap { if case .submit(let request, _) = $0 { request } else { nil } }.last
    }

    @Test func editRetryAndSwitchFollowTheAnswersOnScreen() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)

        await play(client, user: "u1", answer: "a1")
        model.send("one", alias: "m"); await model._testingWaitForCurrentTurn()
        #expect(await lastRequest(client)?.fromMessageID == nil)
        #expect(await client.workspaces == [nil])

        await play(client, user: "u2", answer: "a2")
        model.send("two", alias: "m"); await model._testingWaitForCurrentTurn()
        #expect(await lastRequest(client)?.fromMessageID == "a1")

        // Ask the first question again.
        await play(client, user: "u1", answer: "a3")
        let first = try #require(model.messages.first { $0.content == "a1" })
        #expect(model.retryAssistantMessage(id: first.id, alias: "m")); await model._testingWaitForCurrentTurn()
        #expect(await lastRequest(client)?.mode == .regenerate)
        #expect(await lastRequest(client)?.fromMessageID == "u1")
        #expect(model.messages.map(\.content) == ["one", "a3"])

        // Back to the older answer, with everything under it, and continue there.
        let newer = try #require(model.messages.last)
        #expect(model.branchPosition(of: newer.id)?.count == 2)
        #expect(model.stepBranch(from: newer.id, by: -1))
        #expect(model.messages.map(\.content) == ["one", "a1", "two", "a2"])
        await play(client, user: "u4", answer: "a4")
        model.send("three", alias: "m"); await model._testingWaitForCurrentTurn()
        #expect(await lastRequest(client)?.mode == .append)
        #expect(await lastRequest(client)?.fromMessageID == "a2")

        // Edit the very first question: a new start of the same chat.
        await play(client, user: "u5", answer: "a5")
        #expect(model.editUserMessage(id: model.messages[0].id, newContent: "ONE", alias: "m")); await model._testingWaitForCurrentTurn()
        #expect(await lastRequest(client)?.fromMessageID == "")
        #expect(await lastRequest(client)?.text == "ONE")
        #expect(model.messages.map(\.content) == ["ONE", "a5"])
    }

    @Test func aStoppedAnswerIsNotForgotten() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        let events = OwnerChatSessionTests()
        await client.setFrames([
            events.frame(#"{"type":"turn.started","message_id":"u1","parent_message_id":null,"branch_id":"b","model":"m","thinking":false}"#, 1),
            events.frame(#"{"type":"text.delta","part_id":"p","text":"half an answer"}"#, 2),
            events.frame(#"{"type":"turn.terminal","outcome":"cancelled"}"#, 3)
        ])
        model.send("one", alias: "m"); await model._testingWaitForCurrentTurn()
        #expect(model.messages.last?.status == .complete)
        #expect(model.messages.last?.errorMessage == ChatMessage.stoppedMarker)
        // Like any stopped answer, it does not name the chat or ask for follow-ups.
        #expect(ChatViewModel.settledTurn(model.messages) == nil)
        await play(client, user: "u2", answer: "a2")
        model.send("go on", alias: "m"); await model._testingWaitForCurrentTurn()
        let request = try #require(await lastRequest(client))
        #expect(request.fromMessageID == "u1")
        #expect(request.earlier == [.init(role: "assistant", text: "half an answer", attachmentIDs: [])])
        // Stored now, so it is not sent again.
        await play(client, user: "u3", answer: "a3")
        model.send("more", alias: "m"); await model._testingWaitForCurrentTurn()
        #expect(await lastRequest(client)?.fromMessageID == "a2")
        #expect(await lastRequest(client)?.earlier == nil)
    }

    /// A new harness conversation must still know what the old one had read.
    @Test func rowsQuotingFilesAreMarked() async throws {
        let config = config(); config.chatBackend = .ownerV1
        for quotes in [true, false] {
            let client = try await fake()
            let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
            var passage = ChatMessage(role: .system, content: "Contract", wireVisibility: .transcriptOnly)
            passage.ownerSource = try JSONDecoder().decode(ChatWireSource.self, from: Data(#"{"source_id":"\#(quotes ? "local-search:t:1" : "1")","call_id":"c","title":"Contract"}"#.utf8))
            model.devSeedMessages([.init(role: .user, content: "what does it say"), .init(role: .assistant, content: "it says 42"), passage])
            await play(client, user: "u1", answer: "a1")
            model.send("go on", alias: "m"); await model._testingWaitForCurrentTurn()
            let earlier = try #require(await lastRequest(client)?.earlier)
            #expect(earlier.map(\.text) == ["what does it say", "it says 42"])
            #expect(earlier.allSatisfy { $0.localOnly == (quotes ? true : nil) })
        }
    }

    @Test func aChatFromBeforeIdsKeepsTheHistoryTheHarnessHas() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        await play(client, user: "u1", answer: "a1")
        model.send("one", alias: "m"); await model._testingWaitForCurrentTurn()
        model._testingForgetOwnerMessageIDs()
        await client.alreadyAnswered()
        await play(client, user: "u2", answer: "a2")
        model.send("two", alias: "m"); await model._testingWaitForCurrentTurn()
        #expect(await lastRequest(client)?.fromMessageID == nil)
        #expect(await lastRequest(client)?.earlier == nil)
    }

    @Test func changingAChatFromBeforeIdsFollowsTheScreen() async throws {
        let config = config(); config.chatBackend = .ownerV1
        for edits in [true, false] {
            let client = try await fake()
            let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
            for n in 1...3 {
                await play(client, user: "u\(n)", answer: "a\(n)")
                model.send("q\(n)", alias: "m"); await model._testingWaitForCurrentTurn()
            }
            model._testingForgetOwnerMessageIDs()
            await client.alreadyAnswered()
            await play(client, user: "u4", answer: "a4")
            if edits { #expect(model.editUserMessage(id: model.messages[2].id, newContent: "Q2", alias: "m")) }
            else { model.regenerateLast(alias: "m") }
            await model._testingWaitForCurrentTurn()
            let request = try #require(await lastRequest(client))
            #expect(request.fromMessageID == "")
            #expect(request.text == (edits ? "Q2" : "q3"))
            #expect(request.earlier?.map(\.text) == (edits ? ["q1", "a1"] : ["q1", "a1", "q2", "a2"]))
        }
    }

    @Test func thinkingStaysWithTheStepItLedTo() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        let events = OwnerChatSessionTests()
        await client.setFrames([
            events.frame(#"{"type":"turn.started","message_id":"u","parent_message_id":null,"branch_id":"b","model":"m","thinking":true}"#, 1),
            events.frame(#"{"type":"reasoning.delta","part_id":"0:0","text":"look it "}"#, 2),
            events.frame(#"{"type":"reasoning.delta","part_id":"0:0","text":"up"}"#, 3),
            events.frame(#"{"type":"tool.started","call_id":"c","name":"web_search","args":{}}"#, 4),
            events.frame(#"{"type":"tool.result","call_id":"c","result":"found"}"#, 5),
            events.frame(#"{"type":"reasoning.delta","part_id":"1:0","text":"now answer"}"#, 6),
            events.frame(#"{"type":"text.delta","part_id":"1:1","text":"done"}"#, 7),
            events.frame(#"{"type":"turn.terminal","outcome":"completed","final_message_id":"a","usage":{"input_tokens":9,"output_tokens":4,"requests":2}}"#, 8)
        ])
        model.send("go", alias: "m"); await model._testingWaitForCurrentTurn()
        let answers = model.messages.filter { $0.role == .assistant }
        #expect(answers.map(\.reasoning) == ["look it up", "now answer"])
        #expect(answers.map(\.content) == ["", "done"])
        #expect(answers.allSatisfy { $0.status == .complete })
        // Two requests: their summed tokens say nothing about this answer's speed.
        #expect(answers.last?.stats != nil && answers.last?.stats?.completionTokens == nil)
    }

    @Test func onlyTheStepThatFailedIsMarkedFailed() throws {
        var projection = ChatTurnProjection(turnID: "t")
        projection.parts = [.text(id: "a", text: "Let me look."), .tool(.init(callID: "c")), .text(id: "b", text: "Half")]
        func assistant() -> [ChatMessage] {
            ownerProjectionMessages(projection, assistantID: UUID(), createdAt: Date()).filter { $0.role == .assistant }
        }
        #expect(assistant().map(\.status) == [.complete, .complete, .streaming])
        projection.terminal = try JSONDecoder().decode(ChatWireTurnTerminal.self, from: Data(#"{"type":"turn.terminal","outcome":"error","error_code":"x"}"#.utf8))
        #expect(assistant().map(\.status) == [.complete, .complete, .failed])
        #expect(assistant().map(\.errorMessage) == [nil, nil, ownerFailureMessage("generation_failed")])
    }

    @Test func aTurnThatEndsWhileThinkingKeepsTheThought() throws {
        var projection = ChatTurnProjection(turnID: "t")
        projection.parts = [.tool(.init(callID: "c"))]
        projection.terminal = try JSONDecoder().decode(ChatWireTurnTerminal.self, from: Data(#"{"type":"turn.terminal","outcome":"cancelled"}"#.utf8))
        let rows = ownerProjectionMessages(projection, thinking: [1: "hm"], assistantID: UUID(), createdAt: Date()).filter { $0.role == .assistant }
        #expect(rows.map(\.reasoning) == ["", "hm"])
        // Stopping is not a failure.
        #expect(rows.map(\.status) == [.complete, .complete])
        #expect(rows.map(\.errorMessage) == [nil, ChatMessage.stoppedMarker])
    }

    @Test func aThoughtKeepsItsRowWhenTheAnswerStarts() {
        var projection = ChatTurnProjection(turnID: "t")
        projection.parts = [.tool(.init(callID: "c"))]
        let id = UUID(), date = Date()
        let before = ownerProjectionMessages(projection, thinking: [1: "hm"], assistantID: id, createdAt: date).last
        projection.parts.append(.text(id: "b", text: "Yes"))
        let after = ownerProjectionMessages(projection, thinking: [1: "hm"], assistantID: id, createdAt: date).last
        #expect(before?.id == after?.id && before?.reasoning == "hm" && after?.reasoning == "hm")
        #expect(before?.status == .streaming && after?.content == "Yes")
    }

    @Test func askingAgainDoesNotUploadTwice() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        let file = try ChatFileAttachment(filename: "a.txt", kind: .txt, extractedText: "hello", sourceByteCount: 5)
        await play(client, user: "u1", answer: "a1")
        model.send("read", alias: "m", fileAttachments: [file]); await model._testingWaitForCurrentTurn()
        model.regenerateLast(alias: "m"); await model._testingWaitForCurrentTurn()
        let uploads = await client.calls.filter { if case .upload = $0 { true } else { false } }
        #expect(uploads.count == 1)
        #expect(await lastRequest(client)?.attachmentIDs == [])
        #expect(await lastRequest(client)?.mode == .regenerate)
    }

    @Test func messageIDsSurviveSaving() throws {
        var row = ChatMessage(role: .assistant, content: "x")
        row.ownerMessageID = "a1"
        let saved = try JSONDecoder().decode(ChatMessage.self, from: JSONEncoder().encode(row))
        #expect(saved.ownerMessageID == "a1")
    }

    @Test func untouchedLimitLeavesRoomForThinking() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let sampling = SamplingConfig(defaults: UserDefaults(suiteName: UUID().uuidString)!)
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, sampling: sampling, persistsConversations: false)
        model.send("hello", alias: "model")
        await model._testingWaitForCurrentTurn()
        let sent = await client.calls.compactMap { if case .submit(let request, _) = $0 { request } else { nil } }
        #expect(try #require(sent.first).maxTokens == 32_768)
    }
    @Test func olderOwnerNeverIgnoresInstructions() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        await client.pretendToBeOlder()
        let instructions = CustomInstructionsConfig.ephemeral()
        instructions.global = "Answer like a pirate."
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, customInstructions: instructions, persistsConversations: false)
        model.send("hello", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(await client.calls.isEmpty)
        #expect(model.messages.last?.status == .failed)
        #expect(model.messages.last?.errorMessage?.contains("older copy") == true)
    }
    @Test func fileAttachmentsUploadBeforeTurn() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        let files = [try ChatFileAttachment(filename: "a.csv", kind: .csv, extractedText: "a,b", sourceByteCount: 3),
                     try ChatFileAttachment(filename: "b.pdf", kind: .pdf, extractedText: "extracted", sourceByteCount: 10)]
        model.send("hello", alias: "model", fileAttachments: files)
        await model._testingWaitForCurrentTurn()
        let calls = await client.calls
        #expect(calls.count >= 3)
        #expect(calls[0] == .upload("c", "a.csv.txt", Data("a,b".utf8)))
        #expect(calls[1] == .upload("c", "b.pdf.txt", Data("extracted".utf8)))
        if case .submit(let request, _) = calls[2] { #expect(request.attachmentIDs == ["attachment-id", "attachment-id"]) }
        else { Issue.record("Expected turn submission after uploads") }
    }
    /// An attachment as the app makes it: the message keeps the opening, the cache the text.
    private func document(_ text: String, in cache: DocumentContentCache, kind: ChatFileAttachment.Kind = .pdf, complete: Bool = true) throws -> ChatFileAttachment {
        let file = try ChatFileAttachment(filename: "report.\(kind.rawValue)", kind: kind, extractedText: String(text.prefix(40)), sourceByteCount: 10, totalCharacterCount: text.count)
        cache.put(file.id, entry: .init(filename: file.filename, text: text, isComplete: complete))
        return file
    }
    private func uploads(_ client: FakeChatTurnClient) async -> [(name: String, text: String)] {
        await client.calls.compactMap { if case .upload(_, let name, let data) = $0 { (name, String(decoding: data, as: UTF8.self)) } else { nil } }
    }
    @Test func aLongDocumentReachesTheHarnessWhole() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let cache = DocumentContentCache(diskDirectory: nil)
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false, documentCache: cache)
        let text = String(repeating: "filler line\n", count: 20_000) + "The code is 7319."
        model.send("What is the code?", alias: "m", fileAttachments: [try document(text, in: cache), try document("a,b\n" + text, in: cache, kind: .csv)])
        await model._testingWaitForCurrentTurn()
        let sent = await uploads(client)
        // A table under its own name would be cut at the harness's row limit.
        #expect(sent.map(\.name) == ["report.pdf.txt", "report.csv.txt"])
        #expect(sent.map(\.text) == [text, "a,b\n" + text])
        #expect(model.messages.first?.fileAttachments.first?.extractedText.count == 40)
    }
    @Test func aChatFromTheOldEngineBringsItsWholeDocument() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let cache = DocumentContentCache(diskDirectory: nil)
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false, documentCache: cache)
        let text = String(repeating: "filler line\n", count: 2_000) + "The code is 7319."
        await play(client, user: "u1", answer: "a1")
        model.send("Read this", alias: "m", fileAttachments: [try document(text, in: cache)]); await model._testingWaitForCurrentTurn()
        model._testingForgetOwnerMessageIDs()
        model.send("What is the code?", alias: "m"); await model._testingWaitForCurrentTurn()
        #expect(await uploads(client).map(\.text) == [text, text])
        #expect(await lastRequest(client)?.earlier?.first?.attachmentIDs.count == 1)
    }
    @Test func aScanIsReadToItsEndBeforeTheQuestionGoesOut() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let cache = DocumentContentCache(diskDirectory: nil)
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false, documentCache: cache)
        let file = try document("Page 1", in: cache, complete: false)
        cache.beginPending(file.id)
        model.send("Summarize", alias: "m", fileAttachments: [file])
        while !model.isReadingFiles { try await Task.sleep(for: .milliseconds(5)) }
        #expect(await uploads(client).isEmpty)
        cache.put(file.id, entry: .init(filename: file.filename, text: "Page 1 and page 2"))
        cache.finishPending(file.id)
        await model._testingWaitForCurrentTurn()
        #expect(await uploads(client).map(\.text) == ["Page 1 and page 2"])
        #expect(!model.isReadingFiles)
    }
    @Test func stoppingWhileAScanIsReadSendsNothing() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let cache = DocumentContentCache(diskDirectory: nil)
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false, documentCache: cache)
        let file = try document("Page 1", in: cache, complete: false)
        cache.beginPending(file.id)
        defer { cache.finishPending(file.id) }
        model.send("Summarize", alias: "m", fileAttachments: [file])
        while !model.isReadingFiles { try await Task.sleep(for: .milliseconds(5)) }
        model.stop()
        while model.isReadingFiles || model.isStreaming { try await Task.sleep(for: .milliseconds(5)) }
        #expect(await client.calls.isEmpty)
        #expect(model.messages.first?.content == "Summarize")
    }
    @Test func anIncompleteDocumentSaysSo() async throws {
        let cache = DocumentContentCache(diskDirectory: nil)
        func sent(_ file: ChatFileAttachment) async throws -> String { String(decoding: try await file.ownerUpload(from: cache).data, as: UTF8.self) }
        let interrupted = try document("Page 1", in: cache, complete: false)
        #expect(try await sent(interrupted).hasPrefix("Page 1\n[The file goes on, but the rest is no longer kept."))
        let expired = try document(String(repeating: "x", count: 100), in: cache)
        cache.remove(expired.id)
        #expect(try await sent(expired).hasPrefix(String(repeating: "x", count: 40) + "\n[The file goes on, but the rest is no longer kept."))
        let whole = try ChatFileAttachment(filename: "a.txt", kind: .txt, extractedText: "hello", sourceByteCount: 5)
        #expect(try await sent(whole) == "hello")
        // A terminal log: the harness refuses a file with such characters.
        let log = try document("\u{1B}[31mred\u{1B}[0m\tend\r\n.", in: cache, kind: .txt)
        #expect(try await sent(log) == " [31mred [0m\tend\r\n.")
    }
    @Test func aDocumentOverTheHarnessLimitIsCutBetweenCharacters() async throws {
        let cache = DocumentContentCache(diskDirectory: nil)
        let limit = ChatFileAttachment.maxUploadBytes
        let exact = try document(String(repeating: "x", count: limit), in: cache)
        #expect(try await exact.ownerUpload(from: cache).data.count == limit)
        let long = try document("x" + String(repeating: "字", count: limit / 3 + 1), in: cache)
        let data = try await long.ownerUpload(from: cache).data
        #expect(data.count <= limit && data.count > limit - 4)
        #expect(try #require(String(data: data, encoding: .utf8)).hasSuffix("字\n[The file goes on, but only the text up to here can be read.]"))
    }
    @Test func pdfTextIsUsableInPlainChatAndHarness() async throws {
        // Helvetica has no glyph for octal 001. PDFKit exposes it as a NUL
        // in an otherwise readable text layer, which the upload rejects.
        let stream = #"BT /F1 12 Tf 20 200 Td (Quarterly revenue\001is 100 dollars.) Tj ET"#
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            "<< /Length \(stream.utf8.count) >>\nstream\n\(stream)\nendstream",
        ]
        var pdf = "%PDF-1.4\n"
        var offsets = [Int]()
        for (index, object) in objects.enumerated() {
            offsets.append(pdf.utf8.count)
            pdf += "\(index + 1) 0 obj\n\(object)\nendobj\n"
        }
        let xref = pdf.utf8.count
        pdf += "xref\n0 6\n0000000000 65535 f \n"
        for offset in offsets { pdf += String(format: "%010d 00000 n \n", offset) }
        pdf += "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n\(xref)\n%%EOF\n"
        let data = Data(pdf.utf8)
        let document = try #require(PDFDocument(data: data))
        let rawText = try #require(document.page(at: 0)?.string)
        #expect(rawText.contains("\u{0000}"))

        // Exercise the PDF extraction boundary directly, without requiring
        // LaunchServices to classify a temporary file on the test host.
        let extracted = PDFTextRecognizer.recognizePages(
            of: document, range: 0..<1, recognizeScans: false
        )
        let attachment = try ChatFileAttachment(
            filename: "report.pdf", kind: .pdf,
            extractedText: ChatFileAttachment.collapsingLayoutNoise(extracted.text),
            sourceByteCount: data.count, pageCount: 1
        )
        let expected = "Quarterly revenue is 100 dollars."
        #expect(attachment.extractedText.contains(expected))
        #expect(!attachment.extractedText.contains("\u{0000}"))

        let plain = ChatMessage(role: .user, content: "Read this", fileAttachments: [attachment])
        #expect(plain.modelContent.contains(expected))
        #expect(!plain.modelContent.contains("\u{0000}"))

        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("Read this", alias: "model", fileAttachments: [attachment])
        await model._testingWaitForCurrentTurn()
        let calls = await client.calls
        guard case .upload(let conversation, let name, let body) = calls.first else {
            Issue.record("Expected PDF text upload"); return
        }
        #expect(conversation == "c")
        #expect(name == "report.pdf.txt")
        #expect(String(decoding: body, as: UTF8.self).contains(expected))
        #expect(!body.contains(0))
        #expect(calls.contains { if case .submit = $0 { true } else { false } })
    }
    @Test func imagesAndFilesUploadInOrder() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake(); await client.enableDistinctUploadIDs()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        let image = try ChatImageAttachment(filename: "photo.png", mimeType: "image/png", data: Data("photo".utf8))
        let file = try ChatFileAttachment(filename: "a.txt", kind: .txt, extractedText: "hello", sourceByteCount: 5)
        model.send("hello", alias: "model", imageAttachments: [image], fileAttachments: [file])
        await model._testingWaitForCurrentTurn()
        let calls = await client.calls
        #expect(calls[0] == .upload("c", "image-1.png", image.data))
        #expect(calls[1] == .upload("c", "a.txt", Data("hello".utf8)))
        if case .submit(let request, _) = calls[2] { #expect(request.attachmentIDs == ["attachment-1", "attachment-2"]) }
        else { Issue.record("Expected turn submission after uploads") }
    }
    @Test func imageTerminalErrorsShowMessage() async throws {
        for (code, message) in [("image_model_unsupported", "This model can't read images. Choose one that can, or remove the image."), ("image_capability_unknown", "Couldn't tell whether this model can read images. Try again.")] {
            let config = config(); config.chatBackend = .ownerV1
            let client = try await fake()
            let frame = Data("id: turn-1:1\nevent: turn.terminal\ndata: {\"turn_id\":\"turn-1\",\"seq\":1,\"event\":{\"type\":\"turn.terminal\",\"outcome\":\"error\",\"error_code\":\"\(code)\"}}\n\n".utf8)
            await client.setFrames([frame])
            let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
            model.send("hello", alias: "model")
            await model._testingWaitForCurrentTurn()
            #expect(model.messages.last?.status == .failed)
            #expect(model.messages.last?.errorMessage == message)
        }
    }
    @Test("A failed answer says what would help", arguments: [
        ("model_unreachable", FailureDiagnosis.Kind.engineNotRunning), ("model_out_of_memory", .modelOutOfMemory),
        ("context_length_exceeded", .promptTooLong), ("generation_failed", .requestFailed),
        ("empty_final_answer", .requestFailed), ("local_search_unavailable", nil)
    ])
    func failuresAreDiagnosed(code: String, kind: FailureDiagnosis.Kind?) async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let events = OwnerChatSessionTests()
        await client.setFrames([
            events.frame(#"{"type":"text.delta","part_id":"fallback","text":"I couldn't complete this answer."}"#, 1),
            events.frame(#"{"type":"turn.terminal","outcome":"error","error_code":"\#(code)"}"#, 2)
        ])
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("hello", alias: "model")
        await model._testingWaitForCurrentTurn()
        let row = try #require(model.messages.last)
        #expect(row.status == .failed && row.failureKind == kind && model.lastFailureKind == kind)
        // Only the harness's own explanation is worth keeping as text.
        #expect(row.content.isEmpty == (kind != nil))
        #expect(row.errorMessage?.contains(code) == false)
        #expect((model.lastError == nil) == (kind == nil))
    }
    @Test func answersCountOnceAsDelivered() async throws {
        let image = try ChatImageAttachment(filename: "a.png", mimeType: "image/png", data: Data([1]))
        for images in [[], [image]] {
            let config = config(); config.chatBackend = .ownerV1
            let client = try await fake()
            await play(client, user: "u", answer: "a")
            var chats = 0, pictures = 0
            let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false,
                                      onProductValueDelivered: { if $0 == .chatReply { chats += 1 } }, onImageReplyDelivered: { pictures += 1 })
            model.send("hello", alias: "model", supportsImageInput: true, imageAttachments: images)
            await model._testingWaitForCurrentTurn()
            #expect(chats == (images.isEmpty ? 1 : 0) && pictures == images.count)
        }
    }
    @Test func sourcesDoNotHideTheAnswerTheyFollow() {
        let answer = ChatMessage(role: .assistant, content: "Sunny", status: .complete)
        let source = ChatMessage(role: .system, content: "Forecast", wireVisibility: .transcriptOnly)
        #expect(ChatViewModel.settledTurn([ChatMessage(role: .user, content: "Weather?"), answer, source])?.assistantID == answer.id)
    }
    @Test func uploadFailureFailsPlaceholder() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        await client.setUploadError(ChatAttachmentUploadError(message: "File rejected"))
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        let file = try ChatFileAttachment(filename: "a.txt", kind: .txt, extractedText: "hello", sourceByteCount: 5)
        model.send("", alias: "model", fileAttachments: [file])
        await model._testingWaitForCurrentTurn()
        #expect(model.messages.last?.status == .failed)
        #expect(model.messages.last?.errorMessage == "File rejected")
        #expect(!(await client.calls.contains { if case .submit = $0 { true } else { false } }))
    }
    @Test func ownerNewConversation() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("hello", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.conversations.first?.backend == .ownerV1)
        #expect(model.conversations.first?.ownerConversationID == "c")
        #expect(await client.calls.contains { if case .submit = $0 { true } else { false } })
        #expect(!model.isStreaming)
    }
    @Test func previousEngineKeepsExistingHarnessConversation() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("first", alias: "model"); await model._testingWaitForCurrentTurn()
        config.chatBackend = .legacy
        #expect(model.isOwnerBackedChat)
        model.send("second", alias: "model"); await model._testingWaitForCurrentTurn()
        #expect(model.lastError == nil)
        #expect(await client.calls.filter { if case .submit = $0 { true } else { false } }.count == 2)
        model.newConversation()
        #expect(!model.isOwnerBackedChat)
    }
    @Test func unavailableIsVisible() async {
        let config = config(); config.chatBackend = .ownerV1
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { throw ChatOwnerConnectionError.ownerUnavailable }, persistsConversations: false)
        model.send("hello", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.messages.last?.errorMessage == ChatOwnerConnectionError.ownerUnavailable.localizedDescription)
        #expect(!model.isStreaming)
    }
    @Test func chatFromPreviousEngineMovesOverWithItsNextMessage() async throws {
        let config = config(); config.chatBackend = .legacy
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("first", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.conversations.first?.backend == nil)
        config.chatBackend = .ownerV1
        #expect(model.conversations.first?.backend == nil)
        #expect(await client.calls.isEmpty)
        model.send("second", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.conversations.first?.backend == .ownerV1)
        let request = try #require(await client.calls.compactMap { call -> ChatTurnRequest? in if case .submit(let request, _) = call { request } else { nil } }.first)
        #expect(request.earlier?.contains { $0.text == "first" } == true)
    }
    @Test func aChatTheHarnessNeverStoredCanUseThePreviousEngine() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { throw ChatOwnerConnectionError.ownerUnavailable }, persistsConversations: false)
        model.send("hello", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.conversations.first?.backend == .ownerV1)
        config.chatBackend = .legacy
        #expect(!model.isOwnerBackedChat)
        model.send("again", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.messages.last?.errorMessage != ChatOwnerConnectionError.ownerUnavailable.localizedDescription)
    }
    @Test func discardsSessionsOnSwitch() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("one", alias: "model"); await model._testingWaitForCurrentTurn()
        #expect(model._testingOwnerSessionCount == 1)
        model.newConversation()
        #expect(model._testingOwnerSessionCount == 0)
        model.send("two", alias: "model"); await model._testingWaitForCurrentTurn()
        #expect(model._testingOwnerSessionCount == 1)
    }
    @Test func failedStopRemainsAttached() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake(); await client.setFrames([]); await client.failCancel()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("hello", alias: "model")
        for _ in 0..<100 {
            if await client.calls.contains(where: { if case .submit = $0 { true } else { false } }) { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        model.stop()
        for _ in 0..<100 {
            if model.lastError != nil { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(model.lastError == "Couldn't confirm the stop. The answer may still be running.")
        #expect(await client.calls.filter { if case .cancel = $0 { true } else { false } }.count == 3)
        #expect(model.isStreaming)
    }
    @Test func stopSendsCancel() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake(); await client.setFrames([])
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("hello", alias: "model")
        for _ in 0..<100 {
            if await client.calls.contains(where: { if case .submit = $0 { true } else { false } }) { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        model.stop()
        for _ in 0..<100 {
            if await client.calls.contains(where: { if case .cancel = $0 { true } else { false } }) { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(await client.calls.contains { if case .cancel = $0 { true } else { false } })
    }

    @Test func terminationCancelsOwnerTurn() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake(); await client.setFrames([])
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("hello", alias: "model")
        for _ in 0..<100 {
            if await client.calls.contains(where: { if case .submit = $0 { true } else { false } }) { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        model.stopAndPersist()
        for _ in 0..<100 {
            if await client.calls.contains(where: { if case .cancel = $0 { true } else { false } }) { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(await client.calls.contains { if case .cancel = $0 { true } else { false } })
    }
    @Test func navigationAndDisableCancelOwnerTurn() async throws {
        for disable in [false, true] {
            let config = config(); config.chatBackend = .ownerV1
            let client = try await fake(); await client.setFrames([])
            let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
            model.send("hello", alias: "model")
            for _ in 0..<100 {
                if await client.calls.contains(where: { if case .submit = $0 { true } else { false } }) { break }
                try await Task.sleep(for: .milliseconds(10))
            }
            if disable { config.chatBackend = .legacy } else { model.newConversation() }
            for _ in 0..<100 {
                if await client.calls.contains(where: { if case .cancel = $0 { true } else { false } }) { break }
                try await Task.sleep(for: .milliseconds(10))
            }
            #expect(await client.calls.contains { if case .cancel = $0 { true } else { false } })
        }
    }
    @Test func stopDuringConnectionPreparationDoesNotSubmit() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let gate = OwnerPreparationGate()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { await gate.wait(); return client }, persistsConversations: false)
        model.send("hello", alias: "model")
        for _ in 0..<100 {
            if await gate.started { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        model.stop()
        await gate.release()
        try await Task.sleep(for: .milliseconds(100))
        #expect(!(await client.calls.contains { if case .submit = $0 { true } else { false } }))
    }
    @Test func approvalErrorsRemainRetryable() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let frame = Data("id: turn-1:2\nevent: permission.request\ndata: {\"turn_id\":\"turn-1\",\"seq\":2,\"event\":{\"type\":\"permission.request\",\"op_id\":\"op\",\"revision\":1,\"tool\":\"write_file\",\"summary\":\"Edit\",\"preview\":\"x\",\"risk\":\"file\",\"reason\":\"Approval\",\"options\":[\"once\",\"deny\"],\"expires_at\":2000000000}}\n\n".utf8)
        let tool = Data("id: turn-1:1\nevent: tool.started\ndata: {\"turn_id\":\"turn-1\",\"seq\":1,\"event\":{\"type\":\"tool.started\",\"call_id\":\"op\",\"name\":\"write_file\",\"args\":{\"op_id\":\"op\"}}}\n\n".utf8)
        await client.setFrames([tool, frame])
        await client.setReceipt(.object(["id": .string("op"), "state": .string("intent"), "revision": .integer(1), "expires_at": .integer(2000000000)]))
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("hello", alias: "model")
        for _ in 0..<100 {
            if model.ownerApprovals["op"] != nil { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        await client.setOperationError(.beforeHeaders)
        model.resolveOwnerPermission(opID: "op", allow: true)
        for _ in 0..<100 { if model.lastError != nil { break }; try await Task.sleep(for: .milliseconds(10)) }
        #expect(model.lastError == "Couldn't send your answer. Try again.")
        #expect(model.ownerApprovals["op"]?.unavailable == false)
        await client.setOperationError(nil); await client.setResponseError(.beforeHeaders)
        model.resolveOwnerPermission(opID: "op", allow: false)
        for _ in 0..<100 { if model.lastError != nil { break }; try await Task.sleep(for: .milliseconds(10)) }
        #expect(model.lastError == "Couldn't send your answer. Try again.")
        #expect(model.ownerApprovals["op"]?.unavailable == false)
    }

}

private actor OwnerPreparationGate {
    var started = false
    var continuation: CheckedContinuation<Void, Never>?
    func wait() async { started = true; await withCheckedContinuation { continuation = $0 } }
    func release() { continuation?.resume(); continuation = nil }
}
