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
        #expect(calls[0] == .upload("c", "a.csv", Data("a,b".utf8)))
        #expect(calls[1] == .upload("c", "b.pdf.txt", Data("extracted".utf8)))
        if case .submit(let request, _) = calls[2] { #expect(request.attachmentIDs == ["attachment-id", "attachment-id"]) }
        else { Issue.record("Expected turn submission after uploads") }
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

        let config = config(); config.harnessEnabled = true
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
        for (code, message) in [("image_model_unsupported", "The selected model can't read images. Choose a vision model or remove the image."), ("image_capability_unknown", "Could not determine whether the selected model can read images. Please retry.")] {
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
    @Test func disabledHarnessBlocksExistingOwnerConversation() async throws {
        let config = config(); config.harnessEnabled = true
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("first", alias: "model"); await model._testingWaitForCurrentTurn()
        let calls = await client.calls.count
        let messages = model.messages.count
        config.harnessEnabled = false
        model.send("second", alias: "model")
        #expect(model.lastError == "Turn on the experimental harness in Settings to continue this chat.")
        #expect(model.messages.count == messages)
        #expect(await client.calls.count == calls)
    }
    @Test func unavailableIsVisible() async {
        let config = config(); config.chatBackend = .ownerV1
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { throw ChatOwnerConnectionError.ownerUnavailable }, persistsConversations: false)
        model.send("hello", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.messages.last?.errorMessage == ChatOwnerConnectionError.ownerUnavailable.localizedDescription)
        #expect(!model.isStreaming)
    }
    @Test func existingLegacyRemainsLegacyAfterToggle() async throws {
        let config = config()
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("first", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.conversations.first?.backend == nil)
        config.chatBackend = .ownerV1
        model.send("second", alias: "model")
        await model._testingWaitForCurrentTurn()
        #expect(model.conversations.first?.backend == nil)
        #expect(await client.calls.isEmpty)
    }
    @Test func discardsSessionsOnSwitchAndToggle() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("one", alias: "model"); await model._testingWaitForCurrentTurn()
        #expect(model._testingOwnerSessionCount == 1)
        model.newConversation()
        #expect(model._testingOwnerSessionCount == 0)
        model.send("two", alias: "model"); await model._testingWaitForCurrentTurn()
        #expect(model._testingOwnerSessionCount == 1)
        config.harnessEnabled = false
        #expect(model._testingOwnerSessionCount == 0)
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
        #expect(model.lastError == "Couldn't confirm the stop — the harness may still be running this turn.")
        #expect(await client.calls.filter { if case .cancel = $0 { true } else { false } }.count == 3)
        #expect(model.isStreaming)
    }
    @Test func ownerBranchNavigationDisabled() async throws {
        let config = config(); config.chatBackend = .ownerV1
        let client = try await fake()
        let model = ChatViewModel(chatBackendConfig: config, ownerClientFactory: { client }, persistsConversations: false)
        model.send("hello", alias: "model"); await model._testingWaitForCurrentTurn()
        let user = try #require(model.messages.first)
        let count = model.messages.count
        #expect(!model.editUserMessage(id: user.id, newContent: "changed", alias: "model"))
        #expect(!model.selectBranch(at: 0, forSiblingOf: user.id))
        model.regenerateLast(alias: "model")
        #expect(model.messages.count == count)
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
        #expect(model.lastError == "Couldn't send your approval — try again.")
        #expect(model.ownerApprovals["op"]?.unavailable == false)
        await client.setOperationError(nil); await client.setResponseError(.beforeHeaders)
        model.resolveOwnerPermission(opID: "op", allow: false)
        for _ in 0..<100 { if model.lastError != nil { break }; try await Task.sleep(for: .milliseconds(10)) }
        #expect(model.lastError == "Couldn't send your approval — try again.")
        #expect(model.ownerApprovals["op"]?.unavailable == false)
    }

}

private actor OwnerPreparationGate {
    var started = false
    var continuation: CheckedContinuation<Void, Never>?
    func wait() async { started = true; await withCheckedContinuation { continuation = $0 } }
    func release() { continuation?.resume(); continuation = nil }
}
