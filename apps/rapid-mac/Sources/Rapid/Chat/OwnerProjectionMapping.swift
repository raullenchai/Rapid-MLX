import Foundation
import CryptoKit

/// Questions to show, keyed by the tool call each one belongs to. A helper's
/// steps are not listed, so its questions appear on the call that started it.
func ownerProjectionApprovals(_ projection: ChatTurnProjection, unavailable: Set<String>, answered: Set<String> = []) -> [String: ChatViewModel.OwnerApproval] {
    var callIDs: [String: String] = [:]
    for case .tool(let tool) in projection.parts {
        if case .string(let opID) = tool.started?.args["op_id"] { callIDs[opID] = tool.callID }
    }
    var approvals: [String: ChatViewModel.OwnerApproval] = [:]
    for request in projection.pendingPermissions where !answered.contains(request.opID) {
        let helper = projection.children.first { $0.id == request.subagentID }
        guard let callID = callIDs[request.opID] ?? helper?.callID else { continue }
        // Several helper questions wait their turn: one that can be answered first.
        if let shown = approvals[callID], !shown.unavailable || unavailable.contains(request.opID) { continue }
        approvals[callID] = .init(opID: request.opID, tool: request.tool, title: request.title.isEmpty ? request.tool : request.title,
                                  summary: request.summary, preview: request.preview, unavailable: unavailable.contains(request.opID))
    }
    return approvals
}

/// What would help after a failed answer. Nil when the harness already says it,
/// as it does for folders, images and the cloud service.
func ownerFailureKind(_ code: String?) -> FailureDiagnosis.Kind? {
    if let kind = FailureDiagnoser.kind(forEngineCode: code) { return kind }
    return switch code {
    case "model_unreachable": .engineNotRunning
    case "generation_failed", "empty_final_answer", "owner_restarted": .requestFailed
    default: nil
    }
}

func ownerFailureMessage(_ code: String?, alias: String? = nil) -> String {
    switch code {
    case "owner_restarted": return String(localized: "The answer was interrupted because Rapid-MLX restarted. Try again.")
    case "empty_final_answer": return String(localized: "The model stopped before writing an answer. Try again, or start a new chat.")
    case "image_model_unsupported": return String(localized: "This model can't read images. Choose one that can, or remove the image.")
    case "image_capability_unknown": return String(localized: "Couldn't tell whether this model can read images. Try again.")
    default: return FailureDiagnoser.diagnosis(for: ownerFailureKind(code) ?? .requestFailed, modelAlias: alias).message
    }
}

/// Converts sanitized owner state to transcript rows; reasoning is never copied.
func ownerProjectionMessages(_ projection: ChatTurnProjection, thinking: [Int: String] = [:], assistantID: UUID, createdAt: Date, generation: SavedGenerationMetrics? = nil) -> [ChatMessage] {
    func rowID(_ key: String) -> UUID {
        let bytes = Array(SHA256.hash(data: Data("\(projection.turnID):\(key)".utf8)).prefix(16))
        return UUID(uuid: (bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]))
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    let terminal = projection.terminal
    let status: ChatMessage.Status = terminal == nil ? .streaming : (terminal?.outcome == .completed ? .complete : .failed)
    let error: String? = terminal.flatMap { event in
        guard event.outcome != .completed else { return nil }
        if event.outcome == .cancelled { return String(localized: "Interrupted.") }
        return ownerFailureMessage(event.errorCode)
    }
    let failureKind = terminal?.outcome == .error ? ownerFailureKind(terminal?.errorCode) : nil
    var rows: [ChatMessage] = []
    // Thoughts with no words yet; a turn that ends here keeps them.
    let next = projection.parts.count
    let isThinkingAhead = thinking[next] != nil && terminal?.outcome != .completed
    for (index, part) in projection.parts.enumerated() {
        // Only the newest part is still being written, or is where the turn failed.
        let isNewest = index == next - 1 && !isThinkingAhead
        let status = isNewest ? status : .complete
        let error = isNewest ? error : nil
        let reasoning = thinking[index] ?? ""
        // Stable from the first thought to the last word of the same step.
        let id = rows.isEmpty ? assistantID : rowID("part:\(index)")
        switch part {
        case .text(let partID, let text):
            // The harness's stand-in for an answer. The row says what went wrong.
            let text = partID == "fallback" && failureKind != nil ? "" : text
            rows.append(ChatMessage(id: id, role: .assistant, content: text, reasoning: reasoning, status: status, errorMessage: error, createdAt: createdAt))
        case .tool(let tool):
            var args = tool.started?.args ?? [:]
            args.removeValue(forKey: "op_id")
            let data = (try? encoder.encode(args)) ?? Data("{}".utf8)
            let call = ToolCall(id: tool.callID, name: tool.started?.name ?? "", arguments: String(decoding: data, as: UTF8.self))
            rows.append(ChatMessage(id: id, role: .assistant, content: "", reasoning: reasoning, status: status, errorMessage: error, toolCalls: [call], createdAt: createdAt))
            let output = tool.result.map { tool.output.isEmpty || tool.output == $0.result ? $0.result : tool.output + "\n" + $0.result } ?? tool.output
            if !output.isEmpty || tool.result != nil {
                rows.append(ChatMessage(id: rowID("tool:" + tool.callID), role: .tool, content: output, status: tool.result == nil ? .streaming : (tool.result?.outcome == .error ? .failed : .complete), toolCallID: tool.callID, createdAt: createdAt))
            }
        }
    }
    if rows.isEmpty || isThinkingAhead {
        rows.append(ChatMessage(id: rows.isEmpty ? assistantID : rowID("part:\(next)"), role: .assistant, content: "", reasoning: thinking[next] ?? "", status: status, errorMessage: error, createdAt: createdAt))
    }
    if let index = rows.lastIndex(where: { $0.role == .assistant }) { rows[index].failureKind = failureKind }
    if let index = rows.lastIndex(where: { $0.role == .assistant }) { rows[index].ownerMessageID = terminal?.finalMessageID }
    for permission in projection.pendingPermissions {
        rows.append(ChatMessage(id: rowID("permission:" + permission.opID), role: .tool, content: "Waiting for approval", status: .streaming, toolCallID: permission.opID, createdAt: createdAt))
    }
    for source in projection.sources {
        let isFolderSource = source.sourceID.hasPrefix("local-search:" + projection.turnID + ":") && source.attachmentID != nil && source.url == nil
        let detail = source.url ?? source.attachmentID ?? ""
        var row = ChatMessage(id: rowID("source:" + source.sourceID), role: .system, content: isFolderSource ? source.title : (detail.isEmpty ? source.title : "\(source.title): \(detail)"), wireVisibility: .transcriptOnly, createdAt: createdAt)
        if isFolderSource { row.ownerSource = source }
        rows.append(row)
    }
    if let context = projection.context, context.compacted || (projection.sources.contains { $0.sourceID.hasPrefix("local-search:" + projection.turnID + ":") } && !context.notice.isEmpty) {
        rows.append(ChatMessage(id: rowID("context"), role: .system, content: context.notice.isEmpty ? "Context compacted." : context.notice, wireVisibility: .transcriptOnly, createdAt: createdAt))
    }
    if terminal?.outcome == .completed, let generation, generation.turnID == projection.turnID,
       generation.messageID == terminal?.finalMessageID,
       let index = rows.lastIndex(where: { $0.role == .assistant && !$0.content.isEmpty }) {
        rows[index].generationMetrics = generation.metrics
    }
    return rows
}
