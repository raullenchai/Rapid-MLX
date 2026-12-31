import Foundation
import Markdown
import NaturalLanguage

/// What a listener should hear of a reply: its sentences, without the code,
/// addresses, formulas and symbols that only make sense on screen.
enum ReplySpeechText {
    /// One stretch read by one voice.
    struct Passage: Equatable {
        let text: String
        /// Such as "en" or "zh-Hans"; nil when it cannot be told.
        let language: String?
    }

    static func passages(from reply: String) -> [Passage] {
        let markdown = LaTeXSegmenter.segment(reply).map { segment in
            switch segment {
            case .markdown(let text): text
            case .math(let latex, _): isPlain(latex) ? latex : " "
            }
        }.joined()
        var walker = BlockCollector()
        walker.visit(Document(parsing: markdown, options: MarkdownCompiler.parseOptions))
        let texts = walker.blocks.map(cleaned).filter { $0.contains { $0.isLetter || $0.isNumber } }
        // A short line says little about its language, so it follows the whole reply.
        let overall = language(of: texts.joined(separator: "\n"), atLeast: 0)
        return texts.flatMap { text in
            let main = language(of: text, atLeast: 0.9) ?? overall
            guard !isEastAsian(main) else { return [Passage(text: text, language: main)] }
            // An English voice skips Chinese words, while a Chinese voice
            // reads English ones, so only this direction needs a second voice.
            return splitEastAsian(text).map { run, eastAsian in
                Passage(text: run, language: eastAsian ? language(of: run, atLeast: 0) : main)
            }
        }
    }

    private static func isEastAsian(_ language: String?) -> Bool {
        guard let language else { return false }
        return ["zh", "ja", "ko"].contains { language.hasPrefix($0) }
    }

    private static func splitEastAsian(_ text: String) -> [(String, Bool)] {
        var runs: [(String, Bool)] = []
        for character in text {
            // Spaces and punctuation stay with the words before them.
            let eastAsian = character.isLetter
                ? character.unicodeScalars.contains {
                    (0x3040...0x30FF).contains($0.value) || (0x3400...0x9FFF).contains($0.value)
                        || (0xAC00...0xD7A3).contains($0.value)
                }
                : runs.last?.1 ?? false
            if let last = runs.indices.last, runs[last].1 == eastAsian {
                runs[last].0.append(character)
            } else {
                runs.append((String(character), eastAsian))
            }
        }
        return runs.map { ($0.0.trimmingCharacters(in: .whitespaces), $0.1) }
            .filter { $0.0.contains { $0.isLetter || $0.isNumber } }
    }

    private static func language(of text: String, atLeast confidence: Double) -> String? {
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(text)
        guard let best = recognizer.languageHypotheses(withMaximum: 1).first,
              best.value >= confidence else { return nil }
        // Latin letters in a short line are often a name, not a language.
        if confidence > 0, text.count < 25, text.allSatisfy({ $0.isASCII || !$0.isLetter }) { return nil }
        // Words written the same in both scripts are a coin toss there; the
        // user's own script decides which accent they hear.
        if best.key == .simplifiedChinese || best.key == .traditionalChinese,
           text.applyingTransform(StringTransform("Hant-Hans"), reverse: false) == text,
           text.applyingTransform(StringTransform("Hans-Hant"), reverse: false) == text {
            return VoiceEngineInstallation.languageHint() == "zh-Hant" ? "zh-Hant" : "zh-Hans"
        }
        return best.key.rawValue
    }

    /// "x" or "n = 3" reads well; anything with commands in it does not.
    private static func isPlain(_ latex: String) -> Bool {
        latex.allSatisfy { $0.isLetter || $0.isNumber || " +=.,%".contains($0) }
    }

    private static func cleaned(_ text: String) -> String {
        var result = text.replacing(/https?:\/\/(?:www\.)?([A-Za-z0-9.\-]+)[^\s)）>，。]*/) { String($0.output.1) }
        result.removeAll { character in
            character.unicodeScalars.contains { $0.properties.isEmojiPresentation || $0.value == 0xFE0F }
        }
        return result.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    private struct BlockCollector: MarkupWalker {
        var blocks: [String] = []

        mutating func visitParagraph(_ paragraph: Paragraph) { blocks.append(Self.inline(paragraph)) }
        mutating func visitHeading(_ heading: Heading) { blocks.append(Self.inline(heading)) }
        mutating func visitTableHead(_ head: Table.Head) { appendCells(head.children) }
        mutating func visitTableRow(_ row: Table.Row) { appendCells(row.children) }
        mutating func visitCodeBlock(_ codeBlock: CodeBlock) {}
        mutating func visitHTMLBlock(_ html: HTMLBlock) {}

        private mutating func appendCells(_ cells: MarkupChildren) {
            blocks.append(cells.map(Self.inline).filter { !$0.isEmpty }.joined(separator: ", "))
        }

        private static func inline(_ markup: any Markup) -> String {
            switch markup {
            case let text as Markdown.Text: text.string
            case let code as InlineCode: code.code
            case is SoftBreak, is LineBreak: " "
            case is InlineHTML, is Markdown.Image: ""
            default: markup.children.map(inline).joined()
            }
        }
    }
}
