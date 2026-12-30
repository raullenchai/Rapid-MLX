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
        // A short line says little about its language, so it follows the whole
        // reply. An English voice skips Chinese, so blocks may still differ.
        let overall = language(of: texts.joined(separator: "\n"), atLeast: 0)
        return texts.map { text in
            Passage(text: text, language: language(of: text, atLeast: 0.9) ?? overall)
        }
    }

    private static func language(of text: String, atLeast confidence: Double) -> String? {
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(text)
        guard let best = recognizer.languageHypotheses(withMaximum: 1).first,
              best.value >= confidence else { return nil }
        // Latin letters in a short line are often a name, not a language.
        if confidence > 0, text.count < 25, text.allSatisfy({ $0.isASCII || !$0.isLetter }) { return nil }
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
