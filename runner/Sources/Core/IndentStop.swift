import Foundation

/// The n_indent stop of the llama.cpp server (`process_token` in `tools/server/server-context.cpp`),
/// one token piece at a time. Port of `server_indent_stop` in `lbfim/eval/editor.py`.
///
/// After the first new line, each new line of the text must start with at least `nIndent` spaces or
/// tabs. A line with a smaller indent and more text is cut at its first other byte, and generation
/// stops. The check of a line runs one piece late, as in the server. It works on bytes.
public struct IndentStopper {
    public let nIndent: Int
    private var text: [UInt8] = []
    private var lastNewLine = 0
    private var hasNewLine = false
    /// True after the rule stopped generation.
    public private(set) var stopped = false

    public init(nIndent: Int) {
        self.nIndent = nIndent
    }

    /// The joined bytes of the pieces, cut by the rule when it stopped generation.
    public var bytes: Data { Data(text) }

    /// The number of leading bytes of `bytes` that a later cut cannot remove. A stream can send them.
    ///
    /// A cut starts after the line start that the rule checks (`lastNewLine`), and that line start
    /// is always after the first new line. Thus the bytes before the larger of the two stay.
    public var settledCount: Int {
        if stopped || nIndent <= 0 { return text.count }
        guard let first = text.firstIndex(of: 0x0A) else { return text.count }
        return max(first + 1, lastNewLine)
    }

    /// Adds one piece. A stop token is an empty piece. Returns true when the rule stops generation.
    /// After the rule stops, the call ignores the piece and returns true.
    public mutating func feed(_ piece: Data) -> Bool {
        if stopped { return true }
        text.append(contentsOf: piece)
        if hasNewLine && nIndent > 0 {
            if lastNewLine > 0 {
                var pos = lastNewLine
                var indent = 0
                while pos < text.count && (text[pos] == 0x20 || text[pos] == 0x09) {
                    indent += 1
                    pos += 1
                }
                if pos < text.count && indent < nIndent {
                    text.removeSubrange(pos...)  // cut the last line and stop
                    stopped = true
                    return true
                }
            }
            if let nl = text[lastNewLine...].firstIndex(of: 0x0A) {
                lastNewLine = nl + 1
            }
        }
        if piece.contains(0x0A) { hasNewLine = true }
        return false
    }
}

/// Joins the pieces as the server does, with its n_indent stop. Invalid UTF-8 becomes U+FFFD.
public func serverIndentStop(pieces: [Data], nIndent: Int) -> String {
    var stopper = IndentStopper(nIndent: nIndent)
    for piece in pieces where stopper.feed(piece) { break }
    return String(decoding: stopper.bytes, as: UTF8.self)
}

/// The n_indent that llama.vim sends: 0 on a blank line (spaces and tabs only), else the number
/// of spaces and tabs at the start of the line. Port of `vim_indent` in `lbfim/eval/editor.py`.
public func vimIndent(_ lineCur: String) -> Int {
    let blankScalars = lineCur.unicodeScalars.prefix { $0 == " " || $0 == "\t" }.count
    return blankScalars == lineCur.unicodeScalars.count ? 0 : blankScalars
}
