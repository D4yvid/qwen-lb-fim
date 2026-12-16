/// An infill request made the way llama.vim makes it (`s:fim_ctx_local`, with no
/// previous completion). Port of `make_request` in `lbfim/vimreq.py`: the result
/// equals Python `make_request(prefix + suffix, len(prefix), chunks)`.
///
/// Python slices strings by code point, so this port works on Unicode scalars.
/// A text with a final newline has no empty last line, as in Vim.
public func makeRequest(
    prefix: String, suffix: String, chunks: [ExtraChunk],
    nPrefix: Int = 256, nSuffix: Int = 64
) -> InfillRequest {
    let newline: Unicode.Scalar = "\n"
    let before = Array(prefix.unicodeScalars)
    let after = Array(suffix.unicodeScalars)
    let text = before + after

    var lines = text.split(separator: newline, omittingEmptySubsequences: false).map(Array.init)
    let lineIdx = before.reduce(0) { $1 == newline ? $0 + 1 : $0 }
    if lines.count > 1, lines[lines.count - 1].isEmpty, lineIdx < lines.count - 1 {
        lines.removeLast()  // final newline ends the last line, it does not start a new one
    }

    let lineCur = lines[lineIdx]
    let posX = before.count - ((before.lastIndex(of: newline) ?? -1) + 1)
    var curPrefix = Array(lineCur[..<posX])
    var curSuffix = Array(lineCur[posX...])

    let linesPrefix = lines[max(0, lineIdx - nPrefix)..<lineIdx]
    let linesSuffix = lines[min(lines.count, lineIdx + 1)..<min(lines.count, lineIdx + 1 + nSuffix)]

    if lineCur.allSatisfy({ $0 == " " || $0 == "\t" }) {
        curPrefix = []
        curSuffix = []
    }

    func join(_ ls: ArraySlice<[Unicode.Scalar]>) -> String {
        string(Array(ls.joined(separator: [newline])))
    }
    return InfillRequest(
        inputPrefix: join(linesPrefix) + "\n",
        inputSuffix: string(curSuffix) + "\n" + join(linesSuffix) + "\n",
        prompt: string(curPrefix),
        inputExtra: chunks
    )
}

private func string(_ scalars: [Unicode.Scalar]) -> String {
    var s = String.UnicodeScalarView()
    s.append(contentsOf: scalars)
    return String(s)
}
