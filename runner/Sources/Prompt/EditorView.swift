import Core
import Foundation

/// A line or a text as Unicode scalars. Python indexes strings by code point, so the port does too.
private typealias Scalars = [Unicode.Scalar]

private let newline: Unicode.Scalar = "\n"

private func isBlank(_ s: Scalars) -> Bool { s.allSatisfy { $0 == " " || $0 == "\t" } }

private func lead(_ s: Scalars) -> Int { s.prefix { $0 == " " || $0 == "\t" }.count }

private func string(_ s: Scalars) -> String {
    var v = String.UnicodeScalarView()
    v.append(contentsOf: s)
    return String(v)
}

private func split(_ s: Scalars) -> [Scalars] {
    s.split(separator: newline, omittingEmptySubsequences: false).map(Array.init)
}

private func join(_ lines: some Sequence<Scalars>) -> Scalars {
    Array(lines.joined(separator: [newline]))
}

/// The text that the editor puts at the cursor when the user accepts. Port of `editor_view` in
/// `lbfim/eval/editor.py` (the `s:fim_render` rules of llama.vim): the result equals Python
/// `editor_view(pieces, prefix + suffix, len(prefix))`.
///
/// `pieces` has one item for each generated token. A stop token is an empty item. On a blank cursor
/// line, the view replaces the whole line. A suggestion that llama.vim does not accept gives "".
public func editorView(pieces: [Data], prefix: String, suffix: String) -> String {
    let before = Array(prefix.unicodeScalars)
    let text = before + Array(suffix.unicodeScalars)
    var lines = split(text)
    let lineIdx = before.reduce(0) { $1 == newline ? $0 + 1 : $0 }
    if lines.count > 1, lines[lines.count - 1].isEmpty, lineIdx < lines.count - 1 {
        lines.removeLast()  // same as makeRequest: a final newline ends the last line
    }
    let last = lines.count

    func getline(_ n: Int) -> Scalars { 1 <= n && n <= last ? lines[n - 1] : [] }
    func getlines(_ a: Int, _ b: Int) -> [Scalars] {
        let lo = max(a, 1) - 1, hi = min(b, last)
        return a <= b && lo < hi ? Array(lines[lo..<hi]) : []
    }

    let posY = lineIdx + 1
    let posX = before.count - ((before.lastIndex(of: newline) ?? -1) + 1)
    var lineCur = lines[lineIdx]
    let blank = isBlank(lineCur)

    let stopped = serverIndentStop(pieces: pieces, nIndent: vimIndent(string(lineCur)))
    var content = split(Array(stopped.unicodeScalars))

    // remove trailing new lines
    while let l = content.last, l.isEmpty { content.removeLast() }

    var canAccept = true
    if content.isEmpty {
        content = [[]]
        canAccept = false
    }

    // if the current line is full of whitespaces, trim as much whitespaces from the suggestion
    if blank {
        let n = min(lead(content[0]), lineCur.count)
        lineCur = Array(content[0][..<n])
        content[0] = Array(content[0][n...])
    }

    let curPrefix = Array(lineCur.prefix(posX))
    let curSuffix = Array(lineCur.dropFirst(posX))

    // truncate the suggestion if the first line is empty
    if content.count == 1 && content[0].isEmpty {
        content = [[]]
    }

    // ... and the next lines are repeated
    if content.count > 1 && content[0].isEmpty
        && Array(content[1...]) == getlines(posY + 1, posY + content.count - 1) {
        content = [[]]
    }

    // truncate the suggestion if it repeats the suffix
    if content.count == 1 && content[0] == curSuffix {
        content = [[]]
    }

    // find the first non-empty line (strip whitespace)
    var cmpY = posY + 1
    while cmpY < last && isBlank(getline(cmpY)) { cmpY += 1 }

    if curPrefix + content[0] == getline(cmpY) {
        // truncate the suggestion if it repeats the next line
        if content.count == 1 {
            content = [[]]
        }

        // ... or if the second line of the suggestion is the prefix of line cmpY + 1.
        // Vim s[:n - 1] with n = 0 is s[:-1], which is the whole string.
        if content.count == 2 {
            let next = getline(cmpY + 1)
            let tail = content[1]
            let head = tail.isEmpty ? next : Array(next.prefix(tail.count))
            if tail == head {
                content = [[]]
            }
        }

        // ... or if the middle chunk of lines of the suggestion is the same as the next lines
        if content.count > 2 && join(content[1...]) == join(getlines(cmpY + 1, cmpY + content.count - 1)) {
            content = [[]]
        }
    }

    let shown = content.dropLast() + [content[content.count - 1] + curSuffix]

    // if only whitespaces - do not accept
    if isBlank(join(shown)) {
        canAccept = false
    }

    if !canAccept { return "" }
    let body = join(content)
    return string(blank ? curPrefix + body + curSuffix : body)
}

/// The text to insert at the cursor for an editor view (`editorView`).
///
/// On a line that is not blank, the view is the insertion. On a blank cursor line, the view replaces
/// the whole line: the function removes the line text before the cursor from the start of the view,
/// and the line text after the cursor from its end. It returns nil when the view does not start and
/// end with them, or when the view is empty. It compares Unicode scalars.
public func insertionAtCursor(view: String, prefix: String, suffix: String) -> String? {
    if view.isEmpty { return nil }
    let p = Array(prefix.unicodeScalars), s = Array(suffix.unicodeScalars)
    let before = Array(p[((p.lastIndex(of: newline) ?? -1) + 1)...])
    let after = Array(s.prefix { $0 != newline })
    if !isBlank(before + after) { return view }
    let v = Array(view.unicodeScalars)
    guard v.count >= before.count + after.count,
          v.prefix(before.count).elementsEqual(before),
          v.suffix(after.count).elementsEqual(after) else { return nil }
    return string(Array(v[before.count..<(v.count - after.count)]))
}
