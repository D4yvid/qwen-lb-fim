import Core
import Foundation
import Prompt

/// A line in a file: an absolute path and a 1-based line.
public struct FileLine: Hashable, Sendable {
    public var file: String
    public var line: Int

    public init(file: String, line: Int) {
        self.file = file
        self.line = line
    }
}

/// What the server knows about the recent work of one connection.
public struct ContextState: Sendable {
    /// The most items in `recent` and in `definitions`.
    public static let maxItems = 16
    /// The recently changed buffers and the cursor line of their last `changed` message.
    /// Newest first, one item for each file.
    public var recent: [FileLine] = []
    /// The definitions of the names near the cursor, from the LSP. Newest first.
    public var definitions: [FileLine] = []

    public init() {}

    /// Records a change in `file` at `line`. It replaces the older item of the same file.
    public mutating func noteEdit(file: String, line: Int) {
        recent.removeAll { $0.file == file }
        recent.insert(FileLine(file: file, line: line), at: 0)
        if recent.count > Self.maxItems { recent.removeLast(recent.count - Self.maxItems) }
    }

    /// Records a definition at `line` of `file`.
    public mutating func noteDefinition(file: String, line: Int) {
        let item = FileLine(file: file, line: line)
        definitions.removeAll { $0 == item }
        definitions.insert(item, at: 0)
        if definitions.count > Self.maxItems { definitions.removeLast(definitions.count - Self.maxItems) }
    }
}

/// Builds the extra chunks (`input_extra`) of a completion request.
///
/// Priority: `first` (the changed declaration of an edit suggestion), then the linked files, then
/// the recent buffers, then the LSP definitions. The builder takes chunks in this order until the
/// next chunk does not fit in the token budget, or until it has `maxChunks` chunks.
///
/// Layout: the result holds the chunks in the reverse order, so the chunk with the highest
/// priority is last, next to the current file. The training samples (`_context` in
/// `lbfim/data/samples.py`) put the linked files last, as the llama.vim ring buffer puts the last
/// used chunk last.
///
/// Each chunk text is a window of whole lines, joined with new lines and with a final new line,
/// as `_chunk` in `lbfim/data/samples.py` makes it. The class is thread safe.
public final class ContextBuilder: @unchecked Sendable {
    /// The lines of a chunk: the largest chunk of the training data (16 to 32 lines).
    public static let chunkLines = 32
    /// The chunk limit of the `eval16k` profile (`lbfim/vimreq.py`).
    public static let defaultMaxChunks = 48
    /// The extra-token budget of the runner layout (n_ctx 16384, n_batch 8192, n_predict 128).
    public static let defaultBudget = extraBudget(nCtx: 16384, nBatch: 8192, nPredict: 128)
    /// The most entries in the name cache.
    static let maxNameCache = 64

    /// The number of extra tokens that llama.cpp keeps: `n_ctx - n_batch - 2 * n_predict`
    /// (`build_infill_tokens` in `lbfim/infill.py`). It cuts the extra tokens above it from the front.
    public static func extraBudget(nCtx: Int, nBatch: Int, nPredict: Int) -> Int {
        max(0, nCtx - nBatch - 2 * nPredict)
    }

    public let budget: Int
    public let maxChunks: Int
    private let tokenizer: QwenTokenizer
    /// The tokens of the fixed parts of the extra tokens: `<|repo_name|>myproject\n` and
    /// `<|file_sep|>filename\n`.
    private let fixedTokens: Int
    private let lock = NSLock()
    private var tokenCounts: [String: Int] = [:]
    /// The names on each line of a linked file, by path, with the hash of the text.
    private var lineNames: [String: (hash: Int, names: [Set<String>])] = [:]
    /// The project listings. The builder never waits for a walk.
    public let index: ProjectIndex

    /// `budget` counts all the extra tokens of the prompt, with the fixed parts.
    public init(tokenizer: QwenTokenizer, budget: Int = ContextBuilder.defaultBudget,
                maxChunks: Int = ContextBuilder.defaultMaxChunks, index: ProjectIndex = .shared) {
        self.tokenizer = tokenizer
        self.budget = budget
        self.maxChunks = maxChunks
        self.index = index
        fixedTokens = 2 + tokenizer.encode("myproject\n").count + tokenizer.encode("filename\n").count
    }

    /// The extra chunks for a completion in `file` (an absolute path) with the text `text`.
    ///
    /// `buffers` holds the text of the open buffers by absolute path. The builder reads a file
    /// from `buffers` first, then from disk. It skips a file that it cannot read, the current
    /// file, and a chunk that overlaps an earlier chunk of the same file. It also skips recent and
    /// definition items outside the project and in `node_modules`: the training data has none.
    ///
    /// The linked files come from the last finished project listing and from the open buffers.
    /// The call never waits for a listing. When there is none yet, it starts a walk in the
    /// background (not when `isCancelled` is true) and uses the open buffers only. Without a
    /// project root (`projectRoot`), no walk starts, and the folder of `file` is the base of the
    /// chunk file names.
    public func chunks(file: String, text: String, cursor: VimPos, state: ContextState,
                       buffers: [String: String], first: ExtraChunk? = nil,
                       isCancelled: () -> Bool = { false }) -> [ExtraChunk] {
        if isCancelled() { return [] }
        let projectRoot = Context.projectRoot(for: file)
        let root = projectRoot ?? (file as NSString).deletingLastPathComponent
        let prefix = rootPrefix(root)
        let listing = projectRoot.flatMap { index.listing(root: $0, refresh: true) }
        var picked: [ExtraChunk] = []
        var used = fixedTokens
        var taken: [String: [Range<Int>]] = [:]

        /// Adds a chunk. Returns false when the chunk does not fit, and then the builder stops.
        func add(_ chunk: ExtraChunk) -> Bool {
            let cost = 1 + count(chunk.filename + "\n") + count(chunk.text)
            if picked.count >= maxChunks || used + cost > budget { return false }
            picked.append(chunk)
            used += cost
            return true
        }

        /// Adds the window `range` of the lines of `path`. Returns false when the builder stops.
        func add(path: String, lines: [Substring], range: Range<Int>) -> Bool {
            if path == file { return true }
            if taken[path, default: []].contains(where: { $0.overlaps(range) }) { return true }
            let chunk = ExtraChunk(filename: relativePath(path, root: root),
                                   text: lines[range].joined(separator: "\n") + "\n")
            guard add(chunk) else { return false }
            taken[path, default: []].append(range)
            return true
        }

        func read(_ path: String) -> [Substring]? {
            guard let t = buffers[path] ?? readDisk(path), !t.isEmpty else { return nil }
            return fileLines(t)
        }

        /// True for a recent or definition item that the training data could hold.
        func inProject(_ path: String) -> Bool {
            path.hasPrefix(prefix) && !path.dropFirst(prefix.count).split(separator: "/").contains("node_modules")
        }

        if let first {
            // The changed declaration always stays. When it alone is larger than the budget,
            // llama.cpp cuts the front of the extra tokens. At 16k this needs a declaration of
            // more than 7936 tokens.
            picked.append(first)
            used += 1 + count(first.filename + "\n") + count(first.text)
        }

        var stopped = false
        if let lang = fileLang(file) {
            let names = currentNames(text: text, cursor: cursor, lang: lang)
            for path in linkedFiles(file: file, text: text, lang: lang, prefix: prefix, listing: listing,
                                    buffers: buffers) {
                guard let lines = read(path) else { continue }
                let range = lines.count <= Self.chunkLines
                    ? 0..<lines.count : bestWindow(perLine: namesPerLine(path, lines, lang), wanted: names)
                if !add(path: path, lines: lines, range: range) { stopped = true; break }
            }
        }
        if !stopped {
            for item in state.recent where inProject(item.file) {
                guard let lines = read(item.file) else { continue }
                let range = window(around: item.line - 1 - Self.chunkLines / 2, count: lines.count)
                if !add(path: item.file, lines: lines, range: range) { stopped = true; break }
            }
        }
        if !stopped {
            for item in state.definitions where inProject(item.file) {
                guard let lines = read(item.file) else { continue }
                let range = window(around: item.line - 1 - 4, count: lines.count)
                if !add(path: item.file, lines: lines, range: range) { break }
            }
        }
        return picked.reversed()
    }

    /// The absolute paths of the files that `file` links to: the listing files in path order, then
    /// the open buffers that the listing does not hold, in path order.
    private func linkedFiles(file: String, text: String, lang: Lang, prefix: String,
                             listing: ProjectListing?, buffers: [String: String]) -> [String] {
        guard file.hasPrefix(prefix) else { return [] }
        let extra = buffers.keys.filter { $0.hasPrefix(prefix) && fileLang($0) != nil }
            .map { String($0.dropFirst(prefix.count)) }
            .filter { !(listing?.set.contains($0) ?? false) }
            .sorted()
        let target = String(file.dropFirst(prefix.count))
        return linkedPaths(lang: lang, file: target, text: text, candidates: (listing?.files ?? []) + extra)
            .map { prefix + $0 }
    }

    /// The names on each line of a linked file, from a cache keyed by the path and the text hash.
    private func namesPerLine(_ path: String, _ lines: [Substring], _ lang: Lang) -> [Set<String>] {
        var hasher = Hasher()
        hasher.combine(lang)
        for line in lines { hasher.combine(line) }
        let hash = hasher.finalize()
        lock.lock()
        if let hit = lineNames[path], hit.hash == hash {
            lock.unlock()
            return hit.names
        }
        lock.unlock()
        let pattern = namePattern(lang)
        let perLine = lines.map { names(in: String($0), pattern) }
        lock.lock()
        if lineNames.count >= Self.maxNameCache { lineNames.removeAll() }
        lineNames[path] = (hash, perLine)
        lock.unlock()
        return perLine
    }

    /// The number of tokens of `s`, from a cache.
    private func count(_ s: String) -> Int {
        lock.lock()
        if let n = tokenCounts[s] {
            lock.unlock()
            return n
        }
        lock.unlock()
        let n = tokenizer.encode(s).count
        lock.lock()
        if tokenCounts.count >= 4096 { tokenCounts.removeAll() }
        tokenCounts[s] = n
        lock.unlock()
        return n
    }
}

/// The lines of a text, as `_chunk` in `lbfim/data/samples.py` splits them: a final new line
/// does not start a new line.
func fileLines(_ text: String) -> [Substring] {
    var lines = text.split(separator: "\n", omittingEmptySubsequences: false)
    if lines.count > 1, lines.last == "" { lines.removeLast() }
    return lines
}

/// A window of `ContextBuilder.chunkLines` lines that starts at line index `start`, moved into
/// the file.
private func window(around start: Int, count: Int) -> Range<Int> {
    let n = min(ContextBuilder.chunkLines, count)
    let s = min(max(0, start), count - n)
    return s..<(s + n)
}

/// The text of a file on disk with `\r\n` as `\n` (Vim shows a CRLF file without the CR), or nil.
private func readDisk(_ path: String) -> String? {
    guard let data = FileManager.default.contents(atPath: path) else { return nil }
    return String(decoding: data, as: UTF8.self).replacingOccurrences(of: "\r\n", with: "\n")
}

/// The path relative to the project root. A path outside the root stays absolute.
private func relativePath(_ path: String, root: String) -> String {
    let prefix = rootPrefix(root)
    return path.hasPrefix(prefix) ? String(path.dropFirst(prefix.count)) : path
}

/// The name pattern of a language (`NAME_PATTERNS` in `lbfim/data/links.py`).
private func namePattern(_ lang: Lang) -> NSRegularExpression {
    lang == .html || lang == .css ? hyphenNames : wordNames
}

private let wordNames = try! NSRegularExpression(pattern: #"\b\w+"#)
private let hyphenNames = try! NSRegularExpression(pattern: #"(?<![\w-])-*[A-Za-z_][\w-]*"#)

/// The names in `s` with at least 3 characters after leading hyphens (`MIN_NAME_CHARS`).
private func names(in s: String, _ pattern: NSRegularExpression) -> Set<String> {
    let ns = s as NSString
    var out = Set<String>()
    for m in pattern.matches(in: s, range: NSRange(location: 0, length: ns.length)) {
        let name = ns.substring(with: m.range)
        if name.drop(while: { $0 == "-" }).count >= 3 { out.insert(name) }
    }
    return out
}

/// The names of the current file without the cursor line. Typing on the cursor line thus does
/// not change the chunks.
private func currentNames(text: String, cursor: VimPos, lang: Lang) -> Set<String> {
    var lines = fileLines(text)
    if cursor.line >= 1 && cursor.line <= lines.count { lines.remove(at: cursor.line - 1) }
    return names(in: lines.joined(separator: "\n"), namePattern(lang))
}

/// The window of `ContextBuilder.chunkLines` lines that holds the most different names of
/// `wanted`. `perLine` holds the names of each line. On a tie, the first window wins.
private func bestWindow(perLine all: [Set<String>], wanted: Set<String>) -> Range<Int> {
    let n = ContextBuilder.chunkLines
    let perLine = all.map { $0.intersection(wanted) }
    var counts: [String: Int] = [:]
    func addLine(_ i: Int, _ d: Int) {
        for name in perLine[i] {
            let c = counts[name, default: 0] + d
            counts[name] = c == 0 ? nil : c
        }
    }
    for i in 0..<n { addLine(i, 1) }
    var best = 0, bestScore = counts.count
    for s in 1...(perLine.count - n) {
        addLine(s - 1, -1)
        addLine(s + n - 1, 1)
        if counts.count > bestScore {
            best = s
            bestScore = counts.count
        }
    }
    return best..<(best + n)
}

/// The words that are not names of the program: C and TypeScript keywords and built-in types.
private let keywords: Set<String> = [
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else", "enum",
    "extern", "float", "for", "goto", "if", "inline", "int", "long", "register", "restrict", "return",
    "short", "signed", "sizeof", "static", "struct", "switch", "typedef", "union", "unsigned", "void",
    "volatile", "while", "bool", "true", "false", "NULL", "_Bool", "include", "define", "ifdef",
    "ifndef", "endif", "undef", "pragma",
    "abstract", "any", "as", "async", "await", "boolean", "catch", "class", "constructor", "debugger",
    "declare", "delete", "export", "extends", "finally", "from", "function", "get", "implements",
    "import", "in", "instanceof", "interface", "keyof", "let", "module", "namespace", "never", "new",
    "null", "number", "object", "of", "package", "private", "protected", "public", "readonly",
    "require", "set", "string", "super", "symbol", "this", "throw", "try", "type", "typeof",
    "undefined", "unknown", "var", "with", "yield", "satisfies", "infer", "is",
]

/// A name to look up with `textDocument/definition`.
public struct DefinitionLookup: Hashable, Sendable {
    /// The position of the first byte of the name.
    public var pos: VimPos
    public var name: String
}

/// The names to look up near the cursor: at most 4, on the cursor line first, then on the line
/// above, from left to right. Keywords, names with fewer than 3 characters, repeated names and the
/// word at the cursor (it is not complete yet) are skipped. Names are ASCII identifiers.
public func definitionLookupNames(text: String, cursor: VimPos) -> [DefinitionLookup] {
    let doc = TextDoc(text)
    var out: [DefinitionLookup] = []
    var seen = Set<String>()
    for lineNo in [cursor.line, cursor.line - 1] {
        guard let line = doc.line(lineNo) else { continue }
        let bytes = Array(line.utf8)
        func isWord(_ b: UInt8) -> Bool {
            (b >= 0x30 && b <= 0x39) || (b >= 0x41 && b <= 0x5A) || (b >= 0x61 && b <= 0x7A) || b == 0x5F || b >= 0x80
        }
        var i = 0
        while i < bytes.count && out.count < 4 {
            guard isWord(bytes[i]) else { i += 1; continue }
            let start = i
            while i < bytes.count && isWord(bytes[i]) { i += 1 }
            let word = bytes[start..<i]
            let first = word.first!
            guard word.allSatisfy({ $0 < 0x80 }), !(first >= 0x30 && first <= 0x39), word.count >= 3 else { continue }
            let col = start + 1
            if lineNo == cursor.line && cursor.col >= col && cursor.col <= i + 1 { continue }
            let name = String(decoding: word, as: UTF8.self)
            if keywords.contains(name) || !seen.insert(name).inserted { continue }
            out.append(DefinitionLookup(pos: VimPos(line: lineNo, col: col), name: name))
        }
    }
    return out
}

/// The positions of `definitionLookupNames`.
public func definitionLookups(text: String, cursor: VimPos) -> [VimPos] {
    definitionLookupNames(text: text, cursor: cursor).map(\.pos)
}
