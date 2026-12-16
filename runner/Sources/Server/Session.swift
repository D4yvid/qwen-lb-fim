import Context
import Core
import Foundation
import Prompt
import Runner

/// The settings of a `complete` generation.
public struct CompleteSettings: Sendable {
    /// The token limit (`n_predict`) of a request. The engine clamps it to the context that is left.
    public var maxTokens: @Sendable (CompleteMsg) -> Int
    /// The time limit after a new line, in ms (`t_max_predict_ms`).
    public var tMaxPredictMs: Int

    /// The JSON channel defaults of llama.vim: 128 tokens and 1000 ms.
    public init(maxTokens: @escaping @Sendable (CompleteMsg) -> Int = { _ in 128 }, tMaxPredictMs: Int = 1000) {
        self.maxTokens = maxTokens
        self.tMaxPredictMs = tMaxPredictMs
    }
}

/// A cancel flag that any thread can read.
final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var set = false

    func cancel() {
        lock.lock()
        set = true
        lock.unlock()
    }

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return set
    }
}

/// A value that any thread can read and write.
final class LockedBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: T

    init(_ value: T) { stored = value }

    var value: T {
        get {
            lock.lock()
            defer { lock.unlock() }
            return stored
        }
        set {
            lock.lock()
            stored = newValue
            lock.unlock()
        }
    }
}

/// The state of one channel connection: the open buffers and the running requests.
///
/// The session sends each message through `send`, in order. A cancelled request gets no more
/// messages: the session checks the cancel flag on the actor before it sends.
public actor Session {
    /// The latest text of each open buffer, by absolute path.
    public private(set) var buffers: [String: (version: Int, text: String)] = [:]
    /// The LSP requests of this connection. They go to this connection's plugin only.
    public nonisolated let lsp: LSPBridge
    private let engine: Engine
    private let settings: CompleteSettings
    private let send: @Sendable (ServerMessage) -> Void
    private var completeTask: (id: JSONValue, flag: CancelFlag)?
    private var changedTask: (id: JSONValue, flag: CancelFlag)?
    private var closed = false
    /// The recent edits and the LSP definitions of this connection.
    public private(set) var context = ContextState()
    private let builder: ContextBuilder
    /// The definition lookups that were sent, by (file, name). `file` is the file of the
    /// definition, or nil when the lookup gave no definition in another file (or still runs).
    private var lookups: [String: (file: String?, time: Date)] = [:]
    private var lookupRunning = false
    private let lastPrompt = LockedBox<[Int32]>([])

    /// The lines above and below the cursor line in a request: the `eval16k` profile of
    /// `lbfim/vimreq.py`. The plugin can send fewer lines.
    static let nPrefix = 1024
    static let nSuffix = 128
    /// The most definition lookup keys that the session keeps.
    static let maxLookupKeys = 4096
    /// The time in seconds after which a lookup with no definition in another file runs again.
    static let emptyLookupLifetime: TimeInterval = 60

    /// The prompt tokens of the last `complete` generation. Only tests use it.
    public var lastPromptIds: [Int32] { lastPrompt.value }

    public init(engine: Engine, settings: CompleteSettings = CompleteSettings(),
                lspTimeout: Duration = .milliseconds(1200),
                send: @escaping @Sendable (ServerMessage) -> Void) {
        self.engine = engine
        self.settings = settings
        self.send = send
        lsp = LSPBridge(send: send, timeout: lspTimeout)
        let ctx = engine.completionContext
        builder = ContextBuilder(tokenizer: engine.tokenizer,
                                 budget: ContextBuilder.extraBudget(nCtx: ctx, nBatch: ctx / 2, nPredict: 128))
    }

    public func handle(_ m: ClientMessage) async {
        if closed { return }
        switch m {
        case .complete(let c):
            startComplete(c)
        case .changed(let c):
            // A later task runs the rules. For now a new `changed` only stops the old one.
            context.noteEdit(file: c.file, line: c.cursor.line)
            forgetDefinitions(in: c.file)
            changedTask?.flag.cancel()
            changedTask = (c.id, CancelFlag())
        case .buffer(let b):
            // The plugin also sends `buffer` on BufEnter. Only a change of the text makes the
            // definitions in the file old. The first `buffer` of a file changes nothing.
            if let old = buffers[b.file], old.text != b.text { forgetDefinitions(in: b.file) }
            buffers[b.file] = (b.version, b.text)
            builder.index.noteFile(b.file)
        case .cancel(let id):
            if let t = completeTask, t.id == id {
                t.flag.cancel()
                completeTask = nil
            }
            if let t = changedTask, t.id == id {
                t.flag.cancel()
                changedTask = nil
            }
        case .lspResult(let req, let result):
            await lsp.deliver(req: req, result: result)
        }
    }

    /// Stops all requests. The session sends no more messages. Waiting LSP requests throw
    /// `LSPError.disconnected`.
    public func close() async {
        closed = true
        await lsp.failAll()
        completeTask?.flag.cancel()
        changedTask?.flag.cancel()
        completeTask = nil
        changedTask = nil
    }

    private func startComplete(_ c: CompleteMsg) {
        completeTask?.flag.cancel()
        let flag = CancelFlag()
        completeTask = (c.id, flag)
        let options = GenerateOptions(maxTokens: settings.maxTokens(c), nIndent: vimIndent(cursorLine(c)),
                                      tMaxPredictMs: settings.tMaxPredictMs, stopIds: engine.stopIds)
        let engine = self.engine, builder = self.builder, state = context, lastPrompt = self.lastPrompt
        let texts = buffers.mapValues(\.text)
        // The buffer text shows the imports at the top of the file. Without a buffer, the window is used.
        let current = buffers[c.file].map { ($0.text, c.cursor) } ?? (c.prefix + c.suffix, windowCursor(c))
        Task {
            var text: String?
            do {
                let chunks = builder.chunks(file: c.file, text: current.0, cursor: current.1, state: state,
                                            buffers: texts, isCancelled: { flag.isCancelled })
                let req = makeRequest(prefix: c.prefix, suffix: c.suffix, chunks: chunks,
                                      nPrefix: Self.nPrefix, nSuffix: Self.nSuffix)
                let r = try await engine.complete(req, options: options, isCancelled: { flag.isCancelled },
                                                  onPrompt: { lastPrompt.value = $0 })
                if r.stop != .cancelled {
                    let view = editorView(pieces: r.pieces, prefix: c.prefix, suffix: c.suffix)
                    text = insertionAtCursor(view: view, prefix: c.prefix, suffix: c.suffix)
                }
            } catch {
                FileHandle.standardError.write(Data("lbfim-server: complete \(c.id): \(error)\n".utf8))
            }
            self.finishComplete(c.id, flag: flag, text: text)
            if !flag.isCancelled { await self.lookUpDefinitions(c) }
        }
    }

    /// Asks the LSP for the definitions of the names near the cursor of `c`, after its `done`.
    /// The results go into `context.definitions` for the next request.
    ///
    /// A lookup runs once for each (file, name). A change of the file that holds the definition
    /// removes the entry (`forgetDefinitions`). A lookup with no definition in another file runs
    /// again after `emptyLookupLifetime`. A timeout removes the entry. Only one set of lookups
    /// runs at a time. Definitions outside the project root or in `node_modules` are not kept.
    private func lookUpDefinitions(_ c: CompleteMsg) async {
        guard !closed, !lookupRunning else { return }
        let window = windowCursor(c)
        let shift = c.cursor.line - window.line  // window line + shift = buffer line
        let now = Date()
        var todo: [(key: String, pos: VimPos)] = []
        for l in definitionLookupNames(text: c.prefix + c.suffix, cursor: window) {
            let key = "\(c.file)\u{0}\(l.name)"
            if let e = lookups[key], e.file != nil || now.timeIntervalSince(e.time) < Self.emptyLookupLifetime {
                continue
            }
            if lookups.count >= Self.maxLookupKeys { lookups.removeAll() }
            lookups[key] = (nil, now)
            todo.append((key, VimPos(line: l.pos.line + shift, col: l.pos.col)))
        }
        if todo.isEmpty { return }
        lookupRunning = true
        defer { lookupRunning = false }
        let root = projectRoot(for: c.file).map(rootPrefix)
        for item in todo {
            let result: JSONValue
            do {
                result = try await lsp.request("textDocument/definition", positionParams(file: c.file, pos: item.pos))
            } catch LSPError.timeout {
                lookups[item.key] = nil
                continue
            } catch {
                return  // the connection closed
            }
            if closed { return }
            guard let loc = Location.list(from: result).first, loc.file != c.file else { continue }
            lookups[item.key] = (loc.file, Date())
            guard let root, loc.file.hasPrefix(root),
                  !loc.file.dropFirst(root.count).split(separator: "/").contains("node_modules") else { continue }
            context.noteDefinition(file: loc.file, line: loc.range.start.line)
        }
    }

    /// Forgets the lookups and the definitions in `file`, because the file changed.
    private func forgetDefinitions(in file: String) {
        lookups = lookups.filter { $0.value.file != file }
        context.definitions.removeAll { $0.file == file }
    }

    /// Sends the `chunk` and the `done` of a request, when nothing cancelled it.
    /// The chunk goes out only after generation ends, because a later n_indent cut can remove
    /// text of an earlier piece.
    private func finishComplete(_ id: JSONValue, flag: CancelFlag, text: String?) {
        guard !closed, !flag.isCancelled else { return }
        if let text, !text.isEmpty { send(.chunk(id: id, text: text)) }
        send(.done(id: id))
        if completeTask?.flag === flag { completeTask = nil }
    }

    /// The cursor position in the window `prefix + suffix`.
    private func windowCursor(_ c: CompleteMsg) -> VimPos {
        let lines = c.prefix.split(separator: "\n", omittingEmptySubsequences: false)
        return VimPos(line: lines.count, col: (lines.last?.utf8.count ?? 0) + 1)
    }

    /// The cursor line: the prefix text after its last new line and the suffix text before its first.
    private func cursorLine(_ c: CompleteMsg) -> String {
        let p = c.prefix.unicodeScalars, s = c.suffix.unicodeScalars
        let before = p[(p.lastIndex(of: "\n").map { p.index(after: $0) } ?? p.startIndex)...]
        let after = s[..<(s.firstIndex(of: "\n") ?? s.endIndex)]
        return String(String.UnicodeScalarView(before)) + String(String.UnicodeScalarView(after))
    }
}
