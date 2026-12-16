import Context
import Core
import Foundation
import Prompt
import Server
import TestSupport
import Testing

/// True when `seq` holds `part` as a run of items.
private func contains(_ seq: [Int32], _ part: [Int32]) -> Bool {
    guard !part.isEmpty, seq.count >= part.count else { return false }
    return (0...(seq.count - part.count)).contains { Array(seq[$0..<($0 + part.count)]) == part }
}

/// The tokens of one extra chunk in the prompt.
private func chunkIds(_ tok: QwenTokenizer, _ filename: String, _ text: String) -> [Int32] {
    [tok.fim.sep] + tok.encode(filename + "\n") + tok.encode(text)
}

private func tempRoot() throws -> String {
    let root = (NSTemporaryDirectory() as NSString).resolvingSymlinksInPath + "/lbfim-sess-\(UUID().uuidString)"
    try FileManager.default.createDirectory(atPath: root + "/.git", withIntermediateDirectories: true)
    return root
}

private func isDone(_ m: ServerMessage, _ id: Int) -> Bool {
    if case .done(let d) = m { return d == .number(Double(id)) }
    return false
}

private func complete(_ id: Int, _ file: String, line: Int, _ prefix: String, _ suffix: String) -> ClientMessage {
    let col = (prefix.split(separator: "\n", omittingEmptySubsequences: false).last?.utf8.count ?? 0) + 1
    return .complete(CompleteMsg(id: .number(Double(id)), file: file, cursor: VimPos(line: line, col: col),
                                 prefix: prefix, suffix: suffix))
}

@Suite(.serialized) struct ContextSessionTests {
    @Test func completeUsesChunks() async throws {
        let tok = try await Fixtures.tokenizer()
        let engine = Engine(model: try Fixtures.tinyModel(), tokenizer: tok)
        let box = SentBox()
        let s = Session(engine: engine, settings: CompleteSettings(maxTokens: { _ in 2 })) { box.add($0) }
        let root = try tempRoot()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let header = "int token_from_buffer(void);\n"
        await s.handle(.buffer(BufferMsg(file: root + "/src/token.h", version: 1, text: header)))
        await s.handle(complete(1, root + "/src/token.c", line: 3,
                                "#include \"token.h\"\nint main(void) {\n    return ", "0;\n}\n"))
        #expect(await waitUntil(timeout: 10) { box.all.contains { isDone($0, 1) } })
        let ids = await s.lastPromptIds
        #expect(contains(ids, chunkIds(tok, "src/token.h", header)))
        await s.close()
    }

    @Test func changedAddsARecentChunk() async throws {
        let tok = try await Fixtures.tokenizer()
        let engine = Engine(model: try Fixtures.tinyModel(), tokenizer: tok)
        let box = SentBox()
        let s = Session(engine: engine, settings: CompleteSettings(maxTokens: { _ in 2 })) { box.add($0) }
        let root = try tempRoot()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let util = (1...100).map { "int u_\($0);\n" }.joined()
        await s.handle(.buffer(BufferMsg(file: root + "/util.c", version: 1, text: util)))
        await s.handle(.changed(ChangedMsg(id: .number(7), file: root + "/util.c", before: util, after: util,
                                           cursor: VimPos(line: 50, col: 1))))
        await s.handle(complete(2, root + "/main.c", line: 1, "int x = ", ";\n"))
        #expect(await waitUntil(timeout: 10) { box.all.contains { isDone($0, 2) } })
        let window = (34...65).map { "int u_\($0);\n" }.joined()
        #expect(contains(await s.lastPromptIds, chunkIds(tok, "util.c", window)))
        await s.close()
    }

    @Test func definitionsComeFromTheLSPAfterDone() async throws {
        let tok = try await Fixtures.tokenizer()
        let engine = Engine(model: try Fixtures.tinyModel(), tokenizer: tok)
        let box = SentBox()
        let s = Session(engine: engine, settings: CompleteSettings(maxTokens: { _ in 2 })) { box.add($0) }
        let root = try tempRoot()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let defs = (1...100).map { "int d_\($0);\n" }.joined()
        await s.handle(.buffer(BufferMsg(file: root + "/defs.c", version: 1, text: defs)))
        let prefix = "int main(void) {\n    return helper(", suffix = ");\n}\n"
        await s.handle(complete(3, root + "/main.c", line: 12, prefix, suffix))
        #expect(await waitUntil(timeout: 10) { box.all.contains { isDone($0, 3) } })
        // The lookups go out after `done`, one at a time: "helper" on the cursor line, then "main"
        // on the line above.
        #expect(await waitUntil(timeout: 5) { box.lsp.count == 1 })
        let loc: JSONValue = .object([
            "uri": .string(fileURI(root + "/defs.c")),
            "range": .object(["start": .object(["line": .number(40), "character": .number(5)]),
                              "end": .object(["line": .number(40), "character": .number(8)])]),
        ])
        let one = try #require(box.lsp.first)
        #expect(one.method == "textDocument/definition")
        #expect(one.params["position"] == .object(["line": .number(12), "character": .number(12)]))
        await s.handle(.lspResult(req: one.req, result: loc))
        #expect(await waitUntil(timeout: 5) { box.lsp.count == 2 })
        let two = box.lsp[1]
        #expect(two.method == "textDocument/definition")
        #expect(two.params["position"] == .object(["line": .number(11), "character": .number(5)]))
        await s.handle(.lspResult(req: two.req, result: .null))
        for _ in 0..<500 where await s.lsp.pendingCount > 0 { try await Task.sleep(for: .milliseconds(10)) }
        #expect(await s.lsp.pendingCount == 0)
        try await Task.sleep(for: .milliseconds(50))

        await s.handle(complete(4, root + "/main.c", line: 12, prefix, suffix))
        #expect(await waitUntil(timeout: 10) { box.all.contains { isDone($0, 4) } })
        let window = (36...67).map { "int d_\($0);\n" }.joined()
        #expect(contains(await s.lastPromptIds, chunkIds(tok, "defs.c", window)))
        // The cache stops repeated lookups of the same names.
        try await Task.sleep(for: .milliseconds(100))
        #expect(box.lsp.count == 2)
        await s.close()
    }
    @Test func lookupCacheIsKeyedByFileAndName() async throws {
        let tok = try await Fixtures.tokenizer()
        let engine = Engine(model: try Fixtures.tinyModel(), tokenizer: tok)
        let box = SentBox()
        let s = Session(engine: engine, settings: CompleteSettings(maxTokens: { _ in 2 })) { box.add($0) }
        let root = try tempRoot()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let prefix = "int main(void) {\n    return helper(", suffix = ");\n}\n"
        let loc: JSONValue = .object([
            "uri": .string(fileURI(root + "/defs.c")),
            "range": .object(["start": .object(["line": .number(2), "character": .number(5)]),
                              "end": .object(["line": .number(2), "character": .number(8)])]),
        ])
        let defs = "int helper(int a);\n"
        await s.handle(.buffer(BufferMsg(file: root + "/defs.c", version: 1, text: defs)))
        await s.handle(.buffer(BufferMsg(file: root + "/main.c", version: 1, text: prefix + suffix)))
        await s.handle(complete(1, root + "/main.c", line: 2, prefix, suffix))
        #expect(await waitUntil(timeout: 5) { box.lsp.count == 1 })
        await s.handle(.lspResult(req: box.lsp[0].req, result: loc))
        #expect(await waitUntil(timeout: 5) { box.lsp.count == 2 })
        await s.handle(.lspResult(req: box.lsp[1].req, result: .null))
        try await Task.sleep(for: .milliseconds(50))

        // A new version of the current buffer does not repeat the lookups.
        await s.handle(.buffer(BufferMsg(file: root + "/main.c", version: 2, text: prefix + "x" + suffix)))
        await s.handle(complete(2, root + "/main.c", line: 2, prefix, suffix))
        #expect(await waitUntil(timeout: 10) { box.all.contains { isDone($0, 2) } })
        try await Task.sleep(for: .milliseconds(200))
        #expect(box.lsp.count == 2)

        // A `buffer` message with the same text (BufEnter) does not repeat the lookup.
        await s.handle(.buffer(BufferMsg(file: root + "/defs.c", version: 2, text: defs)))
        await s.handle(complete(3, root + "/main.c", line: 2, prefix, suffix))
        #expect(await waitUntil(timeout: 10) { box.all.contains { isDone($0, 3) } })
        try await Task.sleep(for: .milliseconds(200))
        #expect(box.lsp.count == 2)
        #expect(await s.context.definitions == [FileLine(file: root + "/defs.c", line: 2)])

        // A change of the text of the file that holds the definition repeats the lookup of "helper" only.
        await s.handle(.buffer(BufferMsg(file: root + "/defs.c", version: 3, text: "int a;\nint helper(int);\n")))
        #expect(await s.context.definitions.isEmpty)
        await s.handle(complete(5, root + "/main.c", line: 2, prefix, suffix))
        #expect(await waitUntil(timeout: 5) { box.lsp.count == 3 })
        #expect(box.lsp[2].params["position"] == .object(["line": .number(2), "character": .number(12)]))
        await s.handle(.lspResult(req: box.lsp[2].req, result: loc))
        try await Task.sleep(for: .milliseconds(200))
        #expect(box.lsp.count == 3)
        await s.close()
    }

    @Test func cancelledCompleteSendsNoLookups() async throws {
        let tok = try await Fixtures.tokenizer()
        let engine = Engine(model: try Fixtures.tinyModel(), tokenizer: tok, piece: { _ in
            Thread.sleep(forTimeInterval: 0.01)
            return Data("x".utf8)
        })
        let box = SentBox()
        let s = Session(engine: engine, settings: CompleteSettings(maxTokens: { _ in 100 })) { box.add($0) }
        let root = try tempRoot()
        defer { try? FileManager.default.removeItem(atPath: root) }
        await s.handle(complete(1, root + "/main.c", line: 2, "int main(void) {\n    return helper(", ");\n}\n"))
        try await Task.sleep(for: .milliseconds(100))
        await s.handle(.cancel(id: .number(1)))
        try await Task.sleep(for: .milliseconds(500))
        #expect(box.lsp.isEmpty)
        #expect(!box.all.contains { isDone($0, 1) })
        await s.close()
    }
}
