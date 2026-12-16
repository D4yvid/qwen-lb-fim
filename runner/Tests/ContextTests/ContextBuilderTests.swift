import Context
import Core
import Foundation
import Prompt
import TestSupport
import Testing

/// `n` lines `<tag> <i>;`, each with a new line.
private func lines(_ tag: String, _ n: Int) -> String {
    (1...n).map { "int \(tag)_\($0);\n" }.joined()
}

/// The extra tokens that `buildInfillTokens` makes for `chunks`.
private func extraCount(_ tok: QwenTokenizer, _ chunks: [ExtraChunk]) -> Int {
    var n = 1 + tok.encode("myproject\n").count + 1 + tok.encode("filename\n").count
    for c in chunks { n += 1 + tok.encode(c.filename + "\n").count + tok.encode(c.text).count }
    return n
}

/// A builder with its own project index. The listing of `root` is ready.
private func ready(_ tok: QwenTokenizer, _ root: String,
                   budget: Int = ContextBuilder.defaultBudget) async -> ContextBuilder {
    let index = ProjectIndex()
    await index.refresh(root: root).value
    return ContextBuilder(tokenizer: tok, budget: budget, index: index)
}

@Suite struct ContextBuilderTests {
    @Test func defaultBudgetIsThe16kExtraTake() {
        #expect(ContextBuilder.extraBudget(nCtx: 16384, nBatch: 8192, nPredict: 128) == 7936)
        #expect(ContextBuilder.extraBudget(nCtx: 4096, nBatch: 2048, nPredict: 128) == 1792)
        #expect(ContextBuilder.defaultBudget == 7936)
        #expect(ContextBuilder.defaultMaxChunks == 48)
    }

    @Test func firstChunkAlwaysKept() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        var includes = ""
        for k in 0..<24 {
            try write(root, "inc/h\(k).h", lines("h\(k)", 200))
            includes += "#include \"h\(k).h\"\n"
        }
        let text = includes + "int main(void) {\n    return 0;\n}\n"
        let first = ExtraChunk(filename: "inc/new.h", text: "int changed(int a, int b);\n")
        let builder = await ready(tok, root, budget: 1792)
        let got = builder.chunks(file: root + "/main.c", text: text, cursor: VimPos(line: 26, col: 5),
                                 state: ContextState(), buffers: [:], first: first)
        #expect(got.last == first)
        #expect(got.count > 1)
        #expect(got.count <= 16)
        #expect(extraCount(tok, got) <= 1792)
        // llama.cpp does not cut the front of the extra tokens.
        let req = makeRequest(prefix: text, suffix: "", chunks: got)
        let ids = buildInfillTokens(tok, req, nCtx: 4096, nBatch: 2048)
        #expect(ids.first == tok.fim.rep)
    }

    @Test func atMost48Chunks() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        var includes = ""
        for k in 0..<60 {
            try write(root, "h\(k).h", "int h\(k);\n")
            includes += "#include \"h\(k).h\"\n"
        }
        let builder = await ready(tok, root)
        let got = builder.chunks(file: root + "/main.c", text: includes, cursor: VimPos(line: 1, col: 1),
                                 state: ContextState(), buffers: [:])
        #expect(got.count == 48)
    }

    @Test func chunksStableWhileTyping() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        var header = lines("pad", 100)
        header += "int alpha_value;\nint beta_value;\nint gamma_value;\n"
        header += lines("tail", 100)
        try write(root, "big.h", header)
        let a = "#include \"big.h\"\nint f(void) {\n    return alpha_value + beta_value;\n    \n}\n"
        let b = "#include \"big.h\"\nint f(void) {\n    return alpha_value + beta_value;\n    gamma_va\n}\n"
        let builder = await ready(tok, root)
        let ca = builder.chunks(file: root + "/f.c", text: a, cursor: VimPos(line: 4, col: 5),
                                state: ContextState(), buffers: [:])
        let cb = builder.chunks(file: root + "/f.c", text: b, cursor: VimPos(line: 4, col: 13),
                                state: ContextState(), buffers: [:])
        #expect(ca == cb)
        // The window of a long file holds the names that the current file uses.
        let chunk = try #require(ca.first)
        #expect(chunk.filename == "big.h")
        #expect(chunk.text.split(separator: "\n").count == 32)
        #expect(chunk.text.contains("alpha_value") && chunk.text.contains("beta_value"))
    }

    @Test func layoutPutsHighestPriorityLast() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        try write(root, "src/token.h", "int token(void);\n")
        try write(root, "src/recent.c", lines("r", 100))
        try write(root, "src/defs.c", lines("d", 100))
        let text = "#include \"token.h\"\nint main(void) {\n    return token();\n}\n"
        var state = ContextState()
        state.noteEdit(file: root + "/src/recent.c", line: 50)
        state.noteDefinition(file: root + "/src/defs.c", line: 40)
        let first = ExtraChunk(filename: "src/new.h", text: "int n(void);\n")
        let builder = await ready(tok, root)
        let got = builder.chunks(file: root + "/src/main.c", text: text, cursor: VimPos(line: 3, col: 5),
                                 state: state, buffers: [:], first: first)
        #expect(got.map(\.filename) == ["src/defs.c", "src/recent.c", "src/token.h", "src/new.h"])
        // A recent buffer gives 32 lines around its edit line. A definition gives lines line - 4 to line + 27.
        let recent = got[1].text.split(separator: "\n")
        #expect(recent.count == 32 && recent.first == "int r_34;" && recent.last == "int r_65;")
        let defs = got[0].text.split(separator: "\n")
        #expect(defs.count == 32 && defs.first == "int d_36;" && defs.last == "int d_67;")
        #expect(got[2].text == "int token(void);\n")
    }

    @Test func budgetDropsLowPriorityFirst() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        try write(root, "token.h", "int token(void);\n")
        try write(root, "defs.c", lines("d", 100))
        let text = "#include \"token.h\"\nint main(void) { return token(); }\n"
        var state = ContextState()
        state.noteDefinition(file: root + "/defs.c", line: 40)
        let small = extraCount(tok, [ExtraChunk(filename: "token.h", text: "int token(void);\n")])
        let builder = await ready(tok, root, budget: small + 10)
        let got = builder.chunks(file: root + "/main.c", text: text, cursor: VimPos(line: 2, col: 1),
                                 state: state, buffers: [:])
        #expect(got.map(\.filename) == ["token.h"])
    }

    @Test func overlapAndCurrentFileAreSkipped() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        try write(root, "util.c", lines("u", 100))
        var state = ContextState()
        state.noteEdit(file: root + "/main.c", line: 2)
        state.noteEdit(file: root + "/util.c", line: 50)
        state.noteDefinition(file: root + "/util.c", line: 52)  // overlaps the recent chunk
        state.noteDefinition(file: root + "/util.c", line: 90)
        state.noteDefinition(file: root + "/main.c", line: 1)
        let builder = await ready(tok, root)
        let got = builder.chunks(file: root + "/main.c", text: "int main;\nint x;\n", cursor: VimPos(line: 2, col: 1),
                                 state: state, buffers: [:])
        #expect(got.map(\.filename) == ["util.c", "util.c"])
        #expect(got[0].text.hasPrefix("int u_69;"))  // definition at 90: lines 69 to 100
        #expect(got[1].text.hasPrefix("int u_34;"))  // recent at 50
    }

    @Test func itemsOutsideTheRootOrInNodeModulesAreDropped() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        let outside = try tempProject()
        defer {
            try? FileManager.default.removeItem(atPath: root)
            try? FileManager.default.removeItem(atPath: outside)
        }
        try write(root, "node_modules/lib/index.d.ts", "export declare const x: number;\n")
        try write(outside, "stdio.h", "int printf(const char *, ...);\n")
        try write(root, "inside.c", "int inside;\n")
        var state = ContextState()
        state.noteDefinition(file: root + "/node_modules/lib/index.d.ts", line: 1)
        state.noteDefinition(file: outside + "/stdio.h", line: 1)
        state.noteEdit(file: outside + "/stdio.h", line: 1)
        state.noteDefinition(file: root + "/inside.c", line: 1)
        let builder = await ready(tok, root)
        let got = builder.chunks(file: root + "/main.c", text: "int main;\n", cursor: VimPos(line: 1, col: 1),
                                 state: state, buffers: [:])
        #expect(got == [ExtraChunk(filename: "inside.c", text: "int inside;\n")])
    }

    @Test func recentKeepsOneEntryPerFileNewestFirst() {
        var state = ContextState()
        for k in 0..<20 { state.noteEdit(file: "/p/f\(k).c", line: k) }
        state.noteEdit(file: "/p/f5.c", line: 99)
        #expect(state.recent.count == 16)
        #expect(state.recent.first == FileLine(file: "/p/f5.c", line: 99))
        #expect(state.recent.filter { $0.file == "/p/f5.c" }.count == 1)
    }

    @Test func bufferWinsOverDisk() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        try write(root, "token.h", "int old_disk_copy;\n")
        let text = "#include \"token.h\"\nint main;\n"
        let builder = await ready(tok, root)
        let got = builder.chunks(file: root + "/token.c", text: text, cursor: VimPos(line: 2, col: 1),
                                 state: ContextState(), buffers: [root + "/token.h": "int new_buffer;\n"])
        #expect(got == [ExtraChunk(filename: "token.h", text: "int new_buffer;\n")])
    }

    @Test func linkedBufferWithoutDiskFileIsUsed() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let builder = await ready(tok, root)
        let got = builder.chunks(file: root + "/a.ts", text: "import { b } from \"./b.js\";\n",
                                 cursor: VimPos(line: 1, col: 1), state: ContextState(),
                                 buffers: [root + "/b.ts": "export const b = 1;\n"])
        #expect(got == [ExtraChunk(filename: "b.ts", text: "export const b = 1;\n")])
    }

    @Test func missingLinkedFileIsSkipped() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        try write(root, "there.h", "int there;\n")
        var state = ContextState()
        state.noteEdit(file: root + "/gone.c", line: 3)
        state.noteDefinition(file: root + "/gone.h", line: 3)
        let text = "#include \"gone.h\"\n#include \"there.h\"\nint main;\n"
        let builder = await ready(tok, root)
        let got = builder.chunks(file: root + "/main.c", text: text, cursor: VimPos(line: 3, col: 1),
                                 state: state, buffers: [:])
        #expect(got == [ExtraChunk(filename: "there.h", text: "int there;\n")])
    }

    @Test func diskTextDropsCarriageReturns() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        try write(root, "w.h", "int a;\r\nint b;\r\n")
        let builder = await ready(tok, root)
        let got = builder.chunks(file: root + "/m.c", text: "#include \"w.h\"\n", cursor: VimPos(line: 1, col: 1),
                                 state: ContextState(), buffers: [:])
        #expect(got == [ExtraChunk(filename: "w.h", text: "int a;\nint b;\n")])
    }

    @Test func definitionLookupsSkipKeywords() {
        let text = "int helper(int a);\nstatic int compute(struct item *it) {\n    return helper(it->count) + total_va\n}\n"
        // The cursor is after "total_va". That word is not complete, so it is not looked up.
        let got = definitionLookups(text: text, cursor: VimPos(line: 3, col: 40))
        #expect(got == [VimPos(line: 3, col: 12), VimPos(line: 3, col: 23), VimPos(line: 2, col: 12),
                        VimPos(line: 2, col: 27)])
        // No keywords: return, static, int, struct.
        let ts = "export const value = await load();\n"
        #expect(definitionLookups(text: ts, cursor: VimPos(line: 1, col: 35)) == [VimPos(line: 1, col: 14),
                                                                                   VimPos(line: 1, col: 28)])
        #expect(definitionLookups(text: "", cursor: VimPos(line: 1, col: 1)).isEmpty)
    }
}
