import Core
import Foundation
import Prompt
import Runner
import TestSupport
import Testing

extension RunnerGPUTests {
    @Suite struct GeneratorTests {
        /// The FIM stop ids of the tiny model.
        private static func stopIds(_ tok: QwenTokenizer) -> Set<Int32> { [tok.fim.eot, tok.fim.sep] }

        @Test func generateMatchesMLX() async throws {
            let tok = try await Fixtures.tokenizer()
            let model = try Fixtures.tinyModel(kvBits: 16)
            let cases = try Fixtures.jsonLines("generate.jsonl")
            #expect(cases.count == 20)
            #expect(cases.filter { $0.chunks.isEmpty }.count >= 5)
            for c in cases {
                let source = c["source"]!.string!
                let req = makeRequest(prefix: c["prefix"]!.string!, suffix: c["suffix"]!.string!, chunks: c.chunks)
                let prompt = buildInfillTokens(tok, req, nCtx: 4096, nBatch: 2048)
                #expect(prompt == c.ids("prompt_ids"), "\(source): prompt")
                let wantPieces = c["pieces_b64"]!.array!.map { Data(base64Encoded: $0.string!)! }
                let wantText = c["text"]!.string!
                let nIndent = c["n_indent"]!.int!

                // No n_indent: every piece of the MLX greedy decode.
                var ids: [Int32] = []
                let options = GenerateOptions(maxTokens: 32, stopIds: Self.stopIds(tok))
                let all = try generate(model: model, slot: 0, prompt: prompt, options: options,
                                       piece: { ids.append($0); return tok.piece($0) }, isCancelled: { false })
                #expect(ids == c.ids("token_ids").prefix(ids.count).map { $0 }, "\(source): ids")
                #expect(all.pieces == wantPieces, "\(source): pieces")
                #expect(all.promptTokens == prompt.count)
                #expect(all.stop == (wantPieces.count < 32 ? .stopToken : .maxTokens), "\(source): stop")

                // With n_indent: the text of server_indent_stop, and the pieces up to the stop.
                let cut = try generate(model: model, slot: 0, prompt: prompt,
                                       options: GenerateOptions(maxTokens: 32, nIndent: nIndent, stopIds: Self.stopIds(tok)),
                                       piece: tok.piece, isCancelled: { false })
                #expect(cut.text.unicodeScalars.elementsEqual(wantText.unicodeScalars), "\(source): text")
                #expect(Array(wantPieces.prefix(cut.pieces.count)) == cut.pieces, "\(source): cut pieces")
                #expect(cut.reusedTokens == prompt.count - 1, "\(source): the second call reuses the prompt")
            }
        }

        @Test func stopTokenAddsEmptyPiece() async throws {
            let tok = try await Fixtures.tokenizer()
            let model = try Fixtures.tinyModel(kvBits: 16)
            let prompt = tok.encode("int main(void) {\n")
            let first = try generate(model: model, slot: 0, prompt: prompt, options: GenerateOptions(maxTokens: 1, stopIds: []),
                                     piece: tok.piece, isCancelled: { false })
            #expect(first.stop == .maxTokens)
            #expect(first.pieces.count == 1)
            var seen: [Int32] = []
            let stop = Int32(try #require(Array(try model.allLogits(slot: 1, tokens: prompt).last!.enumerated())
                .max { $0.element < $1.element }?.offset))
            let r = try generate(model: model, slot: 0, prompt: prompt, options: GenerateOptions(maxTokens: 8, stopIds: [stop]),
                                 piece: { seen.append($0); return Data("x".utf8) }, isCancelled: { false })
            #expect(r.stop == .stopToken)
            #expect(r.pieces == [Data()])
            #expect(seen.isEmpty, "a stop token gets no piece call")
            #expect(r.text == "")
        }

        @Test func cancelStopsWithinOneStep() async throws {
            let tok = try await Fixtures.tokenizer()
            let model = try Fixtures.tinyModel(kvBits: 16)
            var calls = 0
            let r = try generate(model: model, slot: 0, prompt: tok.encode("int x = "),
                                 options: GenerateOptions(maxTokens: 32, stopIds: []),
                                 piece: { _ in calls += 1; return Data("a".utf8) }, isCancelled: { calls >= 3 })
            #expect(r.stop == .cancelled)
            #expect(r.pieces.count == 3)
            #expect(calls == 3)
        }

        @Test func cancelBeforeThePromptGivesNoPieces() async throws {
            let tok = try await Fixtures.tokenizer()
            let model = try Fixtures.tinyModel(kvBits: 16)
            let r = try generate(model: model, slot: 0, prompt: tok.encode("int x = "),
                                 options: GenerateOptions(maxTokens: 32, stopIds: []),
                                 piece: { _ in Data("a".utf8) }, isCancelled: { true })
            #expect(r.stop == .cancelled)
            #expect(r.pieces.isEmpty)
        }

        @Test func indentStopEndsGeneration() async throws {
            let tok = try await Fixtures.tokenizer()
            let model = try Fixtures.tinyModel(kvBits: 16)
            let script = ["a\n", "  b\n", "c", "d", "e"].map { Data($0.utf8) }
            var calls = 0
            let r = try generate(model: model, slot: 0, prompt: tok.encode("x"),
                                 options: GenerateOptions(maxTokens: 32, nIndent: 2, stopIds: []),
                                 piece: { _ in calls += 1; return script[calls - 1] }, isCancelled: { false })
            #expect(r.stop == .indent)
            #expect(r.pieces.count == 4)
            #expect(r.text == "a\n  b\n")
        }

        @Test func timeStopNeedsNewLine() async throws {
            let tok = try await Fixtures.tokenizer()
            let model = try Fixtures.tinyModel(kvBits: 16)
            let prompt = tok.encode("x")
            // Each piece takes 3 ms, so the 1 ms limit has passed at piece 1. The stop waits for a new line.
            var calls = 0
            let r = try generate(model: model, slot: 0, prompt: prompt,
                                 options: GenerateOptions(maxTokens: 20, tMaxPredictMs: 1, stopIds: []),
                                 piece: { _ in
                                     calls += 1
                                     Thread.sleep(forTimeInterval: 0.003)
                                     return Data((calls == 5 ? "b\n" : "a").utf8)
                                 }, isCancelled: { false })
            #expect(r.stop == .time)
            #expect(r.pieces.count == 5)
            #expect(r.text == "aaaab\n")

            // No new line: no time stop.
            let noLine = try generate(model: model, slot: 0, prompt: prompt,
                                      options: GenerateOptions(maxTokens: 6, tMaxPredictMs: 1, stopIds: []),
                                      piece: { _ in Thread.sleep(forTimeInterval: 0.003); return Data("a".utf8) },
                                      isCancelled: { false })
            #expect(noLine.stop == .maxTokens)
            #expect(noLine.pieces.count == 6)

            // A limit of 0 turns the time stop off.
            let off = try generate(model: model, slot: 0, prompt: prompt,
                                   options: GenerateOptions(maxTokens: 6, stopIds: []),
                                   piece: { _ in Thread.sleep(forTimeInterval: 0.003); return Data("\n".utf8) },
                                   isCancelled: { false })
            #expect(off.stop == .maxTokens)
        }
    }
}
