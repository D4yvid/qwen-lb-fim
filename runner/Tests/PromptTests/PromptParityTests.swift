import Core
import Foundation
import Prompt
import TestSupport
import Testing

@Test func promptIdsMatchPython() async throws {
    let tok = try await Fixtures.tokenizer()
    var n = 0
    for c in try Fixtures.jsonLines("prompts.jsonl") {
        let req = makeRequest(prefix: c["prefix"]!.string!, suffix: c["suffix"]!.string!, chunks: c.chunks)
        let source = c["source"]!.string!
        #expect(req.inputPrefix.unicodeScalars.elementsEqual(c["input_prefix"]!.string!.unicodeScalars), "\(source)")
        #expect(req.inputSuffix.unicodeScalars.elementsEqual(c["input_suffix"]!.string!.unicodeScalars), "\(source)")
        #expect(req.prompt.unicodeScalars.elementsEqual(c["prompt"]!.string!.unicodeScalars), "\(source)")
        // The Python fixture uses the build_infill_tokens defaults (n_ctx 4096, n_batch 2048).
        #expect(buildInfillTokens(tok, req, nCtx: 4096, nBatch: 2048) == c.ids, "\(source)")
        n += 1
    }
    #expect(n >= 130)
}

@Test func defaultLayoutIsTheLongContext() async throws {
    let tok = try await Fixtures.tokenizer()
    let c = try #require(try Fixtures.jsonLines("prompts.jsonl").first {
        $0["source"]!.string! == "synthetic: 5000 lines, 16 chunks"
    })
    let req = makeRequest(prefix: c["prefix"]!.string!, suffix: c["suffix"]!.string!, chunks: c.chunks)
    let short = buildInfillTokens(tok, req, nCtx: 4096, nBatch: 2048)
    #expect(buildInfillTokens(tok, req) == buildInfillTokens(tok, req, nCtx: 16384, nBatch: 8192))
    #expect(buildInfillTokens(tok, req).count > short.count)
}

@Test func piecesMatchPython() async throws {
    let tok = try await Fixtures.tokenizer()
    let ref = try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: Fixtures.url("pieces.json")))
    let ids = ref["ids"]!.array!.map { Int32($0.int!) }
    let pieces = ref["pieces_b64"]!.array!.map { Data(base64Encoded: $0.string!)! }
    #expect(ids.count == 2000)
    for (id, piece) in zip(ids, pieces) {
        #expect(tok.piece(id) == piece, "id \(id)")
    }
}

@Test func encodeAddsNoSpecialTokens() async throws {
    let tok = try await Fixtures.tokenizer()
    #expect(tok.encode("") == [])
    #expect(!tok.encode("int x;").contains(tok.fim.eot))
}
