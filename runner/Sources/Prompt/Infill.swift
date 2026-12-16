import Core

/// One extra chunk of context from another file.
public struct ExtraChunk: Codable, Equatable, Sendable {
    public var filename: String
    public var text: String

    public init(filename: String, text: String) {
        self.filename = filename
        self.text = text
    }
}

/// The fields of a llama.cpp `/infill` request.
public struct InfillRequest: Codable, Equatable, Sendable {
    public var inputPrefix: String
    public var inputSuffix: String
    public var prompt: String
    public var inputExtra: [ExtraChunk]

    public init(inputPrefix: String, inputSuffix: String, prompt: String, inputExtra: [ExtraChunk]) {
        self.inputPrefix = inputPrefix
        self.inputSuffix = inputSuffix
        self.prompt = prompt
        self.inputExtra = inputExtra
    }
}

/// The token layout that llama.cpp makes for `/infill` (`format_prompt_infill`,
/// with `spm_infill = false`). Port of `build_infill_tokens` in `lbfim/infill.py`.
/// Each piece is tokenized alone, then the token lists are joined.
/// The defaults are the runner context (n_ctx 16384, n_batch 8192). The Python defaults are
/// 4096 and 2048, so a parity test with Python must pass these values.
public func buildInfillTokens(
    _ tok: QwenTokenizer, _ req: InfillRequest,
    nCtx: Int = 16384, nBatch: Int = 8192, nPredict: Int = 128
) -> [Int32] {
    let fim = tok.fim
    var tokensPrefix = tok.encode(req.inputPrefix)
    var tokensSuffix = tok.encode(req.inputSuffix)
    let tokensPrompt = tok.encode(req.prompt)

    // Repo-level pattern: REP myproject, SEP file + chunk for each chunk,
    // then SEP for the current file.
    var extra = [fim.rep] + tok.encode("myproject\n")
    for chunk in req.inputExtra {
        extra += [fim.sep] + tok.encode(chunk.filename + "\n")
        extra += tok.encode(chunk.text)
    }
    extra += [fim.sep] + tok.encode("filename\n")

    // Prefix and suffix share one batch at a 3:1 ratio.
    let nPrefixTake = min(tokensPrefix.count, 3 * (nBatch / 4))
    let nSuffixTake = min(tokensSuffix.count, max(0, nBatch / 4 - (2 + tokensPrompt.count)))
    // Extra chunks fill the rest of the context. The last tokens stay.
    let nExtraTake = min(max(0, nCtx - nBatch - 2 * nPredict), extra.count)

    tokensPrefix = Array(tokensPrefix.suffix(nPrefixTake))
    tokensSuffix = Array(tokensSuffix.prefix(nSuffixTake))

    var out = Array(extra.suffix(nExtraTake))
    out += [fim.pre] + tokensPrefix + tokensPrompt
    out += [fim.suf] + tokensSuffix
    out.append(fim.mid)
    return out
}
