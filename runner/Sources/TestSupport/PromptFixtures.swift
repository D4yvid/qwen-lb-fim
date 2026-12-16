import Core
import Foundation
import LBF
import Prompt

extension Fixtures {
    /// The tokenizer of the tiny model: `tiny/tokenizer`, with the FIM ids of `tiny/model.lbf`.
    public static func tokenizer() async throws -> QwenTokenizer {
        let fim = try LBFFile(url: url("tiny/model.lbf")).config.fimTokens
        return try await QwenTokenizer(folder: url("tiny/tokenizer"), fim: fim)
    }

    /// The JSON objects of a JSON Lines fixture, one for each line that is not empty.
    public static func jsonLines(_ relative: String) throws -> [JSONValue] {
        let text = try String(contentsOf: url(relative), encoding: .utf8)
        let decoder = JSONDecoder()
        return try text.split(separator: "\n").map { line in
            try decoder.decode(JSONValue.self, from: Data(line.utf8))
        }
    }
}

extension JSONValue {
    /// The `chunks` field of a `prompts.jsonl` case: a list of `[filename, text]`.
    public var chunks: [ExtraChunk] {
        (self["chunks"]?.array ?? []).map { ExtraChunk(filename: $0[0]!.string!, text: $0[1]!.string!) }
    }

    /// The `ids` field of a `prompts.jsonl` case.
    public var ids: [Int32] {
        (self["ids"]?.array ?? []).map { Int32($0.int!) }
    }
}
