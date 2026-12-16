import Core
import Foundation
import Tokenizers

/// The `Qwen/Qwen2.5-Coder-0.5B` tokenizer, loaded from a folder that holds
/// `tokenizer.json` and `tokenizer_config.json`.
public final class QwenTokenizer: Sendable {
    public let fim: FimTokens
    private let tokenizer: Tokenizer
    /// The ids of the added tokens (`added_tokens` in `tokenizer.json`).
    private let addedIds: Set<Int>
    /// The vocabulary size with the added tokens. It is `len(tok)` in Python.
    private let count: Int
    private static let byteOf: [Unicode.Scalar: UInt8] = makeByteOf()

    public init(folder: URL, fim: FimTokens) async throws {
        self.fim = fim
        tokenizer = try await AutoTokenizer.from(modelFolder: folder)
        let data = try Data(contentsOf: folder.appendingPathComponent("tokenizer.json"))
        let json = try JSONDecoder().decode(TokenizerJSON.self, from: data)
        addedIds = Set(json.addedTokens.map(\.id))
        count = Set(json.model.vocab.values).union(addedIds).count
    }

    /// The token ids of `s`. No special tokens are added.
    public func encode(_ s: String) -> [Int32] {
        tokenizer.encode(text: s, addSpecialTokens: false).map { Int32($0) }
    }

    /// The bytes of one token, through the inverse GPT-2 byte map.
    /// Special and added tokens, and ids out of the vocabulary, give empty data
    /// (same as `token_piece` in `lbfim/eval/generate.py`).
    public func piece(_ id: Int32) -> Data {
        let i = Int(id)
        guard i >= 0, i < count, !addedIds.contains(i), let token = tokenizer.convertIdToToken(i) else {
            return Data()
        }
        return Data(token.unicodeScalars.map { Self.byteOf[$0] ?? 0 })
    }

    /// The inverse of the GPT-2 byte-level BPE map (`bytes_to_unicode`), which Qwen uses.
    private static func makeByteOf() -> [Unicode.Scalar: UInt8] {
        var bs = Array(0x21...0x7E) + Array(0xA1...0xAC) + Array(0xAE...0xFF)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var map: [Unicode.Scalar: UInt8] = [:]
        for (b, c) in zip(bs, cs) {
            map[Unicode.Scalar(UInt32(c))!] = UInt8(b)
        }
        return map
    }
}

private struct TokenizerJSON: Decodable {
    struct Added: Decodable { var id: Int }
    struct Model: Decodable { var vocab: [String: Int] }
    var addedTokens: [Added]
    var model: Model

    enum CodingKeys: String, CodingKey {
        case addedTokens = "added_tokens"
        case model
    }
}
