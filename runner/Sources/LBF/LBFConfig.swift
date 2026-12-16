import Core

/// The `config` object of the `.lbf` header. The keys are in `docs/lbf-format.md`.
public struct LBFConfig: Decodable, Sendable {
    public var formatVersion: Int
    public var modelArgs: ModelArgs
    public var effBit: Double
    public var splitDims: [String: Int]
    public var embedding: EmbeddingInfo
    public var fimTokens: FimTokens
    public var gitCommit: String?

    enum CodingKeys: String, CodingKey {
        case formatVersion = "format_version"
        case modelArgs = "model_args"
        case effBit = "eff_bit"
        case splitDims = "split_dims"
        case embedding
        case fimTokens = "fim_tokens"
        case gitCommit = "git_commit"
    }
}

/// The Qwen2 model shape of the `.lbf` file.
public struct ModelArgs: Decodable, Sendable {
    public var hiddenSize: Int
    public var numHiddenLayers: Int
    public var numAttentionHeads: Int
    public var numKeyValueHeads: Int
    public var headDim: Int
    public var intermediateSize: Int
    public var vocabSize: Int
    public var maxPositionEmbeddings: Int
    public var ropeTheta: Double
    public var rmsNormEps: Double
    public var ropeTraditional: Bool
    public var tieWordEmbeddings: Bool
    public var ropeScaling: JSONValue?

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case intermediateSize = "intermediate_size"
        case vocabSize = "vocab_size"
        case maxPositionEmbeddings = "max_position_embeddings"
        case ropeTheta = "rope_theta"
        case rmsNormEps = "rms_norm_eps"
        case ropeTraditional = "rope_traditional"
        case tieWordEmbeddings = "tie_word_embeddings"
        case ropeScaling = "rope_scaling"
    }
}

/// The quantization of the tied embedding (MLX affine format).
public struct EmbeddingInfo: Decodable, Sendable {
    public var bits: Int
    public var groupSize: Int

    enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
    }
}
