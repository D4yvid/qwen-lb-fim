import Core
import Foundation
import LBF
import Metal

/// An error of the model load or of a model call.
public enum ModelError: Error, CustomStringConvertible {
    case unsupported(String)
    case badTensor(String)
    case badSlot(Int)
    case badTokens(String)
    case contextFull(Int)

    public var description: String {
        switch self {
        case .unsupported(let what): return "unsupported model: \(what)"
        case .badTensor(let what): return "bad tensor: \(what)"
        case .badSlot(let slot): return "no KV cache slot \(slot)"
        case .badTokens(let what): return "bad tokens: \(what)"
        case .contextFull(let n): return "the context is full (\(n) tokens)"
        }
    }
}

/// The result of `Model.prefill`.
public struct PrefillResult {
    /// The logits of the last prompt token (vocab values).
    public let logits: [Float]
    /// The number of prompt tokens that the call took from the slot cache.
    public let reused: Int
}

/// The Qwen2 decoder of a `.lbf` file on Metal, with LittleBit linears and a KV cache.
///
/// The layer order is the order of mlx-lm `qwen2`. All tensors are views of one `bytesNoCopy`
/// buffer on the file map. Each slot has its own KV cache and its own list of cached tokens.
/// Slot 0 serves completions and holds `maxContext` tokens. The other slots serve rules and hold
/// `min(maxContext, ruleContext)` tokens.
///
/// The class is not thread safe. The caller must not call two methods at the same time.
public final class Model {
    /// The number of tokens in one prefill batch.
    public static let defaultBatchSize = 512
    /// The default context of the completion slot (slot 0).
    public static let defaultMaxContext = 16384
    /// The default context of the rule slots (slot 1 and later).
    public static let defaultRuleContext = 8192
    /// The number of logits rows that `allLogits` computes in one command buffer.
    private static let logitsChunk = 64

    public let config: LBFConfig
    public let kvBits: Int
    /// The context of slot 0. It is also the largest context of all slots.
    public let maxContext: Int
    public let slots: Int
    /// The number of tokens that each slot can hold.
    public let slotContexts: [Int]
    public let batchSize: Int

    /// The token ids in the KV cache of each slot. Position `p` of the cache holds token `p`.
    public private(set) var cachedTokens: [[Int32]]

    /// The bytes of the KV cache buffers.
    public var kvCacheBytes: Int { cache.bytes }
    /// The bytes of the scratch buffers (activations of one batch, token ids, positions and one logits row).
    public var scratchBytes: Int {
        [ids, positions, h, xn, mid, ya, yb, q, kTmp, vTmp, attn, y, gateBuf, upBuf, act, logits]
            .reduce(0) { $0 + $1.length }
    }

    private struct Layer {
        let inputNorm, postNorm: BufferRef
        let q, k, v, o, gate, up, down: Linear
    }

    private let context: MetalContext
    private let kernels: Kernels
    private let file: LBFFile
    private let weights: MTLBuffer
    private let cache: KVCache
    private let layers: [Layer]
    private let embedWeight, embedScales, embedBiases, finalNorm: BufferRef

    private let hidden, nHeads, nKV, headDim, intermediate, vocab, groupSize: Int
    private let eps, theta: Float

    // Scratch buffers for one batch. The encoder is serial, so the layers reuse them.
    private let ids, positions: MTLBuffer
    private let h, xn, mid, ya, yb, q, kTmp, vTmp, attn, y, gateBuf, upBuf, act: MTLBuffer
    private let logits: MTLBuffer

    public init(file: LBFFile, context: MetalContext, kvBits: Int = 8, maxContext: Int = Model.defaultMaxContext,
                slots: Int = 2, ruleContext: Int = Model.defaultRuleContext,
                batchSize: Int = Model.defaultBatchSize) throws {
        let c = file.config
        let a = c.modelArgs
        try Self.check(c, kvBits: kvBits, maxContext: maxContext, slots: slots, ruleContext: ruleContext,
                       batchSize: batchSize)
        self.config = c
        self.kvBits = kvBits
        self.maxContext = maxContext
        self.slots = slots
        self.slotContexts = (0..<slots).map { $0 == 0 ? maxContext : min(maxContext, ruleContext) }
        self.batchSize = batchSize
        self.cachedTokens = Array(repeating: [], count: slots)
        self.context = context
        self.kernels = try Kernels(context: context)
        self.file = file
        self.hidden = a.hiddenSize
        self.nHeads = a.numAttentionHeads
        self.nKV = a.numKeyValueHeads
        self.headDim = a.headDim
        self.intermediate = a.intermediateSize
        self.vocab = a.vocabSize
        self.groupSize = c.embedding.groupSize
        self.eps = Float(a.rmsNormEps)
        self.theta = Float(a.ropeTheta)

        let weights = try context.weightBuffer(file)
        self.weights = weights
        let binder = Binder(file: file, buffer: weights)
        embedWeight = try binder.tensor("model.embed_tokens.weight", .u32, [a.vocabSize, a.hiddenSize / 8])
        let groups = a.hiddenSize / c.embedding.groupSize
        embedScales = try binder.tensor("model.embed_tokens.scales", .f16, [a.vocabSize, groups])
        embedBiases = try binder.tensor("model.embed_tokens.biases", .f16, [a.vocabSize, groups])
        finalNorm = try binder.tensor("model.norm.weight", .f16, [a.hiddenSize])
        let qDim = a.numAttentionHeads * a.headDim, kvDim = a.numKeyValueHeads * a.headDim
        layers = try (0..<a.numHiddenLayers).map { l in
            let p = "model.layers.\(l)"
            let lin = { (name: String, inF: Int, outF: Int, bias: Bool) in
                try binder.linear("\(p).\(name)", inF, outF, bias: bias, split: c.splitDims["\(p).\(name)"])
            }
            return Layer(
                inputNorm: try binder.tensor("\(p).input_layernorm.weight", .f16, [a.hiddenSize]),
                postNorm: try binder.tensor("\(p).post_attention_layernorm.weight", .f16, [a.hiddenSize]),
                q: try lin("self_attn.q_proj", a.hiddenSize, qDim, true),
                k: try lin("self_attn.k_proj", a.hiddenSize, kvDim, true),
                v: try lin("self_attn.v_proj", a.hiddenSize, kvDim, true),
                o: try lin("self_attn.o_proj", qDim, a.hiddenSize, false),
                gate: try lin("mlp.gate_proj", a.hiddenSize, a.intermediateSize, false),
                up: try lin("mlp.up_proj", a.hiddenSize, a.intermediateSize, false),
                down: try lin("mlp.down_proj", a.intermediateSize, a.hiddenSize, false))
        }
        cache = try KVCache(device: context.device, bits: kvBits, slotContexts: slotContexts,
                            layers: a.numHiddenLayers, nKV: a.numKeyValueHeads, headDim: a.headDim)

        let all = layers.flatMap { [$0.q, $0.k, $0.v, $0.o, $0.gate, $0.up, $0.down] }
        let maxSplit = all.map(\.split).max() ?? 1
        let maxOut = all.map(\.outFeatures).max() ?? 1
        let b = batchSize
        func scratch(_ bytes: Int, _ what: String) throws -> MTLBuffer {
            guard let buf = context.device.makeBuffer(length: max(bytes, 1), options: .storageModeShared) else {
                throw MetalError.noBuffer("\(what), \(bytes) bytes")
            }
            return buf
        }
        ids = try scratch(maxContext * 4, "token ids")
        positions = try scratch(maxContext * 4, "positions")
        let pos = positions.contents().bindMemory(to: Int32.self, capacity: maxContext)
        for i in 0..<maxContext { pos[i] = Int32(i) }
        h = try scratch(b * hidden * 4, "residual stream")
        xn = try scratch(b * hidden * 2, "norm output")
        mid = try scratch(b * maxSplit * 2, "LittleBit middle")
        ya = try scratch(b * maxOut * 2, "main branch output")
        yb = try scratch(b * maxOut * 2, "residual branch output")
        q = try scratch(b * qDim * 2, "queries")
        kTmp = try scratch(b * kvDim * 2, "new keys")
        vTmp = try scratch(b * kvDim * 2, "new values")
        attn = try scratch(b * qDim * 2, "attention output")
        y = try scratch(b * hidden * 2, "block output")
        gateBuf = try scratch(b * intermediate * 2, "gate")
        upBuf = try scratch(b * intermediate * 2, "up")
        act = try scratch(b * intermediate * 2, "MLP activation")
        logits = try scratch(vocab * 4, "logits")
    }

    /// Runs `tokens` in `slot` and returns the logits of the last token.
    ///
    /// The call takes the longest common token prefix from the slot cache. When the slot cache holds
    /// the whole prompt, the call runs the last token again to get its logits.
    public func prefill(slot: Int, tokens: [Int32]) throws -> PrefillResult {
        try checkSlot(slot)
        try checkTokens(tokens, slot: slot)
        let old = cachedTokens[slot]
        var common = 0
        while common < min(old.count, tokens.count) && old[common] == tokens[common] { common += 1 }
        common = min(common, tokens.count - 1)
        let row = try run(slot: slot, tokens: tokens, from: common)
        return PrefillResult(logits: row, reused: common)
    }

    /// Runs one token after the cached tokens of `slot` and returns its logits.
    public func decode(slot: Int, token: Int32) throws -> [Float] {
        try checkSlot(slot)
        let tokens = cachedTokens[slot] + [token]
        try checkTokens(tokens, slot: slot)
        return try run(slot: slot, tokens: tokens, from: tokens.count - 1)
    }

    /// The logits of each position of `tokens`. For tests: the call clears the slot first.
    ///
    /// The call makes its own logits buffer of `logitsChunk` rows and releases it at the end,
    /// so the default model keeps one logits row only.
    public func allLogits(slot: Int, tokens: [Int32]) throws -> [[Float]] {
        try checkSlot(slot)
        try checkTokens(tokens, slot: slot)
        let chunk = context.buffer(length: Self.logitsChunk * vocab * 4)
        resetSlot(slot)
        writeIds(tokens, from: 0)
        var rows: [[Float]] = []
        var start = 0
        while start < tokens.count {
            let count = min(batchSize, tokens.count - start)
            try context.run { enc in try encodeBatch(enc, slot: slot, start: start, count: count) }
            var t = 0
            while t < count {
                let n = min(Self.logitsChunk, count - t)
                try context.run { enc in
                    for i in 0..<n { encodeLogits(enc, row: t + i, out: BufferRef(chunk, offset: i * vocab * 4)) }
                }
                for i in 0..<n { rows.append(readLogits(BufferRef(chunk, offset: i * vocab * 4))) }
                t += n
            }
            start += count
            cachedTokens[slot] = Array(tokens[..<start])
        }
        return rows
    }

    /// Clears the cached tokens of `slot`.
    public func resetSlot(_ slot: Int) {
        cachedTokens[slot] = []
    }

    // MARK: - Forward pass

    /// Runs `tokens[from...]` in batches in one command buffer, and returns the logits of the last token.
    private func run(slot: Int, tokens: [Int32], from: Int) throws -> [Float] {
        cachedTokens[slot] = Array(tokens[..<from])
        writeIds(tokens, from: from)
        var lastCount = 0
        try context.run { enc in
            var start = from
            while start < tokens.count {
                let count = min(batchSize, tokens.count - start)
                try encodeBatch(enc, slot: slot, start: start, count: count)
                start += count
                lastCount = count
            }
            encodeLogits(enc, row: lastCount - 1, out: BufferRef(logits))
        }
        cachedTokens[slot] = tokens
        return readLogits(BufferRef(logits))
    }

    /// Encodes the decoder for the tokens at positions `start ..< start + count` of `slot`.
    /// After the call, `xn` holds the final norm of each token of the batch.
    private func encodeBatch(_ enc: MTLComputeCommandEncoder, slot: Int, start: Int, count: Int) throws {
        let k = kernels
        let hRef = BufferRef(h), xnRef = BufferRef(xn), yRef = BufferRef(y)
        let pos = BufferRef(positions, offset: start * 4)
        k.embedRows(enc, weight: embedWeight, scales: embedScales, biases: embedBiases,
                    ids: BufferRef(ids, offset: start * 4), count: count, dim: hidden, groupSize: groupSize, out: hRef)
        for (l, layer) in layers.enumerated() {
            // Attention block.
            k.rmsNorm(enc, x: hRef, weight: layer.inputNorm, eps: eps, tokens: count, dim: hidden, out: xnRef)
            linear(enc, layer.q, x: xnRef, tokens: count, out: BufferRef(q))
            let newK = cache.keys(slot: slot, layer: l, position: start)
            let newV = cache.values(slot: slot, layer: l, position: start)
            // The 16-bit cache gets the new keys and values directly. The 8-bit cache gets them through kvQuantize.
            let kDest = kvBits == 16 ? newK.data : BufferRef(kTmp)
            let vDest = kvBits == 16 ? newV.data : BufferRef(vTmp)
            linear(enc, layer.k, x: xnRef, tokens: count, out: kDest)
            linear(enc, layer.v, x: xnRef, tokens: count, out: vDest)
            k.rope(enc, x: BufferRef(q), positions: pos, tokens: count, heads: nHeads, headDim: headDim, theta: theta)
            k.rope(enc, x: kDest, positions: pos, tokens: count, heads: nKV, headDim: headDim, theta: theta)
            if kvBits == 8 {
                k.kvQuantize(enc, x: kDest, heads: count * nKV, headDim: headDim, outQ: newK.data,
                             outScale: newK.scales!, outBias: newK.biases!)
                k.kvQuantize(enc, x: vDest, heads: count * nKV, headDim: headDim, outQ: newV.data,
                             outScale: newV.scales!, outBias: newV.biases!)
            }
            k.attention(enc, q: BufferRef(q), kCache: cache.keys(slot: slot, layer: l),
                        vCache: cache.values(slot: slot, layer: l), kvBits: kvBits, positions: pos, tokens: count,
                        nHeads: nHeads, nKV: nKV, headDim: headDim, out: BufferRef(attn))
            linear(enc, layer.o, x: BufferRef(attn), tokens: count, out: yRef)
            k.addResidual(enc, h: hRef, y: yRef, count: count * hidden)
            // MLP block.
            k.rmsNorm(enc, x: hRef, weight: layer.postNorm, eps: eps, tokens: count, dim: hidden, out: xnRef)
            linear(enc, layer.gate, x: xnRef, tokens: count, out: BufferRef(gateBuf))
            linear(enc, layer.up, x: xnRef, tokens: count, out: BufferRef(upBuf))
            k.siluMul(enc, gate: BufferRef(gateBuf), up: BufferRef(upBuf), count: count * intermediate,
                      out: BufferRef(act))
            linear(enc, layer.down, x: BufferRef(act), tokens: count, out: yRef)
            k.addResidual(enc, h: hRef, y: yRef, count: count * hidden)
        }
        k.rmsNorm(enc, x: hRef, weight: finalNorm, eps: eps, tokens: count, dim: hidden, out: xnRef)
    }

    /// Encodes a LittleBit linear: `branch(x) + branch_R(x) + bias`.
    ///
    /// One branch is two binary matmuls: V with pre-scale `v2` and post-scale `v1`, then U with
    /// pre-scale `u2` and post-scale `u1`. This is `((((x * v2) @ V.T) * (v1 * u2)) @ U.T) * u1`.
    private func linear(_ enc: MTLComputeCommandEncoder, _ lin: Linear, x: BufferRef, tokens: Int, out: BufferRef) {
        for (branch, dest) in [(lin.main, ya), (lin.residual, yb)] {
            kernels.binaryMatmul(enc, signs: branch.V, rows: lin.split, cols: lin.inFeatures, x: x, tokens: tokens,
                                 preScale: branch.v2, postScale: branch.v1, out: BufferRef(mid))
            kernels.binaryMatmul(enc, signs: branch.U, rows: lin.outFeatures, cols: lin.split, x: BufferRef(mid),
                                 tokens: tokens, preScale: branch.u2, postScale: branch.u1, out: BufferRef(dest))
        }
        kernels.addBranches(enc, a: BufferRef(ya), b: BufferRef(yb), bias: lin.bias, tokens: tokens,
                            dim: lin.outFeatures, out: out)
    }

    /// Encodes the tied 4-bit output head on row `row` of `xn` into `out` (vocab fp32 values).
    private func encodeLogits(_ enc: MTLComputeCommandEncoder, row: Int, out: BufferRef) {
        kernels.q4Matvec(enc, weight: embedWeight, scales: embedScales, biases: embedBiases,
                         x: BufferRef(xn, offset: row * hidden * 2), rows: vocab, cols: hidden,
                         out: out, groupSize: groupSize)
    }

    private func readLogits(_ ref: BufferRef) -> [Float] {
        let p = (ref.buffer.contents() + ref.offset).bindMemory(to: Float.self, capacity: vocab)
        return Array(UnsafeBufferPointer(start: p, count: vocab))
    }

    private func writeIds(_ tokens: [Int32], from: Int) {
        let p = ids.contents().bindMemory(to: Int32.self, capacity: maxContext)
        for i in from..<tokens.count { p[i] = tokens[i] }
    }

    // MARK: - Checks

    private func checkSlot(_ slot: Int) throws {
        guard slot >= 0 && slot < slots else { throw ModelError.badSlot(slot) }
    }

    private func checkTokens(_ tokens: [Int32], slot: Int) throws {
        guard !tokens.isEmpty else { throw ModelError.badTokens("the prompt is empty") }
        guard tokens.count <= slotContexts[slot] else { throw ModelError.contextFull(slotContexts[slot]) }
        if let bad = tokens.first(where: { $0 < 0 || Int($0) >= vocab }) {
            throw ModelError.badTokens("token id \(bad) is not in 0..<\(vocab)")
        }
    }

    /// Rejects the model shapes and options that the kernels do not support.
    private static func check(_ c: LBFConfig, kvBits: Int, maxContext: Int, slots: Int, ruleContext: Int,
                              batchSize: Int) throws {
        let a = c.modelArgs
        guard !a.ropeTraditional else {
            throw ModelError.unsupported("rope_traditional is true. The rope kernel supports the non-traditional form only")
        }
        if let s = a.ropeScaling, s != .null {
            throw ModelError.unsupported("rope_scaling is not null. The rope kernel has no scaling")
        }
        guard a.tieWordEmbeddings else { throw ModelError.unsupported("the output head must be the tied embedding") }
        guard c.embedding.bits == 4 else { throw ModelError.unsupported("embedding bits \(c.embedding.bits): use 4") }
        guard a.hiddenSize % c.embedding.groupSize == 0, c.embedding.groupSize % 8 == 0 else {
            throw ModelError.unsupported("embedding group size \(c.embedding.groupSize) for hidden \(a.hiddenSize)")
        }
        guard a.numKeyValueHeads > 0, a.numAttentionHeads % a.numKeyValueHeads == 0 else {
            throw ModelError.unsupported("\(a.numAttentionHeads) heads and \(a.numKeyValueHeads) KV heads")
        }
        guard a.headDim % 32 == 0, a.headDim <= 128 else { throw ModelError.unsupported("head_dim \(a.headDim)") }
        guard kvBits == 16 || (kvBits == 8 && a.headDim == 64) else {
            throw ModelError.unsupported("kvBits \(kvBits) with head_dim \(a.headDim): use 16, or 8 with head_dim 64")
        }
        guard maxContext > 0, ruleContext > 0, slots > 0, batchSize > 0 else {
            throw ModelError.unsupported(
                "maxContext \(maxContext), ruleContext \(ruleContext), slots \(slots), batchSize \(batchSize)")
        }
    }
}

/// The tensors of one LittleBit branch.
private struct Branch {
    let V, U, v2, v1, u2, u1: BufferRef
}

/// The tensors and the shape of one LittleBit linear.
private struct Linear {
    let main, residual: Branch
    let bias: BufferRef?
    let inFeatures, outFeatures, split: Int
}

/// Makes buffer references for the tensors of a `.lbf` file, and checks their types and shapes.
private struct Binder {
    let file: LBFFile
    let buffer: MTLBuffer

    func tensor(_ name: String, _ dtype: LBFDType, _ shape: [Int], cols: Int? = nil) throws -> BufferRef {
        guard let t = file.tensors[name] else { throw ModelError.badTensor("no tensor \(name)") }
        guard t.dtype == dtype, t.shape == shape else {
            throw ModelError.badTensor("\(name) is \(t.dtype.rawValue) \(t.shape), expected \(dtype.rawValue) \(shape)")
        }
        if let cols, t.cols != cols {
            throw ModelError.badTensor("\(name) has \(t.cols.map(String.init) ?? "no") cols, expected \(cols)")
        }
        return BufferRef(buffer, offset: t.offset)
    }

    func linear(_ name: String, _ inF: Int, _ outF: Int, bias: Bool, split: Int?) throws -> Linear {
        guard let s = split else { throw ModelError.badTensor("no split dim for \(name)") }
        func branch(_ sfx: String) throws -> Branch {
            Branch(
                V: try tensor("\(name).V\(sfx)", .u32, [s, (inF + 31) / 32], cols: inF),
                U: try tensor("\(name).U\(sfx)", .u32, [outF, (s + 31) / 32], cols: s),
                v2: try tensor("\(name).v2\(sfx)", .f16, [inF]),
                v1: try tensor("\(name).v1\(sfx)", .f16, [s]),
                u2: try tensor("\(name).u2\(sfx)", .f16, [s]),
                u1: try tensor("\(name).u1\(sfx)", .f16, [outF]))
        }
        return Linear(main: try branch(""), residual: try branch("_R"),
                                   bias: bias ? try tensor("\(name).bias", .f16, [outF]) : nil,
                                   inFeatures: inF, outFeatures: outF, split: s)
    }
}
