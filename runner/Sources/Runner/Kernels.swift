import Metal

/// A KV cache buffer of one layer. The layout is (key, kv_head, head_dim).
///
/// The 16-bit form has `data` (fp16) only. The 8-bit form has `data` (uint8 codes),
/// and `scales` and `biases` (fp16, one each for each key and KV head).
public struct KVCacheRef {
    public var data: BufferRef
    public var scales: BufferRef?
    public var biases: BufferRef?

    public init(data: BufferRef, scales: BufferRef? = nil, biases: BufferRef? = nil) {
        self.data = data
        self.scales = scales
        self.biases = biases
    }
}

/// The encode functions of the Metal kernels in `Metal/kernels.metal`.
///
/// Each function adds one dispatch to the encoder. The encoder is serial, so each dispatch
/// sees the results of the dispatches before it. Activations are fp16, the residual stream is fp32.
public struct Kernels {
    private static let rowsPerThreadgroup = 8
    private static let attentionSimdgroups = 4
    private static let attentionMaxDim = 128

    private let binaryMatmulPipe: MTLComputePipelineState
    private let rmsNormPipe: MTLComputePipelineState
    private let ropePipe: MTLComputePipelineState
    private let siluMulPipe: MTLComputePipelineState
    private let embedRowsPipe: MTLComputePipelineState
    private let q4MatvecPipe: MTLComputePipelineState
    private let kvQuantizePipe: MTLComputePipelineState
    private let attentionF16Pipe: MTLComputePipelineState
    private let attentionKV8Pipe: MTLComputePipelineState
    private let addBranchesPipe: MTLComputePipelineState
    private let addResidualPipe: MTLComputePipelineState

    public init(context: MetalContext) throws {
        binaryMatmulPipe = try context.pipeline("binary_matmul")
        rmsNormPipe = try context.pipeline("rms_norm")
        ropePipe = try context.pipeline("rope")
        siluMulPipe = try context.pipeline("silu_mul")
        embedRowsPipe = try context.pipeline("embed_rows")
        q4MatvecPipe = try context.pipeline("q4_matvec")
        kvQuantizePipe = try context.pipeline("kv_quantize")
        attentionF16Pipe = try context.pipeline("attention_f16")
        attentionKV8Pipe = try context.pipeline("attention_kv8")
        addBranchesPipe = try context.pipeline("add_branches")
        addResidualPipe = try context.pipeline("add_residual")
    }

    /// `out[r] = postScale[r] * Σ_c sign(r,c) * x[c] * preScale[c]`. `signs` holds packed rows
    /// of `ceil(cols/32)` words. `x`, `preScale`, `postScale` and `out` are fp16.
    public func binaryMatvec(_ enc: MTLComputeCommandEncoder, signs: BufferRef, rows: Int, cols: Int, x: BufferRef,
                             preScale: BufferRef, postScale: BufferRef, out: BufferRef) {
        binaryMatmul(enc, signs: signs, rows: rows, cols: cols, x: x, tokens: 1, preScale: preScale,
                     postScale: postScale, out: out)
    }

    /// `binaryMatvec` for `tokens` input rows. `x` is (tokens, cols) and `out` is (tokens, rows).
    public func binaryMatmul(_ enc: MTLComputeCommandEncoder, signs: BufferRef, rows: Int, cols: Int, x: BufferRef,
                             tokens: Int, preScale: BufferRef, postScale: BufferRef, out: BufferRef) {
        enc.setComputePipelineState(binaryMatmulPipe)
        set(enc, [signs, x, preScale, postScale, out])
        setU32(enc, rows, 5)
        setU32(enc, cols, 6)
        let groups = (rows + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup
        enc.dispatchThreadgroups(MTLSize(width: groups, height: tokens, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
    }

    /// RMS norm of `tokens` rows of `dim` values. `x` is fp32, `weight` and `out` are fp16.
    public func rmsNorm(_ enc: MTLComputeCommandEncoder, x: BufferRef, weight: BufferRef, eps: Float, tokens: Int,
                        dim: Int, out: BufferRef) {
        enc.setComputePipelineState(rmsNormPipe)
        set(enc, [x, weight, out])
        setU32(enc, dim, 3)
        var e = eps
        enc.setBytes(&e, length: 4, index: 4)
        let threads = min(1024, max(32, (dim + 31) / 32 * 32))
        enc.dispatchThreadgroups(MTLSize(width: tokens, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    /// Non-traditional rotary embedding, in place on fp16 `x` of shape (tokens, heads, headDim).
    /// `positions` holds one Int32 for each token.
    public func rope(_ enc: MTLComputeCommandEncoder, x: BufferRef, positions: BufferRef, tokens: Int, heads: Int,
                     headDim: Int, theta: Float) {
        enc.setComputePipelineState(ropePipe)
        set(enc, [x, positions])
        setU32(enc, heads, 2)
        setU32(enc, headDim, 3)
        var th = theta
        enc.setBytes(&th, length: 4, index: 4)
        let w = min(headDim / 2, ropePipe.maxTotalThreadsPerThreadgroup)
        enc.dispatchThreads(MTLSize(width: headDim / 2, height: heads, depth: tokens),
                            threadsPerThreadgroup: MTLSize(width: w, height: 1, depth: 1))
    }

    /// `out[i] = silu(gate[i]) * up[i]` for `count` fp16 values.
    public func siluMul(_ enc: MTLComputeCommandEncoder, gate: BufferRef, up: BufferRef, count: Int, out: BufferRef) {
        enc.setComputePipelineState(siluMulPipe)
        set(enc, [gate, up, out])
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(count, 256), height: 1, depth: 1))
    }

    /// Rows `ids` (Int32, `count` of them) of the MLX 4-bit embedding, dequantized to fp32 `out` of shape (count, dim).
    public func embedRows(_ enc: MTLComputeCommandEncoder, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                          ids: BufferRef, count: Int, dim: Int, groupSize: Int, out: BufferRef) {
        precondition(dim % 8 == 0 && dim % groupSize == 0, "embedRows: dim \(dim) does not fit the 4-bit layout")
        enc.setComputePipelineState(embedRowsPipe)
        set(enc, [weight, scales, biases, ids, out])
        setU32(enc, dim, 5)
        setU32(enc, groupSize, 6)
        enc.dispatchThreads(MTLSize(width: dim, height: count, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(dim, 256), height: 1, depth: 1))
    }

    /// `out[r] = Σ_c dequant(weight[r,c]) * x[c]` for the MLX 4-bit weight (group size 64).
    /// `x` is fp16 and `out` is fp32. This is the tied output head.
    public func q4Matvec(_ enc: MTLComputeCommandEncoder, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                         x: BufferRef, rows: Int, cols: Int, out: BufferRef, groupSize: Int = 64) {
        precondition(cols % groupSize == 0 && groupSize % 8 == 0, "q4Matvec: cols \(cols) does not fit the 4-bit layout")
        enc.setComputePipelineState(q4MatvecPipe)
        set(enc, [weight, scales, biases, x, out])
        setU32(enc, rows, 5)
        setU32(enc, cols, 6)
        setU32(enc, groupSize, 7)
        let groups = (rows + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
    }

    /// MLX affine 8-bit quantization (group size 64) of `heads` fp16 rows of `headDim` values.
    /// `outQ` gets the uint8 codes. `outScale` and `outBias` get one fp16 value for each row.
    public func kvQuantize(_ enc: MTLComputeCommandEncoder, x: BufferRef, heads: Int, headDim: Int, outQ: BufferRef,
                           outScale: BufferRef, outBias: BufferRef) {
        precondition(headDim == 64, "kvQuantize: head_dim must be 64 (one MLX group), not \(headDim)")
        enc.setComputePipelineState(kvQuantizePipe)
        set(enc, [x, outQ, outScale, outBias])
        setU32(enc, heads, 4)
        let groups = (heads + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32 * Self.rowsPerThreadgroup, height: 1, depth: 1))
    }

    /// Causal attention with grouped KV heads and scale `1/sqrt(headDim)`.
    ///
    /// `q` and `out` are fp16 (tokens, nHeads, headDim). Query t sees the keys `0...positions[t]`
    /// (Int32) of the caches. `kvBits` is 16 or 8. The kernel uses an online softmax over key blocks.
    public func attention(_ enc: MTLComputeCommandEncoder, q: BufferRef, kCache: KVCacheRef, vCache: KVCacheRef,
                          kvBits: Int, positions: BufferRef, tokens: Int, nHeads: Int, nKV: Int, headDim: Int,
                          out: BufferRef) {
        precondition(headDim % 32 == 0 && headDim <= Self.attentionMaxDim, "attention: bad head_dim \(headDim)")
        precondition(nHeads % nKV == 0, "attention: \(nHeads) heads is not a multiple of \(nKV) KV heads")
        let first: Int
        switch kvBits {
        case 16:
            enc.setComputePipelineState(attentionF16Pipe)
            set(enc, [q, kCache.data, vCache.data, positions, out])
            first = 5
        case 8:
            guard let ks = kCache.scales, let kb = kCache.biases, let vs = vCache.scales, let vb = vCache.biases else {
                preconditionFailure("attention: the 8-bit KV cache needs scales and biases")
            }
            enc.setComputePipelineState(attentionKV8Pipe)
            set(enc, [q, kCache.data, ks, kb, vCache.data, vs, vb, positions, out])
            first = 9
        default:
            preconditionFailure("attention: kvBits must be 16 or 8, not \(kvBits)")
        }
        setU32(enc, nHeads, first)
        setU32(enc, nKV, first + 1)
        setU32(enc, headDim, first + 2)
        enc.dispatchThreadgroups(MTLSize(width: nHeads, height: tokens, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32 * Self.attentionSimdgroups, height: 1, depth: 1))
    }

    /// `out[t, i] = a[t, i] + b[t, i] + bias[i]` for `tokens` rows of `dim` fp16 values. The sum is fp32.
    /// With `bias == nil`, the kernel adds no bias. `out` can be a KV cache row.
    public func addBranches(_ enc: MTLComputeCommandEncoder, a: BufferRef, b: BufferRef, bias: BufferRef?, tokens: Int,
                            dim: Int, out: BufferRef) {
        guard tokens > 0, dim > 0 else { return }
        enc.setComputePipelineState(addBranchesPipe)
        set(enc, [a, b, bias ?? a, out])
        setU32(enc, dim, 4)
        setU32(enc, bias == nil ? 0 : 1, 5)
        enc.dispatchThreads(MTLSize(width: dim, height: tokens, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(dim, 256), height: 1, depth: 1))
    }

    /// `h[i] += y[i]` for `count` values. `h` is the fp32 residual stream, `y` is fp16.
    public func addResidual(_ enc: MTLComputeCommandEncoder, h: BufferRef, y: BufferRef, count: Int) {
        guard count > 0 else { return }
        enc.setComputePipelineState(addResidualPipe)
        set(enc, [h, y])
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(count, 256), height: 1, depth: 1))
    }

    private func set(_ enc: MTLComputeCommandEncoder, _ refs: [BufferRef]) {
        for (i, r) in refs.enumerated() { enc.setBuffer(r.buffer, offset: r.offset, index: i) }
    }

    private func setU32(_ enc: MTLComputeCommandEncoder, _ value: Int, _ index: Int) {
        var v = UInt32(value)
        enc.setBytes(&v, length: 4, index: index)
    }
}
