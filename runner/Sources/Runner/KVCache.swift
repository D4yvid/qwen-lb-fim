import Metal

/// The KV cache of all slots and layers.
///
/// Slot `s` holds `slotContexts[s]` tokens (`n` below). Each slot has one key buffer and one value
/// buffer. In each buffer, layer `l` starts at `l * n` rows, and the row of token position `p` is `l * n + p`.
/// One row holds `nKV * headDim` values in the layout (kv_head, head_dim). So the cache index of a
/// token is its absolute position, as `Kernels.attention` requires.
///
/// The 16-bit form stores fp16 values. The 8-bit form stores uint8 codes, and one fp16 scale and
/// one fp16 bias for each (token, KV head) (MLX affine quantization, group size 64 = head_dim).
public final class KVCache {
    public let bits: Int
    public let slotContexts: [Int]
    public let layers: Int
    public let nKV: Int
    public let headDim: Int

    private struct Store {
        let data: MTLBuffer
        let scales: MTLBuffer?
        let biases: MTLBuffer?
    }

    private let keys: [Store]
    private let values: [Store]

    /// The bytes of the value elements (codes or fp16) of one row.
    private var rowBytes: Int { nKV * headDim * (bits == 16 ? 2 : 1) }
    /// The bytes of the scales (or of the biases) of one row.
    private var scaleRowBytes: Int { nKV * 2 }

    public init(device: MTLDevice, bits: Int, slotContexts: [Int], layers: Int, nKV: Int, headDim: Int) throws {
        guard bits == 16 || bits == 8 else { throw ModelError.unsupported("KV cache bits \(bits): use 16 or 8") }
        self.bits = bits
        self.slotContexts = slotContexts
        self.layers = layers
        self.nKV = nKV
        self.headDim = headDim
        let rowBytes = nKV * headDim * (bits == 16 ? 2 : 1)
        func store(_ what: String, rows: Int) throws -> Store {
            func make(_ length: Int) throws -> MTLBuffer {
                guard let b = device.makeBuffer(length: max(length, 1), options: .storageModePrivate) else {
                    throw MetalError.noBuffer("KV cache \(what), \(length) bytes")
                }
                return b
            }
            if bits == 16 { return Store(data: try make(rows * rowBytes), scales: nil, biases: nil) }
            return Store(data: try make(rows * rowBytes), scales: try make(rows * nKV * 2),
                         biases: try make(rows * nKV * 2))
        }
        keys = try slotContexts.enumerated().map { try store("keys of slot \($0)", rows: layers * $1) }
        values = try slotContexts.enumerated().map { try store("values of slot \($0)", rows: layers * $1) }
    }

    /// The bytes of all cache buffers.
    public var bytes: Int {
        (keys + values).reduce(0) { $0 + $1.data.length + ($1.scales?.length ?? 0) + ($1.biases?.length ?? 0) }
    }

    /// The keys of `layer` in `slot`, from position `position`.
    public func keys(slot: Int, layer: Int, position: Int = 0) -> KVCacheRef {
        ref(keys[slot], slot: slot, layer: layer, position: position)
    }

    /// The values of `layer` in `slot`, from position `position`.
    public func values(slot: Int, layer: Int, position: Int = 0) -> KVCacheRef {
        ref(values[slot], slot: slot, layer: layer, position: position)
    }

    private func ref(_ s: Store, slot: Int, layer: Int, position: Int) -> KVCacheRef {
        let row = layer * slotContexts[slot] + position
        return KVCacheRef(data: BufferRef(s.data, offset: row * rowBytes),
                          scales: s.scales.map { BufferRef($0, offset: row * scaleRowBytes) },
                          biases: s.biases.map { BufferRef($0, offset: row * scaleRowBytes) })
    }
}
