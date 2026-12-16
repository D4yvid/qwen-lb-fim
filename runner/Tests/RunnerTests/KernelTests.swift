import Foundation
import LBF
import Metal
import Runner
import TestSupport
import Testing

/// The reference data of `ops.json`, read once.
private let ops: [String: Any] = {
    guard let url = try? Fixtures.url("ops.json"), let data = try? Data(contentsOf: url),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return [:] }
    return obj
}()

/// Returns the `ops.json` entry `name`. Throws `MissingFixture` when the file does not exist.
private func op(_ name: String) throws -> [String: Any] {
    _ = try Fixtures.url("ops.json")
    return ops[name] as! [String: Any]
}

/// Flattens a nested JSON list of numbers.
private func floats(_ v: Any?) -> [Float] {
    if let n = v as? NSNumber { return [n.floatValue] }
    return (v as! [Any]).flatMap { floats($0) }
}

private func ints(_ v: Any?) -> [Int] { floats(v).map { Int($0) } }

/// Checks `|got - ref| <= 1e-2 + 1e-2 * |ref|` for each element.
private func expectClose(_ got: [Float], _ ref: [Float], _ what: String, sourceLocation: SourceLocation = #_sourceLocation) {
    #expect(got.count == ref.count, "\(what): count \(got.count) != \(ref.count)", sourceLocation: sourceLocation)
    var bad = 0
    var first = ""
    for i in 0..<min(got.count, ref.count) where !(abs(got[i] - ref[i]) <= 1e-2 + 1e-2 * abs(ref[i])) {
        if bad == 0 { first = "index \(i): got \(got[i]), ref \(ref[i])" }
        bad += 1
    }
    #expect(bad == 0, "\(what): \(bad) values out of tolerance, first at \(first)", sourceLocation: sourceLocation)
}

/// The Metal objects and the tiny model of one test.
private struct Env {
    let ctx: MetalContext
    let k: Kernels
    let lbf: LBFFile
    let weights: MTLBuffer

    init() throws {
        ctx = try MetalContext()
        k = try Kernels(context: ctx)
        lbf = try LBFFile(url: Fixtures.url("tiny/model.lbf"))
        weights = try ctx.weightBuffer(lbf)
    }

    /// The tensor `name` of the tiny model as a buffer reference.
    func w(_ name: String) -> BufferRef {
        BufferRef(weights, offset: lbf.tensors[name]!.offset)
    }

    func f16(_ v: [Float]) -> BufferRef { BufferRef(ctx.buffer(v.map { Float16($0) })) }
    func f32(_ v: [Float]) -> BufferRef { BufferRef(ctx.buffer(v)) }
    func i32(_ v: [Int]) -> BufferRef { BufferRef(ctx.buffer(v.map { Int32($0) })) }
    func u8(_ v: [Int]) -> BufferRef { BufferRef(ctx.buffer(v.map { UInt8($0) })) }
    func zeros(_ bytes: Int) -> BufferRef { BufferRef(ctx.buffer(length: bytes)) }

    func readF16(_ b: BufferRef, _ n: Int) -> [Float] {
        let p = (b.buffer.contents() + b.offset).bindMemory(to: Float16.self, capacity: n)
        return (0..<n).map { Float(p[$0]) }
    }

    func readF32(_ b: BufferRef, _ n: Int) -> [Float] {
        let p = (b.buffer.contents() + b.offset).bindMemory(to: Float.self, capacity: n)
        return (0..<n).map { p[$0] }
    }

    func readU8(_ b: BufferRef, _ n: Int) -> [Int] {
        let p = (b.buffer.contents() + b.offset).bindMemory(to: UInt8.self, capacity: n)
        return (0..<n).map { Int(p[$0]) }
    }
}

extension RunnerGPUTests {
    @Suite struct KernelTests {
        /// Runs the V step and the U step of one LittleBit branch, with `matmul` for the batched form.
        private func checkBinary(_ name: String, matmul: Bool) throws {
            let e = try Env()
            let o = try op(name)
            let layer = o["layer"] as! String
            let tokens = o["tokens"] as! Int
            let s = e.lbf.config.splitDims[layer]!
            let hidden = e.lbf.config.modelArgs.hiddenSize
            let x = e.f16(floats(o["x"]))
            let uIn = e.f16(floats(o["u_in"]))
            let vOut = e.zeros(tokens * s * 2)
            let uOut = e.zeros(tokens * hidden * 2)
            try e.ctx.run { enc in
                if matmul {
                    e.k.binaryMatmul(enc, signs: e.w("\(layer).V"), rows: s, cols: hidden, x: x, tokens: tokens,
                                     preScale: e.w("\(layer).v2"), postScale: e.w("\(layer).v1"), out: vOut)
                    e.k.binaryMatmul(enc, signs: e.w("\(layer).U"), rows: hidden, cols: s, x: uIn, tokens: tokens,
                                     preScale: e.w("\(layer).u2"), postScale: e.w("\(layer).u1"), out: uOut)
                } else {
                    e.k.binaryMatvec(enc, signs: e.w("\(layer).V"), rows: s, cols: hidden, x: x,
                                     preScale: e.w("\(layer).v2"), postScale: e.w("\(layer).v1"), out: vOut)
                    e.k.binaryMatvec(enc, signs: e.w("\(layer).U"), rows: hidden, cols: s, x: uIn,
                                     preScale: e.w("\(layer).u2"), postScale: e.w("\(layer).u1"), out: uOut)
                }
            }
            expectClose(e.readF16(vOut, tokens * s), floats(o["v_out"]), "\(name) V")
            expectClose(e.readF16(uOut, tokens * hidden), floats(o["u_out"]), "\(name) U")
        }

        @Test func binaryMatvecMatchesNumpy() throws {
            try checkBinary("binary_matvec", matmul: false)
        }

        @Test func binaryMatmulMatchesNumpy() throws {
            try checkBinary("binary_matmul", matmul: true)
        }

        @Test func rmsNormMatchesNumpy() throws {
            let e = try Env()
            let o = try op("rms_norm")
            let dim = e.lbf.config.modelArgs.hiddenSize
            let x = e.f32(floats(o["x"]))
            let out = e.zeros(3 * dim * 2)
            try e.ctx.run { enc in
                e.k.rmsNorm(enc, x: x, weight: e.w(o["weight"] as! String), eps: Float(o["eps"] as! Double),
                            tokens: 3, dim: dim, out: out)
            }
            expectClose(e.readF16(out, 3 * dim), floats(o["out"]), "rms_norm")
        }

        @Test func ropeMatchesNumpy() throws {
            let e = try Env()
            let o = try op("rope")
            let positions = ints(o["positions"])
            let heads = o["heads"] as! Int
            let hd = o["head_dim"] as! Int
            let x = e.f16(floats(o["x"]))
            try e.ctx.run { enc in
                e.k.rope(enc, x: x, positions: e.i32(positions), tokens: positions.count, heads: heads, headDim: hd,
                         theta: Float(o["theta"] as! Double))
            }
            expectClose(e.readF16(x, positions.count * heads * hd), floats(o["out"]), "rope")
        }

        @Test func embedRowsMatchNumpy() throws {
            let e = try Env()
            let o = try op("embed_rows")
            let ids = ints(o["ids"])
            let dim = e.lbf.config.modelArgs.hiddenSize
            let out = e.zeros(ids.count * dim * 4)
            try e.ctx.run { enc in
                e.k.embedRows(enc, weight: e.w("model.embed_tokens.weight"), scales: e.w("model.embed_tokens.scales"),
                              biases: e.w("model.embed_tokens.biases"), ids: e.i32(ids), count: ids.count, dim: dim,
                              groupSize: o["group_size"] as! Int, out: out)
            }
            expectClose(e.readF32(out, ids.count * dim), floats(o["out"]), "embed_rows")
        }

        @Test func outputHeadMatchesNumpy() throws {
            let e = try Env()
            let o = try op("output_head")
            let dim = e.lbf.config.modelArgs.hiddenSize
            let vocab = e.lbf.config.modelArgs.vocabSize
            let out = e.zeros(vocab * 4)
            try e.ctx.run { enc in
                e.k.q4Matvec(enc, weight: e.w("model.embed_tokens.weight"), scales: e.w("model.embed_tokens.scales"),
                             biases: e.w("model.embed_tokens.biases"), x: e.f16(floats(o["x"])), rows: vocab, cols: dim,
                             out: out)
            }
            expectClose(e.readF32(out, vocab), floats(o["out"]), "output head")
        }

        @Test func siluMulMatchesNumpy() throws {
            let e = try Env()
            let o = try op("silu_mul")
            let gate = floats(o["gate"])
            let out = e.zeros(gate.count * 2)
            try e.ctx.run { enc in
                e.k.siluMul(enc, gate: e.f16(gate), up: e.f16(floats(o["up"])), count: gate.count, out: out)
            }
            expectClose(e.readF16(out, gate.count), floats(o["out"]), "silu_mul")
        }

        @Test func kvQuantizeMatchesMLX() throws {
            let e = try Env()
            let o = try op("kv_quantize")
            let heads = o["heads"] as! Int
            let hd = o["head_dim"] as! Int
            let q = e.zeros(heads * hd)
            let scales = e.zeros(heads * 2)
            let biases = e.zeros(heads * 2)
            try e.ctx.run { enc in
                e.k.kvQuantize(enc, x: e.f16(floats(o["x"])), heads: heads, headDim: hd, outQ: q, outScale: scales,
                               outBias: biases)
            }
            #expect(e.readU8(q, heads * hd) == ints(o["q"]))
            #expect(e.readF16(scales, heads) == floats(o["scales"]))
            #expect(e.readF16(biases, heads) == floats(o["biases"]))
        }

        private func checkAttention(kvBits: Int) throws {
            let e = try Env()
            let o = try op("attention")
            let heads = o["heads"] as! Int
            let kv = o["kv_heads"] as! Int
            let hd = o["head_dim"] as! Int
            let kCache: KVCacheRef
            let vCache: KVCacheRef
            if kvBits == 16 {
                kCache = KVCacheRef(data: e.f16(floats(o["k"])))
                vCache = KVCacheRef(data: e.f16(floats(o["v"])))
            } else {
                kCache = KVCacheRef(data: e.u8(ints(o["k_q"])), scales: e.f16(floats(o["k_scales"])),
                                    biases: e.f16(floats(o["k_biases"])))
                vCache = KVCacheRef(data: e.u8(ints(o["v_q"])), scales: e.f16(floats(o["v_scales"])),
                                    biases: e.f16(floats(o["v_biases"])))
            }
            for c in o["cases"] as! [[String: Any]] {
                let positions = ints(c["positions"])
                let out = e.zeros(positions.count * heads * hd * 2)
                try e.ctx.run { enc in
                    e.k.attention(enc, q: e.f16(floats(c["q"])), kCache: kCache, vCache: vCache, kvBits: kvBits,
                                  positions: e.i32(positions), tokens: positions.count, nHeads: heads, nKV: kv,
                                  headDim: hd, out: out)
                }
                let ref = floats(c[kvBits == 16 ? "out_f16" : "out_kv8"])
                expectClose(e.readF16(out, positions.count * heads * hd), ref, "attention kv\(kvBits) \(positions.count) queries")
            }
        }

        @Test func attentionMatchesNumpy() throws {
            try checkAttention(kvBits: 16)
        }

        @Test func attentionKV8MatchesNumpy() throws {
            try checkAttention(kvBits: 8)
        }
        @Test(arguments: [true, false]) func addBranchesSumsMainResidualAndBias(withBias: Bool) throws {
            let e = try Env()
            let tokens = 3, dim = 37
            let a = (0..<tokens * dim).map { Float(Float16(Float($0 % 11) * 0.37 - 2)) }
            let b = (0..<tokens * dim).map { Float(Float16(Float($0 % 7) * -0.21 + 1)) }
            let bias = (0..<dim).map { Float(Float16(Float($0) * 0.05 - 0.9)) }
            let out = e.zeros(tokens * dim * 2)
            try e.ctx.run { enc in
                e.k.addBranches(enc, a: e.f16(a), b: e.f16(b), bias: withBias ? e.f16(bias) : nil, tokens: tokens,
                                dim: dim, out: out)
            }
            let ref = (0..<tokens * dim).map { a[$0] + b[$0] + (withBias ? bias[$0 % dim] : 0) }
            expectClose(e.readF16(out, tokens * dim), ref, "addBranches bias=\(withBias)")
        }

        @Test func siluMulIsFiniteForLargeGates() throws {
            let e = try Env()
            let gate: [Float] = [-10000, -100, -88.8, -20, 0, 20, 88.8, 100]
            let up: [Float] = [1, 1, 1, 0.5, 1, 0.5, 1, 0.5]
            let g16 = gate.map { Double(Float(Float16($0))) }, u16 = up.map { Double(Float(Float16($0))) }
            let out = e.zeros(gate.count * 2)
            try e.ctx.run { enc in e.k.siluMul(enc, gate: e.f16(gate), up: e.f16(up), count: gate.count, out: out) }
            let ref = zip(g16, u16).map { g, u in Float(g / (1 + Foundation.exp(-g)) * u) }
            let got = e.readF16(out, gate.count)
            #expect(got.allSatisfy { $0.isFinite }, "silu_mul gave \(got)")
            expectClose(got, ref, "silu_mul large gates")
        }

        @Test func addResidualAddsHalfIntoFloat() throws {
            let e = try Env()
            let n = 1000
            let h = (0..<n).map { Float($0) * 0.001 - 0.3 }
            let y = (0..<n).map { Float(Float16(Float($0 % 13) * 0.5 - 3)) }
            let hb = e.f32(h)
            try e.ctx.run { enc in e.k.addResidual(enc, h: hb, y: e.f16(y), count: n) }
            expectClose(e.readF32(hb, n), zip(h, y).map { $0 + $1 }, "addResidual")
        }
    }
}
