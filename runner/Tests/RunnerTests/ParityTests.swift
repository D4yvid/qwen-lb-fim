import Core
import Foundation
import LBF
import Metal
import Runner
import TestSupport
import Testing

/// The index of the largest value. The first index wins a tie.
private func argmax(_ row: [Float]) -> Int32 {
    var best = 0
    for i in row.indices where row[i] > row[best] { best = i }
    return Int32(best)
}

/// Random token ids from 0 to 151935, with a fixed seed.
private func randomTokens(_ n: Int, seed: UInt64) -> [Int32] {
    var state = seed &* 0x9E37_79B9_7F4A_7C15 | 1
    return (0..<n).map { _ in
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        return Int32(state % 151_936)
    }
}

/// The largest absolute difference of two rows.
private func maxDiff(_ a: [Float], _ b: [Float]) -> Float {
    zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
}

/// Copies the tiny model to a temp file with one header text replaced by text of the same length.
private func tinyCopy(replacing old: String, with new: String) throws -> URL {
    precondition(old.utf8.count == new.utf8.count, "the replacement must keep the header length")
    var data = try Data(contentsOf: Fixtures.url("tiny/model.lbf"))
    let range = try #require(data.range(of: Data(old.utf8)), "tiny/model.lbf has no \(old)")
    data.replaceSubrange(range, with: Data(new.utf8))
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("parity-\(UUID().uuidString).lbf")
    try data.write(to: url)
    return url
}

/// The parent suite of all Metal tests of this module. Its tests run one at a time, because
/// `longPromptUsesNoFullScoreMatrix` measures the memory of the shared Metal device.
@Suite(.serialized) struct RunnerGPUTests {}

extension RunnerGPUTests {
    @Suite struct ParityTests {
        @Test(arguments: [16, 8]) func logitsMatchMLX(kvBits: Int) throws {
            let ref = try Fixtures.json("parity_kv\(kvBits).json")
            let model = try Fixtures.tinyModel(kvBits: kvBits)
            for p in ref["prompts"]!.array! {
                let tokens = p.ids("tokens")
                let all = try model.allLogits(slot: 0, tokens: tokens)
                #expect(all.count == tokens.count)
                let topIds = p.ids2("topk_ids"), topLogits = p.floats2("topk_logits"), margin = p.floats("margin")
                for (i, row) in all.enumerated() {
                    for (id, want) in zip(topIds[i], topLogits[i]) {
                        #expect(abs(row[Int(id)] - want) <= 0.05 + 0.02 * abs(want),
                                "prompt \(tokens.count), position \(i), id \(id): got \(row[Int(id)]), want \(want)")
                    }
                    if margin[i] > 0.1 { #expect(argmax(row) == topIds[i][0], "prompt \(tokens.count), position \(i)") }
                }
            }
        }

        @Test(arguments: [16, 8]) func greedyDecodeMatchesMLX(kvBits: Int) throws {
            let ref = try Fixtures.json("parity_kv\(kvBits).json")["decode"]!
            let model = try Fixtures.tinyModel(kvBits: kvBits)
            let want = ref.ids("ids"), margin = ref.floats("margin")
            var logits = try model.prefill(slot: 0, tokens: ref.ids("prompt")).logits
            var decoded = 0
            for step in want.indices {
                if margin[step] <= 0.1 { break }
                let id = argmax(logits)
                #expect(id == want[step], "step \(step)")
                if id != want[step] { break }
                logits = try model.decode(slot: 0, token: id)
                decoded += 1
            }
            #expect(decoded == want.count)
            #expect(model.cachedTokens[0].count == ref.ids("prompt").count + decoded)
        }

        @Test func prefixReuseGivesSameLogits() throws {
            let model = try Fixtures.tinyModel(kvBits: 8)
            let a = randomTokens(40, seed: 1), b = randomTokens(9, seed: 2), c = randomTokens(13, seed: 3)
            #expect(b[0] != c[0])
            let first = try model.prefill(slot: 0, tokens: a + b)
            #expect(first.reused == 0)
            let warm = try model.prefill(slot: 0, tokens: a + c)
            #expect(warm.reused == a.count)
            let cold = try model.prefill(slot: 1, tokens: a + c)
            #expect(cold.reused == 0)
            #expect(maxDiff(warm.logits, cold.logits) <= 1e-3)

            let x = randomTokens(25, seed: 4)
            let x1 = try model.prefill(slot: 0, tokens: x)
            let x2 = try model.prefill(slot: 0, tokens: x)
            #expect(x2.reused == x.count - 1)
            #expect(maxDiff(x1.logits, x2.logits) <= 1e-3)
            #expect(model.cachedTokens[0] == x)
            #expect(model.cachedTokens[1] == a + c)
        }

        @Test func decodeAfterPrefillEqualsLongerPrefill() throws {
            let model = try Fixtures.tinyModel(kvBits: 16)
            let p = randomTokens(30, seed: 5)
            _ = try model.prefill(slot: 0, tokens: Array(p.dropLast()))
            let step = try model.decode(slot: 0, token: p.last!)
            let full = try model.prefill(slot: 1, tokens: p)
            #expect(maxDiff(step, full.logits) <= 1e-3)
        }

        @Test func smallBatchesGiveSameLogits() throws {
            let p = randomTokens(150, seed: 6)
            let big = try Fixtures.tinyModel(kvBits: 8).prefill(slot: 0, tokens: p)
            let small = try Fixtures.tinyModel(kvBits: 8, batchSize: 64).prefill(slot: 0, tokens: p)
            #expect(maxDiff(big.logits, small.logits) <= 1e-3)
        }

        @Test func resetSlotClearsTheCache() throws {
            let model = try Fixtures.tinyModel(kvBits: 8)
            let p = randomTokens(10, seed: 7)
            _ = try model.prefill(slot: 0, tokens: p)
            model.resetSlot(0)
            #expect(model.cachedTokens[0].isEmpty)
            #expect(try model.prefill(slot: 0, tokens: p).reused == 0)
        }

        @Test func badRequestsThrow() throws {
            let model = try Fixtures.tinyModel(kvBits: 8, maxContext: 16)
            #expect(throws: ModelError.self) { try model.prefill(slot: 0, tokens: []) }
            #expect(throws: ModelError.self) { try model.prefill(slot: 2, tokens: [1]) }
            #expect(throws: ModelError.self) { try model.prefill(slot: 0, tokens: randomTokens(17, seed: 8)) }
            #expect(throws: ModelError.self) { try model.prefill(slot: 0, tokens: [151_936]) }
            _ = try model.prefill(slot: 0, tokens: randomTokens(16, seed: 9))
            #expect(throws: ModelError.self) { try model.decode(slot: 0, token: 1) }
        }

        @Test func ropeTraditionalIsRejected() throws {
            let url = try tinyCopy(replacing: "\"rope_traditional\": false", with: "\"rope_traditional\": true ")
            defer { try? FileManager.default.removeItem(at: url) }
            let file = try LBFFile(url: url)
            #expect(throws: ModelError.self) { try Model(file: file, context: MetalContext()) }
        }

        @Test func ropeScalingIsRejected() throws {
            let url = try tinyCopy(replacing: "\"rope_scaling\": null", with: "\"rope_scaling\": {}  ")
            defer { try? FileManager.default.removeItem(at: url) }
            let file = try LBFFile(url: url)
            #expect(throws: ModelError.self) { try Model(file: file, context: MetalContext()) }
        }

        @Test(arguments: [8, 16]) func contextBuffersMatchTheFormula(kvBits: Int) throws {
            let file = try LBFFile(url: Fixtures.url("tiny/model.lbf"))
            let a = file.config.modelArgs
            let context = try MetalContext()
            let before = context.device.currentAllocatedSize
            let big = try Model(file: file, context: context, kvBits: kvBits)
            let grown = context.device.currentAllocatedSize - before
            #expect(big.maxContext == 16384)
            #expect(big.slotContexts == [16384, 8192])
            // One row is one token of one layer: K and V, each with codes, scales and biases (8-bit) or fp16 values.
            let row = kvBits == 8 ? 2 * a.numKeyValueHeads * (a.headDim + 4) : 2 * a.numKeyValueHeads * a.headDim * 2
            #expect(big.kvCacheBytes == a.numHiddenLayers * (16384 + 8192) * row)
            // Only the token ids and the positions grow with the context. The default model has one logits row.
            let small = try Model(file: file, context: context, kvBits: kvBits, maxContext: 512)
            #expect(small.slotContexts == [512, 512])
            #expect(big.scratchBytes - small.scratchBytes == 8 * (16384 - 512))
            #expect(big.scratchBytes - 8 * 16384 < 8 << 20, "scratch \(big.scratchBytes >> 20) MB")
            let page = Int(getpagesize())
            let weights = (file.length + page - 1) / page * page
            #expect(grown - big.kvCacheBytes - big.scratchBytes - weights < 16 << 20)
        }

        @Test func ruleSlotHasItsOwnContext() throws {
            let model = try Fixtures.tinyModel(kvBits: 8, maxContext: 64, ruleContext: 32)
            #expect(model.slotContexts == [64, 32])
            _ = try model.prefill(slot: 0, tokens: randomTokens(64, seed: 11))
            #expect(throws: ModelError.self) { try model.prefill(slot: 1, tokens: randomTokens(33, seed: 12)) }
            let a = try model.prefill(slot: 1, tokens: randomTokens(32, seed: 12))
            let b = try Fixtures.tinyModel(kvBits: 8, maxContext: 64).prefill(slot: 0, tokens: randomTokens(32, seed: 12))
            #expect(maxDiff(a.logits, b.logits) <= 1e-3)
        }

        @Test func longPromptUsesNoFullScoreMatrix() throws {
            let file = try LBFFile(url: Fixtures.url("tiny/model.lbf"))
            let context = try MetalContext()
            let before = context.device.currentAllocatedSize
            let model = try Model(file: file, context: context, kvBits: 8, maxContext: 4096)
            let result = try model.prefill(slot: 0, tokens: randomTokens(4096, seed: 10))
            #expect(result.logits.count == file.config.modelArgs.vocabSize)
            #expect(result.logits.allSatisfy { $0.isFinite })
            let grown = context.device.currentAllocatedSize - before
            let page = Int(getpagesize())
            let extra = grown - model.kvCacheBytes - (file.length + page - 1) / page * page
            #expect(extra < 64 << 20, "extra device memory \(extra >> 20) MB")
        }
    }
}
