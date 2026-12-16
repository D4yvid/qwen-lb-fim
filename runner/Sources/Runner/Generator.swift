import Core
import Foundation

/// The settings of one greedy generation.
public struct GenerateOptions {
    /// The largest number of generated tokens (`n_predict`).
    public var maxTokens = 128
    /// The n_indent rule. 0 turns it off.
    public var nIndent = 0
    /// After this time (ms) of decode, a piece with a new line stops generation. 0 turns it off.
    public var tMaxPredictMs = 0
    /// The tokens that stop generation, usually `<|endoftext|>` and `<|file_sep|>`.
    public var stopIds: Set<Int32>

    public init(maxTokens: Int = 128, nIndent: Int = 0, tMaxPredictMs: Int = 0, stopIds: Set<Int32>) {
        self.maxTokens = maxTokens
        self.nIndent = nIndent
        self.tMaxPredictMs = tMaxPredictMs
        self.stopIds = stopIds
    }
}

/// The rule that stopped a generation.
public enum StopReason: Equatable, Sendable {
    case stopToken, indent, maxTokens, time, cancelled
}

/// The result of `generate`.
public struct GenerateResult {
    /// One item for each generated token. A stop token gives an empty item.
    public let pieces: [Data]
    /// The joined pieces after the n_indent stop, as UTF-8 (invalid bytes become U+FFFD).
    public let text: String
    public let stop: StopReason
    public let promptTokens: Int
    /// The number of prompt tokens that came from the slot cache.
    public let reusedTokens: Int
    public let promptMs: Double
    public let predictMs: Double
}

/// The index of the largest value. The first index wins a tie, as in `mx.argmax`.
private func argmax(_ row: [Float]) -> Int32 {
    var best = 0
    for i in row.indices where row[i] > row[best] { best = i }
    return Int32(best)
}

private func millis(since start: DispatchTime) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - start.uptimeNanoseconds) / 1e6
}

/// Greedy decode of `prompt` in `slot`, with the stop rules of the llama.cpp server.
///
/// The rules, in the order of `process_token`:
/// 1. The token limit: the token number `maxTokens` is the last.
/// 2. The n_indent rule (`IndentStopper`). It also runs for a stop token and for the last token.
/// 3. The time limit: a piece with a new line stops generation when the decode time is more than
///    `tMaxPredictMs`. The decode time starts after the prompt.
/// 4. A stop token. It adds an empty piece, as `generate_pieces` does, and gets no `piece` call.
///
/// `isCancelled` is checked before the prompt and before each decode step.
/// When `maxTokens` is 0 or less, the prompt runs and the result has no pieces.
public func generate(model: Model, slot: Int, prompt: [Int32], options: GenerateOptions,
                     piece: (Int32) -> Data, isCancelled: () -> Bool) throws -> GenerateResult {
    var pieces: [Data] = []
    var stopper = IndentStopper(nIndent: options.nIndent)
    var reused = 0
    var promptMs = 0.0
    var decodeStart = DispatchTime.now()

    func result(_ stop: StopReason) -> GenerateResult {
        GenerateResult(pieces: pieces, text: String(decoding: stopper.bytes, as: UTF8.self), stop: stop,
                       promptTokens: prompt.count, reusedTokens: reused, promptMs: promptMs,
                       predictMs: pieces.isEmpty ? 0 : millis(since: decodeStart))
    }

    if isCancelled() { return result(.cancelled) }

    // The prompt runs also when `maxTokens` is 0 or less: a request with no tokens warms the
    // slot cache (the llama.vim warm-up request with `n_predict: 0`).
    let promptStart = DispatchTime.now()
    let first = try model.prefill(slot: slot, tokens: prompt)
    reused = first.reused
    promptMs = millis(since: promptStart)
    decodeStart = DispatchTime.now()
    if options.maxTokens <= 0 { return result(.maxTokens) }

    var logits = first.logits
    while true {
        let id = argmax(logits)
        let isStop = options.stopIds.contains(id)
        let p = isStop ? Data() : piece(id)
        pieces.append(p)

        let hitLimit = pieces.count >= options.maxTokens
        let cut = stopper.feed(p)
        var stop: StopReason?
        if hitLimit {
            stop = .maxTokens
        } else if cut {
            stop = .indent
        } else if options.tMaxPredictMs > 0, p.contains(0x0A),
                  millis(since: decodeStart) > Double(options.tMaxPredictMs) {
            stop = .time
        }
        if isStop { stop = .stopToken }
        if let stop { return result(stop) }

        if isCancelled() { return result(.cancelled) }
        logits = try model.decode(slot: slot, token: id)
    }
}
