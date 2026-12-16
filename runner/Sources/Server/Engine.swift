import Core
import Foundation
import Prompt
import Runner

/// Runs the model jobs one at a time on one serial queue. `Model` is not thread safe, so every
/// model call goes through this queue.
///
/// A completion job uses slot 0. A rule job uses slot 1. A queued completion job runs before the
/// queued rule jobs. A running job is never stopped by the queue: the caller stops it with `isCancelled`.
public actor Engine {
    /// The order of queued jobs. A lower value runs first.
    enum Priority: Int, Comparable {
        case completion = 0
        case rule = 1
        static func < (a: Priority, b: Priority) -> Bool { a.rawValue < b.rawValue }
    }

    private struct Job {
        let priority: Priority
        let work: () -> Void
    }

    /// The stop tokens of a completion: `<|endoftext|>` and `<|file_sep|>` (the training stop set).
    public nonisolated let stopIds: Set<Int32>
    /// The tokenizer of the prompts.
    public nonisolated let tokenizer: QwenTokenizer
    /// The context of slot 0, the completion slot, in tokens.
    public nonisolated let completionContext: Int
    private let model: Model
    private let piece: (Int32) -> Data
    private let queue = DispatchQueue(label: "lbfim.engine", qos: .userInitiated)
    private var pending: [Job] = []
    private var running = false

    /// `piece` replaces the token pieces of the tokenizer. Only tests use it.
    public init(model: Model, tokenizer: QwenTokenizer, piece: (@Sendable (Int32) -> Data)? = nil) {
        self.model = model
        self.tokenizer = tokenizer
        completionContext = model.slotContexts[0]
        self.piece = piece ?? tokenizer.piece
        stopIds = [tokenizer.fim.eot, tokenizer.fim.sep]
    }

    /// Builds the prompt of `req` and runs a greedy generation in slot 0.
    ///
    /// The prompt layout uses the slot 0 context as `n_ctx` and half of it as `n_batch`.
    /// The call clamps `options.maxTokens` to the context that is left after the prompt, and to 0 or more.
    /// `onPiece` gets each token piece on the engine queue, when the token is decoded. A stop token
    /// gives no call. `onPrompt` gets the prompt tokens on the engine queue, before generation starts.
    public func complete(_ req: InfillRequest, options: GenerateOptions,
                         isCancelled: @escaping @Sendable () -> Bool,
                         onPiece: (@Sendable (Data) -> Void)? = nil,
                         onPrompt: (@Sendable ([Int32]) -> Void)? = nil) async throws -> GenerateResult {
        let model = self.model, tokenizer = self.tokenizer, base = self.piece
        let piece: (Int32) -> Data = { id in
            let p = base(id)
            onPiece?(p)
            return p
        }
        return try await withCheckedThrowingContinuation { cont in
            enqueue(.completion) {
                cont.resume(with: Result {
                    let ctx = model.slotContexts[0]
                    let prompt = buildInfillTokens(tokenizer, req, nCtx: ctx, nBatch: ctx / 2)
                    onPrompt?(prompt)
                    var o = options
                    o.maxTokens = max(0, min(o.maxTokens, ctx - prompt.count))
                    return try generate(model: model, slot: 0, prompt: prompt, options: o, piece: piece,
                                        isCancelled: isCancelled)
                })
            }
        }
    }

    /// Adds a job after the queued jobs of the same or a higher priority.
    private func enqueue(_ priority: Priority, _ work: @escaping () -> Void) {
        let at = pending.firstIndex { $0.priority > priority } ?? pending.count
        pending.insert(Job(priority: priority, work: work), at: at)
        startNext()
    }

    private func startNext() {
        guard !running, !pending.isEmpty else { return }
        running = true
        let job = pending.removeFirst()
        queue.async {
            job.work()
            Task { await self.jobEnded() }
        }
    }

    private func jobEnded() {
        running = false
        startNext()
    }
}
