import Core
import Foundation

/// Sends LSP requests to the plugin of one connection as `lsp` messages, and gives each
/// `lsp_result` to the request that waits for it.
///
/// The `req` values are integers from 1. A request that gets no `lsp_result` before `timeout`
/// throws `LSPError.timeout`, and the bridge forgets its `req`: a late `lsp_result` changes nothing.
/// After `failAll`, every waiting request and every new request throws `LSPError.disconnected`.
/// When the task of a request is cancelled, the request throws `CancellationError` at once and
/// the bridge forgets its `req`. A task that is already cancelled sends no `lsp` message.
public actor LSPBridge: LSPClient {
    private let send: @Sendable (ServerMessage) -> Void
    private let timeout: Duration
    private var nextReq = 1
    private var pending: [Int: CheckedContinuation<JSONValue, Error>] = [:]
    private var timers: [Int: Task<Void, Never>] = [:]
    private var failed = false

    public init(send: @escaping @Sendable (ServerMessage) -> Void, timeout: Duration = .milliseconds(1200)) {
        self.send = send
        self.timeout = timeout
    }

    /// The number of requests that wait for an `lsp_result`.
    public var pendingCount: Int { pending.count }

    public func request(_ method: String, _ params: JSONValue) async throws -> JSONValue {
        if failed { throw LSPError.disconnected }
        try Task.checkCancellation()
        let req = nextReq
        nextReq += 1
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                // The cancel handler can run before this body. Then it finds no entry, so
                // the body checks the flag after it stores the continuation.
                pending[req] = cont
                if Task.isCancelled {
                    finish(req, .failure(CancellationError()))
                    return
                }
                let timeout = self.timeout
                timers[req] = Task {
                    try? await Task.sleep(for: timeout)
                    if Task.isCancelled { return }
                    self.finish(req, .failure(LSPError.timeout))
                }
                send(.lsp(req: .number(Double(req)), method: method, params: params))
            }
        } onCancel: {
            Task { await self.finish(req, .failure(CancellationError())) }
        }
    }

    /// Gives the result of an `lsp_result` message to its request. The call ignores an unknown `req`.
    public func deliver(req: JSONValue, result: JSONValue) {
        guard let n = req.int else { return }
        finish(n, .success(result))
    }

    /// Makes every waiting request throw `LSPError.disconnected`. New requests also throw it.
    public func failAll() {
        failed = true
        for req in Array(pending.keys) { finish(req, .failure(LSPError.disconnected)) }
    }

    private func finish(_ req: Int, _ result: Result<JSONValue, Error>) {
        guard let cont = pending.removeValue(forKey: req) else { return }
        timers.removeValue(forKey: req)?.cancel()
        cont.resume(with: result)
    }
}
