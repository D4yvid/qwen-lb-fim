import Core
import Foundation
import Network
import Prompt
import Runner
import Server
import TestSupport
import Testing

/// A test client of the JSON channel. It collects every frame that the server sends.
final class TestClient: @unchecked Sendable {
    private let connection: NWConnection
    private let lock = NSLock()
    private var stream = JSONStream()
    private var frames: [JSONValue] = []
    private var closed = false

    init(port: UInt16) async throws {
        connection = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!, using: .tcp)
        let once = StepCounter()
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            connection.stateUpdateHandler = { state in
                switch state {
                case .ready, .failed, .cancelled, .waiting:
                    if once.next() == 1 { cont.resume() }
                default: break
                }
            }
            connection.start(queue: DispatchQueue(label: "test-client"))
        }
        guard connection.state == .ready else { throw TestClientError.notConnected }
        receive()
    }

    private func receive() {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [self] data, _, isComplete, error in
            lock.lock()
            if let data, !data.isEmpty, let values = try? stream.append(data) { frames += values }
            if isComplete || error != nil { closed = true }
            lock.unlock()
            if !(isComplete || error != nil) { receive() }
        }
    }

    /// Sends `text` as is.
    func sendRaw(_ text: String) {
        connection.send(content: Data(text.utf8), completion: .contentProcessed { _ in })
    }

    /// Sends a message the way Vim `ch_sendexpr` does: `[n, message]`.
    func send(_ message: JSONValue, n: Int = 1) {
        let data = try! JSONEncoder().encode(JSONValue.array([.number(Double(n)), message]))
        connection.send(content: data, completion: .contentProcessed { _ in })
    }

    func complete(id: Int, file: String = "/p/a.c", prefix: String, suffix: String) {
        let line = prefix.split(separator: "\n", omittingEmptySubsequences: false).count
        let col = (prefix.split(separator: "\n", omittingEmptySubsequences: false).last?.utf8.count ?? 0) + 1
        send(.array([.string("complete"), .object([
            "id": .number(Double(id)), "file": .string(file),
            "cursor": .array([.number(Double(line)), .number(Double(col))]),
            "prefix": .string(prefix), "suffix": .string(suffix),
        ])]))
    }

    func close() { connection.cancel() }

    var received: [JSONValue] {
        lock.lock()
        defer { lock.unlock() }
        return frames
    }

    var isClosed: Bool {
        lock.lock()
        defer { lock.unlock() }
        return closed
    }

    /// The messages (the second item of each frame) for request `id`.
    func messages(id: Int) -> [JSONValue] {
        received.compactMap { $0[1] }.filter { $0[1]?["id"] == .number(Double(id)) }
    }

    /// Waits until `done` for `id` arrives. Returns false on a timeout.
    func waitDone(id: Int, timeout: TimeInterval = 10) async -> Bool {
        await waitUntil(timeout: timeout) { self.messages(id: id).contains { $0[0] == .string("done") } }
    }
}

enum TestClientError: Error { case notConnected }

/// Polls `condition` every 10 ms. Returns false when it is still false after `timeout` seconds.
func waitUntil(timeout: TimeInterval, _ condition: () -> Bool) async -> Bool {
    let end = Date().addingTimeInterval(timeout)
    while Date() < end {
        if condition() { return true }
        try? await Task.sleep(nanoseconds: 10_000_000)
    }
    return condition()
}

/// Counts the decode steps of a test piece hook.
final class StepCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var n = 0
    func next() -> Int {
        lock.lock()
        defer { lock.unlock() }
        n += 1
        return n
    }
    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return n
    }
}

/// A file name that makes the test settings ask for a long generation.
private let longFile = "/p/long.c"

/// The test settings: 100000 tokens (the engine clamps it to the context) for `longFile`, else 128.
private let longSettings = CompleteSettings(maxTokens: { $0.file == longFile ? 100_000 : 128 }, tMaxPredictMs: 1000)

/// A piece hook that takes 2 ms for each token and counts the steps.
private func slowPieces(_ counter: StepCounter) -> @Sendable (Int32) -> Data {
    { _ in
        _ = counter.next()
        Thread.sleep(forTimeInterval: 0.002)
        return Data("x".utf8)
    }
}

private func makeServer(piece: (@Sendable (Int32) -> Data)? = nil, settings: CompleteSettings = CompleteSettings(),
                        idleExit: TimeInterval = 600) async throws -> ChannelServer {
    let engine = Engine(model: try Fixtures.tinyModel(), tokenizer: try await Fixtures.tokenizer(), piece: piece)
    let server = ChannelServer(engine: engine, port: 0, idleExit: idleExit, settings: settings)
    try server.start()
    return server
}

@Suite(.serialized) struct CompleteTests {
    @Test func completeSendsChunkThenDone() async throws {
        let tok = try await Fixtures.tokenizer()
        let c = try #require(try Fixtures.jsonLines("generate.jsonl").first { $0.chunks.isEmpty })
        let prefix = c["prefix"]!.string!, suffix = c["suffix"]!.string!

        // The expected text: the same generation on another model, then the editor view.
        let model = try Fixtures.tinyModel()
        let prompt = buildInfillTokens(tok, makeRequest(prefix: prefix, suffix: suffix, chunks: []), nCtx: 4096, nBatch: 2048)
        let line = String(prefix.split(separator: "\n", omittingEmptySubsequences: false).last!)
            + String(suffix.split(separator: "\n", omittingEmptySubsequences: false).first!)
        let r = try generate(model: model, slot: 0, prompt: prompt,
                             options: GenerateOptions(maxTokens: 128, nIndent: vimIndent(line), tMaxPredictMs: 1000,
                                                      stopIds: [tok.fim.eot, tok.fim.sep]),
                             piece: tok.piece, isCancelled: { false })
        let want = insertionAtCursor(view: editorView(pieces: r.pieces, prefix: prefix, suffix: suffix),
                                     prefix: prefix, suffix: suffix) ?? ""

        let server = try await makeServer()
        defer { server.stop() }
        let client = try await TestClient(port: server.boundPort)
        defer { client.close() }
        client.complete(id: 1, prefix: prefix, suffix: suffix)
        #expect(await client.waitDone(id: 1, timeout: 30))
        let msgs = client.messages(id: 1)
        #expect(msgs.last?[0] == .string("done"))
        let chunks = msgs.dropLast()
        #expect(chunks.allSatisfy { $0[0] == .string("chunk") })
        #expect(chunks.map { $0[1]!["text"]!.string! }.joined() == want)
        #expect(chunks.allSatisfy { $0[1]!["text"]!.string! != "" }, "no empty chunk")
    }

    @Test func chunkComesAfterTheIndentCut() async throws {
        // The cut at piece 3 removes the "x" of piece 2. A chunk sent from piece 2 would hold the "x".
        let counter = StepCounter()
        let script = ["a\n", "x", "y", "z"]
        let server = try await makeServer(piece: { _ in
            let n = counter.next()
            return Data(script[min(n, script.count) - 1].utf8)
        })
        defer { server.stop() }
        let client = try await TestClient(port: server.boundPort)
        defer { client.close() }
        client.complete(id: 3, prefix: "int f(void) {\n  return ", suffix: ";\n}\n")
        #expect(await client.waitDone(id: 3))
        let msgs = client.messages(id: 3)
        #expect(msgs.map { $0[0]!.string! } == ["chunk", "done"])
        #expect(msgs.first?[1]?["text"] == .string("a"))
        #expect(counter.count == 3)
    }

    @Test func maxTokensIsClampedToTheContext() async throws {
        let tok = try await Fixtures.tokenizer()
        let engine = Engine(model: try Fixtures.tinyModel(maxContext: 256), tokenizer: tok)
        let req = makeRequest(prefix: "int x = ", suffix: "\n", chunks: [])
        let promptCount = buildInfillTokens(tok, req, nCtx: 256, nBatch: 128).count
        let big = try await engine.complete(req, options: GenerateOptions(maxTokens: 100_000, stopIds: []),
                                            isCancelled: { false })
        #expect(big.stop == .maxTokens)
        #expect(big.promptTokens == promptCount)
        #expect(big.pieces.count == 256 - promptCount)
        let negative = try await engine.complete(req, options: GenerateOptions(maxTokens: -1, stopIds: []),
                                                 isCancelled: { false })
        #expect(negative.pieces.isEmpty)
    }

    @Test func newCompleteCancelsOld() async throws {
        let counter = StepCounter()
        let server = try await makeServer(piece: slowPieces(counter), settings: longSettings)
        defer { server.stop() }
        let client = try await TestClient(port: server.boundPort)
        defer { client.close() }
        client.complete(id: 1, file: longFile, prefix: "int x = ", suffix: "\n")
        #expect(await waitUntil(timeout: 10) { counter.count > 5 }, "generation of id 1 starts")
        client.complete(id: 2, prefix: "int y = ", suffix: "\n")
        #expect(await client.waitDone(id: 2, timeout: 10))
        try await Task.sleep(nanoseconds: 300_000_000)
        let ids = client.received.compactMap { $0[1]?[1]?["id"] }
        let firstOf2 = try #require(ids.firstIndex(of: .number(2)))
        #expect(!ids[firstOf2...].contains(.number(1)), "no message for id 1 after the first message for id 2")
        #expect(client.messages(id: 1).isEmpty, "a cancelled request gets no messages")
    }

    @Test func cancelMessageStopsGeneration() async throws {
        let counter = StepCounter()
        let server = try await makeServer(piece: slowPieces(counter), settings: longSettings)
        defer { server.stop() }
        let client = try await TestClient(port: server.boundPort)
        defer { client.close() }
        client.complete(id: 5, file: longFile, prefix: "int x = ", suffix: "\n")
        #expect(await waitUntil(timeout: 10) { counter.count > 5 })
        client.send(.array([.string("cancel"), .object(["id": .number(5)])]))
        try await Task.sleep(nanoseconds: 200_000_000)
        let stopped = counter.count
        try await Task.sleep(nanoseconds: 300_000_000)
        #expect(counter.count == stopped, "generation stopped")
        #expect(client.messages(id: 5).isEmpty)
        // The slot still works after the cancel.
        client.complete(id: 6, prefix: "int y = ", suffix: "\n")
        #expect(await client.waitDone(id: 6))
    }

    @Test func disconnectStopsGeneration() async throws {
        let counter = StepCounter()
        let server = try await makeServer(piece: slowPieces(counter), settings: longSettings)
        defer { server.stop() }
        let client = try await TestClient(port: server.boundPort)
        client.complete(id: 1, file: longFile, prefix: "int x = ", suffix: "\n")
        #expect(await waitUntil(timeout: 10) { counter.count > 5 })
        client.close()
        try await Task.sleep(nanoseconds: 200_000_000)
        let stopped = counter.count
        try await Task.sleep(nanoseconds: 300_000_000)
        #expect(counter.count == stopped, "generation stopped")
    }

    @Test func invalidJSONClosesOnlyThatConnection() async throws {
        let server = try await makeServer()
        defer { server.stop() }
        let bad = try await TestClient(port: server.boundPort)
        let good = try await TestClient(port: server.boundPort)
        defer { good.close() }
        bad.sendRaw("[1, nope]\n")
        #expect(await waitUntil(timeout: 5) { bad.isClosed }, "the server closes the bad connection")
        good.sendRaw("[1,[\"hello\",{}]]")  // unknown: ignored
        good.complete(id: 9, prefix: "int y = ", suffix: "\n")
        #expect(await good.waitDone(id: 9))
        #expect(!good.isClosed)
    }

    @Test func idleExitFires() async throws {
        let fired = StepCounter()
        let engine = Engine(model: try Fixtures.tinyModel(), tokenizer: try await Fixtures.tokenizer())
        let server = ChannelServer(engine: engine, port: 0, idleExit: 0.5)
        server.onIdleExit = { _ = fired.next() }
        try server.start()
        defer { server.stop() }
        let client = try await TestClient(port: server.boundPort)
        try await Task.sleep(nanoseconds: 700_000_000)
        #expect(fired.count == 0, "no idle exit while a client is connected")
        client.close()
        #expect(await waitUntil(timeout: 2) { fired.count == 1 })
    }

    @Test func portInUseExitsWith3() async throws {
        let binary = Fixtures.root.deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".build/debug/lbfim-server")
        try #require(FileManager.default.isExecutableFile(atPath: binary.path),
                     "no \(binary.path): run swift build --package-path runner")
        let model = try Fixtures.url("tiny/model.lbf").path
        let port = try freePort()

        func run(_ args: [String]) throws -> (Process, Pipe) {
            let p = Process()
            p.executableURL = binary
            p.arguments = args
            let err = Pipe()
            p.standardError = err
            p.standardOutput = FileHandle.nullDevice
            try p.run()
            return (p, err)
        }
        let (first, firstErr) = try run(["--model", model, "--port", "\(port)"])
        defer { first.terminate() }
        // Wait until the first server listens.
        var up = false
        for _ in 0..<100 where !up {
            up = canConnect(port)
            if !up { try await Task.sleep(nanoseconds: 100_000_000) }
        }
        if !up {
            first.terminate()
            let text = String(decoding: firstErr.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            Issue.record("the first server does not listen: \(text)")
            return
        }

        let (second, err) = try run(["--model", model, "--port", "\(port)"])
        second.waitUntilExit()
        #expect(second.terminationStatus == 3)
        let text = String(decoding: err.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        #expect(text.contains("lbfim-server: port \(port) in use"))
    }
}

/// True when a TCP connect to 127.0.0.1:`port` works. It uses a BSD socket, because Network.framework
/// can keep the result of a refused connect for a short time.
private func canConnect(_ port: UInt16) -> Bool {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    defer { close(fd) }
    var addr = sockaddr_in()
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_addr.s_addr = inet_addr("127.0.0.1")
    addr.sin_port = port.bigEndian
    return withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
        }
    }
}

/// A TCP port that is free now: bind port 0, read the port, close.
private func freePort() throws -> UInt16 {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    defer { close(fd) }
    var addr = sockaddr_in()
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_addr.s_addr = inet_addr("127.0.0.1")
    addr.sin_port = 0
    var len = socklen_t(MemoryLayout<sockaddr_in>.size)
    let ok = withUnsafeMutablePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            bind(fd, $0, len) == 0 && getsockname(fd, $0, &len) == 0
        }
    }
    guard ok else { throw TestClientError.notConnected }
    return UInt16(bigEndian: addr.sin_port)
}
