import Core
import Foundation
import Network
import Prompt
import Runner
import Server
import TestSupport
import Testing

/// The answer of a test HTTP request.
struct HTTPReply {
    let status: Int
    let headers: [String: String]
    let body: Data

    var json: JSONValue? { try? JSONDecoder().decode(JSONValue.self, from: body) }

    /// The JSON objects of the `data: ` lines of a `text/event-stream` body.
    var events: [JSONValue] {
        String(decoding: body, as: UTF8.self).components(separatedBy: "\n\n").compactMap { block in
            guard block.hasPrefix("data: ") else { return nil }
            return try? JSONDecoder().decode(JSONValue.self, from: Data(block.dropFirst(6).utf8))
        }
    }
}

enum HTTPTestError: Error { case noReply(String) }

/// Sends `raw` to 127.0.0.1:`port` and reads until the server closes the connection.
func sendHTTP(port: UInt16, raw: Data, timeout: TimeInterval = 60) async throws -> HTTPReply {
    try await sendHTTP(port: port, parts: [raw], timeout: timeout)
}

/// Sends each part with a 50 ms pause between them, then reads until the server closes the connection.
func sendHTTP(port: UInt16, parts: [Data], timeout: TimeInterval = 60) async throws -> HTTPReply {
    let conn = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!, using: .tcp)
    let queue = DispatchQueue(label: "http-test-client")
    let data: Data = try await withCheckedThrowingContinuation { cont in
        let once = StepCounter()
        var all = Data()
        func finish(_ r: Result<Data, Error>) {
            if once.next() == 1 {
                cont.resume(with: r)
                conn.cancel()
            }
        }
        func receive() {
            conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { d, _, done, error in
                if let d { all.append(d) }
                if done || error != nil { finish(.success(all)) } else { receive() }
            }
        }
        conn.stateUpdateHandler = { state in
            switch state {
            case .ready:
                for (i, part) in parts.enumerated() {
                    queue.asyncAfter(deadline: .now() + 0.05 * Double(i)) {
                        conn.send(content: part, completion: .contentProcessed { _ in })
                    }
                }
                receive()
            case .failed(let e), .waiting(let e):
                finish(.failure(e))
            default: break
            }
        }
        conn.start(queue: queue)
        queue.asyncAfter(deadline: .now() + timeout) { finish(.failure(HTTPTestError.noReply("timeout"))) }
    }
    guard let split = data.range(of: Data("\r\n\r\n".utf8)) else {
        throw HTTPTestError.noReply(String(decoding: data, as: UTF8.self))
    }
    let head = String(decoding: data[..<split.lowerBound], as: UTF8.self).components(separatedBy: "\r\n")
    let status = Int(head[0].split(separator: " ")[1]) ?? 0
    var headers: [String: String] = [:]
    for line in head.dropFirst() {
        guard let colon = line.firstIndex(of: ":") else { continue }
        headers[line[..<colon].lowercased()] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
    }
    return HTTPReply(status: status, headers: headers, body: Data(data[split.upperBound...]))
}

/// Sends `POST path` with `body` as the request body.
func post(port: UInt16, path: String = "/infill", body: Data) async throws -> HTTPReply {
    var raw = Data("POST \(path) HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n".utf8)
    raw += Data("Content-Length: \(body.count)\r\n\r\n".utf8)
    raw += body
    return try await sendHTTP(port: port, raw: raw)
}

func post(port: UInt16, json: JSONValue) async throws -> HTTPReply {
    try await post(port: port, body: try JSONEncoder().encode(json))
}

private func makeHTTPServer(piece: (@Sendable (Int32) -> Data)? = nil,
                            readTimeout: TimeInterval = 30) async throws -> HTTPServer {
    let engine = Engine(model: try Fixtures.tinyModel(kvBits: 16), tokenizer: try await Fixtures.tokenizer(),
                        piece: piece)
    let server = HTTPServer(engine: engine, port: 0, readTimeout: readTimeout)
    try server.start()
    return server
}

/// A short request with no chunks.
private let shortRequest: JSONValue = .object([
    "input_prefix": .string("int f(void) {\n"), "input_suffix": .string("\n}\n"),
    "prompt": .string("    return "), "n_predict": .number(8),
])

@Suite(.serialized) struct HTTPTests {
    @Test func infillMatchesMLX() async throws {
        let cases = try Fixtures.jsonLines("http.jsonl")
        #expect(cases.count == 10)
        let server = try await makeHTTPServer()
        defer { server.stop() }
        for (i, c) in cases.enumerated() {
            let r = try await post(port: server.boundPort, json: c["request"]!)
            #expect(r.status == 200, "case \(i)")
            #expect(r.headers["content-type"]?.hasPrefix("application/json") == true, "case \(i)")
            let j = try #require(r.json, "case \(i): the body is JSON")
            #expect(j["content"] == c["content"], "case \(i) (\(c["source"]!.string!))")
            #expect(j["stop"] == .bool(true), "case \(i)")
            let t = try #require(j["timings"], "case \(i): timings")
            #expect(t["predicted_n"] == c["predicted_n"], "case \(i): MLX token count")
            let promptN = (t["prompt_n"]?.int ?? -1) + (t["cache_n"]?.int ?? -1)
            #expect(promptN == c["prompt_tokens"]?.int, "case \(i): prompt tokens equal the Python layout")
            #expect(t["prompt_ms"]?.float != nil && t["predicted_ms"]?.float != nil, "case \(i)")
            #expect(j["tokens_cached"] == t["cache_n"], "case \(i)")
        }
    }

    @Test func streamJoinsToSameContent() async throws {
        // Scripted pieces with an n_indent cut: the third piece cuts the "  x" line, so the
        // stream must not send text that the cut removes later.
        let counter = StepCounter()
        let script = ["a", "\n    b", "\n  x", "y", "z"]
        let server = try await makeHTTPServer(piece: { _ in
            let n = counter.next()
            return Data(script[(n - 1) % script.count].utf8)  // each request takes 5 pieces
        })
        defer { server.stop() }
        var req = shortRequest.object!
        req["n_indent"] = .number(4)
        req["n_predict"] = .number(20)
        let plain = try await post(port: server.boundPort, json: .object(req))
        let content = try #require(plain.json?["content"]?.string)
        #expect(content == "a\n    b\n  ")

        req["stream"] = .bool(true)
        let r = try await post(port: server.boundPort, json: .object(req))
        #expect(r.status == 200)
        #expect(r.headers["content-type"]?.hasPrefix("text/event-stream") == true)
        let events = r.events
        #expect(events.count >= 2)
        let last = try #require(events.last)
        #expect(last["stop"] == .bool(true))
        #expect(last["content"] == .string(""))
        #expect(last["timings"]?["predicted_n"] != nil)
        #expect(events.dropLast().allSatisfy { $0["stop"] == .bool(false) })
        #expect(events.compactMap { $0["content"]?.string }.joined() == content)

        // A token limit stop after 3 pieces: no cut, and the last line is not settled while it streams.
        req["n_predict"] = .number(3)
        let short = try await post(port: server.boundPort, json: .object(req))
        #expect(short.events.last?["stop"] == .bool(true))
        #expect(short.events.compactMap { $0["content"]?.string }.joined() == "a\n    b\n  x")
    }

    @Test func streamHoldsSplitUTF8() async throws {
        let counter = StepCounter()
        let script: [[UInt8]] = [[0x78, 0xC3], [0xA9, 0x79]]  // "x", half of "é", the rest, "y"
        let server = try await makeHTTPServer(piece: { _ in Data(script[(counter.next() - 1) % 2]) })
        defer { server.stop() }
        var req = shortRequest.object!
        req["n_predict"] = .number(2)
        req["stream"] = .bool(true)
        let r = try await post(port: server.boundPort, json: .object(req))
        let parts = r.events.compactMap { $0["content"]?.string }
        #expect(parts.joined() == "xéy")
        #expect(!parts.contains { $0.contains("\u{FFFD}") }, "no replacement character")
    }

    @Test func streamOfFixtureJoinsToSameContent() async throws {
        let c = try #require(try Fixtures.jsonLines("http.jsonl").first)
        let server = try await makeHTTPServer()
        defer { server.stop() }
        var req = c["request"]!.object!
        req["stream"] = .bool(true)
        let r = try await post(port: server.boundPort, json: .object(req))
        #expect(r.status == 200)
        #expect(r.events.last?["stop"] == .bool(true))
        #expect(r.events.compactMap { $0["content"]?.string }.joined() == c["content"]?.string)
    }

    @Test func secondRequestReusesCache() async throws {
        let c = try #require(try Fixtures.jsonLines("http.jsonl").first)
        let server = try await makeHTTPServer()
        defer { server.stop() }
        let first = try #require(try await post(port: server.boundPort, json: c["request"]!).json)
        let second = try #require(try await post(port: server.boundPort, json: c["request"]!).json)
        let t = try #require(first["timings"])
        let promptN = try #require(t["prompt_n"]?.int) + (try #require(t["cache_n"]?.int))
        let cached = try #require(second["tokens_cached"]?.int)
        #expect(cached >= promptN - 1)
        #expect(second["content"] == first["content"])
    }

    @Test func badRequestGives400() async throws {
        let server = try await makeHTTPServer()
        defer { server.stop() }
        let bodies: [Data] = [
            Data("{not json".utf8),
            try JSONEncoder().encode(JSONValue.object(["input_suffix": .string("x")])),
            try JSONEncoder().encode(JSONValue.object(["input_prefix": .string("x")])),
            try JSONEncoder().encode(JSONValue.array([])),
            try JSONEncoder().encode(JSONValue.object([
                "input_prefix": .string("x"), "input_suffix": .string("y"), "input_extra": .string("z"),
            ])),
            try JSONEncoder().encode(JSONValue.object([
                "input_prefix": .string("x"), "input_suffix": .string("y"),
                "input_extra": .array([.object(["filename": .string("a.c")])]),
            ])),
        ]
        for (i, body) in bodies.enumerated() {
            let r = try await post(port: server.boundPort, body: body)
            #expect(r.status == 400, "body \(i)")
            #expect(r.json?["error"] != nil, "body \(i): the reply has an error field")
        }
    }

    @Test func unknownPathGives404() async throws {
        let server = try await makeHTTPServer()
        defer { server.stop() }
        let r = try await post(port: server.boundPort, path: "/completion", body: Data("{}".utf8))
        #expect(r.status == 404)
        let get = try await sendHTTP(port: server.boundPort, raw: Data("GET /nope HTTP/1.1\r\nHost: x\r\n\r\n".utf8))
        #expect(get.status == 404)
    }

    @Test func requestSplitOverReadsAndOptionalFields() async throws {
        // The default prompt and a chunk with no filename ("tmp", as in llama.cpp).
        let server = try await makeHTTPServer()
        defer { server.stop() }
        let body = try JSONEncoder().encode(JSONValue.object([
            "input_prefix": .string("int a;\n"), "input_suffix": .string("\n"), "n_predict": .number(2),
            "input_extra": .array([.object(["text": .string("int b;\n")])]), "unknown": .number(1),
        ]))
        let head = "POST /infill HTTP/1.1\r\nHost: x\r\ncontent-length: \(body.count)\r\n\r\n"
        let raw = Data(head.utf8) + body
        // The cuts fall inside the header line, between the headers and the body, and inside the body.
        let cuts = [10, head.utf8.count, head.utf8.count + 5, raw.count]
        let parts = zip([0] + cuts.dropLast(), cuts).map { raw[$0..<$1] }
        let r = try await sendHTTP(port: server.boundPort, parts: parts.map { Data($0) })
        #expect(r.status == 200)
        #expect(r.json?["timings"]?["predicted_n"] == .number(2))
        #expect(r.headers["connection"]?.lowercased() == "close")
    }

    @Test func onRequestRunsForEachRequest() async throws {
        let server = try await makeHTTPServer()
        defer { server.stop() }
        let count = StepCounter()
        server.onRequest = { _ = count.next() }
        _ = try await post(port: server.boundPort, json: shortRequest)
        _ = try await post(port: server.boundPort, path: "/x", body: Data())
        // Each request calls it at the start and at the end.
        #expect(await waitUntil(timeout: 2) { count.count == 4 })
    }

    @Test func clientCloseStopsGeneration() async throws {
        let counter = StepCounter()
        let server = try await makeHTTPServer(piece: { _ in
            _ = counter.next()
            return Data()
        })
        defer { server.stop() }
        // A long request (the engine clamps n_predict to the context): about 4000 decode steps.
        var long = shortRequest.object!
        long["n_predict"] = .number(100_000)
        let body = try JSONEncoder().encode(JSONValue.object(long))
        let conn = NWConnection(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: server.boundPort)!, using: .tcp)
        conn.start(queue: DispatchQueue(label: "closing-client"))
        var raw = Data("POST /infill HTTP/1.1\r\nHost: x\r\nContent-Length: \(body.count)\r\n\r\n".utf8)
        raw += body
        conn.send(content: raw, completion: .contentProcessed { _ in })
        #expect(await waitUntil(timeout: 10) { counter.count > 5 }, "the long generation starts")
        conn.cancel()

        // The next request does not wait for the abandoned generation.
        let start = Date()
        var short = shortRequest.object!
        short["n_predict"] = .number(1)
        let r = try await post(port: server.boundPort, json: .object(short))
        #expect(r.status == 200)
        #expect(Date().timeIntervalSince(start) < 3, "the second request ends soon")
        let stopped = counter.count
        try await Task.sleep(nanoseconds: 300_000_000)
        #expect(counter.count == stopped, "the long generation stopped")
        #expect(stopped < 1000, "the long generation stopped early: \(stopped) steps")
    }

    @Test func responseFieldsGiveFlatKeys() async throws {
        let server = try await makeHTTPServer()
        defer { server.stop() }
        // The list that llama.vim sends.
        let fields = ["content", "timings/prompt_n", "timings/prompt_ms", "timings/prompt_per_token_ms",
                      "timings/prompt_per_second", "timings/predicted_n", "timings/predicted_ms",
                      "timings/predicted_per_token_ms", "timings/predicted_per_second", "truncated", "tokens_cached"]
        var req = shortRequest.object!
        req["response_fields"] = .array(fields.map { .string($0) })
        let reply = try await post(port: server.boundPort, json: .object(req))
        #expect(String(decoding: reply.body, as: UTF8.self).contains("\"timings/prompt_n\""), "no escaped slash")
        let j = try #require(reply.json?.object)
        #expect(Set(j.keys) == Set(fields))
        #expect(j["truncated"] == .bool(false))
        #expect(j["timings/predicted_n"] == .number(8))
        #expect(j["timings/predicted_per_second"]?.float != nil)

        // An unknown path is left out. The llama.vim warm-up list [""] gives an empty object.
        req["response_fields"] = .array([.string("content"), .string("timings/nope"), .string("nope")])
        let k = try #require(try await post(port: server.boundPort, json: .object(req)).json?.object)
        #expect(Set(k.keys) == ["content"])
        req["response_fields"] = .array([.string("")])
        let e = try #require(try await post(port: server.boundPort, json: .object(req)).json?.object)
        #expect(e.isEmpty)
    }

    @Test func fullResponseHasEveryTimingField() async throws {
        let server = try await makeHTTPServer()
        defer { server.stop() }
        let j = try #require(try await post(port: server.boundPort, json: shortRequest).json)
        #expect(j["truncated"] == .bool(false))
        let keys = Set(j["timings"]?.object?.keys.map { $0 } ?? [])
        for k in ["cache_n", "prompt_n", "prompt_ms", "prompt_per_token_ms", "prompt_per_second",
                  "predicted_n", "predicted_ms", "predicted_per_token_ms", "predicted_per_second"] {
            #expect(keys.contains(k), "timings/\(k)")
        }
    }

    @Test func zeroPredictRunsThePrefill() async throws {
        let server = try await makeHTTPServer()
        defer { server.stop() }
        var req = shortRequest.object!
        req["n_predict"] = .number(0)
        req["input_extra"] = .array([.object(["filename": .string("b.c"), "text": .string("int b;\n")])])
        let warm = try #require(try await post(port: server.boundPort, json: .object(req)).json)
        #expect(warm["content"] == .string(""))
        #expect(warm["timings"]?["predicted_n"] == .number(0))
        #expect((warm["timings"]?["prompt_n"]?.int ?? 0) > 0, "the prompt ran")
        // The next request with the same chunks reuses the warm cache.
        req["n_predict"] = .number(1)
        let next = try #require(try await post(port: server.boundPort, json: .object(req)).json)
        let total = (warm["timings"]?["prompt_n"]?.int ?? 0) + (warm["timings"]?["cache_n"]?.int ?? 0)
        #expect((next["tokens_cached"]?.int ?? 0) >= total - 1)
    }

    @Test func incompleteRequestTimesOut() async throws {
        let server = try await makeHTTPServer(readTimeout: 0.3)
        defer { server.stop() }
        let start = Date()
        let r = try await sendHTTP(port: server.boundPort, raw: Data("POST /infill HTTP/1.1\r\nHost".utf8), timeout: 5)
        #expect(r.status == 408)
        #expect(Date().timeIntervalSince(start) < 3)
    }
}

@Suite struct SettledBytesTests {
    /// A stream sends only settled bytes. A later cut must never remove them.
    @Test func settledBytesStayInTheFinalText() throws {
        var cases = try Fixtures.jsonLines("editor.jsonl").map { c in
            (c.pieces, c["n_indent"]!.int!)
        }
        // Many new lines in one piece, and a cut at different depths.
        for n in [1, 2, 4] {
            cases.append(([Data("a\n\n  b\n c".utf8), Data("\n".utf8), Data("    d\nx".utf8), Data("y".utf8)], n))
            cases.append(([Data("a".utf8), Data("\n    b".utf8), Data("\n  x".utf8), Data("y".utf8)], n))
        }
        for (i, (pieces, nIndent)) in cases.enumerated() {
            var s = IndentStopper(nIndent: nIndent)
            var settled: [Data] = []
            for p in pieces {
                let stop = s.feed(p)
                settled.append(s.bytes.prefix(s.settledCount))
                #expect(s.settledCount <= s.bytes.count)
                if stop { break }
            }
            let final = s.bytes
            for (k, prefix) in settled.enumerated() {
                #expect(final.starts(with: prefix), "case \(i), piece \(k)")
            }
            #expect(s.stopped == false || s.settledCount == final.count, "case \(i): a stop settles all bytes")
        }
    }
}

extension JSONValue {
    /// The `pieces_b64` field as bytes.
    var pieces: [Data] { (self["pieces_b64"]?.array ?? []).map { Data(base64Encoded: $0.string!)! } }
}
