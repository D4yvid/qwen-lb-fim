import Core
import Foundation
import Network
import Prompt
import Runner

/// The `POST /infill` server on 127.0.0.1, with the request and response fields of the llama.cpp
/// server. It is a small HTTP/1.1 server: one request for each connection, then `Connection: close`.
///
/// The completions run on the same `Engine` (and so the same serial queue and slot 0) as the JSON channel.
public final class HTTPServer: @unchecked Sendable {
    /// Runs when a request header is read and when a connection closes. `main` uses it to reset
    /// the idle timer, so that a long request also keeps the process alive.
    public var onRequest: () -> Void = {}
    /// The port that the server listens on. It is set after `start` (useful with port 0).
    public private(set) var boundPort: UInt16 = 0

    private let engine: Engine
    private let port: UInt16
    private let queue = DispatchQueue(label: "lbfim.http")
    private var listener: NWListener?
    private var connections: [ObjectIdentifier: HTTPConnection] = [:]

    private let readTimeout: TimeInterval

    /// `readTimeout`: a connection that does not send a full request in this time gets 408 and closes.
    public init(engine: Engine, port: UInt16, readTimeout: TimeInterval = 30) {
        self.engine = engine
        self.port = port
        self.readTimeout = readTimeout
    }

    /// Starts to listen. Returns when the listener is ready. Throws `portInUse` when the port is busy.
    public func start() throws {
        let listener = try startLocalListener(port: port, queue: queue) { [weak self] conn in self?.accept(conn) }
        self.listener = listener
        boundPort = listener.port?.rawValue ?? port
    }

    /// Stops the listener and closes every connection. Do not call it on the server queue.
    public func stop() {
        dispatchPrecondition(condition: .notOnQueue(queue))
        queue.sync {
            listener?.cancel()
            listener = nil
            for c in connections.values { c.close() }
            connections = [:]
        }
    }

    private func accept(_ conn: NWConnection) {
        let c = HTTPConnection(connection: conn, engine: engine, queue: queue, readTimeout: readTimeout,
                               onActivity: { [weak self] in self?.onRequest() },
                               onClose: { [weak self] c in self?.connections.removeValue(forKey: ObjectIdentifier(c)) })
        connections[ObjectIdentifier(c)] = c
        c.start()
    }
}

// MARK: - Request

/// The fields of a `POST /infill` body. Other fields are ignored.
struct InfillBody {
    var request: InfillRequest
    var nPredict: Int
    var nIndent: Int
    var tMaxPredictMs: Int
    var stream: Bool
    /// The llama.cpp `response_fields`: when not empty, the reply holds only these paths, as flat keys.
    var responseFields: [String]

    /// Parses a request body. Returns the error message of a 400 reply when the body is not valid.
    static func parse(_ data: Data) -> Result<InfillBody, HTTPError> {
        guard let v = try? JSONDecoder().decode(JSONValue.self, from: data) else {
            return .failure(.badRequest("the body is not valid JSON"))
        }
        guard v.object != nil else { return .failure(.badRequest("the body must be a JSON object")) }
        guard let prefix = v["input_prefix"] else { return .failure(.badRequest("\"input_prefix\" is required")) }
        guard let suffix = v["input_suffix"] else { return .failure(.badRequest("\"input_suffix\" is required")) }
        guard let prefix = prefix.string else { return .failure(.badRequest("\"input_prefix\" must be a string")) }
        guard let suffix = suffix.string else { return .failure(.badRequest("\"input_suffix\" must be a string")) }
        let prompt = v["prompt"] ?? .string("")
        guard let prompt = prompt.string else { return .failure(.badRequest("\"prompt\" must be a string")) }

        var chunks: [ExtraChunk] = []
        if let extra = v["input_extra"] {
            guard let items = extra.array else {
                return .failure(.badRequest(
                    "\"input_extra\" must be an array of {\"filename\": string, \"text\": string}"))
            }
            for item in items {
                guard let text = item["text"]?.string else {
                    return .failure(.badRequest(
                        "extra_context chunk must contain a \"text\" field with a string value"))
                }
                let name = item["filename"] ?? .string("tmp")  // the llama.cpp default
                guard let filename = name.string else {
                    return .failure(.badRequest("extra_context chunk's \"filename\" field must be a string"))
                }
                chunks.append(ExtraChunk(filename: filename, text: text))
            }
        }

        func int(_ key: String, _ fallback: Int) -> Result<Int, HTTPError> {
            guard let x = v[key] else { return .success(fallback) }
            guard let n = x.int else { return .failure(.badRequest("\"\(key)\" must be an integer")) }
            return .success(n)
        }
        let nPredict: Int, nIndent: Int, tMax: Int
        switch (int("n_predict", 128), int("n_indent", 0), int("t_max_predict_ms", 0)) {
        case (.success(let a), .success(let b), .success(let c)): (nPredict, nIndent, tMax) = (a, b, c)
        case (.failure(let e), _, _), (_, .failure(let e), _), (_, _, .failure(let e)): return .failure(e)
        }
        var stream = false
        if let s = v["stream"] {
            guard case .bool(let b) = s else { return .failure(.badRequest("\"stream\" must be a boolean")) }
            stream = b
        }
        var fields: [String] = []
        if let f = v["response_fields"] {
            guard let items = f.array, items.allSatisfy({ $0.string != nil }) else {
                return .failure(.badRequest("\"response_fields\" must be an array of strings"))
            }
            fields = items.compactMap(\.string)
        }
        let req = InfillRequest(inputPrefix: prefix, inputSuffix: suffix, prompt: prompt, inputExtra: chunks)
        // A negative n_predict means no limit, as in llama.cpp. The engine clamps it to the context.
        return .success(InfillBody(request: req, nPredict: nPredict < 0 ? Int.max : nPredict,
                                   nIndent: nIndent, tMaxPredictMs: tMax, stream: stream,
                                   responseFields: fields))
    }
}

/// An HTTP error reply.
enum HTTPError: Error {
    case badRequest(String)
    case notFound
    case lengthRequired
    case tooLarge
    case timeout
    case server(String)

    var status: Int {
        switch self {
        case .badRequest: return 400
        case .notFound: return 404
        case .lengthRequired: return 411
        case .tooLarge: return 413
        case .timeout: return 408
        case .server: return 500
        }
    }

    /// The llama.cpp error body: `{"error": {"code", "message", "type"}}`.
    var body: JSONValue {
        let (message, type): (String, String)
        switch self {
        case .badRequest(let m): (message, type) = (m, "invalid_request_error")
        case .notFound: (message, type) = ("File Not Found", "not_found_error")
        case .lengthRequired: (message, type) = ("Content-Length is required", "invalid_request_error")
        case .tooLarge: (message, type) = ("the request is too large", "invalid_request_error")
        case .timeout: (message, type) = ("no full request after the read timeout", "invalid_request_error")
        case .server(let m): (message, type) = (m, "server_error")
        }
        return .object(["error": .object([
            "code": .number(Double(status)), "message": .string(message), "type": .string(type),
        ])])
    }
}

// MARK: - Response

/// The `timings` object of llama.cpp (`server_slot_stats::to_json`). `prompt_n` counts the prompt
/// tokens that ran, `cache_n` the prompt tokens that came from the slot cache. A rate with no time is 0.
func timingsJSON(_ r: GenerateResult) -> JSONValue {
    let promptN = Double(r.promptTokens - r.reusedTokens), predictedN = Double(r.pieces.count)
    return .object([
        "cache_n": .number(Double(r.reusedTokens)),
        "prompt_n": .number(promptN),
        "prompt_ms": .number(r.promptMs),
        "prompt_per_token_ms": .number(promptN > 0 ? r.promptMs / promptN : 0),
        "prompt_per_second": .number(r.promptMs > 0 ? 1e3 / r.promptMs * promptN : 0),
        "predicted_n": .number(predictedN),
        "predicted_ms": .number(r.predictMs),
        "predicted_per_token_ms": .number(predictedN > 0 ? r.predictMs / predictedN : 0),
        "predicted_per_second": .number(r.predictMs > 0 ? 1e3 / r.predictMs * predictedN : 0),
    ])
}

/// The llama.cpp `response_fields` filter (`json_get_nested_values`): each path is a list of keys
/// joined with `/`. The result has one flat key for each path that exists. An empty list keeps all.
func selectFields(_ paths: [String], _ v: JSONValue) -> JSONValue {
    if paths.isEmpty { return v }
    var out: [String: JSONValue] = [:]
    for path in paths {
        var cur: JSONValue? = v
        for key in path.split(separator: "/", omittingEmptySubsequences: false) {
            cur = cur?[String(key)]
        }
        if let cur { out[path] = cur }
    }
    return .object(out)
}

/// The JSON text of `v`, as UTF-8.
func jsonData(_ v: JSONValue) -> Data {
    let encoder = JSONEncoder()
    encoder.outputFormatting = .withoutEscapingSlashes  // "timings/prompt_n", as llama.cpp writes it
    return (try? encoder.encode(v)) ?? Data("{}".utf8)
}

/// The length of the bytes at the end of `bytes` that start a UTF-8 character but do not end it.
/// A stream holds them back until the next piece.
func incompleteUTF8Tail(_ bytes: Data) -> Int {
    var i = bytes.endIndex
    var continuation = 0
    while i > bytes.startIndex && continuation < 3 {
        let b = bytes[bytes.index(before: i)]
        if b & 0xC0 == 0x80 {
            continuation += 1
            i = bytes.index(before: i)
            continue
        }
        let need = b >= 0xF0 && b <= 0xF4 ? 4 : b >= 0xE0 && b <= 0xEF ? 3 : b >= 0xC2 && b <= 0xDF ? 2 : 1
        return need > continuation + 1 ? continuation + 1 : 0
    }
    return 0
}

/// The text that a stream sends: the bytes that the n_indent rule cannot cut later, with no
/// incomplete UTF-8 character at the end. It gets the pieces in order, on the engine queue.
final class StreamText: @unchecked Sendable {
    private let lock = NSLock()
    private var stopper: IndentStopper
    private var sentBytes = 0
    private var sentText = ""

    init(nIndent: Int) {
        stopper = IndentStopper(nIndent: nIndent)
    }

    /// Adds one piece. Returns the new text to send (it can be empty).
    func feed(_ piece: Data) -> String {
        lock.lock()
        defer { lock.unlock() }
        _ = stopper.feed(piece)
        let bytes = stopper.bytes
        let end = stopper.settledCount - incompleteUTF8Tail(bytes.prefix(stopper.settledCount))
        guard end > sentBytes else { return "" }
        let text = String(decoding: bytes[sentBytes..<end], as: UTF8.self)
        sentBytes = end
        sentText += text
        return text
    }

    /// The rest of `content` (the final text) after the sent text.
    func rest(of content: String) -> String {
        lock.lock()
        defer { lock.unlock() }
        guard content.hasPrefix(sentText) else { return "" }
        return String(content.unicodeScalars.dropFirst(sentText.unicodeScalars.count))
    }
}

// MARK: - Connection

/// One HTTP connection: it reads one request, answers it and closes.
private final class HTTPConnection: @unchecked Sendable {
    static let maxHead = 64 * 1024
    static let maxBody = 32 * 1024 * 1024

    private let connection: NWConnection
    private let engine: Engine
    private let queue: DispatchQueue
    private let readTimeout: TimeInterval
    private let onActivity: () -> Void
    private let onClose: (HTTPConnection) -> Void
    private var timeoutItem: DispatchWorkItem?
    private let cancel = CancelFlag()
    private var buffer = Data()
    private var head: (method: String, path: String, length: Int)?
    private var closed = false

    init(connection: NWConnection, engine: Engine, queue: DispatchQueue, readTimeout: TimeInterval,
         onActivity: @escaping () -> Void, onClose: @escaping (HTTPConnection) -> Void) {
        self.connection = connection
        self.engine = engine
        self.queue = queue
        self.readTimeout = readTimeout
        self.onActivity = onActivity
        self.onClose = onClose
    }

    func start() {
        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled: self?.close()
            default: break
            }
        }
        connection.start(queue: queue)
        let item = DispatchWorkItem { [weak self] in
            guard let self, !self.closed else { return }
            self.reply(.timeout)
        }
        timeoutItem = item
        queue.asyncAfter(deadline: .now() + readTimeout, execute: item)
        receive()
    }

    /// Stops a running generation and closes the connection. Call it on `queue`.
    func close() {
        if closed { return }
        closed = true
        timeoutItem?.cancel()
        cancel.cancel()
        connection.cancel()
        onClose(self)
        onActivity()
    }

    /// After the body: one pending receive. A client close (or an error) ends it, and then the
    /// connection closes, which stops the generation at its next decode step. Extra bytes are ignored.
    private func watchClose() {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [weak self] _, _, isComplete, error in
            guard let self, !self.closed else { return }
            if isComplete || error != nil { self.close() } else { self.watchClose() }
        }
    }

    private func receive() {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [weak self] data, _, isComplete, error in
            guard let self, !self.closed else { return }
            if let data { self.buffer.append(data) }
            switch self.step() {
            case .needMore:
                if isComplete || error != nil { self.close() } else { self.receive() }
            case .failed(let e):
                self.reply(e)
            case .body(let body):
                self.timeoutItem?.cancel()
                self.watchClose()
                self.handle(body)
            }
        }
    }

    private enum Step {
        case needMore
        case failed(HTTPError)
        case body(Data)
    }

    /// Reads the head and then the body from the buffer.
    private func step() -> Step {
        if head == nil {
            guard let end = buffer.range(of: Data("\r\n\r\n".utf8)) else {
                return buffer.count > Self.maxHead ? .failed(.tooLarge) : .needMore
            }
            let lines = String(decoding: buffer[..<end.lowerBound], as: UTF8.self).components(separatedBy: "\r\n")
            buffer = Data(buffer[end.upperBound...])
            onActivity()
            let parts = lines[0].split(separator: " ")
            guard parts.count == 3 else { return .failed(.badRequest("bad request line")) }
            let method = String(parts[0])
            let path = String(parts[1].split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false)[0])
            var headers: [String: String] = [:]
            for line in lines.dropFirst() {
                guard let colon = line.firstIndex(of: ":") else { continue }
                headers[line[..<colon].lowercased()] = line[line.index(after: colon)...]
                    .trimmingCharacters(in: .whitespaces)
            }
            guard method == "POST", path == "/infill" else { return .failed(.notFound) }
            guard let lengthText = headers["content-length"] else { return .failed(.lengthRequired) }
            guard let length = Int(lengthText), length >= 0 else {
                return .failed(.badRequest("bad Content-Length"))
            }
            guard length <= Self.maxBody else { return .failed(.tooLarge) }
            head = (method, path, length)
            if headers["expect"]?.lowercased() == "100-continue" {
                connection.send(content: Data("HTTP/1.1 100 Continue\r\n\r\n".utf8), completion: .contentProcessed { _ in })
            }
        }
        guard let head, buffer.count >= head.length else { return .needMore }
        return .body(Data(buffer.prefix(head.length)))
    }

    private func handle(_ data: Data) {
        let body: InfillBody
        switch InfillBody.parse(data) {
        case .failure(let e): return reply(e)
        case .success(let b): body = b
        }
        let options = GenerateOptions(maxTokens: body.nPredict, nIndent: body.nIndent,
                                      tMaxPredictMs: body.tMaxPredictMs, stopIds: engine.stopIds)
        let engine = self.engine, cancel = self.cancel
        if !body.stream {
            Task {
                do {
                    let r = try await engine.complete(body.request, options: options, isCancelled: { cancel.isCancelled })
                    let data = jsonData(selectFields(body.responseFields, Self.final(r, content: r.text)))
                    self.queue.async { self.reply(200, "application/json", data) }
                } catch {
                    self.queue.async { self.reply(.server("\(error)")) }
                }
            }
            return
        }

        sendHead(200, "text/event-stream", length: nil, extra: "Cache-Control: no-cache\r\n")
        let text = StreamText(nIndent: body.nIndent)
        let connection = self.connection
        @Sendable func event(_ v: JSONValue) {
            connection.send(content: Data("data: ".utf8) + jsonData(v) + Data("\n\n".utf8),
                            completion: .contentProcessed { _ in })
        }
        Task {
            do {
                let r = try await engine.complete(body.request, options: options, isCancelled: { cancel.isCancelled },
                                                  onPiece: { piece in
                    let t = text.feed(piece)
                    if !t.isEmpty { event(.object(["content": .string(t), "stop": .bool(false)])) }
                })
                let rest = text.rest(of: r.text)
                if !rest.isEmpty { event(.object(["content": .string(rest), "stop": .bool(false)])) }
                event(selectFields(body.responseFields, Self.final(r, content: "")))
            } catch {
                event(HTTPError.server("\(error)").body)
            }
            self.queue.async { self.finishAndClose() }
        }
    }

    /// The final (not streamed) response object, or the last event of a stream.
    private static func final(_ r: GenerateResult, content: String) -> JSONValue {
        .object([
            "content": .string(content), "stop": .bool(true),
            "tokens_cached": .number(Double(r.reusedTokens)), "tokens_predicted": .number(Double(r.pieces.count)),
            "tokens_evaluated": .number(Double(r.promptTokens)), "truncated": .bool(false),
            "timings": timingsJSON(r),
        ])
    }

    private func reply(_ e: HTTPError) {
        reply(e.status, "application/json", jsonData(e.body))
    }

    private func reply(_ status: Int, _ type: String, _ body: Data) {
        guard !closed else { return }
        sendHead(status, type, length: body.count)
        connection.send(content: body, completion: .contentProcessed { _ in })
        finishAndClose()
    }

    private func sendHead(_ status: Int, _ type: String, length: Int?, extra: String = "") {
        let reasons = [200: "OK", 400: "Bad Request", 404: "Not Found", 408: "Request Timeout", 411: "Length Required",
                       413: "Payload Too Large", 500: "Internal Server Error"]
        var head = "HTTP/1.1 \(status) \(reasons[status] ?? "Error")\r\nContent-Type: \(type); charset=utf-8\r\n"
        if let length { head += "Content-Length: \(length)\r\n" }
        head += extra + "Connection: close\r\n\r\n"
        connection.send(content: Data(head.utf8), completion: .contentProcessed { _ in })
    }

    /// Ends the response: the connection closes after the queued data is sent.
    private func finishAndClose() {
        guard !closed else { return }
        connection.send(content: nil, contentContext: .finalMessage, isComplete: true,
                        completion: .contentProcessed { [weak self] _ in self?.queue.async { self?.close() } })
    }
}
