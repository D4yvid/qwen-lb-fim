import Foundation
import LBF
import Prompt
import Runner
import Server

/// Writes `lbfim-server: <message>` to stderr and exits with `code`.
func fail(_ message: String, code: Int32) -> Never {
    FileHandle.standardError.write(Data("lbfim-server: \(message)\n".utf8))
    exit(code)
}

let usage = "usage: lbfim-server --model <path.lbf> [--tokenizer <dir>] [--port 9932] [--idle-exit 600] [--kv-bits 8]\n"
    + "The JSON channel listens on --port. POST /infill (HTTP) listens on --port + 1."

var modelPath: String?
var tokenizerPath: String?
var port: UInt16 = 9932
var idleExit: TimeInterval = 600
var kvBits = 8

var args = CommandLine.arguments.dropFirst()
while let flag = args.popFirst() {
    guard let value = args.popFirst() else { fail("\(flag) needs a value\n\(usage)", code: 2) }
    switch flag {
    case "--model": modelPath = value
    case "--tokenizer": tokenizerPath = value
    case "--port":
        guard let p = UInt16(value), p > 0, p < UInt16.max else { fail("bad port \(value)", code: 2) }
        port = p
    case "--idle-exit":
        guard let s = TimeInterval(value), s > 0 else { fail("bad idle time \(value)", code: 2) }
        idleExit = s
    case "--kv-bits":
        guard let b = Int(value), b == 8 || b == 16 else { fail("bad KV bits \(value): use 8 or 16", code: 2) }
        kvBits = b
    default:
        fail("unknown flag \(flag)\n\(usage)", code: 2)
    }
}
guard let modelPath else { fail("--model is required\n\(usage)", code: 2) }
let modelURL = URL(fileURLWithPath: modelPath)
let tokenizerURL = tokenizerPath.map { URL(fileURLWithPath: $0) }
    ?? modelURL.deletingLastPathComponent().appendingPathComponent("tokenizer")

let server: ChannelServer
let http: HTTPServer
do {
    let file = try LBFFile(url: modelURL)
    let model = try Model(file: file, context: MetalContext(), kvBits: kvBits)
    let tokenizer = try await QwenTokenizer(folder: tokenizerURL, fim: file.config.fimTokens)
    // One engine: the JSON channel and HTTP share one serial model queue.
    let engine = Engine(model: model, tokenizer: tokenizer)
    server = ChannelServer(engine: engine, port: port, idleExit: idleExit)
    http = HTTPServer(engine: engine, port: port + 1)
} catch {
    fail("cannot load the model: \(error)", code: 1)
}
server.onIdleExit = { exit(0) }
http.onRequest = { server.noteActivity() }
do {
    try server.start()
    try http.start()
} catch ChannelServerError.portInUse(let p) {
    fail("port \(p) in use", code: 3)
} catch {
    fail("\(error)", code: 1)
}
FileHandle.standardError.write(Data(
    "lbfim-server: listening on 127.0.0.1:\(server.boundPort) (JSON channel), 127.0.0.1:\(http.boundPort) (HTTP)\n".utf8))
// The top-level code is async (it awaits the tokenizer), so `dispatchMain()` is not allowed here.
// The listener and the engine run on their own queues. The process ends with `exit`.
while true { try? await Task.sleep(nanoseconds: 3_600_000_000_000) }
