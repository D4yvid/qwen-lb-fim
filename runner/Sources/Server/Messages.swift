import Core
import Foundation

/// A `complete` message: complete the text at the cursor.
public struct CompleteMsg: Sendable {
    public var id: JSONValue
    public var file: String
    public var cursor: VimPos
    /// The buffer text from line (cursor line - 256) to the cursor.
    public var prefix: String
    /// The buffer text from the cursor to the end of line (cursor line + 64).
    public var suffix: String

    public init(id: JSONValue, file: String, cursor: VimPos, prefix: String, suffix: String) {
        self.id = id
        self.file = file
        self.cursor = cursor
        self.prefix = prefix
        self.suffix = suffix
    }
}

/// A `changed` message: the buffer text changed from `before` to `after`.
public struct ChangedMsg: Sendable {
    public var id: JSONValue
    public var file: String
    public var before: String
    public var after: String
    public var cursor: VimPos

    public init(id: JSONValue, file: String, before: String, after: String, cursor: VimPos) {
        self.id = id
        self.file = file
        self.before = before
        self.after = after
        self.cursor = cursor
    }
}

/// A `buffer` message: the latest text of an open buffer.
public struct BufferMsg: Sendable {
    public var file: String
    public var version: Int
    public var text: String

    public init(file: String, version: Int, text: String) {
        self.file = file
        self.version = version
        self.text = text
    }
}

/// A message from the plugin.
public enum ClientMessage: Sendable {
    case complete(CompleteMsg)
    case changed(ChangedMsg)
    case buffer(BufferMsg)
    case cancel(id: JSONValue)
    case lspResult(req: JSONValue, result: JSONValue)

    /// Parses a frame `[n, message]` of the Vim JSON channel. The call ignores `n`.
    /// Returns nil for an unknown message type, a missing field or a field of the wrong type.
    public static func parse(_ frame: JSONValue) -> ClientMessage? {
        guard let f = frame.array, f.count == 2, let m = f[1].array, m.count == 2,
              let kind = m[0].string, let body = m[1].object else { return nil }
        func str(_ key: String) -> String? { body[key]?.string }
        func id(_ key: String) -> JSONValue? {
            switch body[key] {
            case .number(let n)?: return .number(n)
            case .string(let s)?: return .string(s)
            default: return nil
            }
        }
        func pos(_ key: String) -> VimPos? {
            guard let a = body[key]?.array, a.count == 2, let l = a[0].int, let c = a[1].int else { return nil }
            return VimPos(line: l, col: c)
        }
        switch kind {
        case "complete":
            guard let i = id("id"), let file = str("file"), let cursor = pos("cursor"),
                  let prefix = str("prefix"), let suffix = str("suffix") else { return nil }
            return .complete(CompleteMsg(id: i, file: file, cursor: cursor, prefix: prefix, suffix: suffix))
        case "changed":
            guard let i = id("id"), let file = str("file"), let before = str("before"), let after = str("after"),
                  let cursor = pos("cursor") else { return nil }
            return .changed(ChangedMsg(id: i, file: file, before: before, after: after, cursor: cursor))
        case "buffer":
            guard let file = str("file"), let version = body["version"]?.int, let text = str("text") else { return nil }
            return .buffer(BufferMsg(file: file, version: version, text: text))
        case "cancel":
            guard let i = id("id") else { return nil }
            return .cancel(id: i)
        case "lsp_result":
            guard let req = id("req") else { return nil }
            return .lspResult(req: req, result: body["result"] ?? .null)
        default:
            return nil
        }
    }
}

/// A message to the plugin.
public enum ServerMessage: Sendable {
    case chunk(id: JSONValue, text: String)
    case done(id: JSONValue)
    case suggest(id: JSONValue, items: [SuggestItem])
    case lsp(req: JSONValue, method: String, params: JSONValue)

    private var value: JSONValue {
        func num(_ n: Int) -> JSONValue { .number(Double(n)) }
        switch self {
        case .chunk(let id, let text):
            return .array([.string("chunk"), .object(["id": id, "text": .string(text)])])
        case .done(let id):
            return .array([.string("done"), .object(["id": id])])
        case .suggest(let id, let items):
            let list = items.map { it -> JSONValue in
                .object([
                    "file": .string(it.file), "line": num(it.line), "label": .string(it.label),
                    "range": .array([num(it.range.start.line), num(it.range.start.col),
                                     num(it.range.end.line), num(it.range.end.col)]),
                    "text": .string(it.text),
                ])
            }
            return .array([.string("suggest"), .object(["id": id, "items": .array(list)])])
        case .lsp(let req, let method, let params):
            return .array([.string("lsp"), .object(["req": req, "method": .string(method), "params": params])])
        }
    }

    /// The frame `[0, message]` and a final `\n`. Vim gives a frame with number 0 to the channel callback.
    public func encoded() -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var data = try! encoder.encode(JSONValue.array([.number(0), value]))
        data.append(0x0A)
        return data
    }
}
