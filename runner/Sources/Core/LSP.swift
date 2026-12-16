import Foundation

/// The error of an LSP request that goes through the plugin.
public enum LSPError: Error, Equatable, Sendable {
    /// No `lsp_result` came before the time limit.
    case timeout
    /// The connection closed before the `lsp_result` came.
    case disconnected
}

/// Sends LSP requests to a language server and returns the results.
///
/// Positions in `params` and in the result use the contract form: every `position` is
/// `{line, character}` with a 1-based line and a 1-based byte column, and every `uri` is a
/// `file://` URI. The result is `.null` when the server has no result or the request failed.
public protocol LSPClient: Sendable {
    func request(_ method: String, _ params: JSONValue) async throws -> JSONValue
}

/// A place in a file: an absolute path and a range of Vim positions.
public struct Location: Equatable, Sendable {
    public var file: String
    /// The range of the name (a `Location` range, or a `LocationLink` selection range).
    public var range: VimRange
    /// The full range of the target, for example a whole declaration (`LocationLink`
    /// `targetRange`). Nil when the result gave no full range.
    public var fullRange: VimRange?

    public init(file: String, range: VimRange, fullRange: VimRange? = nil) {
        self.file = file
        self.range = range
        self.fullRange = fullRange
    }

    /// The locations in an LSP result in contract form. The result can be one `Location`, a
    /// list of `Location` or a list of `LocationLink`. For a `LocationLink`, `range` is
    /// `targetSelectionRange`, or `targetRange` when it has no selection range, and `fullRange`
    /// is `targetRange`.
    /// The call skips items that are not valid and URIs that are not `file://` URIs.
    public static func list(from value: JSONValue) -> [Location] {
        switch value {
        case .object:
            return one(value).map { [$0] } ?? []
        case .array(let items):
            return items.compactMap(one)
        default:
            return []
        }
    }

    private static func one(_ v: JSONValue) -> Location? {
        if let uri = v["uri"]?.string {
            guard let file = path(fromURI: uri), let r = v["range"].flatMap(vimRange) else { return nil }
            return Location(file: file, range: r)
        }
        if let uri = v["targetUri"]?.string {
            guard let file = path(fromURI: uri), let full = v["targetRange"].flatMap(vimRange) else { return nil }
            return Location(file: file, range: v["targetSelectionRange"].flatMap(vimRange) ?? full, fullRange: full)
        }
        return nil
    }
}

/// The Vim range of an LSP range in contract form, or nil when it is not valid.
public func vimRange(_ v: JSONValue) -> VimRange? {
    guard let s = v["start"].flatMap(vimPos), let e = v["end"].flatMap(vimPos) else { return nil }
    return VimRange(start: s, end: e)
}

/// The Vim position of an LSP position in contract form, or nil when it is not valid.
/// A line or a column below 1 is not valid.
public func vimPos(_ v: JSONValue) -> VimPos? {
    guard let l = v["line"]?.int, let c = v["character"]?.int, l >= 1, c >= 1 else { return nil }
    return VimPos(line: l, col: c)
}

/// The bytes that a `file://` URI path keeps as they are: RFC 3986 unreserved characters and `/`.
private let uriPathKeep = CharacterSet(charactersIn:
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~/")

/// The `file://` URI of an absolute path. The URI percent-encodes the UTF-8 bytes of the path
/// as they are. It does not change the Unicode form (Foundation `URL` gives the decomposed form
/// on macOS, and then the path does not match the Vim path).
public func fileURI(_ path: String) -> String {
    "file://" + (path.addingPercentEncoding(withAllowedCharacters: uriPathKeep) ?? path)
}

/// The absolute path of a `file://` URI, or nil when the URI is not a `file://` URI with an
/// absolute path. The URI can have an empty host (`file:///p`), the host `localhost`, or no
/// host (`file:/p`). A raw `#` or `?` is part of the path: the call does not read a fragment
/// or a query. Nil when the decoded bytes are not valid UTF-8.
public func path(fromURI uri: String) -> String? {
    guard uri.count > 5, uri.prefix(5).lowercased() == "file:" else { return nil }
    var rest = Substring(uri.dropFirst(5))
    if rest.hasPrefix("//") {
        rest = rest.dropFirst(2)
        let slash = rest.firstIndex(of: "/") ?? rest.endIndex
        let host = rest[..<slash].lowercased()
        guard host.isEmpty || host == "localhost" else { return nil }
        rest = rest[slash...]
    }
    guard rest.hasPrefix("/"), let decoded = rest.removingPercentEncoding else { return nil }
    return decoded
}

/// The params of a request at a position: `{"textDocument": {"uri"}, "position": {"line", "character"}}`.
public func positionParams(file: String, pos: VimPos) -> JSONValue {
    .object([
        "textDocument": .object(["uri": .string(fileURI(file))]),
        "position": .object(["line": .number(Double(pos.line)), "character": .number(Double(pos.col))]),
    ])
}
