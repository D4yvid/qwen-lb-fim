import Core
import Foundation

/// The error of `JSONStream.append`.
public enum JSONStreamError: Error, CustomStringConvertible {
    case invalid(String)
    case tooLarge(Int)

    public var description: String {
        switch self {
        case .invalid(let what): return "invalid JSON: \(what)"
        case .tooLarge(let n): return "a JSON value is larger than \(n) bytes"
        }
    }
}

/// Splits a byte stream into top-level JSON values. Each top-level value must be an array or an
/// object. Whitespace between values is ignored, and no separator is necessary.
public struct JSONStream {
    /// The largest size of one value in bytes.
    public let maxBytes: Int
    private var buffer: [UInt8] = []
    /// The next byte of `buffer` to scan.
    private var scan = 0
    /// The start of the current value in `buffer`, or nil between values.
    private var start: Int?
    private var depth = 0
    private var inString = false
    private var escape = false

    public init(maxBytes: Int = 32 << 20) {
        self.maxBytes = maxBytes
    }

    /// Adds `data` and returns each complete top-level value. A partial value stays for the next call.
    /// Throws on invalid JSON or on a value larger than `maxBytes`. After a throw, do not use the stream.
    public mutating func append(_ data: Data) throws -> [JSONValue] {
        buffer.append(contentsOf: data)
        var values: [JSONValue] = []
        let decoder = JSONDecoder()
        while scan < buffer.count {
            let b = buffer[scan]
            if let s = start {
                if inString {
                    if escape {
                        escape = false
                    } else if b == UInt8(ascii: "\\") {
                        escape = true
                    } else if b == UInt8(ascii: "\"") {
                        inString = false
                    }
                } else if b == UInt8(ascii: "\"") {
                    inString = true
                } else if b == UInt8(ascii: "[") || b == UInt8(ascii: "{") {
                    depth += 1
                } else if b == UInt8(ascii: "]") || b == UInt8(ascii: "}") {
                    depth -= 1
                    if depth == 0 {
                        let bytes = Data(buffer[s...scan])
                        do {
                            values.append(try decoder.decode(JSONValue.self, from: bytes))
                        } catch {
                            throw JSONStreamError.invalid(String(decoding: bytes.prefix(80), as: UTF8.self))
                        }
                        start = nil
                    }
                }
            } else if b == UInt8(ascii: "[") || b == UInt8(ascii: "{") {
                start = scan
                depth = 1
            } else if !(b == 0x20 || b == 0x0A || b == 0x0D || b == 0x09) {
                throw JSONStreamError.invalid("a top-level value must be an array or an object")
            }
            scan += 1
        }
        // Remove the bytes before the current value.
        let keep = start ?? scan
        if keep > 0 {
            buffer.removeFirst(keep)
            scan -= keep
            if start != nil { start = 0 }
        }
        if buffer.count > maxBytes { throw JSONStreamError.tooLarge(maxBytes) }
        return values
    }
}
