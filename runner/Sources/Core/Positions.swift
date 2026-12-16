import Foundation

/// A Vim position: a 1-based line and a 1-based byte column (Vim `col()`).
public struct VimPos: Hashable, Codable, Sendable {
    public var line: Int
    public var col: Int

    public init(line: Int, col: Int) {
        self.line = line
        self.col = col
    }
}

/// A range of Vim positions. The end is exclusive. An insert has `start == end`.
public struct VimRange: Hashable, Sendable {
    public var start: VimPos
    public var end: VimPos

    public init(start: VimPos, end: VimPos) {
        self.start = start
        self.end = end
    }
}

/// A text with line and byte-column access. Lines end at `\n`. A final `\n` ends the last line,
/// it does not start a new line (as in Vim).
public struct TextDoc {
    public let text: String
    private let bytes: [UInt8]
    /// The byte offset of the start of each line.
    private let starts: [Int]

    public init(_ text: String) {
        self.text = text
        bytes = Array(text.utf8)
        var s = [0]
        for (i, b) in bytes.enumerated() where b == 0x0A { s.append(i + 1) }
        if s.count > 1, s.last == bytes.count { s.removeLast() }
        starts = s
    }

    /// The number of lines.
    public var lineCount: Int { starts.count }

    /// The length of line `n` in bytes, without the `\n`.
    private func length(_ n: Int) -> Int {
        let end = n < starts.count ? starts[n] - 1 : (bytes.last == 0x0A ? bytes.count - 1 : bytes.count)
        return end - starts[n - 1]
    }

    /// The byte offset of `p` in the text. The column after the last byte of a line is valid.
    /// Returns nil when the line or the column is out of range.
    public func byteOffset(_ p: VimPos) -> Int? {
        guard p.line >= 1, p.line <= starts.count, p.col >= 1, p.col <= length(p.line) + 1 else { return nil }
        return starts[p.line - 1] + p.col - 1
    }

    /// The position of a byte offset. Offsets out of range are clamped to the text.
    public func pos(byteOffset: Int) -> VimPos {
        let off = min(max(byteOffset, 0), bytes.count)
        var lo = 0, hi = starts.count - 1
        while lo < hi {
            let mid = (lo + hi + 1) / 2
            if starts[mid] <= off { lo = mid } else { hi = mid - 1 }
        }
        return VimPos(line: lo + 1, col: off - starts[lo] + 1)
    }

    /// The text of line `n`, without the `\n`. Nil when the line does not exist.
    public func line(_ n: Int) -> String? {
        guard n >= 1, n <= starts.count else { return nil }
        let s = starts[n - 1]
        return String(decoding: bytes[s..<(s + length(n))], as: UTF8.self)
    }
}

/// One item of a `suggest` message: an edit in `file`, shown at `line`.
public struct SuggestItem: Equatable, Sendable {
    public var file: String
    public var line: Int
    public var label: String
    public var range: VimRange
    public var text: String

    public init(file: String, line: Int, label: String, range: VimRange, text: String) {
        self.file = file
        self.line = line
        self.label = label
        self.range = range
        self.text = text
    }
}
