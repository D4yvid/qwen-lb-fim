import Core
import Foundation

/// An error of the `.lbf` reader.
public enum LBFError: Error, Equatable {
    case badMagic
    case badHeader(String)
    case unsupportedVersion(Int)
    case badTensor(String)
}

/// The element type of a tensor.
public enum LBFDType: String, Decodable, Sendable {
    case u32
    case f16
    case u8

    /// The size of one element in bytes.
    public var size: Int {
        switch self {
        case .u32: return 4
        case .f16: return 2
        case .u8: return 1
        }
    }
}

/// One entry of the `tensors` object of the header.
public struct LBFTensor: Decodable, Sendable {
    public var dtype: LBFDType
    public var shape: [Int]
    public var offset: Int
    public var nbytes: Int
    /// The number of sign columns before packing. Only packed sign tensors have it.
    public var cols: Int?
}

/// A `.lbf` file mapped into memory. The layout is in `docs/lbf-format.md`.
///
/// The init maps the whole file with one `mmap`. The file stays mapped while the object lives.
public final class LBFFile {
    public static let magic: [UInt8] = [0x4C, 0x42, 0x46, 0x49, 0x4D, 0x00, 0x00, 0x01]
    public static let alignment = 256
    public static let formatVersion = 1

    public let config: LBFConfig
    public let tensors: [String: LBFTensor]
    /// The start of the mapped file.
    public let base: UnsafeRawPointer
    /// The size of the mapped file in bytes.
    public let length: Int

    private struct Header: Decodable {
        var config: JSONValue
        var tensors: [String: LBFTensor]
    }

    public init(url: URL) throws {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw LBFError.badHeader("cannot open \(url.path): \(String(cString: strerror(errno)))")
        }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0 else {
            throw LBFError.badHeader("cannot stat \(url.path): \(String(cString: strerror(errno)))")
        }
        let length = Int(st.st_size)
        guard length >= 16 else { throw LBFError.badMagic }
        guard let map = mmap(nil, length, PROT_READ, MAP_PRIVATE, fd, 0), map != MAP_FAILED else {
            throw LBFError.badHeader("cannot map \(url.path): \(String(cString: strerror(errno)))")
        }
        let base = UnsafeRawPointer(map)
        do {
            (config, tensors) = try Self.parse(base: base, length: length)
        } catch {
            munmap(map, length)
            throw error
        }
        self.base = base
        self.length = length
    }

    deinit {
        munmap(UnsafeMutableRawPointer(mutating: base), length)
    }

    /// Returns the bytes of the tensor `name`. The buffer is valid while this object lives.
    public func bytes(_ name: String) throws -> UnsafeRawBufferPointer {
        guard let t = tensors[name] else { throw LBFError.badTensor("no tensor \(name)") }
        return UnsafeRawBufferPointer(start: base + t.offset, count: t.nbytes)
    }

    private static func parse(base: UnsafeRawPointer, length: Int) throws -> (LBFConfig, [String: LBFTensor]) {
        let head = UnsafeRawBufferPointer(start: base, count: 16)
        guard Array(head.prefix(8)) == magic else { throw LBFError.badMagic }
        var headerLength: UInt64 = 0
        withUnsafeMutableBytes(of: &headerLength) { $0.copyMemory(from: UnsafeRawBufferPointer(rebasing: head[8..<16])) }
        headerLength = UInt64(littleEndian: headerLength)
        guard headerLength <= UInt64(length - 16) else {
            throw LBFError.badHeader("header length \(headerLength) is past the end of the file")
        }
        let json = Data(bytes: base + 16, count: Int(headerLength))
        let header: Header
        do {
            header = try JSONDecoder().decode(Header.self, from: json)
        } catch {
            throw LBFError.badHeader("invalid header JSON: \(error)")
        }
        // Check the version before the full config decode, so a newer file gives a clear error.
        guard let version = header.config["format_version"]?.int else {
            throw LBFError.badHeader("no format_version")
        }
        guard version == formatVersion else { throw LBFError.unsupportedVersion(version) }
        let config: LBFConfig
        do {
            config = try JSONDecoder().decode(LBFConfig.self, from: JSONEncoder().encode(header.config))
        } catch {
            throw LBFError.badHeader("invalid config: \(error)")
        }
        let dataStart = 16 + Int(headerLength)
        for (name, t) in header.tensors {
            guard t.offset % alignment == 0 else {
                throw LBFError.badTensor("\(name): offset \(t.offset) is not a multiple of \(alignment)")
            }
            guard t.offset >= dataStart, t.nbytes >= 0, t.offset <= length, t.nbytes <= length - t.offset else {
                throw LBFError.badTensor("\(name): bytes \(t.offset)..<\(t.offset + t.nbytes) are outside the file data")
            }
            guard t.shape.allSatisfy({ $0 >= 0 }) else {
                throw LBFError.badTensor("\(name): negative dimension in shape \(t.shape)")
            }
            let expected = t.shape.reduce(t.dtype.size, *)
            guard expected == t.nbytes else {
                throw LBFError.badTensor("\(name): nbytes \(t.nbytes) is not \(expected) for shape \(t.shape)")
            }
        }
        return (config, header.tensors)
    }
}
