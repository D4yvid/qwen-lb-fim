import Foundation
import LBF
import Metal

/// An error of the Metal setup.
public enum MetalError: Error, CustomStringConvertible {
    case noDevice
    case noQueue
    case noSource
    case noFunction(String)
    case noBuffer(String)
    case commandFailed(String)

    public var description: String {
        switch self {
        case .noDevice: return "no Metal device"
        case .noQueue: return "cannot make a Metal command queue"
        case .noSource: return "Metal/kernels.metal is not in the Runner bundle"
        case .noFunction(let name): return "no Metal function \(name)"
        case .noBuffer(let what): return "cannot make a Metal buffer: \(what)"
        case .commandFailed(let what): return "Metal command buffer failed: \(what)"
        }
    }
}

/// A Metal buffer and a byte offset in it.
public struct BufferRef {
    public var buffer: MTLBuffer
    public var offset: Int

    public init(_ buffer: MTLBuffer, offset: Int = 0) {
        self.buffer = buffer
        self.offset = offset
    }
}

/// The Metal device, the command queue and the compiled kernels.
///
/// The init compiles `Metal/kernels.metal` from the Runner bundle at run time.
public final class MetalContext {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    private let library: MTLLibrary
    private var pipelines: [String: MTLComputePipelineState] = [:]

    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw MetalError.noDevice }
        guard let queue = device.makeCommandQueue() else { throw MetalError.noQueue }
        guard let url = Bundle.module.url(forResource: "kernels", withExtension: "metal", subdirectory: "Metal") else {
            throw MetalError.noSource
        }
        let source = try String(contentsOf: url, encoding: .utf8)
        self.device = device
        self.queue = queue
        self.library = try device.makeLibrary(source: source, options: MTLCompileOptions())
    }

    /// Returns the pipeline of the kernel function `name`. The context keeps each pipeline after the first call.
    public func pipeline(_ name: String) throws -> MTLComputePipelineState {
        if let p = pipelines[name] { return p }
        guard let fn = library.makeFunction(name: name) else { throw MetalError.noFunction(name) }
        let p = try device.makeComputePipelineState(function: fn)
        pipelines[name] = p
        return p
    }

    /// Returns a shared buffer that holds a copy of `values`.
    public func buffer<T>(_ values: [T]) -> MTLBuffer {
        let n = max(values.count * MemoryLayout<T>.stride, 1)
        return values.withUnsafeBytes { raw in
            device.makeBuffer(bytes: raw.baseAddress ?? UnsafeRawPointer(bitPattern: 1)!, length: n,
                              options: .storageModeShared)!
        }
    }

    /// Returns a shared buffer of `length` zero bytes.
    public func buffer(length: Int) -> MTLBuffer {
        device.makeBuffer(length: max(length, 1), options: .storageModeShared)!
    }

    /// Returns a buffer on the memory map of `file`, with no copy. Tensor offsets of the file are offsets in the buffer.
    ///
    /// The buffer length is the file length rounded up to the page size. The map covers these pages,
    /// but the bytes after the file end are padding. Do not read them.
    /// The buffer keeps a strong reference to `file`, so the map stays valid while the buffer lives.
    public func weightBuffer(_ file: LBFFile) throws -> MTLBuffer {
        let page = Int(getpagesize())
        let length = (file.length + page - 1) / page * page
        guard Int(bitPattern: file.base) % page == 0 else { throw MetalError.noBuffer("the map is not page aligned") }
        let buffer = device.makeBuffer(bytesNoCopy: UnsafeMutableRawPointer(mutating: file.base), length: length,
                                       options: .storageModeShared,
                                       deallocator: { _, _ in withExtendedLifetime(file) {} })
        guard let buffer else { throw MetalError.noBuffer("bytesNoCopy on the .lbf map, \(length) bytes") }
        return buffer
    }

    /// Encodes the work of `body` in one compute encoder, runs it and waits for the end.
    public func run(_ body: (MTLComputeCommandEncoder) throws -> Void) throws {
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw MetalError.commandFailed("cannot make a command buffer")
        }
        do {
            try body(enc)
        } catch {
            enc.endEncoding()
            throw error
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw MetalError.commandFailed("\(error)") }
    }
}
