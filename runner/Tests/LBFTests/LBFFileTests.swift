import Core
import Foundation
import LBF
import TestSupport
import Testing

/// Copies the tiny model to a temp file, applies `change` to its bytes, and returns the URL.
private func modifiedCopy(_ change: (inout Data) -> Void) throws -> URL {
    var data = try Data(contentsOf: Fixtures.url("tiny/model.lbf"))
    change(&data)
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("lbftest-\(UUID().uuidString).lbf")
    try data.write(to: url)
    return url
}

@Test func headerMatchesPythonReader() throws {
    let file = try LBFFile(url: Fixtures.url("tiny/model.lbf"))
    let ref = try JSONDecoder().decode(JSONValue.self, from: Data(contentsOf: Fixtures.url("lbf_header.json")))
    #expect(file.config.formatVersion == 1)
    #expect(file.config.modelArgs.hiddenSize == 256)
    #expect(file.config.modelArgs.headDim == 64)
    #expect(file.config.modelArgs.numKeyValueHeads == 2)
    #expect(file.config.modelArgs.tieWordEmbeddings)
    #expect(file.config.embedding.bits == 4)
    #expect(file.config.embedding.groupSize == 64)
    #expect(Int(file.config.fimTokens.pre) == ref["config"]!["fim_tokens"]!["pre"]!.int)
    #expect(Int(file.config.fimTokens.eot) == ref["config"]!["fim_tokens"]!["eot"]!.int)
    #expect(file.tensors.count == ref["tensors"]!.object!.count)
    for (name, t) in file.tensors {
        #expect(t.offset % 256 == 0)
        #expect(t.offset == ref["tensors"]![name]!["offset"]!.int)
        #expect(t.shape == ref["tensors"]![name]!["shape"]!.array!.compactMap(\.int))
        let head = try file.bytes(name).prefix(8).map { String(format: "%02x", $0) }.joined()
        #expect(head == ref["first8"]![name]!.string)
    }
    #expect(file.tensors["model.layers.0.self_attn.q_proj.U"]!.cols == file.config.splitDims["model.layers.0.self_attn.q_proj"])
    #expect(file.tensors["model.embed_tokens.weight"]!.dtype == .u32)
    #expect(file.tensors["model.norm.weight"]!.dtype == .f16)
}

@Test func rejectsBadMagic() throws {
    let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("lbftest-\(UUID().uuidString).lbf")
    try Data(count: 16).write(to: tmp)
    defer { try? FileManager.default.removeItem(at: tmp) }
    #expect(throws: LBFError.badMagic) { try LBFFile(url: tmp) }
}

@Test func rejectsTensorPastEnd() throws {
    let tmp = try modifiedCopy { $0.removeLast(256) }
    defer { try? FileManager.default.removeItem(at: tmp) }
    #expect(throws: LBFError.self) { try LBFFile(url: tmp) }
}

@Test func rejectsUnsupportedVersion() throws {
    let tmp = try modifiedCopy { data in
        let old = Data("\"format_version\": 1".utf8)
        let new = Data("\"format_version\": 7".utf8)
        let range = data.range(of: old)!
        data.replaceSubrange(range, with: new)
    }
    defer { try? FileManager.default.removeItem(at: tmp) }
    #expect(throws: LBFError.unsupportedVersion(7)) { try LBFFile(url: tmp) }
}

@Test func bytesOfUnknownTensorThrows() throws {
    let file = try LBFFile(url: Fixtures.url("tiny/model.lbf"))
    #expect(throws: LBFError.self) { try file.bytes("no.such.tensor") }
}
