import Core
import Foundation
import Server
import Testing

@Suite struct ChannelTests {
    private func frame(_ s: String) -> Data { Data(s.utf8) }

    @Test func splitMessageAcrossReads() throws {
        var stream = JSONStream()
        let text = #"[1,["buffer",{"file":"/a/é.c","version":3,"text":"x [\"]\" {"}]]"#
        let bytes = Data(text.utf8)
        let cut = bytes.firstIndex(of: 0xC3)! + 1  // in the middle of "é"
        #expect(try stream.append(bytes[..<cut]).isEmpty)
        let values = try stream.append(bytes[cut...])
        #expect(values.count == 1)
        let m = try #require(ClientMessage.parse(values[0]))
        guard case .buffer(let b) = m else { Issue.record("not a buffer message: \(m)"); return }
        #expect(b.file == "/a/é.c")
        #expect(b.version == 3)
        #expect(b.text == "x [\"]\" {")
    }

    @Test func twoMessagesInOneRead() throws {
        var stream = JSONStream()
        let values = try stream.append(frame("[1,[\"cancel\",{\"id\":4}]]\n[2,[\"cancel\",{\"id\":\"a\"}]][3,"))
        #expect(values.count == 2)
        guard case .cancel(let a) = ClientMessage.parse(values[0]), case .cancel(let b) = ClientMessage.parse(values[1]) else {
            Issue.record("not cancel messages: \(values)")
            return
        }
        #expect(a == .number(4))
        #expect(b == .string("a"))
        let rest = try stream.append(frame("[\"cancel\",{\"id\":5}]]"))
        #expect(rest.count == 1)
    }

    @Test func invalidJSONThrows() throws {
        var stream = JSONStream()
        #expect(throws: (any Error).self) { try stream.append(Data("[1, nope]\n".utf8)) }
        var other = JSONStream()
        #expect(throws: (any Error).self) { try other.append(Data("hello".utf8)) }
    }

    @Test func valueOverLimitThrows() throws {
        var stream = JSONStream(maxBytes: 64)
        #expect(throws: (any Error).self) { try stream.append(Data(("[\"" + String(repeating: "a", count: 100)).utf8)) }
    }

    @Test func unknownTypeIsIgnored() throws {
        var stream = JSONStream()
        let values = try stream.append(frame(#"[1,["hello",{}]]"#))
        #expect(ClientMessage.parse(values[0]) == nil)
        #expect(ClientMessage.parse(.array([.number(1)])) == nil)
        #expect(ClientMessage.parse(.string("complete")) == nil)
    }

    @Test func missingFieldIsIgnored() throws {
        var stream = JSONStream()
        let noPrefix = #"[1,["complete",{"id":1,"file":"/a.c","cursor":[1,1],"suffix":""}]]"#
        let badCursor = #"[1,["complete",{"id":1,"file":"/a.c","cursor":[1],"prefix":"","suffix":""}]]"#
        let good = #"[1,["complete",{"id":1,"file":"/a.c","cursor":[2,5],"prefix":"a\nint ","suffix":"\n"}]]"#
        let values = try stream.append(frame(noPrefix + badCursor + good))
        #expect(ClientMessage.parse(values[0]) == nil)
        #expect(ClientMessage.parse(values[1]) == nil)
        guard case .complete(let c) = ClientMessage.parse(values[2]) else { Issue.record("not complete"); return }
        #expect(c.id == .number(1))
        #expect(c.cursor == VimPos(line: 2, col: 5))
        #expect(c.prefix == "a\nint ")
    }

    @Test func parsesEveryClientMessage() throws {
        var stream = JSONStream()
        let text = #"[1,["changed",{"id":2,"file":"/a.c","before":"a","after":"b","cursor":[1,2]}]]"#
            + #"[0,["lsp_result",{"req":"r1","result":null}]]"#
        let values = try stream.append(frame(text))
        guard case .changed(let c) = ClientMessage.parse(values[0]) else { Issue.record("not changed"); return }
        #expect(c.before == "a" && c.after == "b" && c.cursor == VimPos(line: 1, col: 2))
        guard case .lspResult(let req, let result) = ClientMessage.parse(values[1]) else { Issue.record("not lsp_result"); return }
        #expect(req == .string("r1"))
        #expect(result == .null)
    }

    @Test func encodesWithZeroPrefix() throws {
        #expect(String(decoding: ServerMessage.done(id: .number(7)).encoded(), as: UTF8.self) == "[0,[\"done\",{\"id\":7}]]\n")
        #expect(String(decoding: ServerMessage.chunk(id: .string("x"), text: "a/é\n").encoded(), as: UTF8.self)
            == "[0,[\"chunk\",{\"id\":\"x\",\"text\":\"a/é\\n\"}]]\n")
    }

    @Test func encodesSuggestRangeAsFourNumbers() throws {
        let item = SuggestItem(file: "/p/a.c", line: 3, label: "case",
                               range: VimRange(start: VimPos(line: 3, col: 1), end: VimPos(line: 3, col: 4)), text: "x")
        let data = ServerMessage.suggest(id: .number(1), items: [item]).encoded()
        let v = try JSONDecoder().decode(JSONValue.self, from: data)
        let body = try #require(v[1]?[1])
        #expect(v[0] == .number(0))
        #expect(v[1]?[0] == .string("suggest"))
        #expect(body["items"]?[0]?["range"] == .array([.number(3), .number(1), .number(3), .number(4)]))
        #expect(body["items"]?[0]?["file"] == .string("/p/a.c"))
        let lsp = ServerMessage.lsp(req: .number(9), method: "textDocument/references", params: .object([:])).encoded()
        #expect(String(decoding: lsp, as: UTF8.self) == "[0,[\"lsp\",{\"method\":\"textDocument/references\",\"params\":{},\"req\":9}]]\n")
    }

    @Test func textDocBytesWithMultibyte() throws {
        let doc = TextDoc("aé→b\nx\n")
        #expect(doc.byteOffset(VimPos(line: 1, col: 7)) == 6)
        #expect(Array("aé→b".utf8)[6] == UInt8(ascii: "b"))
        #expect(doc.byteOffset(VimPos(line: 1, col: 8)) == 7, "the end of the line is a valid column")
        #expect(doc.byteOffset(VimPos(line: 1, col: 9)) == nil)
        #expect(doc.byteOffset(VimPos(line: 2, col: 1)) == 8)
        #expect(doc.byteOffset(VimPos(line: 4, col: 1)) == nil)
        #expect(doc.pos(byteOffset: 8) == VimPos(line: 2, col: 1))
        #expect(doc.pos(byteOffset: 6) == VimPos(line: 1, col: 7))
        #expect(doc.line(1) == "aé→b")
        #expect(doc.line(2) == "x")
        #expect(doc.line(0) == nil)
    }
}
