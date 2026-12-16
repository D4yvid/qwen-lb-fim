import Core
import Foundation
import Server
import TestSupport
import Testing

/// Keeps the messages that a bridge or a session sends.
final class SentBox: @unchecked Sendable {
    private let lock = NSLock()
    private var list: [ServerMessage] = []

    func add(_ m: ServerMessage) {
        lock.lock()
        list.append(m)
        lock.unlock()
    }

    var all: [ServerMessage] {
        lock.lock()
        defer { lock.unlock() }
        return list
    }

    /// The `lsp` messages as `(req, method, params)`.
    var lsp: [(req: JSONValue, method: String, params: JSONValue)] {
        all.compactMap { m in
            if case .lsp(let req, let method, let params) = m { return (req, method, params) }
            return nil
        }
    }
}

/// Waits until `box` holds `count` `lsp` messages, for at most 5 s.
private func waitLsp(_ box: SentBox, count: Int) async -> Bool {
    await waitUntil(timeout: 5) { box.lsp.count >= count }
}

@Suite struct LSPBridgeTests {
    @Test func requestSendsLspAndReturnsResult() async throws {
        let box = SentBox()
        let bridge = LSPBridge(send: { box.add($0) })
        let params = positionParams(file: "/p/a b.c", pos: VimPos(line: 3, col: 5))
        async let result = bridge.request("textDocument/definition", params)
        #expect(await waitLsp(box, count: 1))
        let sent = try #require(box.lsp.first)
        #expect(sent.req == .number(1))
        #expect(sent.method == "textDocument/definition")
        #expect(sent.params == params)
        let frame = String(decoding: try #require(box.all.first).encoded(), as: UTF8.self)
        #expect(frame.hasPrefix(#"[0,["lsp",{"method":"textDocument/definition","params":"#))
        let answer: JSONValue = .array([.object(["uri": .string("file:///p/b.c")])])
        await bridge.deliver(req: .number(1), result: answer)
        #expect(try await result == answer)
    }

    @Test func reqCountsFromOne() async throws {
        let box = SentBox()
        let bridge = LSPBridge(send: { box.add($0) })
        async let a = bridge.request("m", .null)
        #expect(await waitLsp(box, count: 1))
        async let b = bridge.request("m", .null)
        #expect(await waitLsp(box, count: 2))
        #expect(box.lsp.map(\.req) == [.number(1), .number(2)])
        await bridge.deliver(req: .number(2), result: .string("b"))
        await bridge.deliver(req: .number(1), result: .string("a"))
        #expect(try await a == .string("a"))
        #expect(try await b == .string("b"))
    }

    @Test func nullResultReturnsNull() async throws {
        let box = SentBox()
        let bridge = LSPBridge(send: { box.add($0) })
        async let result = bridge.request("textDocument/diagnostic", .null)
        #expect(await waitLsp(box, count: 1))
        await bridge.deliver(req: .number(1), result: .null)
        #expect(try await result == .null)
    }

    @Test func timeoutThrowsAndRemovesPending() async throws {
        let box = SentBox()
        let bridge = LSPBridge(send: { box.add($0) }, timeout: .milliseconds(100))
        let start = ContinuousClock.now
        await #expect(throws: LSPError.timeout) { try await bridge.request("textDocument/references", .null) }
        #expect(ContinuousClock.now - start < .seconds(1))
        #expect(await bridge.pendingCount == 0)
        // A late answer for the old req changes nothing.
        await bridge.deliver(req: .number(1), result: .string("late"))
        async let next = bridge.request("textDocument/references", .null)
        #expect(await waitLsp(box, count: 2))
        #expect(box.lsp[1].req == .number(2))
        await bridge.deliver(req: .number(2), result: .string("ok"))
        #expect(try await next == .string("ok"))
    }

    @Test func cancelRemovesPendingAtOnce() async throws {
        let box = SentBox()
        let bridge = LSPBridge(send: { box.add($0) }, timeout: .seconds(5))
        let start = ContinuousClock.now
        let task = Task { try await bridge.request("textDocument/references", .null) }
        #expect(await waitLsp(box, count: 1))
        try await Task.sleep(for: .milliseconds(50))
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(ContinuousClock.now - start < .seconds(1))
        #expect(await bridge.pendingCount == 0)
    }

    @Test func cancelledTaskSendsNoLsp() async throws {
        let box = SentBox()
        let bridge = LSPBridge(send: { box.add($0) })
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await bridge.request("textDocument/references", .null)
        }
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(box.all.isEmpty)
        #expect(await bridge.pendingCount == 0)
    }

    @Test func unknownReqIsIgnored() async throws {
        let box = SentBox()
        let bridge = LSPBridge(send: { box.add($0) })
        async let result = bridge.request("m", .null)
        #expect(await waitLsp(box, count: 1))
        await bridge.deliver(req: .number(7), result: .string("x"))
        await bridge.deliver(req: .string("1"), result: .string("x"))
        #expect(await bridge.pendingCount == 1)
        await bridge.deliver(req: .number(1), result: .string("ok"))
        #expect(try await result == .string("ok"))
    }

    @Test func disconnectFailsAll() async throws {
        let box = SentBox()
        let bridge = LSPBridge(send: { box.add($0) })
        let a = Task { try await bridge.request("a", .null) }
        let b = Task { try await bridge.request("b", .null) }
        #expect(await waitLsp(box, count: 2))
        await bridge.failAll()
        await #expect(throws: LSPError.disconnected) { try await a.value }
        await #expect(throws: LSPError.disconnected) { try await b.value }
        #expect(await bridge.pendingCount == 0)
        // After the disconnect, a new request fails at once and sends nothing.
        await #expect(throws: LSPError.disconnected) { try await bridge.request("c", .null) }
        #expect(box.lsp.count == 2)
    }

    @Test func requestsGoToTheTriggeringConnection() async throws {
        let engine = Engine(model: try Fixtures.tinyModel(), tokenizer: try await Fixtures.tokenizer())
        let boxA = SentBox(), boxB = SentBox()
        let a = Session(engine: engine) { boxA.add($0) }
        let b = Session(engine: engine) { boxB.add($0) }
        async let result = a.lsp.request("textDocument/references", .null)
        #expect(await waitLsp(boxA, count: 1))
        #expect(boxB.all.isEmpty)
        // An answer on connection B does not resolve the request of connection A.
        await b.handle(.lspResult(req: .number(1), result: .string("from b")))
        #expect(await a.lsp.pendingCount == 1)
        await a.handle(.lspResult(req: .number(1), result: .string("from a")))
        #expect(try await result == .string("from a"))
        #expect(boxB.all.isEmpty)
    }

    @Test func sessionCloseFailsPendingRequests() async throws {
        let engine = Engine(model: try Fixtures.tinyModel(), tokenizer: try await Fixtures.tokenizer())
        let box = SentBox()
        let s = Session(engine: engine) { box.add($0) }
        let result = Task { try await s.lsp.request("textDocument/references", .null) }
        #expect(await waitLsp(box, count: 1))
        await s.close()
        await #expect(throws: LSPError.disconnected) { try await result.value }
    }

    @Test func locationListAcceptsAllShapes() throws {
        func pos(_ l: Int, _ c: Int) -> JSONValue {
            .object(["line": .number(Double(l)), "character": .number(Double(c))])
        }
        func range(_ l1: Int, _ c1: Int, _ l2: Int, _ c2: Int) -> JSONValue {
            .object(["start": pos(l1, c1), "end": pos(l2, c2)])
        }
        let r = VimRange(start: VimPos(line: 2, col: 5), end: VimPos(line: 2, col: 9))
        let one: JSONValue = .object(["uri": .string("file:///p/a.c"), "range": range(2, 5, 2, 9)])
        #expect(Location.list(from: one) == [Location(file: "/p/a.c", range: r)])

        let many: JSONValue = .array([
            one,
            .object(["uri": .string("file:///p/d%C3%A9j%C3%A0%20vu.c"), "range": range(1, 1, 1, 4)]),
        ])
        #expect(Location.list(from: many) == [
            Location(file: "/p/a.c", range: r),
            Location(file: "/p/déjà vu.c", range: VimRange(start: VimPos(line: 1, col: 1), end: VimPos(line: 1, col: 4))),
        ])

        let links: JSONValue = .array([.object([
            "targetUri": .string("file:///p/b.ts"),
            "targetRange": range(10, 1, 14, 2),
            "targetSelectionRange": range(10, 17, 10, 20),
        ])])
        // A link keeps the selection range as `range` and the target range as `fullRange`.
        #expect(Location.list(from: links) == [
            Location(file: "/p/b.ts", range: VimRange(start: VimPos(line: 10, col: 17), end: VimPos(line: 10, col: 20)),
                     fullRange: VimRange(start: VimPos(line: 10, col: 1), end: VimPos(line: 14, col: 2))),
        ])
        // A plain `Location` has no full range.
        #expect(Location.list(from: one).first?.fullRange == nil)

        // A link without a selection range uses the target range for both.
        let bare: JSONValue = .array([.object(["targetUri": .string("file:///p/b.ts"), "targetRange": range(3, 1, 3, 2)])])
        let r3 = VimRange(start: VimPos(line: 3, col: 1), end: VimPos(line: 3, col: 2))
        #expect(Location.list(from: bare) == [Location(file: "/p/b.ts", range: r3, fullRange: r3)])

        // A line or a column below 1 is not valid in contract form.
        let zero: JSONValue = .array([
            .object(["uri": .string("file:///p/a.c"), "range": range(0, 1, 0, 2)]),
            .object(["uri": .string("file:///p/a.c"), "range": range(1, 0, 1, 2)]),
            .object(["uri": .string("file:///p/a.c"), "range": range(1, 1, -1, 2)]),
        ])
        #expect(Location.list(from: zero).isEmpty)

        // No result, a bad item or a URI that is not a file gives no location.
        #expect(Location.list(from: .null).isEmpty)
        #expect(Location.list(from: .array([])).isEmpty)
        let bad: JSONValue = .array([
            .object(["uri": .string("file:///p/a.c")]),
            .object(["uri": .string("https://x/a.c"), "range": range(1, 1, 1, 2)]),
            .string("x"),
            one,
        ])
        #expect(Location.list(from: bad) == [Location(file: "/p/a.c", range: r)])
    }

    @Test func fileURIRoundTrip() throws {
        #expect(fileURI("/p/a.c") == "file:///p/a.c")
        #expect(fileURI("/p/déjà vu.c") == "file:///p/d%C3%A9j%C3%A0%20vu.c")
        #expect(path(fromURI: "file:///p/d%C3%A9j%C3%A0%20vu.c") == "/p/déjà vu.c")
        #expect(path(fromURI: fileURI("/p/x#y?.c")) == "/p/x#y?.c")
        // A raw `#` or `?` is part of the path, not a fragment or a query.
        #expect(path(fromURI: "file:///p/x#y.c") == "/p/x#y.c")
        #expect(path(fromURI: "file:///p/x?y.c") == "/p/x?y.c")
        #expect(path(fromURI: "file://localhost/p/a.c") == "/p/a.c")
        #expect(path(fromURI: "FILE:///p/a.c") == "/p/a.c")
        #expect(path(fromURI: "file://otherhost/p/a.c") == nil)
        #expect(path(fromURI: "file:///p/%FF.c") == nil)
        #expect(path(fromURI: "https://x/a.c") == nil)
        #expect(path(fromURI: "not a uri") == nil)
    }

    @Test func positionParamsHasUriAndPosition() throws {
        let p = positionParams(file: "/p/a.c", pos: VimPos(line: 3, col: 7))
        #expect(p == .object([
            "textDocument": .object(["uri": .string("file:///p/a.c")]),
            "position": .object(["line": .number(3), "character": .number(7)]),
        ]))
    }
}
