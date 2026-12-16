import Context
import Core
import Foundation
import Prompt
import TestSupport
import Testing

/// Counts the calls of a test walker.
final class WalkCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var n = 0
    func next() {
        lock.lock()
        n += 1
        lock.unlock()
    }
    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return n
    }
}

@Suite struct ProjectIndexTests {
    @Test func walkSkipsBuildFoldersAndCapsVisitedEntries() throws {
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        try write(root, "src/a.c", "")
        try write(root, "src/a.txt", "")
        for dir in ["node_modules", "build", "dist", ".build", "target", "vendor", ".cache"] {
            try write(root, "\(dir)/x.c", "")
        }
        #expect(walkProject(root: root) == WalkResult(files: ["src/a.c"], complete: true))
        for k in 0..<30 { try write(root, "many/f\(k).c", "") }
        let capped = walkProject(root: root, maxVisited: 10)
        #expect(capped.files.count < 10)
        #expect(!capped.complete)
    }

    @Test func listingIsEmptyUntilTheWalkEnds() async throws {
        let counter = WalkCounter()
        let index = ProjectIndex(walker: { _ in
            counter.next()
            Thread.sleep(forTimeInterval: 0.3)
            return WalkResult(files: ["a.h"])
        })
        #expect(index.listing(root: "/r", refresh: true) == nil)
        // A second request while the walk runs does not start a second walk.
        #expect(index.listing(root: "/r", refresh: true) == nil)
        await index.refresh(root: "/r").value
        #expect(counter.count == 1)
        #expect(index.listing(root: "/r", refresh: true)?.files == ["a.h"])
    }

    @Test func newBufferFileStartsAWalk() async throws {
        let counter = WalkCounter()
        let index = ProjectIndex(walker: { _ in
            counter.next()
            return WalkResult(files: ["a.h"])
        })
        await index.refresh(root: "/r").value
        index.noteFile("/r/a.h")  // known file: no walk
        index.noteFile("/other/b.h")  // outside the root: no walk
        index.noteFile("/r/notes.txt")  // not a model language: no walk
        try await Task.sleep(for: .milliseconds(50))
        #expect(counter.count == 1)
        index.noteFile("/r/b.h")
        await index.refresh(root: "/r").value
        #expect(counter.count == 2)
    }

    @Test func bufferMessagesStartNoWalkStorm() async throws {
        let counter = WalkCounter()
        // The walker never gives the new file (for example, it is not saved yet).
        let index = ProjectIndex(walker: { _ in
            counter.next()
            return WalkResult(files: ["a.h"])
        })
        await index.refresh(root: "/r").value
        for _ in 0..<20 {
            index.noteFile("/r/vendor/lib/x.c")
            index.noteFile("/r/build/gen.c")
            index.noteFile("/r/.hidden/y.c")
        }
        try await Task.sleep(for: .milliseconds(50))
        #expect(counter.count == 1)
        for _ in 0..<20 {
            index.noteFile("/r/src/new.ts")
            try await Task.sleep(for: .milliseconds(10))
        }
        try await Task.sleep(for: .milliseconds(100))
        #expect(counter.count == 2)
    }

    @Test func cappedListingStartsNoBufferWalk() async throws {
        let counter = WalkCounter()
        let index = ProjectIndex(walker: { _ in
            counter.next()
            return WalkResult(files: ["a.h"], complete: false)
        })
        await index.refresh(root: "/r").value
        index.noteFile("/r/b.h")
        try await Task.sleep(for: .milliseconds(50))
        #expect(counter.count == 1)
    }

    @Test func rootWithTrailingSlashIsTheSameRoot() async throws {
        let counter = WalkCounter()
        let index = ProjectIndex(walker: { _ in
            counter.next()
            return WalkResult(files: ["a.h"])
        })
        await index.refresh(root: "/r/").value
        #expect(index.listing(root: "/r", refresh: true)?.files == ["a.h"])
        index.noteFile("/r/a.h")
        try await Task.sleep(for: .milliseconds(50))
        #expect(counter.count == 1)
    }

    @Test func completionDoesNotWaitForASlowWalk() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        try write(root, "disk.h", "int disk;\n")
        let index = ProjectIndex(walker: { r in
            Thread.sleep(forTimeInterval: 2)
            return walkProject(root: r)
        })
        let builder = ContextBuilder(tokenizer: tok, index: index)
        let text = "#include \"disk.h\"\n#include \"open.h\"\nint main;\n"
        let buffers = [root + "/open.h": "int open_buffer;\n"]
        let start = Date()
        let got = builder.chunks(file: root + "/main.c", text: text, cursor: VimPos(line: 3, col: 1),
                                 state: ContextState(), buffers: buffers)
        #expect(Date().timeIntervalSince(start) < 0.5)
        // Without a listing, links come from the open buffers only.
        #expect(got.map(\.filename) == ["open.h"])
        await index.refresh(root: root).value
        let later = builder.chunks(file: root + "/main.c", text: text, cursor: VimPos(line: 3, col: 1),
                                   state: ContextState(), buffers: buffers)
        #expect(later.map(\.filename) == ["open.h", "disk.h"])
    }

    @Test func noWalkWithoutARootMarker() async throws {
        let tok = try await Fixtures.tokenizer()
        let bare = (NSTemporaryDirectory() as NSString).resolvingSymlinksInPath + "/lbfim-nomark-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: bare, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: bare) }
        try "int disk;\n".write(toFile: bare + "/disk.h", atomically: true, encoding: .utf8)
        let counter = WalkCounter()
        let index = ProjectIndex(walker: { _ in
            counter.next()
            return WalkResult(files: ["disk.h"])
        })
        let builder = ContextBuilder(tokenizer: tok, index: index)
        let got = builder.chunks(file: bare + "/main.c", text: "#include \"disk.h\"\n#include \"o.h\"\n",
                                 cursor: VimPos(line: 1, col: 1), state: ContextState(),
                                 buffers: [bare + "/o.h": "int o;\n"])
        try await Task.sleep(for: .milliseconds(100))
        #expect(counter.count == 0)
        #expect(got == [ExtraChunk(filename: "o.h", text: "int o;\n")])
    }

    @Test func cancelledRequestStartsNoWalk() async throws {
        let tok = try await Fixtures.tokenizer()
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        let counter = WalkCounter()
        let index = ProjectIndex(walker: { _ in
            counter.next()
            return WalkResult(files: [])
        })
        let builder = ContextBuilder(tokenizer: tok, index: index)
        let got = builder.chunks(file: root + "/main.c", text: "int a;\n", cursor: VimPos(line: 1, col: 1),
                                 state: ContextState(), buffers: [:], isCancelled: { true })
        try await Task.sleep(for: .milliseconds(100))
        #expect(got.isEmpty)
        #expect(counter.count == 0)
    }
}
