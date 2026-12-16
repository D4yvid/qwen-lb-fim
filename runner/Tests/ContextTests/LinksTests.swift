import Context
import Core
import Foundation
import TestSupport
import Testing

@Suite struct LinksTests {
    @Test func linksMatchPython() throws {
        let cases = try Fixtures.jsonLines("links.jsonl")
        #expect(cases.count >= 18)
        for c in cases {
            let name = c["name"]!.string!
            let lang = try #require(Lang(rawValue: c["lang"]!.string!), "\(name)")
            let target = c["target"]!.string!
            let files = c["files"]!.array!
            let text = try #require(files.first { $0["path"]?.string == target }?["text"]?.string)
            let got = linkedPaths(lang: lang, file: target, text: text,
                                  candidates: files.map { $0["path"]!.string! })
            let want = c["expected"]!.array!.map { $0.string! }
            #expect(got == want, "\(name)")
        }
    }

    @Test func fileLangUsesTheExtensionMap() {
        #expect(fileLang("/p/a.c") == .c)
        #expect(fileLang("a.H") == .c)
        #expect(fileLang("x.d.ts") == .typescript)
        #expect(fileLang("x.tsx") == .typescript)
        #expect(fileLang("x.mjs") == .typescript)
        #expect(fileLang("x.jsx") == .jsx)
        #expect(fileLang("x.vue") == .vue)
        #expect(fileLang("x.htm") == .html)
        #expect(fileLang("x.css") == .css)
        #expect(fileLang("x.ex") == nil)
        #expect(fileLang("x.zig") == nil)
        #expect(fileLang(".c") == nil)
        #expect(fileLang("Makefile") == nil)
    }

    @Test func gitRootWinsOverNestedMarkers() throws {
        let root = try tempProject()
        defer { try? FileManager.default.removeItem(atPath: root) }
        try FileManager.default.createDirectory(atPath: root + "/src/deep", withIntermediateDirectories: true)
        #expect(projectRoot(for: root + "/src/deep/a.c") == root)
        // A nested Makefile, CMakeLists.txt or package.json under a .git root does not make a sub-root.
        try write(root, "src/net/Makefile", "")
        try write(root, "src/net/CMakeLists.txt", "")
        try write(root, "packages/ui/package.json", "{}")
        #expect(projectRoot(for: root + "/src/net/socket.c") == root)
        #expect(projectRoot(for: root + "/packages/ui/src/a.ts") == root)
    }

    @Test func markerFolderIsTheRootWithoutGit() throws {
        let bare = (NSTemporaryDirectory() as NSString).resolvingSymlinksInPath + "/lbfim-nogit-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: bare + "/x", withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: bare) }
        #expect(projectRoot(for: bare + "/x/a.c") == nil)
        for marker in ["package.json", "Makefile", "CMakeLists.txt"] {
            try write(bare, "m/\(marker)", "")
            #expect(projectRoot(for: bare + "/m/x/a.c") == bare + "/m", "\(marker)")
            try FileManager.default.removeItem(atPath: bare + "/m/\(marker)")
        }
        // The nearest marker wins when no ancestor has .git.
        try write(bare, "Makefile", "")
        try write(bare, "m/package.json", "{}")
        #expect(projectRoot(for: bare + "/m/a.ts") == bare + "/m")
    }

    @Test func rootPrefixHasOneSlash() {
        #expect(normalizedRoot("/a/b/") == "/a/b")
        #expect(normalizedRoot("/a/b") == "/a/b")
        #expect(normalizedRoot("/") == "/")
        #expect(rootPrefix("/a/b/") == "/a/b/")
        #expect(rootPrefix("/a/b") == "/a/b/")
        #expect(rootPrefix("/") == "/")
    }
}

/// A new temp folder with a `.git` folder. The caller removes it.
func tempProject() throws -> String {
    let root = (NSTemporaryDirectory() as NSString).resolvingSymlinksInPath + "/lbfim-ctx-\(UUID().uuidString)"
    try FileManager.default.createDirectory(atPath: root + "/.git", withIntermediateDirectories: true)
    return root
}

/// Writes `text` to `root/rel` and makes the folders.
func write(_ root: String, _ rel: String, _ text: String) throws {
    let path = root + "/" + rel
    try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent,
                                            withIntermediateDirectories: true)
    try text.write(toFile: path, atomically: true, encoding: .utf8)
}
