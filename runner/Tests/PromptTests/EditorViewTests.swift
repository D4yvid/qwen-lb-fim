import Core
import Foundation
import Prompt
import TestSupport
import Testing

/// True when the two strings have the same Unicode scalars. Swift `==` compares canonical
/// equivalence, so it can call two different code point lists equal.
private func same(_ a: String, _ b: String) -> Bool {
    a.unicodeScalars.elementsEqual(b.unicodeScalars)
}

/// The text after the last new line. It splits on scalars, because Swift reads "\r\n" as one character.
private func lastLine(_ s: String) -> String {
    String(String.UnicodeScalarView(s.unicodeScalars.split(separator: "\n", omittingEmptySubsequences: false).last!))
}

/// The text before the first new line.
private func firstLine(_ s: String) -> String {
    String(String.UnicodeScalarView(s.unicodeScalars.split(separator: "\n", omittingEmptySubsequences: false).first!))
}

private func pieces(_ c: JSONValue) -> [Data] {
    c["pieces_b64"]!.array!.map { Data(base64Encoded: $0.string!)! }
}

@Suite struct EditorViewTests {
    @Test func indentStopMatchesPython() throws {
        let cases = try Fixtures.jsonLines("editor.jsonl")
        #expect(cases.count >= 600)
        for (i, c) in cases.enumerated() {
            let nIndent = c["n_indent"]!.int!
            let want = c["indent_text"]!.string!
            let ps = pieces(c)
            let got = serverIndentStop(pieces: ps, nIndent: nIndent)
            #expect(same(got, want), "case \(i) (\(c["source"]!.string!)): got \(got.debugDescription)")

            var stopper = IndentStopper(nIndent: nIndent)
            for p in ps where stopper.feed(p) { break }
            let incremental = String(decoding: stopper.bytes, as: UTF8.self)
            #expect(same(incremental, want), "case \(i) (\(c["source"]!.string!)): incremental \(incremental.debugDescription)")
        }
    }

    @Test func indentStopperStopsOnceAndKeepsTheCut() {
        var stopper = IndentStopper(nIndent: 2)
        let results = ["a\n", "  b\n", "c", "d", "more"].map { stopper.feed(Data($0.utf8)) }
        #expect(results == [false, false, false, true, true])
        #expect(stopper.bytes == Data("a\n  b\n".utf8))
    }

    @Test func vimIndentCountsSpacesAndTabs() {
        #expect(vimIndent("") == 0)
        #expect(vimIndent(" \t ") == 0)
        #expect(vimIndent("\t  x = 1;") == 3)
        #expect(vimIndent("é  ") == 0)
    }

    @Test func editorViewMatchesPython() throws {
        for (i, c) in try Fixtures.jsonLines("editor.jsonl").enumerated() {
            let want = c["view"]!.string!
            let got = editorView(pieces: pieces(c), prefix: c["prefix"]!.string!, suffix: c["suffix"]!.string!)
            #expect(same(got, want), "case \(i) (\(c["source"]!.string!)): got \(got.debugDescription), want \(want.debugDescription)")
        }
    }

    @Test func insertionOnBlankLine() {
        let prefix = "int f(void) {\n    ", suffix = "\n}\n"
        #expect(insertionAtCursor(view: "    return 1;", prefix: prefix, suffix: suffix) == "return 1;")
        #expect(insertionAtCursor(view: "  return 1;", prefix: prefix, suffix: suffix) == nil)
        #expect(insertionAtCursor(view: "", prefix: prefix, suffix: suffix) == nil)
        // Blank text after the cursor must also end the view.
        #expect(insertionAtCursor(view: "  x;\t", prefix: "  ", suffix: "\t\nb\n") == "x;")
        #expect(insertionAtCursor(view: "  x;", prefix: "  ", suffix: "\t\nb\n") == nil)
        // The two blank parts must not overlap.
        #expect(insertionAtCursor(view: " ", prefix: " ", suffix: " \n") == nil)
    }

    @Test func insertionOnTextLine() {
        #expect(insertionAtCursor(view: " = 2;", prefix: "int y", suffix: ";\n") == " = 2;")
        #expect(insertionAtCursor(view: "", prefix: "int y", suffix: ";\n") == nil)
    }

    @Test func insertionOfEveryViewFitsTheLine() throws {
        // Each accepted view of the fixtures gives an insertion. On a blank line, the line text
        // around the cursor plus the insertion gives the view again.
        for (i, c) in try Fixtures.jsonLines("editor.jsonl").enumerated() {
            let view = c["view"]!.string!
            let prefix = c["prefix"]!.string!, suffix = c["suffix"]!.string!
            guard !view.isEmpty else { continue }
            let before = lastLine(prefix), after = firstLine(suffix)
            let blank = (before + after).allSatisfy { $0 == " " || $0 == "\t" }
            let ins = insertionAtCursor(view: view, prefix: prefix, suffix: suffix)
            if !blank {
                #expect(ins.map { same($0, view) } == true, "case \(i)")
            } else if let ins {
                #expect(same(before + ins + after, view), "case \(i)")
            }
        }
    }
}
