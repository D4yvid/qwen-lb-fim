import Core
import Foundation

// Port of `lbfim/data/links.py`: the files that a source file links to. The patterns and flags
// are the same as in Python. Paths are repo-relative POSIX paths.

private func regex(_ pattern: String, _ options: NSRegularExpression.Options = []) -> NSRegularExpression {
    // The patterns are constants, so a bad pattern is a programming error.
    try! NSRegularExpression(pattern: pattern, options: options)
}

private let cInclude = regex(#"^[ \t]*#[ \t]*include[ \t]*"([^"]+)""#, .anchorsMatchLines)
private let jsImports = [
    regex(#"\b(?:import|export)\b[^'"`;]*?\bfrom\s*["']([^"'\n]+)["']"#),
    regex(#"\bimport\s*["']([^"'\n]+)["']"#),
    regex(#"\b(?:import|require)\s*\(\s*["']([^"'\n]+)["']\s*\)"#),
]
private let jsSuffixes = ["", ".ts", ".tsx", ".d.ts", ".js", ".jsx", ".vue",
                          "/index.ts", "/index.tsx", "/index.js", "/index.jsx"]
private let vueScript = regex(#"<script\b[^>]*>(.*?)</script\s*>"#, [.dotMatchesLineSeparators, .caseInsensitive])
private let htmlLink = regex(#"<link\b[^>]*>"#, .caseInsensitive)
private let htmlRelStylesheet = regex(#"\brel\s*=\s*["']?stylesheet\b"#, .caseInsensitive)
private let htmlHref = regex(#"\bhref\s*=\s*["']([^"']+)["']"#, .caseInsensitive)
private let htmlScriptSrc = regex(#"<script\b[^>]*\bsrc\s*=\s*["']([^"']+)["']"#, .caseInsensitive)
private let cssImport = regex(#"@import\s+(?:url\(\s*["']?([^"')\s]+)["']?\s*\)|["']([^"']+)["'])"#, .caseInsensitive)
/// A scheme, a protocol-relative URL or a site root.
private let external = regex(#"^(?:[a-zA-Z][\w+.-]*:|//|/)"#)

/// The groups of each match of `r` in `s`, as Python `re.findall` gives them. A group that did not
/// take part in the match is "".
func findAll(_ r: NSRegularExpression, _ s: String) -> [[String]] {
    let ns = s as NSString
    return r.matches(in: s, range: NSRange(location: 0, length: ns.length)).map { m in
        (1..<max(m.numberOfRanges, 2)).map { i in
            let range = m.range(at: i)
            return range.location == NSNotFound ? "" : ns.substring(with: range)
        }
    }
}

/// The first group of each match, as Python `re.findall` gives it for a pattern with one group.
private func findFirst(_ r: NSRegularExpression, _ s: String) -> [String] {
    findAll(r, s).map { $0[0] }
}

private func matches(_ r: NSRegularExpression, _ s: String) -> Bool {
    r.firstMatch(in: s, range: NSRange(location: 0, length: (s as NSString).length)) != nil
}

/// Python `posixpath.normpath`, for the paths of this file.
func normpath(_ path: String) -> String {
    if path.isEmpty { return "." }
    let absolute = path.hasPrefix("/")
    var parts: [Substring] = []
    for part in path.split(separator: "/") where part != "." {
        if part != ".." || (!absolute && parts.isEmpty) || parts.last == ".." {
            parts.append(part)
        } else if !parts.isEmpty {
            parts.removeLast()
        }
    }
    let out = (absolute ? "/" : "") + parts.joined(separator: "/")
    return out.isEmpty ? "." : out
}

/// Python `posixpath.dirname` for a relative path.
func dirname(_ path: String) -> String {
    guard let slash = path.lastIndex(of: "/") else { return "" }
    let head = path[..<slash]
    let trimmed = head.reversed().drop { $0 == "/" }
    return trimmed.isEmpty ? String(head) : String(trimmed.reversed())
}

/// Python `posixpath.basename`.
func basename(_ path: String) -> String {
    guard let slash = path.lastIndex(of: "/") else { return path }
    return String(path[path.index(after: slash)...])
}

private func stripQuery(_ spec: String) -> String {
    let s = spec.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false).first ?? ""
    return String(s.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false).first ?? "")
}

/// The path of `spec` relative to the folder `base`. A leading `/` is the repo root.
private func relative(_ base: String, _ spec: String) -> String {
    if spec.hasPrefix("/") { return normpath(String(spec.drop { $0 == "/" })) }
    let joined = base.isEmpty || base.hasSuffix("/") ? base + spec : base + "/" + spec
    return normpath(joined)
}

private func jsSpecs(_ text: String) -> [String] {
    jsImports.flatMap { findFirst($0, text).filter { $0.hasPrefix(".") || $0.hasPrefix("/") } }
}

private func jsPaths(_ base: String, _ specs: [String]) -> Set<String> {
    var paths = Set<String>()
    for spec in specs {
        let path = relative(base, stripQuery(spec))
        for suffix in jsSuffixes { paths.insert(path + suffix) }
        if path.hasSuffix(".js") || path.hasSuffix(".jsx") {
            // ESM TypeScript writes ./x.js for x.ts.
            let stem = String(path[..<path.lastIndex(of: ".")!])
            paths.insert(stem + ".ts")
            paths.insert(stem + ".tsx")
        }
    }
    return paths
}

private func htmlSpecs(_ text: String) -> [String] {
    var specs: [String] = []
    for tag in allMatches(htmlLink, text) where matches(htmlRelStylesheet, tag) {
        specs += findFirst(htmlHref, tag)
    }
    return specs + findFirst(htmlScriptSrc, text)
}

/// The whole text of each match (group 0).
private func allMatches(_ r: NSRegularExpression, _ s: String) -> [String] {
    let ns = s as NSString
    return r.matches(in: s, range: NSRange(location: 0, length: ns.length)).map { ns.substring(with: $0.range) }
}

/// The paths of `candidates` that `file` links to, in `candidates` order. `file` is not included.
/// All paths are relative to the repo root. Port of `linked_files` in `lbfim/data/links.py`.
public func linkedPaths(lang: Lang, file: String, text: String, candidates: [String]) -> [String] {
    let others = candidates.filter { $0 != file }
    let base = dirname(file)
    let paths: Set<String>
    switch lang {
    case .c:
        let names = Set(findFirst(cInclude, text).map(basename))
        return others.filter { names.contains(basename($0)) }
    case .typescript, .jsx:
        paths = jsPaths(base, jsSpecs(text))
    case .vue:
        paths = jsPaths(base, findFirst(vueScript, text).flatMap(jsSpecs))
    case .html, .css:
        let specs = lang == .html ? htmlSpecs(text) : findAll(cssImport, text).map { $0[0].isEmpty ? $0[1] : $0[0] }
        paths = Set(specs.filter { !matches(external, $0) }.map { relative(base, stripQuery($0)) })
    }
    return others.filter { paths.contains($0) }
}

/// The files other than `.git` that mark a project root.
private let rootMarkers = ["package.json", "Makefile", "CMakeLists.txt"]

/// The project root of an absolute file path.
///
/// The root is the nearest ancestor folder that holds `.git`. A nested `Makefile`,
/// `CMakeLists.txt` or `package.json` under it does not make a sub-root, because the training
/// file names are relative to the repo root. When no ancestor holds `.git`, the root is the
/// nearest ancestor folder that holds one of the other markers. Nil when no ancestor holds one.
public func projectRoot(for file: String) -> String? {
    nearestAncestor(of: file, holding: [".git"]) ?? nearestAncestor(of: file, holding: rootMarkers)
}

private func nearestAncestor(of file: String, holding markers: [String]) -> String? {
    var dir = (file as NSString).deletingLastPathComponent
    while !dir.isEmpty {
        for marker in markers
        where FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent(marker)) {
            return dir
        }
        if dir == "/" { break }
        dir = (dir as NSString).deletingLastPathComponent
    }
    return nil
}
