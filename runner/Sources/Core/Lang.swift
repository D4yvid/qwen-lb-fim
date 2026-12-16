/// A model language. The raw values are the language keys of `lbfim/data/links.py`.
public enum Lang: String, Sendable, CaseIterable {
    case c, typescript, jsx, vue, html, css
}

/// The language of each file extension (`_EXTENSIONS` in `lbfim/data/links.py`).
private let extensions: [String: Lang] = [
    ".c": .c, ".h": .c,
    ".ts": .typescript, ".tsx": .typescript, ".js": .typescript, ".mjs": .typescript,
    ".jsx": .jsx, ".vue": .vue, ".html": .html, ".htm": .html, ".css": .css,
]

/// The language of a path, from its extension, or nil. Port of `file_lang` in `lbfim/data/links.py`.
public func fileLang(_ path: String) -> Lang? {
    extensions[pathExtension(path).lowercased()]
}

/// The extension of the last path part, with its dot, as Python `posixpath.splitext` gives it.
/// Leading dots of the name are not an extension, so `.c` has no extension.
public func pathExtension(_ path: String) -> String {
    let name = path.split(separator: "/", omittingEmptySubsequences: false).last ?? ""
    let body = name.drop { $0 == "." }
    guard let dot = body.lastIndex(of: ".") else { return "" }
    return String(body[dot...])
}
