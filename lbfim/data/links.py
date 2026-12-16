"""Find the files in a repo that a source file links to.

- C: `#include "x.h"`, matched on the file basename.
- TypeScript and JSX: relative `import ... from`, `export ... from`,
  `import "x"`, `import("x")` and `require("x")`. A path that starts with
  `.` or `/` is relative (`/` is the repo root). Other paths are packages.
- Vue: the TypeScript rules, only inside `<script>` blocks.
- HTML: `<link rel="stylesheet" href>` and `<script src>`, relative paths only.
- CSS: `@import "x.css"` and `@import url("x.css")`, relative paths only.

`defined_names` gives the identifiers that a file defines. The sample
generator puts more cursors just before these identifiers.
"""

import posixpath
import re

_C_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', re.M)
_JS_IMPORTS = [
    re.compile(r"""\b(?:import|export)\b[^'"`;]*?\bfrom\s*["']([^"'\n]+)["']"""),
    re.compile(r"""\bimport\s*["']([^"'\n]+)["']"""),
    re.compile(r"""\b(?:import|require)\s*\(\s*["']([^"'\n]+)["']\s*\)"""),
]
_JS_SUFFIXES = ("", ".ts", ".tsx", ".d.ts", ".js", ".jsx", ".vue",
                "/index.ts", "/index.tsx", "/index.js", "/index.jsx")
_VUE_SCRIPT = re.compile(r"<script\b[^>]*>(.*?)</script\s*>", re.S | re.I)
_HTML_LINK = re.compile(r"<link\b[^>]*>", re.I)
_HTML_REL_STYLESHEET = re.compile(r"""\brel\s*=\s*["']?stylesheet\b""", re.I)
_HTML_HREF = re.compile(r"""\bhref\s*=\s*["']([^"']+)["']""", re.I)
_HTML_SCRIPT_SRC = re.compile(r"""<script\b[^>]*\bsrc\s*=\s*["']([^"']+)["']""", re.I)
_CSS_IMPORT = re.compile(r"""@import\s+(?:url\(\s*["']?([^"')\s]+)["']?\s*\)|["']([^"']+)["'])""", re.I)
_EXTERNAL = re.compile(r"^(?:[a-zA-Z][\w+.-]*:|//|/)")  # scheme, protocol-relative or site root

_JS_DEFS = [
    re.compile(r"\b(?:function\*?|class|interface|type|enum|const|let|var)[ \t]+([A-Za-z_$][\w$]*)"),
    re.compile(r"^[ \t]+([A-Za-z_$][\w$]*)\??[ \t]*:", re.M),  # interface, props and object fields
    re.compile(r"^[ \t]+([A-Za-z_$][\w$]*)[ \t]*(?:=[^,\n]*)?,[ \t]*$", re.M),  # enum members
]
_CSS_SELECTOR_NAME = r"(-?[A-Za-z_][\w-]*)(?=[^;{}]*\{)"  # only in a selector, before {
_DEFINITIONS = {
    "c": [
        re.compile(r"^[ \t]*#[ \t]*define[ \t]+(\w+)", re.M),
        re.compile(r"\b(?:struct|union|enum)[ \t]+(\w+)\s*\{"),
        re.compile(r"\}[ \t]*(\w+)[ \t]*;"),
        re.compile(r"^typedef\b[^;{\n]*?(\w+)[ \t]*;", re.M),
        re.compile(r"^[A-Za-z_][\w \t*]*?\b(\w+)[ \t]*\([^;{]*\)\s*[;{]", re.M),
        re.compile(r"^[ \t]+([A-Z_][A-Z0-9_]*)[ \t]*(?:=[^,\n]*)?,?[ \t]*$", re.M),
    ],
    "typescript": _JS_DEFS,
    "jsx": _JS_DEFS,
    "vue": _JS_DEFS,
    "html": [re.compile(r"""\bid\s*=\s*["']([A-Za-z_][\w-]*)["']""", re.I)],
    "css": [
        re.compile(r"\." + _CSS_SELECTOR_NAME),
        re.compile(r"#" + _CSS_SELECTOR_NAME),
        re.compile(r"(--[A-Za-z_][\w-]*)\s*:"),
        re.compile(r"@keyframes\s+(-?[A-Za-z_][\w-]*)"),
    ],
}
_EXTENSIONS = {
    ".c": "c", ".h": "c",
    ".ts": "typescript", ".tsx": "typescript", ".js": "typescript", ".mjs": "typescript",
    ".jsx": "jsx", ".vue": "vue", ".html": "html", ".htm": "html", ".css": "css",
}
# Hyphens are part of a name in HTML and CSS (btn-primary, --main-color).
NAME_PATTERNS = {"html": r"(?<![\w-])-*[A-Za-z_][\w-]*", "css": r"(?<![\w-])-*[A-Za-z_][\w-]*"}
DEFAULT_NAME_PATTERN = r"\b\w+"
MIN_NAME_CHARS = 3  # shorter names (i, x, ok) match too many places


def file_lang(path: str) -> str | None:
    """The language key of a path, from its extension, or None."""
    return _EXTENSIONS.get(posixpath.splitext(path)[1].lower())


def _strip_query(spec: str) -> str:
    return spec.split("?", 1)[0].split("#", 1)[0]


def _relative(base: str, spec: str) -> str:
    """Path of spec relative to directory base. A leading / is the repo root."""
    if spec.startswith("/"):
        return posixpath.normpath(spec.lstrip("/"))
    return posixpath.normpath(posixpath.join(base, spec))


def _js_specs(text: str) -> list[str]:
    specs = []
    for pattern in _JS_IMPORTS:
        specs += [s for s in pattern.findall(text) if s.startswith((".", "/"))]
    return specs


def _js_paths(base: str, specs: list[str]) -> set[str]:
    paths = set()
    for spec in specs:
        path = _relative(base, _strip_query(spec))
        paths.update(path + suffix for suffix in _JS_SUFFIXES)
        if path.endswith(".js") or path.endswith(".jsx"):
            stem = path.rsplit(".", 1)[0]
            paths.update((stem + ".ts", stem + ".tsx"))  # ESM TypeScript writes ./x.js for x.ts
    return paths


def _html_specs(text: str) -> list[str]:
    specs = []
    for tag in _HTML_LINK.findall(text):
        if _HTML_REL_STYLESHEET.search(tag):
            specs += _HTML_HREF.findall(tag)
    return specs + _HTML_SCRIPT_SRC.findall(text)


def linked_files(lang: str, target: dict, repo_files: list[dict]) -> list[dict]:
    """Files of repo_files that target links to, in repo_files order. target is not included."""
    others = [f for f in repo_files if f["path"] != target["path"]]
    text = target["text"]
    base = posixpath.dirname(target["path"])
    if lang == "c":
        names = {posixpath.basename(inc) for inc in _C_INCLUDE.findall(text)}
        return [f for f in others if posixpath.basename(f["path"]) in names]
    if lang in ("typescript", "jsx"):
        paths = _js_paths(base, _js_specs(text))
    elif lang == "vue":
        paths = _js_paths(base, [s for block in _VUE_SCRIPT.findall(text) for s in _js_specs(block)])
    elif lang in ("html", "css"):
        specs = _html_specs(text) if lang == "html" else [a or b for a, b in _CSS_IMPORT.findall(text)]
        paths = {_relative(base, _strip_query(s)) for s in specs if not _EXTERNAL.match(s)}
    else:
        raise ValueError(f"Unknown language: {lang}")
    return [f for f in others if f["path"] in paths]


def defined_names(lang: str, text: str) -> set[str]:
    """Identifiers that text defines, found with simple regular expressions."""
    names = set()
    for pattern in _DEFINITIONS[lang]:
        names.update(pattern.findall(text))
    return {n for n in names if len(n.lstrip("-")) >= MIN_NAME_CHARS}
