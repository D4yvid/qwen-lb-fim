from lbfim.data.links import defined_names, file_lang, linked_files


def f(path, text):
    return {"path": path, "text": text}


def test_c_include_matches_on_basename():
    header = f("include/perm.h", "enum { PERM_READ = 1 };\n")
    user = f("src/access.c", '#include <stdio.h>\n#include "../include/perm.h"\nint x;\n')
    other = f("src/util.c", "#include <stdlib.h>\nint y;\n")
    files = [header, user, other]
    assert linked_files("c", user, files) == [header]
    assert linked_files("c", other, files) == []


def test_ts_import_forms_resolve_relative_paths():
    types = f("src/types.ts", "export type Kind = 'a' | 'b';\n")
    button = f("src/ui/Button.tsx", "export function Button() {}\n")
    decl = f("src/env.d.ts", "declare const X: number;\n")
    util = f("src/util/index.ts", "export const add = 1;\n")
    lazy = f("src/lazy.ts", "export default 1;\n")
    req = f("src/req.js", "module.exports = 1;\n")
    reexp = f("src/reexp.ts", "export const r = 1;\n")
    app = f("src/app.ts", (
        'import { Kind } from "./types";\n'
        "import {\n  Button,\n} from './ui/Button';\n"
        'import "./env";\n'
        'import { add } from "./util";\n'
        'const m = import("./lazy");\n'
        'const r = require("./req");\n'
        'export * from "./reexp";\n'
        'import React from "react";\n'
        'import { x } from "@scope/pkg";\n'))
    files = [types, button, decl, util, lazy, req, reexp, app]
    assert linked_files("typescript", app, files) == [types, button, decl, util, lazy, req, reexp]


def test_ts_import_resolves_parent_dir_exact_path_and_js_suffix():
    model = f("src/model.ts", "export interface User { id: number }\n")
    style = f("src/ui/style.css", ".btn { color: red; }\n")
    page = f("src/ui/page.tsx", 'import { User } from "../model.js";\nimport "./style.css";\n')
    files = [model, style, page]
    assert linked_files("typescript", page, files) == [model, style]


def test_ts_import_from_root_slash_and_no_match():
    cfg = f("config.ts", "export const port = 1;\n")
    main = f("src/main.ts", 'import { port } from "/config";\nimport { y } from "./missing";\n')
    assert linked_files("typescript", main, [cfg, main]) == [cfg]


def test_jsx_import_resolves_jsx_and_index():
    card = f("src/Card.jsx", "export default function Card({ title }) {}\n")
    hooks = f("src/hooks/index.jsx", "export function useX() {}\n")
    app = f("src/App.jsx", 'import Card from "./Card";\nimport { useX } from "./hooks";\n')
    assert linked_files("jsx", app, [card, hooks, app]) == [card, hooks]


def test_vue_imports_only_inside_script_blocks():
    child = f("src/components/Child.vue", "<template><div/></template>\n")
    store = f("src/store.ts", "export const store = {};\n")
    note = f("src/note.ts", "export const n = 1;\n")
    parent = f("src/components/Parent.vue", (
        '<template>\n  <p>import x from "../note"</p>\n</template>\n'
        '<script setup lang="ts">\nimport Child from "./Child.vue";\n'
        'import { store } from "../store";\nimport { ref } from "vue";\n</script>\n'))
    assert linked_files("vue", parent, [child, store, note, parent]) == [child, store]


def test_html_stylesheet_and_script_relative_only():
    css = f("site/css/main.css", ".x { color: red; }\n")
    js = f("site/app.js", "console.log(1);\n")
    icon = f("site/icon.css", "")
    page = f("site/index.html", (
        '<link href="css/main.css" rel="stylesheet">\n'
        '<link rel="icon" href="icon.css">\n'
        '<link rel="stylesheet" href="https://cdn.example.com/x.css">\n'
        '<script src="./app.js?v=2"></script>\n'
        '<script src="//cdn.example.com/y.js"></script>\n'))
    assert linked_files("html", page, [css, js, icon, page]) == [css, js]


def test_css_import_forms():
    base = f("styles/base.css", "body { margin: 0; }\n")
    theme = f("styles/theme/dark.css", ".dark { color: #fff; }\n")
    main = f("styles/main.css", (
        '@import "base.css";\n@import url("./theme/dark.css");\n'
        '@import url(https://fonts.example.com/f.css);\n'))
    assert linked_files("css", main, [base, theme, main]) == [base, theme]


def test_file_lang_uses_extension():
    assert file_lang("a/b.h") == "c"
    assert file_lang("a/b.tsx") == "typescript"
    assert file_lang("a/b.jsx") == "jsx"
    assert file_lang("a/b.vue") == "vue"
    assert file_lang("a/b.htm") == "html"
    assert file_lang("a/b.css") == "css"
    assert file_lang("a/b.txt") is None


def test_defined_names_ts():
    text = ("export enum Color {\n  Red,\n  Green = 2,\n}\n"
            "export interface Props {\n  title: string;\n  onClose?: () => void;\n}\n"
            "export function makeUser(id: number) {}\nexport const MAX_SIZE = 3;\n"
            "export type Shape = Circle | Square;\nclass Store {}\n")
    names = defined_names("typescript", text)
    assert {"Color", "Red", "Green", "Props", "title", "onClose", "makeUser", "MAX_SIZE",
            "Shape", "Store"} <= names


def test_defined_names_css_selectors_and_variables():
    text = (":root {\n  --main-color: #fff;\n}\n.btn-primary, #header .nav-item {\n"
            "  background: url(img/bg.png);\n  color: var(--main-color);\n}\n"
            "@keyframes fade-in { from { opacity: 0; } }\n")
    names = defined_names("css", text)
    assert {"btn-primary", "header", "nav-item", "--main-color", "fade-in"} <= names
    assert "fff" not in names and "png" not in names
