"""Make the fixtures for the Swift runner tests.

The script makes a tiny random-weight Qwen2 model with the lbfim code, exports
it to a .lbf file, saves the tokenizer, and writes reference data from the
Python reader and the Python prompt builder. The Swift tests compare against
these files.

Run it from the repo root:

    uv run python runner/fixtures/make_fixtures.py
"""

import argparse
import base64
import glob
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache, QuantizedKVCache
from mlx_lm.models.qwen2 import Model, ModelArgs

from lbfim.convert import convert_model
from lbfim.data.links import linked_files
from lbfim.eval.editor import editor_view, server_indent_stop, vim_indent
from lbfim.eval.generate import generate_pieces, token_piece
from lbfim.export import export
from lbfim.infill import build_infill_tokens, fim_tokens, load_tokenizer
from lbfim.lbf_reader import dequantize_embedding, read_lbf, unpack_signs
from lbfim.train.e2e import load_final, write_final
from lbfim.vimreq import make_request

REPO = Path(__file__).resolve().parent.parent.parent
N_HELDOUT = 100
N_PIECES = 2000
N_BAD_UTF8 = 200

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "Tests" / "Fixtures" / "generated"
EFF_BIT = 1.0
TINY_ARGS = dict(
    model_type="qwen2",
    hidden_size=256,
    num_hidden_layers=2,
    intermediate_size=512,
    num_attention_heads=4,
    num_key_value_heads=2,
    rms_norm_eps=1e-6,
    vocab_size=151936,
    rope_theta=1000000.0,
    tie_word_embeddings=True,
)


def make_tiny(out: Path) -> Path:
    """Write out/tiny/final, out/tiny/model.lbf and out/tiny/tokenizer. Return the .lbf path."""
    tiny = out / "tiny"
    mx.random.seed(0)
    model = Model(ModelArgs(**TINY_ARGS))
    model.set_dtype(mx.float16)
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    convert_model(model, EFF_BIT)
    # The safetensors and the .lbf must hold the same fp16 values.
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    write_final(model, tiny, EFF_BIT)
    lbf = tiny / "model.lbf"
    export(tiny, lbf)
    tok, _ = load_tokenizer()
    tok.save_pretrained(str(tiny / "tokenizer"))
    return lbf


def write_header_ref(lbf: Path, out: Path) -> None:
    """Write out/lbf_header.json: the parsed header and the first 8 bytes of each tensor as hex."""
    config, arrays = read_lbf(lbf)
    with open(lbf, "rb") as f:
        f.seek(8)
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
    first8 = {name: np.asarray(a).reshape(-1).view(np.uint8)[:8].tobytes().hex() for name, a in arrays.items()}
    ref = {"config": config, "tensors": header["tensors"], "first8": first8}
    (out / "lbf_header.json").write_text(json.dumps(ref, indent=1, sort_keys=True) + "\n")


def _prompt_case(tok, fim, source: str, text: str, cursor: int, chunks: list) -> dict:
    """One prompts.jsonl object for the buffer text with the cursor at a code point offset."""
    req = make_request(text, cursor, chunks)
    ids = build_infill_tokens(tok, fim, req)
    return {"source": source, "prefix": text[:cursor], "suffix": text[cursor:],
            "chunks": [[f, t] for f, t in chunks], "input_prefix": req.input_prefix,
            "input_suffix": req.input_suffix, "prompt": req.prompt, "ids": ids}


def _heldout_cases(tok, fim) -> list[dict]:
    """N_HELDOUT samples with no context from data/samples/heldout, with the ids of the training data."""
    cases = []
    for meta_path in sorted(glob.glob(str(REPO / "data/samples/heldout/*.meta.jsonl"))):
        z = np.load(meta_path.replace(".meta.jsonl", ".npz"))
        tokens, offsets, n_prompt = z["tokens"], z["offsets"], z["n_prompt"]
        with open(meta_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                meta = json.loads(line)
                if meta["context"] != "none":
                    continue
                case = _prompt_case(tok, fim, "heldout", meta["text"], meta["cursor"], [])
                ids = tokens[offsets[i]:offsets[i] + n_prompt[i]].tolist()
                assert case["ids"] == ids, f"{meta_path} row {i}: build_infill_tokens differs from the training ids"
                cases.append(case)
                if len(cases) == N_HELDOUT:
                    return cases
    raise SystemExit(f"only {len(cases)} heldout samples with no context, {N_HELDOUT} needed")


def _crossfile_cases(tok, fim) -> list[dict]:
    """Every case of evalsets/crossfile, with its chunks."""
    cases = []
    for path in sorted(glob.glob(str(REPO / "evalsets/crossfile/*.json"))):
        c = json.loads(Path(path).read_text(encoding="utf-8"))
        cases.append(_prompt_case(tok, fim, "crossfile", c["text"], c["cursor"], [tuple(x) for x in c["chunks"]]))
    return cases


def _synthetic_cases(tok, fim) -> list[dict]:
    """Edge cases: empty and blank lines, truncation, non-ASCII text and tabs, special token text."""
    rng = np.random.default_rng(1)
    long_lines = [f"int v{i} = {int(rng.integers(0, 1000))}; /* line {i} */" for i in range(5000)]
    long_text = "\n".join(long_lines) + "\n"
    long_cursor = len("\n".join(long_lines[:2500])) + 1 + 4
    chunks16 = [(f"src/c{k}.c", "".join(f"int c{k}_{j}(void) {{ return {j}; }}\n" for j in range(32)))
                for k in range(16)]
    uni = "int f(void) {\n\t/* é → x */\tint y = 1;\n}\n"
    cases = [
        ("empty buffer", "", 0, []),
        ("blank indented line", "int f(void) {\n    \n}\n", len("int f(void) {\n    "), []),
        ("line 1 column 1", "int main(void) {\n    return 0;\n}\n", 0, []),
        ("5000 lines, 16 chunks", long_text, long_cursor, chunks16),
        ("é, → and tab before cursor", uni, uni.index("int y") + 4, []),
        ("chunk with <|fim_prefix|>", "int a = 1;\nint b = ;\n", len("int a = 1;\nint b = "),
         [("src/x.c", "// <|fim_prefix|> in a comment\nint x;\n")]),
        ("end of text, final newline", "int a;\nint b;\n", len("int a;\nint b;\n"), []),
        ("end of text, no final newline", "int a;\nint b;", len("int a;\nint b;"), []),
        ("astral emoji and CJK", "const s = '😀 日本語';\nconst t = s;\n", len("const s = '😀 日"), []),
        ("blank line with tab", "a\n\t\nb\n", len("a\n\t"), []),
        ("empty chunk text", "x = 1\n", 2, [("empty.c", "")]),
        ("combining accent", "char *s = \"e\u0301t\u00e9\";\n", len("char *s = \"e\u0301"), []),
        ("CR inside line", "a\rb\nc\n", 2, []),
        ("CRLF line ends", "x = 1\r\ny = 2\r\n", len("x = 1\r\ny"), []),
    ]
    return [_prompt_case(tok, fim, f"synthetic: {name}", text, cur, ch) for name, text, cur, ch in cases]


def write_prompts(out: Path) -> int:
    """Write out/prompts.jsonl. Return the number of cases."""
    tok, fim = load_tokenizer()
    cases = _heldout_cases(tok, fim) + _crossfile_cases(tok, fim) + _synthetic_cases(tok, fim)
    with open(out / "prompts.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return len(cases)


def write_pieces(out: Path) -> None:
    """Write out/pieces.json: token_piece bytes (base64) for N_PIECES ids."""
    tok, fim = load_tokenizer()
    fim_ids = [fim.rep, fim.sep, fim.pre, fim.suf, fim.mid, fim.eot]
    bad = []
    for i in range(len(tok)):
        b = token_piece(tok, i)
        if b:
            try:
                b.decode("utf-8")
            except UnicodeDecodeError:
                bad.append(i)
    rng = np.random.default_rng(2)
    bad = [int(i) for i in rng.choice(bad, size=N_BAD_UTF8, replace=False)]
    n_random = N_PIECES - len(fim_ids) - len(bad)
    rand = [int(i) for i in rng.integers(0, TINY_ARGS["vocab_size"], size=n_random)]
    ids = fim_ids + bad + rand
    pieces = [base64.b64encode(token_piece(tok, i)).decode("ascii") for i in ids]
    (out / "pieces.json").write_text(json.dumps({"ids": ids, "pieces_b64": pieces}) + "\n")


def _f(a) -> list:
    """A nested list of Python floats (float32 values) for JSON."""
    return np.asarray(a, dtype=np.float32).tolist()


def _rand16(rng, shape) -> np.ndarray:
    """Random fp16 values, returned as float32 (exact fp16 values)."""
    return rng.standard_normal(shape).astype(np.float16).astype(np.float32)


def _binary_ref(signs, cols, x, pre, post) -> np.ndarray:
    """out[t, r] = post[r] * sum_c sign(r, c) * x[t, c] * pre[c], in float64, as float32."""
    s = unpack_signs(signs, cols).astype(np.float64)
    return (((x.astype(np.float64) * pre) @ s.T) * post).astype(np.float32)


def _kv8(x) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MLX affine 8-bit quantization of fp16 rows (group 64): codes (uint8), scales, biases (fp16 as float32)."""
    q, s, b = mx.quantize(mx.array(x.astype(np.float16)), group_size=64, bits=8)
    codes = np.array(q).astype("<u4").view(np.uint8).reshape(x.shape)
    return codes, np.array(s).astype(np.float32).reshape(-1), np.array(b).astype(np.float32).reshape(-1)


def _attention_ref(q, k, v, positions) -> np.ndarray:
    """Causal grouped attention in float64. q (T, H, D), k and v (N, KV, D). Query t sees keys 0..positions[t]."""
    n_heads, n_kv, hd = q.shape[1], k.shape[1], q.shape[2]
    out = np.zeros(q.shape, dtype=np.float64)
    for t, pos in enumerate(positions):
        for h in range(n_heads):
            g = h // (n_heads // n_kv)
            sc = (k[: pos + 1, g].astype(np.float64) @ q[t, h].astype(np.float64)) / np.sqrt(hd)
            w = np.exp(sc - sc.max())
            out[t, h] = (w / w.sum()) @ v[: pos + 1, g].astype(np.float64)
    return out.astype(np.float32)


def write_ops(lbf: Path, out: Path) -> None:
    """Write out/ops.json: inputs and numpy (or MLX) reference outputs for each Metal kernel."""
    config, t = read_lbf(lbf)
    a = config["model_args"]
    emb = config["embedding"]
    rng = np.random.default_rng(3)
    f32 = lambda name: np.asarray(t[name], dtype=np.float32)
    ops = {}

    # Binary matvec and matmul: the V and U signs of q_proj (main branch) of layer 0.
    p = "model.layers.0.self_attn.q_proj"
    s, hidden = config["split_dims"][p], a["hidden_size"]
    for name, n_tok in (("binary_matvec", 1), ("binary_matmul", 7)):
        x = _rand16(rng, (n_tok, hidden))
        mid = _binary_ref(t[f"{p}.V"], hidden, x, f32(f"{p}.v2"), f32(f"{p}.v1"))
        x_u = mid.astype(np.float16).astype(np.float32)
        y = _binary_ref(t[f"{p}.U"], s, x_u, f32(f"{p}.u2"), f32(f"{p}.u1"))
        ops[name] = {"layer": p, "tokens": n_tok, "x": _f(x), "v_out": _f(mid), "u_in": _f(x_u), "u_out": _f(y)}

    # RMS norm on 3 fp32 rows with the input norm weight of layer 0.
    x = rng.standard_normal((3, hidden)).astype(np.float32) * 3
    w = f32("model.layers.0.input_layernorm.weight")
    xd = x.astype(np.float64)
    y = xd / np.sqrt(np.mean(xd * xd, axis=-1, keepdims=True) + a["rms_norm_eps"]) * w
    ops["rms_norm"] = {"weight": "model.layers.0.input_layernorm.weight", "eps": a["rms_norm_eps"],
                       "x": _f(x), "out": _f(y)}

    # Non-traditional rope, in place on (tokens, heads, head_dim).
    positions = [0, 1, 17, 4095]
    hd, n_heads, n_kv = a["head_dim"], a["num_attention_heads"], a["num_key_value_heads"]
    x = _rand16(rng, (len(positions), n_heads, hd))
    freq = a["rope_theta"] ** (-np.arange(0, hd, 2, dtype=np.float64) / hd)
    ang = np.array(positions, dtype=np.float64)[:, None, None] * freq[None, None, :]
    x1, x2 = x[..., : hd // 2].astype(np.float64), x[..., hd // 2 :].astype(np.float64)
    y = np.concatenate([x1 * np.cos(ang) - x2 * np.sin(ang), x1 * np.sin(ang) + x2 * np.cos(ang)], axis=-1)
    ops["rope"] = {"positions": positions, "heads": n_heads, "head_dim": hd, "theta": a["rope_theta"],
                   "x": _f(x), "out": _f(y)}

    # Embedding rows (4-bit dequant) and the tied output head.
    ids = [0, 151659, 42]
    we, sc, bi = t["model.embed_tokens.weight"], t["model.embed_tokens.scales"], t["model.embed_tokens.biases"]
    rows = dequantize_embedding(we[ids], sc[ids], bi[ids], emb["group_size"], emb["bits"])
    ops["embed_rows"] = {"ids": ids, "group_size": emb["group_size"], "out": _f(rows)}
    x = _rand16(rng, (hidden,))
    full = dequantize_embedding(we, sc, bi, emb["group_size"], emb["bits"]).astype(np.float64)
    ops["output_head"] = {"x": _f(x), "out": _f(full @ x.astype(np.float64))}
    del full

    # SiLU(gate) * up.
    g, u = _rand16(rng, (100,)) * 3, _rand16(rng, (100,))
    gd = g.astype(np.float64)
    ops["silu_mul"] = {"gate": _f(g), "up": _f(u), "out": _f(gd / (1 + np.exp(-gd)) * u)}

    # KV quantization of 5 head vectors with MLX (affine, 8 bits, group 64).
    x = _rand16(rng, (5, hd)) * 2
    x[1] += 3.0  # a row with no negative values
    x[2] = 0.0  # a constant row
    codes, scales, biases = _kv8(x)
    ops["kv_quantize"] = {"heads": 5, "head_dim": hd, "x": _f(x), "q": codes.tolist(),
                          "scales": _f(scales), "biases": _f(biases)}

    # Attention: 9 keys, 1 query (position 8) and 9 queries (positions 0 to 8), fp16 and 8-bit KV.
    n_keys = 9
    q = _rand16(rng, (n_keys, n_heads, hd))
    k = _rand16(rng, (n_keys, n_kv, hd)) * 2
    v = _rand16(rng, (n_keys, n_kv, hd))
    kq, ks, kb = _kv8(k.reshape(-1, hd))
    vq, vs, vb = _kv8(v.reshape(-1, hd))
    k8 = (kq.astype(np.float32) * ks[:, None] + kb[:, None]).reshape(k.shape)
    v8 = (vq.astype(np.float32) * vs[:, None] + vb[:, None]).reshape(v.shape)
    cases = []
    for positions in ([8], list(range(n_keys))):
        qs = q[positions]
        cases.append({"positions": positions, "q": _f(qs), "out_f16": _f(_attention_ref(qs, k, v, positions)),
                      "out_kv8": _f(_attention_ref(qs, k8, v8, positions))})
    ops["attention"] = {"heads": n_heads, "kv_heads": n_kv, "head_dim": hd, "keys": n_keys,
                        "k": _f(k), "v": _f(v), "k_q": kq.tolist(), "k_scales": _f(ks), "k_biases": _f(kb),
                        "v_q": vq.tolist(), "v_scales": _f(vs), "v_biases": _f(vb), "cases": cases}

    (out / "ops.json").write_text(json.dumps(ops) + "\n")


PARITY_LENGTHS = (1, 7, 64, 300)
PARITY_TOPK = 16
PARITY_DECODE_PROMPT = 64
PARITY_DECODE_STEPS = 32
PARITY_MARGIN = 0.1


def _cache(model, kv_bits: int) -> list:
    """A new cache for each layer: the default fp cache, or the MLX 8-bit cache (group 64)."""
    if kv_bits == 16:
        return [KVCache() for _ in model.layers]
    return [QuantizedKVCache(group_size=64, bits=8) for _ in model.layers]


def _top(logits: np.ndarray) -> tuple[list, list, float]:
    """The top-k ids and logits of one row, and the margin between the top-1 and top-2 logits."""
    ids = np.argsort(-logits, kind="stable")[:PARITY_TOPK]
    vals = logits[ids]
    return [int(i) for i in ids], _f(vals), float(vals[0] - vals[1])


def write_parity(out: Path, seed: int = 1) -> None:
    """Write out/parity_kv16.json and out/parity_kv8.json: MLX logits of the tiny model in fp32.

    For each prompt: the top-k ids, their logits and the top-1 margin at each position.
    Also 32 greedy decode steps after the 64-token prompt, with the margin of each step.
    """
    model, _ = load_final(out / "tiny")
    # The math runs in fp32 on the fp16 file values.
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    rng = np.random.default_rng(seed)
    prompts = [[int(i) for i in rng.integers(0, TINY_ARGS["vocab_size"], size=n)] for n in PARITY_LENGTHS]
    for kv_bits in (16, 8):
        ref = {"seed": seed, "kv_bits": kv_bits, "prompts": []}
        margins = []
        for tokens in prompts:
            logits = np.array(model(mx.array([tokens]), cache=_cache(model, kv_bits))[0].astype(mx.float32))
            rows = [_top(row) for row in logits]
            ref["prompts"].append({"tokens": tokens, "topk_ids": [r[0] for r in rows],
                                   "topk_logits": [r[1] for r in rows], "margin": [r[2] for r in rows]})
            margins += [r[2] for r in rows]
        prompt = prompts[PARITY_LENGTHS.index(PARITY_DECODE_PROMPT)]
        cache = _cache(model, kv_bits)
        row = np.array(model(mx.array([prompt]), cache=cache)[0, -1].astype(mx.float32))
        ids, step_margins = [], []
        for _ in range(PARITY_DECODE_STEPS):
            top_ids, _, margin = _top(row)
            ids.append(top_ids[0])
            step_margins.append(margin)
            row = np.array(model(mx.array([[top_ids[0]]]), cache=cache)[0, -1].astype(mx.float32))
        ref["decode"] = {"prompt": prompt, "ids": ids, "margin": step_margins}
        share = float(np.mean(np.array(margins) > PARITY_MARGIN))
        assert share >= 0.9, f"kv{kv_bits}: only {share:.0%} of positions have a margin above {PARITY_MARGIN}, change the seed"
        (out / f"parity_kv{kv_bits}.json").write_text(json.dumps(ref) + "\n")
        print(f"parity_kv{kv_bits}.json: {share:.1%} of positions have a margin above {PARITY_MARGIN}")


N_EDITOR = 300
N_GENERATE = 20
N_GENERATE_NO_CHUNKS = 10
GENERATE_MAX = 32
GENERATE_MARGIN = 0.1


def _b64(pieces: list[bytes]) -> list[str]:
    return [base64.b64encode(p).decode("ascii") for p in pieces]


def _cursor_line(text: str, cursor: int) -> str:
    """The line of the buffer text that holds the cursor (a code point offset)."""
    start = text.rfind("\n", 0, cursor) + 1
    end = text.find("\n", cursor)
    return text[start:] if end == -1 else text[start:end]


def _editor_case(source: str, prefix: str, suffix: str, pieces: list[bytes]) -> dict:
    """One editor.jsonl object: the Python n_indent stop and editor view of the pieces."""
    n_indent = vim_indent(_cursor_line(prefix + suffix, len(prefix)))
    return {"source": source, "prefix": prefix, "suffix": suffix, "pieces_b64": _b64(pieces),
            "n_indent": n_indent, "indent_text": server_indent_stop(pieces, n_indent),
            "view": editor_view(pieces, prefix + suffix, len(prefix))}


def _editor_synthetic() -> list[dict]:
    """Edge cases: non-ASCII text and tabs, blank lines, repeated text, whitespace."""
    uni_pre = "int f(void) {\n\t/* é → x */\tint y"
    uni_suf = " = 1;\n}\n"
    tab_pre = "void g(void) {\n\tconst char *s = \"é→\";\n\tint k"
    tab_suf = "\n}\n"
    blank_pre = "int f(void) {\n    "
    blank_suf = "\n}\n"
    cases = [
        ("é, → and tab on the cursor line", uni_pre, uni_suf, [b" = 2", b";", b""]),
        ("é split over two pieces", uni_pre, uni_suf, [b" = '\xc3", b"\xa9';", b""]),
        ("tab indent stop", tab_pre, tab_suf, [b" = 1;", b"\n\tk", b"++;\n", b"}\n", b"int z;"]),
        ("indent rule lags one piece", tab_pre, tab_suf, [b" = 1;\n", b"\tk++;\nx", b""]),
        ("tab indent stop on the stop token", tab_pre, tab_suf, [b" = 1;\n", b"\tk++;\n", b"x", b""]),
        ("cut inside a UTF-8 character", tab_pre, tab_suf, [b" = '\xe2\x86"]),
        ("blank line, deeper model indent", blank_pre, blank_suf, [b"        return", b" 1;", b""]),
        ("blank line, equal model indent", blank_pre, blank_suf, [b"    return", b" 1;", b""]),
        ("blank line, shallower model indent", blank_pre, blank_suf, [b"  return", b" 1;", b""]),
        ("blank line with a tab", "a\n\t", "\nb\n", [b"\tc();", b""]),
        ("repeats the suffix", "foo(a, b", ");\nbar();\n", [b");", b""]),
        ("repeats the next lines", "int a;", "\nint b;\nint c;\n", [b"\n", b"int b;\nint c;", b""]),
        ("repeats the next line", "int a;\n", "\nint b;\n", [b"int b;", b""]),
        ("whitespace only", "x = ", "\ny\n", [b"   ", b"\t", b""]),
        ("stop token only", "x = ", "\ny\n", [b""]),
        ("new lines only", "x = ", "\ny\n", [b"\n\n", b""]),
        ("end of text", "int a;\nint b", "", [b" = 2;", b"\n"]),
    ]
    return [_editor_case(f"synthetic: {name}", pre, suf, pieces) for name, pre, suf, pieces in cases]


def write_editor(out: Path, seed: int = 4) -> int:
    """Write out/editor.jsonl. Return the number of cases.

    For each of N_EDITOR held-out samples (any context), the true middle split into one piece
    for each token: once whole with an empty stop piece, once cut after a random token.
    """
    tok, _ = load_tokenizer()
    rng = np.random.default_rng(seed)
    cases = []
    for meta_path in sorted(glob.glob(str(REPO / "data/samples/heldout/*.meta.jsonl"))):
        with open(meta_path, encoding="utf-8") as f:
            for line in f:
                meta = json.loads(line)
                text, cursor = meta["text"], meta["cursor"]
                pieces = [token_piece(tok, i) for i in tok.encode(meta["middle"], add_special_tokens=False)]
                pre, suf = text[:cursor], text[cursor:]
                cases.append(_editor_case("heldout: whole", pre, suf, pieces + [b""]))
                cut = int(rng.integers(1, len(pieces) + 1)) if pieces else 0
                cases.append(_editor_case("heldout: cut", pre, suf, pieces[:cut]))
                if len(cases) == 2 * N_EDITOR:
                    break
        if len(cases) == 2 * N_EDITOR:
            break
    assert len(cases) == 2 * N_EDITOR, f"only {len(cases) // 2} held-out samples, {N_EDITOR} needed"
    cases += _editor_synthetic()
    with open(out / "editor.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return len(cases)


def _greedy_margins(model, tokens: list[int], stop: set[int], max_new: int) -> tuple[list[int], list[float]]:
    """Greedy decode with the default fp cache. Return the ids and the top-1 margin of each step."""
    cache = _cache(model, 16)
    row = np.array(model(mx.array([tokens]), cache=cache)[0, -1].astype(mx.float32))
    ids, margins = [], []
    for _ in range(max_new):
        top_ids, _, margin = _top(row)
        ids.append(top_ids[0])
        margins.append(margin)
        if top_ids[0] in stop:
            break
        row = np.array(model(mx.array([[top_ids[0]]]), cache=cache)[0, -1].astype(mx.float32))
    return ids, margins


def write_generate(out: Path, seed: int = 5) -> int:
    """Write out/generate.jsonl: greedy pieces of the tiny model (fp32) for N_GENERATE prompts.

    The prompts come from prompts.jsonl: N_GENERATE_NO_CHUNKS with no chunks, the rest with chunks.
    A prompt is kept only when every decode step has a top-1 margin above GENERATE_MARGIN.
    Return the number of cases.
    """
    tok, _ = load_tokenizer()
    fim = fim_tokens(tok)
    model, _ = load_final(out / "tiny")
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    prompts = [json.loads(line) for line in (out / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if line]
    rng = np.random.default_rng(seed)
    order = [int(i) for i in rng.permutation(len(prompts))]
    want = {False: N_GENERATE_NO_CHUNKS, True: N_GENERATE - N_GENERATE_NO_CHUNKS}
    cases, skipped = [], 0
    for i in order:
        p = prompts[i]
        kind = bool(p["chunks"])
        if want[kind] == 0:
            continue
        ids, margins = _greedy_margins(model, p["ids"], {fim.eot, fim.sep}, GENERATE_MAX)
        if min(margins) <= GENERATE_MARGIN:
            skipped += 1
            continue
        pieces = generate_pieces(model, tok, fim, p["ids"], GENERATE_MAX)
        assert len(pieces) == len(ids), "generate_pieces and the margin decode differ"
        n_indent = vim_indent(_cursor_line(p["prefix"] + p["suffix"], len(p["prefix"])))
        cases.append({"source": p["source"], "prefix": p["prefix"], "suffix": p["suffix"], "chunks": p["chunks"],
                      "prompt_ids": p["ids"], "n_indent": n_indent, "token_ids": ids, "pieces_b64": _b64(pieces),
                      "text": server_indent_stop(pieces, n_indent)})
        want[kind] -= 1
        if not any(want.values()):
            break
    assert len(cases) == N_GENERATE, f"only {len(cases)} prompts with margins above {GENERATE_MARGIN}"
    with open(out / "generate.jsonl", "w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"generate.jsonl: {len(cases)} cases, {skipped} prompts skipped for a small margin")
    return len(cases)


N_HTTP = 10
HTTP_N_PREDICT = 32


def write_http(out: Path) -> int:
    """Write out/http.jsonl: N_HTTP POST /infill requests in llama.cpp form, with the expected answer.

    Each request comes from one generate.jsonl case (half with chunks, half without): the
    make_request fields, n_predict HTTP_N_PREDICT and the n_indent of the cursor line. The expected
    content is server_indent_stop of the tiny MLX model pieces (llama.cpp server behavior).
    Return the number of cases.
    """
    assert HTTP_N_PREDICT == GENERATE_MAX, "the generate.jsonl pieces must hold n_predict tokens"
    cases = [json.loads(line) for line in (out / "generate.jsonl").read_text(encoding="utf-8").splitlines() if line]
    with_chunks = [c for c in cases if c["chunks"]][: N_HTTP // 2]
    no_chunks = [c for c in cases if not c["chunks"]][: N_HTTP - len(with_chunks)]
    rows = []
    for c in no_chunks + with_chunks:
        text = c["prefix"] + c["suffix"]
        req = make_request(text, len(c["prefix"]), [tuple(x) for x in c["chunks"]])
        body = {"input_prefix": req.input_prefix, "input_suffix": req.input_suffix, "prompt": req.prompt,
                "input_extra": [{"filename": f, "text": t} for f, t in c["chunks"]],
                "n_predict": HTTP_N_PREDICT, "n_indent": c["n_indent"]}
        pieces = [base64.b64decode(p) for p in c["pieces_b64"]]
        rows.append({"source": c["source"], "request": body, "content": server_indent_stop(pieces, c["n_indent"]),
                     "prompt_tokens": len(c["prompt_ids"]), "predicted_n": len(pieces)})
    assert len(rows) == N_HTTP, f"only {len(rows)} generate.jsonl cases, {N_HTTP} needed"
    with open(out / "http.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def _links_cases() -> list[tuple[str, str, str, list[tuple[str, str]]]]:
    """(name, lang, target path, repo files) for links.jsonl. The first file is the target."""
    return [
        # C: #include "x.h" matches on the basename, anywhere in the repo. <x.h> does not link.
        ("c basename", "c", "src/main.c", [
            ("src/main.c", '#include "util.h"\n#include <stdio.h>\n# include "sub/defs.h"\nint main(void);\n'),
            ("include/util.h", "int util(void);\n"), ("src/sub/defs.h", "#define N 1\n"),
            ("other/util.h", "int other(void);\n"), ("stdio.h", "int printf();\n"), ("src/main.h", "\n"),
        ]),
        ("c no include", "c", "a.c", [("a.c", "int a;\n"), ("a.h", "int a;\n")]),
        ("c header includes header", "c", "lib/token.h", [
            ("lib/token.h", '#ifndef T\n#include "kind.h"\n#endif\n'), ("lib/kind.h", "enum K { A };\n"),
            ("lib/token.c", '#include "token.h"\n'),
        ]),
        # TypeScript: ./x.js resolves to x.ts, index files, parent dirs, root slash, packages do not link.
        ("ts js suffix", "typescript", "src/app.ts", [
            ("src/app.ts", 'import { a } from "./a.js";\nimport b from \'../lib/b\';\n'
                           'export * from "./dir";\nimport "react";\nconst c = require("./c");\n'
                           'const d = await import("/root/d");\n'),
            ("src/a.ts", "export const a = 1;\n"), ("lib/b.tsx", "export default 1;\n"),
            ("src/dir/index.ts", "export {};\n"), ("src/c.js", "module.exports = 1;\n"),
            ("root/d.d.ts", "export {};\n"), ("node_modules/react/index.js", "\n"), ("src/a.js", "\n"),
        ]),
        ("ts query and vue", "typescript", "app/main.ts", [
            ("app/main.ts", 'import App from "./App.vue?raw";\nimport type { T } from "./types";\n'),
            ("app/App.vue", "<template/>\n"), ("app/types.d.ts", "export type T = 1;\n"),
            ("app/types/index.ts", "\n"),
        ]),
        ("ts no relative import", "typescript", "x.ts", [("x.ts", 'import fs from "fs";\n'), ("fs.ts", "\n")]),
        # JSX
        ("jsx index and jsx", "jsx", "src/App.jsx", [
            ("src/App.jsx", 'import Button from "./Button";\nimport { h } from "./hooks";\n'),
            ("src/Button.jsx", "export default () => null;\n"), ("src/hooks/index.js", "\n"),
            ("src/Other.jsx", "\n"),
        ]),
        ("jsx js to tsx", "jsx", "a/b.jsx", [("a/b.jsx", 'import C from "../c/C.jsx";\n'), ("c/C.tsx", "\n")]),
        ("jsx none", "jsx", "a.jsx", [("a.jsx", "export default 1;\n"), ("b.jsx", "\n")]),
        # Vue: imports only inside <script> blocks.
        ("vue script only", "vue", "src/Comp.vue", [
            ("src/Comp.vue", '<template>\n  <div>import x from "./not"</div>\n</template>\n'
                             '<script setup lang="ts">\nimport Child from "./Child.vue";\n'
                             'import { s } from "../store";\n</script>\n'
                             '<SCRIPT>\nimport u from "./util.js"\n</SCRIPT>\n'),
            ("src/Child.vue", "<template/>\n"), ("store/index.ts", "\n"), ("src/util.ts", "\n"),
            ("src/not.ts", "\n"),
        ]),
        ("vue no script", "vue", "a.vue", [("a.vue", '<template>import b from "./b"</template>\n'), ("b.ts", "\n")]),
        ("vue two scripts", "vue", "x/a.vue", [
            ("x/a.vue", '<script>\nexport * from "./m"\n</script>\n<script setup>\nimport("./n")\n</script>\n'),
            ("x/m.js", "\n"), ("x/n.jsx", "\n"),
        ]),
        # HTML: stylesheet links and script src, relative only. External URLs do not link.
        ("html stylesheet and script", "html", "site/index.html", [
            ("site/index.html", '<link rel="stylesheet" href="css/main.css">\n'
                                '<link rel="icon" href="favicon.css">\n'
                                "<LINK REL=stylesheet HREF='../shared.css?v=2'>\n"
                                '<link rel="stylesheet" href="https://cdn.example.com/x.css">\n'
                                '<script src="js/app.js#top"></script>\n'
                                '<script src="//cdn.example.com/lib.js"></script>\n'
                                '<script type="module" src="/abs.js"></script>\n'),
            ("site/css/main.css", "body {}\n"), ("site/favicon.css", "\n"), ("shared.css", "\n"),
            ("site/js/app.js", "\n"), ("abs.js", "\n"),
        ]),
        ("html none", "html", "a.html", [("a.html", "<p>hi</p>\n"), ("a.css", "\n")]),
        ("html parent", "html", "a/b/c.html", [("a/b/c.html", '<script src="../../d.js"></script>\n'), ("d.js", "\n")]),
        # CSS: @import "x" and @import url(x), relative only.
        ("css import forms", "css", "styles/main.css", [
            ("styles/main.css", '@import "base.css";\n@import url(theme/dark.css);\n'
                                "@import url( 'print.css' ) print;\n@import url(\"https://fonts.example.com/f.css\");\n"
                                '@IMPORT "../vendor/reset.css";\n'),
            ("styles/base.css", "\n"), ("styles/theme/dark.css", "\n"), ("styles/print.css", "\n"),
            ("vendor/reset.css", "\n"), ("f.css", "\n"),
        ]),
        ("css none", "css", "a.css", [("a.css", "a { color: red; }\n"), ("b.css", "\n")]),
        ("css root external", "css", "a/b.css", [("a/b.css", '@import "/c.css";\n'), ("c.css", "\n")]),
    ]


def write_links(out: Path) -> int:
    """Write out/links.jsonl: the linked_files result of synthetic repos. Return the number of cases."""
    rows = []
    for name, lang, target, files in _links_cases():
        repo = [{"path": p, "text": t} for p, t in files]
        tgt = next(f for f in repo if f["path"] == target)
        rows.append({"name": name, "lang": lang, "target": target, "files": repo,
                     "expected": [f["path"] for f in linked_files(lang, tgt, repo)]})
    with open(out / "links.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description="Make the fixtures for the Swift runner tests.")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    p.add_argument("--prompts-only", action="store_true",
                   help="write prompts.jsonl and pieces.json only, not the tiny model")
    p.add_argument("--ops-only", action="store_true",
                   help="write ops.json only, from the existing tiny model")
    p.add_argument("--parity-only", action="store_true",
                   help="write parity_kv16.json and parity_kv8.json only, from the existing tiny model")
    p.add_argument("--editor-only", action="store_true",
                   help="write editor.jsonl and generate.jsonl only, from the existing tiny model and prompts.jsonl")
    p.add_argument("--http-only", action="store_true",
                   help="write http.jsonl only, from the existing generate.jsonl")
    p.add_argument("--links-only", action="store_true", help="write links.jsonl only")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.links_only:
        print(f"wrote {args.out}: links.jsonl {write_links(args.out)} cases")
        return
    if args.http_only:
        print(f"wrote {args.out}: http.jsonl {write_http(args.out)} cases")
        return
    if args.editor_only:
        n = write_editor(args.out)
        write_generate(args.out)
        write_http(args.out)
        print(f"wrote {args.out}: editor.jsonl {n} cases")
        return
    if args.parity_only:
        write_parity(args.out)
        return
    if args.ops_only:
        write_ops(args.out / "tiny" / "model.lbf", args.out)
        print(f"wrote {args.out}: ops.json")
        return
    if not args.prompts_only:
        lbf = make_tiny(args.out)
        write_header_ref(lbf, args.out)
        write_ops(lbf, args.out)
        write_parity(args.out)
        mb = lbf.stat().st_size / 1e6
        print(f"wrote {args.out}: model.lbf {mb:.1f} MB")
    n = write_prompts(args.out)
    write_pieces(args.out)
    print(f"wrote {args.out}: prompts.jsonl {n} cases, pieces.json {N_PIECES} ids")
    print(f"wrote {args.out}: links.jsonl {write_links(args.out)} cases")
    if not args.prompts_only:
        n = write_editor(args.out)
        write_generate(args.out)
        write_http(args.out)
        print(f"wrote {args.out}: editor.jsonl {n} cases")


if __name__ == "__main__":
    main()
