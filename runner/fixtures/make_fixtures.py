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
from mlx_lm.models.qwen2 import Model, ModelArgs

from lbfim.convert import convert_model
from lbfim.eval.generate import token_piece
from lbfim.export import export
from lbfim.infill import build_infill_tokens, load_tokenizer
from lbfim.lbf_reader import dequantize_embedding, read_lbf, unpack_signs
from lbfim.train.e2e import write_final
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


def main(argv=None):
    p = argparse.ArgumentParser(description="Make the fixtures for the Swift runner tests.")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder")
    p.add_argument("--prompts-only", action="store_true",
                   help="write prompts.jsonl and pieces.json only, not the tiny model")
    p.add_argument("--ops-only", action="store_true",
                   help="write ops.json only, from the existing tiny model")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.ops_only:
        write_ops(args.out / "tiny" / "model.lbf", args.out)
        print(f"wrote {args.out}: ops.json")
        return
    if not args.prompts_only:
        lbf = make_tiny(args.out)
        write_header_ref(lbf, args.out)
        write_ops(lbf, args.out)
        mb = lbf.stat().st_size / 1e6
        print(f"wrote {args.out}: model.lbf {mb:.1f} MB")
    n = write_prompts(args.out)
    write_pieces(args.out)
    print(f"wrote {args.out}: prompts.jsonl {n} cases, pieces.json {N_PIECES} ids")


if __name__ == "__main__":
    main()
