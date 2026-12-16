"""Greedy FIM generation with mlx-lm and its KV cache."""

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import BatchKVCache, make_prompt_cache
from lbfim.infill import fim_tokens, load_tokenizer


def _byte_of_char() -> dict[str, int]:
    # Inverse of the GPT-2 byte-level BPE map (bytes_to_unicode), which Qwen uses.
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE_OF = _byte_of_char()


def load_model(path: str):
    """Load the model. Return (model, tok, fim).

    A folder from lbfim.train.e2e.write_final (its config.json has an
    "eff_bit" key) loads with load_final. Other paths load with mlx_lm.load.
    The tokenizer is always the base Qwen tokenizer from lbfim.infill,
    so that all models get the same prompt tokens.
    """
    from lbfim.train.e2e import is_final_dir, load_final

    if is_final_dir(path):
        model, tok = load_final(path)
        return model, tok, fim_tokens(tok)
    model, _ = load(path)
    tok, fim = load_tokenizer()
    return model, tok, fim


def token_piece(tok, token_id: int) -> bytes:
    """The bytes of one token, as the llama.cpp server sends them.

    Special tokens give no bytes (the server renders them with special = false).
    """
    if token_id in tok.added_tokens_decoder or token_id >= len(tok):
        return b""
    return bytes(_BYTE_OF[c] for c in tok.convert_ids_to_tokens(token_id))


def generate_ids(model, fim, tokens: list[int], max_new: int = 128) -> list[int]:
    """Greedy decode of one prompt. Return the generated token ids.

    The decode stops at fim.eot, at fim.sep, or after max_new tokens.
    A stop token is the last id in the list.
    """
    stop = {fim.eot, fim.sep}
    cache = make_prompt_cache(model)
    logits = model(mx.array(tokens)[None], cache=cache)
    ids = []
    for _ in range(max_new):
        next_id = mx.argmax(logits[0, -1]).item()
        ids.append(next_id)
        if next_id in stop:
            break
        logits = model(mx.array([[next_id]]), cache=cache)
    return ids


def _last_logits(model, x, cache):
    """Logits of the last position only, shape (B, vocab).

    For a qwen2-style model, the output head runs only on the last
    position. This keeps a long prefill from making a (B, L, vocab) array.
    """
    inner = getattr(model, "model", None)
    args = getattr(model, "args", None)
    if inner is None or args is None:
        return model(x, cache=cache)[:, -1]
    h = inner(x, cache)[:, -1:]
    if args.tie_word_embeddings:
        return inner.embed_tokens.as_linear(h)[:, 0]
    return model.lm_head(h)[:, 0]


def generate_ids_batch(model, fim, prompts: list[list[int]], max_new: int = 128,
                       prefill_step: int = 512) -> list[list[int]]:
    """Greedy decode of many prompts at once. Return the ids for each prompt.

    The result for each prompt is the same as generate_ids. The prompts get
    left padding and one batch KV cache. The prefill runs in chunks of
    prefill_step positions. Then each decode step is one model call for all
    live sequences. A sequence stops at fim.eot, at fim.sep, or after max_new
    tokens. A stopped sequence leaves the batch.
    """
    if not prompts:
        return []
    stop = {fim.eot, fim.sep}
    width = max(len(p) for p in prompts)
    pad = [width - len(p) for p in prompts]
    x = mx.array([[0] * n + list(p) for n, p in zip(pad, prompts)])
    cache = [BatchKVCache(pad) for _ in model.layers]
    for lo in range(0, width - 1, prefill_step):
        hi = min(lo + prefill_step, width - 1)
        _last_logits(model, x[:, lo:hi], cache)
        mx.eval([c.state for c in cache])
    logits = _last_logits(model, x[:, width - 1:], cache)

    out = [[] for _ in prompts]
    live = list(range(len(prompts)))  # prompt index of each batch row
    for _ in range(max_new):
        next_ids = mx.argmax(logits, axis=-1)
        ids = next_ids.tolist()
        keep = []
        for row, (i, t) in enumerate(zip(live, ids)):
            out[i].append(t)
            if t not in stop:
                keep.append(row)
        if not keep or len(out[live[0]]) == max_new:
            break
        if len(keep) < len(live):
            for c in cache:
                c.filter(mx.array(keep))
            next_ids = next_ids[mx.array(keep)]
            live = [live[r] for r in keep]
        logits = _last_logits(model, next_ids[:, None], cache)
    return out


def _pieces(tok, fim, ids: list[int]) -> list[bytes]:
    # A stop token gives an empty last piece, because the server also checks n_indent for it.
    stop = {fim.eot, fim.sep}
    return [b"" if t in stop else token_piece(tok, t) for t in ids]


def generate_pieces(model, tok, fim, tokens: list[int], max_new: int = 128) -> list[bytes]:
    """Greedy decode. Stop at fim.eot, at fim.sep, or after max_new tokens.

    Return one byte piece for each generated token. A stop token gives an
    empty last piece, because the server also checks n_indent for it.
    """
    return _pieces(tok, fim, generate_ids(model, fim, tokens, max_new))


def generate_pieces_batch(model, tok, fim, prompts: list[list[int]],
                          max_new: int = 128) -> list[list[bytes]]:
    """generate_pieces for many prompts in one batch. See generate_ids_batch."""
    return [_pieces(tok, fim, ids) for ids in generate_ids_batch(model, fim, prompts, max_new)]


def generate(model, tok, fim, tokens: list[int], max_new: int = 128) -> str:
    """Greedy decode to text. Stop at fim.eot, at fim.sep, or after max_new tokens."""
    pieces = generate_pieces(model, tok, fim, tokens, max_new)
    return b"".join(pieces).decode("utf-8", errors="replace")
