"""File filters for source data. A file must pass all checks to be kept."""

QWEN_SPECIAL_TOKENS = (
    "<|endoftext|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|im_start|>",
    "<|im_end|>",
)

MAX_BYTES = 1_000_000
MAX_LINE_CHARS = 1000
# Minified JS, CSS and HTML can have lines under MAX_LINE_CHARS. Normal code has
# about 30 to 40 characters per line. A mean over 200 shows minified code, but only
# when the text also has little whitespace. Prose (for example one HTML paragraph
# per line) has a space about every 6 characters. Minified code has few spaces.
MAX_MEAN_LINE_CHARS = 200
MINIFIED_MAX_SPACE_SHARE = 0.10
MIN_ALNUM_SHARE = 0.25
HEADER_LINES = 5


def keep_file(path: str, content: bytes) -> bool:
    """Return True when the file is good training data. `path` is for callers and logs."""
    if len(content) > MAX_BYTES:
        return False
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if any(token in text for token in QWEN_SPECIAL_TOKENS):
        return False
    lines = text.splitlines()
    if any(len(line) > MAX_LINE_CHARS for line in lines):
        return False
    if lines and len(text) / len(lines) > MAX_MEAN_LINE_CHARS:
        if sum(1 for ch in text if ch.isspace()) / len(text) < MINIFIED_MAX_SPACE_SHARE:
            return False
    for line in lines[:HEADER_LINES]:
        lowered = line.lower()
        if "generated" in lowered or "do not edit" in lowered:
            return False
    if not text:
        return False
    alnum = sum(1 for ch in text if ch.isalnum())
    return alnum / len(text) >= MIN_ALNUM_SHARE
