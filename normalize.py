"""Normalize user messages for embedding by replacing noisy tokens with placeholders."""

import re

# Order matters: more specific patterns first to avoid partial matches

# URLs (must come before paths to avoid partial matching)
_URL_RE = re.compile(r"https?://\S+")

# Email addresses
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")

# @-prefixed paths: @src/routes/foo, @./file (must contain at least one /)
_AT_PATH_RE = re.compile(r"@(?=\S*/)[\w.()\[\]+/-]+")

# Paths: ~/foo, ./foo, bare relative with 2+ segments like src/routes/foo, or absolute /foo/bar
_PATH_CHARS = r"[\w.()\[\]+/-]"
_PATH_RE = re.compile(
    rf"[~.]/{_PATH_CHARS}+"                    # ~/foo or ./foo
    rf"|/{_PATH_CHARS}+/{_PATH_CHARS}+"        # /foo/bar (absolute, 2+ segments)
    rf"|\b\w+/{_PATH_CHARS}*/{_PATH_CHARS}*"   # src/routes/foo (bare relative, 2+ slashes)
)

# UUIDs: 8-4-4-4-12 hex
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

# Hex strings (commit SHAs, hashes): 7+ hex chars that aren't normal words
_HEX_RE = re.compile(r"\b[0-9a-fA-F]{7,}\b")

# Numbers: integers, floats, negative numbers (but not inside words)
_NUM_RE = re.compile(r"-?\b\d+(?:\.\d+)?\b")


def normalize(text: str) -> str:
    """Replace paths, IDs, URLs, numbers, and emails with placeholders."""
    text = _URL_RE.sub("<URL>", text)
    text = _EMAIL_RE.sub("<EMAIL>", text)
    text = _AT_PATH_RE.sub("<PATH>", text)
    text = _PATH_RE.sub("<PATH>", text)
    text = _UUID_RE.sub("<ID>", text)
    text = _HEX_RE.sub("<ID>", text)
    text = _NUM_RE.sub("<NUM>", text)
    return text
