"""vibe-supervisor: extract and analyze user messages from Claude Code transcripts."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fnmatch import fnmatch
from pathlib import Path

import numpy as np

from cluster import print_report, run_cluster, save_report
from embed import embed_messages
from normalize import normalize
from timestamps import format_timestamp, parse_timestamp

CONFIG_PATH = Path.home() / ".config" / "vibe-supervisor" / "config.toml"
DEFAULT_MODEL = "all-MiniLM-L6-v2"

DEFAULT_TRANSCRIPTS_PATH = Path.home() / ".claude" / "projects"
DEFAULT_PROJECT_PATTERN = "*"
DEFAULT_SINCE_DAYS = 30

# The embeddings cache: one .npz file with the members `vectors` and `meta`.
EMBEDDINGS_CACHE_FILE = "embeddings.npz"
EMBEDDINGS_CACHE_FORMAT = 1
# Cache files of earlier versions. They do not bind the vectors to the texts, so no run
# reads them. Each run removes them.
LEGACY_EMBEDDINGS_CACHE_FILES = ("embeddings.npy", "embeddings.meta.json")

# Prefixes of auto-generated/system messages injected by Claude Code, not real user input.
SKIP_PREFIXES = (
    "This session is being continued from a previous conversation",
    "Warmup",
    "Unknown skill:",
    "[Image:",
    "Encountered exception during execution:",
    "[GAS TOWN]",
)

# Low-signal single-word/short affirmatives that carry no analytical value.
SKIP_EXACT = {
    "yes", "no", "ok", "okay", "yep", "yup", "nope",
    "continue", "proceed", "implement", "implement it",
    "please do", "go ahead", "do it", "try again",
    "yes please", "yes, please",
}


def load_config() -> dict:
    """Load config from ~/.config/vibe-supervisor/config.toml if it exists."""
    if CONFIG_PATH.is_file():
        with open(CONFIG_PATH, "rb") as f:
            return tomllib.load(f)
    return {}


def find_project_dirs(base_path: Path, pattern: str) -> list[Path]:
    """Find project directories matching the given pattern."""
    if not base_path.is_dir():
        return []
    dirs = []
    for d in sorted(base_path.iterdir()):
        if d.is_dir() and not d.name.startswith(".") and fnmatch(d.name, pattern):
            dirs.append(d)
    return dirs


def find_session_files(project_dir: Path, since: datetime) -> list[Path]:
    """Find .jsonl session files modified after `since`."""
    files = []
    for f in project_dir.iterdir():
        if f.suffix == ".jsonl" and f.stat().st_mtime >= since.timestamp():
            files.append(f)
    return sorted(files)


class _InvalidRecord(Exception):
    """A transcript line that the extraction cannot use: bad JSON, a wrong shape, or no date."""


@dataclass(frozen=True)
class SessionExtract:
    """The prompts of one session file and the number of its records skipped as invalid."""

    messages: list[dict]
    invalid_records: int


def _read_prompt(raw_line: bytes, since: datetime, project: str) -> dict | None:
    """Return the user prompt of one transcript line, or None if the extraction filters it.

    Raise `_InvalidRecord` if the line is invalid. `extract_user_messages` gives the rules.
    """
    try:
        line = raw_line.decode("utf-8").strip()
    except UnicodeDecodeError:
        raise _InvalidRecord from None
    if not line:
        return None
    try:
        entry = json.loads(line)
    except (ValueError, RecursionError):
        # ValueError includes json.JSONDecodeError. Very deep nesting gives RecursionError.
        raise _InvalidRecord from None

    if not isinstance(entry, dict) or not isinstance(entry.get("type"), str):
        raise _InvalidRecord
    if entry["type"] != "user":
        return None
    msg = entry.get("message")
    if not isinstance(msg, dict) or not isinstance(msg.get("role"), str):
        raise _InvalidRecord
    if msg["role"] != "user":
        return None
    content = msg.get("content")
    # Real user messages have string content; tool results have list content
    if isinstance(content, list):
        return None
    if not isinstance(content, str):
        raise _InvalidRecord
    text = content.strip()
    if not text:
        return None
    # Skip Claude Code internal messages (slash commands, system tags)
    if text.startswith("<"):
        return None
    # Skip auto-generated/system messages
    if text.startswith(SKIP_PREFIXES):
        return None
    # Skip low-signal affirmatives
    if text.lower() in SKIP_EXACT:
        return None

    instant = parse_timestamp(entry.get("timestamp"))
    if instant is None:
        raise _InvalidRecord
    if instant < since:
        return None

    session_id = entry.get("sessionId")
    return {
        "content": text,
        "timestamp": format_timestamp(instant),
        "session_id": session_id if isinstance(session_id, str) else "",
        "project": project,
    }


def extract_user_messages(session_file: Path, since: datetime) -> SessionExtract:
    """Extract real user messages (not tool results) from a session JSONL file.

    `since` is an aware datetime. A prompt is kept if its timestamp is at or after `since`:
    the boundary is inclusive. The `timestamp` of each message is the canonical UTC text of
    `timestamps.format_timestamp`. A timestamp without a timezone is UTC.

    A line is invalid if it is not UTF-8, not JSON, or not a JSON object, or if its `type`
    is not a string. A `user` record is also invalid if `message` is not an object,
    `message.role` is not a string, or `message.content` is not a string or a list. A
    prompt that passes all content filters is invalid if it has no usable timestamp. Each
    invalid line is skipped and counted in `invalid_records`.

    Lines that the extraction filters on purpose are not counted: blank lines, other record
    types and roles, list content (tool results), empty prompts, internal tags, system
    messages, affirmatives, and prompts before `since`. These filters run before the
    timestamp check, so a filtered prompt without a usable timestamp is not counted.
    A `sessionId` that is not a string becomes "".
    """
    project = session_file.parent.name
    messages = []
    invalid_records = 0
    # Binary mode: a line that is not UTF-8 is one invalid record, not an error for the file.
    with open(session_file, "rb") as f:
        for raw_line in f:
            try:
                message = _read_prompt(raw_line, since, project)
            except _InvalidRecord:
                invalid_records += 1
                continue
            if message is not None:
                messages.append(message)
    return SessionExtract(messages=messages, invalid_records=invalid_records)


def cache_key(base_path: str, pattern: str, since_days: int) -> str:
    """Generate a deterministic hash for the extraction parameters."""
    raw = f"{base_path}|{pattern}|{since_days}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class ExtractResult:
    """The result of one extraction run.

    `out_dir` is the output directory. `messages` are the extracted messages in
    chronological order. `invalid_records` is the number of transcript lines skipped as
    invalid (see `extract_user_messages`).
    """

    out_dir: Path
    messages: list[dict]
    invalid_records: int


def run_extract(base_path: Path, pattern: str, since_days: int) -> ExtractResult:
    """Extract user messages and write them to a cached temp directory.

    Always rewrites `messages.jsonl`, also when no project matches (the file is then empty).
    Callers must use the returned messages, not the files that a previous run left in the
    output directory.

    The messages are sorted by their UTC instant. The sort is stable: messages with the
    same instant keep the scan order (project name, session file name, line order).
    """
    since = datetime.now(timezone.utc) - timedelta(days=since_days)
    key = cache_key(str(base_path), pattern, since_days)
    out_dir = Path(tempfile.gettempdir()) / f"vibe-supervisor-{key}"
    out_dir.mkdir(exist_ok=True)

    project_dirs = find_project_dirs(base_path, pattern)
    if not project_dirs:
        print(f"No project directories matching '{pattern}' in {base_path}", file=sys.stderr)

    total_messages = 0
    total_sessions = 0
    invalid_records = 0
    all_messages = []

    for proj_dir in project_dirs:
        session_files = find_session_files(proj_dir, since)
        for sf in session_files:
            session = extract_user_messages(sf, since)
            invalid_records += session.invalid_records
            msgs = session.messages
            if msgs:
                total_sessions += 1
                total_messages += len(msgs)
                all_messages.extend(msgs)

    # Chronological order of the UTC instants, not of the original timestamp texts.
    all_messages.sort(key=lambda m: parse_timestamp(m["timestamp"]))

    # Add normalized content for embedding
    for msg in all_messages:
        msg["content_processed"] = normalize(msg["content"])

    # Write all messages as JSONL
    messages_file = out_dir / "messages.jsonl"
    with open(messages_file, "w") as f:
        for msg in all_messages:
            f.write(json.dumps(msg) + "\n")

    print(f"Projects matched: {len(project_dirs)}")
    print(f"Sessions scanned: {total_sessions}")
    print(f"User messages extracted: {total_messages}")
    print(f"Invalid records skipped: {invalid_records}")
    print(f"Output: {out_dir}")

    return ExtractResult(
        out_dir=out_dir, messages=all_messages, invalid_records=invalid_records
    )


def embeddings_digest(model_name: str, texts: list[str]) -> str:
    """Return a digest of the model name and the ordered unique texts.

    The input of the hash is one JSON document. Each text is a quoted and escaped JSON
    string, so no text can look like a separator or a part of the next text. The
    `ensure_ascii` encoding is also valid for texts that hold lone surrogates.
    """
    payload = json.dumps(
        {"format": EMBEDDINGS_CACHE_FORMAT, "model": model_name, "texts": texts},
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def load_cached_embeddings(path: Path, digest: str, n_rows: int) -> np.ndarray | None:
    """Return the cached matrix if `path` holds a complete entry for `digest`, else None.

    A missing, empty, truncated, or unreadable file is a miss. An entry whose metadata
    is not a JSON object, has no digest or another digest is a miss. A matrix that is not
    a float matrix with `n_rows` rows and one or more columns is a miss.
    """
    try:
        with np.load(path, allow_pickle=False) as npz:
            meta = json.loads(npz["meta"].item())
            vectors = npz["vectors"]
    except Exception:
        # The reader can fail in many ways (OSError, EOFError, ValueError,
        # zipfile.BadZipFile, KeyError, TypeError, ...). Each failure is a cache miss.
        return None
    if not isinstance(meta, dict) or meta.get("digest") != digest:
        return None
    if vectors.ndim != 2 or vectors.shape[0] != n_rows or vectors.shape[1] == 0:
        return None
    if not np.issubdtype(vectors.dtype, np.floating):
        return None
    return vectors


def save_cached_embeddings(path: Path, vectors: np.ndarray, digest: str, model_name: str) -> None:
    """Publish the matrix and its metadata as one file, atomically.

    Write the entry to a temporary file in the same directory, then rename it to `path`
    with `os.replace`. A reader sees the previous complete entry or the new complete
    entry, never a matrix with the metadata of another matrix. If the process stops
    before the rename, a `*.tmp` file can stay in the directory. No run reads that file.
    """
    meta = {
        "format": EMBEDDINGS_CACHE_FORMAT,
        "model": model_name,
        "unique_count": int(vectors.shape[0]),
        "shape": list(vectors.shape),
        "digest": digest,
    }
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, vectors=vectors, meta=np.array(json.dumps(meta)))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def load_or_compute_embeddings(
    out_dir: Path, unique_messages: list[dict], model_name: str
) -> tuple[np.ndarray, bool]:
    """Return one vector per unique message, in order, and True if the cache supplied them.

    The cache entry is used only if its digest is the digest of `model_name` and the
    ordered `content_processed` texts of `unique_messages`. Otherwise all vectors are
    computed again and the entry is replaced. The files of the earlier cache format are
    removed.
    """
    for name in LEGACY_EMBEDDINGS_CACHE_FILES:
        (out_dir / name).unlink(missing_ok=True)
    cache_file = out_dir / EMBEDDINGS_CACHE_FILE
    texts = [m["content_processed"] for m in unique_messages]
    digest = embeddings_digest(model_name, texts)

    vectors = load_cached_embeddings(cache_file, digest, len(texts))
    if vectors is not None:
        return vectors, True

    vectors = embed_messages(unique_messages, model_name)
    save_cached_embeddings(cache_file, vectors, digest, model_name)
    return vectors, False


def publish_empty_result(out_dir: Path) -> None:
    """Make the output directory describe an empty run.

    `run_extract` already wrote an empty `messages.jsonl`. Remove the embeddings of a
    previous run and write `clusters.json` as `[]`, so that no file in `out_dir` holds
    a previous run's data.
    """
    for name in (EMBEDDINGS_CACHE_FILE, *LEGACY_EMBEDDINGS_CACHE_FILES):
        (out_dir / name).unlink(missing_ok=True)
    save_report([], out_dir)


def _int_at_least(minimum: int):
    """Build an argparse `type=` callable that accepts integers >= `minimum`."""

    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from None
        if number < minimum:
            raise argparse.ArgumentTypeError(f"must be an integer >= {minimum}, got {number}")
        return number

    return parse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="vibe-supervisor",
        description="Extract user messages from Claude Code session transcripts.",
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_TRANSCRIPTS_PATH,
        help=f"Path to session transcripts (default: {DEFAULT_TRANSCRIPTS_PATH})",
    )
    parser.add_argument(
        "--project",
        default=DEFAULT_PROJECT_PATTERN,
        help="Project name glob pattern (default: *)",
    )
    parser.add_argument(
        "--since",
        type=_int_at_least(1),
        default=DEFAULT_SINCE_DAYS,
        help="Number of days to look back, integer >= 1 (default: 30)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Sentence-transformers model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=_int_at_least(2),
        default=5,
        help=(
            "Minimum HDBSCAN cluster size, integer >= 2 (default: 5). "
            "Lowered automatically for small datasets."
        ),
    )
    parser.add_argument(
        "--min-samples",
        type=_int_at_least(1),
        default=None,
        help=(
            "HDBSCAN min_samples, integer >= 1; lower values find more clusters "
            "(default: auto). Lowered automatically for small datasets."
        ),
    )
    parser.add_argument(
        "--n-components",
        type=_int_at_least(2),
        default=15,
        help=(
            "UMAP target dimensions before clustering, integer >= 2 (default: 15). "
            "Capped automatically by the embedding size and the number of messages."
        ),
    )
    return parser.parse_args(argv)


def resolve_model(cli_model: str | None) -> str:
    """Resolve model name: CLI flag > config file > default."""
    if cli_model:
        return cli_model
    config = load_config()
    return config.get("model", DEFAULT_MODEL)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    result = run_extract(args.path, args.project, args.since)
    out_dir = result.out_dir
    messages = result.messages

    if not messages:
        publish_empty_result(out_dir)
        print("No user messages extracted. The report is empty.")
        return

    # Deduplicate: embed only unique texts, then map back to all messages
    seen: dict[str, int] = {}  # content_processed → index in unique_messages
    unique_messages = []
    for msg in messages:
        text = msg["content_processed"]
        if text not in seen:
            seen[text] = len(unique_messages)
            unique_messages.append(msg)
    n_total = len(messages)
    n_unique = len(unique_messages)
    if n_unique < n_total:
        print(f"Messages: {n_total} total, {n_unique} unique")

    model_name = resolve_model(args.model)
    embeddings_file = out_dir / EMBEDDINGS_CACHE_FILE
    # Row i of `embeddings` is the vector of unique_messages[i].
    embeddings, cached = load_or_compute_embeddings(out_dir, unique_messages, model_name)

    # Expand unique embeddings back to full message list
    index_map = [seen[msg["content_processed"]] for msg in messages]
    full_embeddings = embeddings[index_map]

    rows, dims = full_embeddings.shape
    label = "cached" if cached else "computed"
    print(f"Embeddings ({label}): {rows} vectors, {dims} dimensions ({model_name})")
    print(f"{'Loaded' if cached else 'Saved'}: {embeddings_file}")

    report = run_cluster(
        full_embeddings, messages, args.min_cluster_size, args.min_samples,
        n_components=args.n_components,
    )
    save_report(report, out_dir)
    print_report(report)


if __name__ == "__main__":
    main()
