"""vibe-supervisor: extract and analyze user messages from Claude Code transcripts."""

import argparse
import hashlib
import json
import sys
import tempfile
import tomllib
from datetime import datetime, timedelta, timezone
from fnmatch import fnmatch
from pathlib import Path

import numpy as np

from cluster import print_report, run_cluster, save_report
from embed import embed_messages
from normalize import normalize

CONFIG_PATH = Path.home() / ".config" / "vibe-supervisor" / "config.toml"
DEFAULT_MODEL = "all-MiniLM-L6-v2"

DEFAULT_TRANSCRIPTS_PATH = Path.home() / ".claude" / "projects"
DEFAULT_PROJECT_PATTERN = "*"
DEFAULT_SINCE_DAYS = 30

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


def extract_user_messages(session_file: Path, since: datetime) -> list[dict]:
    """Extract real user messages (not tool results) from a session JSONL file."""
    messages = []
    with open(session_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            if entry.get("type") != "user":
                continue
            msg = entry.get("message", {})
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            # Real user messages have string content; tool results have list content
            if not isinstance(content, str):
                continue
            if not content.strip():
                continue
            # Skip Claude Code internal messages (slash commands, system tags)
            if content.strip().startswith("<"):
                continue
            # Skip auto-generated/system messages
            if content.strip().startswith(SKIP_PREFIXES):
                continue
            # Skip low-signal affirmatives
            if content.strip().lower() in SKIP_EXACT:
                continue

            timestamp_str = entry.get("timestamp", "")
            try:
                ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                ts = None

            if ts and ts < since:
                continue

            messages.append({
                "content": content.strip(),
                "timestamp": timestamp_str,
                "session_id": entry.get("sessionId", ""),
                "project": session_file.parent.name,
            })
    return messages


def cache_key(base_path: str, pattern: str, since_days: int) -> str:
    """Generate a deterministic hash for the extraction parameters."""
    raw = f"{base_path}|{pattern}|{since_days}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def run_extract(base_path: Path, pattern: str, since_days: int) -> Path:
    """Extract user messages and write them to a cached temp directory.

    Returns the output directory path.
    """
    since = datetime.now(timezone.utc) - timedelta(days=since_days)
    key = cache_key(str(base_path), pattern, since_days)
    out_dir = Path(tempfile.gettempdir()) / f"vibe-supervisor-{key}"
    out_dir.mkdir(exist_ok=True)

    project_dirs = find_project_dirs(base_path, pattern)
    if not project_dirs:
        print(f"No project directories matching '{pattern}' in {base_path}", file=sys.stderr)
        return out_dir

    total_messages = 0
    total_sessions = 0
    all_messages = []

    for proj_dir in project_dirs:
        session_files = find_session_files(proj_dir, since)
        for sf in session_files:
            msgs = extract_user_messages(sf, since)
            if msgs:
                total_sessions += 1
                total_messages += len(msgs)
                all_messages.extend(msgs)

    # Sort by timestamp
    all_messages.sort(key=lambda m: m.get("timestamp", ""))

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
    print(f"Output: {out_dir}")

    return out_dir


def load_messages(messages_file: Path) -> list[dict]:
    """Load messages from JSONL, skipping blank or malformed lines."""
    messages = []
    with open(messages_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                messages.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return messages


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
        type=int,
        default=DEFAULT_SINCE_DAYS,
        help="Number of days to look back (default: 30)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Sentence-transformers model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=5,
        help="Minimum HDBSCAN cluster size (default: 5)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="HDBSCAN min_samples — lower values find more clusters (default: auto)",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        default=15,
        help="UMAP target dimensions before clustering (default: 15)",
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
    out_dir = run_extract(args.path, args.project, args.since)

    messages_file = out_dir / "messages.jsonl"
    if not messages_file.exists():
        return

    messages = load_messages(messages_file)
    if not messages:
        print("No user messages extracted after filtering.")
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
    embeddings_file = out_dir / "embeddings.npy"
    embeddings_meta_file = out_dir / "embeddings.meta.json"
    cached = False

    if embeddings_file.exists() and embeddings_meta_file.exists():
        try:
            meta = json.loads(embeddings_meta_file.read_text())
        except json.JSONDecodeError:
            meta = {}

        if meta.get("model") == model_name and meta.get("unique_count") == n_unique:
            embeddings = np.load(embeddings_file)
            cached = embeddings.shape[0] == n_unique

    if not cached:
        embeddings = embed_messages(unique_messages, model_name)
        np.save(embeddings_file, embeddings)
        embeddings_meta_file.write_text(
            json.dumps(
                {
                    "model": model_name,
                    "unique_count": n_unique,
                    "shape": list(embeddings.shape),
                },
                indent=2,
            )
        )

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
