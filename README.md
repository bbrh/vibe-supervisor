# vibe-supervisor

Cluster and analyze your Claude Code prompts. Extracts user messages from session transcripts, embeds them with a local sentence-transformers model, and groups them with HDBSCAN so you can see what you actually spend your time asking about.

## How it works

1. **Extract** -- scans `~/.claude/projects/` for session JSONL files, pulls out your prompts, filters noise (tool results, system messages, bare "yes"/"continue" affirmatives).
2. **Normalize** -- replaces file paths, UUIDs, URLs, and numbers with placeholders so semantically identical prompts ("fix issue GOV-123" vs "fix issue GOV-456") land in the same cluster.
3. **Embed** -- encodes each unique message with a local [sentence-transformers](https://sbert.net/) model (default: `all-MiniLM-L6-v2`). Embeddings are cached to disk.
4. **Cluster** -- reduces dimensions with UMAP, then clusters with HDBSCAN. Each cluster gets TF-IDF keywords and representative messages.
5. **Persistence** -- re-runs clustering per ISO week and matches weekly clusters to global ones, labeling each as `one-off`, `recurring`, or `sustained`.

## Install

Requires Python 3.13+.

```bash
git clone https://github.com/bbrh/vibe-supervisor.git
cd vibe-supervisor
uv sync
```

## Usage

```bash
uv run python main.py
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--path` | `~/.claude/projects` | Path to session transcripts |
| `--project` | `*` | Project name glob pattern |
| `--since` | `30` | Days to look back |
| `--model` | `all-MiniLM-L6-v2` | Sentence-transformers model name |
| `--min-cluster-size` | `5` | Minimum HDBSCAN cluster size |
| `--min-samples` | auto | HDBSCAN min_samples (lower = more clusters) |
| `--n-components` | `15` | UMAP target dimensions |

### Examples

```bash
# All projects, last 30 days
uv run python main.py

# Single project, last week
uv run python main.py --project "*WebApp2" --since 7

# Everything from the last 90 days, more granular clusters
uv run python main.py --since 90 --min-cluster-size 3
```

### Output

Writes to a temp directory (path printed to stdout):

- `messages.jsonl` -- extracted messages, one per line
- `embeddings.npy` -- cached embedding vectors
- `clusters.json` -- full cluster report

Each cluster in the report includes:

```json
{
  "cluster": 0,
  "size": 42,
  "keywords": ["authentication", "login", "error", "fix"],
  "persistence": {"matched_weeks": 4, "total_weeks": 4, "score": 1.0, "label": "sustained"},
  "top_messages": ["fix the login auth error", "..."],
  "time": {"first": "2026-01-06", "last": "2026-02-01", "days_active": 27, "weekly": {"2026-W02": 12}}
}
```

And a summary is printed to stdout:

```
Cluster 0 (42 messages)
Keywords: authentication, login, error, fix, bug
Persistence: 4/4 weeks (1.00) — sustained
Top messages:
  1. fix the login auth error
  2. debug authentication flow
  ...
```

### Config

Optionally set a default model in `~/.config/vibe-supervisor/config.toml`:

```toml
model = "all-MiniLM-L6-v2"
```

## Development

```bash
uv run pytest tests/ -v
uv run ruff check .
```

## License

MIT
