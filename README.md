# vibe-supervisor

Cluster and analyze your Claude Code prompts. Extracts user messages from session transcripts, embeds them with a local sentence-transformers model, and groups them with HDBSCAN so you can see what you actually spend your time asking about.

## How it works

1. **Extract** -- scans `~/.claude/projects/` for session JSONL files, pulls out your prompts, filters noise (tool results, system messages, bare "yes"/"continue" affirmatives). A timestamp without a timezone is read as UTC. A prompt is kept if its timestamp is at or after the start of the `--since` period. The run skips and counts invalid records: lines that are not JSON objects of the expected shape, and prompts without a readable timestamp.
2. **Normalize** -- replaces file paths, UUIDs, URLs, and numbers with placeholders so semantically identical prompts ("fix issue GOV-123" vs "fix issue GOV-456") land in the same cluster.
3. **Embed** -- encodes each unique message with a local [sentence-transformers](https://sbert.net/) model (default: `all-MiniLM-L6-v2`). Embeddings are cached to disk.
4. **Cluster** -- reduces dimensions with UMAP, then clusters with HDBSCAN. Each cluster gets TF-IDF keywords and representative messages.
5. **Persistence** -- counts the ISO weeks in which each cluster has messages and divides by the number of ISO weeks that have messages. Each cluster gets the label `one-off`, `recurring`, `sustained`, or `insufficient-data` (see [Persistence](#persistence)).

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
| `--since` | `30` | Days to look back (integer >= 1) |
| `--model` | `all-MiniLM-L6-v2` | Sentence-transformers model name |
| `--min-cluster-size` | `5` | Minimum HDBSCAN cluster size (integer >= 2; lowered for small datasets) |
| `--min-samples` | auto | HDBSCAN min_samples (integer >= 1; lower = more clusters; lowered for small datasets) |
| `--n-components` | `15` | UMAP target dimensions (integer >= 2; capped by the number of distinct prompts) |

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

- `messages.jsonl` -- extracted messages, one per line, in chronological order. The `timestamp` field holds the UTC instant as `YYYY-MM-DDTHH:MM:SS.ffffffZ`. The dates and ISO weeks of the report use this UTC instant.
- `embeddings.npz` -- cached embedding vectors of the unique normalized messages, with their metadata
- `clusters.json` -- full cluster report

The extraction summary prints the number of invalid records as `Invalid records skipped: N`.

The same arguments always use the same directory. If a run extracts no messages, `messages.jsonl` is empty, `clusters.json` contains `[]`, and the cached embeddings are removed.

A run uses the cached embeddings only when the model and the ordered list of unique normalized messages are the same as in the run that wrote the cache. Otherwise, or when the cache file is incomplete or unreadable, the run computes all embeddings again. A run that computes embeddings replaces `embeddings.npz` with one atomic rename. Each run also removes the `embeddings.npy` and `embeddings.meta.json` files of earlier versions.

Each cluster in the report includes:

```json
{
  "cluster": 0,
  "size": 42,
  "keywords": ["authentication", "login", "error", "fix"],
  "persistence": {"matched_weeks": 4, "total_weeks": 4, "score": 1.0, "label": "sustained", "undated_messages": 0},
  "top_messages": ["fix the login auth error", "..."],
  "time": {"first": "2026-01-06", "last": "2026-02-01", "days_active": 27, "weekly": {"2026-W02": 12, "2026-W03": 9, "2026-W04": 11, "2026-W05": 10}}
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

#### Persistence

Persistence uses the cluster labels of the full run. It does not cluster each week again.

- `matched_weeks` -- the number of ISO weeks in which the cluster has one or more messages. It is equal to the number of keys in `time.weekly`.
- `total_weeks` -- the denominator: the number of ISO weeks that have one or more dated messages of any cluster, noise included. A week without messages is not counted, because that week gives no data about any topic. A week with few messages is counted.
- `score` -- `matched_weeks / total_weeks`, or `null` when the evidence is insufficient.
- `label` -- `one-off` (one week, or score ≤ 0.2), `recurring` (score ≤ 0.7), `sustained` (score > 0.7), or `insufficient-data`.
- `undated_messages` -- the number of messages in the cluster without a readable timestamp. These messages are in no week and do not change the counts.

The label is `insufficient-data` and the score is `null` when `total_weeks` is less than 3, or when the cluster has no dated message. This result does not mean that the topic is absent. The summary then prints a line such as:

```
Persistence: 1/2 weeks — insufficient data (fewer than 3 weeks with messages)
```

The first week and the last week of the `--since` period can be partial weeks. They count as full weeks.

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
