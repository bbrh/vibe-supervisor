"""Tests for user message extraction from Claude Code transcripts."""

import hashlib
import json
import os
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from main import (
    EMBEDDINGS_CACHE_FILE,
    cache_key,
    embeddings_digest,
    extract_user_messages,
    find_project_dirs,
    find_session_files,
    load_cached_embeddings,
    main,
    parse_args,
    run_extract,
    save_cached_embeddings,
)
from normalize import normalize

# One shared reference instant. All fixture timestamps and file mtimes are relative to it,
# and the clock used by `main` is frozen to it, so the tests do not depend on the system date.
REFERENCE_NOW = datetime(2026, 2, 15, 12, 0, tzinfo=timezone.utc)


class _FrozenDatetime(datetime):
    """`datetime` subclass whose `now()` returns `REFERENCE_NOW`."""

    @classmethod
    def now(cls, tz=None):
        return REFERENCE_NOW if tz is None else REFERENCE_NOW.astimezone(tz)


@pytest.fixture(autouse=True)
def frozen_clock():
    """Freeze the clock that `main` uses. Reusable by any test in this file."""
    with patch("main.datetime", _FrozenDatetime):
        yield REFERENCE_NOW


def _set_mtime(path: Path, when: datetime) -> None:
    """Set the modification time of `path` to `when` explicitly."""
    ts = when.timestamp()
    os.utime(path, (ts, ts))


def _write_session(path: Path, text: str, mtime: datetime = REFERENCE_NOW) -> Path:
    """Write a session file and set its mtime (default: the reference instant)."""
    path.write_text(text)
    _set_mtime(path, mtime)
    return path


def _make_jsonl_entry(type_: str, role: str, content, timestamp: str, session_id: str = "s1"):
    """Helper to create a JSONL entry like Claude Code produces."""
    entry = {
        "type": type_,
        "message": {"role": role, "content": content},
        "timestamp": timestamp,
        "sessionId": session_id,
    }
    return json.dumps(entry)


def test_extract_user_messages_string_content(tmp_path):
    """Real user messages (string content) are extracted."""
    session = tmp_path / "session.jsonl"
    session.write_text(
        _make_jsonl_entry("user", "user", "hello world", "2026-02-01T10:00:00Z") + "\n"
    )
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 1
    assert msgs[0]["content"] == "hello world"


def test_extract_skips_internal_tags(tmp_path):
    """Claude Code internal messages (slash commands, system tags) are skipped."""
    session = tmp_path / "session.jsonl"
    lines = [
        _make_jsonl_entry(
            "user", "user",
            "<command-name>/clear</command-name>\n<command-message>clear</command-message>",
            "2026-02-01T10:00:00Z",
        ),
        _make_jsonl_entry(
            "user", "user",
            "<local-command-stdout></local-command-stdout>",
            "2026-02-01T10:00:01Z",
        ),
    ]
    session.write_text("\n".join(lines) + "\n")
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 0


def test_extract_skips_tool_results(tmp_path):
    """Tool results (list content) are skipped."""
    session = tmp_path / "session.jsonl"
    tool_result_content = [{"type": "tool_result", "tool_use_id": "x", "content": "stuff"}]
    session.write_text(
        _make_jsonl_entry("user", "user", tool_result_content, "2026-02-01T10:00:00Z") + "\n"
    )
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 0


def test_extract_skips_assistant_messages(tmp_path):
    """Assistant messages are not extracted."""
    session = tmp_path / "session.jsonl"
    session.write_text(
        _make_jsonl_entry("assistant", "assistant", "I'll help", "2026-02-01T10:00:00Z") + "\n"
    )
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 0


def test_extract_respects_since_filter(tmp_path):
    """Messages older than `since` are excluded."""
    session = tmp_path / "session.jsonl"
    lines = [
        _make_jsonl_entry("user", "user", "old message", "2026-01-01T10:00:00Z"),
        _make_jsonl_entry("user", "user", "new message", "2026-02-10T10:00:00Z"),
    ]
    session.write_text("\n".join(lines) + "\n")
    since = datetime(2026, 2, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 1
    assert msgs[0]["content"] == "new message"


def test_extract_skips_empty_content(tmp_path):
    """Empty or whitespace-only messages are skipped."""
    session = tmp_path / "session.jsonl"
    session.write_text(
        _make_jsonl_entry("user", "user", "   ", "2026-02-01T10:00:00Z") + "\n"
    )
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 0


def test_extract_skips_continuation_boilerplate(tmp_path):
    """Session continuation messages are skipped."""
    session = tmp_path / "session.jsonl"
    continuation = (
        "This session is being continued from a previous conversation that ran out of"
        " context. The conversation is summarized below..."
    )
    lines = [
        _make_jsonl_entry("user", "user", continuation, "2026-02-01T10:00:00Z"),
        _make_jsonl_entry("user", "user", "real user prompt", "2026-02-01T10:00:01Z"),
    ]
    session.write_text("\n".join(lines) + "\n")
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 1
    assert msgs[0]["content"] == "real user prompt"


def test_extract_skips_system_messages(tmp_path):
    """Warmup, Unknown skill, Image metadata, and exception messages are skipped."""
    session = tmp_path / "session.jsonl"
    lines = [
        _make_jsonl_entry("user", "user", "Warmup", "2026-02-01T10:00:00Z"),
        _make_jsonl_entry("user", "user", "Unknown skill: insights", "2026-02-01T10:00:01Z"),
        _make_jsonl_entry(
            "user", "user",
            "[Image: original 3509x2480, displayed at 800x600]",
            "2026-02-01T10:00:02Z",
        ),
        _make_jsonl_entry(
            "user", "user",
            "Encountered exception during execution: AttributeError('foo')",
            "2026-02-01T10:00:03Z",
        ),
        _make_jsonl_entry("user", "user", "actual question", "2026-02-01T10:00:04Z"),
    ]
    session.write_text("\n".join(lines) + "\n")
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 1
    assert msgs[0]["content"] == "actual question"


def test_extract_skips_affirmatives(tmp_path):
    """Low-signal affirmatives (yes, continue, ok, etc.) are skipped."""
    session = tmp_path / "session.jsonl"
    lines = [
        _make_jsonl_entry("user", "user", "yes", "2026-02-01T10:00:00Z"),
        _make_jsonl_entry("user", "user", "Continue", "2026-02-01T10:00:01Z"),
        _make_jsonl_entry("user", "user", "OK", "2026-02-01T10:00:02Z"),
        _make_jsonl_entry("user", "user", "yes, please", "2026-02-01T10:00:03Z"),
        _make_jsonl_entry("user", "user", "implement", "2026-02-01T10:00:04Z"),
        _make_jsonl_entry("user", "user", "yes implement the form", "2026-02-01T10:00:05Z"),
    ]
    session.write_text("\n".join(lines) + "\n")
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 1
    assert msgs[0]["content"] == "yes implement the form"


def test_extract_handles_malformed_json(tmp_path):
    """Malformed JSON lines are skipped gracefully."""
    session = tmp_path / "session.jsonl"
    session.write_text(
        "not valid json\n"
        + _make_jsonl_entry("user", "user", "good line", "2026-02-01T10:00:00Z")
        + "\n"
    )
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since).messages
    assert len(msgs) == 1


def test_find_project_dirs_with_pattern(tmp_path):
    """Project dirs are filtered by glob pattern."""
    (tmp_path / "foo-project").mkdir()
    (tmp_path / "bar-project").mkdir()
    (tmp_path / "foo-other").mkdir()

    dirs = find_project_dirs(tmp_path, "foo-*")
    names = [d.name for d in dirs]
    assert "foo-project" in names
    assert "foo-other" in names
    assert "bar-project" not in names


def test_find_session_files_filters_by_mtime(tmp_path):
    """Only .jsonl files modified after `since` are returned."""
    since = REFERENCE_NOW - timedelta(days=30)
    _write_session(tmp_path / "old.jsonl", "{}\n", since - timedelta(days=1))
    _write_session(tmp_path / "new.jsonl", "{}\n", since + timedelta(days=1))

    files = find_session_files(tmp_path, since)
    names = [f.name for f in files]
    assert "new.jsonl" in names
    assert "old.jsonl" not in names


def test_cache_key_deterministic():
    """Same params produce same key."""
    k1 = cache_key("/some/path", "*", 30)
    k2 = cache_key("/some/path", "*", 30)
    assert k1 == k2
    assert len(k1) == 16


def test_cache_key_varies_with_params():
    """Different params produce different keys."""
    k1 = cache_key("/some/path", "*", 30)
    k2 = cache_key("/some/path", "*", 7)
    assert k1 != k2


def test_run_extract_end_to_end(tmp_path):
    """Full pipeline: finds projects, extracts messages, writes output files."""
    proj = tmp_path / "my-project"
    proj.mkdir()
    session = proj / "abc123.jsonl"
    lines = [
        _make_jsonl_entry("user", "user", "first prompt", "2026-02-05T10:00:00Z"),
        _make_jsonl_entry("user", "user", "second prompt", "2026-02-06T10:00:00Z"),
        # tool result - should be skipped
        json.dumps({
            "type": "user",
            "message": {
                "role": "user",
                "content": [{"type": "tool_result", "content": "file contents"}],
            },
            "timestamp": "2026-02-06T11:00:00Z",
            "sessionId": "s1",
        }),
    ]
    _write_session(session, "\n".join(lines) + "\n")

    result = run_extract(tmp_path, "*", 30)

    messages_file = result.out_dir / "messages.jsonl"
    assert messages_file.exists()
    msgs = [json.loads(line) for line in messages_file.read_text().strip().split("\n")]
    assert len(msgs) == 2
    assert msgs[0]["content"] == "first prompt"
    assert msgs[1]["content"] == "second prompt"
    # The returned messages are the same messages that the file holds.
    assert result.messages == msgs


def test_run_extract_without_matching_project_writes_empty_messages(tmp_path, isolated_tempdir):
    """No matching project: run_extract returns no messages and still rewrites messages.jsonl."""
    result = run_extract(tmp_path, "no-such-project", 30)

    assert result.messages == []
    assert result.out_dir.parent == isolated_tempdir
    assert (result.out_dir / "messages.jsonl").read_text() == ""


def test_dedup_embeds_unique_texts_only(tmp_path, isolated_tempdir):
    """Dedup logic embeds only unique content_processed, maps back to all messages."""
    proj = tmp_path / "projects" / "my-project"
    proj.mkdir(parents=True)
    session = proj / "abc.jsonl"
    lines = [
        _make_jsonl_entry("user", "user", "look at issue GOV-123", "2026-02-05T10:00:00Z"),
        _make_jsonl_entry("user", "user", "look at issue GOV-456", "2026-02-05T11:00:00Z"),
        _make_jsonl_entry("user", "user", "something different", "2026-02-05T12:00:00Z"),
    ]
    _write_session(session, "\n".join(lines) + "\n")

    embed_calls = []
    embedded_texts = []
    dim = 8

    def mock_embed(messages, model_name):
        embed_calls.append(len(messages))
        embedded_texts.extend(m["content_processed"] for m in messages)
        # Row i is filled with the value i + 1, so each unique text has its own vector.
        return np.repeat(np.arange(1, len(messages) + 1, dtype=float)[:, None], dim, axis=1)

    cluster_inputs = []

    def mock_run_cluster(embeddings, messages, min_cluster_size, min_samples, **kwargs):
        # Verify full_embeddings has same rows as all messages
        assert embeddings.shape[0] == len(messages)
        cluster_inputs.append((embeddings, messages))
        return [{"cluster": 0, "size": len(messages), "keywords": [], "top_messages": []}]

    with (
        patch("main.embed_messages", side_effect=mock_embed),
        patch("main.run_cluster", side_effect=mock_run_cluster),
        patch("main.save_report"),
        patch("main.print_report"),
    ):
        main(["--path", str(tmp_path / "projects"), "--project", "*", "--since", "30"])

    # embed_messages is called once, with unique messages only.
    # "look at issue GOV-123" and "look at issue GOV-456" normalize to the same text,
    # so the three messages give exactly two unique inputs.
    assert embed_calls == [2]
    assert len(set(embedded_texts)) == 2

    # The expanded rows map back to the original prompts, in message order:
    # the two duplicate prompts share vector 1, the distinct prompt gets vector 2.
    assert len(cluster_inputs) == 1
    embeddings, messages = cluster_inputs[0]
    assert [m["content"] for m in messages] == [
        "look at issue GOV-123",
        "look at issue GOV-456",
        "something different",
    ]
    assert embeddings.shape == (3, dim)
    assert embeddings[:, 0].tolist() == [1.0, 1.0, 2.0]
    assert (embeddings == embeddings[:, :1]).all()


def test_main_handles_no_messages_after_filtering(tmp_path):
    """main publishes an empty report when all extracted messages are filtered out."""
    proj = tmp_path / "my-project"
    proj.mkdir()
    session = proj / "empty.jsonl"
    _write_session(
        session, _make_jsonl_entry("user", "user", "yes", "2026-02-05T10:00:00Z") + "\n"
    )

    with (
        patch("main.embed_messages") as mock_embed,
        patch("main.run_cluster") as mock_cluster,
        patch("main.save_report") as mock_save,
        patch("main.print_report") as mock_print,
    ):
        main(["--path", str(tmp_path), "--project", "*", "--since", "30"])

    mock_embed.assert_not_called()
    mock_cluster.assert_not_called()
    # The empty run publishes an empty report instead of keeping a previous one.
    mock_save.assert_called_once()
    assert mock_save.call_args.args[0] == []
    mock_print.assert_not_called()


@pytest.fixture
def isolated_tempdir(tmp_path, monkeypatch):
    """Put the output directories of `main` under `tmp_path`, not in the system temp dir."""
    tempdir = tmp_path / "tmp"
    tempdir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tempdir))
    return tempdir


def _remove_project(projects: Path) -> None:
    """Rename the only project so that the `my-*` pattern matches no project."""
    (projects / "my-project").rename(projects / "other-project")


def _filter_all_prompts(projects: Path) -> None:
    """Replace the session with prompts that the extraction filters out."""
    lines = [
        _make_jsonl_entry("user", "user", "yes", "2026-02-07T10:00:00Z"),
        _make_jsonl_entry("user", "user", "continue", "2026-02-07T10:01:00Z"),
    ]
    _write_session(projects / "my-project" / "abc.jsonl", "\n".join(lines) + "\n")


@pytest.mark.parametrize(
    "make_empty",
    [_remove_project, _filter_all_prompts],
    ids=["no-matching-project", "all-prompts-filtered"],
)
def test_empty_rerun_does_not_report_previous_run(tmp_path, isolated_tempdir, capsys, make_empty):
    """A rerun with identical arguments and no messages must not report the previous run."""
    projects = tmp_path / "projects"
    (projects / "my-project").mkdir(parents=True)
    old_prompts = ["refactor the alpha parser", "review the beta exporter"]
    lines = [
        _make_jsonl_entry("user", "user", old_prompts[0], "2026-02-05T10:00:00Z"),
        _make_jsonl_entry("user", "user", old_prompts[1], "2026-02-06T10:00:00Z"),
    ]
    _write_session(projects / "my-project" / "abc.jsonl", "\n".join(lines) + "\n")
    argv = ["--path", str(projects), "--project", "my-*", "--since", "30"]

    def fake_embed(messages, model_name):
        return np.ones((len(messages), 8))

    def fake_cluster(embeddings, messages, min_cluster_size, min_samples, **kwargs):
        texts = [m["content"] for m in messages]
        return [{"cluster": 0, "size": len(texts), "keywords": [], "top_messages": texts}]

    def run_main():
        # save_report is not mocked: it writes the real clusters.json.
        with (
            patch("main.embed_messages", side_effect=fake_embed) as mock_embed,
            patch("main.run_cluster", side_effect=fake_cluster) as mock_cluster,
            patch("main.print_report") as mock_print,
        ):
            main(argv)
        return mock_embed, mock_cluster, mock_print

    # First run: a real previous run populates every output file.
    mock_embed, mock_cluster, mock_print = run_main()
    assert mock_embed.call_count == 1
    assert mock_cluster.call_count == 1
    assert mock_print.call_count == 1
    [out_dir] = isolated_tempdir.glob("vibe-supervisor-*")
    previous = json.loads((out_dir / "clusters.json").read_text())
    assert previous[0]["top_messages"] == old_prompts
    assert (out_dir / EMBEDDINGS_CACHE_FILE).exists()
    capsys.readouterr()

    # An output directory of an earlier version can also hold the legacy cache files.
    (out_dir / "embeddings.npy").write_bytes(b"legacy")
    (out_dir / "embeddings.meta.json").write_text("{}")

    # Second run with identical arguments: nothing is in scope now.
    make_empty(projects)
    mock_embed, mock_cluster, mock_print = run_main()

    mock_embed.assert_not_called()
    mock_cluster.assert_not_called()
    mock_print.assert_not_called()
    stdout = capsys.readouterr().out
    assert not any(p in stdout for p in old_prompts)

    # The same output directory now describes an empty result, and only that.
    assert list(isolated_tempdir.glob("vibe-supervisor-*")) == [out_dir]
    assert (out_dir / "messages.jsonl").read_text() == ""
    assert json.loads((out_dir / "clusters.json").read_text()) == []
    assert not (out_dir / EMBEDDINGS_CACHE_FILE).exists()
    assert sorted(p.name for p in out_dir.iterdir()) == ["clusters.json", "messages.jsonl"]


# --- Embedding cache: each message must hold the vector of its own text. ---

DIM = 8

ALPHA = "refactor the alpha parser"
BETA = "review the beta exporter"
GAMMA = "document the gamma loader"
# These two prompts normalize to the same text, so they share one vector.
GOV_123 = "look at issue GOV-123"
GOV_456 = "look at issue GOV-456"


def _text_vector(model_name: str, text: str) -> np.ndarray:
    """Derive a vector from the model name and the text only, so a misassignment shows."""
    raw = hashlib.sha256(json.dumps([model_name, text]).encode()).digest()
    return np.frombuffer(raw[:DIM], dtype=np.uint8).astype(np.float32)


def _assert_own_vectors(embeddings, messages, model_name: str = "model-a") -> None:
    """Assert that each message holds the vector of its own normalized text."""
    assert embeddings.shape == (len(messages), DIM)
    for row, msg in zip(embeddings, messages, strict=True):
        np.testing.assert_array_equal(row, _text_vector(model_name, msg["content_processed"]))


class _Pipeline:
    """Run `main` on one project with an embedder that derives each vector from its text.

    `embed_calls` holds the texts of each `embed_messages` call. `run` returns the
    embeddings and the messages that `run_cluster` receives.
    """

    def __init__(self, projects: Path, tempdir: Path):
        self.projects = projects
        self.tempdir = tempdir
        self.embed_calls: list[list[str]] = []

    @property
    def out_dir(self) -> Path:
        [out_dir] = self.tempdir.glob("vibe-supervisor-*")
        return out_dir

    def run(self, prompts: list[str], model_name: str = "model-a"):
        """Write `prompts` as the only session, in this order, and run `main` once."""
        lines = [
            _make_jsonl_entry("user", "user", text, f"2026-02-05T10:{i:02d}:00Z")
            for i, text in enumerate(prompts)
        ]
        _write_session(self.projects / "my-project" / "abc.jsonl", "\n".join(lines) + "\n")
        captured = []

        def fake_embed(messages, model_name):
            texts = [m["content_processed"] for m in messages]
            self.embed_calls.append(texts)
            return np.stack([_text_vector(model_name, t) for t in texts])

        def fake_cluster(embeddings, messages, min_cluster_size, min_samples, **kwargs):
            captured.append((embeddings.copy(), messages))
            return []

        argv = ["--path", str(self.projects), "--project", "*", "--since", "30"]
        with (
            patch("main.embed_messages", side_effect=fake_embed),
            patch("main.run_cluster", side_effect=fake_cluster),
            patch("main.save_report"),
            patch("main.print_report"),
        ):
            main([*argv, "--model", model_name])
        [(embeddings, messages)] = captured
        return embeddings, messages


@pytest.fixture
def pipeline(tmp_path, isolated_tempdir):
    projects = tmp_path / "projects"
    (projects / "my-project").mkdir(parents=True)
    return _Pipeline(projects, isolated_tempdir)


def test_unchanged_rerun_reuses_cached_vectors(pipeline):
    """The same model and the same ordered unique texts reuse the cached vectors."""
    prompts = [GOV_123, ALPHA, GOV_456, BETA]
    first, messages = pipeline.run(prompts)
    second, messages_again = pipeline.run(prompts)

    # One embed call with the three unique texts. The second run is a cache hit.
    assert len(pipeline.embed_calls) == 1
    assert len(pipeline.embed_calls[0]) == 3
    _assert_own_vectors(first, messages)
    _assert_own_vectors(second, messages_again)
    np.testing.assert_array_equal(first, second)
    # The duplicate prompts share one vector. The other prompts have other vectors.
    np.testing.assert_array_equal(second[0], second[2])
    assert len({row.tobytes() for row in second}) == 3


@pytest.mark.parametrize(
    ("first_prompts", "second_prompts"),
    [
        ([ALPHA, BETA], [BETA, GAMMA]),
        ([ALPHA, GOV_123, BETA, GOV_456], [BETA, GOV_456, GAMMA, GOV_123]),
        ([ALPHA, GOV_123, BETA, GOV_456], [BETA, GOV_456, ALPHA, GOV_123]),
    ],
    ids=["replace-alpha-beta-with-beta-gamma", "replace-with-duplicates", "reorder"],
)
def test_changed_texts_get_their_own_vectors(pipeline, first_prompts, second_prompts):
    """The same unique count with other or reordered texts is a miss, not a positional reuse."""
    pipeline.run(first_prompts)
    embeddings, messages = pipeline.run(second_prompts)

    assert len(pipeline.embed_calls) == 2
    _assert_own_vectors(embeddings, messages)


def test_model_change_recomputes_vectors(pipeline):
    """A changed model is a miss, and each message holds the vector of the new model."""
    prompts = [ALPHA, GOV_123, BETA, GOV_456]
    pipeline.run(prompts, model_name="model-a")
    embeddings, messages = pipeline.run(prompts, model_name="model-b")

    assert len(pipeline.embed_calls) == 2
    _assert_own_vectors(embeddings, messages, model_name="model-b")


def test_legacy_cache_without_digest_is_not_used_and_is_removed(pipeline):
    """The earlier two-file cache has no digest. No run reads it, and each run removes it."""
    prompts = [ALPHA, GOV_123, BETA, GOV_456]
    pipeline.run(prompts)
    out_dir = pipeline.out_dir
    (out_dir / EMBEDDINGS_CACHE_FILE).unlink(missing_ok=True)
    # The earlier code accepted this entry: same model, same unique count, same row count.
    # The vectors belong to other texts.
    np.save(out_dir / "embeddings.npy", np.stack([_text_vector("model-a", t) for t in "xyz"]))
    (out_dir / "embeddings.meta.json").write_text(
        json.dumps({"model": "model-a", "unique_count": 3, "shape": [3, DIM]})
    )

    embeddings, messages = pipeline.run(prompts)

    assert len(pipeline.embed_calls) == 2
    _assert_own_vectors(embeddings, messages)
    assert sorted(p.name for p in out_dir.iterdir()) == [EMBEDDINGS_CACHE_FILE, "messages.jsonl"]


def _read_entry(path: Path):
    with np.load(path) as npz:
        return npz["vectors"], json.loads(npz["meta"].item())


def _write_entry(path: Path, **arrays) -> None:
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def _with_meta(change):
    def corrupt(path: Path) -> None:
        vectors, meta = _read_entry(path)
        _write_entry(path, vectors=vectors, meta=np.array(json.dumps(change(meta))))

    return corrupt


def _with_vectors(change):
    def corrupt(path: Path) -> None:
        vectors, meta = _read_entry(path)
        _write_entry(path, vectors=change(vectors), meta=np.array(json.dumps(meta)))

    return corrupt


def _plain_npy_file(path: Path) -> None:
    vectors, _ = _read_entry(path)
    with open(path, "wb") as f:
        np.save(f, vectors)


def _pickled_meta(path: Path) -> None:
    vectors, meta = _read_entry(path)
    _write_entry(path, vectors=vectors, meta=np.array([meta], dtype=object))


def _no_vectors_member(path: Path) -> None:
    _, meta = _read_entry(path)
    _write_entry(path, meta=np.array(json.dumps(meta)))


INVALID_ENTRIES = {
    "empty-file": lambda p: p.write_bytes(b""),
    "truncated-file": lambda p: p.write_bytes(p.read_bytes()[: p.stat().st_size // 2]),
    "garbage-bytes": lambda p: p.write_bytes(b"not a cache entry"),
    "plain-npy-file": _plain_npy_file,
    "meta-is-a-json-list": _with_meta(lambda meta: [meta]),
    "meta-without-digest": _with_meta(
        lambda meta: {k: v for k, v in meta.items() if k != "digest"}
    ),
    "meta-not-json": lambda p: _write_entry(p, vectors=_read_entry(p)[0], meta=np.array("{")),
    "pickled-meta": _pickled_meta,
    "no-vectors-member": _no_vectors_member,
    "too-few-rows": _with_vectors(lambda v: v[:-1]),
    "one-dimensional": _with_vectors(np.ravel),
    "three-dimensional": _with_vectors(lambda v: v[:, :, None]),
    "zero-columns": _with_vectors(lambda v: v[:, :0]),
    "integer-matrix": _with_vectors(lambda v: v.astype(np.int64)),
}


@pytest.mark.parametrize("corrupt", list(INVALID_ENTRIES.values()), ids=list(INVALID_ENTRIES))
def test_invalid_cache_entry_is_rebuilt(pipeline, corrupt):
    """An unreadable or incomplete entry is a miss. The run rebuilds it and does not fail."""
    prompts = [ALPHA, GOV_123, BETA, GOV_456]
    pipeline.run(prompts)
    corrupt(pipeline.out_dir / EMBEDDINGS_CACHE_FILE)

    embeddings, messages = pipeline.run(prompts)
    assert len(pipeline.embed_calls) == 2
    _assert_own_vectors(embeddings, messages)

    # The rebuilt entry is complete: the next run is a hit.
    embeddings, messages = pipeline.run(prompts)
    assert len(pipeline.embed_calls) == 2
    _assert_own_vectors(embeddings, messages)


def test_embeddings_digest_encoding_is_unambiguous():
    """Texts that contain separators, quotes or newlines do not collide with other lists."""
    lists = [["a\nb"], ["a", "b"], ["b", "a"], ["a,b"], ['a","b'], ["ab"], [""], []]
    digests = {embeddings_digest("m", texts) for texts in lists}
    assert len(digests) == len(lists)
    assert embeddings_digest("m", ["a", "b"]) == embeddings_digest("m", ["a", "b"])
    assert embeddings_digest("m", ["a", "b"]) != embeddings_digest("n", ["a", "b"])
    # A lone surrogate can come from a transcript line. It does not make the encoding fail.
    assert embeddings_digest("m", ["\ud800"]) != embeddings_digest("m", ["\ufffd"])


def _fail_while_writing(f, **arrays):
    f.write(b"partial entry")
    raise OSError("disk full")


@pytest.mark.parametrize(
    ("target", "side_effect"),
    [
        ("main.np.savez", _fail_while_writing),
        ("main.os.replace", OSError("rename failed")),
    ],
    ids=["fails-while-writing", "fails-before-rename"],
)
def test_failed_save_keeps_the_previous_complete_entry(tmp_path, target, side_effect):
    """A save that stops before the rename leaves the previous entry and no temporary file."""
    path = tmp_path / EMBEDDINGS_CACHE_FILE
    previous = np.ones((2, DIM), dtype=np.float32)
    save_cached_embeddings(path, previous, "digest-previous", "model-a")

    with patch(target, side_effect=side_effect), pytest.raises(OSError):
        save_cached_embeddings(path, np.zeros((3, DIM)), "digest-next", "model-a")

    np.testing.assert_array_equal(load_cached_embeddings(path, "digest-previous", 2), previous)
    assert load_cached_embeddings(path, "digest-next", 3) is None
    assert [p.name for p in tmp_path.iterdir()] == [EMBEDDINGS_CACHE_FILE]


INVALID_NUMERIC_FLAGS = [
    ("--since", "0"),
    ("--since", "-1"),
    ("--since", "abc"),
    ("--min-cluster-size", "1"),
    ("--min-cluster-size", "0"),
    ("--min-cluster-size", "-3"),
    ("--min-samples", "0"),
    ("--min-samples", "-1"),
    ("--n-components", "1"),
    ("--n-components", "0"),
    ("--n-components", "-2"),
    ("--n-components", "1.5"),
]


@pytest.mark.parametrize(("flag", "value"), INVALID_NUMERIC_FLAGS)
def test_parse_args_rejects_invalid_numeric_value(flag, value, capsys):
    with pytest.raises(SystemExit) as exc_info:
        parse_args([flag, value])

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert f"error: argument {flag}:" in err


def test_parse_args_error_states_minimum(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--min-samples", "0"])

    assert "must be an integer >= 1, got 0" in capsys.readouterr().err


def test_parse_args_accepts_boundary_and_large_values():
    args = parse_args(
        ["--since", "1", "--min-cluster-size", "2", "--min-samples", "1", "--n-components", "2"]
    )
    assert (args.since, args.min_cluster_size, args.min_samples, args.n_components) == (1, 2, 1, 2)

    args = parse_args(
        ["--since", "99999", "--min-cluster-size", "5000", "--min-samples", "5000"]
        + ["--n-components", "512"]
    )
    assert args.since == 99999
    assert args.min_cluster_size == 5000
    assert args.min_samples == 5000
    assert args.n_components == 512


@pytest.mark.parametrize(("flag", "value"), INVALID_NUMERIC_FLAGS)
def test_invalid_numeric_flag_has_no_side_effects(flag, value, isolated_tempdir):
    with (
        patch("main.run_extract") as mock_extract,
        patch("main.embed_messages") as mock_embed,
        pytest.raises(SystemExit) as exc_info,
    ):
        main([flag, value])

    assert exc_info.value.code == 2
    mock_extract.assert_not_called()
    mock_embed.assert_not_called()
    assert list(isolated_tempdir.glob("vibe-supervisor-*")) == []


# --- Invalid records and the canonical UTC timestamp. ---

# The cutoff of a 30-day run with the frozen clock.
CUTOFF = REFERENCE_NOW - timedelta(days=30)

_MISSING = object()


def _entry(message_fields: dict | None = None, **fields) -> bytes:
    """Return one valid user record as a JSON line, with fields changed or removed.

    `message_fields` changes the fields of `message`. The other keywords change the top-level
    fields. The value `_MISSING` removes a field.
    """
    entry = {
        "type": "user",
        "message": {"role": "user", "content": "prompt of a changed record"},
        "timestamp": "2026-02-05T10:00:00Z",
        "sessionId": "s1",
    }
    for target, changes in ((entry["message"], message_fields or {}), (entry, fields)):
        for key, value in changes.items():
            if value is _MISSING:
                del target[key]
            else:
                target[key] = value
    return json.dumps(entry).encode()


def _line(type_: str, role: str, content, timestamp: str) -> bytes:
    return _make_jsonl_entry(type_, role, content, timestamp).encode()


# Each line is one invalid record: bad JSON, a wrong shape, or no usable timestamp.
INVALID_LINES = {
    "not-json": b"not valid json",
    "truncated-json": b'{"type": "user", "message": {"role": "us',
    "not-utf8": b'{"type": "user", "message": {"role": "user", "content": "caf\xe9"}}',
    "deeply-nested-json": b"[" * 100_000 + b"]" * 100_000,
    "array": b"[]",
    "number": b"42",
    "string": b'"user"',
    "null": b"null",
    "type-missing": _entry(type=_MISSING),
    "type-null": _entry(type=None),
    "type-list": _entry(type=["user"]),
    "type-number": _entry(type=1),
    "message-missing": _entry(message=_MISSING),
    "message-null": _entry(message=None),
    "message-string": _entry(message="hello"),
    "message-list": _entry(message=[{"role": "user", "content": "hello"}]),
    "role-missing": _entry({"role": _MISSING}),
    "role-null": _entry({"role": None}),
    "role-list": _entry({"role": ["user"]}),
    "content-missing": _entry({"content": _MISSING}),
    "content-null": _entry({"content": None}),
    "content-number": _entry({"content": 7}),
    "content-object": _entry({"content": {"text": "hello"}}),
    "content-bool": _entry({"content": True}),
    "timestamp-missing": _entry(timestamp=_MISSING),
    "timestamp-null": _entry(timestamp=None),
    "timestamp-epoch-number": _entry(timestamp=1770285600000),
    "timestamp-list": _entry(timestamp=["2026-02-05T10:00:00Z"]),
    "timestamp-empty": _entry(timestamp=""),
    "timestamp-unparseable": _entry(timestamp="yesterday"),
    "timestamp-impossible-date": _entry(timestamp="2026-02-30T10:00:00Z"),
    "timestamp-out-of-range": _entry(timestamp="0001-01-01T00:00:00+01:00"),
}

_TS = "2026-02-05T10:00:00Z"

# Each line is filtered on purpose. It is not an invalid record.
FILTERED_LINES = {
    "blank-line": b"   ",
    "assistant-record": _line("assistant", "assistant", "I'll help", _TS),
    "other-record-type": json.dumps({"type": "summary", "summary": "a summary"}).encode(),
    "other-role": _line("user", "assistant", "text from another role", _TS),
    "tool-result": _line("user", "user", [{"type": "tool_result", "content": "x"}], _TS),
    "text-blocks": _line("user", "user", [{"type": "text", "text": "a prompt in blocks"}], _TS),
    "empty-prompt": _line("user", "user", "   ", _TS),
    "slash-command": _line("user", "user", "<command-name>/clear</command-name>", _TS),
    "boilerplate": _line("user", "user", "Warmup", _TS),
    "affirmative": _line("user", "user", "yes", _TS),
    "before-cutoff": _line("user", "user", "an old prompt", "2026-01-01T10:00:00Z"),
    "tool-result-without-timestamp": _entry(
        {"content": [{"type": "tool_result", "content": "x"}]}, timestamp=_MISSING
    ),
    "affirmative-with-null-timestamp": _entry({"content": "ok"}, timestamp=None),
}


@pytest.mark.parametrize("bad_line", list(INVALID_LINES.values()), ids=list(INVALID_LINES))
def test_invalid_record_is_skipped_and_counted(tmp_path, bad_line):
    """An invalid line is skipped and counted. The lines before and after it are read."""
    session = tmp_path / "session.jsonl"
    before = _line("user", "user", "prompt before", "2026-02-05T09:00:00Z")
    after = _line("user", "user", "prompt after", "2026-02-05T11:00:00Z")
    session.write_bytes(b"\n".join([before, bad_line, after]) + b"\n")

    result = extract_user_messages(session, CUTOFF)

    assert [m["content"] for m in result.messages] == ["prompt before", "prompt after"]
    assert result.invalid_records == 1


@pytest.mark.parametrize("line", list(FILTERED_LINES.values()), ids=list(FILTERED_LINES))
def test_filtered_record_is_not_counted_as_invalid(tmp_path, line):
    """A record that the extraction filters on purpose is not an invalid record."""
    session = tmp_path / "session.jsonl"
    session.write_bytes(line + b"\n" + _line("user", "user", "valid prompt", _TS) + b"\n")

    result = extract_user_messages(session, CUTOFF)

    assert [m["content"] for m in result.messages] == ["valid prompt"]
    assert result.invalid_records == 0


def test_session_id_that_is_not_a_string_becomes_empty(tmp_path):
    """`sessionId` is optional. A missing or non-string value does not drop the prompt."""
    session = tmp_path / "session.jsonl"
    session.write_bytes(_entry(sessionId=["s1"]) + b"\n" + _entry(sessionId=_MISSING) + b"\n")

    result = extract_user_messages(session, CUTOFF)

    assert [m["session_id"] for m in result.messages] == ["", ""]
    assert result.invalid_records == 0


def test_mixed_file_gives_report_with_all_valid_prompts(tmp_path, isolated_tempdir, capsys):
    """A file with all kinds of invalid lines gives a report with all valid prompts.

    The embedder is fake. The extraction, the clustering, and the report are real.
    """
    projects = tmp_path / "projects"
    (projects / "my-project").mkdir(parents=True)
    valid = [
        ("review the beta exporter", "2026-02-02T05:00:00"),
        ("refactor the alpha parser", "2026-02-02T09:00:00+05:00"),
        # Sunday 2026-02-08 (2026-W06) in its offset, Monday 2026-02-09 (2026-W07) in UTC.
        ("document the gamma loader", "2026-02-08T23:30:00-02:00"),
    ]
    valid_lines = [_line("user", "user", text, ts) for text, ts in valid]
    lines = [
        valid_lines[0],
        *INVALID_LINES.values(),
        valid_lines[1],
        *FILTERED_LINES.values(),
        valid_lines[2],
    ]
    session = projects / "my-project" / "abc.jsonl"
    session.write_bytes(b"\n".join(lines) + b"\n")
    _set_mtime(session, REFERENCE_NOW)

    def fake_embed(messages, model_name):
        return np.eye(len(messages), DIM)

    with patch("main.embed_messages", side_effect=fake_embed):
        main(["--path", str(projects), "--project", "*", "--since", "30"])

    assert f"Invalid records skipped: {len(INVALID_LINES)}\n" in capsys.readouterr().out

    [out_dir] = isolated_tempdir.glob("vibe-supervisor-*")
    written = [json.loads(line) for line in (out_dir / "messages.jsonl").read_text().splitlines()]
    # The order is the order of the UTC instants: alpha (04:00Z) is before beta (05:00Z).
    # A sort of the original texts puts beta first.
    assert [(m["content"], m["timestamp"]) for m in written] == [
        ("refactor the alpha parser", "2026-02-02T04:00:00.000000Z"),
        ("review the beta exporter", "2026-02-02T05:00:00.000000Z"),
        ("document the gamma loader", "2026-02-09T01:30:00.000000Z"),
    ]

    report = json.loads((out_dir / "clusters.json").read_text())
    assert sum(c["size"] for c in report) == len(valid)
    reported = sorted(text for c in report for text in c["top_messages"])
    assert reported == sorted(normalize(text) for text, _ in valid)
    weekly = Counter()
    for c in report:
        weekly.update(c["time"]["weekly"])
    assert weekly == {"2026-W06": 2, "2026-W07": 1}


def _write_prompts(path: Path, rows: list[tuple[str, str]]) -> None:
    """Write one session file with one user prompt per (text, timestamp) row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_make_jsonl_entry("user", "user", text, ts) for text, ts in rows]
    _write_session(path, "\n".join(lines) + "\n")


def test_equivalent_offsets_give_one_instant_and_order(tmp_path, isolated_tempdir):
    """One instant in `Z`, `+00:00`, another offset, or no timezone is one UTC value.

    The neighbours are in offsets that put them on the wrong side in a sort of the texts.
    """
    _write_prompts(
        tmp_path / "my-project" / "abc.jsonl",
        [
            ("after", "2026-02-05T05:00:01-05:00"),
            ("same in Z", "2026-02-05T10:00:00Z"),
            ("same in +00:00", "2026-02-05T10:00:00+00:00"),
            ("same in +05:30", "2026-02-05T15:30:00+05:30"),
            ("same without timezone", "2026-02-05T10:00:00"),
            ("before", "2026-02-05T14:59:59+05:00"),
        ],
    )

    result = run_extract(tmp_path, "*", 30)

    # The four equal instants keep the line order: the sort is stable.
    assert [(m["content"], m["timestamp"]) for m in result.messages] == [
        ("before", "2026-02-05T09:59:59.000000Z"),
        ("same in Z", "2026-02-05T10:00:00.000000Z"),
        ("same in +00:00", "2026-02-05T10:00:00.000000Z"),
        ("same in +05:30", "2026-02-05T10:00:00.000000Z"),
        ("same without timezone", "2026-02-05T10:00:00.000000Z"),
        ("after", "2026-02-05T10:00:01.000000Z"),
    ]
    assert result.invalid_records == 0


def test_same_instant_keeps_scan_order(tmp_path, isolated_tempdir):
    """Equal instants keep the scan order: project name, then session file name."""
    _write_prompts(tmp_path / "b-project" / "a.jsonl", [("third", "2026-02-05T11:00:00+01:00")])
    _write_prompts(tmp_path / "a-project" / "z.jsonl", [("second", "2026-02-05T10:00:00")])
    _write_prompts(tmp_path / "a-project" / "b.jsonl", [("first", "2026-02-05T10:00:00Z")])

    first_run = run_extract(tmp_path, "*", 30)
    second_run = run_extract(tmp_path, "*", 30)

    assert [m["content"] for m in first_run.messages] == ["first", "second", "third"]
    assert second_run.messages == first_run.messages


CUTOFF_CASES = {
    "just-before": ("2026-01-16T11:59:59.999999Z", False),
    "exactly-at": ("2026-01-16T12:00:00Z", True),
    "just-after": ("2026-01-16T12:00:00.000001Z", True),
    "just-before-in-offset": ("2026-01-16T06:59:59-05:00", False),
    "exactly-at-in-offset": ("2026-01-16T13:00:00+01:00", True),
    "just-before-without-timezone": ("2026-01-16T11:59:59", False),
    "exactly-at-without-timezone": ("2026-01-16T12:00:00", True),
}


@pytest.mark.parametrize(
    ("timestamp", "kept"), list(CUTOFF_CASES.values()), ids=list(CUTOFF_CASES)
)
def test_cutoff_boundary_is_inclusive(tmp_path, isolated_tempdir, timestamp, kept):
    """The 30-day cutoff is 2026-01-16 12:00 UTC. A prompt exactly at the cutoff is kept."""
    assert CUTOFF == datetime(2026, 1, 16, 12, tzinfo=timezone.utc)
    _write_prompts(tmp_path / "my-project" / "abc.jsonl", [("boundary prompt", timestamp)])

    result = run_extract(tmp_path, "*", 30)

    assert [m["content"] for m in result.messages] == (["boundary prompt"] if kept else [])
    # A prompt before the cutoff is filtered on purpose. It is not an invalid record.
    assert result.invalid_records == 0
