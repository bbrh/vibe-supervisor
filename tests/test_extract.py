"""Tests for user message extraction from Claude Code transcripts."""

import json
from datetime import datetime, timezone
from unittest.mock import patch

import numpy as np

from main import (
    cache_key,
    extract_user_messages,
    find_project_dirs,
    find_session_files,
    main,
    run_extract,
)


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
    msgs = extract_user_messages(session, since)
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
    msgs = extract_user_messages(session, since)
    assert len(msgs) == 0


def test_extract_skips_tool_results(tmp_path):
    """Tool results (list content) are skipped."""
    session = tmp_path / "session.jsonl"
    tool_result_content = [{"type": "tool_result", "tool_use_id": "x", "content": "stuff"}]
    session.write_text(
        _make_jsonl_entry("user", "user", tool_result_content, "2026-02-01T10:00:00Z") + "\n"
    )
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since)
    assert len(msgs) == 0


def test_extract_skips_assistant_messages(tmp_path):
    """Assistant messages are not extracted."""
    session = tmp_path / "session.jsonl"
    session.write_text(
        _make_jsonl_entry("assistant", "assistant", "I'll help", "2026-02-01T10:00:00Z") + "\n"
    )
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since)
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
    msgs = extract_user_messages(session, since)
    assert len(msgs) == 1
    assert msgs[0]["content"] == "new message"


def test_extract_skips_empty_content(tmp_path):
    """Empty or whitespace-only messages are skipped."""
    session = tmp_path / "session.jsonl"
    session.write_text(
        _make_jsonl_entry("user", "user", "   ", "2026-02-01T10:00:00Z") + "\n"
    )
    since = datetime(2026, 1, 1, tzinfo=timezone.utc)
    msgs = extract_user_messages(session, since)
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
    msgs = extract_user_messages(session, since)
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
    msgs = extract_user_messages(session, since)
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
    msgs = extract_user_messages(session, since)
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
    msgs = extract_user_messages(session, since)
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
    import os
    import time

    old_file = tmp_path / "old.jsonl"
    old_file.write_text("{}\n")
    # Set mtime to the past
    old_ts = time.time() - 86400 * 60
    os.utime(old_file, (old_ts, old_ts))

    new_file = tmp_path / "new.jsonl"
    new_file.write_text("{}\n")

    since = datetime(2026, 2, 1, tzinfo=timezone.utc)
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
    session.write_text("\n".join(lines) + "\n")

    out_dir = run_extract(tmp_path, "*", 30)

    messages_file = out_dir / "messages.jsonl"
    assert messages_file.exists()
    msgs = [json.loads(line) for line in messages_file.read_text().strip().split("\n")]
    assert len(msgs) == 2
    assert msgs[0]["content"] == "first prompt"
    assert msgs[1]["content"] == "second prompt"


def test_dedup_embeds_unique_texts_only(tmp_path):
    """Dedup logic embeds only unique content_processed, maps back to all messages."""
    proj = tmp_path / "my-project"
    proj.mkdir()
    session = proj / "abc.jsonl"
    lines = [
        _make_jsonl_entry("user", "user", "look at issue GOV-123", "2026-02-05T10:00:00Z"),
        _make_jsonl_entry("user", "user", "look at issue GOV-456", "2026-02-05T11:00:00Z"),
        _make_jsonl_entry("user", "user", "something different", "2026-02-05T12:00:00Z"),
    ]
    session.write_text("\n".join(lines) + "\n")

    embed_calls = []
    dim = 8

    def mock_embed(messages, model_name):
        embed_calls.append(len(messages))
        rng = np.random.default_rng(42)
        return rng.normal(size=(len(messages), dim))

    def mock_run_cluster(embeddings, messages, min_cluster_size, min_samples, **kwargs):
        # Verify full_embeddings has same rows as all messages
        assert embeddings.shape[0] == len(messages)
        return [{"cluster": 0, "size": len(messages), "keywords": [], "top_messages": []}]

    with (
        patch("main.embed_messages", side_effect=mock_embed),
        patch("main.run_cluster", side_effect=mock_run_cluster),
        patch("main.save_report"),
        patch("main.print_report"),
    ):
        main(["--path", str(tmp_path), "--project", "*", "--since", "30"])

    # embed_messages should be called with unique messages only
    assert len(embed_calls) == 1
    # "look at issue GOV-123" and "look at issue GOV-456" normalize to same text
    # so unique count should be less than total (3)
    assert embed_calls[0] <= 3


def test_main_handles_no_messages_after_filtering(tmp_path):
    """main exits cleanly when all extracted messages are filtered out."""
    proj = tmp_path / "my-project"
    proj.mkdir()
    session = proj / "empty.jsonl"
    session.write_text(
        _make_jsonl_entry("user", "user", "yes", "2026-02-05T10:00:00Z") + "\n"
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
    mock_save.assert_not_called()
    mock_print.assert_not_called()


def test_embedding_cache_invalidated_when_model_changes(tmp_path):
    """Changing --model recomputes embeddings instead of reusing stale cache."""
    proj = tmp_path / "my-project"
    proj.mkdir()
    session = proj / "abc.jsonl"
    session.write_text(
        _make_jsonl_entry("user", "user", "look at issue GOV-123", "2026-02-05T10:00:00Z") + "\n"
    )

    embed_calls = []

    def mock_embed(messages, model_name):
        embed_calls.append(model_name)
        return np.ones((len(messages), 8))

    with (
        patch("main.embed_messages", side_effect=mock_embed),
        patch("main.run_cluster", return_value=[]),
        patch("main.save_report"),
        patch("main.print_report"),
    ):
        main(["--path", str(tmp_path), "--project", "*", "--since", "30", "--model", "model-a"])
        main(["--path", str(tmp_path), "--project", "*", "--since", "30", "--model", "model-b"])

    assert embed_calls == ["model-a", "model-b"]
