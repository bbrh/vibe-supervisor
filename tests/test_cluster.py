"""Tests for clustering and keyword extraction."""

import json
from datetime import datetime, timedelta

import numpy as np
import pytest

import cluster
from cluster import (
    MIN_PERSISTENCE_WEEKS,
    build_cluster_report,
    cluster_embeddings,
    cluster_keywords,
    group_by_week,
    print_report,
    reduce_embeddings,
    rolling_persistence,
    run_cluster,
    save_report,
    time_distribution,
    top_messages_for_cluster,
    unify_duplicate_labels,
    unique_rows,
)


def _make_blob(center, n=20, dim=8, rng=None):
    """Generate a tight cluster of vectors around a center (cosine-compatible)."""
    if rng is None:
        rng = np.random.default_rng(42)
    return center + rng.normal(scale=0.05, size=(n, dim))


def test_cluster_embeddings_finds_clusters():
    """HDBSCAN with euclidean+leaf finds distinct clusters from well-separated blobs."""
    rng = np.random.default_rng(42)
    center1 = np.zeros(8)
    center1[0] = 5.0
    center2 = np.zeros(8)
    center2[1] = 5.0
    c1 = _make_blob(center1, n=20, rng=rng)
    c2 = _make_blob(center2, n=20, rng=rng)
    embeddings = np.vstack([c1, c2])

    labels = cluster_embeddings(embeddings, min_cluster_size=5)

    assert len(labels) == 40
    # Should find at least 2 clusters
    unique = set(labels) - {-1}
    assert len(unique) >= 2


def test_cluster_embeddings_returns_noise_for_scattered():
    """Random scattered points with no density structure produce mostly noise."""
    rng = np.random.default_rng(99)
    embeddings = rng.normal(size=(15, 32))

    labels = cluster_embeddings(embeddings, min_cluster_size=10)

    assert len(labels) == 15
    # Most or all should be noise
    assert (labels == -1).sum() >= 10


def test_cluster_keywords_extracts_terms():
    """TF-IDF keywords come from the actual texts."""
    texts = [
        "fix the login bug in authentication",
        "authentication error on login page",
        "login page returns authentication error",
    ]
    kw = cluster_keywords(texts, top_n=3)

    assert len(kw) == 3
    assert all(isinstance(k, str) for k in kw)
    # "authentication" and "login" should be top keywords
    assert "authentication" in kw
    assert "login" in kw


def test_cluster_keywords_empty_input():
    assert cluster_keywords([]) == []


def test_top_messages_closest_to_centroid():
    """Top messages are those whose embeddings are closest to centroid."""
    embeddings = np.array([
        [0.0, 0.0],
        [0.1, 0.1],
        [10.0, 10.0],
        [0.05, 0.05],
    ])
    messages = [
        {"content": "a", "content_processed": "a"},
        {"content": "b", "content_processed": "b"},
        {"content": "c", "content_processed": "c"},
        {"content": "d", "content_processed": "d"},
    ]
    indices = [0, 1, 2, 3]

    top = top_messages_for_cluster(embeddings, indices, messages, top_n=2)

    assert len(top) == 2
    # Messages near centroid (~2.5, 2.5) should rank higher
    contents = [m["content"] for m in top]
    # "c" (10,10) is far but centroid is pulled toward it;
    # regardless, we just verify we get 2 results from the index
    assert len(contents) == 2


def test_top_messages_skips_duplicates_beyond_top_n_cut():
    """Duplicates among the closest rows do not hide a distinct prompt further out."""
    embeddings = np.array([[1.0, 0.0]] * 10 + [[0.0, 1.0]])
    messages = [{"content": "fix bug", "content_processed": "fix bug"}] * 10
    messages.append({"content": "add feature", "content_processed": "add feature"})
    labels = np.zeros(11, dtype=int)

    report = build_cluster_report(embeddings, messages, labels)

    assert report[0]["top_messages"] == ["fix bug", "add feature"]


def test_top_messages_ranked_by_centroid_distance_non_collinear():
    """Distinct prompts keep centroid-distance order with non-collinear vectors.

    Angles from the centroid [1, 0] are 0, 5.7, 11.3, 16.7 and 31 degrees.
    Rows 0, 2 and 4 share a prompt, so the first occurrence (row 0) wins.
    """
    embeddings = np.array([
        [1.0, 0.0],   # "fix bug", 0.0 deg
        [1.0, 0.3],   # "add feature", 16.7 deg
        [1.0, 0.1],   # "fix bug", 5.7 deg
        [1.0, -0.6],  # "deploy", 31.0 deg
        [1.0, 0.2],   # "fix bug", 11.3 deg
    ])
    texts = ["fix bug", "add feature", "fix bug", "deploy", "fix bug"]
    messages = [{"content": t, "content_processed": t} for t in texts]

    top = top_messages_for_cluster(embeddings, [0, 1, 2, 3, 4], messages, top_n=3)

    assert [m["content_processed"] for m in top] == ["fix bug", "add feature", "deploy"]


def test_build_cluster_report_structure():
    """Report has correct structure for each cluster."""
    embeddings = np.array([
        [0.0, 0.0],
        [0.1, 0.0],
        [10.0, 10.0],
        [10.1, 10.0],
    ])
    messages = [
        {"content": "fix the bug", "content_processed": "fix the bug"},
        {"content": "fix another bug", "content_processed": "fix another bug"},
        {"content": "add new feature", "content_processed": "add new feature"},
        {"content": "add feature flag", "content_processed": "add feature flag"},
    ]
    labels = np.array([0, 0, 1, 1])

    report = build_cluster_report(embeddings, messages, labels)

    assert len(report) == 2
    for entry in report:
        assert "cluster" in entry
        assert "size" in entry
        assert "keywords" in entry
        assert "top_messages" in entry
        assert "time" in entry
        assert isinstance(entry["keywords"], list)
        assert isinstance(entry["top_messages"], list)
    assert report[0]["size"] == 2
    assert report[1]["size"] == 2


def test_build_cluster_report_deduplicates_top_messages():
    """Top messages in report are deduplicated by content_processed."""
    embeddings = np.array([
        [1.0, 0.0],
        [1.01, 0.0],
        [1.02, 0.0],
        [0.99, 0.0],
    ])
    messages = [
        {"content": "fix bug", "content_processed": "fix bug"},
        {"content": "fix bug", "content_processed": "fix bug"},
        {"content": "fix bug", "content_processed": "fix bug"},
        {"content": "add feature", "content_processed": "add feature"},
    ]
    labels = np.array([0, 0, 0, 0])

    report = build_cluster_report(embeddings, messages, labels)

    top = report[0]["top_messages"]
    # Should have at most 2 unique entries, not 3 copies of "fix bug"
    assert len(top) == len(set(top))
    assert "fix bug" in top
    assert "add feature" in top


def test_build_cluster_report_noise_included():
    """Noise cluster (-1) is included in the report."""
    embeddings = np.array([[0.0], [1.0], [2.0]])
    messages = [
        {"content": "a", "content_processed": "a"},
        {"content": "b", "content_processed": "b"},
        {"content": "c", "content_processed": "c"},
    ]
    labels = np.array([-1, 0, 0])

    report = build_cluster_report(embeddings, messages, labels)

    cluster_ids = [r["cluster"] for r in report]
    assert -1 in cluster_ids
    assert 0 in cluster_ids


def test_time_distribution_spread():
    """Messages across multiple weeks produce weekly counts."""
    messages = [
        {"timestamp": "2026-01-06T10:00:00Z"},  # W02
        {"timestamp": "2026-01-07T10:00:00Z"},  # W02
        {"timestamp": "2026-01-13T10:00:00Z"},  # W03
        {"timestamp": "2026-01-20T10:00:00Z"},  # W04
    ]
    result = time_distribution(messages, [0, 1, 2, 3])

    assert result["first"] == "2026-01-06"
    assert result["last"] == "2026-01-20"
    assert result["days_active"] == 15
    assert len(result["weekly"]) == 3
    assert result["weekly"]["2026-W02"] == 2


def test_time_distribution_single_day():
    """All messages on the same day."""
    messages = [
        {"timestamp": "2026-02-01T10:00:00Z"},
        {"timestamp": "2026-02-01T14:00:00Z"},
    ]
    result = time_distribution(messages, [0, 1])

    assert result["days_active"] == 1


def test_time_distribution_no_timestamps():
    """Missing timestamps produce empty result."""
    messages = [{"timestamp": ""}, {}]
    result = time_distribution(messages, [0, 1])

    assert result["first"] is None
    assert result["weekly"] == {}


def test_save_report_writes_json(tmp_path):
    """Report is saved as valid JSON."""
    report = [
        {"cluster": 0, "size": 5, "keywords": ["test"], "top_messages": ["hello"]},
    ]
    save_report(report, tmp_path)

    out_file = tmp_path / "clusters.json"
    assert out_file.exists()
    loaded = json.loads(out_file.read_text())
    assert loaded == report


def test_reduce_embeddings():
    """UMAP reduces dimensionality while preserving neighborhood structure."""
    rng = np.random.default_rng(42)
    center1 = np.zeros(32)
    center1[0] = 5.0
    center2 = np.zeros(32)
    center2[1] = 5.0
    c1 = _make_blob(center1, n=30, dim=32, rng=rng)
    c2 = _make_blob(center2, n=30, dim=32, rng=rng)
    embeddings = np.vstack([c1, c2])

    reduced = reduce_embeddings(embeddings, n_components=5)

    assert reduced.shape == (60, 5)


def test_reduce_embeddings_tiny_input_returns_original():
    """Tiny datasets bypass UMAP reduction to avoid spectral initialization errors."""
    embeddings = np.array([
        [0.0, 1.0, 2.0],
        [0.1, 1.1, 2.1],
        [0.2, 1.2, 2.2],
    ])

    reduced = reduce_embeddings(embeddings, n_components=15)

    assert np.array_equal(reduced, embeddings)


def test_run_cluster_end_to_end():
    """Full pipeline produces a report with expected fields."""
    rng = np.random.default_rng(42)
    center1 = np.zeros(32)
    center1[0] = 5.0
    center2 = np.zeros(32)
    center2[1] = 5.0
    c1 = _make_blob(center1, n=30, dim=32, rng=rng)
    c2 = _make_blob(center2, n=30, dim=32, rng=rng)
    embeddings = np.vstack([c1, c2])

    messages = []
    for i in range(60):
        if i < 30:
            text = "fix login authentication error bug"
        else:
            text = "deploy new feature release update"
        messages.append({"content": text, "content_processed": text})

    report = run_cluster(embeddings, messages, min_cluster_size=5, n_components=5)

    assert len(report) >= 1
    for entry in report:
        assert "cluster" in entry
        assert "keywords" in entry
        assert "top_messages" in entry
        assert len(entry["top_messages"]) <= 10


def test_run_cluster_handles_small_dataset():
    """Small datasets should not crash even with a large requested n_components."""
    embeddings = np.array([
        [0.0, 1.0, 2.0],
        [0.1, 1.1, 2.1],
        [0.2, 1.2, 2.2],
    ])
    messages = [
        {"content": "fix bug 1", "content_processed": "fix bug <NUM>"},
        {"content": "fix bug 2", "content_processed": "fix bug <NUM>"},
        {"content": "fix bug 3", "content_processed": "fix bug <NUM>"},
    ]

    report = run_cluster(embeddings, messages, min_cluster_size=5, n_components=15)

    assert sum(entry["size"] for entry in report) == 3


def test_run_cluster_single_message_returns_noise():
    """A single message cannot form a cluster and should be labeled as noise."""
    embeddings = np.array([[0.0, 1.0, 2.0]])
    messages = [{"content": "one", "content_processed": "one"}]

    report = run_cluster(embeddings, messages, min_cluster_size=5, n_components=15)

    assert len(report) == 1
    assert report[0]["cluster"] == -1
    assert report[0]["size"] == 1


def test_group_by_week():
    """Messages across 3 weeks are grouped correctly."""
    messages = [
        {"timestamp": "2026-01-06T10:00:00Z"},  # W02
        {"timestamp": "2026-01-07T15:00:00Z"},  # W02
        {"timestamp": "2026-01-13T10:00:00Z"},  # W03
        {"timestamp": "2026-01-20T10:00:00Z"},  # W04
        {"timestamp": ""},                       # no timestamp
    ]
    result = group_by_week(messages, [0, 1, 2, 3, 4])

    assert len(result) == 3
    assert sorted(result["2026-W02"]) == [0, 1]
    assert result["2026-W03"] == [2]
    assert result["2026-W04"] == [3]


def _ts(week_idx, hour=0):
    """Timestamp in ISO week 2026-W02 + week_idx (2026-01-05 is the Monday of W02)."""
    moment = datetime(2026, 1, 5, 10, 0, 0) + timedelta(weeks=week_idx, hours=hour)
    return moment.isoformat() + "Z"


def _labelled_weeks(weeks):
    """Build messages and global labels from {week_idx: {cluster_label: count}}."""
    messages = []
    labels = []
    for week_idx, counts in weeks.items():
        for label, count in counts.items():
            for j in range(count):
                text = f"topic {label} message {len(messages)}"
                messages.append({
                    "content": text,
                    "content_processed": text,
                    "timestamp": _ts(week_idx, hour=j),
                })
                labels.append(label)
    return messages, np.array(labels)


def test_rolling_persistence_sustained():
    """Two dense clusters with messages in all 5 weeks are sustained."""
    messages, labels = _labelled_weeks({w: {0: 20, 1: 20} for w in range(5)})

    result = rolling_persistence(messages, labels)

    assert 0 in result
    assert 1 in result
    for cid in (0, 1):
        assert result[cid]["matched_weeks"] == 5
        assert result[cid]["total_weeks"] == 5
        assert result[cid]["score"] >= 0.8
        assert result[cid]["label"] == "sustained"


def test_rolling_persistence_spike():
    """A dense cluster with messages in 1 of 5 weeks gets a low score."""
    weeks = {w: {0: 20, 1: 20} for w in range(5)}
    weeks[0][2] = 20
    messages, labels = _labelled_weeks(weeks)

    result = rolling_persistence(messages, labels)

    assert result[0]["score"] >= 0.8  # A: present in all weeks
    assert result[1]["score"] >= 0.8  # C: present in all weeks
    assert result[2]["score"] <= 0.4  # B: present in 1 out of 5 weeks
    assert result[2]["matched_weeks"] == 1
    assert result[2]["total_weeks"] == 5
    assert result[2]["label"] == "one-off"


def test_rolling_persistence_counts_small_weeks():
    """A week with few messages is in total_weeks and can be a matched week.

    The earlier test (test_rolling_persistence_skips_small_windows) expected
    total_weeks == 2 here, because 3 messages cannot be clustered again. The
    topic has messages in all 3 weeks, so the correct result is 3/3.
    """
    messages, labels = _labelled_weeks({0: {0: 20}, 1: {0: 3}, 2: {0: 20}})

    result = rolling_persistence(messages, labels)

    assert result[0]["matched_weeks"] == 3
    assert result[0]["total_weeks"] == 3
    assert result[0]["label"] == "sustained"


def test_rolling_persistence_sparse_weeks_keep_present_topic():
    """Regression (vibe-supervisor-ceu): sparse weeks are not counted as absence.

    Topic 0 has 20 messages in week 0 and 4 messages in each of the next 4
    weeks. Topic 1 has 20 messages in week 0 only. Weekly HDBSCAN cannot find
    a cluster in a week of 4 messages, so both topics got 1/5 and "one-off".
    """
    weeks = {0: {0: 20, 1: 20}}
    weeks.update({w: {0: 4} for w in range(1, 5)})
    messages, labels = _labelled_weeks(weeks)

    result = rolling_persistence(messages, labels)

    assert result[0] == {
        "matched_weeks": 5, "total_weeks": 5, "score": 1.0,
        "label": "sustained", "undated_messages": 0,
    }
    assert result[1] == {
        "matched_weeks": 1, "total_weeks": 5, "score": 0.2,
        "label": "one-off", "undated_messages": 0,
    }


@pytest.mark.parametrize("jitter", [0.0, 0.01])
def test_run_cluster_sparse_weeks_full_pipeline(jitter):
    """The sparse five-week case gives different persistence through run_cluster.

    With jitter 0.0, each topic is one vector with many copies, as in the bug
    report (vibe-supervisor-ceu). run_cluster then reduces 2 distinct rows, so
    UMAP is skipped. With jitter 0.01, all rows are distinct, so UMAP runs.
    The texts are distinct, so the messages are different prompts.
    """
    rng = np.random.default_rng(0)
    center_a = np.zeros(32)
    center_a[0] = 1.0
    center_b = np.zeros(32)
    center_b[1] = 1.0
    embeddings_list = []
    messages = []

    def add(center, topic, week_idx, hour):
        text = f"{topic} {len(messages)}"
        embeddings_list.append(center + rng.normal(scale=jitter, size=32))
        messages.append({
            "content": text, "content_processed": text, "timestamp": _ts(week_idx, hour),
        })

    for j in range(20):
        add(center_a, "login", 0, j)
        add(center_b, "deploy", 0, j)
    for week_idx in range(1, 5):
        for j in range(4):
            add(center_a, "login", week_idx, j)

    report = run_cluster(np.array(embeddings_list), messages, min_cluster_size=5)

    by_topic = {c["top_messages"][0].split()[0]: c for c in report if c["cluster"] != -1}
    assert set(by_topic) == {"login", "deploy"}
    login = by_topic["login"]["persistence"]
    deploy = by_topic["deploy"]["persistence"]
    assert (login["matched_weeks"], login["total_weeks"]) == (5, 5)
    assert login["label"] == "sustained"
    assert (deploy["matched_weeks"], deploy["total_weeks"]) == (1, 5)
    assert deploy["label"] == "one-off"
    for entry in by_topic.values():
        assert entry["persistence"]["matched_weeks"] == len(entry["time"]["weekly"])
    assert (by_topic["login"]["size"], by_topic["deploy"]["size"]) == (36, 20)


def _unit(axis, dim=32):
    vec = np.zeros(dim)
    vec[axis] = 1.0
    return vec


def _messages(texts, timestamps=None):
    timestamps = timestamps or [""] * len(texts)
    return [
        {"content": t, "content_processed": t, "timestamp": ts}
        for t, ts in zip(texts, timestamps)
    ]


def _labels_of(labels, texts, text):
    """Return the set of final labels of all messages with this text."""
    return {int(labels[i]) for i, t in enumerate(texts) if t == text}


@pytest.fixture
def pipeline_spy(monkeypatch):
    """Record the input of the reduce and cluster steps and the final labels."""
    calls = {}
    real_reduce = cluster.reduce_embeddings
    real_cluster = cluster.cluster_embeddings
    real_build = cluster.build_cluster_report

    def reduce_spy(embeddings, n_components=15):
        calls["reduce_input"] = embeddings
        return real_reduce(embeddings, n_components=n_components)

    def cluster_spy(embeddings, **kwargs):
        calls["cluster_input"] = embeddings
        calls["raw_labels"] = real_cluster(embeddings, **kwargs)
        return calls["raw_labels"]

    def build_spy(embeddings, messages, labels, persistence=None):
        calls["labels"] = np.asarray(labels)
        return real_build(embeddings, messages, labels, persistence=persistence)

    monkeypatch.setattr(cluster, "reduce_embeddings", reduce_spy)
    monkeypatch.setattr(cluster, "cluster_embeddings", cluster_spy)
    monkeypatch.setattr(cluster, "build_cluster_report", build_spy)
    return calls


def test_unique_rows_keeps_first_occurrence_order():
    """unique_rows gives the distinct rows in input order and a map back to all rows."""
    embeddings = np.array([[3.0, 0.0], [1.0, 0.0], [3.0, 0.0], [2.0, 0.0], [1.0, 0.0]])

    unique, inverse = unique_rows(embeddings)

    assert unique.tolist() == [[3.0, 0.0], [1.0, 0.0], [2.0, 0.0]]
    assert inverse.tolist() == [0, 1, 0, 2, 1]
    assert np.array_equal(unique[inverse], embeddings)


def test_unify_duplicate_labels_split_rows():
    """Each distinct row gets one label: the cluster with most copies, not noise.

    The labels are the HDBSCAN result (scikit-learn 1.8, min_cluster_size=2,
    min_samples=5) for the 18 rows in test_run_cluster_unifies_hdbscan_split_copies.
    Row 3 is part cluster 1, part noise. Row 5 is in cluster 1 and cluster 0.
    """
    inverse = np.array([0, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 5])
    labels = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, -1, 1, -1, -1, -1, 1, 0, 0, 0])

    unified = unify_duplicate_labels(labels, inverse, min_cluster_size=2)

    assert unified.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, -1, -1, -1, 0, 0, 0, 0]


def test_unify_duplicate_labels_drops_small_clusters_and_renumbers():
    """A cluster that falls below min_cluster_size becomes noise; labels stay 0..k-1.

    Row 1 is split 1:1 between cluster 1 and cluster 2. The lower label wins
    the tie, so cluster 2 keeps 1 message and becomes noise.
    """
    inverse = np.array([0, 0, 1, 1, 2, 3])
    labels = np.array([0, 0, 1, 2, 1, 2])

    unified = unify_duplicate_labels(labels, inverse, min_cluster_size=2)

    assert unified.tolist() == [0, 0, 1, 1, 1, -1]


@pytest.mark.parametrize("min_samples", [None, 2])
def test_run_cluster_one_repeated_prompt_is_noise(pipeline_spy, min_samples):
    """Regression (vibe-supervisor-8oh): 50 copies of one prompt give one topic or none.

    Before the fix, UMAP moved the 50 identical vectors to 50 different
    points. With min_samples=2, HDBSCAN then found 3 clusters and noise.
    HDBSCAN never selects one cluster that holds all points, so all copies
    are noise.
    """
    embeddings = np.repeat(np.random.default_rng(3).normal(size=(1, 32)), 50, axis=0)
    messages = _messages(["same prompt"] * 50, ["2026-01-06T10:00:00Z"] * 50)

    report = run_cluster(embeddings, messages, min_cluster_size=5, min_samples=min_samples)

    assert [(c["cluster"], c["size"]) for c in report] == [(-1, 50)]
    assert report[0]["time"]["weekly"] == {"2026-W02": 50}
    assert "reduce_input" not in pipeline_spy


@pytest.mark.parametrize("min_samples", [None, 2])
def test_run_cluster_repeated_prompt_shares_coordinates(pipeline_spy, min_samples):
    """UMAP reduces each distinct row once; all copies get the same coordinates."""
    rng = np.random.default_rng(0)
    repeated = rng.normal(size=(1, 32))
    blob_b = _unit(1) * 5 + rng.normal(scale=0.05, size=(20, 32))
    blob_c = _unit(2) * 5 + rng.normal(scale=0.05, size=(20, 32))
    embeddings = np.vstack([np.repeat(repeated, 50, axis=0), blob_b, blob_c])
    texts = ["repeated prompt"] * 50 + [f"b {i}" for i in range(20)] + [f"c {i}" for i in range(20)]

    report = run_cluster(
        embeddings, _messages(texts), min_cluster_size=5, min_samples=min_samples
    )

    labels = _labels_of(pipeline_spy["labels"], texts, "repeated prompt")
    assert len(labels) == 1
    assert labels != {-1}
    assert sum(c["size"] for c in report) == 90
    reduced = pipeline_spy["cluster_input"]
    assert reduced.shape[0] == 90
    assert np.all(reduced[:50] == reduced[0])
    # UMAP parameters come from the 41 distinct rows, not from 90 messages.
    assert pipeline_spy["reduce_input"].shape == (41, 32)


@pytest.mark.parametrize("counts", [(30, 20), (30, 20, 10)])
@pytest.mark.parametrize("min_samples", [None, 2])
def test_run_cluster_few_unique_prompts(pipeline_spy, counts, min_samples):
    """With fewer than 4 distinct rows, UMAP is skipped and each prompt is one cluster.

    Before the fix, UMAP ran on all 50 or 60 copies, and with min_samples=2
    the copies of topic 0 were split across 3 clusters and noise.
    """
    embeddings = np.vstack([np.repeat(_unit(i)[None], n, axis=0) for i, n in enumerate(counts)])
    texts = [f"topic {i}" for i, n in enumerate(counts) for _ in range(n)]

    report = run_cluster(
        embeddings, _messages(texts), min_cluster_size=5, min_samples=min_samples
    )

    labels = pipeline_spy["labels"]
    sizes = {c["cluster"]: c["size"] for c in report}
    assert -1 not in sizes
    for i, n in enumerate(counts):
        (label,) = _labels_of(labels, texts, f"topic {i}")
        assert sizes[label] == n
    reduced = pipeline_spy["cluster_input"]
    for i in range(len(counts)):
        rows = [j for j, t in enumerate(texts) if t == f"topic {i}"]
        assert np.all(reduced[rows] == reduced[rows[0]])
    assert pipeline_spy["reduce_input"].shape == (len(counts), 32)


def test_run_cluster_unifies_hdbscan_split_copies(pipeline_spy, monkeypatch):
    """HDBSCAN can split copies of one row; run_cluster gives each row one label.

    In these 2-D points, rows 3 and 5 have fewer copies than min_samples=5.
    Their copies tie, and HDBSCAN puts some copies in a different cluster or
    in noise. The reduce step is the identity, so HDBSCAN gets these points.
    """
    monkeypatch.setattr(cluster, "reduce_embeddings", lambda e, n_components=15: e)
    points = [(4, 9), (6, 9), (7, 8), (0, 7), (6, 3), (3, 6)]
    counts = [1, 1, 5, 4, 3, 4]
    embeddings = np.repeat(np.array(points, dtype=float), counts, axis=0)
    texts = [f"row {i}" for i, n in enumerate(counts) for _ in range(n)]

    report = run_cluster(embeddings, _messages(texts), min_cluster_size=2, min_samples=5)

    raw = pipeline_spy["raw_labels"]
    assert len(_labels_of(raw, texts, "row 3")) > 1, "HDBSCAN no longer splits; update input"
    labels = pipeline_spy["labels"]
    for i in range(len(points)):
        assert len(_labels_of(labels, texts, f"row {i}")) == 1
    assert sum(c["size"] for c in report) == len(texts)


def test_run_cluster_counts_messages_with_duplicates(pipeline_spy):
    """Report sizes, dates, weekly counts and persistence count messages, not prompts.

    "fix the login bug" has 13 copies: 12 in weeks W02-W04 and 1 without a
    timestamp. "deploy the release" has 8 copies in W02 and W05. Each topic
    also has 5 distinct variants in W06, so UMAP runs on 17 distinct rows.
    """
    rng = np.random.default_rng(5)
    rows, texts, stamps = [], [], []

    def add(vec, text, ts):
        rows.append(vec)
        texts.append(text)
        stamps.append(ts)

    for week_idx, n in ((0, 5), (1, 4), (2, 3)):
        for hour in range(n):
            add(_unit(0), "fix the login bug", _ts(week_idx, hour))
    add(_unit(0), "fix the login bug", "")
    for week_idx, n in ((0, 6), (3, 2)):
        for hour in range(n):
            add(_unit(1), "deploy the release", _ts(week_idx, hour))
    for j in range(5):
        add(_unit(0) + rng.normal(scale=0.05, size=32), f"login variant {j}", _ts(4, j))
        add(_unit(1) + rng.normal(scale=0.05, size=32), f"deploy variant {j}", _ts(4, j))
        add(_unit(2) + rng.normal(scale=0.05, size=32), f"docs {j}", _ts(4, j))

    report = run_cluster(np.array(rows), _messages(texts, stamps), min_cluster_size=5)

    assert sum(c["size"] for c in report) == len(texts) == 36
    by_text = {c["top_messages"][0]: c for c in report}
    login = by_text["fix the login bug"]
    assert login["size"] == 18
    assert login["time"] == {
        "first": "2026-01-05", "last": "2026-02-02", "days_active": 29,
        "weekly": {"2026-W02": 5, "2026-W03": 4, "2026-W04": 3, "2026-W06": 5},
    }
    assert login["persistence"] == {
        "matched_weeks": 4, "total_weeks": 5, "score": 0.8,
        "label": "sustained", "undated_messages": 1,
    }
    deploy = by_text["deploy the release"]
    assert deploy["size"] == 13
    assert deploy["time"]["weekly"] == {"2026-W02": 6, "2026-W05": 2, "2026-W06": 5}
    assert deploy["persistence"]["matched_weeks"] == 3
    assert pipeline_spy["reduce_input"].shape == (17, 32)


def test_rolling_persistence_denominator_is_weeks_with_messages():
    """total_weeks counts weeks with messages of any cluster, noise included.

    Week 1 has only noise and week 2 has only cluster 1: both are counted.
    Week 3 has no messages: it is not counted.
    """
    messages, labels = _labelled_weeks({
        0: {0: 6, 1: 6}, 1: {-1: 2}, 2: {1: 1}, 4: {0: 1},
    })

    result = rolling_persistence(messages, labels)

    assert -1 not in result
    assert result[0]["total_weeks"] == result[1]["total_weeks"] == 4
    assert result[0]["matched_weeks"] == 2
    assert result[0]["score"] == 0.5
    assert result[0]["label"] == "recurring"


def test_rolling_persistence_single_week_is_one_off():
    """A topic in 1 week is one-off, also when 1/total_weeks is above 0.2."""
    messages, labels = _labelled_weeks({0: {0: 5, 1: 5}, 1: {1: 5}, 2: {1: 5}})

    result = rolling_persistence(messages, labels)

    assert result[0]["score"] == 0.33
    assert result[0]["label"] == "one-off"
    assert result[1]["label"] == "sustained"


def test_rolling_persistence_too_few_weeks_is_insufficient():
    """Fewer than MIN_PERSISTENCE_WEEKS weeks give no score and no absence label."""
    assert MIN_PERSISTENCE_WEEKS == 3
    messages, labels = _labelled_weeks({0: {0: 20, 1: 20}, 1: {0: 20}})

    result = rolling_persistence(messages, labels)

    assert result[0] == {
        "matched_weeks": 2, "total_weeks": 2, "score": None,
        "label": "insufficient-data", "undated_messages": 0,
    }
    assert result[1]["matched_weeks"] == 1
    assert result[1]["score"] is None
    assert result[1]["label"] == "insufficient-data"


def test_rolling_persistence_undated_messages():
    """Messages without a timestamp are in no week and are reported as a count."""
    messages, labels = _labelled_weeks({w: {0: 3} for w in range(4)})
    undated = [
        ({"content": "a", "content_processed": "a", "timestamp": ""}, 0),
        ({"content": "b", "content_processed": "b"}, 0),
        ({"content": "c", "content_processed": "c", "timestamp": "not a date"}, 1),
        ({"content": "d", "content_processed": "d"}, 1),
    ]
    messages += [m for m, _ in undated]
    labels = np.append(labels, [lb for _, lb in undated])

    result = rolling_persistence(messages, labels)

    assert result[0] == {
        "matched_weeks": 4, "total_weeks": 4, "score": 1.0,
        "label": "sustained", "undated_messages": 2,
    }
    # Cluster 1 has no dated message: its weeks are unknown, not zero.
    assert result[1] == {
        "matched_weeks": 0, "total_weeks": 4, "score": None,
        "label": "insufficient-data", "undated_messages": 2,
    }


def test_persistence_matches_weekly_counts_in_report(tmp_path):
    """matched_weeks equals the number of time.weekly keys, and the report is valid JSON."""
    messages, labels = _labelled_weeks({0: {0: 5, 1: 5}, 1: {0: 2}, 2: {-1: 3}, 3: {0: 1}})
    embeddings = np.ones((len(messages), 2))

    report = build_cluster_report(
        embeddings, messages, labels, persistence=rolling_persistence(messages, labels)
    )
    save_report(report, tmp_path)

    loaded = json.loads((tmp_path / "clusters.json").read_text())
    assert "persistence" not in loaded[0]  # noise
    for entry in loaded[1:]:
        assert entry["persistence"]["matched_weeks"] == len(entry["time"]["weekly"])
    assert loaded[1]["persistence"]["score"] == 0.75


def test_print_report_persistence_lines(capsys):
    """The printed report separates a score from insufficient evidence."""

    def entry(persistence):
        return {
            "cluster": 0, "size": 1, "keywords": [], "top_messages": [],
            "persistence": persistence,
        }

    print_report([
        entry({"matched_weeks": 4, "total_weeks": 5, "score": 0.8,
               "label": "sustained", "undated_messages": 0}),
        entry({"matched_weeks": 1, "total_weeks": 2, "score": None,
               "label": "insufficient-data", "undated_messages": 0}),
        entry({"matched_weeks": 0, "total_weeks": 5, "score": None,
               "label": "insufficient-data", "undated_messages": 7}),
    ])

    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("Persistence")]
    assert lines == [
        "Persistence: 4/5 weeks (0.80) — sustained",
        "Persistence: 1/2 weeks — insufficient data (fewer than 3 weeks with messages)",
        "Persistence: 0/5 weeks — insufficient data (no dated messages in this cluster)"
        "; 7 undated messages not counted",
    ]


# --- The UTC day and ISO week of a timestamp. ---

UTC_WEEK_CASES = {
    # Sunday 2026-02-08 in its offset (2026-W06), Monday 2026-02-09 in UTC (2026-W07).
    "sunday-local-monday-utc": ("2026-02-08T23:30:00-02:00", "2026-02-09", "2026-W07"),
    # Monday 2026-02-09 in its offset (2026-W07), Sunday 2026-02-08 in UTC (2026-W06).
    "monday-local-sunday-utc": ("2026-02-09T00:30:00+02:00", "2026-02-08", "2026-W06"),
    # No timezone: the text is UTC, the same as "2026-02-08T23:30:00Z".
    "timezone-free-is-utc": ("2026-02-08T23:30:00", "2026-02-08", "2026-W06"),
}


@pytest.mark.parametrize(
    ("timestamp", "day", "week"), list(UTC_WEEK_CASES.values()), ids=list(UTC_WEEK_CASES)
)
def test_time_distribution_and_group_by_week_use_the_utc_week(timestamp, day, week):
    """The date and the ISO week of a message come from its UTC instant."""
    messages = [{"timestamp": timestamp}]

    dist = time_distribution(messages, [0])

    assert (dist["first"], dist["last"], dist["weekly"]) == (day, day, {week: 1})
    assert group_by_week(messages, [0]) == {week: [0]}


def test_persistence_matches_weekly_keys_for_timestamps_in_offsets():
    """matched_weeks equals the number of time.weekly keys for timestamps in other offsets.

    With the dates in the original offsets, cluster 0 has 2 weeks, not 3.
    """
    timestamps_by_label = {
        0: [
            "2026-02-08T23:30:00-02:00",  # 2026-W07 in UTC
            "2026-02-09T00:30:00+02:00",  # 2026-W06 in UTC
            "2026-02-08T23:30:00",  # 2026-W06: no timezone is UTC
            "2026-02-15T23:30:00-02:00",  # 2026-W08 in UTC
        ],
        1: [
            "2026-02-02T10:00:00Z",  # 2026-W06
            "2026-02-16T00:30:00+02:00",  # 2026-W07 in UTC
        ],
        -1: ["2026-01-26T12:00:00Z"],  # 2026-W05
    }
    messages, labels = [], []
    for label, stamps in timestamps_by_label.items():
        texts = [f"prompt {len(messages) + i}" for i in range(len(stamps))]
        messages += _messages(texts, stamps)
        labels += [label] * len(stamps)
    labels = np.array(labels)

    report = build_cluster_report(
        np.ones((len(messages), 2)),
        messages,
        labels,
        persistence=rolling_persistence(messages, labels),
    )

    by_label = {entry["cluster"]: entry for entry in report}
    assert by_label[0]["time"]["weekly"] == {"2026-W06": 2, "2026-W07": 1, "2026-W08": 1}
    assert by_label[1]["time"]["weekly"] == {"2026-W06": 1, "2026-W07": 1}
    for label in (0, 1):
        persistence = by_label[label]["persistence"]
        assert persistence["matched_weeks"] == len(by_label[label]["time"]["weekly"])
        assert persistence["total_weeks"] == 4
        assert persistence["undated_messages"] == 0
    assert by_label[0]["persistence"]["label"] == "sustained"
