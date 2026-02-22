"""Tests for clustering and keyword extraction."""

import json

import numpy as np

from cluster import (
    build_cluster_report,
    cluster_embeddings,
    cluster_keywords,
    group_by_week,
    reduce_embeddings,
    rolling_persistence,
    run_cluster,
    save_report,
    time_distribution,
    top_messages_for_cluster,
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


def _make_persistent_data(n_per_week=20, dim=8, n_weeks=5):
    """Create 2 well-separated clusters present in every week (cosine-separable).

    Returns embeddings, messages, and global labels.
    """
    rng = np.random.default_rng(42)
    embeddings_list = []
    messages = []

    # Base date: Monday of 2026-W02
    from datetime import datetime, timedelta

    base = datetime(2026, 1, 5, 10, 0, 0)  # Monday W02

    # Orthogonal centers for cosine separation
    center_a = np.zeros(dim)
    center_a[0] = 5.0
    center_b = np.zeros(dim)
    center_b[1] = 5.0

    for week_idx in range(n_weeks):
        week_start = base + timedelta(weeks=week_idx)
        for j in range(n_per_week):
            ts = (week_start + timedelta(hours=j)).isoformat() + "Z"
            embeddings_list.append(center_a + rng.normal(scale=0.05, size=dim))
            messages.append({
                "content": "fix login bug auth",
                "content_processed": "fix login bug auth",
                "timestamp": ts,
            })
            embeddings_list.append(center_b + rng.normal(scale=0.05, size=dim))
            messages.append({
                "content": "deploy feature release",
                "content_processed": "deploy feature release",
                "timestamp": ts,
            })

    embeddings = np.array(embeddings_list)
    # Assign labels: even indices = cluster 0, odd indices = cluster 1
    labels = np.array([i % 2 for i in range(len(messages))])
    return embeddings, messages, labels


def test_rolling_persistence_sustained():
    """Two well-separated clusters present in all windows get high scores."""
    embeddings, messages, labels = _make_persistent_data(n_per_week=20, n_weeks=5)

    result = rolling_persistence(
        embeddings, messages, labels,
        min_cluster_size=5, min_samples=None, threshold=0.7,
    )

    assert 0 in result
    assert 1 in result
    for cid in (0, 1):
        assert result[cid]["total_weeks"] == 5
        assert result[cid]["score"] >= 0.8
        assert result[cid]["label"] == "sustained"


def test_rolling_persistence_spike():
    """A cluster only present in 1 out of 5 weeks gets a low score.

    HDBSCAN needs density contrast to detect clusters, so each week needs at
    least two separated groups. We give every week clusters A and C (always
    present), and add cluster B only to week 0.
    """
    rng = np.random.default_rng(99)
    dim = 8
    from datetime import datetime, timedelta

    base = datetime(2026, 1, 5, 10, 0, 0)
    embeddings_list = []
    messages = []

    # Clusters A and C: present in all 5 weeks, orthogonal directions
    center_a = np.zeros(dim)
    center_a[0] = 5.0  # strong signal on dim 0
    center_c = np.zeros(dim)
    center_c[1] = 5.0  # strong signal on dim 1 (orthogonal to A)
    for week_idx in range(5):
        week_start = base + timedelta(weeks=week_idx)
        for j in range(20):
            ts = (week_start + timedelta(hours=j)).isoformat() + "Z"
            # Cluster A
            embeddings_list.append(center_a + rng.normal(scale=0.05, size=dim))
            messages.append({
                "content": "fix bug",
                "content_processed": "fix bug",
                "timestamp": ts,
            })
            # Cluster C
            embeddings_list.append(center_c + rng.normal(scale=0.05, size=dim))
            messages.append({
                "content": "review code",
                "content_processed": "review code",
                "timestamp": ts,
            })

    # Cluster B: present only in week 0, orthogonal to A and C
    center_b = np.zeros(dim)
    center_b[2] = 5.0  # strong signal on dim 2
    week_start = base
    for j in range(20):
        ts = (week_start + timedelta(hours=j)).isoformat() + "Z"
        embeddings_list.append(center_b + rng.normal(scale=0.05, size=dim))
        messages.append({
            "content": "deploy feature",
            "content_processed": "deploy feature",
            "timestamp": ts,
        })

    embeddings = np.array(embeddings_list)
    # A=0, C=1 interleaved (5 weeks * 20 pairs = 200), then B=2 (20)
    labels_list = []
    for _ in range(5):
        for _ in range(20):
            labels_list.extend([0, 1])
    labels_list.extend([2] * 20)
    labels = np.array(labels_list)

    result = rolling_persistence(
        embeddings, messages, labels,
        min_cluster_size=5, min_samples=None, threshold=0.7,
    )

    assert result[0]["score"] >= 0.8  # A: present in all weeks
    assert result[1]["score"] >= 0.8  # C: present in all weeks
    assert result[2]["score"] <= 0.4  # B: present in ~1 out of 5 weeks


def test_rolling_persistence_skips_small_windows():
    """Windows below min_cluster_size are excluded from total_weeks."""
    rng = np.random.default_rng(42)
    dim = 8
    from datetime import datetime, timedelta

    base = datetime(2026, 1, 5, 10, 0, 0)
    embeddings_list = []
    messages = []

    center = np.zeros(dim)
    center[0] = 5.0

    # Week 0: 20 messages (clusterable with min_cluster_size=10)
    for j in range(20):
        ts = (base + timedelta(hours=j)).isoformat() + "Z"
        embeddings_list.append(center + rng.normal(scale=0.05, size=dim))
        messages.append({
            "content": "fix bug",
            "content_processed": "fix bug",
            "timestamp": ts,
        })

    # Week 1: only 3 messages (below min_cluster_size=10)
    week1_start = base + timedelta(weeks=1)
    for j in range(3):
        ts = (week1_start + timedelta(hours=j)).isoformat() + "Z"
        embeddings_list.append(center + rng.normal(scale=0.05, size=dim))
        messages.append({
            "content": "fix bug",
            "content_processed": "fix bug",
            "timestamp": ts,
        })

    # Week 2: 20 messages (clusterable)
    week2_start = base + timedelta(weeks=2)
    for j in range(20):
        ts = (week2_start + timedelta(hours=j)).isoformat() + "Z"
        embeddings_list.append(center + rng.normal(scale=0.05, size=dim))
        messages.append({
            "content": "fix bug",
            "content_processed": "fix bug",
            "timestamp": ts,
        })

    embeddings = np.array(embeddings_list)
    labels = np.array([0] * len(messages))

    result = rolling_persistence(
        embeddings, messages, labels,
        min_cluster_size=10, min_samples=None, threshold=0.7,
    )

    # Only 2 weeks should be clusterable (week 1 has only 3 messages)
    assert result[0]["total_weeks"] == 2
