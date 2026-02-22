"""Cluster embeddings with HDBSCAN and extract per-cluster keywords via TF-IDF."""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity


def reduce_embeddings(embeddings: np.ndarray, n_components: int = 15) -> np.ndarray:
    """Reduce dimensionality with UMAP before clustering."""
    n_samples, n_features = embeddings.shape
    # UMAP spectral init is unstable for very small datasets; skip reduction there.
    if n_samples < 4:
        return embeddings

    effective_components = min(n_components, n_features, n_samples - 2)
    if effective_components < 2:
        return embeddings

    from umap import UMAP

    reducer = UMAP(
        n_components=effective_components,
        n_neighbors=min(15, n_samples - 1),
        metric="cosine",
        random_state=42,
    )
    return reducer.fit_transform(embeddings)


def cluster_embeddings(
    embeddings: np.ndarray,
    min_cluster_size: int = 10,
    min_samples: int | None = None,
) -> np.ndarray:
    """Run HDBSCAN on embedding vectors. Returns label array (-1 = noise)."""
    kwargs = {
        "min_cluster_size": min_cluster_size,
        "metric": "euclidean",
        "cluster_selection_method": "leaf",
    }
    if min_samples is not None:
        kwargs["min_samples"] = min_samples
    hdb = HDBSCAN(**kwargs)
    return hdb.fit_predict(embeddings)


def cluster_keywords(texts: list[str], top_n: int = 10) -> list[str]:
    """Extract top TF-IDF keywords from a list of texts."""
    if not texts:
        return []
    vec = TfidfVectorizer(stop_words="english", max_features=1000)
    try:
        tfidf = vec.fit_transform(texts)
    except ValueError:
        # All tokens were stop words or empty
        return []
    mean_scores = np.asarray(tfidf.mean(axis=0)).flatten()
    terms = vec.get_feature_names_out()
    top_indices = mean_scores.argsort()[::-1][:top_n]
    return [terms[i] for i in top_indices]


def top_messages_for_cluster(
    embeddings: np.ndarray, indices: list[int], messages: list[dict], top_n: int = 10
) -> list[dict]:
    """Return the top_n messages closest to the cluster centroid."""
    cluster_vecs = embeddings[indices]
    centroid = cluster_vecs.mean(axis=0, keepdims=True)
    dists = cosine_distances(centroid, cluster_vecs).flatten()
    ranked = np.argsort(dists)[:top_n]
    return [messages[indices[r]] for r in ranked]


def time_distribution(messages: list[dict], indices: list[int]) -> dict:
    """Compute temporal distribution for a cluster's messages."""
    dates = []
    for i in indices:
        ts = messages[i].get("timestamp", "")
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            dates.append(dt.date())
        except (ValueError, AttributeError):
            continue

    if not dates:
        return {"first": None, "last": None, "days_active": 0, "weekly": {}}

    dates.sort()
    first = dates[0]
    last = dates[-1]

    # Count messages per ISO week (YYYY-Www)
    weekly = Counter()
    for d in dates:
        iso = d.isocalendar()
        weekly[f"{iso[0]}-W{iso[1]:02d}"] += 1

    return {
        "first": first.isoformat(),
        "last": last.isoformat(),
        "days_active": (last - first).days + 1,
        "weekly": dict(sorted(weekly.items())),
    }


def group_by_week(messages: list[dict], indices: list[int]) -> dict[str, list[int]]:
    """Group message indices by ISO week string (YYYY-Www)."""
    weeks: dict[str, list[int]] = {}
    for i in indices:
        ts = messages[i].get("timestamp", "")
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            continue
        iso = dt.date().isocalendar()
        week_key = f"{iso[0]}-W{iso[1]:02d}"
        weeks.setdefault(week_key, []).append(i)
    return weeks


def rolling_persistence(
    embeddings: np.ndarray,
    messages: list[dict],
    global_labels: np.ndarray,
    min_cluster_size: int = 10,
    min_samples: int | None = None,
    threshold: float = 0.7,
) -> dict[int, dict]:
    """Run per-week clustering and match to global clusters.

    Returns a dict mapping global cluster label to persistence info:
        {"matched_weeks": int, "total_weeks": int, "score": float, "label": str}
    """
    all_indices = list(range(len(messages)))
    weeks = group_by_week(messages, all_indices)

    # Compute global cluster centroids (skip noise label -1)
    global_cluster_ids = sorted(set(global_labels) - {-1})
    if not global_cluster_ids:
        return {}

    global_centroids = {}
    for cid in global_cluster_ids:
        mask = global_labels == cid
        global_centroids[cid] = embeddings[mask].mean(axis=0)

    centroid_matrix = np.array([global_centroids[cid] for cid in global_cluster_ids])

    # Track which global clusters are matched in each week
    matched: dict[int, set[str]] = {cid: set() for cid in global_cluster_ids}
    clusterable_weeks: set[str] = set()

    window_min_cluster_size = max(3, min_cluster_size // 2)

    for week_key, week_indices in weeks.items():
        if len(week_indices) < window_min_cluster_size:
            continue
        clusterable_weeks.add(week_key)

        week_embeddings = embeddings[week_indices]
        week_min_samples = min_samples
        if week_min_samples is not None and week_min_samples >= len(week_indices):
            week_min_samples = max(1, len(week_indices) - 1)
        week_labels = cluster_embeddings(
            week_embeddings,
            min_cluster_size=window_min_cluster_size,
            min_samples=week_min_samples,
        )

        week_cluster_ids = sorted(set(week_labels) - {-1})
        for wc in week_cluster_ids:
            mask = week_labels == wc
            week_centroid = week_embeddings[mask].mean(axis=0, keepdims=True)
            sims = cosine_similarity(week_centroid, centroid_matrix).flatten()
            best_idx = int(np.argmax(sims))
            if sims[best_idx] >= threshold:
                matched[global_cluster_ids[best_idx]].add(week_key)

    total_weeks = len(clusterable_weeks)
    result = {}
    for cid in global_cluster_ids:
        n_matched = len(matched[cid])
        score = n_matched / total_weeks if total_weeks > 0 else 0.0
        if score <= 0.2:
            label = "one-off"
        elif score <= 0.7:
            label = "recurring"
        else:
            label = "sustained"
        result[cid] = {
            "matched_weeks": n_matched,
            "total_weeks": total_weeks,
            "score": round(score, 2),
            "label": label,
        }
    return result


def build_cluster_report(
    embeddings: np.ndarray,
    messages: list[dict],
    labels: np.ndarray,
    persistence: dict[int, dict] | None = None,
) -> list[dict]:
    """Build a report with keywords and top messages for each cluster."""
    unique_labels = sorted(set(labels))
    clusters = []
    for label in unique_labels:
        indices = [i for i, lb in enumerate(labels) if lb == label]
        texts = [messages[i]["content_processed"] for i in indices]
        top_msgs = top_messages_for_cluster(embeddings, indices, messages)
        keywords = cluster_keywords(texts)
        time_dist = time_distribution(messages, indices)
        # Deduplicate top messages by content_processed, preserving order
        seen = set()
        unique_top = []
        for m in top_msgs:
            text = m["content_processed"]
            if text not in seen:
                seen.add(text)
                unique_top.append(text)
        entry = {
            "cluster": int(label),
            "size": len(indices),
            "keywords": keywords,
            "time": time_dist,
            "top_messages": unique_top,
        }
        if persistence and label in persistence:
            entry["persistence"] = persistence[label]
        clusters.append(entry)
    return clusters


def run_cluster(
    embeddings: np.ndarray,
    messages: list[dict],
    min_cluster_size: int = 10,
    min_samples: int | None = None,
    n_components: int = 15,
) -> list[dict]:
    """Full clustering pipeline. Returns cluster report and prints summary."""
    n_messages = len(messages)
    if n_messages < 2:
        print("Not enough messages to cluster (<2); marking all messages as noise.")
        labels = np.full(n_messages, -1, dtype=int)
        return build_cluster_report(embeddings, messages, labels, persistence={})

    effective_min_cluster_size = max(2, min(min_cluster_size, n_messages))
    if effective_min_cluster_size != min_cluster_size:
        print(
            "Adjusting min_cluster_size "
            f"{min_cluster_size} → {effective_min_cluster_size} for {n_messages} messages."
        )

    effective_min_samples = min_samples
    if effective_min_samples is not None and effective_min_samples >= n_messages:
        effective_min_samples = max(1, n_messages - 1)
        print(
            "Adjusting min_samples "
            f"{min_samples} → {effective_min_samples} for {n_messages} messages."
        )

    print(f"Reducing {embeddings.shape[1]}d → {n_components}d with UMAP...")
    reduced = reduce_embeddings(embeddings, n_components=n_components)

    print(
        f"Clustering {n_messages} messages "
        f"(min_cluster_size={effective_min_cluster_size})..."
    )
    labels = cluster_embeddings(
        reduced,
        min_cluster_size=effective_min_cluster_size,
        min_samples=effective_min_samples,
    )

    n_clusters = len(set(labels) - {-1})
    n_noise = int((labels == -1).sum())
    print(f"Clusters: {n_clusters}, noise: {n_noise}")

    persistence = rolling_persistence(
        reduced, messages, labels,
        min_cluster_size=effective_min_cluster_size,
        min_samples=effective_min_samples,
    )

    report = build_cluster_report(embeddings, messages, labels, persistence=persistence)
    return report


def save_report(report: list[dict], out_dir: Path):
    """Save cluster report as JSON."""
    out_file = out_dir / "clusters.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved: {out_file}")



def print_report(report: list[dict]):
    """Print cluster report to stdout."""
    for c in report:
        label = c["cluster"]
        if label == -1:
            header = f"Noise ({c['size']} messages)"
        else:
            header = f"Cluster {label} ({c['size']} messages)"
        print(f"\n{'=' * 60}")
        print(header)
        print(f"Keywords: {', '.join(c['keywords'])}")

        p = c.get("persistence")
        if p:
            print(
                f"Persistence: {p['matched_weeks']}/{p['total_weeks']} weeks "
                f"({p['score']:.2f}) — {p['label']}"
            )

        print("Top messages:")
        for i, msg in enumerate(c["top_messages"], 1):
            oneline = msg.replace("\n", "\\n")
            truncated = oneline[:120] + "..." if len(oneline) > 120 else oneline
            print(f"  {i}. {truncated}")
