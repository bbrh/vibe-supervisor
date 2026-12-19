"""Cluster embeddings with HDBSCAN and extract per-cluster keywords via TF-IDF."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances

from timestamps import iso_week_key, utc_day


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


def unique_rows(embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the distinct rows in first-occurrence order and the inverse map.

    Rows are equal when all their values are equal. unique[inverse] is equal
    to embeddings, with one inverse entry for each input row.
    """
    _, first, inverse = np.unique(embeddings, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return embeddings[first[order]], rank[inverse.reshape(-1)]


def unify_duplicate_labels(
    labels: np.ndarray, inverse: np.ndarray, min_cluster_size: int
) -> np.ndarray:
    """Give all copies of one distinct row the same cluster label.

    HDBSCAN can split identical points when a row has fewer copies than
    min_samples. The copies then tie in mutual reachability, and the tie is
    broken in an arbitrary order. A split row goes to the cluster that has
    most of its copies (the lower label wins a tie). The row is noise only if
    no copy is in a cluster. A cluster that falls below min_cluster_size
    because of this change becomes noise. Labels are then numbered from 0.
    """
    labels = np.asarray(labels).copy()
    n_groups = int(inverse.max()) + 1
    lowest = np.full(n_groups, np.iinfo(labels.dtype).max, dtype=labels.dtype)
    np.minimum.at(lowest, inverse, labels)
    highest = np.full(n_groups, -1, dtype=labels.dtype)
    np.maximum.at(highest, inverse, labels)
    split_groups = np.flatnonzero(lowest != highest)
    if split_groups.size == 0:
        return labels

    for group in split_groups:
        members = inverse == group
        copies = labels[members]
        values, counts = np.unique(copies[copies != -1], return_counts=True)
        labels[members] = values[np.argmax(counts)]

    ids, sizes = np.unique(labels[labels != -1], return_counts=True)
    unified = np.full_like(labels, -1)
    for new_id, old_id in enumerate(ids[sizes >= min_cluster_size]):
        unified[labels == old_id] = new_id
    return unified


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
    """Return up to top_n messages closest to the cluster centroid.

    Messages are distinct by content_processed. The first occurrence in
    centroid-distance order wins. The ranking walks the whole cluster until
    top_n distinct messages are found.
    """
    cluster_vecs = embeddings[indices]
    centroid = cluster_vecs.mean(axis=0, keepdims=True)
    dists = cosine_distances(centroid, cluster_vecs).flatten()
    ranked = np.argsort(dists, kind="stable")

    seen: set[str] = set()
    top: list[dict] = []
    for r in ranked:
        msg = messages[indices[r]]
        text = msg["content_processed"]
        if text in seen:
            continue
        seen.add(text)
        top.append(msg)
        if len(top) == top_n:
            break
    return top


def time_distribution(messages: list[dict], indices: list[int]) -> dict:
    """Compute temporal distribution for a cluster's messages.

    The dates and the ISO weeks are UTC. `timestamps.utc_day` reads each timestamp, the same
    as in `group_by_week`. A message without a usable timestamp is not counted.
    """
    dates = []
    for i in indices:
        day = utc_day(messages[i].get("timestamp"))
        if day is not None:
            dates.append(day)

    if not dates:
        return {"first": None, "last": None, "days_active": 0, "weekly": {}}

    dates.sort()
    first = dates[0]
    last = dates[-1]

    # Count messages per ISO week (YYYY-Www)
    weekly = Counter(iso_week_key(d) for d in dates)

    return {
        "first": first.isoformat(),
        "last": last.isoformat(),
        "days_active": (last - first).days + 1,
        "weekly": dict(sorted(weekly.items())),
    }


def group_by_week(messages: list[dict], indices: list[int]) -> dict[str, list[int]]:
    """Group message indices by UTC ISO week string (YYYY-Www).

    `timestamps.utc_day` reads each timestamp, the same as in `time_distribution`. A message
    without a usable timestamp is in no week.
    """
    weeks: dict[str, list[int]] = {}
    for i in indices:
        day = utc_day(messages[i].get("timestamp"))
        if day is None:
            continue
        weeks.setdefault(iso_week_key(day), []).append(i)
    return weeks


MIN_PERSISTENCE_WEEKS = 3
INSUFFICIENT_DATA = "insufficient-data"


def rolling_persistence(messages: list[dict], global_labels: np.ndarray) -> dict[int, dict]:
    """Measure in how many ISO weeks each global cluster has messages.

    The function uses the global cluster labels. It does not cluster again.
    The function gets the week of each message from group_by_week.

    Returns a dict that maps each global cluster label (not noise) to:
        {"matched_weeks": int, "total_weeks": int, "score": float | None,
         "label": str, "undated_messages": int}

    Definitions:
      - matched_weeks (numerator): the number of ISO weeks that contain one or
        more messages of the cluster. It is equal to the number of keys in
        the cluster's time.weekly.
      - total_weeks (denominator): the number of ISO weeks that contain one or
        more dated messages of any cluster, noise included. It is the same
        for all clusters. A week without messages is not counted, because
        that week gives no data about any topic. The size of a week does not
        change the count.
      - score: matched_weeks / total_weeks, rounded to 2 decimals.
      - label: "one-off" if matched_weeks is 1 or score <= 0.2, "recurring"
        if score <= 0.7, else "sustained".
      - undated_messages: the number of messages of the cluster without a
        timestamp that group_by_week can read. These messages are in no week.
        They do not change matched_weeks or total_weeks.

    Insufficient evidence: score is None and label is "insufficient-data" if
    total_weeks < MIN_PERSISTENCE_WEEKS, or if the cluster has no dated
    message (matched_weeks is 0). This result does not mean that the topic
    is absent.
    """
    labels = np.asarray(global_labels)
    cluster_ids = sorted({int(lb) for lb in labels.tolist()} - {-1})
    if not cluster_ids:
        return {}

    weeks = group_by_week(messages, list(range(len(messages))))
    total_weeks = len(weeks)

    matched_weeks = Counter()
    dated_messages = Counter()
    for week_indices in weeks.values():
        week_counts = Counter(int(labels[i]) for i in week_indices)
        for cid, count in week_counts.items():
            matched_weeks[cid] += 1
            dated_messages[cid] += count

    result = {}
    for cid in cluster_ids:
        n_matched = matched_weeks[cid]
        if total_weeks < MIN_PERSISTENCE_WEEKS or n_matched == 0:
            score = None
            label = INSUFFICIENT_DATA
        else:
            score = n_matched / total_weeks
            if n_matched == 1 or score <= 0.2:
                label = "one-off"
            elif score <= 0.7:
                label = "recurring"
            else:
                label = "sustained"
            score = round(score, 2)
        result[cid] = {
            "matched_weeks": n_matched,
            "total_weeks": total_weeks,
            "score": score,
            "label": label,
            "undated_messages": int((labels == cid).sum()) - dated_messages[cid],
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
        entry = {
            "cluster": int(label),
            "size": len(indices),
            "keywords": keywords,
            "time": time_dist,
            "top_messages": [m["content_processed"] for m in top_msgs],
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
    """Full clustering pipeline. Returns cluster report and prints summary.

    embeddings has one row for each message. Identical rows (copies of one
    prompt) are reduced once, so all copies get the same coordinates. UMAP
    parameters come from the number of distinct rows. HDBSCAN then clusters
    one row for each message, so the frequency of a prompt adds to density,
    and min_cluster_size and min_samples count messages.
    """
    n_messages = len(messages)
    if n_messages < 2:
        print("Not enough messages to cluster (<2); marking all messages as noise.")
        labels = np.full(n_messages, -1, dtype=int)
        return build_cluster_report(embeddings, messages, labels, persistence={})

    unique, inverse = unique_rows(embeddings)
    n_unique = unique.shape[0]
    if n_unique < 2:
        # HDBSCAN never selects one cluster that holds all points.
        print(
            f"All {n_messages} messages have the same embedding; "
            "marking all messages as noise."
        )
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

    print(
        f"Reducing {n_unique} unique vectors "
        f"{embeddings.shape[1]}d → {n_components}d with UMAP..."
    )
    reduced = reduce_embeddings(unique, n_components=n_components)[inverse]

    print(
        f"Clustering {n_messages} messages "
        f"(min_cluster_size={effective_min_cluster_size})..."
    )
    labels = cluster_embeddings(
        reduced,
        min_cluster_size=effective_min_cluster_size,
        min_samples=effective_min_samples,
    )
    labels = unify_duplicate_labels(labels, inverse, effective_min_cluster_size)

    n_clusters = len(set(labels) - {-1})
    n_noise = int((labels == -1).sum())
    print(f"Clusters: {n_clusters}, noise: {n_noise}")

    persistence = rolling_persistence(messages, labels)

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
            weeks = f"{p['matched_weeks']}/{p['total_weeks']} weeks"
            if p["score"] is None:
                if p["total_weeks"] < MIN_PERSISTENCE_WEEKS:
                    reason = f"fewer than {MIN_PERSISTENCE_WEEKS} weeks with messages"
                else:
                    reason = "no dated messages in this cluster"
                line = f"Persistence: {weeks} — insufficient data ({reason})"
            else:
                line = f"Persistence: {weeks} ({p['score']:.2f}) — {p['label']}"
            undated = p.get("undated_messages", 0)
            if undated:
                line += f"; {undated} undated messages not counted"
            print(line)

        print("Top messages:")
        for i, msg in enumerate(c["top_messages"], 1):
            oneline = msg.replace("\n", "\\n")
            truncated = oneline[:120] + "..." if len(oneline) > 120 else oneline
            print(f"  {i}. {truncated}")
