"""Embed user messages using a local sentence-transformers model."""

import numpy as np


def embed_messages(messages: list[dict], model_name: str) -> np.ndarray:
    """Embed the content_processed field of each message.

    Returns a numpy array of shape (len(messages), embedding_dim).
    """
    from sentence_transformers import SentenceTransformer

    if not messages:
        return np.empty((0, 0))

    texts = [m["content_processed"] for m in messages]

    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Embedding {len(texts)} messages...")
    embeddings = model.encode(texts, show_progress_bar=len(texts) > 100)

    return np.array(embeddings)
