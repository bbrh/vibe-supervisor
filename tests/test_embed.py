"""Tests for message embedding."""

from unittest.mock import MagicMock, patch

import numpy as np

from embed import embed_messages


def test_embed_empty_messages():
    """Empty input returns empty array."""
    result = embed_messages([], "any-model")
    assert result.shape == (0, 0)


@patch("sentence_transformers.SentenceTransformer")
def test_embed_returns_correct_shape(mock_st_class):
    """Embeddings array has one row per message."""
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    mock_st_class.return_value = mock_model

    messages = [
        {"content_processed": "fix the bug"},
        {"content_processed": "add a feature"},
    ]
    result = embed_messages(messages, "test-model")

    assert result.shape == (2, 3)
    mock_st_class.assert_called_once_with("test-model")
    mock_model.encode.assert_called_once()
    texts = mock_model.encode.call_args[0][0]
    assert texts == ["fix the bug", "add a feature"]


@patch("sentence_transformers.SentenceTransformer")
def test_embed_uses_content_processed(mock_st_class):
    """Embedding uses content_processed, not content."""
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[1.0, 2.0]])
    mock_st_class.return_value = mock_model

    messages = [
        {"content": "fix /Users/bob/file.py", "content_processed": "fix <PATH>"},
    ]
    embed_messages(messages, "m")

    texts = mock_model.encode.call_args[0][0]
    assert texts == ["fix <PATH>"]
