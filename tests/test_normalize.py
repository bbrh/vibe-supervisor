"""Tests for message normalization."""

from normalize import normalize


def test_url_replaced():
    assert normalize("check https://example.com/foo?bar=1 please") == "check <URL> please"


def test_http_url_replaced():
    assert normalize("see http://localhost:3000/api") == "see <URL>"


def test_email_replaced():
    assert normalize("send to user@example.com") == "send to <EMAIL>"


def test_absolute_path_replaced():
    assert normalize("edit /Users/bob/project/src/main.py") == "edit <PATH>"


def test_home_path_replaced():
    assert normalize("look at ~/Documents/file.txt") == "look at <PATH>"


def test_relative_path_replaced():
    assert normalize("open ./src/index.ts") == "open <PATH>"


def test_uuid_replaced():
    assert normalize("session 2c08f76d-9376-420e-8743-6dd5c42238c2") == "session <ID>"


def test_hex_hash_replaced():
    assert normalize("commit abc1234def") == "commit <ID>"


def test_short_hex_not_replaced():
    """Hex strings shorter than 7 chars are left alone (could be words like 'face')."""
    assert normalize("word abcdef") == "word abcdef"


def test_integer_replaced():
    assert normalize("line 42 has a bug") == "line <NUM> has a bug"


def test_float_replaced():
    assert normalize("version 3.14") == "version <NUM>"


def test_negative_number_replaced():
    assert normalize("offset -10") == "offset <NUM>"


def test_slash_word_not_path():
    """Single-segment slash like show/hide should not be treated as a path."""
    assert normalize("toggle show/hide on click") == "toggle show/hide on click"


def test_url_before_path():
    """URLs should be replaced as URLs, not partially matched as paths."""
    result = normalize("see https://example.com/foo/bar and /tmp/file.txt")
    assert result == "see <URL> and <PATH>"


def test_mixed_content():
    text = "deploy abc1234def to https://prod.example.com on /var/www port 8080"
    result = normalize(text)
    assert "<ID>" in result
    assert "<URL>" in result
    assert "<PATH>" in result
    assert "<NUM>" in result


def test_at_path_replaced():
    """@-prefixed file references are replaced as paths."""
    assert normalize("edit @src/routes/(authenticated)/3/party/buyer/") == "edit <PATH>"


def test_at_path_simple():
    assert normalize("look at @components/Header.svelte") == "look at <PATH>"


def test_at_username_not_replaced():
    """Bare @username without slashes should not be treated as a path."""
    assert normalize("ask @alice about it") == "ask @alice about it"


def test_sveltekit_bracket_path():
    """SvelteKit dynamic route paths with [brackets] are replaced."""
    assert normalize("edit src/routes/[party_id]/+page.svelte") == "edit <PATH>"


def test_sveltekit_plus_layout():
    """SvelteKit +layout files are matched as paths."""
    assert normalize("fix ./src/routes/+layout.svelte") == "fix <PATH>"


def test_sveltekit_group_and_bracket_path():
    """Paths with both (groups) and [params] are replaced."""
    result = normalize("look at /src/routes/(authenticated)/[id]/+page.server.ts")
    assert result == "look at <PATH>"


def test_plain_text_unchanged():
    text = "fix the login bug in the auth module"
    assert normalize(text) == text
