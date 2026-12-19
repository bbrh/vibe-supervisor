"""Tests for the canonical UTC value of transcript timestamps."""

from datetime import date, datetime, timezone

import pytest

from timestamps import format_timestamp, iso_week_key, parse_timestamp, utc_day

INSTANT = datetime(2026, 2, 5, 10, 0, tzinfo=timezone.utc)

EQUIVALENT_TEXTS = [
    "2026-02-05T10:00:00Z",
    "2026-02-05T10:00:00.000Z",
    "2026-02-05T10:00:00+00:00",
    "2026-02-05T15:30:00+05:30",
    "2026-02-05T05:00:00-05:00",
    # No timezone: the policy reads the text as UTC.
    "2026-02-05T10:00:00",
    "2026-02-05 10:00:00",
]


@pytest.mark.parametrize("text", EQUIVALENT_TEXTS)
def test_equivalent_texts_give_one_utc_instant(text):
    parsed = parse_timestamp(text)

    assert parsed == INSTANT
    assert parsed.tzinfo is timezone.utc
    assert format_timestamp(parsed) == "2026-02-05T10:00:00.000000Z"


UNUSABLE_VALUES = {
    "none": None,
    "int": 17,
    "epoch-milliseconds": 1770285600000,
    "float": 1.5,
    "bool": True,
    "list": ["2026-02-05T10:00:00Z"],
    "dict": {},
    "empty": "",
    "words": "yesterday",
    "impossible-date": "2026-02-30T10:00:00Z",
    "leading-space": " 2026-02-05T10:00:00Z",
    "offset-of-24-hours": "2026-02-05T10:00:00+24:00",
    "utc-before-year-1": "0001-01-01T00:00:00+01:00",
    "utc-after-year-9999": "9999-12-31T23:59:59-01:00",
}


@pytest.mark.parametrize("value", list(UNUSABLE_VALUES.values()), ids=list(UNUSABLE_VALUES))
def test_unusable_value_gives_none(value):
    assert parse_timestamp(value) is None
    assert utc_day(value) is None


def test_canonical_text_round_trips_and_sorts_chronologically():
    texts = [
        "2026-02-05T14:59:59+05:00",
        "2026-02-05T05:00:01-05:00",
        "2026-02-05T10:00:00.5Z",
        "2026-02-05T10:00:00Z",
        "0001-01-01T00:00:00Z",
        "2026-02-05T10:00:00.123456789Z",
    ]
    instants = [parse_timestamp(t) for t in texts]
    canonical = [format_timestamp(i) for i in instants]

    assert len({len(c) for c in canonical}) == 1
    assert all(c.endswith("Z") for c in canonical)
    assert [parse_timestamp(c) for c in canonical] == instants
    assert sorted(canonical) == [format_timestamp(i) for i in sorted(instants)]
    assert canonical[4] == "0001-01-01T00:00:00.000000Z"
    # Digits after the sixth fractional digit are dropped.
    assert canonical[5] == "2026-02-05T10:00:00.123456Z"


def test_format_rejects_naive_datetime():
    with pytest.raises(ValueError, match="aware"):
        format_timestamp(datetime(2026, 2, 5, 10, 0))


WEEK_CASES = {
    # Sunday 2026-02-08 in its offset (2026-W06), Monday 2026-02-09 in UTC (2026-W07).
    "sunday-local-monday-utc": (
        "2026-02-08T23:30:00-02:00", date(2026, 2, 9), "2026-W07", "2026-W06"
    ),
    # Monday 2026-02-09 in its offset (2026-W07), Sunday 2026-02-08 in UTC (2026-W06).
    "monday-local-sunday-utc": (
        "2026-02-09T00:30:00+02:00", date(2026, 2, 8), "2026-W06", "2026-W07"
    ),
    # The ISO year also changes: 2026 has 53 ISO weeks.
    "iso-year-boundary": ("2027-01-03T23:30:00-02:00", date(2027, 1, 4), "2027-W01", "2026-W53"),
    "same-day-in-utc": ("2026-02-08T23:30:00Z", date(2026, 2, 8), "2026-W06", "2026-W06"),
}


@pytest.mark.parametrize(
    ("text", "day", "week", "local_week"), list(WEEK_CASES.values()), ids=list(WEEK_CASES)
)
def test_week_is_the_utc_iso_week(text, day, week, local_week):
    """The day and the week come from the UTC instant, not from the day in the offset."""
    assert iso_week_key(datetime.fromisoformat(text).date()) == local_week

    assert utc_day(text) == day
    assert iso_week_key(utc_day(text)) == week
