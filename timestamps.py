"""The canonical UTC value of a transcript timestamp.

`main` and `cluster` read timestamps only through this module. Thus the cutoff filter, the
chronological order, and the dates and ISO weeks of the report use the same instant.

Policy:
- A usable timestamp is a string that `datetime.fromisoformat` accepts, for example
  `2026-02-05T10:00:00.123Z` or `2026-02-05T11:00:00+01:00`.
- A timestamp without a timezone is UTC. Claude Code writes UTC timestamps with `Z`.
- All other values are unusable: a missing or null value, a value that is not a string, a
  string that is not ISO 8601, or an instant that is out of range after the conversion to
  UTC. `parse_timestamp` returns None for them.
"""

from datetime import date, datetime, timezone


def parse_timestamp(value: object) -> datetime | None:
    """Return `value` as an aware datetime in UTC, or None if `value` is unusable."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return parsed.replace(tzinfo=timezone.utc)
    try:
        return parsed.astimezone(timezone.utc)
    except OverflowError:
        # For example 0001-01-01T00:00:00+01:00: the UTC instant is before year 1.
        return None


def format_timestamp(instant: datetime) -> str:
    """Return the canonical text of an aware datetime: `YYYY-MM-DDTHH:MM:SS.ffffffZ` in UTC.

    The text always has the same width, so the text order is the chronological order.
    `parse_timestamp` reads the text back to the same instant.
    """
    if instant.utcoffset() is None:
        raise ValueError(f"format_timestamp needs an aware datetime, got {instant!r}")
    utc = instant.astimezone(timezone.utc).replace(tzinfo=None)
    return utc.isoformat(timespec="microseconds") + "Z"


def utc_day(value: object) -> date | None:
    """Return the UTC calendar day of a timestamp, or None if the timestamp is unusable."""
    instant = parse_timestamp(value)
    return None if instant is None else instant.date()


def iso_week_key(day: date) -> str:
    """Return the ISO week of `day` as `YYYY-Www`, for example `2026-W07`."""
    year, week, _ = day.isocalendar()
    return f"{year}-W{week:02d}"
