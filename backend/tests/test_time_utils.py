"""Shared UTC and ISO timestamp helpers used by recover and save cadence."""
import os
import time
from datetime import datetime, timedelta, timezone

import pytest

from backend.utils.time_utils import as_utc, parse_iso_datetime


def test_parse_iso_datetime_keeps_offset_and_rejects_unreadable_input():
    assert parse_iso_datetime("2026-01-02T03:04:05+08:00") == datetime(
        2026, 1, 2, 3, 4, 5, tzinfo=timezone(timedelta(hours=8)),
    )
    assert parse_iso_datetime("2026-01-02T03:04:05") == datetime(2026, 1, 2, 3, 4, 5)
    assert parse_iso_datetime("not-a-timestamp") is None
    assert parse_iso_datetime("") is None
    assert parse_iso_datetime(None) is None
    assert parse_iso_datetime(123) is None


def test_as_utc_interprets_naive_timestamps_in_the_local_zone():
    if not hasattr(time, "tzset"):
        pytest.skip("tzset unavailable on this platform")
    previous = os.environ.get("TZ")
    os.environ["TZ"] = "Asia/Shanghai"
    time.tzset()
    try:
        if time.strftime("%z") != "+0800":
            pytest.skip("Asia/Shanghai tzdata unavailable")
        naive = datetime(2026, 1, 2, 8, 0, 0)
        assert as_utc(naive) == datetime(2026, 1, 2, 0, 0, 0, tzinfo=timezone.utc)
        aware = datetime(2026, 1, 2, 3, 0, 0, tzinfo=timezone(timedelta(hours=3)))
        assert as_utc(aware) == datetime(2026, 1, 2, 0, 0, 0, tzinfo=timezone.utc)
    finally:
        if previous is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = previous
        time.tzset()
