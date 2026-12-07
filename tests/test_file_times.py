"""`tests/file_times.json`: every scheduling unit (a file, or a test of a `PER_TEST` file) fits one worker's share of
the 15-minute suite run (`-n 14 --dist loadfile`)."""
import json
from pathlib import Path

LONGEST = 600.0     # seconds: a longer unit cannot be balanced across 14 workers under 15 minutes


def test_no_unit_takes_longer_than_one_worker_can_balance():
    times = json.loads(Path(__file__).with_name("file_times.json").read_text())
    assert not {unit: seconds for unit, seconds in times.items() if seconds > LONGEST}
