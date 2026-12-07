"""`tests/file_times.json`: every file fits one worker's share of the 15-minute suite run (`-n 14 --dist loadfile`)."""
import json
from pathlib import Path

LONGEST = 600.0     # seconds: a longer file cannot be balanced across 14 workers under 15 minutes


def test_no_file_takes_longer_than_one_worker_can_balance():
    times = json.loads(Path(__file__).with_name("file_times.json").read_text())
    assert not {file: seconds for file, seconds in times.items() if seconds > LONGEST}
