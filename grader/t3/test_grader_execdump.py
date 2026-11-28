"""Grader: write this checkout's execution dump (inside pytest's own setup) to $GRADER_DUMP; never touches the golden."""
import os
from tools import behaviour_dump


def test_grader_dump():
    [(path, dump)] = behaviour_dump.golden_files("execution").items()
    dump = dump() if callable(dump) else dump
    with open(os.environ["GRADER_DUMP"], "w") as f:
        f.write(dump)
