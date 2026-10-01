"""Golden behaviour dumps (`tools/behaviour_dump.py`): refactors must reproduce them byte for byte.

A mismatch is either a bug or an intended change. After an intended change, regenerate and commit
the golden with the change (and a docs/findings.md entry if it changes behaviour):

    python tools/behaviour_dump.py derivation --update    # rules changed (rules.py, calculus.py, solve.py)
    python tools/behaviour_dump.py execution --update     # the torch side changed
"""
import difflib

import pytest

from tools import behaviour_dump


@pytest.mark.parametrize("section", ["execution", "derivation"])
def test_behaviour_matches_golden(section):
    golden = behaviour_dump.golden_path(section).read_text(encoding="utf-8")
    now = behaviour_dump.SECTIONS[section]()
    if now != golden:
        diff = list(difflib.unified_diff(golden.splitlines(), now.splitlines(), "golden", "now", lineterm="", n=1))
        changed = sum(1 for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
        pytest.fail(f"{section} dump differs from {behaviour_dump.golden_path(section).name} ({changed} lines); "
                    f"regenerate with `python tools/behaviour_dump.py {section} --update` if intended:\n"
                    + "\n".join(line[:300] for line in diff[:80]))
