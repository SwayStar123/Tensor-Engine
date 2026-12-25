"""Reader's role parts of each case's final node against the true ones (stated by hand from the op's definition).

    python -m fleet.G18.verdicts
"""
from __future__ import annotations

import contextlib
import io

from fleet.G18.cases import CASES, run

b, p, f = ("batch",), ("pos",), ("feat",)
mix = ("batch", "pos")          # one axis whose entries come from both
TRUTH = {       # case prefix -> true role parts of the final node's axes (None: roles right, see REPORT for the fact)
    "1a": [b, p, p, f], "1b": [b, mix, f], "1c": [b, p, f], "1d": [b, p, f], "1e": [b, p, f],
    "2a": [b, p, f], "2b": [p, b, f], "2c": [b, p, f], "2d": [b, p, f], "2e": [b, p, f],
    "3a": [b, p, f], "3b": [b, p, f], "3c": [b, p, f], "3d": [b, p, f], "3e": [b, p, f],
    "4a": [b, p, f], "4b": [b, p, f], "4c": [b, p, f], "4d": [b, p, f], "4e": [b, p, f], "4f": [b, p, f],
    "4g": [b, p, f],
    "5a": [b, p, f], "5b": [b, p, f], "5c": [b, p, f], "5d": [b, p, f], "5e": [b, p, p], "5f": [b, p, f],
    "6a": [b, p, f], "6b": [b, p, f], "6c": [b, f, p, f], "6d": [b, p, f], "6e": [b, p, f, f], "6f": [b, p, f, f],
    "7a": [b, p, f], "7b": [b, p, f], "7c": [("batch", "feat"), p, f], "7d": [b, p, f], "7e": [b, p, f],
    "7f": [b, p, f], "7g": [p, b, f], "7h": [b, p, f], "7i": [mix, mix, f], "7j": [b, p, f],
    "8a": [b, f, f], "8b": [b, p, f], "8c": [b, p, p, f], "8d": [b, p], "8e": [b, p, f],
    "9a": [b, p, f], "9b": [b, p, f], "9c": [b, p, f], "9d": [b, p, f], "9e": [b, p, f], "9f": [b, p, f],
}

if __name__ == "__main__":
    wrong = 0
    for name in CASES:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rows = run(name)
            got = rows[-1][2]
        except Exception as error:
            got = f"raised {type(error).__name__}"
        truth = TRUTH[name[:2]]
        ok = got == truth
        wrong += not ok
        print(f"{'ok   ' if ok else 'WRONG'} {name:<72} reader {got}  truth {truth}")
    print(f"{wrong} of {len(CASES)} final-node role readings wrong")
