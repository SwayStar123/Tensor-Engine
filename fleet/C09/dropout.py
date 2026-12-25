"""A fixed-rate dropout is an O(1) change of every scale: the table's exponents must not depend on it.

    python fleet/C09/dropout.py MODEL key=rate [key=rate ...]     # each key alone against the dropout-free table
"""
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import FIELDS, table  # noqa: E402
from models import MODELS, NODROP  # noqa: E402

if __name__ == "__main__":
    name = sys.argv[1]
    build, example, layouts = MODELS[name]
    _, _, base = table(partial(build, **NODROP[name]), example, layouts)
    for setting in sys.argv[2:]:
        key, rate = setting.split("=")
        try:
            _, derivation, other = table(partial(build, **{**NODROP[name], key: float(rate)}), example, layouts)
        except Exception as error:
            print(f"{name} {setting}: REFUSED ({type(error).__name__}): {str(error)[:300]}")
            continue
        rows = [(p, f, str(getattr(base[p], f)), str(getattr(other[p], f))) for p in base for f in FIELDS
                if getattr(base[p], f) != getattr(other[p], f)]
        print(f"{name} {setting}: {len(rows)} coefficient differences from the dropout-free table")
        for row in rows:
            print("   %s.%s: no dropout %s, dropout %s" % row)
