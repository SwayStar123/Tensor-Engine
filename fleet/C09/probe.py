"""Each model through trace -> derive_for -> parameterize (ADAM): refused with reason, or its table.

    python fleet/C09/probe.py [shipped|nodrop] [model ...]
"""
import sys
import time
import traceback
import warnings
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import MODELS, NODROP, OBJECTIVE  # noqa: E402

from tensor_engine import ADAM, derive_for, format_stated, format_table, parameterize, trace  # noqa: E402


def run(name, mode, widths=(8, 16)):
    build, example, layouts = MODELS[name]
    if mode == "nodrop":
        build = partial(build, **NODROP[name])
    traced = trace(build, example, widths, layouts, objective=OBJECTIVE)
    derivation = derive_for(traced.graph, ADAM)
    return traced, derivation, parameterize(derivation, ADAM)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "shipped"
    for name in sys.argv[2:] or MODELS:
        start = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                traced, derivation, rules = run(name, mode)
            except Exception as error:  # report every refusal or crash with its type
                kind = type(error).__name__
                print(f"=== {name} [{mode}] REFUSED/{kind} ({time.time() - start:.0f}s): {str(error)[:1500]}")
                if kind not in ("FrontendError", "DerivationError"):
                    traceback.print_exc(limit=-6)
                continue
        print(f"=== {name} [{mode}] ANSWERED ({time.time() - start:.0f}s); warnings: "
              f"{sorted({type(w.message).__name__ + ': ' + str(w.message)[:120] for w in caught})}")
        print(format_table(rules))
        print(format_stated(derivation.stated))
