"""Item 2: experiments.release.coord's reading (derivation + crossover probes) at the registered design (WIDTHS,
coord._config), DeepSeek, Engine and SP; does the SP arm raise solve.Unsettled? Wall time of each."""
import argparse
import traceback
from common import timed
from experiments.release import coord
from experiments.release import arms
from tensor_engine.solve import Unsettled

arch = "deepseek"
widths = list(coord.WIDTHS[arch])
for arm in ("engine", "sp", "mup"):
    args = argparse.Namespace(log2_lr=-8 if arm == "engine" else -10, steps=coord.STEPS, arch=arch, device="cpu")
    cfg = coord._config(args, arch, arm, widths[0], 1, widths)
    arms._cached_engine.cache_clear()
    print(f"=== {arm}: widths {widths}")
    try:
        with timed() as t:
            traced, derivation = coord.reading(cfg)
        print(f"reading wall time {t.seconds:.1f}s; refusal: {isinstance(derivation, coord.REFUSALS)}")
        if isinstance(derivation, coord.REFUSALS):
            print(type(derivation).__name__, coord.refusal_reasons(derivation))
        else:
            print("issues:", [str(i) for i in derivation.issues])
    except Unsettled as e:
        print(f"RAISED Unsettled after {t.seconds:.1f}s:", e.unsettled)
    except Exception:
        print("CRASH"); traceback.print_exc()
