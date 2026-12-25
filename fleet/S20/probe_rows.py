"""F3: `row_memory` / `row_step_hits` confirm at one expected hit, where the premise they check states `>> 1`."""
import math
from tensor_engine.validate import SweepRun, row_step_hits
from tests import test_id_law_premises as ids

p = min(ids.ZIPF.tokens)
for hits in (0.999, 1.0, 1.001, 3.0):
    tokens = hits / p
    memory = ids._memory(ids.ZIPF, (SweepRun(tokens * 0.001, 0.999, 10 ** 12),))      # hits within beta2's memory
    step = ids._memory(ids.ZIPF, (SweepRun(tokens, 0.999, 10 ** 12),), check=row_step_hits)
    print(f"least-read row expects {hits} hits (P[no hit] = {math.exp(-hits):.2f}): row_memory confirmed="
          f"{memory.confirmed} margins={dict(memory.margins)}; row_step_hits confirmed={step.confirmed}")
