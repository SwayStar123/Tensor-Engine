import sys, time, json
sys.path.insert(0, "/tmp/claude-0/s/754469149382/scratchpad/mix")
from scan import analyse
from tensor_engine import ADAM
name = sys.argv[1]
t0 = time.time()
if name == "llama dense":
    from experiments.release_models import release
    d = release("llama dense", cpu=True).derivation
else:
    from tests.coverage_replica import derived
    d = derived(name)[1]
t1 = time.time()
rec = {"label": name, "derive_s": round(t1 - t0)}
rec.update(analyse(d, ADAM, d.assumptions, None))
rec["grown_starts"] = d.assumptions.grown_starts
rec["s"] = round(time.time() - t0)
print(json.dumps(rec, default=str), flush=True)
