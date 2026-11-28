"""Time one TP limit-model forward (`kappa._Line.forward`, as `_replica`'s stencils call it) at virtual widths V, on the
tests' MLP (tests/tp_kappa_helpers: mlp(), ADAM, MLP_BASE, PROBE), one torch thread. Run from a checkout root.
Prints: label V median_ms min_ms reps (and the first forward's output hash, to confirm the branches compute the same)."""
import hashlib, statistics, sys, time
import torch
from tensor_engine.calculus import ADAM
from tensor_engine.tp import kappa
from tests.tp_kappa_helpers import MLP_BASE, PROBE, _model, mlp

torch.set_num_threads(1)
label, vs = sys.argv[1], [int(v) for v in sys.argv[2].split(",")]
model = _model(mlp(), ADAM, MLP_BASE)
group = "W_in" if "W_in" in model.graph.params else next(iter(model.graph.params))
for V in vs:
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, PROBE["batch"], PROBE["seq_len"], PROBE["data"], gen)
               for _ in range(2)]
    line = kappa._stepped(model, group, kappa._alone(model, group), ADAM, PROBE["betas"], V, 0, PROBE["data"], *batches)
    out = line.forward(1e-3)
    digest = hashlib.sha256(out.contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:12]
    reps = {8: 40, 64: 20, 512: 8}.get(V, 10)
    times = []
    for i in range(reps + 2):
        c = (1e-3, -1e-3, 5e-4, -5e-4)[i % 4]
        t0 = time.perf_counter()
        line.forward(c)
        times.append(time.perf_counter() - t0)
    times = times[2:]
    print(f"{label} V={V} median_ms={1e3 * statistics.median(times):.2f} min_ms={1e3 * min(times):.2f} reps={reps} "
          f"out={digest}", flush=True)
