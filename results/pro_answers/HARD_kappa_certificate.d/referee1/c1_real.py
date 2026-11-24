"""Referee1 C1 (independent): the real dense module (`experiments.models.llama.Llama`, width 256 w, depth 4,
materialised weights at master's limit law: tok N(0,1), every linear N(0, 1/fan_in), gains 1, float64) at init,
and forward_dense's readout-limit estimands applied to ITS final normed stream z: out.weight (a, b) by
`chain.out_particles` (Adam eps -> 0) and norm.weight (a, b0) by `chain.norm_particles`. Per replica the same
weights run twice: held row id-disjoint from the step row ("dis"), and with held position p carrying step position
q's embedding ("co"). Targets Zipf over K = 50304 (`chain.data`'s law). Reports n E, n K E and paired differences."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
sys.path.insert(0, str(HERE.parent / "forward_dense"))
import torch
import chain as C
from experiments.models.llama import Llama
torch.set_num_threads(1)
w, R = int(sys.argv[1]), int(sys.argv[2])
P, K = C.P, C.K_CLASSES
n = C.BASE * w
gen = torch.Generator().manual_seed(1000 + w)
rows = []
for r in range(R):
    torch.manual_seed(50_000 * w + r)
    net = Llama(n, C.DEPTH, 2 * P, P).double()
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name == "tok.weight":
                p.normal_()
            elif p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
        targets = torch.multinomial(C.zipf(), P, True, generator=gen)
        pq = torch.randint(0, P, (2,), generator=gen)
        out = []
        for mode in ("dis", "co"):
            ids = torch.arange(2 * P)
            if mode == "co":
                ids[P + pq[0]] = pq[1]
            z = net.norm(net.blocks[3](net.blocks[2](net.blocks[1](net.blocks[0](net.tok(ids.reshape(2, P))))))).reshape(2 * P, n).T
            a_o, b_o = C.out_particles(z, targets)
            a_n, b_n, _ = C.norm_particles(z, targets)
            out += [a_o, b_o, a_n, b_n]
        rows.append(out)
x = torch.tensor(rows, dtype=torch.float64)
names = ["a_out", "b_out", "a_norm", "b0_norm"]
scale = [n, n * K, n, n * K]
print(f"real dense, w={w} (n={n}), replicas {R}; units Lambda = eta = 1; columns: n E (a), n K E (b)")
for i, nm in enumerate(names):
    d, c = x[:, i], x[:, 4 + i]
    f = lambda v: f"{(scale[i] * v.mean()).item():+.4f} +- {(scale[i] * v.std() / R ** .5).item():.4f}"
    print(f"  {nm:8s} disjoint {f(d)}   one coincidence {f(c)}   paired diff {f(c - d)}   "
          f"raw paired diff {(c - d).mean().item():+.4e} +- {((c - d).std() / R ** .5).item():.1e}   per-replica sd (dis) {d.std().item():.3e}")
