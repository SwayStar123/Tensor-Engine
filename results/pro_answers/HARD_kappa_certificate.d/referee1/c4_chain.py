"""Referee1 C4: the real dense module (width 256 w, materialised weights: tok N(0,1), linear N(0,1/fan_in), gains 1)
vs forward_dense's chain (`chain.forward`) at w = 1, on statistics forward_dense did not use: per-init variance and
fourth central moment of single Gram entries after sublayers 1 (attention 0), 4 (MLP 1) and 8 (final), unnormalised,
and the final normalised cross entry's fourth moment. Distinct ids (arange), same as forward_dense's check."""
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
P = C.P
ENTRIES = [(1, 0, 1), (1, 5, 5), (1, P + 3, 7), (4, 10, 11), (4, P + 3, 7), (4, 20, 20), (8, 10, 11), (8, P + 3, 7), (8, 0, 0)]


def stats(trace, z):
    kt = z.T @ z / z.shape[0]
    return [trace[k][i, j].item() for k, i, j in ENTRIES] + [kt[P + 3, 7].item(), kt[10, 11].item()]


def real(seed):
    torch.manual_seed(10_000 + seed)
    net = Llama(C.BASE * w, C.DEPTH, 64, P).double()
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name == "tok.weight":
                p.normal_()
            elif p.dim() == 2:
                p.normal_(0, p.shape[1] ** -0.5)
        x = net.tok(torch.arange(C.T).reshape(2, P))
        flat = lambda x: x.reshape(C.T, -1).T
        trace = [flat(x).T @ flat(x) / flat(x).shape[0]]
        for b in net.blocks:
            x = x + b.mixer(b.attn_norm(x))
            trace.append(flat(x).T @ flat(x) / flat(x).shape[0])
            x = x + b.mlp(b.mlp_norm(x))
            trace.append(flat(x).T @ flat(x) / flat(x).shape[0])
        return stats(trace, flat(net.norm(x)))


def chain(seed):
    x, trace = C.forward(w, torch.arange(C.T), torch.Generator().manual_seed(20_000 + seed), grams=True)
    return stats(trace, C.rms_norm(x))


names = [f"K{k}[{i},{j}]" for k, i, j in ENTRIES] + ["K~8[P+3,7]", "K~8[10,11]"]
r = torch.tensor([real(s) for s in range(R)], dtype=torch.float64)
c = torch.tensor([chain(s) for s in range(R)], dtype=torch.float64)


def moments(x):
    m = x.mean()
    d = x - m
    var, m4 = d.pow(2).mean(), d.pow(4).mean()
    # se by the delta/jackknife-free plug-in: se(var) = sd(d^2)/sqrt R, se(m4) = sd(d^4)/sqrt R
    return m, x.std() / R ** .5, var, d.pow(2).std() / R ** .5, m4, d.pow(4).std() / R ** .5


print(f"w={w} replicas={R} (real seeds 10000+, chain seeds 20000+)")
for i, n in enumerate(names):
    a, b = moments(r[:, i]), moments(c[:, i])
    zs = [(a[k] - b[k]) / (a[k + 1] ** 2 + b[k + 1] ** 2).sqrt() for k in (0, 2, 4)]
    print(f"{n:12s} mean real {a[0]:+.5e} chain {b[0]:+.5e} z {zs[0]:+.2f} | var real {a[2]:.4e} chain {b[2]:.4e} "
          f"z {zs[1]:+.2f} | m4 real {a[4]:.4e} chain {b[4]:.4e} z {zs[2]:+.2f}")
