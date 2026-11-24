# T2 on the shipped TP path: held-out r^0 logits change on the line for id-disjoint vs shared rows, and the pilot.
import sys, torch, traceback
sys.path.insert(0, "/home/user/Tensor-Engine")
torch.set_num_threads(1)
from fractions import Fraction
from tensor_engine import ADAM, trace, derive_for, parameterize, MultiplierFree
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.assumptions import DataLaw
from tensor_engine.tp import kappa
from tensor_engine.torch_optim import DEFAULT_BETAS
from experiments.models.llama import Llama
mixer = sys.argv[1]; K = int(sys.argv[2]); depth = int(sys.argv[3])
SEQ, HD = 32, 16
tr = trace(lambda width: Llama(width, depth, K, SEQ, head_dim=HD, mixers=(mixer,)),
           lambda m: (torch.randint(0, K, (1, SEQ)),), None, {"idx": "BT"}, axes={"width": (128, 256)})
der = derive_for(tr.graph, ADAM)
rules = parameterize(der, ADAM, MultiplierFree())
base = {n: s for n, s in tr.base_sizes.items() if n in tr.graph.dims}
model = GraphModel(tr.graph, der, rules, Shape(base, {"width": 1.0}, dict(tr.graph.base_depths)))
tok = next(n for n in rules if "tok" in n)
print("group", tok, "rules lr", rules[tok].lr, flush=True)
data = DataLaw.zipf(K)
rules_h = {n: r if n == tok else kappa.replace(r, lr=None) for n, r in model.rules.items()}
for seed in range(int(sys.argv[4])):
    for shared in (False, True):
        gen = torch.Generator().manual_seed(seed)
        b1 = kappa.probe(model.graph, model.shape.base, 1, SEQ, data, gen)
        b2 = kappa.probe(model.graph, model.shape.base, 1, SEQ, data, gen)
        ids = set(b1[0].reshape(-1).tolist())
        h = b2[0].clone()
        for t in range(SEQ):
            while int(h[0, t]) in ids:
                h[0, t] = (int(h[0, t]) + 1) % K
        if shared:
            h[0, 10] = b1[0][0, 3]
        b2 = (h, b2[1], b2[2])
        try:
            line = kappa._stepped(model, tok, rules_h, ADAM, DEFAULT_BETAS, 2, seed, data, b1, b2)
            f0 = line.forward(0.0)
            msg = [f"rms(c=0)={kappa._rms(f0):.3g}"]
            for c in (1.0, 1e-3):
                msg.append(f"rms(c={c:g})={kappa._rms(line.forward(c).mean(0)):.3g}")
            try:
                step = kappa._pilot(lambda c: line.forward(c).mean(0))
                msg.append(f"pilot h={step:.3g}")
                kappa._admissible(line, step)
                msg.append("admissible")
            except Exception as e:
                msg.append(f"REFUSED: {str(e)[:160]}")
            print(f"seed {seed} shared={shared}: " + "; ".join(msg), flush=True)
            del line
        except Exception as e:
            print(f"seed {seed} shared={shared}: error {type(e).__name__}: {str(e)[:300]}", flush=True)
