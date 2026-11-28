"""Which part of a block's update is shared across layers? (validation probe)

For each block's MLP output W_down @ act, split the change after a few Adam steps into
  A = dW_down @ act_after   (the last weight's own update)
  B = W_down_before @ d act (earlier changes pushed through that layer's random W_down)
and measure each part's coherence over the L blocks (1 = incoherent, sqrt(L) = coherent).

    python -m experiments.depth_decomposition
"""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.model_zoo.models import deep_transformer
from experiments.depth_alignment import BASE, BASE_DEPTH


def coherence(parts):
    D = torch.stack([p.flatten() for p in parts])
    return (D.sum(0).norm() / D.norm(dim=1).pow(2).sum().sqrt()).item(), D.norm(dim=1).mean().item()


def main():
    graph = deep_transformer()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(d, ADAM)
    for distinct in (256, 4, 1):
        torch.manual_seed(0)
        depth = 16.0
        m = GraphModel(graph, d, rules, Shape(BASE, {"width": 4.0, "depth": depth}, BASE_DEPTH)).cuda()
        gen = torch.Generator(device="cuda").manual_seed(1234)
        tok = torch.randint(0, distinct, (8, 32), device="cuda", generator=gen)
        tgt = (tok * 7 + 3) % 256
        L = m.shape.blocks(graph, "stream")
        W0 = [m.params[m.key("W_down", l)].detach().clone() for l in range(L)]
        opt = torch.optim.Adam(param_groups(m, 3e-3, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.99)))
        with torch.no_grad():
            _, before = m(tok, record=True)
        for _ in range(5):
            lg, _ = m(tok)
            opt.zero_grad()
            loss_fn(lg, tgt).backward()
            opt.step()
        with torch.no_grad():
            _, after = m(tok, record=True)
        W1 = [m.params[m.key("W_down", l)].detach() for l in range(L)]
        A = [after["act"][l] @ (W1[l] - W0[l]).T for l in range(L)]
        B = [(after["act"][l] - before["act"][l]) @ W0[l].T for l in range(L)]
        (cA, nA), (cB, nB) = coherence(A), coherence(B)
        print(f"distinct={distinct:3d} blocks={L}: A (own update) coherence {cA:.2f} size {nA:.2f} | "
              f"B (through random W) coherence {cB:.2f} size {nB:.2f} | coherent would be {L ** .5:.1f}")


if __name__ == "__main__":
    main()
