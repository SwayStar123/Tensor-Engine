"""Which channel dominates the blocks' summed change after a few Adam steps? (validation)

Splits each block's contribution to the stream, s * (change of its branch output), into
own = s * dW x (its weights' change acting on its old input: the engine's "shared" channel) and
the rest (change of its input propagated through it, plus second-order terms: "local"/"prop").
Reports |sum over blocks| and the coherence ratio of each, and the cosine of the output
gradient between the first and every later block.

    python -m experiments.depth_decompose_channels
"""
from __future__ import annotations

from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.model_zoo.models import deep_transformer
from experiments.block_coherence import BASE, BASE_DEPTH, LAYERS, VOCAB


def run(batch: int, seq: int, depth: float, width: float = 4.0, steps: int = 5, lr: float = 3e-3, seed: int = 0):
    graph = deep_transformer()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).cuda()
    gen = torch.Generator(device="cuda").manual_seed(1234 + seed)
    tokens = torch.randint(0, VOCAB, (batch, seq), device="cuda", generator=gen)
    targets = torch.randint(0, VOCAB, (batch, seq), device="cuda", generator=gen)
    logits, before = model(tokens, record=True, retain_grad=True)
    loss_fn(logits, targets).backward()
    grads = {w: [y.grad.flatten() for y in before[w]] for w in LAYERS}
    model.zero_grad()
    weights = {k: p.detach().clone() for k, p in model.params.items()}
    opt = torch.optim.Adam(param_groups(model, lr, 1e-12, optimizer=ADAM, base_betas=(0.9, 0.99)))
    for _ in range(steps):
        logits, _ = model(tokens)
        opt.zero_grad()
        loss_fn(logits, targets).backward()
        opt.step()
    with torch.no_grad():
        _, after = model(tokens, record=True)
    s = d.factors["res_mlp"].value({"depth": depth})
    own, total = [], []
    for w, inp in LAYERS.items():
        for layer, (x, y0, y1) in enumerate(zip(before[inp], before[w], after[w])):
            key = model.key(w, layer)
            dW = model.params[key].detach() - weights[key]
            own.append(s * (x.detach().flatten(0, 1) @ dW.flatten(1).T).flatten())
            total.append(s * (y1 - y0.detach()).flatten())
    own, total = torch.stack(own), torch.stack(total)
    rest = total - own

    def summary(D):
        return D.sum(0).norm().item(), (D.sum(0).norm() / D.norm(dim=1).pow(2).sum().sqrt()).item()
    g = torch.stack(grads["W_o"])
    cos = (g @ g[0]) / (g.norm(dim=1) * g[0].norm())
    return len(own), summary(own), summary(rest), summary(total), cos


def main():
    for batch, seq in ((1, 32), (16, 32)):
        for depth in (1, 4, 16):
            L, own, rest, total, cos = run(batch, seq, depth)
            print(f"P {batch * seq:4d} blocks {L:3d} |sum|, coherence:  own {own[0]:7.3f} {own[1]:5.2f}   "
                  f"rest {rest[0]:7.3f} {rest[1]:5.2f}   total {total[0]:7.3f} {total[1]:5.2f}   "
                  f"(coherent: {L ** .5:.1f})   grad cos to block 0, last: {cos[-1].item():.2f}")


if __name__ == "__main__":
    main()
