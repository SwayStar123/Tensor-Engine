"""P_eff of each matrix's first sign step at the demo's proxy shape (width 256, sequence 1024, vocab 50304; the model
as constructed, the proxy's init), on uniform ids and uniform random targets (the checks' law), by sequences per
step. Split-half kernel estimate: S1, S2 the input Grams of disjoint coordinate halves, 1/P_eff = mean_i d_i'S1 S2 d_i
/ (T <s> d_i'S d_i), unbiased in the coordinates' sampling.

    python release_shape.py VARIANT SEQUENCES[,...] OUT.json [WIDTH SEQ VOCAB]
"""
import json
import sys

import torch

from experiments.demos.predictions import proxy_config
from experiments.release import arms

ROWS = 256      # cotangent rows read per matrix (a random subset of its outputs)


def main(variant, batches, out, width, seq, vocab):
    cfg = proxy_config(variant)
    key = list(arms._engine_key(cfg))
    key[2], key[3] = vocab, seq
    build, _ = arms._builders(tuple(key))
    rows = []
    for batch in batches:
        torch.manual_seed(batch)
        model = build(width=width)
        seen = {}

        def record(name):
            def hook(module, inputs, output):
                output.retain_grad()
                seen[name] = (inputs[0], output)
            return hook
        hooks = [m.register_forward_hook(record(name)) for name, m in model.named_modules()
                 if isinstance(m, torch.nn.Linear)]
        ids = torch.randint(0, vocab, (batch, seq))
        logits = model(ids)
        torch.nn.functional.cross_entropy(logits.flatten(0, -2), torch.randint(0, vocab, (batch * seq,))).backward()
        for hook in hooks:
            hook.remove()
        for name, (x, y) in seen.items():
            X = x.detach().reshape(-1, x.shape[-1]).double()
            pick = torch.randperm(y.shape[-1])[:ROWS]
            D = y.grad.reshape(-1, y.shape[-1])[:, pick].double()
            half = torch.randperm(X.shape[1])
            a, b = X[:, half[: len(half) // 2]], X[:, half[len(half) // 2:]]
            s = float(X.pow(2).mean())
            S1D, S2D, SD = a @ (a.T @ D) / a.shape[1], b @ (b.T @ D) / b.shape[1], X @ (X.T @ D) / X.shape[1]
            w = (D * SD).sum(0)
            inv = float(((S1D * S2D).sum(0) / w).mean()) / (X.shape[0] * s)
            rows.append(dict(variant=variant, width=width, seq=seq, vocab=vocab, batch=batch, name=name,
                             n=X.shape[1], m=y.shape[-1], T=X.shape[0], s=s, inv_p=inv))
        print(variant, batch, flush=True)
        json.dump(rows, open(out, "w"))


if __name__ == "__main__":
    a = sys.argv
    torch.set_num_threads(2)
    main(a[1], [int(x) for x in a[2].split(",")], a[3], *(map(int, a[4:7]) if len(a) > 4 else (256, 1024, 50304)))
