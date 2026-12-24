"""`python -m experiments.autop_differential.measure_qk_eps`: the RMS entry of W_q's and W_k's gradient on the
`literal` block over the width, at init (step 1) and at its largest over the next `STEPS - 1` Adam steps, at the
engine's init, lr and eps, on one fixed batch; log-log slopes per seed."""
import numpy as np
import torch
import torch.nn.functional as F

from tensor_engine import ADAM, CROSS_ENTROPY, derive_for, parameterize, trace

from .cases.transformer_width import B, S, V, engine_model

WIDTHS, SEEDS, STEPS = (32, 64, 128, 256, 512, 1024), (0, 1, 2), 8


def gradients(traced, rules, width, seed):
    """(steps, 2) RMS gradient entries of (W_q, W_k)."""
    torch.manual_seed(seed)
    tok, target = torch.randint(0, V, (B, S)), torch.randint(0, V, (B, S))
    model = engine_model("width", "literal")(width)
    scale = {"width": width}
    traced.init_(model, rules, scale)
    groups = traced.param_groups(model, rules, scale, 1e-2, 1e-8, reference={"width": WIDTHS[0]},
                                 base_betas=(0.9, 0.99), stock=True)
    optimizer, out = torch.optim.Adam(groups), []
    for _ in range(STEPS):
        optimizer.zero_grad()
        F.cross_entropy(model(tok).flatten(0, 1), target.flatten()).backward()
        out.append([float(w.weight.grad.pow(2).mean().sqrt()) for w in (model.q, model.k)])
        optimizer.step()
    return np.array(out)


def main():
    traced = trace(lambda width: engine_model("width", "literal")(width),
                   lambda m: (torch.zeros(B, S, dtype=torch.long),), widths=None, layouts={"tok": "BT"},
                   axes={"width": (16, 32)}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(traced.graph, ADAM), ADAM)

    def slope(values):
        return np.polyfit(np.log(WIDTHS), np.log(values), 1)[0]

    for seed in SEEDS:
        runs = np.array([gradients(traced, rules, width, seed) for width in WIDTHS])     # (width, step, leaf)
        for i, leaf in enumerate(("Wq", "Wk")):
            first, trained = runs[:, 0, i], runs[:, 1:, i].max(1)
            print(f"seed {seed} {leaf}: step-1 slope {slope(first):+.3f}, trained slope {slope(trained):+.3f}, "
                  f"trained/step-1 slope {slope(trained / first):+.3f}")


if __name__ == "__main__":
    main()
