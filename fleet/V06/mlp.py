"""MLP arm: R replicas of one tiny MLP, each on its own minibatch stream, stepped by one torch.optim.Adam."""
import json
import sys

import torch

from common import BETAS, RECORD, STEPS, energies, executed_update, make_adam, summarise

WIDTH_IN, HIDDEN, DATA, REPLICAS, LR, CHUNK = 8, 16, 4096, 4096, 1e-8, 128
# arm -> (batch size, rho band of the gated entry set, one param set per beta1, teacher scale)
ARMS = {"noise": (32, (0.0, 0.2), True, 0.01), "noise_teacher0.1": (32, (0.0, 0.2), True, 0.1),
        "signal": (512, (2.0, float("inf")), False, 0.1), "tiny_batch": (2, (0.0, 0.2), True, 0.01)}


def forward(params, x):
    w1, b1, w2, b2 = params
    hidden = torch.tanh(torch.einsum("rbi,rhi->rbh", x, w1) + b1[:, None, :])
    return torch.einsum("rbh,rh->rb", hidden, w2) + b2[:, None]


def per_sample_rho(init, x, y, batch):
    """Exact |mu| / sigma per entry for a with-replacement minibatch of size `batch`."""
    w1, b1, w2, b2 = (p[0] for p in init)
    hidden = torch.tanh(x @ w1.T + b1)
    residual = hidden @ w2 + b2 - y
    back = residual[:, None] * w2 * (1 - hidden**2)
    grads = torch.cat([(back[:, :, None] * x[:, None, :]).flatten(1), back, residual[:, None] * hidden, residual[:, None]], 1)
    return grads.mean(0).abs() / (grads.std(0, unbiased=False) / batch**0.5)


def run(arm, seed):
    batch, (low, high), own_params, teacher_scale = ARMS[arm]
    gen = torch.Generator().manual_seed(seed)
    randn = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)
    x = randn(DATA, WIDTH_IN)
    teacher = torch.tanh(x @ randn(WIDTH_IN, HIDDEN) / WIDTH_IN**0.5) @ randn(HIDDEN) / HIDDEN**0.5
    y = teacher_scale * teacher + randn(DATA)
    init = [randn(1, HIDDEN, WIDTH_IN) / WIDTH_IN**0.5, torch.zeros(1, HIDDEN, dtype=torch.float64),
            randn(1, HIDDEN) / HIDDEN**0.5, torch.zeros(1, dtype=torch.float64)]
    rho = per_sample_rho(init, x, y, batch)
    entries = (rho >= low) & (rho <= high)
    sets = BETAS if own_params else BETAS[:1]
    params = {b: [p.repeat(REPLICAS, *[1] * (p.dim() - 1)).requires_grad_() for p in init] for b in sets}
    steppers = {b: [p.detach().clone().requires_grad_() for p in params[sets[0]]] for b in BETAS} if not own_params else params
    optimizers = {b: make_adam(steppers[b], b, LR) for b in BETAS}
    ratios = {b: {} for b in BETAS}
    for step in range(1, STEPS + 1):
        index = torch.randint(0, DATA, (REPLICAS, batch), generator=gen)
        for b in sets:
            for start in range(0, REPLICAS, CHUNK if batch > 64 else REPLICAS):
                rows = slice(start, start + (CHUNK if batch > 64 else REPLICAS))
                out = forward([p[rows] for p in params[b]], x[index[rows]])
                (0.5 * ((out - y[index[rows]]) ** 2).mean(1).sum()).backward()
        for b in BETAS:
            if not own_params:
                for stepper, source in zip(steppers[b], params[sets[0]]):
                    stepper.grad = source.grad.clone()
            update = executed_update(optimizers[b], steppers[b], LR, step in RECORD)
            if step in RECORD:
                junk, coherent = energies(update, entries)
                ratios[b][step] = junk / coherent
        for b in sets:
            for p in params[b]:
                p.grad = None
    return {"arm": f"mlp_{arm}", "seed": seed, "batch": batch, "entries": int(entries.sum()), "total_entries": rho.numel(),
            "rho_median_in_set": rho[entries].median().item() if entries.any() else None,
            "betas": {str(b): summarise(ratios[b], b) for b in BETAS}}


if __name__ == "__main__":
    torch.set_num_threads(1)
    if len(sys.argv) > 3:
        REPLICAS = int(sys.argv[3])
    result = run(sys.argv[1], int(sys.argv[2]))
    if len(sys.argv) > 3:
        result["arm"] += f"_R{REPLICAS}"
    print(json.dumps(result))
