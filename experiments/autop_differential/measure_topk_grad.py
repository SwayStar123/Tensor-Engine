"""`python -m experiments.autop_differential.measure_topk_grad`: the RMS entry of dL/dh and dL/dW0 on the top-k mixture
of experts over the expert count, at the engine's init, on one batch; log-log slopes per seed."""
import numpy as np
import torch

from tensor_engine import MSE, SGD, derive_for, parameterize, trace

from .cases.moe_experts import B, D_IN, engine_model

EXPERTS, SEEDS, DRAWS = (4, 16, 64, 256, 1024), (0, 1, 2), 32


def gradients(traced, rules, build, experts, seed):
    """RMS (dL/dh, dL/dW0), squares averaged over `DRAWS` inits and batches."""
    torch.manual_seed(seed)
    squares = np.zeros(2)
    for _ in range(DRAWS):
        model = build(experts)
        traced.init_(model, rules, {"experts": experts})
        seen = []
        model.R.register_forward_pre_hook(lambda m, args: (args[0].retain_grad(), seen.append(args[0])) and None)
        x, y = torch.randn(B, D_IN), torch.randn(B, 1)
        torch.nn.functional.mse_loss(model(x), y).backward()
        squares += [float(g.pow(2).mean()) for g in (seen[0].grad, model.W0.weight.grad)]
    return np.sqrt(squares / DRAWS)


def main():
    build = engine_model("topk")
    traced = trace(build, lambda m: (torch.randn(B, D_IN),), None, {"x": "BF"}, axes={"experts": (4, 8)},
                   objective=MSE)
    rules = parameterize(derive_for(traced.graph, SGD), SGD)
    for seed in SEEDS:
        runs = np.array([gradients(traced, rules, build, experts, seed) for experts in EXPERTS])
        slopes = np.polyfit(np.log(EXPERTS), np.log(runs), 1)[0]
        print(f"seed {seed}: dL/dh slope {slopes[0]:+.3f}, dL/dW0 slope {slopes[1]:+.3f}")


if __name__ == "__main__":
    main()
