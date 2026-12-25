"""F200-V27 re-run with the MoE balancer: per-expert token counts of the release DeepSeek model under the release
trainer's routing, loss and bias update (fleet/V27/PREREG.md's protocol; PREREG.md here states what changed).
Usage: python fleet/V27-balancer/exposure.py OUT.json WIDTH [--off] [--steps N]"""
from __future__ import annotations

import json
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.models.deepseek import MoE
from experiments.release.arms import construct
from experiments.release.train import _schedule, rebalance, training_loss
from tensor_engine.activations import sqrt_softplus

STEPS, B, T, LR = 200, 8, 128, 2.0 ** -8
DEPTH, EXPERTS, K = 1, 4, 2


def corpus():
    root = Path(sysconfig.get_paths()["stdlib"])
    data = b"".join(p.read_bytes() for p in sorted(root.glob("*.py")))
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).long()


def tie_rate(biased):
    """The share of tokens whose top-k boundary is a tie: the k-th and (k+1)-th largest selection scores equal."""
    top = biased.topk(K + 1, dim=-1).values
    return float((top[..., K - 1] == top[..., K]).float().mean())


def ties(module, x):
    """Boundary tie rates of ``module``'s selection on its input ``x``: fp32 as executed here, and with the router's
    scores computed under BF16 autocast (the release dtype), without and with the fp32 bias added."""
    fp32 = sqrt_softplus(module.router(x))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bf16 = sqrt_softplus(module.router(x))
    assert bf16.dtype == torch.bfloat16
    return {"fp32_biased": tie_rate(fp32 + module.balance), "bf16_unbiased": tie_rate(bf16),
            "bf16_biased": tie_rate(bf16 + module.balance)}


def run(seed, width, balancer, steps=STEPS):
    torch.manual_seed(seed)
    cfg = SimpleNamespace(arch="deepseek", seed=seed, width=width, depth=DEPTH, experts=EXPERTS, vocab=256, dims={})
    model = construct(cfg, fast=True, indexer_loss=True, balancer=balancer)
    moes = [m for m in model.modules() if isinstance(m, MoE)]
    assert all(m.k == K and m.sparse_moe for m in moes)
    inputs = {}
    for i, m in enumerate(moes):
        m.register_forward_pre_hook(lambda mod, args, i=i: inputs.__setitem__(i, args[0].detach()))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    data = corpus()
    gen = torch.Generator().manual_seed(seed)
    log = []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = LR * _schedule(step, steps, 0.02, 0.1)
        starts = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
        window = torch.stack([data[s:s + T + 1] for s in starts])
        opt.zero_grad(set_to_none=True)
        logits = model(window[:, :-1])
        loss, indexer_terms, balance_terms = training_loss(model, logits, window[:, 1:])
        indexer = sum(indexer_terms, logits.new_zeros(()))
        balance = sum(balance_terms, logits.new_zeros(()))
        (loss + indexer + balance).backward()
        with torch.no_grad():       # counted here from the scores, independently of the modules' own `load`
            per_layer = [torch.bincount((sqrt_softplus(m.router(inputs[i])) + m.balance).topk(K, dim=-1).indices
                                        .flatten(), minlength=EXPERTS).tolist() for i, m in enumerate(moes)]
            tied = [ties(m, inputs[i]) for i, m in enumerate(moes)]
        if balancer:
            assert [m.load.tolist() for m in moes] == per_layer
        opt.step()
        spread = rebalance(model, 1)
        assert (spread is None) == (not balancer)
        if step % 20 == 0:
            print(seed, step, per_layer, round(float(loss.detach()), 3), flush=True)
        log.append({"step": step, "counts": per_layer, "loss": float(loss.detach()), "indexer": float(indexer),
                    "balance_loss": float(balance), "trainer_spread": spread, "ties": tied,
                    "balance": [m.balance.tolist() for m in moes],
                    "balance_abs_max": max(float(m.balance.abs().max()) for m in moes),
                    "balance_requires_grad": any(m.balance.requires_grad for m in moes)})
    return log


def main(out, width, balancer, steps):
    torch.set_num_threads(2)
    result = {"config": {"steps": steps, "B": B, "T": T, "lr": LR, "width": width, "depth": DEPTH,
                         "experts": EXPERTS, "k": K, "expected_per_expert": B * T * K / EXPERTS,
                         "uniform": False, "balancer": balancer}, "seeds": {}}
    for seed in (0, 1, 2):
        result["seeds"][seed] = run(seed, width, balancer, steps)
        last = result["seeds"][seed][-1]
        print(seed, last["counts"], round(last["loss"], 3), flush=True)
    Path(out).write_text(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), "--off" not in sys.argv,
         int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else STEPS)
