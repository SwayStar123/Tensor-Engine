"""F200-D07 harness: python fleet/D07/hunt.py <case> [SGD]. Traces the case, prints the Adam table, then compares each
parameter's measured gradient-RMS width slope (engine init, 3 widths x 3 seeds) with the engine's eps exponent."""
import math, sys, warnings, torch
from torch import nn
import torch.nn.functional as F
from tensor_engine import (ADAM, SGD, MSE, CROSS_ENTROPY, Objective, derive_for, parameterize, trace, format_table,
                           format_stated, factor_branches)
C, B, D = 4, 32, 8
WIDTHS, SEEDS = (64, 256, 1024), (0, 1, 2)


class M(nn.Module):
    def __init__(s, w, loss, aux=False, temp=False, classes=None):
        super().__init__()
        c = classes(w) if classes else C
        s.fc1 = nn.Linear(D, w, bias=False)
        s.fc2 = nn.Linear(w, w, bias=False)
        s.head = nn.Linear(w, c, bias=False)
        if aux:
            s.aux = nn.Linear(w, c, bias=False)
        if temp:
            s.t = nn.Parameter(torch.zeros(()))
        s.loss = loss

    def forward(s, x, y):
        h1 = torch.tanh(s.fc1(x))
        h2 = torch.tanh(s.fc2(h1))
        return s.loss(s, s.head(h2), y, h1, h2)


torch.manual_seed(0)
X = torch.randn(B, D)
YI = torch.randint(0, C, (B,))
YO = F.one_hot(YI, C).float()
YP = torch.softmax(torch.randn(B, C), -1)
YR = torch.randn(B, C)
CW = torch.tensor([0.5, 1.0, 2.0, 4.0])
eps = 0.1
smooth = lambda y: (1 - eps) * y + eps / C
# name -> (loss(module, z, y, h1, h2) or None when declared, target tensor, declared Objective, torch reference loss, kwargs)
CASES = {
 # --- MSE spellings
 "mse_square_mean": (lambda s, z, y, *_: (z - y).square().mean(), YR, None, None, {}),
 "mse_pow2_mean": (lambda s, z, y, *_: ((z - y) ** 2).mean(), YR, None, None, {}),
 "mse_mul_mean": (lambda s, z, y, *_: ((z - y) * (z - y)).mean(), YR, None, None, {}),
 "mse_sum_div": (lambda s, z, y, *_: (z - y).square().sum() / (B * C), YR, None, None, {}),
 "mse_sumfeat_meanbatch": (lambda s, z, y, *_: (z - y).square().sum(-1).mean(), YR, None, None, {}),
 "mse_half": (lambda s, z, y, *_: 0.5 * (z - y).square().mean(), YR, None, None, {}),
 "mse_declared": (None, YR, MSE, lambda z, y: F.mse_loss(z, y), {}),
 # --- CE spellings
 "ce_declared": (None, YI, CROSS_ENTROPY, lambda z, y: F.cross_entropy(z, y), {}),
 "ce_declared_smooth": (None, YI, CROSS_ENTROPY, lambda z, y: F.cross_entropy(z, y, label_smoothing=eps), {}),
 "ce_declared_weight": (None, YI, CROSS_ENTROPY, lambda z, y: F.cross_entropy(z, y, weight=CW), {}),
 "ce_declared_ignore": (None, YI, CROSS_ENTROPY, lambda z, y: F.cross_entropy(z, torch.where(y == 0, -100, y)), {}),
 "ce_fn": (lambda s, z, y, *_: F.cross_entropy(z, y), YI, None, None, {}),
 "ce_fn_smooth": (lambda s, z, y, *_: F.cross_entropy(z, y, label_smoothing=eps), YI, None, None, {}),
 "ce_logsoftmax_nll": (lambda s, z, y, *_: F.nll_loss(F.log_softmax(z, -1), y), YI, None, None, {}),
 "ce_log_softmax_onehot": (lambda s, z, y, *_: -(y * torch.log_softmax(z, -1)).sum(-1).mean(), YO, None, None, {}),
 "ce_log_of_softmax": (lambda s, z, y, *_: -(y * torch.log(torch.softmax(z, -1))).sum(-1).mean(), YO, None, None, {}),
 "ce_manual_exp": (lambda s, z, y, *_: (torch.log(torch.exp(z).sum(-1)) - (y * z).sum(-1)).mean(), YO, None, None, {}),
 "ce_manual_exp_smooth": (lambda s, z, y, *_: (torch.log(torch.exp(z).sum(-1)) - (smooth(y) * z).sum(-1)).mean(), YO, None, None, {}),
 "ce_manual_exp_weight": (lambda s, z, y, *_: ((torch.log(torch.exp(z).sum(-1)) - (y * z).sum(-1)) * (y * CW).sum(-1)).sum() / (y * CW).sum(), YO, None, None, {}),
 "ce_manual_exp_ignore": (lambda s, z, y, *_: ((torch.log(torch.exp(z).sum(-1)) - (y * z).sum(-1)) * (1 - y[:, 0])).sum() / (1 - y[:, 0]).sum(), YO, None, None, {}),
 "ce_logsumexp": (lambda s, z, y, *_: (torch.logsumexp(z, -1) - (y * z).sum(-1)).mean(), YO, None, None, {}),
 # --- BCE with logits
 "bce_fn": (lambda s, z, y, *_: F.binary_cross_entropy_with_logits(z, y), YO, None, None, {}),
 "bce_softplus": (lambda s, z, y, *_: (F.softplus(z) - y * z).mean(), YO, None, None, {}),
 "bce_log1pexp": (lambda s, z, y, *_: (torch.log(1 + torch.exp(z)) - y * z).mean(), YO, None, None, {}),
 "bce_logsigmoid": (lambda s, z, y, *_: -(y * F.logsigmoid(z) + (1 - y) * F.logsigmoid(-z)).mean(), YO, None, None, {}),
 "bce_log_sigmoid": (lambda s, z, y, *_: -(y * torch.log(torch.sigmoid(z)) + (1 - y) * torch.log(1 - torch.sigmoid(z))).mean(), YO, None, None, {}),
 # --- KL
 "kl_fn": (lambda s, z, y, *_: F.kl_div(F.log_softmax(z, -1), y, reduction="batchmean"), YP, None, None, {}),
 "kl_manual": (lambda s, z, y, *_: (y * (torch.log(y) - torch.log(torch.softmax(z, -1)))).sum(-1).mean(), YP, None, None, {}),
 "kl_manual_exp": (lambda s, z, y, *_: (torch.log(torch.exp(z).sum(-1)) - (y * z).sum(-1) + (y * torch.log(y)).sum(-1)).mean(), YP, None, None, {}),
 # --- multi-task / auxiliary
 "multi_mse_w": (lambda s, z, y, h1, h2: (z - y).square().mean() + 0.3 * (s.aux(h2) - y).square().mean(), YR, None, None, {"aux": True}),
 "aux_mid_mse": (lambda s, z, y, h1, h2: (z - y).square().mean() + 0.3 * (s.aux(h1) - y).square().mean(), YR, None, None, {"aux": True}),
 "multi_mse_ce": (lambda s, z, y, h1, h2: (z - y).square().mean() + 0.3 * (torch.log(torch.exp(s.aux(h2)).sum(-1)) - (y * s.aux(h2)).sum(-1)).mean(), YO, None, None, {"aux": True}),
 "multi_sumred_meanred": (lambda s, z, y, h1, h2: (z - y).square().sum(-1).mean() + (s.aux(h2) - y).square().mean(), YR, None, None, {"aux": True}),
 "multi_learned_w": (lambda s, z, y, h1, h2: torch.exp(-s.t) * (z - y).square().mean() + s.t + (s.aux(h2) - y).square().mean(), YR, None, None, {"aux": True, "temp": True}),
 "mse_plus_l2act": (lambda s, z, y, h1, h2: (z - y).square().mean() + 0.1 * h2.square().mean(), YR, None, None, {}),
 "mse_plus_l2act_sum": (lambda s, z, y, h1, h2: (z - y).square().mean() + 0.1 * h2.square().sum(-1).mean(), YR, None, None, {}),
 # --- InfoNCE (learned temperature); y unused but kept as an input
 "infonce_temp": (lambda s, z, y, h1, h2: (torch.log(torch.exp((z @ z.T) * torch.exp(s.t)).sum(-1)) - torch.diagonal((z @ z.T) * torch.exp(s.t))).mean() + 0 * y.mean(), YR, None, None, {"temp": True}),
 "infonce_norm_temp": (lambda s, z, y, h1, h2: F.cross_entropy(F.normalize(h2, dim=-1) @ F.normalize(h1, dim=-1).T * torch.exp(s.t), torch.arange(B)) + 0 * y.float().mean(), YR, None, None, {"temp": True}),
 "temp_ce": (lambda s, z, y, *_: (torch.log(torch.exp(z * torch.exp(s.t)).sum(-1)) - (y * z * torch.exp(s.t)).sum(-1)).mean(), YO, None, None, {"temp": True}),
}

YW = lambda w: torch.randn(B, w, generator=torch.Generator().manual_seed(7))
YWB = lambda w: (torch.rand(B, w, generator=torch.Generator().manual_seed(7)) < 0.5).float()
WIDE = {"classes": lambda w: w}
CASES.update({
 # --- output dim = width: the feature reduction (mean vs sum) is read
 "wide_mse_mean": (lambda s, z, y, *_: (z - y).square().mean(), YW, None, None, WIDE),
 "wide_mse_sumfeat": (lambda s, z, y, *_: (z - y).square().sum(-1).mean(), YW, None, None, WIDE),
 "wide_mse_meanfeat_mean": (lambda s, z, y, *_: (z - y).square().mean(-1).mean(), YW, None, None, WIDE),
 "wide_mse_declared": (None, YW, MSE, lambda z, y: F.mse_loss(z, y), WIDE),
 "wide_bce_softplus": (lambda s, z, y, *_: (F.softplus(z) - y * z).mean(), YWB, None, None, WIDE),
 "wide_bce_softplus_sum": (lambda s, z, y, *_: (F.softplus(z) - y * z).sum(-1).mean(), YWB, None, None, WIDE),
 "wide_multi_inside": (lambda s, z, y, h1, h2: ((z - y).square() + 0.3 * (s.aux(h2) - y).square()).mean(), YW, None, None, {**WIDE, "aux": True}),
 # --- multi-task / auxiliary spelled inside the one reduction
 "multi_inside": (lambda s, z, y, h1, h2: ((z - y).square() + 0.3 * (s.aux(h2) - y).square()).mean(), YR, None, None, {"aux": True}),
 "aux_mid_inside": (lambda s, z, y, h1, h2: ((z - y).square() + 0.3 * (s.aux(h1) - y).square()).mean(), YR, None, None, {"aux": True}),
 "multi_cat": (lambda s, z, y, h1, h2: torch.cat([z - y, 0.3 * (s.aux(h2) - y)], -1).square().mean(), YR, None, None, {"aux": True}),
 "multi_mse_bce_inside": (lambda s, z, y, h1, h2: ((z - y).square() + 0.3 * (F.softplus(s.aux(h2)) - y * s.aux(h2))).mean(), YO, None, None, {"aux": True}),
 "multi_tuple": (lambda s, z, y, h1, h2: ((z - y).square().mean(), (s.aux(h2) - y).square().mean()), YR, None, None, {"aux": True}),
 "mse_l2act_inside": (lambda s, z, y, h1, h2: ((z - y).square().sum(-1) + 0.1 * h2.square().mean(-1)).mean(), YR, None, None, {}),
 "mse_l2act_inside_sum": (lambda s, z, y, h1, h2: ((z - y).square().sum(-1) + 0.1 * h2.square().sum(-1)).mean(), YR, None, None, {}),
 "multi_learned_inside": (lambda s, z, y, h1, h2: ((z - y).square() * torch.exp(s.t) + (s.aux(h2) - y).square()).mean(), YR, None, None, {"aux": True, "temp": True}),
 # --- weights, masks, smoothing, temperature on BCE / MSE
 "mse_weighted": (lambda s, z, y, *_: ((z - y).square() * CW).mean(), YR, None, None, {}),
 "mse_inner_half": (lambda s, z, y, *_: (0.5 * (z - y).square()).mean(), YR, None, None, {}),
 "bce_weighted": (lambda s, z, y, *_: ((F.softplus(z) - y * z) * CW).mean(), YO, None, None, {}),
 "bce_smooth": (lambda s, z, y, *_: (F.softplus(z) - smooth(y) * z).mean(), YO, None, None, {}),
 "bce_mask": (lambda s, z, y, *_: ((F.softplus(z) - y * z) * (1 - y[:, :1])).mean(), YO, None, None, {}),
 "bce_temp": (lambda s, z, y, *_: (F.softplus(z * torch.exp(s.t)) - y * z * torch.exp(s.t)).mean(), YO, None, None, {"temp": True}),
 "mse_temp": (lambda s, z, y, *_: (z * torch.exp(s.t) - y).square().mean(), YR, None, None, {"temp": True}),
 "mse_temp_plain": (lambda s, z, y, *_: (z * (1 + s.t) - y).square().mean(), YR, None, None, {"temp": True}),
 "brier": (lambda s, z, y, *_: (torch.softmax(z, -1) - y).square().mean(), YO, None, None, {}),
 "bce_sigmoid_mse": (lambda s, z, y, *_: (torch.sigmoid(z) - y).square().mean(), YO, None, None, {}),
 # --- targets at the output's init value: the cotangent vanishes with the output
 "mse_declared_zero_target": (None, torch.zeros(B, C), MSE, lambda z, y: F.mse_loss(z, y), {}),
 "mse_zero_target": (lambda s, z, y, *_: (z - y).square().mean(), torch.zeros(B, C), None, None, {}),
 "sq_nolabel": (lambda s, z, y, *_: z.square().mean(), YR, None, None, {}),
 "ce_declared_C2": (None, torch.randint(0, 2, (B,)), CROSS_ENTROPY, lambda z, y: F.cross_entropy(z, y), {"classes": lambda w: 2}),
 "ce_declared_C1": (None, torch.zeros(B, dtype=torch.long), CROSS_ENTROPY, lambda z, y: F.cross_entropy(z, y), {"classes": lambda w: 1}),
})

CASES.update({
 # --- targets that are the model's own values: the cotangent follows the heads' scale
 "distill_detach": (lambda s, z, y, h1, h2: (z - s.aux(h2).detach()).square().mean() + 0 * y.mean(), YR, None, None, {"aux": True}),
 "distill_detach_plus": (lambda s, z, y, h1, h2: ((z - s.aux(h2).detach()).square() + (s.aux(h2) - y).square()).mean(), YR, None, None, {"aux": True}),
 "consistency": (lambda s, z, y, h1, h2: ((z - s.aux(h2)).square() + 0 * y).mean(), YR, None, None, {"aux": True}),
 "consistency_plus": (lambda s, z, y, h1, h2: ((z - s.aux(h2)).square() + (z - y).square()).mean(), YR, None, None, {"aux": True}),
 "bce_soft_self": (lambda s, z, y, h1, h2: (F.softplus(z) - torch.sigmoid(s.aux(h2)).detach() * z + 0 * y).mean(), YR, None, None, {"aux": True}),
})


def slope(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def run(name, optimizer=ADAM):
    loss, y, objective, reference, kw = CASES[name]
    target = y if callable(y) else (lambda w: y)
    wrapped = loss if loss is not None else (lambda s, z, y, *_: z)
    build = lambda w: M(w, wrapped, **kw)
    try:
        tr = trace(build, lambda m: (X, target(m.fc1.out_features)), widths=(4, 8),
                   layouts={"x": "BF", "y": "BF" if target(4).dim() == 2 else "B"},
                   objective=objective)
        d = derive_for(tr.graph, optimizer)
        rules = parameterize(d, optimizer)
    except Exception as e:
        print(f"RESULT {name}: REFUSED {type(e).__name__}: {str(e)[:500]}")
        return
    print(format_table(rules))
    print("objectives:", dict(tr.graph.objectives))
    grads = {}
    for w in WIDTHS:
        for seed in SEEDS:
            torch.manual_seed(100 + seed)
            model = build(w)
            scale = {"width": w}
            tr.apply_multipliers(model, rules, scale, factors=d.factors, branches=factor_branches(d))
            tr.init_(model, rules, scale)
            out = model(X, target(w))
            (out if reference is None else reference(out, target(w))).backward()
            for pname, p in ((k, v) for k, v in model.named_parameters() if v.grad is not None):
                grads.setdefault(pname, {}).setdefault(w, []).append(p.grad.double().square().mean().sqrt().item())
    bad = []
    for pname, by in grads.items():
        rms = [sum(v) / len(v) for v in by.values()]
        spread = max(max(v) / min(v) for v in by.values()) if min(min(v) for v in by.values()) > 0 else float("inf")
        got = slope(WIDTHS, rms) if min(rms) > 0 else float("nan")
        e = rules[pname].eps
        want = float(dict(e.powers).get("width", 0)) if hasattr(e, "powers") else None
        flag = "" if want is not None and abs(got - want) < 0.2 else "  <-- MISMATCH"
        if flag:
            bad.append(pname)
        print(f"  {pname:12s} grad rms {['%.3g' % r for r in rms]} seed-spread x{spread:.2f} slope {got:+.2f} engine eps {e}{flag}")
    print(f"RESULT {name}: ANSWERED {'MISMATCH ' + ','.join(bad) if bad else 'ok'} | " +
          " ".join(f"{p}:lr={r.lr},eps={r.eps},init={r.init_std},mult={r.multiplier}" for p, r in rules.items()))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    run(sys.argv[1], SGD if len(sys.argv) > 2 else ADAM)
