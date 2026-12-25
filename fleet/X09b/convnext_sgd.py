"""F200-X09b task 3b: V23b's SGD own-update slopes of the ConvNeXt block layers at 5, 10, 20 and 50 steps, widths
32-512, through the shipped setup (init_, param_groups, EngineOptimizer; reference width 32, base lr 0.5 as V23b),
in float64 (layer scale 1e-6 puts the early MLP updates below float32 resolution). Own update: the layer re-run on its
init input with its trained weights, minus its init output (V23b's statistic); gamma's RMS is recorded beside it.
Variants move the shipped setup towards V23b's hand protocol one difference at a time: `lr0.1` (base lr 0.1),
`zero_bias` (every bias zeroed after init_), `head` (head.weight x 2.83: V23b anchored its init at width 32's torch
default, init_ at the traced width 4's), `hand` (zero biases and that head constant, at base lr 0.1), `hand_b1` (`hand` on one image instead of 16: post hoc,
tests the cross-sample explanation of `hand`'s slope).
Run: python fleet/X09b/convnext_sgd.py <seed> [variant] (writes out/convnext_sgd[_variant]_seed<seed>.json)"""
import json
import sys
import warnings

import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/v23")
from convnext import ConvNeXt  # noqa: E402
from tensor_engine import CROSS_ENTROPY, SGD, EngineOptimizer, derive_for, factor_branches, parameterize, trace  # noqa: E402

WIDTHS, STEPS, REFERENCE, BASE_LR = (32, 64, 128, 256, 512), (5, 10, 20, 50), {"width": 32}, 0.5
OWN = ("block0.dwconv", "block0.pwconv1", "block0.pwconv2", "block1.dwconv", "block1.pwconv1", "block1.pwconv2", "head")


def main(seed, variant=""):
    base_lr = 0.1 if variant in ("lr0.1", "hand", "hand_b1") else BASE_LR
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    example = torch.randn(2, 3, 32, 32)
    traced = trace(ConvNeXt, lambda m: (example,), widths=(4, 8), layouts={"x": "BCHW"}, objective=CROSS_ENTROPY)
    derivation = derive_for(traced.graph, SGD)
    rules = parameterize(derivation, SGD)
    gen = torch.Generator().manual_seed(1000 + seed)
    x = torch.randn(16, 3, 32, 32, generator=gen, dtype=torch.float64)
    y = torch.randint(0, 10, (16,), generator=gen)
    if variant == "hand_b1":
        x, y = x[:1], y[:1]
    rms = lambda t: t.square().mean().sqrt().item()
    results = {}
    for width in WIDTHS:
        torch.manual_seed(seed)
        model, scale = ConvNeXt(width), {"width": width}
        traced.apply_multipliers(model, rules, scale, factors=derivation.factors, branches=factor_branches(derivation))
        traced.init_(model, rules, scale)
        groups = traced.param_groups(model, rules, scale, base_lr=base_lr, optimizer=SGD, reference=REFERENCE,
                                     base_betas=(0.0, 0.0))
        with torch.no_grad():
            if variant in ("zero_bias", "hand", "hand_b1"):
                for name, p in model.named_parameters():
                    if name.endswith("bias"):
                        p.zero_()
            if variant in ("head", "hand", "hand_b1"):
                model.head.weight.mul_(8 ** 0.5)
        model.double()
        optimizer = EngineOptimizer(groups)
        inputs, init = {}, {}

        def record(key):
            def hook(module, args, output):
                inputs[key], init[key] = args[0].detach(), output.detach()
            return hook

        hooks = [model.get_submodule(k).register_forward_hook(record(k)) for k in OWN]
        with torch.no_grad():
            model(x)
        for hook in hooks:
            hook.remove()
        out = {"lr": {g["name"]: g["lr"] for g in groups}}
        for step in range(1, max(STEPS) + 1):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            if step in STEPS:
                with torch.no_grad():
                    out[step] = {k: rms(model.get_submodule(k)(inputs[k]) - init[k]) for k in OWN}
                    out[step] |= {"block0.gamma": rms(model.block0.gamma), "block1.gamma": rms(model.block1.gamma),
                                  "loss": loss.item()}
        results[str(width)] = out
        print(width, flush=True)
    tag = f"_{variant}" if variant else ""
    with open(__file__.rsplit("/", 1)[0] + f"/out/convnext_sgd{tag}_seed{seed}.json", "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:])
