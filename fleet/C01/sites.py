"""F200-C01 part A: by execution, the eps each RMSNorm site uses. `torch.nn.functional.rms_norm` is wrapped (nn.RMSNorm
calls it too); per call it records the input dtype and measures the eps actually applied by probing the SAME call path
(same dtype, same autocast state, same eps argument) with a constant row c: y = c / sqrt(c^2 + eps) gives
eps = c^2 (1/y^2 - 1). Two probes (c^2 near float32's eps and near bfloat16's) resolve either value."""
import json
import math
import sys
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.models.frontier import REDUCED  # noqa: E402
from experiments.models.llama import Llama  # noqa: E402

ORIGINAL = F.rms_norm
EPS = {str(t): torch.finfo(t).eps for t in (torch.float32, torch.bfloat16, torch.float16, torch.float64)}
CALLS, STACK = [], []


def measured_eps(x, shape, eps):
    """The eps the call path applies to an input like ``x``, from two constant probes."""
    found = []
    for c in (2.0 ** -12, 2.0 ** -4):
        probe = torch.full_like(x[(slice(0, 1),) * (x.ndim - len(shape))], c)
        y = float(ORIGINAL(probe, shape, None, eps).double().reshape(-1)[0])
        found.append(c * c * (1 / (y * y) - 1) if y > 0 else math.inf)
    # the probe whose c^2 is nearest its own reading is the resolved one
    return min(zip((2.0 ** -24, 2.0 ** -8), found), key=lambda pair: abs(math.log(max(pair[1], 1e-300) / pair[0])))[1]


def wrapped(input, normalized_shape, weight=None, eps=None):
    out = ORIGINAL(input, normalized_shape, weight, eps)
    shape = tuple(normalized_shape)
    applied = measured_eps(input, shape, eps)
    moment = input.detach().double().pow(2).mean(tuple(range(-len(shape), 0)))
    frame = next(f for f in reversed(traceback.extract_stack()[:-1]) if "experiments/models" in f.filename
                 or "torch/nn/modules/normalization" in f.filename)
    functional = "experiments/models" in frame.filename
    CALLS.append({"module": STACK[-1], "functional": functional,
                  "where": f"{Path(frame.filename).name}:{frame.lineno}" if functional else "nn.RMSNorm",
                  "eps_arg": eps, "input_dtype": str(input.dtype), "output_dtype": str(out.dtype),
                  "weight_dtype": None if weight is None else str(weight.dtype),
                  "applied_eps": applied,
                  "applied_is": min(EPS, key=lambda k: abs(math.log(max(applied, 1e-300) / EPS[k]))) if eps is None
                  else "explicit",
                  "min_row_moment": float(moment.min()), "median_row_moment": float(moment.median())})
    return out


def run(net, idx, mode):
    """One forward in ``mode``; the recorded calls in execution order."""
    CALLS.clear()
    hooks = []
    for name, module in net.named_modules():
        hooks.append(module.register_forward_pre_hook(lambda m, a, name=name: STACK.append(name)))
        hooks.append(module.register_forward_hook(lambda m, a, o: STACK.pop() and None))
    F.rms_norm = wrapped
    try:
        with torch.no_grad():
            if mode == "float32":
                net(idx)
            elif mode == "autocast_bf16":
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    net(idx)
            else:   # weights cast, no autocast
                net.to(torch.bfloat16)(idx)
    finally:
        F.rms_norm = ORIGINAL
        for hook in hooks:
            hook.remove()
    return [dict(call) for call in CALLS]


def rule():
    """torch's default-eps rule, on bare calls: finfo(input dtype).eps, whatever the autocast state."""
    rows = []
    norm = torch.nn.RMSNorm(8)
    for dtype in (torch.float32, torch.bfloat16):
        for autocast in (False, True):
            x = torch.randn(4, 8, dtype=dtype)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                out_f = F.rms_norm(x, (8,))
                out_m = norm(x)
                rows.append({"input_dtype": str(dtype), "autocast": autocast,
                             "F.rms_norm_out": str(out_f.dtype), "F.rms_norm_eps": measured_eps(x, (8,), None),
                             "nn.RMSNorm_out": str(out_m.dtype), "finfo_eps": torch.finfo(dtype).eps})
    return rows


MODELS = {name: (lambda name=name: REDUCED[name].build(**REDUCED[name].defaults), REDUCED[name].seq, 256)
          for name in ("deepseek_v41", "deepseek_v41_headwise", "kimi_k3")}
MODELS["llama_dense_qknorm"] = (lambda: Llama(64, 2, 64, 32), 32, 64)

report = {"torch": torch.__version__, "finfo_eps": EPS, "rule": rule(), "models": {}}
graph_sites = {}
for name, (build, seq, vocab) in MODELS.items():
    per_mode = {}
    for mode in ("float32", "autocast_bf16", "weights_bf16"):
        torch.manual_seed(0)
        net = build()
        per_mode[mode] = run(net, torch.randint(0, vocab, (2, seq)), mode)
    report["models"][name] = per_mode
    # graph-op keys for crossovers.py: a gained norm is named by its weight, a functional one by fx's call order
    sites, functional = {}, 0
    for call in per_mode["autocast_bf16"]:
        if call["functional"]:
            key = "rms_norm" + (f"_{functional}" if functional else "")
            functional += 1
        else:
            key = call["module"] + ".weight"
        sites[key] = call["input_dtype"]
    graph_sites[name] = sites
here = Path(__file__).parent
(here / "sites_report.json").write_text(json.dumps(report, indent=1))
(here / "sites.json").write_text(json.dumps(graph_sites, indent=1))

print("rule (bare calls):")
for row in report["rule"]:
    print("  ", row)
for name, per_mode in report["models"].items():
    print(f"\n== {name}")
    print(f"{'#':>3} {'module':38} {'where':16} | {'f32 run':>9} | {'autocast in':>14} {'eps applied':>11} {'is':>14} "
          f"{'min moment':>10} | {'weights-bf16 eps':>16}")
    for i, (a, b, c) in enumerate(zip(per_mode["float32"], per_mode["autocast_bf16"], per_mode["weights_bf16"])):
        print(f"{i:3d} {b['module'][:38]:38} {b['where']:16} | {a['applied_eps']:9.3g} | {b['input_dtype'][6:]:>14} "
              f"{b['applied_eps']:11.3g} {b['applied_is'][6:]:>14} {b['min_row_moment']:10.3g} | "
              f"{c['applied_eps']:16.3g}")
