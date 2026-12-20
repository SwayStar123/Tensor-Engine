"""python -m tools.calculus_coverage — one export sandwich per installed Core ATen overload.

Count the middle node only. A successful solve with even one executed hand hook is hand;
the JSON separates that debt from the exponent RuleSet and first-step reader.
"""
import inspect
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch._higher_order_ops
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from tensor_engine import ADAM, MSE, Chain, core, derive_for, frontend, parameterize, trace
from tensor_engine.assumptions import DataLaw
from tensor_engine.calculus import STOCK_TRANSFORMS, Transform
from tensor_engine.defn import linear_step
from tensor_engine.errors import REFUSALS
from tensor_engine.fx_ops import Written
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import Primitive
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS

ROOT = Path(__file__).resolve().parents[1]
BATCH, WIDTHS = 3, (8, 16)


def universe():
    for name in sorted(torch._C._dispatch_get_all_op_names()):
        if name.startswith("aten::"):
            packet, _, overload = name[6:].partition(".")
            op = getattr(getattr(torch.ops.aten, packet), overload or "default")
            if torch.Tag.core in op.tags:
                yield op


class NoProbe(Exception):
    pass


def arguments(schema, n, batched):
    """Use the activation for peer tensors, the feature axis for reductions."""
    fields = {a.name: a for a in schema.arguments}
    spatial = 0
    for key in ("kernel_size", "output_size", "padding"):
        if key in fields:
            spatial = (fields[key].N or 2) // (2 if key == "padding" else 1)
            break
    if "output_padding" in fields:
        spatial = 1
    shape = (BATCH, n // 2**spatial, *([2] * spatial)) if spatial else (BATCH, n)
    if batched:
        shape = (BATCH, 1, n)
    sizes = dict(size=shape, stride=[n, 1], dims=[1, 0], dim=[1], repeats=[1, 2],
                 split_sizes=[n // 2] * 2, normalized_shape=[n], pad=[1, 1])
    if spatial:
        sizes.update(stride=[1] * spatial, dilation=[1] * spatial, padding=[0] * spatial,
                     output_padding=[0] * spatial, kernel_size=[2] * spatial, output_size=[1] * spatial)
        if "padding" in fields and fields["padding"].N == 2 * spatial:
            sizes["padding"] = [1] * (2 * spatial)
    if "kernel_size" in fields and "output_size" in fields:  # one flattened patch
        shape = (BATCH, n, 1)
        sizes["output_size"] = sizes["kernel_size"]
    values = dict(dim=-1, index=0, N=BATCH, C=n, HxW=1, training=True, train=True,
                  eps=1e-5, p=0.25, rounding_mode="trunc")
    args, kwargs = [], {}
    for a in schema.arguments:
        key, kind = a.name, str(a.type)
        if a.alias_info and a.alias_info.is_write:
            raise NoProbe(f"writable argument {key}")
        if a.has_default_value() and key != "min":
            if key == "dim" and a.default_value == 0:
                kwargs[key] = -1
            if key == "keepdim":
                kwargs[key] = True
            continue
        if key in ("index", "indices", "mask", "condition", "grid", "running_mean", "running_var",
                   "grad_output", "grad_out", "offsets") and "Tensor" in kind:
            raise NoProbe(f"requires a specific {kind} for {key}")
        if kind == "Tensor" or kind == "Optional[Tensor]" and key == "min":
            value = "matrix" if key == "mat2" else "x"
            if key == "src" and "index" in fields:
                value = "slice"
        elif kind == "List[Tensor]":
            value = "peers"
        elif key in sizes and "List" in kind:
            value = sizes[key]
        elif key in values:
            value = values[key]
        elif kind.startswith("Optional") and key != "min":
            value = None
        elif kind in ("int", "bool", "float", "number", "Optional[number]"):
            value = {"int": 1, "bool": False, "float": 0.25}.get(kind, 2)
        else:
            raise NoProbe(f"cannot generate {a}")
        if a.kwarg_only:
            kwargs[key] = value
        else:
            args.append(value)
    if "x" not in args and "peers" not in args:
        raise NoProbe("no activation input")
    return shape, args, kwargs


class Dispatch(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(func)
        return func(*args, **(kwargs or {}))


class Sandwich(nn.Module):
    def __init__(self, n, op=None, fn=torch.tanh, batched=False):
        super().__init__()
        self.left = nn.Linear(n, n, bias=False)
        self.fn = fn
        self.shape, self.args, self.kwargs = (arguments(op._schema, n, batched) if op else
                                              ((BATCH, n), ["x"], {}))
        self.batched = batched
        x = torch.ones(self.shape)
        with Dispatch() as seen:
            y = self.middle(x)
        if op and fn is not op and seen.calls != [op]:
            raise NoProbe("different overload")
        self.unpack = isinstance(y, (list, tuple))
        if self.unpack:
            y = y[0]
        if not isinstance(y, torch.Tensor) or not y.numel():
            raise NoProbe("no nonempty tensor result")
        self.real = y.is_complex()
        self.cast = not (self.real or y.is_floating_point())
        self.reshape = y.ndim != 2 or y.size(0) != BATCH
        self.columns = y.numel() // BATCH if y.numel() % BATCH == 0 else y.numel()
        self.right = nn.Linear(self.columns, 1, bias=False)

    def middle(self, x):
        args = []
        for a in self.args:
            if a == "matrix":
                a = x.transpose(-1, -2) if self.batched else self.left.weight
            elif a == "slice":
                a = x[:, 0]
            elif a == "x":
                a = x
            elif a == "peers":
                a = [x, x]
            args.append(a)
        return self.fn(*args, **self.kwargs)

    def forward(self, x):
        x = self.left(x)
        y = self.middle(x.reshape(self.shape) if len(self.shape) != 2 else x)
        if self.unpack:
            y = y[0]
        if self.real:
            y = y.real
        if self.cast:
            y = y.float()
        return self.right(y.reshape(-1, self.columns) if self.reshape else y)


def probe(op):
    # Dynamo retains Python targets. Use a public spelling only for a verified one-op dispatch.
    name = op._schema.name.split("::")[1]
    for batched in (False, True) if any(a.name == "mat2" for a in op._schema.arguments) else (False,):
        for fn in (getattr(torch, name, None), getattr(nn.functional, name, None), op):
            if not callable(fn):
                continue
            try:
                def build(width, fn=fn, batched=batched):
                    return Sandwich(width, op, fn, batched)
                for n in WIDTHS:
                    build(n)(torch.randn(BATCH, n))
                return build
            except (TypeError, RuntimeError, ValueError, NoProbe) as error:
                reason = str(error).split("\n")[0]
    raise NoProbe(reason)


hooks = json.loads((ROOT / "tests/primitive_hooks.json").read_text())["hooks"]
overrides = {}
for hook, kinds in hooks.items():
    for kind in kinds:
        method = getattr(type(PRIMITIVES[kind]), hook)
        if inspect.isfunction(method):
            overrides[method.__code__, kind] = hook


class Evidence:
    """Follow the probe's export call site through the builder into the actual rule calls."""
    def __init__(self):
        self.rules = defaultdict(set)
        self.nodes = {}
        self.transforms = set()
        self.targets = set()
        self.parts = set()
        self.recording = False

    def profile(self, frame, event, result):
        if event not in ("call", "return"):
            return
        code = frame.f_code
        if code.co_name not in watched:
            return
        if code is frontend._Recorder.run_node.__code__:
            node = frame.f_locals["n"]
            self.recording = event == "call" and "self.fn(" in (node.stack_trace or "")
            if self.recording:
                self.targets.add(node.target)
        elif self.recording and code is DISPATCH:
            self.parts.add(frame.f_locals["func"])
        elif code is frontend._Builder.visit.__code__:
            local = frame.f_locals
            if "self.fn(" in (local["n1"].stack_trace or ""):
                ops = local["self"].g.ops
                if event == "call":
                    self.start = len(ops)
                else:
                    for op in ops[self.start:]:
                        self.nodes[op.output.name] = op.kind
        elif event == "return" and result is not None and code is Primitive._rules.__code__:
            op = frame.f_locals["op"]
            self.rules[op.output.name].add(f"RuleSet {result.name}: {result.source or 'hand'}")
        elif event == "return" and result is not None and code is linear_step.step_rule.__code__:
            self.rules[frame.f_locals["op"].output.name].add("defn.linear_step")
        elif event == "call":
            if code.co_name in ("entry", "eps", "first_step") and isinstance(frame.f_locals.get("self"), Transform):
                self.transforms.add(code.co_qualname)
            if code in hook_codes and (op := frame.f_locals.get("op")) is not None:
                if hook := overrides.get((code, op.kind)):
                    self.rules[op.output.name].add(f"hook {op.kind}.{hook}")

    def report(self, op, status, reason):
        if op is None:
            rules = sorted(self.transforms)
            derived = any(s.endswith(".first_step") for s in rules) and any(s.endswith(".entry") for s in rules)
        else:
            rules = {name: sorted(self.rules[name]) for name in self.nodes}
            derived = bool(rules) and all("defn.linear_step" in fired and any(s.startswith("RuleSet ") for s in fired)
                                          and not any(s.startswith("hook ") or s.endswith(": hand") for s in fired)
                                          for fired in rules.values())
        if not status:
            status = "derived" if derived else "hand"
            reason = "term/transform" if derived else "hand rule or hook" if rules else "frontend only (no term)"
        row = {"class": status, "reason": reason, "rules": rules}
        if op:
            row["export"] = sorted(getattr(t, "__qualname__", str(t)) for t in self.targets)
        if op and op not in self.targets and op not in self.parts and self.parts:
            row.update({"class": "decomposed", "parts": sorted(map(str, self.parts)), "worst": status})
        return row


hook_codes = {code for code, _ in overrides}
DISPATCH = inspect.unwrap(Written.__torch_dispatch__).__code__
watched = {code.co_name for code in hook_codes} | {"entry", "eps", "first_step", "visit", "run_node",
                                                   DISPATCH.co_name, "_rules", "step_rule"}


def run(build, stock):
    traced = trace(build, lambda m: (torch.randn(BATCH, m.left.in_features),), WIDTHS, {"x": "BF"},
                   objective=MSE, use_export=True)
    optimizer, betas, lr = ADAM, DEFAULT_BETAS, 1.
    if stock:
        model = build(WIDTHS[0])
        defaults = stock(model.parameters()).defaults
        transform = next((t for t in STOCK_TRANSFORMS if getattr(torch.optim, t.stock) is stock), None)
        if transform is None:
            return "refused", "no torch.optim binding in calculus.STOCK_TRANSFORMS"
        optimizer = Chain(transform)
        lr = defaults["lr"]
        betas = defaults.get("betas", (defaults.get("momentum", 0.), 0.))
    d = derive_for(traced.graph, optimizer)
    rules = parameterize(d, optimizer)
    if stock:
        traced.apply_multipliers(model, rules, traced.bases, factors=d.factors)
        stock(traced.param_groups(model, rules, traced.bases, lr, defaults.get("eps"), optimizer,
                                  defaults.get("weight_decay"), reference=traced.bases, base_betas=betas, stock=True))
    shape = Shape(traced.base_sizes, traced.ratios(traced.bases), {})
    step_constants(GraphModel(traced.graph, d, rules, shape), optimizer, batch=BATCH, betas=betas,
                   base_lr=lr, data=DataLaw(gaussian_target_rms=1.))
    return None, None


def measure(op=None, stock=None):
    evidence = Evidence()
    previous = sys.getprofile()
    try:
        build = probe(op) if op else Sandwich
        sys.setprofile(evidence.profile)
        status, reason = run(build, stock)
    except NoProbe as error:
        status, reason = "no_probe", str(error)
    except REFUSALS as error:
        status, reason = "refused", str(error)
    except Exception as error:
        status, reason = "crash", f"{type(error).__name__}: {error}".split("\n")[0]
    finally:
        sys.setprofile(previous)
    return evidence.report(op, status, reason)


def summary(rows):
    counts = Counter(row["class"] for row in rows.values())
    d, n = counts["derived"], len(rows)
    return f"derived {d} / {n} ({100*d/n:.1f}%)" + "".join(
        f", {k} {counts[k]}" for k in ("hand", "decomposed", "refused", "crash", "no_probe"))


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    sha = subprocess.check_output(["git", "merge-base", "origin/master", "HEAD"], cwd=ROOT, text=True).strip()
    optimizers = {cls for cls in vars(torch.optim).values() if inspect.isclass(cls)
                  and cls is not torch.optim.Optimizer and issubclass(cls, torch.optim.Optimizer)}
    ops = {str(op): measure(op) for op in universe()}
    opts = {cls.__name__: measure(stock=cls) for cls in sorted(optimizers, key=lambda c: c.__name__)}
    data = dict(master=sha, torch=torch.__version__, verified_core=core.available(), aten=ops, optimizers=opts,
                higher_order=sorted(torch._ops._higher_order_ops))
    short = subprocess.check_output(["git", "rev-parse", "--short", sha], cwd=ROOT, text=True).strip()
    path = ROOT / "results" / "coverage" / f"{short}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"core ATen: {summary(ops)} | optimizers: {summary(opts)}")
    groups = defaultdict(list)
    for name, row in (ops | opts).items():
        status = row.get("worst", row["class"])
        if status in ("refused", "crash"):
            groups[status, row["reason"]].append(name)
    for (status, reason), names in sorted(groups.items(), key=lambda item: -len(item[1])):
        print(f"{status} ({len(names)}) {reason}: {', '.join(names)}")


if __name__ == "__main__":
    main()
