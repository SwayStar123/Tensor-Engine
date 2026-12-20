"""python -m tools.calculus_coverage — one export sandwich per installed Core ATen overload.

Count only the middle call. Unbound public descriptors are not stock implementations.
"""
import inspect
import json
import subprocess
import sys
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import torch._higher_order_ops
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

import tensor_engine as engine
from tensor_engine import ADAM, MSE, Chain, core, derive_for, frontend, parameterize, trace
from tensor_engine.assumptions import DataLaw
from tensor_engine.calculus import STOCK_TRANSFORMS, Transform, Wrapper
from tensor_engine.defn import linear_step
from tensor_engine.errors import REFUSALS
from tensor_engine.graph import Op
from tensor_engine.onset import gradient_tracked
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
    """Use distinct projections for peer tensors, the feature axis for reductions."""
    fields = {a.name: a for a in schema.arguments}
    spatial = next(((fields[k].N or 2) // divisor for k, divisor in
                    (("kernel_size", 1), ("output_size", 1), ("padding", 2)) if k in fields), 0)
    shape = (BATCH, 1, n) if batched else (BATCH, n // 2**spatial, *([2] * spatial))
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
        key, argtype = a.name, str(a.type)
        if a.alias_info and a.alias_info.is_write:
            raise NoProbe(f"writable argument {key}")
        if a.has_default_value() and key != "min":
            if key in ("dim", "keepdim"):
                kwargs[key] = True if key == "keepdim" else [1] if "List" in argtype else -1
            continue
        if key in ("index", "indices", "mask", "condition", "grid", "running_mean", "running_var",
                   "grad_output", "grad_out", "offsets") and "Tensor" in argtype:
            raise NoProbe(f"requires a specific {argtype} for {key}")
        if argtype == "Tensor" or argtype == "Optional[Tensor]" and key == "min":
            value = "matrix" if key == "mat2" else "peer" if "x" in args else "x"
            if key == "src" and "index" in fields:
                value = "slice"
        elif argtype == "List[Tensor]":
            value = "peers"
        elif key in sizes and "List" in argtype:
            value = sizes[key]
        elif key in values:
            value = values[key]
        elif argtype.startswith("Optional") and key != "min":
            value = None
        elif argtype in ("int", "bool", "float", "number", "Optional[number]"):
            value = {"int": 1, "bool": False, "float": 0.25}.get(argtype, 2)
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
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(func)
        return func(*args, **(kwargs or {}))


class Sandwich(nn.Module):
    def __init__(self, n, op=None, fn=torch.tanh, batched=False):
        super().__init__()
        self.left = nn.Linear(n, n, bias=False)
        self.fn, self.batched = fn, batched
        self.shape, self.args, self.kwargs = arguments(op._schema, n, batched) if op else ((BATCH, n), ["x"], {})
        if any(a in ("peer", "peers", "slice") for a in self.args) or batched:
            self.peer = nn.Linear(n, n, bias=False)
        if "matrix" in self.args and not batched:
            self.matrix = nn.Linear(n, n, bias=False)
        for self.integral in (False, True) if fn is op else (False,):
            args = self.operands(torch.randn(BATCH, n))
            with torch.no_grad(), Dispatch() as seen:
                seen.calls = []
                try:
                    y = fn(*args, **self.kwargs)
                    break
                except (TypeError, RuntimeError, ValueError) as error:
                    reason = str(error).split("\n")[0]
        else:
            raise NoProbe(reason)
        if op and fn is not op and seen.calls != [op]:
            raise NoProbe("different overload")
        self.unpack = isinstance(y, (list, tuple))
        y = y[0] if self.unpack else y
        if not isinstance(y, torch.Tensor) or not y.numel():
            raise NoProbe("no nonempty tensor result")
        output = self.fn(*args, **self.kwargs)
        self.nondiff = not (output[0] if self.unpack else output).requires_grad
        self.real, self.cast = y.is_complex(), not y.is_floating_point()
        self.reshape = y.ndim != 2 or y.size(0) != BATCH
        self.right = nn.Linear(y.numel() // BATCH if y.numel() % BATCH == 0 else y.numel(), 1, bias=False)

    def operands(self, x):
        def project(layer):
            y = layer(x)
            y = y.long() if self.integral else y
            return y.reshape(self.shape) if len(self.shape) != 2 else y

        values = {"x": project(self.left)}
        if hasattr(self, "peer"):
            peer = values["peer"] = project(self.peer)
            values["peers"] = [values["x"], peer]
            if "slice" in self.args:
                values["slice"] = peer[:, 0]
        if "matrix" in self.args:
            values["matrix"] = peer.transpose(-1, -2) if self.batched else self.matrix.weight
        return [values.get(a, a) if isinstance(a, str) else a for a in self.args]

    def probe_site(self, args):
        return self.fn(*args, **self.kwargs)

    def forward(self, x):
        y = self.probe_site(self.operands(x))
        y = y[0] if self.unpack else y
        y = y.real if self.real else y.float() if self.cast else y
        return self.right(y.reshape(-1, self.right.in_features) if self.reshape else y)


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
                for n in (*WIDTHS, frontend._third_value("width", *WIDTHS)):
                    build(n)(torch.randn(BATCH, n))
                return build
            except NoProbe as error:
                reason = str(error)
    raise NoProbe(reason)


allowed = json.loads((ROOT / "tests/primitive_hooks.json").read_text())
dispatch = {(str(ROOT / path), key): path for path, keys in allowed["dispatch"].items() for key in keys}
overrides, attributes = {}, {}
for hook, keys in allowed["hooks"].items():
    for key in keys:
        cls = type(PRIMITIVES[key])
        method = getattr(cls, hook)
        if inspect.isfunction(method):
            overrides[method.__code__, cls] = f"{key}.{hook}"
        else:
            attributes[cls, hook] = f"{key}.{hook}"

delegate = Wrapper.entry.__code__
watched = {code.co_name for code, _ in overrides} | {"entry", "eps", "first_step", "visit", "_fx_trace",
                                                   "_rules", "step_rule"}


def middle(node):
    return "in probe_site" in (node.stack_trace or "")


class Evidence:
    """Follow the original export site through the builder into the actual rule calls."""
    def __init__(self):
        self.targets, self.sites, self.nodes, self.rules = {}, {}, defaultdict(set), defaultdict(set)
        self.terms, self.steps, self.hand, self.uncertain = set(), set(), set(), set()
        self.transforms, self.info = defaultdict(dict), {}
        self.visiting = self.transform = None

    def record(self, name, rule):
        self.rules[name].add(rule)
        self.hand.add(name)

    @contextmanager
    def attributes(self):
        # Non-callable overrides have no profile event. Observe reads without changing the value.
        def read(p, key):
            value = object.__getattribute__(p, key)
            if hook := attributes.get((type(p), key)):
                op = sys._getframe(1).f_locals.get("op")
                if op is not None:
                    self.record(op.output.name, f"attribute {hook}")
            return value
        # A kind read in a file allowlisted for this key is a possible dispatch, not proof of a hit.
        def observe(op, key):
            value = object.__getattribute__(op, key)
            if key == "kind":
                caller = sys._getframe(1)
                if path := dispatch.get((caller.f_code.co_filename, value)):
                    self.uncertain.add(op.output.name)
                    self.rules[op.output.name].add(f"dispatch read {path}:{caller.f_lineno}")
            return value
        with patch.object(Primitive, "__getattribute__", read), patch.object(Op, "__getattribute__", observe):
            yield

    def profile(self, frame, event, result):
        if event not in ("call", "return") or frame.f_code.co_name not in watched and frame.f_code is not delegate:
            return
        code, local = frame.f_code, frame.f_locals
        if code is frontend._fx_trace.__code__ and event == "return" and result is not None and not self.targets:
            self.sites = {n: n.name for n in local["exported"].graph.nodes if middle(n)}
            self.targets = {name: n.target for n, name in self.sites.items()}
        elif code is frontend._Builder.visit.__code__ and middle(local["n1"]):
            ops = local["self"].g.ops
            if event == "call":
                self.visiting = self.sites.get(local["n1"], local["n1"].name)
                self.start = len(ops)
            else:
                self.nodes[self.visiting].update(op.output.name for op in ops[self.start:])
                self.visiting = None
        elif event == "return" and result is not None and code is Primitive._rules.__code__:
            name = local["op"].output.name
            self.rules[name].add(f"RuleSet {result.name}: {result.source or 'hand'}")
            (self.hand if result.source is None else self.terms).add(name)
        elif event == "return" and result is not None and code is linear_step.step_rule.__code__:
            name = local["op"].output.name
            self.rules[name].add("defn.linear_step")
            self.steps.add(name)
        elif event == "call":
            owner = local.get("self")
            role = local.get("name") if code is delegate else code.co_name
            if role in ("entry", "eps", "first_step") and isinstance(owner, Transform):
                self.transforms[owner][role] = code.co_qualname + (f" -> {role}" if code is delegate else "")
            if hook := overrides.get((code, type(owner))):
                if "op" in local:
                    self.record(local["op"].output.name, f"hook {hook}")
                elif self.visiting and "node" in local:
                    self.record(self.visiting, f"hook {hook}")

    def verdict(self, site):
        names = self.nodes[site]
        if not names or any(n not in self.hand and (n not in self.terms or n not in self.steps or n in self.uncertain)
                            for n in names):
            return "no_probe"
        return "hand" if site in self.hand or names & self.hand else "derived"

    def report(self, op, stock, status, reason, failed=None):
        row = dict(self.info)
        if stock:
            calls = [v for t, v in self.transforms.items() if type(t) is type(self.transform)]
            rules = sorted({name for group in calls for name in group.values()})
            credit = "derived" if any({"entry", "first_step"} <= v.keys() for v in calls) else "no_probe"
        else:
            rules = {name: sorted(self.rules[name]) for site, names in self.nodes.items()
                     for name in names | {site} if self.rules[name]}
            row["export"] = {name: getattr(t, "__qualname__", str(t)) for name, t in self.targets.items()}
            parts = {site: self.verdict(site) for site in self.targets.keys() | self.nodes.keys()}
            if failed is not None:
                for site in parts:
                    if failed == site or failed in self.nodes[site]:
                        parts[site] = status
                        break
                else:
                    if status == "refused":
                        status, reason = "no_probe", f"outside probe site: {reason}"
            order = ("derived", "hand", "no_probe", "refused", "crash")
            credit = max(parts.values(), key=order.index, default="no_probe")
            if op not in self.targets.values() and any(torch.Tag.core in getattr(t, "tags", ())
                                                       for t in self.targets.values()):
                row.update(parts=parts, worst=credit)
                if not status or status in parts.values():
                    status = "decomposed"
        why = {"derived": "term/transform", "hand": "hand rule or hook", "no_probe": "incomplete rule attribution"}
        result = {**row, "class": status or credit, "reason": reason or why[credit], "rules": rules}
        if stock and self.transform and row["stock_binding"] == "unmapped":
            return {"class": "unmapped", "reason": "public descriptor only", "rules": [], "engine": result}
        return result


def run(build, stock, evidence):
    model = build(WIDTHS[0])
    if not stock:
        evidence.info.update(nondifferentiable=model.nondiff, integral_input=model.integral)
    traced = trace(build, lambda m: (torch.randn(BATCH, m.left.in_features),), WIDTHS, {"x": "BF"},
                   objective=MSE, use_export=True)
    optimizer, betas, lr = ADAM, DEFAULT_BETAS, 1.
    if stock:
        defaults = stock(model.parameters()).defaults
        transform = next((t for t in STOCK_TRANSFORMS if getattr(torch.optim, t.stock) is stock), None)
        # A public update descriptor is not a claim of torch implementation equivalence.
        optimizer = Chain(transform) if transform else getattr(engine, stock.__name__.upper(), None)
        evidence.info["stock_binding"] = "bound" if transform else "unmapped"
        if not isinstance(optimizer, Chain):
            return "unmapped", "no corresponding public descriptor or stock binding"
        evidence.transform = optimizer.transform
        evidence.info["descriptor"] = optimizer.name
        lr = defaults["lr"]
        betas = defaults.get("betas", (defaults.get("momentum", DEFAULT_BETAS[0]), DEFAULT_BETAS[1]))
    d = derive_for(traced.graph, optimizer)
    rules = parameterize(d, optimizer)
    if stock and transform and any(r.stock != transform.stock for r in rules.values()):
        return "unmapped", "rendered update has no matching stock binding"
    shape = Shape(traced.base_sizes, traced.ratios(traced.bases), {})
    step_constants(GraphModel(traced.graph, d, rules, shape), optimizer, batch=BATCH, betas=betas,
                   base_lr=lr, data=DataLaw(gaussian_target_rms=1.))
    if not stock:
        names = set().union(*evidence.nodes.values())
        emitted = [o for o in traced.graph.ops if o.output.name in names]
        evidence.info["kinds"] = sorted({o.kind for o in emitted})
        if model.nondiff and emitted:
            evidence.info["disconnected"] = not gradient_tracked(traced.graph)[emitted[-1].output.name]
    return None, None


def measure(op=None, stock=None):
    evidence = Evidence()
    previous, failed = sys.getprofile(), None
    try:
        build = probe(op) if op else Sandwich
        with evidence.attributes():
            sys.setprofile(evidence.profile)
            status, reason = run(build, stock, evidence)
    except NoProbe as error:
        status, reason = "no_probe", str(error)
    except Exception as error:
        if isinstance(error, REFUSALS):
            status, reason = "refused", str(error)
        else:
            status, reason = "crash", f"{type(error).__name__}: {error}".split("\n")[0]
        for frame, _ in traceback.walk_tb(error.__traceback__):
            if frame.f_code is frontend._Builder.visit.__code__:
                node = frame.f_locals["n1"]
                failed = evidence.sites.get(node, node.name)
            elif isinstance(node := frame.f_locals.get("op"), Op):
                failed = node.output.name
    finally:
        sys.setprofile(previous)
    return evidence.report(op, stock, status, reason, failed)


def summary(rows, extra=()):
    counts = Counter(row["class"] for row in rows.values())
    d, n = counts["derived"], len(rows)
    return f"derived {d} / {n} ({100*d/n:.1f}%)" + "".join(
        f", {k} {counts[k]}" for k in ("hand", "decomposed", "refused", "crash", "no_probe", *extra))


def main():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    torch.manual_seed(0)
    torch.set_num_threads(1)
    sha = git("merge-base", "origin/master", "HEAD")
    optimizers = {cls for cls in vars(torch.optim).values() if inspect.isclass(cls)
                  and cls is not torch.optim.Optimizer and issubclass(cls, torch.optim.Optimizer)}
    ops = {str(op): measure(op) for op in universe()}
    opts = {cls.__name__: measure(stock=cls) for cls in sorted(optimizers, key=lambda c: c.__name__)}
    discrete = Counter(r["class"] for r in ops.values() if r.get("nondifferentiable"))
    disconnected = sum(r.get("disconnected", False) for r in ops.values())
    descriptors = {key: r.get("engine", r) for key, r in opts.items()}
    kinds = sorted({k for row in ops.values() for k in row.get("kinds", ())})
    data = dict(master=sha, head=git("rev-parse", "HEAD"), torch=torch.__version__, verified_core=core.available(),
                aten=ops, optimizers=opts, handled_kinds=kinds, registered_kinds=sorted(PRIMITIVES),
                higher_order=sorted(torch._ops._higher_order_ops))
    path = ROOT / "results" / "coverage" / (git("rev-parse", "--short", sha) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"core ATen: {summary(ops)} | optimizers: {summary(opts, ('unmapped',))} | "
          f"engine descriptors: {summary(descriptors, ('unmapped',))} | non-differentiable: {discrete.total()} "
          f"(disconnected {disconnected}, refused {discrete['refused']}, no_probe {discrete['no_probe']}) | "
          f"primitive kinds handled: {len(kinds)} / {len(PRIMITIVES)}")
    groups = defaultdict(list)
    for name, row in (ops | descriptors).items():
        status = row["worst"] if row["class"] == "decomposed" else row["class"]
        if status in ("refused", "crash"):
            message = row["reason"]
            for site in row.get("export", {}):
                message = message.removesuffix(" at " + site)
            groups[status, message].append(name)
    for (status, reason), names in sorted(groups.items(), key=lambda item: -len(item[1])):
        print(f"{status} ({len(names)}) {reason}: {', '.join(names)}")


if __name__ == "__main__":
    main()
