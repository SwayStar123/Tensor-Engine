"""python -m tools.calculus_coverage — one export sandwich per installed Core ATen overload.

Count only the middle call. Unbound public descriptors are not stock implementations.
"""
import inspect
import json
import math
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
from torch.utils._pytree import tree_leaves

import tensor_engine as engine
from tensor_engine import ADAM, MSE, Chain, core, derive_for, frontend, parameterize, trace
from tensor_engine.assumptions import DataLaw
from tensor_engine.calculus import STOCK_TRANSFORMS, Transform, Wrapper, update_descriptors
from tensor_engine.defn import linear_step
from tensor_engine.errors import REFUSALS
from tensor_engine.exponents import Envelope, Mono
from tensor_engine.graph import Op
from tensor_engine.onset import gradient_tracked
from tensor_engine.parameterization import Status, rule_for
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import Primitive
from tensor_engine.step_constants import ParamStep, StepConstants, StepResponse, _Entry, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS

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


def candidates(schema, n):
    """Try shape witnesses by type and list cardinality. Slot names only bind keyword arguments."""
    args, kwargs = [], {}
    types = [str(a.real_type) for a in schema.arguments]
    counts = Counter(types)
    defaults = {"int": 1, "bool": "Optional[Tensor]" in counts, "float": 0.25, "number": 2,
                "Optional[number]": 2, "List[Tensor]": "peers"}
    for a, t in zip(schema.arguments, types):
        if a.alias_info and a.alias_info.is_write:
            raise NoProbe(f"writable argument {a.name}")
        if a.has_default_value() and t not in ("Optional[number]", "Optional[Tensor]"):
            if t == "int" and counts[t] == 1 and a.default_value == 0:
                kwargs[a.name] = 1
            continue
        if t == "Tensor" or t == "Optional[Tensor]" and a.has_default_value():
            if "peer" in args and a.has_default_value():
                continue
            if "peer" in args and (counts["Tensor"] != 3 or "Optional[Tensor]" in counts):
                raise NoProbe(f"no shape or dtype witness for additional tensor {a.name}")
            value = "matrix" if "peer" in args else "peer" if "x" in args else "x"
        elif t in ("List[int]", "Optional[List[int]]"):
            value = [1] * a.N if a.N else "sizes"
        elif t in defaults or t.startswith("Optional"):
            value = defaults.get(t)
        else:
            raise NoProbe(f"cannot generate {a.name}: {t}")
        if a.kwarg_only:
            kwargs[a.name] = value
        else:
            args.append(value)
    if "x" not in args and "peers" not in args:
        raise NoProbe("no activation input")
    if counts["int"] > 2 and "Optional[Tensor]" in counts:
        raise NoProbe("no witness relating tensor extents to integer counts")
    shapes = [(BATCH, n)]
    if "peer" in args:
        shapes.append((BATCH, 1, n))
    if any(isinstance(v, list) or v == "sizes" for v in args):
        shapes.extend((BATCH, n // 2**k, *([2] * k)) for k in (1, 2, 3))
    for shape in shapes:
        for sizes in ([1], list(shape), [1, 0], [2, 2]) if "sizes" in args else (None,):
            values = [sizes if a == "sizes" else a for a in args]
            yield shape, values, kwargs
            if len(shape) == 2 and "peer" in values and "matrix" not in values:
                yield shape, ["matrix" if a == "peer" else a for a in values], kwargs


class Dispatch(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(func)
        return func(*args, **(kwargs or {}))


class Sandwich(nn.Module):
    def __init__(self, n, op=None, fn=torch.tanh, spec=None):
        super().__init__()
        self.left = nn.Linear(n, n, bias=False)
        self.fn = fn
        self.shape, self.args, self.kwargs = spec or ((BATCH, n), ["x"], {})
        if "matrix" in self.args:
            self.matrix = nn.Linear(n, n, bias=False)
        if "peer" in self.args or "peers" in self.args:
            self.peer = nn.Linear(n, n, bias=False)
        for self.integral in (False, True) if fn is op and not self.kwargs and all(
                str(a.real_type) in ("Tensor", "number") for a in op._schema.arguments) else (False,):
            args = self.operands(torch.randn(BATCH, n))
            with torch.no_grad(), Dispatch() as seen:
                seen.calls = []
                try:
                    y = fn(*args, **self.kwargs)
                    break
                except (TypeError, RuntimeError, ValueError, IndexError) as error:
                    reason = str(error).split("\n")[0]
        else:
            raise NoProbe(reason)
        self.dispatch = list(map(str, seen.calls))
        if op and fn is not op and seen.calls != [op]:
            raise NoProbe("different overload")
        self.unpack = isinstance(y, (list, tuple))
        y = y[0] if self.unpack else y
        if not isinstance(y, torch.Tensor) or not y.numel():
            raise NoProbe("no nonempty tensor result")
        output = self.fn(*args, **self.kwargs)  # Autograd may add dispatches for saved tensors.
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
        if hasattr(self, "matrix"):
            values["matrix"] = self.matrix.weight
        if hasattr(self, "peer"):
            peer = project(self.peer)
            values["peer"] = peer.transpose(-1, -2) if self.shape[1] == 1 and len(self.shape) == 3 else peer
            values["peers"] = [values["x"], peer]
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
    widths = (*WIDTHS, frontend._third_value("width", *WIDTHS))
    for specs in zip(*(candidates(op._schema, n) for n in widths), strict=True):
        by_width = dict(zip(widths, specs))
        for fn in (getattr(torch, name, None), getattr(nn.functional, name, None), op):
            if not callable(fn):
                continue
            try:
                def build(width):
                    return Sandwich(width, op, fn, by_width[width])
                for n in widths:
                    build(n)(torch.randn(BATCH, n))
                return build
            except NoProbe as error:
                reason = str(error)
    raise NoProbe(reason)


allowed = json.loads((ROOT / "tests/primitive_hooks.json").read_text())
dispatch = {(str(ROOT / path), key): path for path, keys in allowed["dispatch"].items() for key in keys}
hooks = {(type(PRIMITIVES[k]), h): f"{k}.{h}" for h, keys in allowed["hooks"].items() for k in keys}
overrides = {(f.__code__, cls): name for (cls, h), name in hooks.items() if inspect.isfunction(f := getattr(cls, h))}

delegate = Wrapper.entry.__code__
watched = {code.co_name for code, _ in overrides} | {"entry", "eps", "first_step", "visit", "run", "stacks_as_cat",
                                                   "_rules", "step_rule", "inherit_meta"}


def live_nodes(graph):
    live = set()
    for n in reversed(graph.nodes):
        if n.op == "output" or n in live:
            live.update(n.all_input_nodes)
    return live


def source(op):
    # Tensor.source is shared only by structural copies (graph.py), never by spelling.
    output = getattr(op, "output", None)
    return output.source if getattr(output, "producer", None) is op else op


class Evidence:
    """Follow the original export site through the builder into the actual rule calls."""
    def __init__(self):
        self.targets, self.sites, self.nodes, self.rules = {}, {}, defaultdict(set), defaultdict(set)
        self.terms, self.steps, self.hand, self.uncertain = set(), set(), set(), set()
        self.transforms, self.info, self.fx_hooks = defaultdict(dict), {}, defaultdict(set)
        self.fn = self.export = None
        self.expected, self.outputs, self.rewrites = set(), set(), {}
        self.stock_check = self.replacements = False

    def record(self, key, rule):
        self.rules[key].add(rule)
        self.hand.add(key)

    @contextmanager
    def attributes(self):
        # Non-callable overrides have no profile event. Observe reads without changing the value.
        def read(p, key):
            value = object.__getattribute__(p, key)
            if not callable(value) and (hook := hooks.get((type(p), key))):
                op = sys._getframe(1).f_locals.get("op")
                if isinstance(op, Op):
                    self.record(source(op), f"attribute {hook}")
            return value
        # A kind read in a file allowlisted for this key is a possible dispatch, not proof of a hit.
        def observe(op, key):
            value = object.__getattribute__(op, key)
            if key == "kind":
                caller = sys._getframe(1)
                if path := dispatch.get((caller.f_code.co_filename, value)):
                    self.uncertain.add(source(op))
                    self.rules[source(op)].add(f"dispatch read {path}:{caller.f_lineno}")
            return value
        with patch.object(Primitive, "__getattribute__", read), patch.object(Op, "__getattribute__", observe):
            yield

    def profile(self, frame, event, result):
        if event not in ("call", "return") or frame.f_code.co_name not in watched:
            return
        code, local = frame.f_code, frame.f_locals
        # Entry to the first frontend rewrite, before it mutates the exported graph.
        if code is frontend.stacks_as_cat.__code__ and event == "call" and self.export is None:
            self.export = local["gm"].graph
            live = live_nodes(self.export)
            self.sites = {n: n.name for n in self.export.nodes if n in live and "in probe_site" in (n.stack_trace or "")}
            self.targets = {n.name: n.target for n in self.sites}
            self.replacements = any(isinstance(v, torch.Tensor) for n in self.sites
                                    if torch.Tag.core in getattr(n.target, "tags", ())
                                    for v in tree_leaves(n.meta.get("example_value")))
        elif code is frontend.inherit_meta.__code__ and event == "return" and local["node"] in self.sites:
            self.sites.update(dict.fromkeys(local["created"], self.sites[local["node"]]))
        elif code is frontend._Builder.run.__code__ and event == "call":
            live = live_nodes(local["self"].gms[0].graph)
            self.sites = {n: source for n, source in self.sites.items() if n in live}
            self.rewrites = {n.name: source for n, source in self.sites.items()}
            self.outputs = {n.name for n in self.sites if any(u in live and u not in self.sites for u in n.users)}
        elif code is frontend._Builder.visit.__code__ and local["n1"] in self.sites:
            ops = local["self"].g.ops
            if event == "call":
                self.start = len(ops)
            else:
                self.nodes[local["n1"].name].update(ops[self.start:])
        elif event == "return" and result is not None and code is Primitive._rules.__code__:
            key = source(local["op"])
            self.rules[key].add(f"RuleSet {result.name}: {result.source or 'hand'}")
            (self.hand if result.source is None else self.terms).add(key)
        elif event == "return" and result is not None and code is linear_step.step_rule.__code__:
            key = source(local["op"])
            self.rules[key].add("defn.linear_step")
            self.steps.add(key)
        elif event == "call":
            owner = local.get("self")
            role = code.co_name
            if role in ("entry", "eps", "first_step") and isinstance(owner, Transform):
                caller = frame.f_back
                while caller.f_code is delegate:
                    owner, caller = caller.f_locals["self"], caller.f_back
                if caller.f_code in (Chain.step_entry.__code__, Chain.eps.__code__, _Entry.response.__code__):
                    param = (caller.f_locals["self"].op if role == "first_step" else caller.f_locals["r"]).param
                    self.transforms[param.name, owner][role] = code.co_qualname
            if hook := overrides.get((code, type(owner))):
                if isinstance(op := local.get("op"), Op):
                    self.record(source(op), f"hook {hook}")
                elif (node := local.get("node")) in self.sites:
                    self.fx_hooks[node.name].add(f"hook {hook}")

    def verdict(self, site):
        keys = {source(op) for op in self.nodes[site]}
        if not keys or any(k not in self.hand and (k not in self.terms or k not in self.steps or k in self.uncertain)
                           for k in keys):
            return "no_probe"
        return "hand" if self.fx_hooks.get(site) or keys & self.hand else "derived"

    def report(self, op, stock, status, reason, failed=None):
        row = dict(self.info)
        if stock:
            rules = {name if (name, t) in self.expected else f"{name}: {t!r}": calls
                     for (name, t), calls in self.transforms.items()}
            complete = self.expected and all({"entry", "first_step"} <= self.transforms.get(key, {}).keys()
                                             for key in self.expected)
            credit = "derived" if complete else "no_probe"
        else:
            origin = {source(o): (site, o.output.name) for site, ops in self.nodes.items() for o in ops if o.output}
            if len(origin) != sum(map(len, self.nodes.values())) and status != "crash":
                status, reason = "no_probe", reason or "ambiguous IR correspondence"
            if isinstance(failed, Op):
                name, _ = origin.get(source(failed), (None, None))
                failed = self.rewrites.get(name, name)
            rules = {name: sorted(self.rules[k]) for k, (_, name) in origin.items() if self.rules[k]}
            if self.fx_hooks:
                row["trace_hooks"] = {s: sorted(v) for s, v in self.fx_hooks.items()}
            row["export"] = {name: getattr(t, "__qualname__", str(t)) for name, t in self.targets.items()}
            order = ("derived", "hand", "no_probe", "refused", "crash")
            members = defaultdict(list)
            for name, original in self.rewrites.items():
                members[original].append(self.verdict(name))
            parts = {s: max(members[s], key=order.index) if members[s] else self.verdict(s) for s in self.targets}
            if failed in parts:
                parts[failed] = status
            elif status == "refused":
                status, reason = "no_probe", f"unattributed to probe site: {reason}"
            credit = max(parts.values(), key=order.index, default="no_probe")
            if status is None and "autograd_untracked" in row and row.get("disconnected") != row["autograd_untracked"]:
                status, reason = "no_probe", "missing or contradictory gradient connectivity"
            if not {op, self.fn}.intersection(self.targets.values()):
                if self.replacements:
                    row.update(parts=parts, worst=credit)
                    if status is None or credit in ("refused", "crash"):
                        status = "decomposed"
                elif status in (None, "refused"):
                    status, reason = "no_probe", reason or "no witnessed target or Core replacement"
        why = {"derived": "term/transform", "hand": "hand rule or hook", "no_probe": "incomplete rule attribution"}
        result = {**row, "class": status or credit, "reason": reason or why.get(credit, status or credit), "rules": rules}
        if self.stock_check and status:
            result["engine"] = {**result, "class": credit, "reason": why[credit]}
        if stock and "descriptor" in row and row["stock_binding"] == "unmapped":
            return {"class": "unmapped", "reason": "public descriptor only", "rules": {}, "engine": result}
        return result


def run(build, stock, evidence):
    model = build(WIDTHS[0])
    if not stock:
        evidence.fn = model.fn
        evidence.info.update(autograd_untracked=model.nondiff, integral_input=model.integral, dispatch=model.dispatch,
                             selected_output=0 if model.unpack else None)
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
        evidence.info["descriptor"] = optimizer.name
        evidence.info["defaults"] = "stock" if transform else "engine"
        if transform:
            lr = defaults["lr"]
            betas = defaults.get("betas", (defaults.get("momentum", DEFAULT_BETAS[0]), DEFAULT_BETAS[1]))
    d = derive_for(traced.graph, optimizer)
    rules = parameterize(d, optimizer)
    updates = update_descriptors(optimizer, d.params)
    for name, p in traced.graph.params.items():
        rule = rule_for(rules, name, p.trainable)
        status = (Status.UNREACHED if name in d.unreached else Status.UNSTEPPED if name in d.unstepped
                  else Status.STEPPED if p.trainable else Status.FROZEN)
        stepped = status is Status.STEPPED
        if rule.param != name or rule.status is not status or (name in updates) != stepped or rule.update != updates.get(name):
            raise NoProbe(f"{name}: inconsistent update status or descriptor")
        result = d.params.get(name)
        damped = stepped and optimizer.has_eps(result.param, result.geometry)
        fields = ((rule.multiplier, True), (rule.init_std, result is not None and result.sigma is not None),
                  (rule.eps, damped), (rule.lr, stepped), (rule.weight_decay, stepped),
                  (rule.one_minus_beta1, stepped), (rule.one_minus_beta2, stepped))
        if any(not isinstance(value, (Mono, Envelope)) if required else value is not None for value, required in fields):
            raise NoProbe(f"{name}: inconsistent update coefficients")
    evidence.expected = {(name, t) for name, (t, *_) in updates.items()}
    shape = Shape(traced.base_sizes, traced.ratios(traced.bases), {})
    step = step_constants(GraphModel(traced.graph, d, rules, shape), optimizer, batch=BATCH, betas=betas,
                          base_lr=lr, data=DataLaw(gaussian_target_rms=1.))
    # No repeated layers: exactly one prediction per applicable parameter.
    wanted = {(name, 0): t.name for name, t in evidence.expected}
    if (not wanted or not isinstance(step, StepConstants) or not isinstance(step.params, dict)
            or step.params.keys() != wanted.keys() or step.betas != betas
            or any(not isinstance(p, ParamStep) or (p.name, p.layer) != key or p.transform != wanted[key]
                   or not isinstance(p.response, StepResponse)
                   or not all(map(math.isfinite, (p.lr, p.response.gain, p.response.fro)))
                   for key, p in step.params.items())):
        raise NoProbe("missing or inconsistent parameter first-step predictions")
    if stock:
        params = dict(model.named_parameters())
        traced.apply_multipliers(model, rules, traced.bases)
        eps, decay = (defaults.get("eps"), defaults.get("weight_decay")) if transform else (DEFAULT_EPS, None)
        def groups(bound):
            result = traced.param_groups(model, rules, traced.bases, lr, eps, optimizer, decay,
                                         reference=traced.bases, base_betas=betas, stock=bound)
            if (len(result) != len(params) or {g["name"] for g in result} != params.keys()
                    or any(len(g["params"]) != 1 or g["params"][0] is not params[g["name"]] for g in result)):
                raise NoProbe("optimizer groups do not match model parameters")
            return result
        rendered = engine.EngineOptimizer(groups(False)).param_groups
        if {(g["name"], g["transform"]) for g in rendered} != evidence.expected:
            raise NoProbe("executed and derived parameter updates differ")
        # At the reference build every rendered factor is one, including complements of clocks.
        for g in rendered:
            base_eps = eps if rules[g["name"]].eps is not None else None
            if (g["lr"], g["betas"], g.get("eps"), g["weight_decay"]) != (lr, betas, base_eps, decay or 0.):
                raise NoProbe("engine groups differ from reference settings")
        if transform:
            evidence.stock_check = True
            bound = stock(groups(True)).param_groups
            if any(g["stock"] != transform.stock for g in bound):
                return "unmapped", "rendered update has no matching stock binding"
            if any(g.get(key) != value for g in bound for key, value in defaults.items()):
                raise NoProbe("stock groups differ from optimizer defaults")
    else:
        emitted = set().union(*evidence.nodes.values())
        evidence.info["kinds"] = sorted({o.kind for o in emitted})
        selected = [o.output.name for o in emitted if traced.tensor_nodes.get(o.output.name) in evidence.outputs]
        if len(selected) == 1:
            evidence.info["disconnected"] = not gradient_tracked(traced.graph)[selected[0]]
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
        status, reason = ("refused", str(error) or type(error).__name__) if isinstance(error, REFUSALS) else (
            "crash", f"{type(error).__name__}: {error}".split("\n")[0])
        for frame, _ in traceback.walk_tb(error.__traceback__):
            # Innermost witness wins, including an adapter consuming a middle result.
            local = frame.f_locals
            node = local["n1"] if frame.f_code is frontend._Builder.visit.__code__ else local.get("node")
            if isinstance(node, torch.fx.Node):
                failed = evidence.sites.get(node)
            elif isinstance(local.get("op"), Op) and getattr(local["op"], "output", None) is not None:
                failed = local["op"]
    finally:
        sys.setprofile(previous)
    return evidence.report(op, stock, status, reason, failed)


def effective(row):
    return row["worst"] if row["class"] == "decomposed" else row["class"]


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
    discrete = Counter(r["class"] for r in ops.values() if r.get("autograd_untracked"))
    connectivity = Counter(r.get("disconnected") for r in ops.values() if r.get("autograd_untracked"))
    descriptors = {key: r.get("engine", r) for key, r in opts.items()}
    kinds = sorted({k for row in ops.values() if effective(row) in ("derived", "hand")
                    for k in row.get("kinds", ())})
    data = dict(master=sha, head=git("rev-parse", "HEAD"), torch=torch.__version__, verified_core=core.available(),
                aten=ops, optimizers=opts, handled_kinds=kinds, registered_kinds=sorted(PRIMITIVES),
                rule_sources={k: p.rule_set.source for k, p in sorted(PRIMITIVES.items())},
                higher_order=sorted(torch._ops._higher_order_ops))
    path = ROOT / "results" / "coverage" / (git("rev-parse", "--short", sha) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"core ATen: {summary(ops)} | optimizers: {summary(opts, ('unmapped',))} | "
          f"engine descriptors: {summary(descriptors, ('unmapped',))} | autograd-untracked: {discrete.total()} "
          f"(disconnected {connectivity[True]}, connected {connectivity[False]}, unknown {connectivity[None]}; "
          f"refused {discrete['refused']}, no_probe {discrete['no_probe']}) | "
          f"primitive kinds handled: {len(kinds)} / {len(PRIMITIVES)}")
    groups = defaultdict(list)
    for name, row in (ops | {k: descriptors[k] if v["class"] == "unmapped" else v for k, v in opts.items()}).items():
        status = effective(row)
        if status in ("refused", "crash"):
            message = row["reason"]
            for site in row.get("export", {}):
                message = message.removesuffix(" at " + site)
            groups[status, message].append(name)
    for (status, reason), names in sorted(groups.items(), key=lambda item: -len(item[1])):
        print(f"{status} ({len(names)}) {reason}: {', '.join(names)}")


if __name__ == "__main__":
    main()
