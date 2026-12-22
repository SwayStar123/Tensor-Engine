"""Count Core ATen overloads and explicitly bound torch optimizers derived by the calculus."""
import inspect, itertools, json, math, concurrent.futures, operator, os, subprocess, sys, traceback
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch
import torch
import tensor_engine as te
from tensor_engine import rule_memo, assumptions, core, errors, frontend, graph, provenance, rules, step_constants as steps, torch_optim
from tensor_engine.calculus import STOCK_TRANSFORMS, Chain, Transform, update_descriptors
from tensor_engine.defn import laws, linear_step, memo, pointwise
from tensor_engine.parameterization import Status, rule_for, qualified_stated
from tensor_engine.primitives import PRIMITIVES, Primitive, Scale, base, of
from tensor_engine.step_constants import LossRead, ParamStep, StepConstants, StepResponse, _Entry, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tests.test_primitive_hooks import hook_names, owner, builds
ROOT = Path(__file__).resolve().parents[1]
BATCH, WIDTHS = 3, (8, 16)
MEANING = "Direct Core ATen overloads: derived = derived from the term with no hand rule, not certificate-checked."
ORDER = ("derived", "hand", "no_probe", "refused", "crash", "tool_error")
class NoProbe(Exception): pass
def universe():
    for name in sorted(n[6:] for n in torch._C._dispatch_get_all_op_names() if n.startswith("aten::")):
        if torch.Tag.core in (op := operator.attrgetter(name if "." in name else name + ".default")(torch.ops.aten)).tags: yield str(op)
def candidates(schema, n):
    args, kwargs, tensors = [], {}, iter(("x", "peer", "matrix"))
    defaults = {"int": 1, "bool": False, "float": .25, "number": 2, "Optional[number]": 2, "List[Tensor]": "peers"}
    for a in schema.arguments:
        t = str(a.real_type)
        if a.alias_info and a.alias_info.is_write: raise NoProbe(f"writable argument {a.name}")
        if a.has_default_value() and not (t == "Optional[number]" or t == "Optional[Tensor]" and "peer" not in args):
            if t == "int" and a.default_value == 0 and sum(str(x.real_type) == t for x in schema.arguments) == 1: kwargs[a.name] = 1
            continue
        if t == "Tensor" or t == "Optional[Tensor]" and a.has_default_value():
            if not (value := next(tensors, None)): raise NoProbe(f"no independent tensor witness for {a.name}")
        elif t in ("List[int]", "Optional[List[int]]"): value = [1] * a.N if a.N else "sizes"
        elif t in defaults or t.startswith("Optional"): value = defaults.get(t)
        else: raise NoProbe(f"cannot generate {a.name}: {t}")
        kwargs.update({a.name: value}) if a.kwarg_only else args.append(value)
    args, kwargs = [*kwargs.values(), *args], tuple(kwargs)
    if "x" not in args and "peers" not in args: raise NoProbe("no activation")
    if sum(a.real_type.kind() == "SymIntType" and not a.has_default_value() for a in schema.arguments) > 1: raise NoProbe("multiple extents")
    for shape in ((BATCH, n // 2**k, *(2,) * k) for k in range(4)):
        for sizes in ([1], list(shape), [1, 0], [2, 2]) if "sizes" in args else (None,):
            for values in itertools.product(*((True, False) if a is False else (sizes if a == "sizes" else a,) for a in args)):
                yield shape, values, kwargs
                if "peer" in values and "matrix" not in values: yield shape, ["matrix" if a == "peer" else a for a in values], kwargs
class Sandwich(torch.nn.Module):
    def operands(self, x):
        def project(layer): return layer(x).reshape(self.shape) if len(self.shape) != 2 else layer(x)
        values = {"x": project(self.left)}
        if self.matrix: values["matrix"] = self.matrix.weight
        if self.peer: values["peer"] = project(self.peer)
        if "peers" in self.args: values["peers"] = [values["x"], values["peer"]]
        args = [values.get(a, a) if isinstance(a, str) else a for a in self.args]
        return args[len(self.kwargs):], dict(zip(self.kwargs, args))
    def probe_site(self, args, kwargs):
        try: return self.fn(*args, **kwargs)
        except (RuntimeError, TypeError, ValueError, IndexError) as error: raise NoProbe(str(error).split("\n")[0]) from error
    def forward(self, x):
        y = self.probe_site(*self.operands(x))
        y = y[0] if self.unpack else y
        y = y.real if self.real else y.float() if self.cast else y
        return self.right(y.reshape(-1, self.right.in_features) if self.reshape else y)
def build(n, fn=torch.tanh, spec=None, info=None):
    m = Sandwich()
    m.fn, m.left = fn, torch.nn.Linear(n, n, bias=False)
    m.shape, m.args, m.kwargs = spec or ((BATCH, n), ["x"], ())
    m.matrix = torch.nn.Linear(n, n, bias=False) if "matrix" in m.args else None
    m.peer = torch.nn.Linear(n, n, bias=False) if "peer" in m.args or "peers" in m.args else None
    y = m.probe_site(*m.operands(torch.randn(BATCH, n)))
    m.unpack = isinstance(y, (list, tuple))
    if m.unpack and info is not None: info.update(outputs=len(y), selected=0)
    y = y[0] if m.unpack and y else y
    if not isinstance(y, torch.Tensor) or not y.numel(): raise NoProbe("no nonempty tensor result")
    m.real, m.cast, m.reshape = y.is_complex(), not y.is_floating_point(), y.ndim != 2 or y.size(0) != BATCH
    m.right = torch.nn.Linear(y.numel() // BATCH if y.numel() % BATCH == 0 else y.numel(), 1, bias=False)
    return m
@torch.no_grad()
def probe(op, info):
    widths = (*WIDTHS, frontend._third_value("width", *WIDTHS))
    for specs in zip(*(candidates(op._schema, n) for n in widths), strict=True):
        def make(n): return build(n, op, specs[widths.index(n)], info)
        info.clear()
        try:
            for n in widths: make(n)(torch.randn(BATCH, n))
            return make
        except NoProbe as error: reason = str(error)
    raise NoProbe(reason)
evaluators = (base.semantics.forward, base.semantics.delta, base.semantics.backward, base.semantics.param_activation)
visit, read_step, compose = frontend._Builder.visit.__code__, linear_step._read.__code__, steps._rule.__code__
watched = {f.__code__.co_name for f in (frontend._Builder.visit, frontend._Builder.run, frontend.stacks_as_cat,
                                        frontend.inherit_meta, provenance.par_generic, pointwise.sources, Primitive._rules, steps._correlated, base.term_for, laws.predict, linear_step._read, *evaluators)}
entry, eps, first, ratio = (f.__name__ for f in (Transform.entry, Transform.eps, Transform.first_step, Transform.action_ratio))
def live_nodes(graph):
    live = set()
    for n in reversed(graph.nodes):
        if n.op == "output" or n in live: live.update(n.all_input_nodes)
    return live
def source(op): return op.output.source if op is not None and getattr(getattr(op, "output", None), "producer", None) is op else op
def signature(o, live=False):
    try: return o if live else source(o), of(o), o.param, tuple((t.source, t.dims) for t in (*o.inputs, o.output)), tuple((k, (float, v.hex()) if type(v) is float else rule_memo._exact(v)) for k, v in o.attrs.items())
    except rule_memo._Unkeyable: return o
def freeze(v): return tuple((id(x), x) for x in v) if isinstance(v, (list, tuple)) else (id(v), v) if v is not None else None
def context(ctx, op):
    state, notes = getattr(ctx, "moments", None), getattr(ctx, "notes", {})
    return id(ctx), {k: freeze(v) for k, v in vars(ctx).items()}, tuple((freeze(notes.get(t)), (freeze(law), law.moments) if state and (law := state.get(t)) else None) for t in op.inputs)
def emitted(ctx): return {k: freeze(v) for k, v in data.items()} if isinstance(data := inspect.getattr_static(ctx, "emitted", None), dict) else freeze(data)
def returned(local, value): return (freeze(value), emitted(local["ctx"])) if "ctx" in local else freeze(value)
def operands(frame, snapshot=freeze, start=1):
    names, args, _, values = inspect.getargvalues(frame)
    args = (*[values[n] for n in names[start:]], *values.get(args, ()))
    if frame.f_code is Primitive.first_step.__code__: args = args[:2] + args[3:4]
    if "ctx" in names:
        args += tuple(inspect.getattr_static(values["ctx"], k, None) for k in (*rules.Context.__annotations__, *callbacks))
        return (*map(snapshot, args), emitted(values["ctx"]))
    bound = tuple(map(snapshot, args))
    if frame.f_code in (Primitive.first_step.__code__, read_step): return bound + (context(args[2].ctx, args[0]),)
    if frame.f_code not in (steps._rule.__code__, compose): return bound
    op, _, _, sc, ctx1, probe, layer = args
    spectrum = None if probe is None else probe.forward.get((op.output.name, layer))
    return bound + (context(sc.ctx, op), context(ctx1, op), freeze(spectrum))
class Evidence:
    def __init__(self):
        self.hooks, self.info = hook_names(Primitive, PRIMITIVES), {}
        self.outer = {getattr(Primitive, f.__name__).__code__: f.__code__ for f in evaluators} | {Primitive.first_step.__code__: read_step}
        consumers = (rules.forward, rules.delta, rules.backward, rules.param_activation, steps._rule)
        self.consumers = dict(zip((f.__code__ for f in consumers), self.outer.values(), strict=True))
        self.providers, self.defns = {}, {id(getattr(type(p).defn, "__code__", None)) for p in PRIMITIVES.values()}
        self.pending, self.responses, self.consuming, self.moments, self.effects, self.evaluating, self.coords = {}, {}, {}, [], set(), {}, {}
        self.roles = {Chain.step_entry.__code__: (entry,), Chain.eps.__code__: (eps,), _Entry.response.__code__: (first, ratio)}
        self.calls = {id(f.__code__): k for p in PRIMITIVES.values() for k in self.hooks if (k in declarations or owner(type(p), k) not in (None, Primitive))
                      and not builds(p, k) and hasattr(f := getattr(type(p), k), "__code__")}
        self.codes = set(self.calls) | self.defns | set(map(id, (*self.outer, *self.consumers)))
        self.targets, self.sites, self.nodes, self.rules, self.seen, self.hand, self.uncertain = {}, {}, defaultdict(list), defaultdict(set), defaultdict(set), set(), set()
        self.transforms, self.export, self.terms, self.bound = defaultdict(dict), None, {}, {}
    def record(self, key, group, detail):
        group.add(key)
        self.rules[key].add(detail)
    def attributes(self):
        def read(p, key):
            value = object.__getattribute__(p, key)
            if key in self.hooks and owner(type(p), key) is not Primitive and self.calls.get(id(getattr(value, "__code__", None))) != key:
                self.record(p, self.uncertain, f"unresolved attribute {key}")
            return value
        return patch.object(Primitive, "__getattribute__", read)
    def profile(self, frame, event, result):
        code = frame.f_code
        if self.consuming and (code is memo.invalidate.__code__ or id(code) in self.effects and not self.evaluating):
            self.uncertain.update(state[0] for state in self.consuming.values())
        if event not in ("call", "return") or (code.co_name not in watched and id(code) not in self.codes): return
        local = frame.f_locals
        if code in self.outer.values() and event == "call" and self.pending: self.evaluating[frame] = operands(frame)
        if event == "call" and id(code) in self.calls: self.bound[frame] = dict(local, original=freeze(local.get("xs")))
        if event == "return" and (binding := self.bound.get(parent := frame.f_back)) and result is not None:
            if code is pointwise.sources.__code__ and self.coords.pop(parent, None) is local["out"] and binding.get("op") is local["op"]: self.coords[parent] = tuple(local["op"].inputs[i] for i in result)
            if code is provenance.par_generic.__code__ and self.calls[id(parent.f_code)] == Primitive.init_parity.__name__ and binding["original"] == freeze(local["ps"]): self.coords[parent] = result
        if event == "call" and (id(code) in self.defns or code is Primitive._rules.__code__): self.providers[frame] = tuple(local.values())[:2]
        if code is frontend.stacks_as_cat.__code__ and event == "call" and self.export is None:
            self.export, marker = local["gm"].graph, f"in {Sandwich.probe_site.__name__}"
            self.sites = {n: n.name for n in live_nodes(self.export) if marker in (n.stack_trace or "")}
            self.targets = {n.name: n.target for n in self.sites}
        elif code is frontend.inherit_meta.__code__ and event == "return" and local["node"] in self.sites:
            self.sites.update(dict.fromkeys(local["created"], self.sites[local["node"]]))
        elif code is frontend._Builder.run.__code__ and event == "call":
            live = live_nodes(local["self"].gms[0].graph)
            self.sites = {n: s for n, s in self.sites.items() if n in live}
        elif code is visit and (node := local["n1"]) in self.sites:
            ops = local["self"].g.ops
            if event == "call": self.start = len(ops)
            else: self.nodes[node].extend(ops[self.start:])
        elif code is base.term_for.__code__ and event == "return" and self.consuming:
            self.terms[frame.f_back] = (local["op"], result.out) if result and local["primitive"] is of(local["op"]) else (None, None)
        elif code is laws.predict.__code__ and event == "return" and self.consuming:
            key, args, _ = next(reversed(self.consuming.values()))
            op, out = self.terms.pop(frame.f_back, (None, None))
            xs, ctx = [x for _, x in args[1]], args[-2 if self.moments else -3]
            if op is not args[0][1] or local["op"] is not op or local["out"] is not out or context(local["ctx"], op) != ctx: self.uncertain.add(key)
            if local["xs"] != [(x.rms, x.rho if not self.moments or x.rho_across is None else x.rho_across) for x in xs]: self.uncertain.add(key)
            self.moments.append((source(local["op"]), result))
        elif code is steps._correlated.__code__ and event == "return" and self.consuming and frame.f_back.f_code is compose:
            key, args, rule = state = next(reversed(self.consuming.values()))
            if args != operands(frame.f_back, start=0) or not result or args[-1] != freeze(result.spectrum): self.uncertain.add(key)
            if self.moments != [(key, frame.f_back.f_locals[k]) for k in ("y", "y1")] or not rule: self.uncertain.add(key)
            state[2] = rule, freeze(result)
        elif code in self.consumers:
            if event == "call":
                self.consuming[frame] = [source(local["op"]), operands(frame, start=0), None]
                if code is steps._rule.__code__: self.moments, self.terms = [], {}
                if "ctx" in local: self.effects.update(id(getattr(getattr(local["ctx"], k, None), "__code__", None)) for k in effects)
            else:
                key, inputs, value = self.consuming.pop(frame)
                actual = tuple(map(freeze, result)) if code is steps._rule.__code__ and result else returned(local, result)
                if value is None or value != actual: self.uncertain.add(key)
                else: self.seen[signature(inputs[0][1], code is steps._rule.__code__)].add(self.consumers[code])
        elif code in self.outer:
            if event == "call": self.pending[frame] = [source(local["op"]), operands(frame), None, None]
            else:
                key, args, _, value = self.pending.pop(frame)
                if value is None or value != returned(local, result): self.uncertain.add(key)
                caller = frame.f_back
                while caller and caller not in self.consuming: caller = caller.f_back
                if caller and self.consumers[caller.f_code] is self.outer[code]:
                    state = self.consuming[caller]
                    expected = (*state[1][:2], state[1][3], state[1][-3]) if code is Primitive.first_step.__code__ else state[1]
                    if state[0] != key or expected != args or state[2] is not None: self.uncertain.update((state[0], key))
                    else: state[2] = value
        elif event == "return" and (frame in self.providers or code in self.outer.values()):
            provider, inputs = self.providers.pop(frame, None), self.evaluating.pop(frame, None)
            if provider and result and id(code) in self.defns and binding and self.calls[id(parent.f_code)] == Primitive.carried.__name__ and provider == (binding.get("self"), binding.get("op")): self.coords[parent] = result.out
            caller = frame.f_back if self.pending else None
            while caller and caller not in self.pending and caller.f_code is not code: caller = caller.f_back
            if caller not in self.pending: return
            key, args, selected, seen = state = self.pending[caller]
            if provider is not None:
                if (code is Primitive._rules.__code__) == (self.outer[caller.f_code] is not read_step):
                    p, op = provider if len(provider) == 2 else (None, None)
                    if op is not args[0][1] or p is not of(op) or code not in (getattr(p.defn, "__code__", None), p._rules.__code__): self.uncertain.add(key)
                    else: state[2] = result
                    if code is Primitive._rules.__code__ and result and not result.source: self.record(key, self.hand, "hand RuleSet")
                return
            if self.outer[caller.f_code] is not code or args != inputs or seen is not None: self.uncertain.add(key)
            state[3] = returned(local, result)
            if selected is None or selected is not local.get("rs", local.get("defn")): self.uncertain.add(key)
            elif code is read_step: self.rules[key].add("defn.linear_step")
            elif selected.source: self.rules[key].add(f"RuleSet {selected.name}: {selected.source}")
            else: self.uncertain.add(key)
        elif event == "return" and (hook := self.calls.get(id(code))):
            local, (_, args, kwargs, _) = self.bound.pop(frame), inspect.getargvalues(frame)
            ops = {o for o in (*local.values(), *local.get(args, ()), *local.get(kwargs, {}).values()) if isinstance(o, graph.Op)}
            if not ops and self.consuming: self.uncertain.add(next(reversed(self.consuming.values()))[0])
            for o in ops:
                if getattr(getattr(type(of(o)), hook, None), "__code__", None) is not code: self.uncertain.add(source(o))
                elif hook in declarations and local.get("self") is of(o) and result == (base.Dependence() if hook == Primitive.dependence.__name__ else self.coords.pop(frame, object())): self.rules[source(o)].add(f"structural {hook}")
                else: self.record(source(o), self.hand, f"hook {hook}")
            if (node := local.get("node")) in self.sites: self.record(node, self.hand, f"hook {code.co_name}")
    def optimizer(self, frame, event, result):
        if event == "call" and frame.f_code in self.roles: self.pending[frame] = frame.f_locals.copy(), {}
        if event != "return": return
        if roles := self.roles.get(frame.f_code):
            a, seen = self.pending.pop(frame)
            if set(roles) != seen.keys(): return self.uncertain.add(roles)
            key, values = a["key"], tuple(seen[k] for k in roles)
            actual = (result,) if len(roles) == 1 else result or ()
            if tuple(map(id, actual)) != tuple(map(id, values)): return self.uncertain.add(roles)
            if first in roles: self.responses[key] = (freeze(values[0]), values[1], freeze(a["law"]), a["self"].betas, a["self"].lr)
            self.transforms[key].update({k: getattr(key[1], k).__qualname__ for k in roles})
        if (caller := frame.f_back) not in self.pending or not isinstance(t := frame.f_locals.get("self"), Transform): return
        a, seen = self.pending[caller]
        for role in self.roles[caller.f_code]:
            if getattr(t, role).__code__ is not frame.f_code: continue
            if role in seen or t != a["self"].transform: return self.uncertain.add(role)
            if role in (first, ratio):
                law, owner = frame.f_locals["law"], a["self"]
                expected = {k: a["sc"] if k == "context" else getattr(a["law"], k) for k in a["law"].__dataclass_fields__}
                if frame.f_locals["betas"] != owner.betas or any(getattr(law, k) is not v for k, v in expected.items()): return self.uncertain.add(role)
                param = owner.op.param
            else:
                r, param = a["r"], a["r"].param
                grad = r.eps_gradient if role == eps else a["gradient"]
                expected = a["alpha"] + (r.grad if grad is None else grad), r.geometry.read_fan_in, param.fan_out
                if operands(frame, lambda v: v) != expected: return self.uncertain.add(role)
            a["key"], seen[role] = (param.name, t), result
    def report_op(self, op, status, reason, frames):
        origin, rules, members, failed = {}, {}, defaultdict(list), None
        def complete(o):
            required = (f.__code__ for f in evaluators[:3 + int(o.param is not None)])
            return not self.uncertain.intersection((source(o), of(o))) and read_step in self.seen[signature(o, True)] and self.seen[signature(o)].issuperset(required)
        for node, site in self.sites.items():
            keys = {source(o) for o in self.nodes[node]}
            handled = "hand" if not keys.isdisjoint(self.hand) or node in self.hand else "derived"
            eligible = all(source(o) in self.hand or complete(o) for o in self.nodes[node])
            members[site].append(handled if keys and eligible else "no_probe")
            for o in self.nodes[node]:
                if source(o) in origin and not status: status, reason = "no_probe", "ambiguous IR correspondence"
                origin[source(o)] = site
                rules[o.output.name] = sorted(self.rules[source(o)] | self.rules[node] | self.rules[of(o)])
        parts = {s: max(members[s], key=ORDER.index, default="no_probe") for s in self.targets}
        for frame in frames:
            node = frame.f_locals["n1"] if frame.f_code is visit else frame.f_locals.get("node")
            if isinstance(node, torch.fx.Node): failed = self.sites.get(node)
            elif isinstance(o := frame.f_locals.get("op"), graph.Op) and getattr(o, "output", None) is not None: failed = origin.get(source(o))
        if failed in parts: parts[failed] = status
        elif status == "refused": status, reason = "no_probe", f"unattributed to probe site: {reason}"
        credit = max(parts.values(), key=ORDER.index, default="no_probe")
        row = {"export": {k: getattr(t, "__qualname__", str(t)) for k, t in self.targets.items()}, "rules": rules}
        if status in (None, "refused") and op not in self.targets.values():
            if any(torch.Tag.core in getattr(t, "tags", ()) for t in self.targets.values()): row, status = dict(row, parts=parts, worst=credit), "decomposed"
            else: status, reason = "no_probe", reason or "no witnessed target or Core replacement"
        return {**row, "class": status or credit, "reason": reason or ("incomplete attribution" if credit == "no_probe" else credit)}
def coefficients(evidence, make, optimizer, lr=1., betas=torch_optim.DEFAULT_BETAS):
    traced = te.trace(make, lambda m: (torch.randn(BATCH, m.left.in_features),), WIDTHS, {"x": "BF"}, objective=te.MSE, use_export=True)
    d = te.derive_for(traced.graph, optimizer)
    evidence.info["derivation"] = te.format_stated(d.stated)
    if d.unsound or d.violations or d.issues: raise NoProbe(str((d.unsound, d.violations, d.issues)))
    rules, updates = te.parameterize(d, optimizer), update_descriptors(optimizer, d.params)
    evidence.info.update(coefficients=te.format_stated(qualified_stated(rules)), assumes={k: te.format_stated(r.assumes) for k, r in rules.items()})
    for name, p in traced.graph.params.items():
        rule = rule_for(rules, name, p.trainable)
        if (not p.trainable or name in d.unreached or name in d.unstepped or rule.status is not Status.STEPPED
                or rule.param != name or name not in updates or rule.update != updates[name]): raise NoProbe(f"{name}: not fully stepped")
        result, required = d.params[name], (rule.multiplier, rule.lr, rule.weight_decay, rule.one_minus_beta1, rule.one_minus_beta2)
        optional = ((rule.init_std, result.sigma is not None), (rule.eps, optimizer.has_eps(result.param, result.geometry)))
        if any(not isinstance(v, (te.Mono, te.Envelope)) if needed else v is not None
               for v, needed in (*optional, *zip(required, itertools.repeat(True)))): raise NoProbe(f"{name}: inconsistent coefficients")
    expected, shape = {(n, u[0]) for n, u in updates.items()}, Shape(traced.base_sizes, traced.ratios(traced.bases), {})
    step = step_constants(GraphModel(traced.graph, d, rules, shape), optimizer, batch=BATCH, betas=betas, base_lr=lr, data=assumptions.DataLaw(gaussian_target_rms=1.))
    if isinstance(step, StepConstants): evidence.info["first_step"] = te.format_stated(step.stated)
    wanted = {(name, 0): t.name for name, t in expected}
    if (not wanted or not isinstance(step, StepConstants) or not isinstance(step.params, dict)
            or step.params.keys() != wanted.keys() or step.betas != betas or step.batch != BATCH or step.seq_len != 1
            or step.losses.keys() != {x.name for x in traced.graph.loss_inputs}
            or any(not isinstance(v, LossRead) or v.name != k or v.law != te.MSE.law or v.classes != 1 or v.rows != BATCH
                   or not all(map(math.isfinite, (v.seed, v.ms, v.energy, v.ceiling, v.logit_kurt))) for k, v in step.losses.items())
            or any(not isinstance(p, ParamStep) or (p.name, p.layer) != key or p.transform != wanted[key]
                   or tuple(p.losses) != tuple(step.losses) or not isinstance(p.response, StepResponse)
                   or not all(map(math.isfinite, (p.lr, p.gain, p.step_fro, p.response.gain, p.response.fro, p.action_ratio)))
                   for key, p in step.params.items()) or (space := step.function_space()).keys() != {"gain", "aligned", "rms", "curvature", "greedy"}
            or not all(map(math.isfinite, space.values()))): raise NoProbe("missing or inconsistent parameter first-step predictions")
    return traced, rules, expected, step
def run_optimizer(stock, evidence):
    transform = next((t for t in STOCK_TRANSFORMS if getattr(torch.optim, t.stock) is stock), None)
    if not transform: return "unmapped", "no stock binding"
    optimizer, defaults = Chain(transform), stock((model := build(WIDTHS[0])).parameters()).defaults
    betas = defaults.get("betas", (0., 0.))  # No clocks: require the stock renderer to confirm this witness.
    traced, rules, expected, step = coefficients(evidence, build, optimizer, defaults["lr"], betas)
    params = dict(model.named_parameters())
    traced.apply_multipliers(model, rules, traced.bases)
    groups = traced.param_groups(model, rules, traced.bases, defaults["lr"], defaults.get("eps"), optimizer, defaults.get("weight_decay"),
                                 reference=traced.bases, base_betas=betas, stock=True)
    bound = stock(groups).param_groups
    if sorted((g["name"], list(map(id, g["params"]))) for g in bound) != sorted((k, [id(v)]) for k, v in params.items()): raise NoProbe("bad groups")
    if any(g["stock"] != transform.stock for g in bound) or any(t != transform for _, t in expected): return "unmapped", "stock mismatch"
    if any(not defaults.items() <= g.items() for g in bound): raise NoProbe("stock groups differ from defaults")
    if evidence.uncertain or any(not {entry, eps, first, ratio} <= evidence.transforms[k].keys() or (
            freeze(p.response), p.action_ratio, freeze(p.law), betas, p.lr) != evidence.responses.get(k) or p.lr != 1 for k in expected for p in [step.params[k[0], 0]]): raise NoProbe("incomplete transform attribution")
    return "derived", optimizer.name
def measure(target):
    torch.manual_seed(0)
    evidence, previous, frames, stock = Evidence(), sys.getprofile(), [], inspect.isclass(target)
    op = status = reason = None
    try:
        if stock:
            sys.setprofile(evidence.optimizer)
            status, reason = run_optimizer(target, evidence)
        else:
            op = target if callable(target) else operator.attrgetter(target)(torch.ops)
            make = (lambda n: build(n, op)) if callable(target) else probe(op, evidence.info)
            with evidence.attributes():
                sys.setprofile(evidence.profile)
                coefficients(evidence, make, te.ADAM)
    except NoProbe as error: status, reason = "no_probe", str(error)
    except Exception as error:
        frames = [f for f, _ in traceback.walk_tb(error.__traceback__)]
        module = frames[-1].f_globals.get("__name__", "").split(".")[0]
        status = "refused" if isinstance(error, errors.REFUSALS) else "crash" if module == "tensor_engine" else "tool_error"
        reason = (str(error) or type(error).__name__) if status == "refused" else f"{type(error).__name__}: {error}".split("\n")[0]
    finally: sys.setprofile(previous)
    if not stock: return evidence.info | evidence.report_op(op, status, reason, frames)
    return dict(evidence.info, reason=reason, rules={f"{n}: {t!r}": v for (n, t), v in evidence.transforms.items()}) | {"class": status}
class Fixture(Primitive):
    kind, defn, rule_set, assumes, sums = "control", Scale.defn, Scale.rule_set, Scale.assumes, Scale.sums
    sums_operands = unit_constant = False
    def carried(self, op): return tuple(op.inputs[i] for i in pointwise.sources(op, self.defn(op).out))
    def dependence(self, op): return base.Dependence()
    def init_parity(self, op, xs, sweep): return provenance.par_generic(*xs)
declarations = {f.__name__ for f in (Primitive.carried, Primitive.dependence, Primitive.init_parity)}
callbacks = {k for k, v in vars(rules.Context).items() if not k.startswith("_") and callable(v)}
effects = callbacks - {rules.Context.factor.__name__, rules.Context.deviation.__name__}
def control():
    with patch.dict(PRIMITIVES, {Fixture.kind: Fixture()}), patch.object(Scale, "kind", Fixture.kind): return dict(measure(torch.neg), synthetic=True)
def summary(rows, extra=()):
    d, n = (counts := Counter(row["class"] for row in rows.values()))["derived"], len(rows)
    return f"derived {d} / {n} ({100*d/n:.1f}%)" + "".join(f", {k} {counts[k]}" for k in ("hand", "decomposed", *ORDER[3:], "no_probe", *extra))
def isolated(name=""):
    p = subprocess.run([sys.executable, "-m", "tools.calculus_coverage", name], cwd=ROOT, stdout=subprocess.PIPE, env=dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1"))
    return {"class": "tool_error", "reason": f"worker exit {p.returncode}", "export": {}, "rules": {}} if p.returncode else json.loads(p.stdout)
def main(worker=None):
    def git(*args): return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    stocks = {c.__name__: c for _, c in inspect.getmembers(torch.optim, inspect.isclass) if torch.optim.Optimizer in c.__mro__[1:]}
    if worker is not None: return print(json.dumps(measure(stocks.get(worker, worker)) if worker else control()))
    if not (names := list(universe())): sys.exit("WARNING: empty Core ATen universe")
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        check = isolated()
        if check["class"] != "derived" or not check.get("export"): sys.exit(f"WARNING: sandwich control failed: {check}")
        ops = dict(zip(names, pool.map(isolated, names)))
        if not any(r["export"] for r in ops.values()): sys.exit("WARNING: no ATen probe-site stack trace")
        opts = dict(zip(stocks, pool.map(isolated, stocks)))
    descriptors = sorted(o.name for k in te.__all__ if isinstance(o := getattr(te, k), Chain))
    data = dict(master=(sha := git("merge-base", "origin/master", "HEAD")), head=git("rev-parse", "HEAD"), torch=torch.__version__, verified_core=core.available(),
                aten_count=len(names), aten=ops, optimizers=opts, engine_descriptors=descriptors, meaning=MEANING, control=check)
    (path := ROOT / "results" / "coverage").mkdir(parents=True, exist_ok=True)
    (path / (git("rev-parse", "--short", sha) + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    print(f"core ATen: {summary(ops)} | optimizers: {summary(opts, ('unmapped',))}")
    print(MEANING, "Engine descriptors:", ", ".join(descriptors))
    groups = defaultdict(list)
    for name, row in (ops | opts).items():
        if (status := row.get("worst", row["class"])) in ORDER[3:]: groups[status, row["reason"]].append(name)
    for (status, reason), names in sorted(groups.items(), key=lambda item: -len(item[1])): print(f"{status} ({len(names)}) {reason}: {', '.join(names)}")
if __name__ == "__main__": main(*sys.argv[1:])
