"""Count Core ATen overloads and explicitly bound torch optimizers derived by the calculus."""
import dis, functools, inspect, itertools, json, math, multiprocessing as mp, operator, subprocess, sys, traceback
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch
import torch
import tensor_engine as te
from tensor_engine import assumptions, certificate, core, errors, frontend, graph, own_rows, primitives, provenance, rules, torch_optim, verification
from tensor_engine.calculus import STOCK_TRANSFORMS, Chain, Transform, update_descriptors
from tensor_engine import capture, index_maps, input_set, measurable, onset, roles, solve
from tensor_engine.claims import attainment
from tensor_engine.defn import bounds, extents, linear_step, pointwise, slots, structure
from tensor_engine.parameterization import Status, rule_for, qualified_stated
from tensor_engine.primitives import PRIMITIVES, Primitive, Scale, base, keymask, of, route
from tensor_engine.step_constants import LossRead, ParamStep, StepConstants, StepResponse, _Entry, step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tests.test_primitive_hooks import hook_names, owner, overrides

ROOT = Path(__file__).resolve().parents[1]
BATCH, WIDTHS = 3, (8, 16)
MEANING = "ATen derived = derived from the term with no hand rule, not certificate-checked."
ORDER = ("derived", "hand", "no_probe", "refused", "crash", "tool_error")
class NoProbe(Exception): pass

def universe():
    for name in sorted(torch._C._dispatch_get_all_op_names()):
        if name.startswith("aten::"):
            op = operator.attrgetter(name[6:] if "." in name else name[6:] + ".default")(torch.ops.aten)
            if torch.Tag.core in op.tags: yield str(op)

def candidates(schema, n):
    args, kwargs, tensors = [], {}, iter(("x", "peer", "matrix"))
    counts = Counter(str(a.real_type) for a in schema.arguments)
    defaults = {"int": 1, "bool": "Optional[Tensor]" in counts, "float": .25, "number": 2, "Optional[number]": 2, "List[Tensor]": "peers"}
    for a in schema.arguments:
        t = str(a.real_type)
        if a.alias_info and a.alias_info.is_write: raise NoProbe(f"writable argument {a.name}")
        if a.has_default_value() and not (t == "Optional[number]" or t == "Optional[Tensor]" and "peer" not in args):
            if t == "int" and counts[t] == 1 and a.default_value == 0: kwargs[a.name] = 1
            continue
        if t == "Tensor" or t == "Optional[Tensor]" and a.has_default_value():
            if not (value := next(tensors, None)): raise NoProbe(f"no independent tensor witness for {a.name}")
        elif t in ("List[int]", "Optional[List[int]]"): value = [1] * a.N if a.N else "sizes"
        elif t in defaults or t.startswith("Optional"): value = defaults.get(t)
        else: raise NoProbe(f"cannot generate {a.name}: {t}")
        if a.kwarg_only: kwargs[a.name] = value
        else: args.append(value)
    if "x" not in args and "peers" not in args: raise NoProbe("no activation")
    if sum(a.real_type.kind() == "SymIntType" and not a.has_default_value() for a in schema.arguments) > 1:
        raise NoProbe("no joint witness for symbolic extents")
    shapes = [(BATCH, n)]
    if "sizes" in args or any(isinstance(v, list) for v in args): shapes += [(BATCH, n // 2**k, *(2,) * k) for k in (1, 2, 3)]
    for shape in shapes:
        for sizes in ([1], list(shape), [1, 0], [2, 2]) if "sizes" in args else (None,):
            values = [sizes if a == "sizes" else a for a in args]
            yield shape, shape, values, kwargs
            if "peer" in values:
                if "matrix" not in values: yield shape, shape, ["matrix" if a == "peer" else a for a in values], kwargs
                layouts = [shape[:i] + (1,) + shape[i:] for i in range(1, len(shape) + 1)]
                for left, right in itertools.permutations(layouts, 2): yield left, right, values, kwargs

class Calls(torch.utils._python_dispatch.TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append(func)
        return func(*args, **(kwargs or {}))

class Sandwich(torch.nn.Module):
    def operands(self, x):
        def project(layer, shape):
            y = layer(x)
            y = y.long() if self.integral else y
            return y.reshape(shape) if len(shape) != 2 else y
        values = {"x": project(self.left, self.shape)}
        if self.matrix: values["matrix"] = self.matrix.weight
        if self.peer:
            values["peer"] = project(self.peer, self.other)
            values["peers"] = [values["x"], values["peer"]]
        return [values.get(a, a) if isinstance(a, str) else a for a in self.args]
    def probe_site(self, args): return self.fn(*args, **self.kwargs)
    def forward(self, x):
        y = self.probe_site(self.operands(x))
        y = y[0] if self.unpack else y
        y = y.real if self.real else y.float() if self.cast else y
        return self.right(y.reshape(-1, self.right.in_features) if self.reshape else y)

def build(n, fn=torch.tanh, spec=None, op=None, integral=False, info=None):
    m = Sandwich()
    m.fn, m.integral, m.left = fn, integral, torch.nn.Linear(n, n, bias=False)
    m.shape, m.other, m.args, m.kwargs = spec or ((BATCH, n), None, ["x"], {})
    m.matrix = torch.nn.Linear(n, n, bias=False) if "matrix" in m.args else None
    m.peer = torch.nn.Linear(n, n, bias=False) if "peer" in m.args or "peers" in m.args else None
    args, seen = m.operands(torch.randn(BATCH, n)), Calls()
    with torch.no_grad(), seen:
        seen.calls = []
        try: y = m.probe_site(args)
        except (TypeError, RuntimeError, ValueError, IndexError) as error: raise NoProbe(str(error).split("\n")[0]) from error
    if info is not None: info.update(dispatch=list(map(str, seen.calls)), spelling=getattr(fn, "__qualname__", str(fn)))
    if op and seen.calls != [op]: raise NoProbe(f"eager dispatch: {seen.calls}")
    m.unpack = isinstance(y, (list, tuple))
    if m.unpack and info is not None: info.update(outputs=len(y), selected=0)
    y = y[0] if m.unpack and y else y
    if not isinstance(y, torch.Tensor) or not y.numel(): raise NoProbe("no nonempty tensor result")
    m.real, m.cast, m.reshape = y.is_complex(), not y.is_floating_point(), y.ndim != 2 or y.size(0) != BATCH
    m.right = torch.nn.Linear(y.numel() // BATCH if y.numel() % BATCH == 0 else y.numel(), 1, bias=False)
    return m

def probe(op, info):
    name, widths = op._schema.name.split("::")[1], (*WIDTHS, frontend._third_value("width", *WIDTHS))
    functions = [(getattr(lib, name, None), False) for lib in (torch, torch.nn.functional)] + [(op, False)]
    if all(str(a.real_type) in ("Tensor", "number") for a in op._schema.arguments): functions.append((op, True))
    for specs in zip(*(candidates(op._schema, n) for n in widths), strict=True):
        for fn, integral in functions:
            if not callable(fn): continue
            def make(n): return build(n, fn, specs[widths.index(n)], op, integral, info)
            info.clear()
            try:
                for n in widths: make(n)(torch.randn(BATCH, n))
                return make, fn
            except NoProbe as error: reason = str(error)
    raise NoProbe(reason)
# Audited metadata, registry and graph-wide bookkeeping readers; all other kind reads default to unresolved.
scans = (own_rows.own_rows, keymask.derived_diagonals, route.refresh_routed_support)
scan_codes = {f.__code__ for f in scans}
readers = (*scans, graph.Graph._content_key, rules.reads_init_coherence, primitives.forward_homogeneity_theorem,
           verification.verified, slots.coherence, extents.validate, certificate.overlap_lines,
           frontend._Builder.hide_shared_layout_grads, graph.Graph._scale_reads, rules._rule_set_reads_init_coherence.__wrapped__,
           rules.ranked, rules.operands, Primitive._rules, Primitive.regime_reads, Primitive.decided, attainment.Symbolic.run)
audited = {id(c) for f in readers for c in (f.__code__, *f.__code__.co_consts) if inspect.iscode(c)}
aliases = (graph.Graph._op, frontend._Builder.alias_layout, base._pair_sources, base._reached, measurable._sweep,
           graph.Graph._scale_reads, certificate.node_fields, certificate._valued, structure.op_position_moves, structure.keeps_span,
           input_set._reads, roles.summed_writes, rules.forward, solve._eps_crossovers, index_maps._key_floors,
           base.count_rate_stated, onset._singular_kinks, capture.input_laws, bounds.known_scale,
           provenance.summed_reads, roles._skip_branch, verification.verified, rules.ranked, rules.operands, attainment.Symbolic.run)
registry = {id(c) for f in aliases for c in (f.__code__, *f.__code__.co_consts) if inspect.iscode(c)}
@functools.cache
def direct(code):
    instructions = (i for i in dis.get_instructions(code, show_caches=True) if i.opname != "EXTENDED_ARG")
    return {a.offset for a, b in itertools.pairwise(instructions) if b.opname == "LOAD_ATTR" and b.arg & 1 and hasattr(Primitive, b.argval)}
visit, read_step = frontend._Builder.visit.__code__, linear_step._read.__code__
watched = {f.__code__.co_name for f in (*scans, frontend._Builder.visit, frontend._Builder.run, frontend.stacks_as_cat,
                                        frontend.inherit_meta, Primitive._rules, Primitive.first_step, linear_step._read, base.semantics.forward)}
entry, eps, first = (f.__code__.co_name for f in (Transform.entry, Transform.eps, Transform.first_step))

def live_nodes(graph):
    live = set()
    for n in reversed(graph.nodes):
        if n.op == "output" or n in live: live.update(n.all_input_nodes)
    return live

def source(op): return op.output.source if getattr(getattr(op, "output", None), "producer", None) is op else op

class Evidence:
    def __init__(self):
        hooks, self.info, self.roles = hook_names(Primitive, PRIMITIVES), {}, defaultdict(dict)
        self.pending, self.responses, self.selected = {}, {}, {}
        for role, f in ((entry, Chain.step_entry), (eps, Chain.eps), (first, _Entry.response)):
            for t in STOCK_TRANSFORMS: self.roles[id(getattr(t, role).__code__)][f.__code__] = role
        self.calls = {id(f.__code__): k for p in PRIMITIVES.values() for k in hooks
                      if owner(type(p), k) not in (None, Primitive) and inspect.isfunction(f := getattr(type(p), k))}
        self.targets, self.sites, self.nodes, self.rules = {}, {}, defaultdict(list), defaultdict(set)
        self.terms, self.steps, self.hand, self.uncertain = set(), set(), set(), set()
        self.transforms, self.fn, self.export, self.replacements, self.effects = defaultdict(dict), None, None, False, False

    def record(self, key, group, detail):
        group.add(key)
        self.rules[key].add(detail)
    def attributes(self):
        def read(p, key):
            value = object.__getattribute__(p, key)
            code = (caller := sys._getframe(1)).f_code
            if key in ("kind", "rule_set", "__dict__") and id(code) not in audited:
                if code is of.__code__ and (parent := caller.f_back):
                    if parent.f_code is self.profile.__code__ or id(parent.f_code) in registry or parent.f_lasti in direct(parent.f_code): return value
                if code is attainment.Unattained.gaps.__code__ and caller.f_locals["kind"] != value: return value
                if code is attainment.InitStructure._charging.__code__ and caller.f_locals["key"][0] != value: return value
                self.record(source(p) if isinstance(p, graph.Op) else p, self.uncertain, f"possible dispatch {code.co_qualname}:{caller.f_lineno}")
            return value
        return patch.object(Primitive, "__getattribute__", read), patch.object(graph.Op, "__getattribute__", read)
    def profile(self, frame, event, result):
        code = frame.f_code
        if event not in ("call", "return") or code.co_name not in watched and id(code) not in self.calls and code is not Primitive.forward.__code__: return
        local = frame.f_locals
        if event == "return" and code in scan_codes: self.effects |= bool(result or local.get("groups"))
        elif code is frontend.stacks_as_cat.__code__ and event == "call" and self.export is None:
            self.export, marker = local["gm"].graph, f"in {Sandwich.probe_site.__name__}"
            self.sites = {n: n.name for n in live_nodes(self.export) if marker in (n.stack_trace or "")}
            self.targets = {n.name: n.target for n in self.sites}
            self.replacements = any(isinstance(v, torch.Tensor) for n in self.sites if torch.Tag.core in getattr(n.target, "tags", ())
                                    for v in torch.utils._pytree.tree_leaves(n.meta.get("example_value")))
        elif code is frontend.inherit_meta.__code__ and event == "return" and local["node"] in self.sites:
            self.sites.update(dict.fromkeys(local["created"], self.sites[local["node"]]))
        elif code is frontend._Builder.run.__code__ and event == "call":
            live = live_nodes(local["self"].gms[0].graph)
            self.sites = {n: s for n, s in self.sites.items() if n in live}
        elif code is visit and (node := local["n1"]) in self.sites:
            ops = local["self"].g.ops
            if event == "call": self.start = len(ops)
            else: self.nodes[node].extend(ops[self.start:])
        elif event == "return" and result is not None and code is Primitive._rules.__code__:
            self.selected[source(local["op"])] = result
            if result.source is None: self.record(source(local["op"]), self.hand, f"RuleSet {result.name}: hand")
        elif code in (Primitive.forward.__code__, Primitive.first_step.__code__):
            if event == "call": self.pending[frame] = (source(local["op"]), tuple(local["xs"]), None)
            else:
                key, _, seen = self.pending.pop(frame)
                if result is None or (seen != tuple(result) if code is Primitive.forward.__code__ else seen is not result): self.uncertain.add(key)
        elif event == "return" and result is not None and code in (base.semantics.forward.__code__, read_step):
            caller = frame.f_back
            while caller and caller not in self.pending: caller = caller.f_back
            if not caller: return
            key, xs, _ = self.pending[caller]
            if key != source(local["op"]) or xs != tuple(local["xs"]): self.uncertain.add(key)
            self.pending[caller] = key, xs, result if code is read_step else tuple(result)
            if code is read_step: self.record(key, self.steps, "defn.linear_step")
            elif self.selected.get(key) is (rs := local["rs"]) and rs.source: self.record(key, self.terms, f"RuleSet {rs.name}: {rs.source}")
        elif event == "call" and (hook := self.calls.get(id(code))):
            _, args, kwargs, _ = inspect.getargvalues(frame)
            receiver, *values = (*local.values(), *local.get(args, ()), *local.get(kwargs, {}).values())
            ops = {o for o in values if isinstance(o, graph.Op) and of(o) is receiver}
            for o in ops: self.record(source(o), self.hand if len(ops) == 1 else self.uncertain, f"hook {hook}")
            if (node := local.get("node")) in self.sites: self.record(node, self.hand, f"hook {hook}")
    def optimizer(self, frame, event, result):
        if event != "return": return
        if saved := self.pending.pop(frame, None):
            key, role, name, value = saved
            if value is not (result[0] if role == first and isinstance(result, tuple) else result): raise NoProbe("discarded transform")
            self.transforms[key][role] = name
            if role == first: self.responses[key] = value
        if not (roles := self.roles.get(id(frame.f_code))): return
        transform, caller = next((v for v in frame.f_locals.values() if isinstance(v, Transform)), None), frame.f_back
        while caller and caller.f_code not in roles: caller = caller.f_back
        if caller and (role := roles[caller.f_code]):
            param = (caller.f_locals["self"].op if role == first else caller.f_locals["r"]).param
            self.pending[caller] = (param.name, transform), role, frame.f_code.co_qualname, result
    def report_op(self, op, status, reason, frames):
        origin, rules, members = {}, {}, defaultdict(list)
        complete = set() if self.effects else (self.terms & self.steps) - self.uncertain
        for node, site in self.sites.items():
            keys = {source(o) for o in self.nodes[node]}
            handled = "hand" if not keys.isdisjoint(self.hand) or node in self.hand else "derived"
            eligible = all(source(o) in self.hand or source(o) in complete and of(o) not in self.uncertain
                           and not overrides(Primitive, {0: of(o)}) for o in self.nodes[node])
            members[site].append(handled if keys and eligible else "no_probe")
            for o in self.nodes[node]:
                if source(o) in origin and not status: status, reason = "no_probe", "ambiguous IR correspondence"
                origin[source(o)] = site
                rules[o.output.name] = sorted(self.rules[source(o)] | self.rules[node] | self.rules[of(o)])
        parts = {s: max(members[s], key=ORDER.index, default="no_probe") for s in self.targets}
        failed = None
        for frame in frames:
            node = frame.f_locals["n1"] if frame.f_code is visit else frame.f_locals.get("node")
            if isinstance(node, torch.fx.Node): failed = self.sites.get(node)
            elif isinstance(o := frame.f_locals.get("op"), graph.Op) and getattr(o, "output", None) is not None: failed = origin.get(source(o))
        if failed in parts: parts[failed] = status
        elif status == "refused": status, reason = "no_probe", f"unattributed to probe site: {reason}"
        credit = max(parts.values(), key=ORDER.index, default="no_probe")
        row = {"export": {k: getattr(t, "__qualname__", str(t)) for k, t in self.targets.items()}, "rules": rules}
        if status in (None, "refused") and not {op, self.fn}.intersection(self.targets.values()):
            if self.replacements: row, status = dict(row, parts=parts, worst=credit), "decomposed"
            else: status, reason = "no_probe", reason or "no witnessed target or Core replacement"
        why = {"derived": "term", "hand": "hand rule or hook", "no_probe": "incomplete rule attribution"}
        return {**row, "class": status or credit, "reason": reason or why[credit]}

def coefficients(evidence, make, optimizer, lr=1., betas=torch_optim.DEFAULT_BETAS):
    traced = te.trace(make, lambda m: (torch.randn(BATCH, m.left.in_features),), WIDTHS, {"x": "BF"}, objective=te.MSE, use_export=True)
    d = te.derive_for(traced.graph, optimizer)
    evidence.info["derivation"] = te.format_stated(d.stated)
    if d.unsound or d.violations or d.issues: raise NoProbe(str((d.unsound, d.violations, d.issues)))
    rules, updates = te.parameterize(d, optimizer), update_descriptors(optimizer, d.params)
    evidence.info.update(coefficients=te.format_stated(qualified_stated(rules)),
                         assumes={k: te.format_stated(r.assumes) for k, r in rules.items()})
    for name, p in traced.graph.params.items():
        rule = rule_for(rules, name, p.trainable)
        status = (Status.UNREACHED if name in d.unreached else Status.UNSTEPPED if name in d.unstepped
                  else Status.STEPPED if p.trainable else Status.FROZEN)
        stepped, result = status is Status.STEPPED, d.params.get(name)
        if rule.param != name or rule.status is not status or (name in updates) != stepped or rule.update != updates.get(name):
            raise NoProbe(f"{name}: inconsistent update status or descriptor")
        damped = stepped and optimizer.has_eps(result.param, result.geometry)
        fields = ((rule.multiplier, True), (rule.init_std, result is not None and result.sigma is not None),
                  (rule.eps, damped), (rule.lr, stepped), (rule.weight_decay, stepped),
                  (rule.one_minus_beta1, stepped), (rule.one_minus_beta2, stepped))
        if any(not isinstance(value, (te.Mono, te.Envelope)) if required else value is not None for value, required in fields):
            raise NoProbe(f"{name}: inconsistent update coefficients")
    expected, shape = {(n, u[0]) for n, u in updates.items()}, Shape(traced.base_sizes, traced.ratios(traced.bases), {})
    step = step_constants(GraphModel(traced.graph, d, rules, shape), optimizer, batch=BATCH, betas=betas,
                          base_lr=lr, data=assumptions.DataLaw(gaussian_target_rms=1.))
    if isinstance(step, StepConstants): evidence.info["first_step"] = te.format_stated(step.stated)
    wanted = {(name, 0): t.name for name, t in expected}
    if (not wanted or not isinstance(step, StepConstants) or not isinstance(step.params, dict)
            or step.params.keys() != wanted.keys() or step.betas != betas or not math.isfinite(step.gain())
            or step.losses.keys() != {x.name for x in traced.graph.loss_inputs}
            or any(not isinstance(v, LossRead) or v.name != k or v.law != te.MSE.law or v.classes != 1 or v.rows != BATCH
                   or not all(map(math.isfinite, (v.seed, v.ms, v.energy, v.ceiling, v.logit_kurt))) for k, v in step.losses.items())
            or any(not isinstance(p, ParamStep) or (p.name, p.layer) != key or p.transform != wanted[key]
                   or tuple(p.losses) != tuple(step.losses) or not isinstance(p.response, StepResponse)
                   or not all(map(math.isfinite, (p.lr, p.gain, p.step_fro, p.response.gain, p.response.fro)))
                   for key, p in step.params.items())):
        raise NoProbe("missing or inconsistent parameter first-step predictions")
    return traced, rules, expected, step

def run_optimizer(stock, evidence):
    transform = next((t for t in STOCK_TRANSFORMS if getattr(torch.optim, t.stock) is stock), None)
    if not transform: return "unmapped", "no stock binding"
    optimizer, model = Chain(transform), build(WIDTHS[0])
    defaults = stock(model.parameters()).defaults
    lr, epsilon, decay = defaults["lr"], defaults.get("eps"), defaults.get("weight_decay")
    betas = defaults.get("betas", (0., 0.))  # No clocks: require the stock renderer to confirm this witness.
    traced, rules, expected, step = coefficients(evidence, build, optimizer, lr, betas)
    params = dict(model.named_parameters())
    traced.apply_multipliers(model, rules, traced.bases)
    groups = traced.param_groups(model, rules, traced.bases, lr, epsilon, optimizer, decay,
                                 reference=traced.bases, base_betas=betas, stock=True)
    bound = stock(groups).param_groups
    if (len(bound) != len(params) or {g["name"] for g in bound} != params.keys()
            or any(len(g["params"]) != 1 or g["params"][0] is not params[g["name"]] for g in bound)):
        raise NoProbe("optimizer groups do not match model parameters")
    if any(g["stock"] != transform.stock for g in bound) or any(t != transform for _, t in expected): return "unmapped", "stock mismatch"
    if any(not defaults.items() <= g.items() for g in bound): raise NoProbe("stock groups differ from defaults")
    if any(not {entry, first, eps} <= evidence.transforms[k].keys() or step.params[k[0], 0].response is not evidence.responses.get(k)
           for k in expected): raise NoProbe("incomplete transform attribution")
    return "derived", optimizer.name

def measure(target):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    evidence, previous, frames = Evidence(), sys.getprofile(), []
    stock, op, status, reason = inspect.isclass(target), None, None, None
    try:
        if stock:
            sys.setprofile(evidence.optimizer)
            status, reason = run_optimizer(target, evidence)
        else:
            op = operator.attrgetter(target)(torch.ops)
            make, evidence.fn = probe(op, evidence.info)
            read, observe = evidence.attributes()
            with read, observe:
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
    rules = {f"{name}: {t!r}": calls for (name, t), calls in evidence.transforms.items()}
    return {**evidence.info, "class": status, "reason": reason, "rules": rules}

def control():
    class Term(Primitive):
        kind, defn, rule_set, assumes, sums = "control", Scale.defn, Scale.rule_set, Scale.assumes, Scale.sums
        sums_operands = unit_constant = False
    def carried(p, op): return tuple(op.inputs[i] for i in pointwise.sources(op, p.defn(op).out))
    def dependence(p, op):
        if len(op.inputs) != 1 or op.param or not p.elementwise(op): raise NoProbe("not unary pointwise")
        return base.Dependence()
    with (patch.dict(PRIMITIVES, {Term.kind: Term()}), patch.object(Scale, "kind", Term.kind),
          patch.multiple(Primitive, carried=carried, dependence=dependence,
                         init_parity=lambda p, op, xs, sweep: provenance.par_generic(*xs))):
        return dict(measure(str(torch.ops.aten.neg.default)), synthetic=True)

def summary(rows, extra=()):
    d, n = (counts := Counter(row["class"] for row in rows.values()))["derived"], len(rows)
    return f"derived {d} / {n} ({100*d/n:.1f}%)" + "".join(f", {k} {counts[k]}" for k in ("hand", "decomposed", *ORDER[3:], "no_probe", *extra))

def main():
    def git(*args): return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    if not (names := list(universe())): sys.exit("WARNING: empty Core ATen universe")
    stocks = {c.__name__: c for c in vars(torch.optim).values() if inspect.isclass(c)
              and c is not torch.optim.Optimizer and issubclass(c, torch.optim.Optimizer)}
    mp.set_forkserver_preload(["tensor_engine.frontend", "tensor_engine.step_constants", "torch._dynamo"])
    ctx = mp.get_context("forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn")
    with ctx.Pool(2, maxtasksperchild=1) as pool:
        check = pool.apply(control)
        if check["class"] != "derived" or not check.get("export"): sys.exit(f"WARNING: sandwich control failed: {check}")
        ops = dict(zip(names, pool.map(measure, names, 1)))
        if not any(r["export"] for r in ops.values()): sys.exit("WARNING: no ATen probe-site stack trace")
        opts = dict(zip(stocks, pool.map(measure, list(stocks.values()), 1)))
    descriptors = sorted(o.name for k in te.__all__ if isinstance(o := getattr(te, k), Chain))
    sha = git("merge-base", "origin/master", "HEAD")
    data = dict(master=sha, head=git("rev-parse", "HEAD"), torch=torch.__version__, verified_core=core.available(),
                aten_count=len(names), aten=ops, optimizers=opts, engine_descriptors=descriptors, meaning=MEANING, control=check)
    path = ROOT / "results" / "coverage" / (git("rev-parse", "--short", sha) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"core ATen: {summary(ops)} | optimizers: {summary(opts, ('unmapped',))}")
    print(MEANING, "Engine descriptors:", ", ".join(descriptors))
    groups = defaultdict(list)
    for name, row in (ops | opts).items():
        if (status := row.get("worst", row["class"])) in ("refused", "crash", "tool_error"):
            message = row["reason"]
            for site in row.get("export", {}): message = message.removesuffix(" at " + site)
            groups[status, message].append(name)
    for (status, reason), names in sorted(groups.items(), key=lambda item: -len(item[1])):
        print(f"{status} ({len(names)}) {reason}: {', '.join(names)}")

if __name__ == "__main__": main()
