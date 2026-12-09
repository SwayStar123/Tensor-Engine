"""Verified-coverage trace of a release model's coefficients: every Python function the engine executes from import to
`parameterize` (`sys.monitoring`, per phase), classified as (a) verified core, (b) rule model, (c) claim, (e) unverified
Python, with the claims the coefficients read (by credit kind) and the assumptions they state (d).

Each coefficient is charged with the whole derivation, as `verification.verified` charges it (no narrowing to the rows a
coefficient enters is proved). ``trace`` writes one model's JSON; ``break`` perturbs one function and reports whether the
coefficients moved and whether the trace lists it; ``credit`` finds over-credit candidates in a checkout; ``report``
joins them (docs/research/verified_coverage.md)."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASES = ("import", "trace", "derive", "parameterize")
MON = sys.monitoring
TOOL = MON.PROFILER_ID

# (b): the rule language's Python evaluator, vocabulary and shared gains (`Rules/Lang.lean`'s eval and its helpers are
# the Lean twins, tied by the differential test), and the rule sets (data); Python-only branches named in
# docs/formalization.md "Rule-level verification" stay (e)
RULE_MODEL = ("tensor_engine/rulelang/semantics.py", "tensor_engine/rulelang/vocabulary.py",
              "tensor_engine/rulelang/__init__.py", "tensor_engine/rules.py")
RULE_MODEL_PYTHON_ONLY = ("_LPContext.minimum",)
PLUMBING = ("__repr__", "__str__", "__format__")       # rendering, no decision


class Recorder:
    """The code objects started per phase; each location reports once per phase (`DISABLE`, re-armed per phase)."""

    def __init__(self):
        self.phase = "import"
        self.seen: dict[str, set] = {p: set() for p in (*PHASES, "after")}
        self.forks = 0

    def start(self, code, offset):
        self.seen[self.phase].add((code.co_filename, code.co_qualname, code.co_firstlineno))
        return MON.DISABLE

    def enter(self, phase):
        self.phase = phase
        MON.restart_events()

    def __enter__(self):
        MON.use_tool_id(TOOL, "verified_coverage")
        MON.register_callback(TOOL, MON.events.PY_START, self.start)
        MON.set_events(TOOL, MON.events.PY_START)
        os.register_at_fork(after_in_parent=self._forked)
        return self

    def _forked(self):
        self.forks += 1         # a child's calls are not recorded: a fork is a blind spot

    def __exit__(self, *exc):
        MON.set_events(TOOL, 0)
        MON.free_tool_id(TOOL)


def relative(filename: str) -> str:
    try:
        return Path(filename).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return "<external>/" + Path(filename).name if "site-packages" not in filename else \
            "<site-packages>/" + filename.split("site-packages/", 1)[1].split("/", 1)[0]


def classify(path: str, qualname: str, core_requested: bool) -> str:
    """The class of one executed function; ``core_requested``: the core's ctypes request ran."""
    leaf = qualname.rsplit(".", 1)[-1]
    if not path.startswith("tensor_engine/"):
        return "harness" if not path.startswith("<") else "third-party"
    if leaf in PLUMBING or path == "tensor_engine/errors.py":
        return "plumbing"
    if path == "tensor_engine/core.py":
        return "a" if core_requested else "a-fallback"
    if path in RULE_MODEL and not any(qualname.endswith(p) for p in RULE_MODEL_PYTHON_ONLY):
        return "b"
    if path.startswith("tensor_engine/primitives/") and leaf == "rule_set":
        return "b"
    if path.startswith("tensor_engine/claims/"):
        return "c"
    return "e"


def procedure(qualname: str) -> str:
    """The top-level function or method a code object belongs to (nested functions and lambdas fold into it)."""
    return qualname.split(".<locals>", 1)[0]


def derived(model: str, optimizer: str, rec: Recorder | None):
    """The release path (`tools.formalization_map.release_rules`) for one replica: trace, derive, parameterize."""
    import torch
    from experiments.models.frontier import REDUCED
    from experiments.release import arms
    from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, trace
    from tensor_engine.claims.core import claims_computed
    from tensor_engine.geometry import PRESETS
    from tensor_engine.objectives import CROSS_ENTROPY
    from experiments.frontier_rules import OPTIMIZERS
    opt = ADAM if optimizer == "adam" else OPTIMIZERS[optimizer]
    gauge = PRESETS["hyperp"].gauge if optimizer == "hyperp" else MultiplierFree()
    rep = REDUCED[model]
    if rec:
        rec.enter("trace")
    torch.manual_seed(0)
    traced = trace(rep.build, lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                   axes=rep.trace_axes, objective=CROSS_ENTROPY)
    if rec:
        rec.enter("derive")
    with claims_computed() as derive_read:
        d = derive_for(traced.graph, opt)
    if rec:
        rec.enter("parameterize")
    with claims_computed() as rendered:
        rules = parameterize(d, opt, gauge, training=arms.engine_training(d))
    return traced, d, rules, derive_read | rendered


def coefficients(rules) -> list[dict]:
    return [{"param": name, "coefficient": c, "level": v.level.value, "value": str(getattr(rule, c)),
             "uncredited": list(v.uncredited), "stated": list(v.stated), "issues": len(v.issues)}
            for name, rule in rules.items() for c, v in (rule.verification or {}).items()]


def rule_model_kinds(graph) -> dict[str, dict[str, str]]:
    """By op kind in the graph, per direction: rule set (b), Python method (e), or none."""
    from tensor_engine.primitives import of
    out = {}
    for op in graph.ops:
        prim = of(op)
        out.setdefault(op.kind, {d: "rule_set" if prim.runs_rule_set(d) else "python" if prim.defines(d) else "none"
                                 for d in ("forward", "delta", "backward", "param_activation")})
    return out


def deciders() -> dict:
    """Record, by decided obligation, the functions that construct its `Decided` (the deciding sites)."""
    from tensor_engine.assumptions import Decided
    sites: dict[str, set] = {}
    post = Decided.__post_init__

    def recorded(self):
        caller = sys._getframe(2).f_code     # 1: the dataclass __init__
        sites.setdefault(self.name, set()).add(f"{relative(caller.co_filename)}:{caller.co_qualname}")
        post(self)
    Decided.__post_init__ = recorded
    return sites


def trace_model(model: str, optimizer: str, out: Path) -> None:
    with Recorder() as rec:
        import tensor_engine  # noqa: F401  (recorded under "import")
        import experiments.release.arms  # noqa: F401
        sites = deciders()
        traced, d, rules, read = derived(model, optimizer, rec)
        rec.enter("after")
    from tensor_engine import core
    from tensor_engine.claims.credit import BRIDGES
    core_requested = any(q == "request" and f.endswith("tensor_engine/core.py")
                         for phase in PHASES for f, q, _ in rec.seen[phase])
    functions = []
    for phase in PHASES:
        for filename, qualname, line in sorted(rec.seen[phase]):
            path = relative(filename)
            functions.append({"phase": phase, "path": path, "qualname": qualname, "line": line,
                              "class": classify(path, qualname, core_requested)})
    stated = {s.name: s.text if hasattr(s, "text") else str(s) for s in d.stated}
    decided = [{"name": x.name, "outcome": x.outcome.value, "reason": x.reason, "sites": sorted(sites.get(x.name, ()))}
               for x in d.decided]
    from experiments.models.frontier import REDUCED
    data = {"model": model, "optimizer": optimizer, "axes": sorted(REDUCED[model].trace_axes), "core_available": core.available(), "forks": rec.forks,
            "claims_read": {c: BRIDGES.get(c, "no record") for c in sorted(read)},
            "derivation_claims_read": sorted(d.claims_read), "stated": stated,
            "decided": decided, "unresolved": [str(i) for i in d.unresolved],
            "param_stated": sorted({s.name for found in d.param_stated.values() for s in found}),
            "rule_assumes": sorted({s.name for rule in rules.values() for s in rule.assumes}),
            "coefficients": coefficients(rules), "functions": functions,
            "kinds": rule_model_kinds(traced.graph)}
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"wrote {out}: {len(functions)} function-phases, {len(data['coefficients'])} coefficients")


def break_model(model: str, optimizer: str, target: str, returns: str, baseline: Path) -> None:
    """Re-derive with ``target`` (path:qualname) made to return ``returns``; report the coefficients that moved against
    ``baseline`` (a `trace` JSON) and whether that trace lists the target, by class and phase."""
    import ast
    import importlib
    path, qualname = target.split(":")
    module = importlib.import_module(path.removesuffix(".py").replace("/", "."))
    obj = module
    for part in qualname.split("."):
        obj = getattr(obj, part)
    value = ast.literal_eval(returns)
    namespace = {"__value": value}
    exec("def stub(*args, **kwargs):\n    return __value", namespace)
    obj.__code__ = namespace["stub"].__code__.replace(co_name=obj.__code__.co_name)
    obj.__globals__["__value"] = value
    _, _, rules, _ = derived(model, optimizer, None)
    base = json.loads(baseline.read_text(encoding="utf-8"))
    before = {(c["param"], c["coefficient"]): c["value"] for c in base["coefficients"]}
    after = {(c["param"], c["coefficient"]): c["value"] for c in coefficients(rules)}
    moved = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    listed = sorted({(f["phase"], f["class"]) for f in base["functions"]
                     if f["path"] == path and procedure(f["qualname"]) == qualname})
    print(f"target {target} -> {returns!r}: {len(moved)} of {len(before)} coefficients moved; the trace lists it as "
          f"{listed or 'NOTHING'}")
    for key in moved[:5]:
        print(f"  {key[0]} {key[1]}: {before.get(key)} -> {after.get(key)}")


# ------------------------------------------------------------------------------------------------ over-credit checks

MODEL_READER = (".rule_set.", "rules.")     # a reading inside a rule set or the shared gains: the rule model's
HYP_WORDS = ("Measurable", "Integrable", "IndepFun", "iIndepFun", "MemLp", "HasDerivAt", "Continuous", "Monotone",
             "Differentiable", "AEStronglyMeasurable", "Summable")
RELATION = re.compile(r"(?<![:=])(=|≤|<|≥|>|≠|∈|∉)(?!>)")


def _groups(text: str):
    """The top-level bracket groups of ``text`` with the character following each."""
    depth, start = 0, None
    for i, ch in enumerate(text):
        if ch in "([{":
            if depth == 0:
                start = i
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0 and start is not None:
                yield text[start], text[start + 1:i], text[i + 1:i + 4].strip()


def _premises(body: str) -> list[str]:
    """The hypotheses of a generated Lean statement: parenthesised propositions before an arrow, and binders whose type
    is a proposition (a relation or a property such as Measurable); positivity of a single variable listed apart."""
    found = []
    for line in body.splitlines():
        if line.strip().startswith("let "):
            continue
        stack = [line]
        while stack:
            text = stack.pop()
            for bracket, inner, after in _groups(text):
                top = "".join(inner[a:b] for a, b in _top_spans(inner))
                if bracket == "(" and ":" in top and "∀" not in top.split(":", 1)[0]:
                    kind = top.split(":", 1)[1]
                    if RELATION.search(kind) or any(w in kind for w in HYP_WORDS):
                        found.append(inner.strip())
                elif bracket == "(" and after.startswith("→") and (RELATION.search(inner) or
                                                                   any(w in inner for w in HYP_WORDS)):
                    found.append(inner.strip())
                stack.append(inner)
        for m in re.finditer(r"(?:^|[,∧(]\s*)((?:" + "|".join(HYP_WORDS) + r")[^→,]*?)\s*→", line):
            found.append(m.group(1).strip())
    return list(dict.fromkeys(found))


def _top_spans(text: str):
    depth, start = 0, 0
    for i, ch in enumerate(text):
        if ch in "([{":
            if depth == 0:
                yield start, i
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                start = i + 1
    yield start, len(text)


def lean_statements(root: Path) -> dict[str, str]:
    """By generated Lean definition name, its body (formal/TensorEngine/Generated)."""
    out = {}
    for path in (root / "formal" / "TensorEngine" / "Generated").glob("*.lean"):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"^def (\w+)\s*:\s*Prop\s*:=\n(.*?)(?=\n/--|\n(?:def|theorem|end|namespace) |\Z)", text,
                             re.S | re.M):
            out[m.group(1)] = m.group(2)
    return out


def over_credit(root: Path) -> dict:
    """The mechanical over-credit candidates of the checkout at ``root``: rule credit read outside the rule model,
    credited claims whose Lean statements carry premises no condition links, and decided premises' deciders."""
    sys.path.insert(0, str(root))
    from tensor_engine import claim_readers
    from tensor_engine.claims import CLAIMS
    from tensor_engine.claims.credit import BRIDGES, TOTAL
    sys.path.insert(0, str(root / "tools"))
    from tools.formalization_map import conditions, stated_sites
    readers = claim_readers.readers()
    statements = lean_statements(root)
    sites = stated_sites()[0]
    linked = {claim: [n for n, info in sites.items() if claim in info["consequence"]] for claim in CLAIMS}
    out = {"outside_model": {}, "premises": {}, "credited": sorted(c for c, b in BRIDGES.items()
                                                                  if b in ("rule", "executor")),
           "readers": {c: list(r) for c, r in readers.items()}, "bridges": dict(BRIDGES)}
    for claim in out["credited"]:
        outside = [r for r in readers.get(claim, ()) if not any(m in r if m.startswith(".") else r.startswith(m)
                                                                for m in MODEL_READER)]
        if outside:
            out["outside_model"][claim] = {"bridge": BRIDGES[claim], "readers": outside,
                                           "model_readers": [r for r in readers.get(claim, ()) if r not in outside]}
        defs = {name: body for name, body in statements.items() if name == claim or name.startswith(claim + "_")}
        premises = {name: p for name, body in defs.items() if (p := _premises(body))}
        if premises:
            out["premises"][claim] = {"bridge": BRIDGES[claim], "total": claim in TOTAL,
                                      "conditions": list(conditions(CLAIMS[claim])), "linked": linked.get(claim, []),
                                      "premises": premises}
    return out


# ------------------------------------------------------------------------------------------------ report

LAW = re.compile(r"∫|Indep|iIndepFun|IsGaussian|gaussian")
REGULARITY = re.compile(r"MemLp|Integrable|Measurable|AEStronglyMeasurable|Summable")
BOUND = re.compile(r"≤|<|≥|>|≠|∉|Monotone|∃")


def premise_kind(premise: str) -> str:
    """law (moments or independence of the inputs), bound (an inequality, a nonvanishing, an existence or a
    monotonicity), regularity (existence of moments) or equation (a recursion, an initial value or a structural identity
    such as rows summing to one: the executed op's definition or a structural check must supply it)."""
    if LAW.search(premise):
        return "law"
    if BOUND.search(premise.replace("→", "").replace("=>", "")):
        return "bound"
    return "regularity" if REGULARITY.search(premise) else "equation"


LAW_CALLS = re.compile(r"predict|quadrature|gaussian|erf|_law|moments_at")


def law_reach(root: Path, site: str, depth: int = 4) -> list[str]:
    """The call chains from a deciding site (path:qualname) into a law evaluation (`LAW_CALLS`): a value computed at an
    assumed input law, such as `Primitive.predict` at a unit-RMS Gaussian; module functions followed wherever named
    (called or passed on)."""
    import ast
    path, qualname = site.split(":")
    if not (root / path).is_file():
        return []
    tree = ast.parse((root / path).read_text(encoding="utf-8"))
    defs = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    start = defs.get(procedure(qualname).rsplit(".", 1)[-1])
    chains, todo, seen = [], [(start, [])] if start else [], set()
    while todo:
        node, chain = todo.pop()
        for ref in (n for n in ast.walk(node) if isinstance(n, (ast.Name, ast.Attribute))):
            name = getattr(ref, "id", getattr(ref, "attr", ""))
            if LAW_CALLS.search(name):
                chains.append(" -> ".join((*chain, name)))
            elif name in defs and name not in seen and len(chain) < depth:
                seen.add(name)
                todo.append((defs[name], [*chain, name]))
    return sorted(set(chains))


def port_units(traces: list[dict], ported: dict[str, list[str]]) -> list[dict]:
    """By module, the unverified procedures the release runs executed in any phase (a value computed at import or
    while tracing can feed the derivation, so every phase is charged), those of them run while deriving or rendering,
    the coefficients charged and the open port PRs touching them."""
    units: dict[str, dict] = {}
    for t in traces:
        for f in t["functions"]:
            if f["class"] != "e":
                continue
            unit = units.setdefault(f["path"], {"procedures": set(), "deriving": set(), "models": set()})
            unit["procedures"].add(procedure(f["qualname"]))
            unit["models"].add(t["label"])
            if f["phase"] in ("derive", "parameterize"):
                unit["deriving"].add(procedure(f["qualname"]))
    sizes = {t["label"]: len(t["coefficients"]) for t in traces}
    out = []
    for path, unit in units.items():
        prs = {pr: sum(f"{path}:{q}" in touched for q in unit["procedures"]) for pr, touched in ported.items()}
        out.append({"module": path, "procedures": len(unit["procedures"]), "deriving": len(unit["deriving"]),
                    "coefficients": sum(sizes[m] for m in unit["models"]), "models": sorted(unit["models"]),
                    "ported": {pr: n for pr, n in prs.items() if n}})
    return sorted(out, key=lambda u: (-u["coefficients"], -u["deriving"], -u["procedures"], u["module"]))


def _reader_ran(label: str, executed: set) -> bool:
    """Whether the reader ``label`` (`claim_readers`: module.qualname, rule-set readings as <class>.rule_set.<dir>)
    executed: a rule-set reading counts as its primitive's evaluation of that direction having run."""
    parts = label.split(".")
    if "rule_set" in parts:
        parts = parts[:parts.index("rule_set")]
        return any(f"tensor_engine/{'/'.join(parts[:i])}.py" == path for i in range(1, len(parts)) for path, _ in executed)
    return any((f"tensor_engine/{'/'.join(parts[:i])}.py", ".".join(parts[i:])) in executed for i in range(1, len(parts)))


def report(traces: list[Path], credits: list[Path], ported: Path | None, out: Path) -> None:
    """Writes the tables of results/verified_coverage.md's mechanical part (JSON, for the report's author)."""
    data = [json.loads(p.read_text(encoding="utf-8")) | {"label": p.stem} for p in traces]
    summary = {}
    for t in data:
        by_class = Counter((f["phase"], f["class"]) for f in t["functions"])
        procs = {f"{cls} {when}": len({(f["path"], procedure(f["qualname"])) for f in t["functions"] if f["class"] == cls
                                       and (when == "any" or f["phase"] in ("derive", "parameterize"))})
                 for cls in ("a", "a-fallback", "b", "c", "e") for when in ("any", "deriving")}
        third = sorted({f["path"] for f in t["functions"] if f["class"] == "third-party"
                        and f["phase"] in ("derive", "parameterize") and f["path"].startswith("<site-packages>")})
        coefficients = t["coefficients"]
        summary[t["label"]] = {
            "coefficients": len(coefficients), "levels": Counter(c["level"] for c in coefficients),
            "no_e": len(coefficients) if procs["e any"] == 0 else 0,
            "procedures_by_class": procs, "frontend_e": len({(f["path"], procedure(f["qualname"]))
                                                             for f in t["functions"]
                                                             if f["class"] == "e" and f["phase"] == "trace"}),
            "third_party": third, "claims_read": Counter(t["claims_read"].values()),
            "stated_per_coefficient": sorted(Counter(len(c["stated"]) for c in coefficients)),
            "uncredited_per_coefficient": sorted(Counter(len(c["uncredited"]) for c in coefficients)),
            "decided": Counter(x["outcome"] for x in t["decided"]), "unresolved": len(t["unresolved"]),
            "kinds": len(t["kinds"]), "kinds_python": {k: v for k, v in t["kinds"].items() if "python" in v.values()},
            "core_calls": sorted({f["qualname"] for f in t["functions"] if f["path"] == "tensor_engine/core.py"
                                  and f["phase"] in ("derive", "parameterize")}),
            "forks": t["forks"], "phases": {f"{p}/{c}": n for (p, c), n in by_class.items()}}
    pr = json.loads(ported.read_text(encoding="utf-8")) if ported else {}
    read = {c: k for t in data for c, k in t["claims_read"].items()}
    found = {}
    for path in credits:
        c = json.loads(path.read_text(encoding="utf-8"))
        found[path.stem] = {
            "outside_model": {k: v | {"read_by_release": k in read} for k, v in c["outside_model"].items()},
            "premises": {k: {"bridge": v["bridge"], "read_by_release": k in read, "linked": v["linked"],
                             "kinds": Counter(premise_kind(p) for ps in v["premises"].values() for p in ps),
                             "examples": {kind: [p for ps in v["premises"].values() for p in ps
                                                 if premise_kind(p) == kind][:2] for kind in ("law", "bound")}}
                         for k, v in c["premises"].items()}}
    executed = {(f["path"], f["qualname"]) for t in data for f in t["functions"]
                if f["phase"] in ("derive", "parameterize")}
    for tag, path in zip(found, credits):
        c = json.loads(path.read_text(encoding="utf-8"))
        ran = {claim: [r for r in rs if _reader_ran(r, executed)] for claim, rs in c["readers"].items()}
        # a rule set's reading ran only if its branch did: function granularity cannot tell, so method readers only
        found[tag]["unlogged"] = {claim: {"bridge": c["bridges"].get(claim, "no record"), "readers_ran": methods}
                                  for claim, rs in ran.items()
                                  if claim not in read and (methods := [r for r in rs if ".rule_set." not in r])}
        for kind in ("outside_model", "premises"):
            for claim, v in found[tag][kind].items():
                v["readers_ran"] = ran.get(claim, [])
    decided = {}
    for t in data:
        for x in t["decided"]:
            decided.setdefault(x["name"], {"outcomes": set(), "sites": set(), "models": set()})
            decided[x["name"]]["outcomes"].add(x["outcome"])
            decided[x["name"]]["sites"].update(x["sites"])
            decided[x["name"]]["models"].add(t["label"])
    for name, info in decided.items():
        info["law"] = {site: chains for site in info["sites"] if (chains := law_reach(ROOT, site))}
    result = {"summary": summary, "ports": port_units(data, pr), "credit": found,
              "decided": {k: {kk: sorted(vv) if isinstance(vv, set) else vv for kk, vv in v.items()}
                          for k, v in decided.items()}}
    out.write_text(json.dumps(result, indent=1, default=sorted), encoding="utf-8")
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("model")
    t.add_argument("--optimizer", default="adam")
    t.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("break")
    b.add_argument("model")
    b.add_argument("target", help="path:qualname of the function to break")
    b.add_argument("--returns", default="None")
    b.add_argument("--optimizer", default="adam")
    b.add_argument("--baseline", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("--traces", type=Path, nargs="+", required=True)
    r.add_argument("--credits", type=Path, nargs="*", default=[])
    r.add_argument("--ported", type=Path)
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("credit")
    c.add_argument("--root", type=Path, default=ROOT)
    c.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "trace":
        trace_model(args.model, args.optimizer, args.out)
    elif args.cmd == "break":
        break_model(args.model, args.optimizer, args.target, args.returns, args.baseline)
    elif args.cmd == "report":
        report(args.traces, args.credits, args.ported, args.out)
    elif args.cmd == "credit":
        found = over_credit(args.root.resolve())
        args.out.write_text(json.dumps(found, indent=1), encoding="utf-8")
        print(f"wrote {args.out}: {len(found['credited'])} credited, {len(found['outside_model'])} read outside the "
              f"rule model, {len(found['premises'])} with premises")


if __name__ == "__main__":
    main()
