"""The premise lint's audits (`tests/test_premise_lint.py`) of the premises a read derives (`claims.rests.DERIVED`): each
is built by one `Stated(` call, no hand site attaches it, and a derivation states it only where a row's read logged it."""
from __future__ import annotations

import ast
from collections.abc import Iterable
import importlib
from dataclasses import replace
from pathlib import Path

import tensor_engine
from tensor_engine import rulelang, solve
from tensor_engine.assumptions import GradientScale, Stated
from tensor_engine import premise_decisions
from tensor_engine.claims.rests import DERIVED

ROOT = Path(tensor_engine.__file__).resolve().parent
# calls whose arguments declare a reading's premises, not attach them: the rule language's nodes and builders, a
# `Stated`'s structure, and a graph decider's registration (`premise_decisions.decides`: it only refutes)
CALLS = frozenset(name for name, item in vars(rulelang).items()
                  if getattr(item, "__module__", "").startswith(rulelang.__name__) and callable(item)
                  ) | {"Stated", premise_decisions.decides.__name__}
# keywords declaring what a claim rests on, not attaching it to a derivation
DECLARING = frozenset({"rests", "regime", "identity_under"})


def engine_sources() -> dict[str, str]:
    """The engine's modules' sources, by dotted name."""
    return {".".join(("tensor_engine", *path.relative_to(ROOT).with_suffix("").parts)).removesuffix(".__init__"):
            path.read_text(encoding="utf-8") for path in sorted(ROOT.rglob("*.py"))}


def derived_names(sources: dict[str, str]) -> dict[str, dict[str, str]]:
    """By module, its names bound to a derived premise: name -> the premise's name."""
    return {module: {key: item.name for key, item in vars(importlib.import_module(module)).items()
                     if isinstance(item, Stated) and item.name in DERIVED} for module in sources}


def _attached(node, parents: dict) -> bool:
    """Whether a load of a derived premise at ``node`` attaches it: it is no claim's declaration (`DECLARING`), no
    rule-language node's argument or other `Stated`'s structure and no `.name` read."""
    parent = parents.get(node)
    if isinstance(parent, ast.Attribute) and parent.attr == "name":
        return False
    while parent is not None:
        if isinstance(parent, ast.keyword) and parent.arg in DECLARING:
            return False
        if isinstance(parent, ast.Call) and getattr(parent.func, "id", getattr(parent.func, "attr", None)) in CALLS:
            return False
        parent = parents.get(parent)
    return True


def _imported(scope, attrs: dict[str, str]) -> dict[str, str]:
    """The derived premises ``scope`` imports under a local name (``from m import X as Y``): Y -> the premise's name."""
    return {item.asname or item.name: attrs[item.name] for node in ast.walk(scope) if isinstance(node, ast.ImportFrom)
            for item in node.names if item.name in attrs}


def check_hand_sites(sources: dict[str, str], names: dict[str, dict[str, str]]) -> list[str]:
    """Each site attaching a derived premise by hand (`_attached`), as "module:def: premise": a module-level name, an
    attribute of any module, or a name a function imports locally."""
    attrs = {key: premise for bound in names.values() for key, premise in bound.items()}
    found = []
    for module, text in sources.items():
        tree = ast.parse(text)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        local = {fn: _imported(fn, attrs) for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef)}
        for node in ast.walk(tree):
            scope, at = [], node
            while at in parents:
                at = parents[at]
                if isinstance(at, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    scope.append(at)
            if isinstance(node, ast.Name):
                bound = {**names.get(module, {}), **{k: v for fn in reversed(scope) if fn in local
                                                     for k, v in local[fn].items()}}
                premise = bound.get(node.id)
            elif isinstance(node, ast.Attribute):
                premise = attrs.get(node.attr)
            else:
                continue
            if premise is not None and isinstance(getattr(node, "ctx", None), ast.Load) and _attached(node, parents):
                found.append(f"{module.removeprefix('tensor_engine.')}:{'.'.join(f.name for f in reversed(scope)) or '<module>'}"
                             f": {premise}")
    return sorted(set(found))


def check_built_once(sources: dict[str, str]) -> list[str]:
    """Each derived premise not built by exactly one `Stated(` call whose name is a literal or a module constant."""
    from tools.formalization_map import _StatedCalls
    calls: dict[str, list[str]] = {}
    for module, text in sources.items():
        tree = ast.parse(text)
        constants = {t.id: node.value.value for node in tree.body if isinstance(node, ast.Assign)
                     and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
                     for t in node.targets if isinstance(t, ast.Name)}
        visitor = _StatedCalls(module, constants)
        visitor.visit(tree)
        for names, site, _, _ in visitor.calls:
            for name in names:
                calls.setdefault(name, []).append(site)
    return [f"{name}: built at {calls.get(name, [])}" for name in sorted(DERIVED) if len(calls.get(name, [])) != 1]


def check_dispositions(names: Iterable[str], dispositions: dict[str, str]) -> list[str]:
    """Each stated premise without an audited disposition (`tools.formalization_map.ASSUMPTION_DISPOSITIONS`), and each
    disposition naming no stated premise."""
    return ([f"{name!r}: add its disposition to ASSUMPTION_DISPOSITIONS in tools/formalization_map.py"
             for name in sorted(set(names) - set(dispositions))]
            + [f"{name!r}: its disposition names no Stated; delete it" for name in sorted(set(dispositions) - set(names))])


def logged(d) -> dict[str, set[str]]:
    """By op output, the names of the premises its rows' rules logged in derivation ``d``, at either gradient scale
    (`solve._op_rows_logging`, under its zero set)."""
    from tensor_engine.provenance import scoped, zero_set
    outs = {id(op): op.output.name for op in d.graph.ops}
    found: dict[str, set[str]] = {}
    with scoped(zero_set(d)):
        for scale in GradientScale:
            for (key, _), names in solve._op_rows_logging(d, replace(d.assumptions, gradient_scale=scale)).items():
                found.setdefault(outs[key], set()).update(names)
    return found


def check_unlogged(d) -> list[str]:
    """The derived premises ``d`` states though no row's read logged them: for the derivation or a parameter (`stated`,
    `param_stated`) unless some row did, at an op (`op_stated`, as "<name> @ <op>") unless that op's rows did."""
    at = logged(d)
    anywhere = set().union(*at.values())
    whole = [*d.stated, *(s for found in d.param_stated.values() for s in found)]
    return sorted({s.name for s in whole if s.name in DERIVED and s.name not in anywhere}
                  | {f"{s.name} @ {out}" for out, found in d.op_stated.items() for s in found
                     if s.name in DERIVED and s.name not in at.get(out, set())})
