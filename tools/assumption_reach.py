"""Reach of every stated assumption over the derivation grid and the community corpus: the models and rules resting
on it, its ladder rung, and its status on each model: the rung, or for one with a check (`Stated.check`) the check's
verdict on that model (checked, refuted or unmeasured). The headline is the count still unchecked (status stated,
refuted or unmeasured); computed, never hand-kept. `NotMaximal` issues are counted apart ("not maximal"): an
assumption reclassified into one is not a discharge. A coefficient whose capture obligation is undetermined does not
rest on that obligation's premises (`Capture.stated`, as `derivation_rests_on` exports); it is reported undetermined
instead.

    python tools/assumption_reach.py [--golden-only] [--jobs N] [--json PATH] [--compare BEFORE.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, validate  # noqa: E402
from tensor_engine.assumptions import NotMaximal, Rung, Stated  # noqa: E402
from tests.derivation_grid import RULE_SETTINGS, derivation_cases, rank_cases  # noqa: E402
from tools.formalization_map import PREFIX_MARK, stated_sites  # noqa: E402

RUNGS = tuple(Rung)
STATUSES = (*(r.value for r in RUNGS), "refuted", "unmeasured")
UNCHECKED = (Rung.STATED.value, "refuted", "unmeasured")


@cache
def _grid_cases() -> dict:
    return {label: (make, optimizer, assumptions) for label, make, optimizer, assumptions in derivation_cases()}


@cache
def _rank_cases() -> dict:
    return {label: (make, optimizer) for label, make, optimizer in rank_cases()}


@cache
def inventory() -> tuple[str, ...]:
    return tuple(stated_sites()[0])


def family(name: str) -> str:
    """The inventory name of an instance: exact, or the longest prefix family (`PREFIX_MARK`) it extends."""
    names = inventory()
    if name in names:
        return name
    prefixes = [n for n in names if n.endswith(PREFIX_MARK) and name.startswith(n.removesuffix(PREFIX_MARK))]
    if not prefixes:
        raise ValueError(f"stated assumption {name!r} matches no family of formalization_map.stated_sites()")
    return max(prefixes, key=len)


def rests_on(derivation, rules_list) -> dict[str, tuple[Stated, list[str]]]:
    """Name -> (the assumption, the sorted parameters resting on it) over the derivation and its parameterizations."""
    found: dict[str, tuple[Stated, set[str]]] = {}

    def add(item: Stated, param: str | None = None) -> None:
        first = found.setdefault(item.name, (item, set()))[0]
        if replace(first, statement="") != replace(item, statement=""):  # the text names the parameters it covers
            raise ValueError(f"two different stated assumptions are named {item.name!r}")
        if param is not None:
            found[item.name][1].add(param)

    for item in derivation.stated:
        add(item)
    for param, items in derivation.param_stated.items():
        for item in items:
            add(item, param)
    for param, capture in derivation.capture.items():
        for item in capture.stated:
            add(item, param)
    for rules in rules_list:
        for param, rule in rules.items():
            for item in rule.assumes:
                add(item, param)
    return {name: (item, sorted(params)) for name, (item, params) in found.items()}


def verdicts(found: dict[str, tuple[Stated, list[str]]], model) -> dict:
    """Name -> its check's `validate.Verdict` on ``model``, for each assumption with a check."""
    return {name: getattr(validate, item.check)(model) for name, (item, _) in found.items() if item.check}


def describe(found: dict[str, tuple[Stated, list[str]]], checked: dict) -> dict[str, dict]:
    """Per assumption: its rung, status (``checked``: the verdict of each one with a check), family and parameters; a
    check's refuted ops, and its unmeasured ops with their reasons."""
    out = {}
    for name, (item, params) in found.items():
        entry = out[name] = {"rung": item.rung.value, "status": item.rung.value, "family": family(name),
                             "params": params}
        if item.check:
            verdict = checked[name]
            entry["status"] = "checked" if verdict.confirmed else "refuted" if verdict.refuted else "unmeasured"
            entry.update(refuted=list(verdict.refuted), unmeasured=verdict.unmeasured)
    return out


@cache
def _corpus_cases() -> dict:
    from tests.test_community_model_corpus import CASES
    return {case.name: case for case in CASES if case.expected is None}


def _derive(model: str):
    """(derivation, optimizer, the (gauge, training scale) settings its rules are rendered at, what its checks run on),
    as the derivation golden renders it (rank cases at the defaults only): grid and rank models on the shipped model,
    corpus models on their module, traced as the corpus test traces it."""
    kind, name = model.split(":", 1)
    if kind == "grid":
        make, optimizer, assumptions = _grid_cases()[name]
        d = derive_for(make(), optimizer, assumptions)
        return d, optimizer, RULE_SETTINGS, validate.ShippedModel(d, optimizer)
    if kind == "rank":
        make, optimizer = _rank_cases()[name]
        d = derive_for(make(), optimizer)
        return d, optimizer, ((MultiplierFree(), None),), validate.ShippedModel(d, optimizer)
    if kind == "corpus":
        from tests.test_community_model_corpus import require_pinned, traced_case
        case = _corpus_cases()[name]
        require_pinned(case.package)
        traced = traced_case(name)
        d = derive_for(traced.graph, ADAM)
        return d, ADAM, RULE_SETTINGS, validate.UserModule(case.build, case.example, traced, d, parameterize(d, ADAM))
    raise ValueError(f"unknown model kind {kind!r} in {model!r}")


def assess(derivation, rules_list, model) -> dict[str, dict]:
    """What ``derivation`` and its rules rest on, each check run on ``model`` (`describe`)."""
    found = rests_on(derivation, rules_list)
    return describe(found, verdicts(found, model))


def not_maximal_key(issue: NotMaximal) -> str:
    """The group of a `NotMaximal` issue; the one place to extend (e.g. by the `Stated` its maximality rests on)."""
    return str(issue)[:60]


def analyse(model: str) -> tuple[str, dict]:
    """(model, {"stated": what it rests on, "not_maximal": the group of each `NotMaximal` issue}); any failure raises."""
    derivation, optimizer, settings, executed = _derive(model)
    stated = assess(derivation, [parameterize(derivation, optimizer, g, ts) for g, ts in settings], executed)
    return model, {"stated": stated, "not_maximal": [not_maximal_key(i) for i in derivation.issues
                                                     if isinstance(i, NotMaximal)]}


def models(golden_only: bool) -> list[str]:
    grid = [f"grid:{label}" for label, *_ in derivation_cases()] + [f"rank:{label}" for label, *_ in rank_cases()]
    return grid if golden_only else grid + [f"corpus:{name}" for name in _corpus_cases()]


def heaviest_first(labels: list[str]) -> list[str]:
    """Corpus models (traced, slowest) first, then the grid by graph size, so the pool's tail is the cheap models."""
    def size(label: str) -> int:
        kind, name = label.split(":", 1)
        return {"grid": lambda: len(_grid_cases()[name][0]().ops),
                "rank": lambda: len(_rank_cases()[name][0]().ops)}.get(kind, lambda: 1 << 30)()
    return sorted(labels, key=size, reverse=True)


def unchecked(data: dict) -> int:
    return sum(1 for a in data.values() if a["status"] in UNCHECKED)


def headline(dump: dict[str, dict]) -> dict[str, float]:
    total = sum(len(entry["stated"]) for entry in dump.values())
    return {"models": len(dump), "stated": total,
            "unchecked": sum(unchecked(entry["stated"]) for entry in dump.values()),
            "mean per model": total / len(dump) if dump else 0.0,
            "not maximal": sum(len(entry["not_maximal"]) for entry in dump.values())}


def _fmt(value) -> str:
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def family_reach(dump: dict[str, dict]) -> dict[str, dict]:
    reach = {name: {"rungs": set(), "models": set(), "pairs": set()} for name in inventory()}
    for model, entry in dump.items():
        for a in entry["stated"].values():
            # a family no longer in the inventory (an older dump, before a rename) keeps its own row
            row = reach.setdefault(a["family"], {"rungs": set(), "models": set(), "pairs": set()})
            row["rungs"].add(a["rung"])
            row["models"].add(model)
            row["pairs"].update((model, param) for param in a["params"])
    return {name: {**e, "params": len(e["pairs"])} for name, e in reach.items()}


def not_maximal_reach(dump: dict[str, dict]) -> dict[str, dict]:
    reach: dict[str, dict] = defaultdict(lambda: {"models": set(), "issues": 0})
    for model, entry in dump.items():
        for key in entry["not_maximal"]:
            reach[key]["models"].add(model)
            reach[key]["issues"] += 1
    return reach


def report(dump: dict[str, dict], golden_only: bool) -> str:
    out = ["# Assumption reach", "",
           "corpus: skipped (--golden-only)" if golden_only else "corpus: included", ""]
    out += [f"- {k}: {_fmt(v)}" for k, v in headline(dump).items()]
    reach = family_reach(dump)
    rows = sorted(reach.items(), key=lambda kv: (-len(kv[1]["models"]), -kv[1]["params"], kv[0]))
    out += ["", "## Families", "", "params: distinct (model, parameter) pairs resting on it "
            "(derivation-level statements count 0); every inventory family is listed, unexercised ones included.", ""]
    out += _table(["family", "rung(s) seen", "models", "params"],
                  [[f, ", ".join(r for r in RUNGS if r in e["rungs"]) or "unexercised", len(e["models"]), e["params"]]
                   for f, e in rows])
    out += ["", "## Not maximal", "", "`NotMaximal` issues by the first 60 characters of their text.", ""]
    out += _table(["issue", "models", "issues"],
                  [[k, len(e["models"]), e["issues"]] for k, e in sorted(not_maximal_reach(dump).items())])
    out += ["", "## Checks not confirmed", "", "each refuted op set and unmeasured reason, and the models it holds on.",
            ""]
    found: dict[tuple, int] = defaultdict(int)
    for entry in dump.values():
        for name, a in entry["stated"].items():
            if a["status"] == "refuted":
                found[name, "refuted", ", ".join(a["refuted"])] += 1
            for op, reason in a.get("unmeasured", {}).items():
                found[name, "unmeasured", f"{op}: {reason}"] += 1
    out += _table(["assumption", "status", "ops / reason", "models"], [[*key, n] for key, n in sorted(found.items())])
    out += ["", "## Models", ""]
    out += _table(["model", "stated", "unchecked", "not maximal", *STATUSES[1:]],
                  [[m, len(e["stated"]), unchecked(e["stated"]), len(e["not_maximal"]),
                    *(sum(1 for a in e["stated"].values() if a["status"] == s) for s in STATUSES[1:])]
                   for m, e in sorted(dump.items())])
    return "\n".join(out) + "\n"


def _delta_table(first: str, before: dict[str, dict], after: dict[str, dict], counts: tuple[str, ...]) -> list[str]:
    """Rows of ``before`` and ``after`` (key -> counts, a missing side 0): each count before -> after, then the delta of
    the first count, sorted by its size."""
    zero = {c: 0 for c in counts}
    rows = [(k, before.get(k, zero), after.get(k, zero)) for k in set(before) | set(after)]
    rows.sort(key=lambda r: (-abs(r[2][counts[0]] - r[1][counts[0]]), r[0]))
    return _table([first, *(f"{c} before -> after" for c in counts), f"delta {counts[0]}"],
                  [[k, *(f"{b[c]} -> {a[c]}" for c in counts), f"{a[counts[0]] - b[counts[0]]:+d}"]
                   for k, b, a in rows])


def _counts(reach: dict[str, dict], second: str) -> dict[str, dict]:
    return {k: {"models": len(e["models"]), second: e[second]} for k, e in reach.items()}


def compare(before: dict[str, dict], after: dict[str, dict]) -> str:
    out = ["# Before / after", ""]
    h0, h1 = headline(before), headline(after)
    out += _table(["headline", "before", "after"], [[k, _fmt(h0[k]), _fmt(h1[k])] for k in h0])
    out += ["", "## Families", ""]
    out += _delta_table("family", _counts(family_reach(before), "params"), _counts(family_reach(after), "params"),
                        ("models", "params"))
    out += ["", "## Not maximal", ""]
    out += _delta_table("issue", _counts(not_maximal_reach(before), "issues"),
                        _counts(not_maximal_reach(after), "issues"), ("models", "issues"))
    out += ["", "## Models (unchecked)", ""]
    out += _table(["model", "before", "after"],
                  [[m, unchecked(before[m]["stated"]) if m in before else "-",
                    unchecked(after[m]["stated"]) if m in after else "-"] for m in sorted(set(before) | set(after))])
    return "\n".join(out) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--golden-only", action="store_true", help="skip the community corpus")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--json", type=Path, help="write the per-model data here")
    parser.add_argument("--compare", type=Path, help="print a before/after table against this earlier --json file")
    args = parser.parse_args(argv)
    inventory()  # the AST scan runs once here, not once per forked worker
    labels = models(args.golden_only)
    with ProcessPoolExecutor(args.jobs) as pool:
        dump = dict(pool.map(analyse, heaviest_first(labels)))
    if args.json:
        args.json.write_text(json.dumps(dump, indent=1, sort_keys=True), encoding="utf-8")
    if args.compare:
        sys.stdout.write(compare(json.loads(args.compare.read_text(encoding="utf-8")), dump))
    else:
        sys.stdout.write(report(dump, args.golden_only))


if __name__ == "__main__":
    main()
