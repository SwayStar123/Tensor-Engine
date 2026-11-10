"""Reach of every stated assumption over the derivation grid and the community corpus: the models and rules resting
on it, its ladder rung, and its status on each model: the rung, or for one with a check (`Stated.check`) the check's
verdict on that model (checked, refuted, unmeasured or partial). The headline is the count still unchecked (status
stated, refuted, unmeasured or partial); computed, never hand-kept.
A coefficient whose capture obligation is undetermined does not rest on that obligation's premises
(`Capture.stated`, as `derivation_rests_on` exports); it is reported undetermined instead.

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
from tensor_engine.assumptions import Rung, Stated  # noqa: E402
from tests.derivation_grid import RULE_SETTINGS, derivation_cases, rank_cases  # noqa: E402
from tools.formalization_map import PREFIX_MARK, stated_sites  # noqa: E402

RUNGS = tuple(Rung)
STATUSES = (*(r.value for r in RUNGS), "refuted", "unmeasured", "partial")
UNCHECKED = (Rung.STATED.value, "refuted", "unmeasured", "partial")


@cache
def _grid_cases() -> dict:
    return {label: (make, optimizer, assumptions, build) for label, make, optimizer, assumptions, build
            in derivation_cases()}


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
    check's refuted ops, and its unmeasured and partial ops with their reasons."""
    out = {}
    for name, (item, params) in found.items():
        entry = out[name] = {"rung": item.rung.value, "status": item.rung.value, "family": family(name),
                             "params": params}
        if item.check:
            verdict = checked[name]
            entry["status"] = ("checked" if verdict.confirmed else "refuted" if verdict.refuted
                               else "unmeasured" if verdict.unmeasured or not verdict.margins else "partial")
            entry.update(refuted=list(verdict.refuted), unmeasured=verdict.unmeasured, partial=verdict.partial)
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
        make, optimizer, assumptions, (base, base_depth) = _grid_cases()[name]
        d = derive_for(make(), optimizer, assumptions)
        return d, optimizer, RULE_SETTINGS, validate.ShippedModel(d, optimizer, base, base_depth)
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


def analyse(model: str) -> tuple[str, dict]:
    """(model, what it rests on); any failure raises."""
    derivation, optimizer, settings, executed = _derive(model)
    return model, assess(derivation, [parameterize(derivation, optimizer, g, ts) for g, ts in settings], executed)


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
    total = sum(len(data) for data in dump.values())
    return {"models": len(dump), "stated": total, "unchecked": sum(unchecked(d) for d in dump.values()),
            "mean per model": total / len(dump) if dump else 0.0}


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def family_reach(dump: dict[str, dict]) -> dict[str, dict]:
    seen = {a["family"] for data in dump.values() for a in data.values()}
    reach = {name: {"rungs": set(), "models": set(), "pairs": set()} for name in (*inventory(), *sorted(seen - set(inventory())))}
    for model, data in dump.items():
        for a in data.values():
            entry = reach[a["family"]]
            entry["rungs"].add(a["rung"])
            entry["models"].add(model)
            entry["pairs"].update((model, param) for param in a["params"])
    return {name: {**e, "params": len(e["pairs"])} for name, e in reach.items()}


def label(name: str) -> str:
    return name if name in inventory() else f"{name} (removed from the inventory)"


def report(dump: dict[str, dict], golden_only: bool) -> str:
    out = ["# Assumption reach", "",
           "corpus: skipped (--golden-only)" if golden_only else "corpus: included", ""]
    out += [f"- {k}: {v:.2f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in headline(dump).items()]
    reach = family_reach(dump)
    rows = sorted(reach.items(), key=lambda kv: (-len(kv[1]["models"]), -kv[1]["params"], kv[0]))
    out += ["", "## Families", "", "params: distinct (model, parameter) pairs resting on it "
            "(derivation-level statements count 0); every inventory family is listed, unexercised ones included.", ""]
    out += _table(["family", "rung(s) seen", "models", "params"],
                  [[label(f), ", ".join(r for r in RUNGS if r in e["rungs"]) or "unexercised", len(e["models"]), e["params"]] for f, e in rows])
    out += ["", "## Checks not confirmed", "",
            "each refuted op set and unmeasured or partial reason, and the models it holds on.", ""]
    found: dict[tuple, int] = defaultdict(int)
    for data in dump.values():
        for name, a in data.items():
            if a["status"] == "refuted":
                found[name, "refuted", ", ".join(a["refuted"])] += 1
            for status in ("unmeasured", "partial"):
                for op, reason in a.get(status, {}).items():
                    found[name, status, f"{op}: {reason}"] += 1
    out += _table(["assumption", "status", "ops / reason", "models"], [[*key, n] for key, n in sorted(found.items())])
    out += ["", "## Models", ""]
    out += _table(["model", "stated", "unchecked", *STATUSES[1:]],
                  [[m, len(d), unchecked(d), *(sum(1 for a in d.values() if a["status"] == s) for s in STATUSES[1:])]
                   for m, d in sorted(dump.items())])
    return "\n".join(out) + "\n"


def with_status(dump: dict[str, dict]) -> dict[str, dict]:
    """``dump`` with every record's status: an earlier tool's (none) its rung, a checked one stated (no check ran)."""
    def status(a):
        return a["status"] if "status" in a else Rung.STATED.value if a["rung"] == Rung.CHECKED.value else a["rung"]
    return {m: {name: dict(a, status=status(a)) for name, a in data.items()} for m, data in dump.items()}


def compare(before: dict[str, dict], after: dict[str, dict]) -> str:
    before = with_status(before)
    out = ["# Before / after", ""]
    h0, h1 = headline(before), headline(after)
    out += _table(["headline", "before", "after"], [[k, f"{h0[k]:.2f}" if k.startswith("mean") else h0[k],
                                                      f"{h1[k]:.2f}" if k.startswith("mean") else h1[k]] for k in h0])
    f0, f1 = family_reach(before), family_reach(after)
    out += ["", "## Families (models resting on it)", ""]
    out += _table(["family", "before", "after"],
                  [[label(f), len(f0[f]["models"]) if f in f0 else "-", len(f1[f]["models"]) if f in f1 else "-"]
                   for f in sorted(set(f0) | set(f1))])
    out += ["", "## Models (unchecked)", ""]
    out += _table(["model", "before", "after"],
                  [[m, unchecked(before[m]) if m in before else "-", unchecked(after[m]) if m in after else "-"]
                   for m in sorted(set(before) | set(after))])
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
