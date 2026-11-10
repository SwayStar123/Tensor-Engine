"""Reach of every stated assumption over the derivation grid and the community corpus: the models and rules resting
on it and its ladder rung. The headline is the count still unchecked (rung STATED or CHECKED: no check machinery runs at
this head, so a declared check confirms nothing until per-model verdicts land, #168); computed, never hand-kept. A coefficient whose capture
obligation is undetermined does not rest on that obligation's premises (`Capture.stated`, as `derivation_rests_on`
exports); it is reported undetermined instead. An assumption dropped beside a parent that provably implies it
(`Derivation.deduplicated`) is reported deduplicated, per family, apart from the rungs.

    python tools/assumption_reach.py [--golden-only] [--jobs N] [--json PATH] [--compare BEFORE.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize  # noqa: E402
from tensor_engine.assumptions import Rung, Stated  # noqa: E402
from tests.derivation_grid import RULE_SETTINGS, derivation_cases, rank_cases  # noqa: E402
from tools.formalization_map import PREFIX_MARK, stated_sites  # noqa: E402

RUNGS = tuple(Rung)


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
        # the text names the parameters it covers; one assumption may be proved at some uses and stated at others
        if replace(first, statement="", proved=()) != replace(item, statement="", proved=()):
            raise ValueError(f"two different stated assumptions are named {item.name!r}")
        if RUNGS.index(item.rung) < RUNGS.index(first.rung):     # the weakest rung over its uses is the model's
            found[item.name] = (item, found[item.name][1])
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


def describe(found: dict[str, tuple[Stated, list[str]]]) -> dict[str, dict]:
    return {name: {"rung": item.rung.value, "family": family(name), "params": params}
            for name, (item, params) in found.items()}


def deduplicated(derivation) -> dict[str, dict]:
    """Child name -> its family, the sorted parameters it was dropped at and the parents that implied it there."""
    found: dict[str, dict] = {}
    for param, records in derivation.deduplicated.items():
        for child, parent, _ in records:
            entry = found.setdefault(child.name, {"family": family(child.name), "params": set(), "parents": set()})
            entry["params"].add(param)
            entry["parents"].add(parent.name)
    return {name: {**e, "params": sorted(e["params"]), "parents": sorted(e["parents"])} for name, e in found.items()}


@cache
def _corpus_cases() -> dict:
    from tests.test_community_model_corpus import CASES
    return {case.name: case for case in CASES if case.expected is None}


def _derive(model: str):
    """(derivation, optimizer, the (gauge, training scale) settings its rules are rendered at), as the derivation
    golden renders it (rank cases at the defaults only)."""
    kind, name = model.split(":", 1)
    if kind == "grid":
        make, optimizer, assumptions = _grid_cases()[name]
        return derive_for(make(), optimizer, assumptions), optimizer, RULE_SETTINGS
    if kind == "rank":
        make, optimizer = _rank_cases()[name]
        return derive_for(make(), optimizer), optimizer, ((MultiplierFree(), None),)
    if kind == "corpus":
        from tests.test_community_model_corpus import require_pinned, traced_case
        require_pinned(_corpus_cases()[name].package)
        return derive_for(traced_case(name).graph, ADAM), ADAM, RULE_SETTINGS
    raise ValueError(f"unknown model kind {kind!r} in {model!r}")


def analyse(model: str) -> tuple[str, dict]:
    """(model, {"stated": what it rests on, "deduplicated": what was dropped beside a parent}); any failure raises."""
    derivation, optimizer, settings = _derive(model)
    rules_list = [parameterize(derivation, optimizer, gauge, ts) for gauge, ts in settings]
    return model, {"stated": describe(rests_on(derivation, rules_list)), "deduplicated": deduplicated(derivation)}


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
    return sum(1 for a in data.values() if a["rung"] in (Rung.STATED, Rung.CHECKED))


def headline(dump: dict[str, dict]) -> dict[str, float]:
    total = sum(len(data["stated"]) for data in dump.values())
    return {"models": len(dump), "stated": total, "unchecked": sum(unchecked(d["stated"]) for d in dump.values()),
            "mean per model": total / len(dump) if dump else 0.0,
            "deduplicated instances": sum(len(a["params"]) for d in dump.values() for a in d["deduplicated"].values())}


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def family_reach(dump: dict[str, dict]) -> dict[str, dict]:
    seen = {a["family"] for data in dump.values() for a in data["stated"].values()}
    reach = {name: {"rungs": set(), "models": set(), "pairs": set()} for name in (*inventory(), *sorted(seen - set(inventory())))}
    for model, data in dump.items():
        for a in data["stated"].values():
            entry = reach[a["family"]]
            entry["rungs"].add(a["rung"])
            entry["models"].add(model)
            entry["pairs"].update((model, param) for param in a["params"])
    return {name: {**e, "params": len(e["pairs"])} for name, e in reach.items()}


def deduplicated_reach(dump: dict[str, dict]) -> dict[str, dict]:
    """Family -> the models, (model, parameter) instances and parents of its deduplicated children."""
    reach: dict[str, dict] = {}
    for model, data in dump.items():
        for a in data["deduplicated"].values():
            entry = reach.setdefault(a["family"], {"models": set(), "pairs": set(), "parents": set()})
            entry["models"].add(model)
            entry["pairs"].update((model, param) for param in a["params"])
            entry["parents"].update(a["parents"])
    return reach


def label(name: str) -> str:
    return name if name in inventory() else f"{name} (removed from the inventory)"


def report(dump: dict[str, dict], golden_only: bool) -> str:
    out = ["# Assumption reach", "",
           "corpus: skipped (--golden-only)" if golden_only else "corpus: included", ""]
    out += [f"- {k}: {v:.2f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in headline(dump).items()]
    reach, dropped = family_reach(dump), deduplicated_reach(dump)
    rows = sorted(reach.items(), key=lambda kv: (-len(kv[1]["models"]), -kv[1]["params"], kv[0]))
    out += ["", "## Families", "", "params: distinct (model, parameter) pairs resting on it "
            "(derivation-level statements count 0); every inventory family is listed, unexercised ones included; "
            "deduplicated: dropped at some use (below).", ""]
    seen = {f: [*(r for r in RUNGS if r in e["rungs"]), *(["deduplicated"] if f in dropped else [])] for f, e in rows}
    out += _table(["family", "rung(s) seen", "models", "params"],
                  [[label(f), ", ".join(seen[f]) or "unexercised", len(e["models"]), e["params"]] for f, e in rows])
    out += ["", "## Deduplicated", "", "dropped beside a parent that provably implies it at the same use "
            "(`Stated.deduplicates`); not a discharge.", ""]
    out += _table(["family", "models", "params", "parents"],
                  [[f, len(e["models"]), len(e["pairs"]), ", ".join(sorted(e["parents"]))]
                   for f, e in sorted(dropped.items())])
    out += ["", "## Models", ""]
    out += _table(["model", "stated", "unchecked", *(r.value for r in RUNGS[1:]), "deduplicated"],
                  [[m, len(d["stated"]), unchecked(d["stated"]),
                    *(sum(1 for a in d["stated"].values() if a["rung"] == r) for r in RUNGS[1:]), len(d["deduplicated"])]
                   for m, d in sorted(dump.items())])
    return "\n".join(out) + "\n"


def compare(before: dict[str, dict], after: dict[str, dict]) -> str:
    out = ["# Before / after", ""]
    h0, h1 = headline(before), headline(after)
    out += _table(["headline", "before", "after"], [[k, f"{h0[k]:.2f}" if k.startswith("mean") else h0[k],
                                                      f"{h1[k]:.2f}" if k.startswith("mean") else h1[k]] for k in h0])
    f0, f1 = family_reach(before), family_reach(after)
    out += ["", "## Families (models resting on it)", ""]
    out += _table(["family", "before", "after"],
                  [[label(f), len(f0[f]["models"]) if f in f0 else "-", len(f1[f]["models"]) if f in f1 else "-"]
                   for f in sorted(set(f0) | set(f1))])
    d0, d1 = deduplicated_reach(before), deduplicated_reach(after)
    out += ["", "## Deduplicated (models, params)", ""]
    out += _table(["family", "before", "after"],
                  [[f, *(f"{len(d[f]['models'])}, {len(d[f]['pairs'])}" if f in d else "-" for d in (d0, d1))]
                   for f in sorted(set(d0) | set(d1))])
    out += ["", "## Models (unchecked)", ""]
    out += _table(["model", "before", "after"],
                  [[m, unchecked(before[m]["stated"]) if m in before else "-",
                    unchecked(after[m]["stated"]) if m in after else "-"]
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
