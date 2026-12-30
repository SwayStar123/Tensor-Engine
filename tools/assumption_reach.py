"""Reach of every stated assumption over the derivation grid and the community corpus: the models and rules resting
on it, its ladder rung and its status, and the obligations the engine decided itself (`Derivation.decided`). The
headline is the count still unchecked: every status but checked or irreducible, plus each failed decision (a derived
or bounded one is counted beside it and never lowers it); computed, never hand-kept. A check counts only where it ran
on the model and confirmed (`run_check`): grid and rank models on the shipped model, corpus models on their module.
A coefficient whose capture obligation is undetermined does not rest on that obligation's premises (`Capture.stated`,
as `derivation_rests_on` exports); it is reported undetermined instead. An assumption dropped beside a parent that
provably implies it (`Derivation.deduplicated`) is reported deduplicated, apart from the statuses.

    python tools/assumption_reach.py [--golden-only] [--jobs N] [--json PATH] [--compare BEFORE.json]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))  # this checkout, not the editable install

from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, validate  # noqa: E402
from tensor_engine.assumptions import Decision, Rung, Stated  # noqa: E402
from tests.derivation_grid import RULE_SETTINGS, derivation_cases, rank_cases  # noqa: E402
from tools.formalization_map import PREFIX_MARK, decided_only, stated_sites  # noqa: E402

RUNGS = tuple(Rung)
STATUSES = ("stated", "referenced", "unmeasured", "partial", "refuted", "checked", "irreducible")     # `describe`
DISCHARGED = ("checked", "irreducible")     # the statuses not counted unchecked
RECORDS = tuple(f"{d.value} records" for d in Decision)    # `Decided` records by outcome: records, not assumptions
COLUMNS = ("assumptions", *STATUSES, *RECORDS, "unchecked")     # `counts`, per model and in total


@cache
def _grid_cases() -> dict:
    return {label: (make, optimizer, assumptions, build) for label, make, optimizer, assumptions, build
            in derivation_cases()}


@cache
def _rank_cases() -> dict:
    return {label: (make, optimizer) for label, make, optimizer in rank_cases()}


@cache
def inventory() -> tuple[str, ...]:
    """The stated families: every stated name but the decided-only ones, which only `Decided` records name."""
    return tuple(n for n in stated_sites()[0] if n not in decided_only())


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
        same = (replace(first, statement="", at=(), reasons=()) == replace(item, statement="", at=(), reasons=()))
        if not same:      # its sites, their reasons and the values its text quotes per site differ by use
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


_RAN = object()     # `CheckRun`'s builder's token (`run_check`)


@dataclass(frozen=True)
class CheckRun:
    """A check's run on one model (`run_check`): the `validate` function, the model and its `validate.CheckReading`."""
    check: str
    model: str
    verdict: validate.CheckReading
    token: object = field(default=None, init=False, compare=False, repr=False)    # `run_check`'s; `replace` drops it

    @property
    def status(self) -> str:
        """checked where it read an observation and confirmed; else refuted, partial or unmeasured."""
        v = self.verdict
        return ("unmeasured" if v.observations < 1 else "checked" if v.confirmed else "refuted" if v.refuted
                else "partial" if v.partial and not v.unmeasured else "unmeasured")


def run_check(check: str, model: str, executed) -> CheckRun:
    """Run the `validate` function ``check`` on ``executed`` (``model``'s executable form); it returns a
    `validate.CheckReading`."""
    verdict = getattr(validate, check)(executed)
    if not isinstance(verdict, validate.CheckReading):
        raise ValueError(f"{check}: returned {verdict!r}, not a `validate.CheckReading`")
    run = CheckRun(check, model, verdict)
    object.__setattr__(run, "token", _RAN)
    return run


def reading_of(item: Stated, reading: validate.CheckReading) -> validate.CheckReading:
    """``item``'s part of its check's reading: a per-op premise's (`assumptions.per_op`) its op's site alone."""
    if not item.family:
        return reading
    site = item.name.removeprefix(f"{item.family} at ")
    return validate.CheckReading(*({k: v for k, v in getattr(reading, f).items() if k == site}
                                   for f in ("margins", "unmeasured", "partial", "failures")))


def describe(found: dict[str, tuple[Stated, list[str]]], model: str, runs: dict[str, CheckRun]) -> dict[str, dict]:
    """Per assumption: its rung, status, family and parameters. ``runs``: name -> its check's run on ``model``; a
    checkable assumption's status is that run's (`CheckRun.status`; unmeasured without one), with the run's refuted
    ops and where they fail, and its unmeasured and partial ops' reasons."""
    for name, run in runs.items():
        if type(run) is not CheckRun or run.token is not _RAN:
            raise ValueError(f"{name}: {run} was not built by `run_check`")
        if name not in found or run.check != found[name][0].check or not run.check or run.model != model:
            raise ValueError(f"{name}: {run} is not a run of its check on {model}")

    out = {}
    for name, (item, params) in found.items():
        entry = out[name] = {"rung": item.rung.value, "status": item.rung.value, "family": family(name),
                             "params": params}
        if item.rung is Rung.CHECKABLE:
            run = runs.get(name)
            if run is not None:
                run = replace(run, verdict=reading_of(item, run.verdict))
            entry["status"] = "unmeasured" if run is None else run.status
            if run is not None:
                v = run.verdict
                entry.update(refuted=list(v.refuted), unmeasured=dict(v.unmeasured), partial=dict(v.partial),
                             failures=dict(v.failures))
    return out


def assess(derivation, rules_list, model: str, runs: dict[str, CheckRun]) -> dict:
    """What ``derivation`` and its rules rest on (`describe`), and the obligations it and its rules decided
    (`Rule.decided`): a derived or bounded one replaces an inventory assumption (`family` raises otherwise), a
    decided-only one none."""
    decided = tuple(dict.fromkeys((*derivation.decided, *(o for rules in rules_list for rule in rules.values()
                                                          for o in rule.decided))))
    for o in decided:
        if o.outcome in (Decision.DERIVED, Decision.BOUNDED) and o.name not in decided_only():
            family(o.name)
    return {"stated": describe(rests_on(derivation, rules_list), model, runs),
            "decided": [{"name": o.name, "outcome": o.outcome.value, "reason": o.reason,
                         **({"ray": o.ray} if o.ray is not None else {})} for o in decided],
            "deduplicated": deduplicated(derivation)}


def deduplicated(derivation) -> dict[str, dict]:
    """Child name -> its family, the sorted parameters it was dropped at and the parents implying it there."""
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
    """(derivation, optimizer, the (gauge, training scale) settings its rules are rendered at, what its checks run on),
    as the derivation golden renders it (rank cases at the defaults only): grid and rank models on the shipped model,
    corpus models on their module, traced as the corpus test traces it, their synthetic examples not the data."""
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


def runs_on(derivation, rules_list, model: str, executed) -> dict[str, CheckRun]:
    """Each checkable assumption's check run on ``executed``, ``model``'s executable form, each check once."""
    found = {name: item.check for name, (item, _) in rests_on(derivation, rules_list).items() if item.check}
    ran = {check: run_check(check, model, executed) for check in set(found.values())}
    return {name: ran[check] for name, check in found.items()}


def analyse(model: str) -> tuple[str, dict]:
    """(model, what it rests on); any failure raises."""
    derivation, optimizer, settings, executed = _derive(model)
    rules_list = [parameterize(derivation, optimizer, gauge, ts) for gauge, ts in settings]
    return model, assess(derivation, rules_list, model, runs_on(derivation, rules_list, model, executed))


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


def counts(data: dict) -> dict[str, int]:
    """A model's assumptions, each status, its decision records by outcome and the unchecked count (a failure still
    stated counts once)."""
    statuses = [a["status"] for a in data["stated"].values()]
    outcomes = [o["outcome"] for o in data["decided"]]
    unstated_failures = sum(o["outcome"] == Decision.FAILED.value and o["name"] not in data["stated"]
                            for o in data["decided"])
    return {"assumptions": len(statuses), **{s: statuses.count(s) for s in STATUSES},
            **{record: outcomes.count(d.value) for d, record in zip(Decision, RECORDS)},
            "unchecked": sum(s not in DISCHARGED for s in statuses) + unstated_failures}


def unchecked(data: dict) -> int:
    return counts(data)["unchecked"]


def headline(dump: dict[str, dict]) -> dict[str, float]:
    total = {key: sum(counts(d)[key] for d in dump.values()) for key in COLUMNS}
    return {"models": len(dump), **total, "mean per model": total["assumptions"] / len(dump) if dump else 0.0}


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
    decided: dict[tuple, int] = defaultdict(int)
    for data in dump.values():
        for o in data["decided"]:
            reason = o["reason"] + (f" on {o['ray']}" if "ray" in o else "")
            decided[o["name"], o["outcome"], reason] += 1
    dropped: dict[str, dict] = defaultdict(lambda: {"models": set(), "pairs": set(), "parents": set()})
    for model, data in dump.items():
        for e in data["deduplicated"].values():
            entry = dropped[e["family"]]
            entry["models"].add(model)
            entry["pairs"].update((model, param) for param in e["params"])
            entry["parents"].update(e["parents"])
    out += ["", "## Deduplicated", "", "dropped beside a parent that provably implies it at the same use "
            "(`Stated.deduplicates`); not a discharge.", ""]
    out += _table(["family", "models", "params", "parents"],
                  [[f, len(e["models"]), len(e["pairs"]), ", ".join(sorted(e["parents"]))]
                   for f, e in sorted(dropped.items())])
    out += ["", "## Decided obligations", "", "each obligation the engine decided, and the models deciding it so.", ""]
    out += _table(["obligation", "outcome", "reason", "models"], [[*key, n] for key, n in sorted(decided.items())])
    unconfirmed: dict[tuple, int] = defaultdict(int)
    for data in dump.values():
        for name, a in data["stated"].items():
            if a["status"] == "refuted":
                failures = a.get("failures", {})
                unconfirmed[name, "refuted", ", ".join(f"{op} ({failures[op]})" if op in failures else op
                                                       for op in a["refuted"])] += 1
            for status in ("unmeasured", "partial"):
                for op, reason in a.get(status, {}).items():
                    unconfirmed[name, status, f"{op}: {reason}"] += 1
    out += ["", "## Checks not confirmed", "",
            "each refuted op set (with where each fails, where its check says) and unmeasured or partial reason, "
            "and the models it holds on.", ""]
    out += _table(["assumption", "status", "ops / reason", "models"],
                  [[*key, n] for key, n in sorted(unconfirmed.items())])
    out += ["", "## Models", ""]
    out += _table(["model", *COLUMNS], [[m, *(counts(d)[c] for c in COLUMNS)] for m, d in sorted(dump.items())])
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
    moved = removals(before, after)
    columns = ["removed", *(f"removed, {d.value} record" for d in Decision), "removed, no record", "added"]
    out += ["", "## Instances (models in both dumps)", "", "removed: an assumption a model states before and not after, "
            "by the decision record of its name after (the worst where several); added: stated after only.", ""]
    out += _table(["family", *columns], [[label(f), *(e[c] for c in columns)] for f, e in sorted(moved.items())]
                  + [["total", *(sum(e[c] for e in moved.values()) for c in columns)]])
    out += ["", "## Models (unchecked)", ""]
    out += _table(["model", "before", "after"],
                  [[m, unchecked(before[m]) if m in before else "-", unchecked(after[m]) if m in after else "-"]
                   for m in sorted(set(before) | set(after))])
    return "\n".join(out) + "\n"


def removals(before: dict[str, dict], after: dict[str, dict]) -> dict[str, dict[str, int]]:
    """Per family, over the models in both dumps: the instances stated before and not after ("removed", and by the
    worst outcome among the decision records of the same name after, or "no record") and stated after only ("added")."""
    worst = {d.value: rank for rank, d in enumerate(Decision)}     # DERIVED < BOUNDED < UNDECIDED < FAILED
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for model in sorted(before.keys() & after.keys()):
        was, now = before[model]["stated"], after[model]["stated"]
        records: dict[str, str] = {}
        for o in after[model]["decided"]:
            if worst[o["outcome"]] >= worst.get(records.get(o["name"]), -1):
                records[o["name"]] = o["outcome"]
        for name in was.keys() - now.keys():
            entry = out[was[name]["family"]]
            entry["removed"] += 1
            entry[f"removed, {records[name]} record" if name in records else "removed, no record"] += 1
        for name in now.keys() - was.keys():
            out[now[name]["family"]]["added"] += 1
    return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--golden-only", action="store_true", help="skip the community corpus")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--json", type=Path, help="write the per-model data here")
    parser.add_argument("--compare", type=Path, help="print a before/after table against this earlier --json file")
    args = parser.parse_args(argv)
    labels = models(args.golden_only)
    # spawned: a fork after torch ran a backward in this process can deadlock in the child's autograd
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        dump = dict(pool.map(analyse, heaviest_first(labels)))
    if args.json:
        args.json.write_text(json.dumps(dump, indent=1, sort_keys=True), encoding="utf-8")
    if args.compare:
        sys.stdout.write(compare(json.loads(args.compare.read_text(encoding="utf-8")), dump))
    else:
        sys.stdout.write(report(dump, args.golden_only))


if __name__ == "__main__":
    main()
