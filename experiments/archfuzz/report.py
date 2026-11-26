"""A fuzz run's coverage by stage, per-construct outcome counts and failure buckets (`run`, `metamorphic`), as
Markdown.

    python -m experiments.archfuzz.report results/archfuzz/master

A count of records "with a miss" is the modules with at least one referee miss under this coverage: not a defect
rate of the engine (several share a cause, some causes are the measurement's, and an unjudged run hides its own).
"""
from __future__ import annotations

import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments.fuzz.gate import clopper_pearson

from . import run

# a record's outcome classes (`run`'s and `metamorphic`'s kinds), worst first; the unjudged ones last: a record is
# one of those only if nothing of it was judged
CLASSES = ("crash", "miss", "mismatch", "asymmetry", "zero_row", "timeout", "drifting", "noncommuting", "split",
           "underpowered", "finite_size", "finding", "pass", "uncalibrated", "refusal", "skipped")
# the verdicts: the referee's, and a rewrite comparison's
JUDGED = ("pass", "miss", "drifting", "finite_size", "underpowered", "finding", "mismatch", "split", "noncommuting")
STAGES = ("derive", "rules", "measure", "gate")
# why a run was not judged: (label, the signature prefix it is recognised by), the first match
CAUSES = (("frontend graph check fails", "refusal:trace:FrontendError:graph check"),
          ("frontend refusal", "refusal:trace:"), ("frontend crash", "crash:trace:"),
          ("solver certificate fails", "refusal:derive:CertificateValidationError"),
          ("derivation refusal", "refusal:derive:"), ("rules refusal", "refusal:rules:"),
          ("use counts unsupported", "refusal:measure:UnsupportedMeasurementError:<n>: use-count"),
          ("measurement refusal", "refusal:measure:"), ("exactly zero row", "zero_row:"), ("timeout", "timeout:"),
          ("crash", "crash:"), ("other", ""))


def module_class(record: dict) -> str:
    kinds = {record["model"]["kind"]} | {o["kind"] for o in record["optimizers"].values()}
    return next((c for c in CLASSES if c in kinds), "pass")


def coverage(records: list[dict]) -> str:
    """Per optimizer, the denominators: modules attempted, traced, then the runs reaching each later stage (derived,
    rules rendered, measured: supported by the measurement), judged by the referee, skipped after a cut, and left
    uncalibrated."""
    traced = [r for r in records if r["model"]["kind"] == "ok"]
    lines = ["| optimizer | attempted | traced | derived | rules | measured | judged | skipped | uncalibrated |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in sorted({name for r in traced for name in r["optimizers"]}):
        outcomes = [r["optimizers"][name] for r in traced if name in r["optimizers"]]
        ran = [o for o in outcomes if o["kind"] != "skipped"]
        reached = [sum(STAGES.index(o.get("stage", "gate")) > i for o in ran) for i in range(len(STAGES) - 1)]
        counts = Counter(o["kind"] for o in outcomes)
        judged = sum(counts[k] for k in JUDGED)
        lines.append(f"| {name} | {len(records)} | {len(outcomes)} | " + " | ".join(map(str, reached))
                     + f" | {judged} | {counts['skipped']} | {counts['uncalibrated']} |")
    return "\n".join(lines)


def causes(records: list[dict]) -> str:
    """Why modules (the model's own outcome) and runs (an optimizer's) were not judged, by `CAUSES`."""
    counts = {"modules": Counter(), "runs": Counter()}
    for record in records:
        for unit, outcomes in (("modules", [record["model"]]), ("runs", record["optimizers"].values())):
            for outcome in outcomes:
                if "signature" in outcome and outcome["kind"] not in ("miss", "drifting", "finding", "mismatch",
                                                                      "asymmetry", "split", "noncommuting",
                                                                      "uncalibrated"):
                    label = next(label for label, prefix in CAUSES if outcome["signature"].startswith(prefix))
                    counts[unit][label] += 1
    lines = ["| not judged because | modules | runs |", "|---|---|---|"]
    lines += [f"| {label} | {counts['modules'][label]} | {counts['runs'][label]} |" for label, _ in CAUSES
              if counts["modules"][label] + counts["runs"][label]]
    return "\n".join(lines)


def unobserved(records: list[dict]) -> str:
    """The measurement's unobservable inventory over the measured runs: the share of a run's quantities it could not
    observe (internals of a lowered module, a fused op without a reference path)."""
    shares = [o["unobservable"] / (o["unobservable"] + o["checks"] + o["ungated"])
              for r in records for o in r["optimizers"].values() if "unobservable" in o]
    if not shares:
        return "No measured run."
    return (f"{len(shares)} measured runs: a median {100 * statistics.median(shares):.0f}% of a run's quantities are "
            f"unobservable (largest {100 * max(shares):.0f}%), and none of those is judged.")


def buckets(records: list[dict]) -> dict[str, dict]:
    """{signature: its kind, the seeds of its modules and how often each optimizer met it}, most modules first."""
    found = defaultdict(lambda: {"seeds": [], "optimizers": Counter()})
    for record in records:
        outcomes = {None: record["model"]} | record["optimizers"]
        for optimizer, outcome in outcomes.items():
            if "signature" not in outcome:
                continue
            bucket = found[outcome["signature"]]
            bucket["kind"] = outcome["kind"]
            if record["seed"] not in bucket["seeds"]:
                bucket["seeds"].append(record["seed"])
            if optimizer is not None:
                bucket["optimizers"][optimizer] += 1
    return dict(sorted(found.items(), key=lambda item: -len(item[1]["seeds"])))


def _rate(k: int, n: int) -> str:
    low, high = clopper_pearson(k, n)
    return f"{k} ({100 * k / n:.0f}%, {100 * low:.0f}-{100 * high:.0f})"


def construct_table(records: list[dict]) -> str:
    """Per construct tag: its records (one per module, or per rewrite) and how many end in each class (rate,
    Clopper-Pearson 95% interval)."""
    by_tag = defaultdict(list)
    for record in records:
        for tag in ["all", *record["constructs"]]:
            by_tag[tag].append(module_class(record))
    lines = ["| construct | records | " + " | ".join(CLASSES) + " |", "|---|---|" + "---|" * len(CLASSES)]
    for tag, classes in sorted(by_tag.items(), key=lambda item: (item[0] != "all", item[0])):
        counts = Counter(classes)
        rates = " | ".join(_rate(counts[c], len(classes)) for c in CLASSES)
        lines.append(f"| {tag} | {len(classes)} | {rates} |")
    return "\n".join(lines)


def optimizer_table(records: list[dict]) -> str:
    """Per optimizer: the outcome kinds of the records it ran on."""
    lines = ["| optimizer | runs | " + " | ".join(CLASSES) + " |", "|---|---|" + "---|" * len(CLASSES)]
    for name in sorted({name for r in records for name in r["optimizers"]}):
        counts = Counter(r["optimizers"][name]["kind"] for r in records if name in r["optimizers"])
        lines.append(f"| {name} | {sum(counts.values())} | " + " | ".join(str(counts[c]) for c in CLASSES) + " |")
    return "\n".join(lines)


def bucket_table(records: list[dict]) -> str:
    lines = ["| seeds | kind | signature | optimizers | first seeds |", "|---|---|---|---|---|"]
    for signature, bucket in buckets(records).items():
        optimizers = ", ".join(f"{name} {count}" for name, count in sorted(bucket["optimizers"].items())) or "-"
        seeds = ", ".join(map(str, sorted(bucket["seeds"])[:6]))
        lines.append(f"| {len(bucket['seeds'])} | {bucket['kind']} | `{signature}` | {optimizers} | {seeds} |")
    return "\n".join(lines)


def report(records: list[dict]) -> str:
    counts = f"{len(records)} records, {len({r['seed'] for r in records})} modules."
    return "\n\n".join([counts, "## Coverage by stage", coverage(records), causes(records), unobserved(records),
                        "## Per construct", construct_table(records), "## Per optimizer", optimizer_table(records),
                        "## Buckets", bucket_table(records)])


if __name__ == "__main__":
    print(report(run.read(Path(sys.argv[1]))))
