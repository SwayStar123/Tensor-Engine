"""Failure rates per construct and the distinct failure buckets of a fuzz run (`run`), as Markdown.

    python -m experiments.archfuzz.report results/archfuzz/master
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiments.fuzz.gate import clopper_pearson

from . import run

# a record's outcome classes (`run`'s and `metamorphic`'s kinds), worst first; a refusal last: a record is one only if
# nothing of it was judged (SOAP and Shampoo are refused on nearly every module)
CLASSES = ("crash", "miss", "mismatch", "asymmetry", "timeout", "drifting", "split", "underpowered", "finite_size",
           "pass", "refusal")


def module_class(record: dict) -> str:
    kinds = {record["model"]["kind"]} | {o["kind"] for o in record["optimizers"].values()}
    return next((c for c in CLASSES if c in kinds), "pass")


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
        lines.append(f"| {tag} | {len(classes)} | " + " | ".join(_rate(counts[c], len(classes)) for c in CLASSES) + " |")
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
    return "\n\n".join([counts, "## Per construct", construct_table(records), "## Per optimizer",
                        optimizer_table(records), "## Buckets", bucket_table(records)])


if __name__ == "__main__":
    print(report(run.read(Path(sys.argv[1]))))
