"""Prototype: the frozen execution rules (`tests/golden/execution_rules.json`) with their premises interned.

    python tools/frozen_rules_pack.py [--write PATH]

The frozen table repeats each premise's statement at every rule resting on it. Packed, a premise is stated once
(``premises``), a rule's premise list once per distinct list (``assume_lists``), and a rule holds its list's index.
`unpack(pack(table)) == table`, so `behaviour_dump._load_frozen` reads the same rules. Prints the sizes.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FROZEN_RULES = REPO / "tests" / "golden" / "execution_rules.json"


def pack(table: dict) -> dict:
    premises, lists, cases = {}, {}, {}
    for case, entry in table.items():
        rules = {}
        for name, rule in entry["rules"].items():
            ids = tuple(premises.setdefault((s["name"], s["statement"]), len(premises)) for s in rule["assumes"])
            rules[name] = {**rule, "assumes": lists.setdefault(ids, len(lists))}
        cases[case] = {**entry, "rules": rules}
    return {"premises": [{"name": name, "statement": statement} for name, statement in premises],
            "assume_lists": [list(ids) for ids in lists], "cases": cases}


def unpack(packed: dict) -> dict:
    lists = [[packed["premises"][i] for i in ids] for ids in packed["assume_lists"]]
    return {case: {**entry, "rules": {name: {**rule, "assumes": lists[rule["assumes"]]}
                                      for name, rule in entry["rules"].items()}}
            for case, entry in packed["cases"].items()}


def render(packed: dict) -> str:
    """One premise, one premise list and one rule per line."""
    def block(rows):
        return ",\n".join("  " + json.dumps(row, sort_keys=True) for row in rows)

    cases = []
    for case, entry in sorted(packed["cases"].items()):
        fields = [f'   {json.dumps(f)}: {json.dumps(v, sort_keys=True)}' for f, v in sorted(entry.items())
                  if f != "rules"]
        rules = ",\n".join(f'    {json.dumps(name)}: {json.dumps(rule, sort_keys=True)}'
                           for name, rule in sorted(entry["rules"].items()))
        cases.append(f'  {json.dumps(case)}: {{\n' + ",\n".join(fields + [f'   "rules": {{\n{rules}\n   }}']) + "\n  }")
    return ('{\n "premises": [\n' + block(packed["premises"]) + '\n ],\n "assume_lists": [\n'
            + block(packed["assume_lists"]) + '\n ],\n "cases": {\n' + ",\n".join(cases) + "\n }\n}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", type=Path, help="write the packed table here")
    args = ap.parse_args()
    raw = FROZEN_RULES.read_bytes()
    table = json.loads(raw)
    packed = pack(table)
    text = render(packed)
    if unpack(json.loads(text)) != table:
        sys.exit("frozen_rules_pack: the packed table does not unpack to the frozen one")
    rules = sum(len(entry["rules"]) for entry in table.values())
    print(f"cases {len(table)}, rules {rules}, premises {len(packed['premises'])}, "
          f"distinct premise lists {len(packed['assume_lists'])}")
    for label, data in (("frozen", raw), ("packed", text.encode())):
        lines, zipped = data.count(b"\n"), len(gzip.compress(data))
        print(f"{label}: {len(data):>10,} bytes, {lines:>6,} lines, {zipped:>9,} gzipped")
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
