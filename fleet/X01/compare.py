"""Compare each family's answered tables: groups of spellings by table, per width pair; refusals listed."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def key(table):
    return json.dumps({opt: {p: v for p, v in rows.items() if p != "__stated__"} for opt, rows in table.items()},
                      sort_keys=True)


def main():
    for path in sorted((HERE / "out").glob("*.json")):
        results = json.loads(path.read_text())
        print(f"== {path.stem}")
        for label, entry in results.items():
            if entry["numeric_rel_diff"] > 1e-4:
                print(f"   NOT EQUIVALENT numerically: {label} rel diff {entry['numeric_rel_diff']:.2e}")
        pairs = [k for k in next(iter(results.values())) if k.startswith("(")]
        for pair in pairs:
            groups, refused = {}, {}
            for label, entry in results.items():
                table = entry[pair]
                if "refused" in table:
                    refused[label] = table["refused"]
                else:
                    groups.setdefault(key(table), []).append(label)
            verdict = "EQUAL" if len(groups) <= 1 else f"DIFFER ({len(groups)} tables)"
            print(f" {pair}: answered {sum(map(len, groups.values()))}, refused {len(refused)}: {verdict}")
            ordered = sorted(groups.items(), key=lambda g: -len(g[1]))
            for i, (k, labels) in enumerate(ordered):
                print(f"   table {i}: {labels}")
                if i:
                    base, this = json.loads(ordered[0][0]), json.loads(k)
                    for opt in this:
                        for param in sorted(set(base[opt]) | set(this[opt])):
                            a, b = base[opt].get(param), this[opt].get(param)
                            if a != b:
                                fields = {f: (a.get(f), b.get(f)) for f in set(a or {}) | set(b or {})
                                          if (a or {}).get(f) != (b or {}).get(f)} if a and b else (a, b)
                                print(f"      {opt} {param}: {fields}")
            if "-v" in sys.argv:
                for label, why in refused.items():
                    print(f"   refused {label}: {why[:230]}")
        stated = {label: tuple(e[pairs[0]]["adam"]["__stated__"]) for label, e in results.items()
                  if "refused" not in e[pairs[0]]}
        if len(set(stated.values())) > 1:
            common = set.intersection(*map(set, stated.values()))
            print("   stated sets differ:", {label: sorted(set(v) - common) for label, v in stated.items()})


main()
