"""Aggregate driver JSON lines into the detection matrix (markdown). A plant is detected when a conformance check fails
that did not fail on the clean run, or the run refuses; unprotected otherwise."""
import json
import sys

SHORT = {"init_std": "init", "multiplier": "mult", "lr": "lr", "eps": "eps", "weight_decay": "wd"}


def main(paths):
    rows, clean = {}, {}
    for path in paths:
        for line in open(path):
            d = json.loads(line)
            if d["kind"] == "clean":
                clean[d["model"]] = d
                continue
            key = (d["model"], d["class"])
            cell = rows.setdefault(key, {})
            if d["kind"] == "skip":
                cell[d["coefficient"]] = {0: "n/a"}
                continue
            mark = ("refused" if "error" in d else
                    f"DET({len(d['new_failing'])})" if d["new_failing"] else
                    "UNPROT[" + "/".join(sorted(set(d["cell"].values()))) + "]")
            cell.setdefault(d["coefficient"], {})[d["sign"]] = mark
    print("| model | role class | " + " | ".join(f"{v} +½ | {v} −½" for v in SHORT.values()) + " |")
    print("|---|---|" + "---|" * 10)
    for (model, cls), cell in sorted(rows.items()):
        cols = []
        for c in SHORT:
            got = cell.get(c, {})
            cols += [got.get(0, got.get(1, "—")), got.get(0, got.get(-1, "—"))]
        print(f"| {model} | {cls} | " + " | ".join(cols) + " |")
    unprot = [(m, c, k, s) for (m, c), cell in sorted(rows.items()) for k, g in cell.items() for s, v in g.items()
              if v.startswith("UNPROT")]
    print(f"\nunprotected plants: {len(unprot)} of "
          f"{sum(1 for cell in rows.values() for g in cell.values() for s in g if s)}")
    for u in unprot:
        print("-", *u)


if __name__ == "__main__":
    main(sys.argv[1:])
