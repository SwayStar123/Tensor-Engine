"""Markdown tables of `peff.py`'s JSON: python fleet/V02/table.py fleet/V02/deepseek_v41.json"""
import json
import math
import sys

STEPS = ("0", "8", "32")


def shown(cell: dict) -> str:
    """P_eff = 1 / mean(1/P_eff), with the mean's distance from zero in SE; 'none' below 2 SE."""
    if not cell.get("n"):
        return "-"
    mean, se = cell["mean"], cell["se"] or float("nan")
    if mean <= 2 * se:
        return f"none ({mean / se:+.1f} SE)"
    return f"{1 / mean:.1f}"


def meeting(inverse: float) -> float:
    """h = pi P_eff / 2 - 1 (`SignAction.meeting` at damping 0)."""
    return math.inf if inverse <= 0 else math.pi / (2 * inverse) - 1


def main(path: str) -> None:
    result = json.load(open(path))
    print("| module | n | uses | counted | in-batch P_eff @0 / 8 / 32 | z @0 | fresh P_eff @0 / 8 / 32 | kernel @0 "
          "| meeting / n: counted | measured @0 / 8 / 32 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    ratios, confirmed, rows = [], 0, 0
    for read, entry in result["reads"].items():
        for module, steps in entry["modules"].items():
            if "0" not in steps:
                continue
            first, n = steps["0"], steps["0"]["fan_in"]
            cells = [steps.get(s, {}) for s in STEPS]
            batch = first["in_batch"]
            z = (batch["mean"] - entry["counted_inverse"]) / batch["se"] if batch.get("n", 0) > 1 else float("nan")
            rows += 1
            if batch.get("n") and batch["mean"] > 0:
                ratios.append(batch["mean"] / entry["counted_inverse"])
                confirmed += z > 3 and ratios[-1] > 2
            meets = " / ".join(f"{meeting(c['in_batch']['mean']) / n:.2f}" if c.get("in_batch", {}).get("n") else "-"
                               for c in cells)
            print(f"| {module} | {n} | {first['uses']} | {1 / entry['counted_inverse']:.0f} | "
                  + " / ".join(shown(c.get("in_batch", {})) for c in cells) + f" | {z:+.1f} | "
                  + " / ".join(shown(c.get("fresh", {})) for c in cells) + f" | {shown(first['kernel'])} | "
                  f"{meeting(entry['counted_inverse']) / n:.2f} | {meets} |")
    print(f"\n{rows} modules; counted / measured P_eff at step 0: min {min(ratios):.2f}, median "
          f"{sorted(ratios)[len(ratios) // 2]:.2f}, max {max(ratios):.2f}; {confirmed} below counted by > 3 SE and > 2x.")
    print(f"not measured (no nn.Linear): {', '.join(result['skipped']) or 'none'}")
    print(f"final loss per seed: {', '.join(f'{x:.2f}' for x in result['final_loss'])}")


if __name__ == "__main__":
    main(sys.argv[1])
