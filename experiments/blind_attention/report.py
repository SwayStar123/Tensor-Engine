"""Tables of the blind check from results/blind_attention/*.json (`run_case.py`): per case and optimizer, each reading
at each width as limit (closed form where one is derived, else the reduced limit's expectation) / torch MC +- SE /
engine / engine over MC, then the width exponents (MC slope over the two largest widths against the engine's)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "results" / "blind_attention"
CASES = ("sep", "fused", "scaled", "unscaled", "qknorm", "gqa", "heads", "rope", "causal")
WIDTHS = (64, 256, 1024)
ROOTS = ("dy", "ds", "fro")     # mean squares reported as RMS / norms


def load(case, opt, width, part, suffix=""):
    path = OUT / f"{case}_{opt}_{width}{suffix}_{part}.json"
    return json.loads(path.read_text()) if path.exists() else None


def shown(key: str, value, se=None):
    """A reading (and its standard error) on the reported scale: a root for a mean square."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None, None
    if key.split()[0] in ROOTS:
        root = math.sqrt(max(value, 0.0))
        return root, (None if se is None else se / (2 * root) if root else 0.0)
    return value, se


def table(case: str, opt: str, suffix: str = "") -> list[str]:
    runs = {w: (load(case, opt, w, "mc", suffix), load(case, opt, w, "engine", suffix)) for w in WIDTHS}
    runs = {w: r for w, r in runs.items() if r[0] is not None}
    if not runs:
        return []
    keys = [k for k in next(iter(runs.values()))[0]["mc"] if k.split()[0] in ("dy", "gain", "fro", "ds")
            and not (k.startswith("ds") and k.split()[1] in ("W_o", "W_v", "W_o+W_v"))]
    lines = [f"\n### {case} / {opt}{suffix}\n", "| reading | width | limit | torch MC | engine | engine / MC | blocks |",
             "|---|---|---|---|---|---|---|"]
    for key in keys:
        for w, (mc, eng) in runs.items():
            closed = (mc.get("closed") or {}).get(key)
            source = "closed"
            if closed is None:
                source = "reduced"
                if key in mc["reduced"]:
                    closed = mc["reduced"][key][0]
                else:       # a fused weight's gain and squared step norm: the sums over its three slices
                    closed = sum(mc["reduced"][f"{key.split()[0]} W_{c}"][0] for c in "qkv")
            limit, _ = shown(key, closed)
            m, se = shown(key, *mc["mc"][key])
            e, _ = shown(key, None if eng is None else (eng.get("engine") or {}).get(key))
            blocks = [shown(key, b[key][0])[0] for b in mc["mc_blocks"]]
            ratio = "" if e is None or not m else f"{e / m:.3f} +- {se / m * e / m:.3f}"
            side = "" if e is None else "".join("=" if math.isclose(e, b, rel_tol=1e-9) else "<" if e < b else ">" for b in blocks)
            name = {"dy": "rms dy", "ds": "rms dscores", "fro": "step norm", "gain": "gain"}[key.split()[0]]
            lines.append(f"| {name} {key.split()[1]} | {w} | {limit:.4g} ({source}) | {m:.4g} +- {se:.2g} | "
                         f"{'refused' if eng and 'refused' in eng else '-' if e is None else f'{e:.4g}'} | {ratio} | {side} |")
    refusals = {eng["refused"] for _, eng in runs.values() if eng and "refused" in eng}
    lines += [f"\nengine refusal: `{r[:300]}`" for r in refusals]
    return lines


def exponents(case: str, opt: str) -> list[str]:
    a, b = (load(case, opt, w, "mc") for w in WIDTHS[-2:])
    eng = load(case, opt, WIDTHS[0], "engine")
    if a is None or b is None or eng is None:
        return []
    def slope(key, power=0.5):
        (x, sx), (y, sy) = a["mc"][key], b["mc"][key]
        if x <= 0 or y <= 0:
            return "-"
        step = math.log(WIDTHS[-1] / WIDTHS[-2])
        return f"{power * math.log(y / x) / step:+.3f} +- {power * math.hypot(sx / x, sy / y) / step:.3f}"
    ex, rules = eng["exponents"], eng["rules"]
    rows = [("scores at init", slope("scores"), ex["scores"]["init"]),
            ("y at init", slope("y"), ex["W_o"]["init"]),
            ("first-step dscores (all)", slope("ds all"), ex["scores"]["first-step change"]),
            ("first-step dy (all)", slope("dy all"), ex["W_o"]["first-step change"])]
    rows += [(f"gradient RMS {p} (engine: eps)", slope(f"grad {p}"), rules[p]["eps"]) for p in rules]
    lines = [f"\n#### exponents {case} / {opt} (MC slope {WIDTHS[-2]} -> {WIDTHS[-1]})\n",
             f"rules: " + "; ".join(f"{p}: init {r['init']}, lr {r['lr']}, eps {r['eps']}" for p, r in rules.items())
             + f"; score factor {eng['score_factor']}\n",
             "| quantity | MC slope | engine exponent |", "|---|---|---|"]
    return lines + [f"| {n} | {m} | {e} |" for n, m, e in rows]


def main() -> None:
    lines = []
    for case in CASES:
        for opt in ("sgd", "adam"):
            lines += table(case, opt) + exponents(case, opt) + table(case, opt, "_b2")
    text = "\n".join(lines)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
