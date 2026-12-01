"""The demos' verdicts (PROTOCOL.md, "Statistics") on the finished runs under ROOT, against predictions.json.

    python -m experiments.demos.analyze --root ROOT
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install
from experiments import verdicts
from experiments.demos import plan


def _gated(arm, verdict):
    """``verdict`` on a gated arm; μP's (3 seeds) descriptive."""
    return verdict if arm in plan.GATED or verdict == "undetermined" else f"descriptive ({verdict or 'no test'})"


def width_verdicts(rows):
    """Per variant and arm: the optimum's drift over WIDTHS against its prediction, `plan.width_gate` on the cell's
    compared seeds: a gated arm's at its stopping look's level share (`plan.look`), μP's (3 seeds) at the whole level and
    descriptive (`plan.GATED`)."""
    out = {}
    for variant, arm in plan.cells():
        seeds = plan.compared(rows, variant, arm)
        levels = plan.look_levels(len(seeds)) if arm in plan.GATED else verdicts.DRIFT_LEVELS
        verdict, slope, bounds, _ = plan.width_gate(rows, variant, arm, seeds, levels)
        out[variant, arm] = (plan.expected_drift(variant, arm), _gated(arm, verdict), slope, bounds)
    return out


def margin(rows, variant):
    """Δ = κ_lcb h²/8 (`verdicts.tolerance`) of ``variant``, κ_lcb from `plan.curvature_lcb`; None without a positive
    bound."""
    low = plan.curvature_lcb(rows, variant)
    return verdicts.tolerance(low) if low is not None and low > 0 else None


def headline(rows):
    """Per architecture, baseline arm and width above the proxy: the Engine zero-shot along width (its rules at its own
    Engine proxy optimum) minus the baseline seed-1 tuned on that architecture at that width (`plan.optimum`), paired
    over their common `plan.fixed_seeds` (`verdicts.paired`), which no selection read; the estimand is conditional on
    both runs finishing: its interval (one-sided 0.05 bounds) over the finished pairs, the Engine's diverged seeds
    (each fails the verdict), the seeds dropped where only the baseline diverged, the Engine's divergence bound (no
    divergence in n seeds: 1 − 0.05^(1/n), one-sided), Δ (`margin`) and the verdict: "superior" (non-inferior at 0),
    "non-inferior" (at Δ, `verdicts.non_inferior`), "not shown", or None without Δ; μP's (3 seeds) descriptive."""
    out = {}
    for variant, arm in plan.cells():
        if arm == "engine":
            continue
        seeds = sorted(set(plan.fixed_seeds("engine")) & set(plan.fixed_seeds(arm)))
        for width in plan.WIDTHS[1:]:
            try:
                lr = plan.optimum(rows, variant, "engine", plan.PROXY)
                tuned_lr = plan.optimum(rows, variant, arm, width)
                delta = margin(rows, variant)
            except (plan.Diverged, plan.BeyondGrid) as undetermined:
                out[variant, arm, width] = {"verdict": None, "why": str(undetermined)}
                continue
            engine = plan.losses(rows, variant, "engine", width)
            tuned = plan.losses(rows, variant, arm, width)
            if missing := [(key, at, seed) for key, found, at in (("engine", engine, lr), (arm, tuned, tuned_lr))
                           for seed in seeds if (at, seed) not in found]:
                raise verdicts.Pending(f"headline {variant} {arm} d{width} lacks runs {missing}", missing)
            ours, theirs = {s: engine[lr, s] for s in seeds}, {s: tuned[tuned_lr, s] for s in seeds}
            record = verdicts.paired(ours, theirs)
            verdict = ("not shown" if record["diverged"] else None if delta is None    # an Engine divergence fails it
                       else "superior" if verdicts.non_inferior(ours, theirs, 0.0)
                       else "non-inferior" if verdicts.non_inferior(ours, theirs, delta) else "not shown")
            bound = None if record["diverged"] else 1 - verdicts.LEVEL ** (1 / len(seeds))
            out[variant, arm, width] = {"interval": record["interval"], "diverged": record["diverged"],
                                        "dropped": record["dropped"], "divergence_bound": bound, "margin": delta,
                                        "verdict": verdict and _gated(arm, verdict)}
    return out


def _section(lines, build):
    """``lines`` plus ``build()``'s, or the section's pending note (`verdicts.Pending`: runs it waits for)."""
    try:
        return lines + build()
    except verdicts.Pending as wait:
        return lines + [f"pending ({wait})"]


def _width_lines(rows):
    return [f"| {variant} | {arm} | {len(plan.compared(rows, variant, arm))} | {expected} | {verdict or 'no test'} | "
            f"{slope} | {bounds} |" for (variant, arm), (expected, verdict, slope, bounds) in width_verdicts(rows).items()]


def _headline_lines(rows):
    return [f"| {variant} | {arm} | d{width} | {found.get('interval', found.get('why'))} | {found.get('diverged')} | "
            f"{found.get('dropped')} | {found.get('divergence_bound')} | {found.get('margin')} | "
            f"{found['verdict'] or 'undetermined'} |"
            for (variant, arm, width), found in headline(rows).items()]


def report(root):
    """Every section's table; a section waiting for runs prints what it waits for."""
    rows = plan.finished(root)
    lines = _section(["| variant | arm | seeds | predicted | verdict | slope | bounds |",
                      "|---|---|---|---|---|---|---|"], lambda: _width_lines(rows))
    lines = _section(lines + ["", "| architecture | baseline | width | Engine zero-shot from its proxy − baseline "
                              "seed-1 tuned, both finished | Engine diverged | dropped (baseline alone diverged) | "
                              "Engine divergence bound | Δ | verdict |", "|---|---|---|---|---|---|---|---|---|"],
                     lambda: _headline_lines(rows))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    print(report(parser.parse_args(argv).root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
