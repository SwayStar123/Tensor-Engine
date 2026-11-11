"""Gate 1a.1's measurement design (sequences, positions, vocabulary) and its data-free certificate that the design
identifies the decay: every crossover reaching a gated row lies below the smallest measured width, and every row's
decayed law family d ⊙ K meets its null family K only at 0. The search derives the design from the crossovers."""

import argparse
from fractions import Fraction
import json
import math
from typing import NamedTuple

import numpy as np

from tensor_engine import Mono
from tensor_engine.solve import Unsettled
from tensor_engine.validate import held_reading

from . import coord
from .arms import predicted


class Design(NamedTuple):
    sequences: int
    positions: int
    vocab: int

    @property
    def uses(self):
        """The uses per step of every parameter that reads each position once (batch x positions)."""
        return self.sequences * self.positions


def grid(uses, vocab):
    """The `Design` of ``uses`` per step (a power of two) and ``vocab``, at most MAX_POSITIONS positions a sequence."""
    positions = min(MAX_POSITIONS, uses)
    return Design(uses // positions, positions, vocab)


MAX_POSITIONS = 128
START = Design(8, 128, 320)     # the search's first candidate: the grid's top
DESIGN = {"llama": Design(1, 64, 64), "deepseek": Design(1, 32, 64)}    # registered per model (`search`)
MAX_ATOMS = 1000     # a mixed row's family has up to 3^(reaches) atoms (`coord.mix_atoms`): past this, not certified


def trace_arms(args, arch, widths, layout=None):
    """{arm: (traced, held derivation, gated positions)} of ``arch``'s arms at ``layout`` (default: registered), as
    `coord.main` measures them; an arm whose evaluation does not settle (`solve.Unsettled`: DeepSeek's SP, task 102)
    maps to its reason, which the certificate reports."""
    derived = {}
    for arm in coord.ARMS:
        cfg = coord._config(argparse.Namespace(**{**vars(args), "log2_lr": coord.LOG2_LR[arm]}), arch, arm,
                            widths[0], 1, widths, layout)
        try:
            traced, derivation = predicted(cfg)
        except Unsettled as error:
            derived[arm] = str(error)[:160]
            continue
        derivation = held_reading(derivation)
        derivation.crossover_reach("width")     # the probes: a failing derivation stops here
        derived[arm] = (traced, derivation, coord.gated_positions(cfg, traced))
    return derived


def _decay():
    """The registered decay as an exact fraction: d = r^(-decay power) per RMS^power."""
    return Fraction(str(coord.DECAY))


def _derivations(derived):
    """(arm, derivation, gated positions) of the arms of ``derived`` (`trace_arms`) that settled."""
    return [(arm, *found[1:]) for arm, found in derived.items() if not isinstance(found, str)]


def _reaches(derivation, key, steps):
    return tuple(r for r in derivation.crossover_reach("width").get(key, ()) if r.crossover.applies(steps))


def _ratio(reach):
    return reach.crossover.crossover


def _separation(fit, decayed, mapping):
    """(K's section, d ⊙ K's section, the two polar bounds, why not certified or None) of a mixed row: both cones'
    numerical cross-sections in M's coordinates must be disjoint; a slope s between them gives w = (-s, 1) (negated
    where K lies above), c = M w exact, and `coord.polar_support` bounds c·f over K (≤ 0 certifies K ⊂ {c·y ≤ 0}),
    -c·f over d ⊙ K (< 0 certifies d ⊙ K \\ {0} ⊂ {c·y > 0}), each search decided."""
    k = coord.cross_section(coord.cone_generators(fit, mapping))
    d = coord.cross_section(coord.cone_generators(decayed, mapping))
    if k[0] <= d[1] and d[0] <= k[1]:
        return k, d, None, "the sections overlap"
    below = k[1] < d[0]
    s = (k[1] + d[0]) / 2 if below else (d[1] + k[0]) / 2
    w = [Fraction(-s) if below else Fraction(s), Fraction(1 if below else -1)]
    c = [sum(Fraction(m) * x for m, x in zip(row, w)) for row in mapping]
    k_bound, k_decided = coord.polar_support(c, fit, 0, 0)
    d_bound, d_decided = coord.polar_support([-x for x in c], decayed, 0, 0)
    bounds = (float(k_bound), float(d_bound))
    if not (k_decided and d_decided):
        return k, d, bounds, "a polar search did not decide"
    if k_bound > 0 or d_bound >= 0:
        return k, d, bounds, f"polar bounds {bounds[0]:.3g} (need ≤ 0) and {bounds[1]:.3g} (need < 0)"
    return k, d, bounds, None


def _mixed(power, e, drops, mix, ratios):
    """The `_separation` of a mixed row's law RMS^power = a r^(power e) + the drops' terms, from the law alone."""
    exact = [power * e, *(power * (e - drop) for drop in drops)]
    r = np.asarray(ratios, dtype=float)
    normaliser = r ** float(exact[0])
    q = coord.lack_of_fit_basis([float(x) for x in exact], r, normaliser)
    mapping = coord.lack_map(q, normaliser, True)
    fit = {"ratios": list(ratios), "mix": {**mix, "lead": str(exact[0])}}
    return _separation(fit, {**fit, "mix": {**mix, "lead": str(exact[0] - power * _decay())}}, mapping)


def _linear(power, e, drops, ratios):
    """(why not certified or None) of an unmixed row: d ⊙ span X meets span X only at 0 where the law's exponents and
    the decayed ones are disjoint and the widths at least their count (Descartes' rule of signs: m distinct real exponents
    give independent columns at m distinct positive ratios)."""
    exps = {power * e, *(power * (e - drop) for drop in drops)}
    decayed = {x - power * _decay() for x in exps}
    if exps & decayed:
        return f"the law's exponents {sorted(map(str, exps))} meet the decayed ones"
    if len(set(ratios)) < len(exps) + len(decayed):
        return f"{len(set(ratios))} widths for {len(exps) + len(decayed)} exponents of the law and its decay"
    return None


def _row(arm, derivation, key, reached, widths, cache):
    """The certificate record of one gated row ``key`` that ``reached`` crossovers reach."""
    _, _, gaps, _, mixed = coord.row_law(reached)
    ratios = tuple(width / widths[0] for width in widths)
    unit = [r for r in reached if _ratio(r) is None or _ratio(r) >= 1]
    record = {"arm": arm, "quantity": key[0], "tensor": key[1], "derived": True, "reaches": len(reached),
              "gaps": len(gaps),
              "largest": max((_ratio(r) for r in reached if _ratio(r) is not None), default=None),
              "law": "mixed" if mixed else "linear", "k": None, "decayed": None, "bounds": None, "reasons": []}
    if unit:
        worst = max(unit, key=lambda r: math.inf if _ratio(r) is None else _ratio(r))
        at = "unknown ratio" if _ratio(worst) is None else f"x{_ratio(worst):.4g} = width {_ratio(worst) * widths[0]:.0f}"
        record["reasons"].append(
            f"{len(unit)} of {len(reached)} crossovers at or above the smallest width {widths[0]}, largest "
            f"{worst.crossover.claim} at {worst.crossover.tensor} ({at})")
    if mixed and 3 ** len(reached) > MAX_ATOMS:
        record["reasons"].append(
            f"not certified: {len(reached)} reaching crossovers give up to 3^{len(reached)} atoms (limit {MAX_ATOMS}), "
            f"{len(gaps)} gap(s)")
        return record
    why, power, drops, _, mix = coord.law_terms(reached, len(widths))
    if why:
        record["reasons"].append(f"law undetermined: {why}")
        return record
    exponent = (derivation.forward if key[0] == "forward" else derivation.delta)[key[1]].at({"width": Fraction(1)})
    if mixed:
        signature = json.dumps([str(power), str(exponent), [str(d) for d in drops], mix, ratios])
        if signature not in cache:
            cache[signature] = _mixed(power, exponent, drops, mix, ratios)
        record["k"], record["decayed"], record["bounds"], failed = cache[signature]
    else:
        failed = _linear(power, exponent, drops, ratios)
    if failed:
        record["reasons"].append(f"d ⊙ K meets K: {failed}")
    return record


def certificate(derived, widths, steps):
    """One record per low-side row (a gated row an applying crossover reaches) of every arm of ``derived``
    (`trace_arms`): its crossovers, law and sections, with ``reasons`` why it does not certify (empty: it does). A row
    the derivation leaves undetermined (no Mono exponent, or resting on violated requirements) is the gate's, not the
    design's."""
    records = [{"arm": arm, "quantity": "-", "tensor": "-", "derived": False, "reasons": [f"not derived: {found}"]}
               for arm, found in derived.items() if isinstance(found, str)]
    cache = {}
    for arm, derivation, positions in _derivations(derived):
        unsound = derivation.unsound_along({"width": Fraction(1)})
        for name in positions:
            for quantity in coord.QUANTITIES:
                key = (quantity, name)
                exponent = (derivation.forward if quantity == "forward" else derivation.delta).get(name)
                reached = _reaches(derivation, key, steps)
                if reached and isinstance(exponent, Mono) and key not in unsound:
                    records.append(_row(arm, derivation, key, reached, widths, cache))
    return records


def refusal(derived, widths, steps):
    """Why the design is refused (the first failing row's first reason), or None where every low-side row certifies."""
    for record in certificate(derived, widths, steps):
        if record["reasons"]:
            return f"{record['arm']} {record['quantity']} {record['tensor']}: {record['reasons'][0]}"
    return None


def below(x):
    """The largest power of two strictly below ``x`` (None: none at least 1)."""
    power = 2 ** math.ceil(math.log2(x) - 1) if x > 1 else 0
    return power or None


def proposal(layout, derived, widths, steps):
    """(the next candidate, why none): every reaching crossover at or above the smallest width scales its own count by
    1 / ratio (uses per step: positions; the vocabulary: the head's fan-out), rounded down to the grid strictly. A
    proposal, which the next derivation verifies: nothing rests on the crossover's linearity in the count."""
    uses, vocab, stuck = layout.uses, layout.vocab, []
    for _, derivation, positions in _derivations(derived):
        for name in positions:
            for quantity in coord.QUANTITIES:
                for r in _reaches(derivation, (quantity, name), steps):
                    if _ratio(r) is None or _ratio(r) < 1:
                        continue
                    counts = {c.input: c.base for c in r.crossover.base}
                    if "positions" in counts:
                        uses = min(uses, below(layout.uses / _ratio(r)) or 0)
                    elif counts.get("fan_out") == layout.vocab:
                        vocab = min(vocab, below(layout.vocab / _ratio(r)) or 0)
                    else:
                        stuck.append(str(r.crossover))
    if stuck:
        return None, f"crossovers whose counts the design does not set: {sorted(set(stuck))}"
    if uses < 2 or vocab < 2:
        return None, f"a count below 2 (uses {uses}, vocabulary {vocab})"
    if (uses, vocab) == (layout.uses, layout.vocab):
        return None, "no crossover at or above the smallest width proposes a smaller count"
    return grid(uses, vocab), None


def search(args, arch, widths, steps, start, report=print):
    """(the first certifying `Design` along the proposals from ``start``, else None; its records; the candidates tried
    with their first failing reasons)."""
    layout, tried = start, []
    while True:
        derived = trace_arms(args, arch, widths, layout)
        records = certificate(derived, widths, steps)
        failing = [r for r in records if r["reasons"] and r["derived"]]
        tried.append((layout, failing[0]["reasons"][0] if failing else None))
        report(f"candidate {layout}: " + (f"{len(failing)} of {len(records)} rows fail" if failing else "certified"))
        if not failing:
            return layout, records, tried
        layout, stop = proposal(layout, derived, widths, steps)
        if layout is None:
            tried.append((None, stop))
            return None, records, tried


def table(records):
    """The records as aligned lines: arm, row, law, reaches (gaps, largest ratio), sections, polar bounds, verdict."""
    def section(s):
        return "-" if s is None else f"[{s[0]:.4g}, {s[1]:.4g}]"

    lines = []
    for r in records:
        if not r["derived"]:
            lines.append(f"{r['arm']:6s} " + "; ".join(r["reasons"]))
            continue
        bounds = "-" if r["bounds"] is None else f"{r['bounds'][0]:.2g} / {r['bounds'][1]:.2g}"
        largest = "?" if r["largest"] is None else f"{r['largest']:.4g}"
        lines.append(f"{r['arm']:6s} {r['quantity']:7s} {r['tensor']:24s} {r['law']:6s} {r['reaches']:3d} reaches "
                     f"{r['gaps']} gap, max ratio {largest:>7s}  K {section(r['k'])}  dK {section(r['decayed'])}  "
                     f"polar {bounds}  " + ("CERTIFIED" if not r["reasons"] else "FAIL: " + "; ".join(r["reasons"])))
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=coord.ARCHS, required=True)
    parser.add_argument("--search", action="store_true", help="search from --uses / --vocab (default START)")
    parser.add_argument("--uses", type=int, help="the candidate's uses per step (a power of two)")
    parser.add_argument("--vocab", type=int, help="the candidate's vocabulary (a power of two)")
    args = parser.parse_args()
    args.steps = coord.STEPS
    widths = list(coord.WIDTHS[args.arch])
    layout = (DESIGN[args.arch] if args.uses is None and args.vocab is None and not args.search else
              grid(args.uses or START.uses, args.vocab or START.vocab))
    if args.search:
        layout, records, tried = search(args, args.arch, widths, args.steps, layout)
        for tried_layout, reason in tried:
            print(f"tried {tried_layout}: {reason or 'certified'}")
    else:
        records = certificate(trace_arms(args, args.arch, widths, layout), widths, args.steps)
    print(f"{args.arch} design {layout}" + (f" (uses {layout.uses})" if layout else "")
          + f", widths {widths}, steps {args.steps}")
    print("\n".join(table(records)))
    rows = [r for r in records if r["derived"]]
    failing = [r for r in rows if r["reasons"]]
    skipped = [r["arm"] for r in records if not r["derived"]]
    print(f"{'CERTIFIED' if not failing else 'REFUSED'}: {len(rows) - len(failing)} of {len(rows)} rows certify"
          + (f" (arms not derived: {', '.join(skipped)}; `coord.main` refuses them)" if skipped else ""))
    return int(bool(failing))


if __name__ == "__main__":
    raise SystemExit(main())
