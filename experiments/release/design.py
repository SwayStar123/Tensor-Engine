"""Gate 1a.1's measurement design (sequences, positions, vocabulary) and its data-free certificate: every crossover
reaching a gated row lies below the smallest measured width, and on every low-side row the decay test's alternative is
separable from its null family in the coordinates the test reads (`_mixed`, `_linear`) and both decay bounds have
power on the whole family (`_bounded`). The certificate is about the population means only: it says the decay tests can
gain power with seeds, not how many they need (`seeds.plan`). The search derives the design from the crossovers."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from tensor_engine import Mono
from tensor_engine.assumptions import DataLaw

from . import coord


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
# registered per model (`search` on the hard count's crossovers; with each sign read's step-one law none certifies:
# its registered sampler draws i.i.d. ids, block 0 reads blocks.stream, not the embedding alone, an id law past
# RMSNorm and a declared Gram concentration are only limits; todo 27)
DESIGN = {"llama": Design(1, 32, 64), "deepseek": Design(1, 32, 64)}


def trace_arms(args, arch, widths, layout=None, data=None):
    """{arm: (traced, held derivation, gated positions)} of ``arch``'s arms at ``layout`` (default: registered) as
    `coord.reading` reads them, under the user's ``data`` (`DataLaw`, e.g. a declared Gram concentration; None:
    nothing declared); an arm whose evaluation is refused (`coord.REFUSALS`) holds the refusal."""
    derived = {}
    for arm in coord.ARMS:
        cfg = coord._config(argparse.Namespace(**{**vars(args), "log2_lr": coord.LOG2_LR[arm]}), arch, arm,
                            widths[0], 1, widths, layout)
        traced, derivation = coord.reading(cfg, data)
        derived[arm] = (traced, derivation, coord.gated_positions(cfg, traced))
    return derived


def declaring(parser):
    """Add ``--concentrated``: the reads whose Gram concentration the user declares (`DataLaw.concentrated`)."""
    parser.add_argument("--concentrated", nargs="+", default=(), metavar="READ",
                        help="declare these reads' Gram concentration (`GRAM_CONCENTRATION`); default none")


def declared(args):
    """The `DataLaw` ``args`` declare (`declaring`), None where nothing is."""
    return DataLaw(concentrated=tuple(args.concentrated)) if args.concentrated else None


def _derivations(derived):
    """(arm, derivation, gated positions) of the arms of ``derived`` (`trace_arms`) whose evaluation is not refused."""
    return [(arm, *found[1:]) for arm, found in derived.items() if not isinstance(found[1], coord.REFUSALS)]


def _reaches(derivation, key, steps):
    """The crossovers reaching row ``key`` that apply at ``steps``, and a change's step-one ones (it includes step
    one): these gate the row, the law fits the former."""
    change = key[0] == "delta"
    return tuple(r for r in derivation.crossover_reach("width").get(key, ())
                 if r.crossover.applies(steps) or change and r.crossover.applies(1))


def _ratio(reach):
    return reach.crossover.crossover


def _unbounded(found):
    """Whether a crossover's declared step-one interval has no upper end (a premise undeclared)."""
    return found.span is not None and found.span[1] == math.inf


def _saturated(found):
    """Whether a crossover with no interval is certified past the largest float: no finite ratio to read or scale by
    (refused either way: an "above" one is never reached; a "below" one's decay bound has no finite end ratio)."""
    return found.span is None and found.crossover == math.inf


def _separation(fit, decayed, mapping):
    """(K's section, d ⊙ K's section, the two polar bounds, why not certified or None) of a mixed row in the
    coordinates Z = ``mapping``ᵀ y: both cones' numerical cross-sections must be disjoint; a slope s between them gives
    w = (-s, 1) (negated where K lies above), c = M w exact (M the float ``mapping`` read exactly), and
    `coord.polar_support` bounds c·f over K (≤ 0 certifies K ⊂ {c·y ≤ 0}), -c·f over d ⊙ K (< 0 certifies
    d ⊙ K \\ {0} ⊂ {c·y > 0}), each search decided: then Mᵀ K ∩ Mᵀ(d ⊙ K) = {0}."""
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


def _mixed(power, e, shift, drops, mix, ratios):
    """The `_separation` of a mixed row's law RMS^power = a r^(power e) + the drops' terms, from the law alone, in the
    decay test's coordinates: its decayed fit's map M' = diag(1/(v d)) [e_W, Q], d = r^(power shift), as
    `coord.low_side(e + shift, …)` builds it. The test compares M'ᵀȳ with M'ᵀ(d ⊙ K), and a truth in K has its mean in
    M'ᵀK, so power needs M'ᵀK ∩ M'ᵀ(d ⊙ K) = {0}."""
    exact = [power * (e + shift), *(power * (e + shift - drop) for drop in drops)]
    r = np.asarray(ratios, dtype=float)
    normaliser = r ** float(exact[0])
    q = coord.lack_of_fit_basis([float(x) for x in exact], r, normaliser)
    mapping = coord.lack_map(q, normaliser, True)
    fit = {"ratios": list(ratios), "mix": {**mix, "lead": str(power * e)}}
    return _separation(fit, {**fit, "mix": {**mix, "lead": str(exact[0])}}, mapping)


def _linear(power, e, shift, drops, ratios):
    """(why not certified or None) of an unmixed row: d ⊙ span X meets span X only at 0 (d = r^(power shift)) where the
    law's exponents and the decayed ones are disjoint and the widths at least their count (Descartes' rule of signs: m
    distinct real exponents give independent columns at m distinct positive ratios). A subspace pair, so the test's
    coordinates do not matter."""
    exps = {power * e, *(power * (e - drop) for drop in drops)}
    decayed = {x + power * shift for x in exps}
    if exps & decayed:
        return f"the law's exponents {sorted(map(str, exps))} meet the decayed ones"
    if len(set(ratios)) < len(exps) + len(decayed):
        return f"{len(set(ratios))} widths for {len(exps) + len(decayed)} exponents of the law and its decay"
    return None


def _bounded(direction, power, e, reached, mix, ratios, side):
    """(why not certified or None) that the row's decay bound on ``side`` (`coord.decay_contrast`) has power on its
    whole family: every law in it has E x > 0, its end ratio f_W / f_1 strictly on the unmoved side of the bound's
    constant c (`coord.contrast_constant`): K's least end ratio above c where the deviation lowers y, else its
    greatest below, each an outward bound (`coord.family_end_ratio`; the closed side's c starts from its least or
    greatest by `coord.closed_starts_least`)."""
    end = None if direction is None else coord.family_end_ratio(power, e, reached, mix, ratios,
                                                                 coord.closed_starts_least(direction, power))
    if isinstance(end, str):
        return f"the closed decay bound has no constant: {end}"
    q, c, lowers = coord.contrast_constant(direction, power, e, ratios, side, end)
    worst = coord.family_end_ratio(q, e, reached, mix, ratios, lowers)
    if isinstance(worst, str):
        return worst
    if (worst > c) if lowers else (worst < c):
        return None
    return f"some law of the family has its end ratio {float(worst):.4g} within the bound {c:.4g}"


def _row(arm, derivation, key, reached, widths, cache, steps):
    """The certificate record of one gated row ``key`` measured through ``steps`` that ``reached`` crossovers reach
    (`_reaches`): each must be met below the smallest width, while the law reads those applying at ``steps``."""
    law = tuple(r for r in reached if r.crossover.applies(steps))
    direction, _, gaps, _, mixed = coord.row_law(law)
    ratios = tuple(width / widths[0] for width in widths)
    unit = [r for r in reached if _ratio(r) is None or _ratio(r) >= 1]
    spanned = [r.crossover for r in reached if r.crossover.span is not None]     # a declared law's step-one interval
    record = {"arm": arm, "quantity": key[0], "tensor": key[1], "derived": True, "reaches": len(reached),
              "gaps": len(gaps),
              "largest": max((_ratio(r) for r in reached if _ratio(r) not in (None, math.inf)), default=None),
              "span": (min(c.span[0] for c in spanned), max(c.span[1] for c in spanned)) if spanned else None,
              "premises": list(dict.fromkeys(s.name for c in spanned for s in c.under)),
              "law": "mixed" if mixed else "linear", "k": None, "decayed": None, "bounds": None, "reasons": []}
    if any(map(_unbounded, spanned)):     # undetermined before any reading of the crossover's value
        record["reasons"].append("law undetermined: a step-one crossover's interval has no upper end (a premise "
                                 f"undeclared; it rests on {', '.join(record['premises'])})")
        return record
    if saturated := [r.crossover for r in reached if _saturated(r.crossover)]:
        record["reasons"].append(f"{len(saturated)} of {len(reached)} crossovers saturated (past the float range, "
                                 f"no ratio), first {saturated[0].claim} at {saturated[0].tensor}")
        return record
    if unit:
        worst = max(unit, key=lambda r: math.inf if _ratio(r) is None else _ratio(r))
        at = "unknown ratio" if _ratio(worst) is None else f"x{_ratio(worst):.4g} = width {_ratio(worst) * widths[0]:.0f}"
        record["reasons"].append(
            f"{len(unit)} of {len(reached)} crossovers at or above the smallest width {widths[0]}, largest "
            f"{worst.crossover.claim} at {worst.crossover.tensor} ({at})")
    why, power, drops, _, mix = coord.law_terms(law, len(widths))
    if why:
        record["reasons"].append(f"law undetermined: {why}")
        return record
    exponent = (derivation.forward if key[0] == "forward" else derivation.delta)[key[1]].at({"width": Fraction(1)})
    shift = coord.decay_shift(direction)
    if mixed:
        signature = json.dumps([str(power), str(exponent), str(shift), [str(d) for d in drops], mix, ratios])
        if signature not in cache:
            cache[signature] = _mixed(power, exponent, shift, drops, mix, ratios)
        record["k"], record["decayed"], record["bounds"], failed = cache[signature]
    else:
        failed = _linear(power, exponent, shift, drops, ratios)
    if failed:
        record["reasons"].append(f"d ⊙ K meets K: {failed}")
    for side in coord.SIDES:
        if unpowered := _bounded(direction, power, exponent, law, mix, ratios, side):
            record["reasons"].append(f"the {side} decay bound has no power on K: {unpowered}")
    return record


def certificate(derived, widths, steps):
    """One record per low-side row (a gated row an applying crossover reaches) of every arm of ``derived``
    (`trace_arms`): its crossovers, law and sections, with ``reasons`` why it does not certify (empty: it does). A row
    the derivation leaves undetermined (no Mono exponent, or resting on violated requirements) is the gate's, not the
    design's."""
    records = [{"arm": arm, "quantity": "-", "tensor": "-", "derived": False,
                "reasons": ["not derived: " + "; ".join(coord.refusal_reasons(found[1]))]}
               for arm, found in derived.items() if isinstance(found[1], coord.REFUSALS)]
    cache = {}
    for arm, derivation, positions in _derivations(derived):
        unsound = derivation.unsound_along({"width": Fraction(1)})
        for name in positions:
            for quantity in coord.QUANTITIES:
                key = (quantity, name)
                exponent = (derivation.forward if quantity == "forward" else derivation.delta).get(name)
                reached = _reaches(derivation, key, steps)
                if reached and isinstance(exponent, Mono) and key not in unsound:
                    records.append(_row(arm, derivation, key, reached, widths, cache, steps))
    return records


def refusal(derived, widths, steps, refused_arms=True):
    """Why the design is refused (the first failing row's first reason), or None where every low-side row certifies;
    an arm whose evaluation is refused refuses it unless ``refused_arms`` is False (a diagnostic, which has no
    verdict, measures the other arms beside it)."""
    for record in certificate(derived, widths, steps):
        if record["reasons"] and (refused_arms or record["derived"]):
            return f"{record['arm']} {record['quantity']} {record['tensor']}: {record['reasons'][0]}"
    return None


def below(x):
    """The largest power of two strictly below ``x`` (None: none at least 1)."""
    power = 2 ** math.ceil(math.log2(x) - 1) if x > 1 else 0
    return power or None


def proposal(layout, derived, widths, steps, failing):
    """(the next candidate, why none): every reaching crossover at or above the smallest width, and every one of a
    ``failing`` row ({(arm, quantity, tensor)}: a refusal its window does not explain, such as a decay bound without
    power on K), scales its own count by 1 / max(ratio, 1) (uses per step: positions; the vocabulary: the head's
    fan-out), rounded down to the grid strictly. A proposal, which the next derivation verifies: nothing rests on the
    crossover's linearity in the count. A crossover without an upper end (a premise undeclared) or saturated proposes
    nothing."""
    uses, vocab, stuck, unbounded, saturated = layout.uses, layout.vocab, [], [], []
    for arm, derivation, positions in _derivations(derived):
        for name in positions:
            for quantity in coord.QUANTITIES:
                for r in _reaches(derivation, (quantity, name), steps):
                    if _unbounded(r.crossover):
                        unbounded.append(str(r.crossover))
                        continue
                    if _saturated(r.crossover):
                        saturated.append(str(r.crossover))
                        continue
                    if _ratio(r) is None or (_ratio(r) < 1 and (arm, quantity, name) not in failing):
                        continue
                    scale = max(_ratio(r), 1)
                    counts = {c.input: c.base for c in r.crossover.base}
                    if "positions" in counts:
                        uses = min(uses, below(layout.uses / scale) or 0)
                    elif counts.get("fan_out") == layout.vocab:
                        vocab = min(vocab, below(layout.vocab / scale) or 0)
                    else:
                        stuck.append(str(r.crossover))
    if unbounded:
        return None, f"undetermined: crossovers without an upper end (a premise undeclared): {sorted(set(unbounded))}"
    if saturated:
        return None, f"saturated crossovers (past the float range, no ratio to scale by): {sorted(set(saturated))}"
    if stuck:
        return None, f"crossovers whose counts the design does not set: {sorted(set(stuck))}"
    if uses < 2 or vocab < 2:
        return None, f"a count below 2 (uses {uses}, vocabulary {vocab})"
    if (uses, vocab) == (layout.uses, layout.vocab):
        return None, "no crossover at or above the smallest width or of a failing row proposes a smaller count"
    return grid(uses, vocab), None


def search(args, arch, widths, steps, start, report=print, data=None):
    """(the first certifying `Design` along the proposals from ``start`` under ``data`` (`trace_arms`), else None; its
    records; the candidates tried with their first failing reasons)."""
    layout, tried = start, []
    while True:
        derived = trace_arms(args, arch, widths, layout, data)
        records = certificate(derived, widths, steps)
        failing = [r for r in records if r["reasons"]]     # an arm not derived refuses, as in `refusal`
        tried.append((layout, failing[0]["reasons"][0] if failing else None))
        report(f"candidate {layout}: " + (f"{len(failing)} of {len(records)} rows fail" if failing else "certified"))
        if not failing:
            return layout, records, tried
        layout, stop = proposal(layout, derived, widths, steps,
                                {(r["arm"], r["quantity"], r["tensor"]) for r in failing})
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
        declared = "" if r["span"] is None else f" (step one {section(r['span'])} under {', '.join(r['premises'])})"
        lines.append(f"{r['arm']:6s} {r['quantity']:7s} {r['tensor']:24s} {r['law']:6s} {r['reaches']:3d} reaches "
                     f"{r['gaps']} gap, max ratio {largest:>7s}{declared}  K {section(r['k'])}  "
                     f"dK {section(r['decayed'])}  "
                     f"polar {bounds}  " + ("CERTIFIED" if not r["reasons"] else "FAIL: " + "; ".join(r["reasons"])))
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=coord.ARCHS, required=True)
    parser.add_argument("--search", action="store_true", help="search from --uses / --vocab (default START)")
    parser.add_argument("--uses", type=int, help="the candidate's uses per step (a power of two)")
    parser.add_argument("--vocab", type=int, help="the candidate's vocabulary (a power of two)")
    declaring(parser)
    args = parser.parse_args()
    args.steps = coord.STEPS
    widths = list(coord.WIDTHS[args.arch])
    layout = (DESIGN[args.arch] if args.uses is None and args.vocab is None and not args.search else
              grid(args.uses or START.uses, args.vocab or START.vocab))
    if args.search:
        layout, records, tried = search(args, args.arch, widths, args.steps, layout, data=declared(args))
        for tried_layout, reason in tried:
            print(f"tried {tried_layout}: {reason or 'certified'}")
    else:
        records = certificate(trace_arms(args, args.arch, widths, layout, declared(args)), widths, args.steps)
    print(f"{args.arch} design {layout}" + (f" (uses {layout.uses})" if layout else "")
          + f", widths {widths}, steps {args.steps}")
    print("\n".join(table(records)))
    rows = [r for r in records if r["derived"]]
    failing = [r for r in rows if r["reasons"]]
    skipped = [r["arm"] for r in records if not r["derived"]]
    print(f"{'CERTIFIED' if not (failing or skipped) else 'REFUSED'}: {len(rows) - len(failing)} of {len(rows)} rows "
          "certify" + (f"; arms not derived: {', '.join(skipped)} (`coord.main` refuses them)" if skipped else ""))
    return int(bool(failing or skipped))


if __name__ == "__main__":
    raise SystemExit(main())
