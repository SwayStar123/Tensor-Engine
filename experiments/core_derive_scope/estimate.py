"""The note's estimate table from py-spy raw profiles: python estimate.py small.raw hf.raw kimi.raw

Per stage, p = the share of `derive_for` samples under the stages ported so far (a union: nested stages count once),
less samples under structural facts (`provenance.py`, `defn/`) until S4 ports them (before it, their results are
passed in per graph). S5 ports the rest but `S5_REMAINDER`. Speedup = 1 / ((1 - p) + p / r) for ported-part speedups
r. The suite model's constants are assumptions, stated beside them."""
import sys

from analyze import parse

PORTED = {
    "S1": {"normal": lambda f, p: p.endswith("exponents.py") and f in ("normal", "_violation", "mono_min", "_summands"),
           "eval": lambda f, p: f == "_resolved"},
    "S2": {"onset": lambda f, p: p.endswith("onset.py") and f in ("orders", "onset")},
    "S3": {"rows": lambda f, p: f == "_build_rows"},
    "S4": {"structural": lambda f, p: p.endswith("provenance.py") or "/defn/" in p},
}
STRUCTURAL = PORTED["S4"]["structural"]
S5_REMAINDER = 0.02         # assumed Python glue left after S5 (encoding, reporting)
RATIOS = (3, 10, 40)
# suite: owner's figures (2027-01-02): 60,864 worker-s, 41% derivation tests; 85% of those derive_for (assumed);
# derivation-test time weighted 50% kimi-like, 30% HF-like, 20% small-like (assumed)
TOTAL, DERIVATION, DERIVE_SHARE = 60864, 0.41, 0.85
WEIGHTS = {"small": 0.2, "hf": 0.3, "kimi": 0.5}
RULECHECK = 0.073           # test_rulecheck_differential*: 7,789 of 106,730 s in tests/file_times.json; deleted at S4 with semantics.py


def shares(path):
    data = [(fr, c) for fr, c in parse(path) if any(f == "derive_for" for f, _ in fr)]
    total = sum(c for _, c in data)
    out, preds = {}, []
    for stage, found in PORTED.items():
        preds += found.values()
        n = sum(c for fr, c in data if any(pr(f, p) for pr in preds for f, p in fr)
                and (stage >= "S4" or not any(STRUCTURAL(f, p) for f, p in fr)))
        out[stage] = n / total
    out["S5"] = 1 - S5_REMAINDER
    return out


def speedup(p, r):
    return 1 / ((1 - p) + p / r)


def main(paths):
    names = ("small", "hf", "kimi")
    table = {name: shares(path) for name, path in zip(names, paths)}
    derivation = TOTAL * DERIVATION
    rest = TOTAL - derivation
    print("stage  p(small/hf/kimi)  speedup at r=" + "/".join(map(str, RATIOS)) + " per input  suite worker-s")
    for stage in ("S1", "S2", "S3", "S4", "S5"):
        ps = [table[n][stage] for n in names]
        cells = [" / ".join(f"{speedup(p, r):.1f}" for r in RATIOS) for p in ps]
        suites = []
        for r in RATIOS:
            factor = sum(WEIGHTS[n] * ((1 - DERIVE_SHARE) + DERIVE_SHARE / speedup(table[n][stage], r)) for n in names)
            kept = 1 - RULECHECK / DERIVATION * (stage >= "S4")     # assumed inside the derivation tests
            suites.append(rest + derivation * kept * factor)
        print(f"{stage}  {' / '.join(f'{p:.3f}' for p in ps)}  small {cells[0]} | hf {cells[1]} | kimi {cells[2]}  "
              f"{' / '.join(f'{s / 1000:.1f}k' for s in suites)}")


if __name__ == "__main__":
    main(sys.argv[1:])
