"""Stage shares from py-spy raw (collapsed) stacks: python analyze.py file.raw"""
import re
import sys
from collections import Counter

FRAME = re.compile(r"^(?P<fn>.*?) \((?P<file>[^:()]*)(?::(?P<line>\d+))?\)$")

# stage -> predicate on (fn, file); inclusive: a sample counts once if any frame matches
STAGES = [
    ("trace (frontend)", lambda f, p: f == "trace" and p.endswith("frontend.py")),
    ("derive_for", lambda f, p: f == "derive_for" and p.endswith("solve.py")),
    ("parameterize", lambda f, p: f == "parameterize"),
    ("  exchange.certify", lambda f, p: f == "certify" and p.endswith("exchange.py")),
    ("  _derived_propagation (shares fixed point)", lambda f, p: f == "_derived_propagation"),
    ("  _solve_rows", lambda f, p: f == "_solve_rows"),
    ("    _built/_build_rows (LP rows)", lambda f, p: f in ("_build_rows",)),
    ("    _solve_axis (lex LP)", lambda f, p: f == "_solve_axis_unlogged"),
    ("      HiGHS run", lambda f, p: "highs" in p.lower() and f in ("run", "solve", "passModel")),
    ("      lp exact dual/verify", lambda f, p: p.endswith("lp.py") and f in ("exact_dual", "verify", "rational_point")),
    ("      desiderata.enforce", lambda f, p: f == "enforce" and p.endswith("desiderata.py")),
    ("    _certify_branches", lambda f, p: f == "_certify_branches"),
    ("    _order_choices", lambda f, p: f == "_order_choices"),
    ("    _couplings", lambda f, p: f == "_couplings"),
    ("  _sampled_readers", lambda f, p: f == "_sampled_readers"),
    ("  _certified_searches/_verify_*", lambda f, p: f in ("_certified_searches", "_verify_sampled_rules",
                                                           "_verify_gradients")),
    ("  onset (orders/onset)", lambda f, p: p.endswith("onset.py") and f in ("orders", "onset")),
    ("  evaluation (_evaluated/_resolved)", lambda f, p: f in ("_resolved",)),
    ("    _propagate (forward+delta sweep)", lambda f, p: f == "_propagate"),
    ("    _backward", lambda f, p: f == "_backward"),
    ("    _least_fixed_point", lambda f, p: f == "_least_fixed_point"),
    ("rule evaluation: rulelang semantics", lambda f, p: "rulelang" in p and p.endswith("semantics.py")),
    ("rule_memo", lambda f, p: p.endswith("rule_memo.py")),
    ("claims.core exponent", lambda f, p: "claims" in p and p.endswith("core.py") and f == "exponent"),
    ("envelope normal form (exponents.normal)", lambda f, p: p.endswith("exponents.py") and f == "normal"),
    ("envelope order (_violation)", lambda f, p: p.endswith("exponents.py") and f == "_violation"),
    ("verified core calls (core.request)", lambda f, p: p.endswith("tensor_engine/core.py") and f == "request"),
    ("structural / defn facts", lambda f, p: "/defn/" in p),
    ("provenance", lambda f, p: p.endswith("provenance.py")),
]

MODULE_GROUPS = [
    ("exponents.py (Mono/Envelope algebra)", "tensor_engine/exponents.py"),
    ("rulelang/", "tensor_engine/rulelang/"),
    ("rule_memo.py", "tensor_engine/rule_memo.py"),
    ("claims/", "tensor_engine/claims/"),
    ("solve.py", "tensor_engine/solve.py"),
    ("lp.py / desiderata.py", ("tensor_engine/lp.py", "tensor_engine/desiderata.py")),
    ("primitives/", "tensor_engine/primitives/"),
    ("defn/", "tensor_engine/defn/"),
    ("rules.py", "tensor_engine/rules.py"),
    ("core.py (ctypes)", "tensor_engine/core.py"),
    ("graph.py", "tensor_engine/graph.py"),
    ("frontend / torch", ("frontend.py", "torch/", "transformers/", "fx_")),
    ("highspy / scipy", ("highspy", "scipy")),
    ("fractions.py", "fractions.py"),
    ("functools/copy/dataclasses/typing", ("functools.py", "copy.py", "dataclasses.py", "typing.py", "contextlib.py")),
]


def parse(path):
    for line in open(path):
        stack, _, count = line.rstrip("\n").rpartition(" ")
        frames = []
        for fr in stack.split(";"):
            m = FRAME.match(fr)
            frames.append((m["fn"], m["file"]) if m else (fr, ""))
        yield frames, int(count)


def main(path):
    data = list(parse(path))
    total = sum(c for _, c in data)
    derive = sum(c for fr, c in data if any(f == "derive_for" for f, _ in fr))
    print(f"samples {total}, in derive_for {derive}")
    print("\n# inclusive shares (of all samples / of derive_for)")
    for name, pred in STAGES:
        n = sum(c for fr, c in data if any(pred(f, p) for f, p in fr))
        nd = sum(c for fr, c in data if any(pred(f, p) for f, p in fr) and any(f == "derive_for" for f, _ in fr))
        print(f"{name:48s} {100 * n / total:6.1f}%  {100 * nd / max(derive, 1):6.1f}%")
    print("\n# self time by module (innermost tensor_engine or library frame)")
    selfs = Counter()
    for fr, c in data:
        fn, p = fr[-1]
        for name, pat in MODULE_GROUPS:
            pats = pat if isinstance(pat, tuple) else (pat,)
            if any(x in p for x in pats):
                selfs[name] += c
                break
        else:
            selfs["other: " + p.split("/")[-1]] += c
    for name, c in selfs.most_common(25):
        print(f"{name:48s} {100 * c / total:6.1f}%")
    print("\n# top self functions")
    fns = Counter()
    for fr, c in data:
        fn, p = fr[-1]
        fns[f"{fn} ({p.split('site-packages/')[-1].split('Tensor-Engine/')[-1]})"] += c
    for name, c in fns.most_common(30):
        print(f"{100 * c / total:6.1f}%  {name}")


if __name__ == "__main__":
    main(sys.argv[1])


# outer stage partition of derive_for samples: the first (outermost) frame matching a stage after derive_for
OUTER = [
    ("exchange.certify (re-derivations)", lambda f, p: f == "certify" and p.endswith("exchange.py")),
    ("_couplings (perturbed rays)", lambda f, p: f == "_couplings"),
    ("_sampled_readers", lambda f, p: f == "_sampled_readers"),
    ("_certified_searches/_verify_*", lambda f, p: f in ("_certified_searches", "_verify_sampled_rules", "_verify_gradients", "_at_returned_rules")),
    ("LP rows (_built)", lambda f, p: f == "_built"),
    ("LP solve (_solve_axis, enforce, certify branches)", lambda f, p: f in ("_solve_axis", "_certify_branches", "_order_choices", "_probe", "_bound_by")),
    ("evaluation (_evaluated / evaluate_resolved)", lambda f, p: f in ("_evaluated", "evaluate_resolved", "_evaluation", "evaluate_with_shares", "_resolved")),
    ("onset / alignment readings", lambda f, p: p.endswith("onset.py")),
    ("provenance / built shares", lambda f, p: p.endswith("provenance.py")),
    ("pretraining / held / premises", lambda f, p: f in ("_pretraining", "_held_outcome", "_export_premises", "_post_solve_premises")),
]


def outer(path):
    data = list(parse(path))
    inside = [(fr[[f for f, _ in fr].index("derive_for"):], c) for fr, c in data if any(f == "derive_for" for f, _ in fr)]
    total = sum(c for _, c in inside)
    parts = Counter()
    kinds = Counter()
    for fr, c in inside:
        for f, p in fr[1:]:
            hit = next((name for name, pred in OUTER if pred(f, p)), None)
            if hit:
                parts[hit] += c
                break
        else:
            parts["other (derive_for driver)"] += c
        fn, p = fr[-1]
        for name, pat in MODULE_GROUPS:
            pats = pat if isinstance(pat, tuple) else (pat,)
            if any(x in p for x in pats):
                kinds[name] += c
                break
        else:
            kinds["other: " + p.split("/")[-1]] += c
    print(f"\n# derive_for partition by outermost stage ({total} samples)")
    for name, c in parts.most_common():
        print(f"{name:52s} {100 * c / total:6.1f}%")
    print(f"\n# derive_for self time by module")
    for name, c in kinds.most_common(22):
        print(f"{name:52s} {100 * c / total:6.1f}%")


if __name__ == "__main__":
    outer(sys.argv[1])
