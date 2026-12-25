F200-S17 | DONE | 6 findings (1 W, 5 P, no C/V): float exponents read as binary rationals; unvalidated Mono/Envelope/Affine constructors; `_face` crash on an unbounded face; LP duals and envelope arithmetic clean

Static soundness read of `exponents.py`, `graph.py`, `lp.py`, `dual.py`, `desiderata.py`, `bounds.py`, `intervals.py`
(plus `uniqueness.py`'s face analysis) at master bbf02df. Repro: `python fleet/S17/repro.py` (prints got vs
expected); `fleet/S17/fuzz_envelope.py [seed]` is the differential check behind the clean list. Run with
`pip install -e '.[torch,dev]'` only: the verified core was not built, no test suite was run.

Severity: W wrong answer, P crash or unguarded precondition, C certificate hole, V verified-core hole.

## Findings

1. **W. A float exponent is taken as its binary expansion.** `exponents.py:49` (`frac`), reached from the public
   `Graph.dim(**axes)` (`graph.py:520`), `Mono.of`, `Mono.__mul__`, `Affine.__mul__`.
   `Graph().dim("h", width=0.1).size` is `n^(3602879701896397/36028797018963968)`, not `n^(1/10)`;
   `Mono.of(width=0.1) * 3 != Mono.of(width=0.3)`. Every downstream coefficient is then an exact rational of the
   wrong number, with no statement. Dyadic floats (0.5) are unaffected.
   Fix: `frac` accepts `int`, `Fraction`, `str` only. Refusal: `TypeError` on a float ("write `Fraction(1, 10)` or
   `"1/10"`").
2. **P. `Mono`'s constructor is unchecked; its arithmetic assumes sorted, distinct, nonzero `Fraction` powers.**
   `exponents.py:318-321`. `Mono((("a", 0),)).max(ONE)` returns the empty envelope `max()`; that monomial is `le`
   `ONE` both ways yet `!= ONE`; an unsorted list adds to `a b^2 a`; a float power raises `AttributeError` in `le`.
   The engine's own raw constructions (`solve.py:6366`, `7128`, `attainment.py:819`) keep the invariant, so no
   shipped path was found. Fix and refusal: `__post_init__` rejects a list that is not in normal form.
3. **P. Empty and unreduced envelopes.** `exponents.py:780` `normal([])` returns `Envelope(())`, whose `at` raises a
   bare `ValueError` (`mono_max([])` returns `None`). A hand-built `Envelope(((a,),))` is `le` `a` both ways but
   `!= a`, with a different hash (`Envelope.__eq__` requires both sides to be envelopes). Fix: `normal` refuses no
   groups and an empty group; `Envelope.__post_init__` refuses them and a single one-monomial group.
4. **P. `Affine` addition is order-dependent on a repeated variable.** `exponents.py:1087` (`coeffs = dict(a)` keeps
   the left operand's last coefficient, the loop sums the right's) and `:1045` (`__neg__` keeps the last). For
   `r = sigma + sigma` hand-built: `x + r = mu + 2*sigma`, `r + x = mu + sigma`, `-r = -sigma`. `solve._row_entries`
   would drop the repeat the same way. Engine-built `Affine`s go through `_make` and have none. Fix and refusal:
   `Affine.__post_init__` rejects repeated, unsorted or zero coefficients, and the hand-built branch of `_combined`
   is deleted.
5. **P. `uniqueness._face` crashes where a reported quantity is unbounded over the optimal face.**
   `uniqueness.py:554-555`: `bounding_dual` returns `None` for an unbounded form (`lp.py:791`) and `dual_value`
   calls `None.items()`. `Inexact` from `exact_dual` is also uncaught there. Not unsound (no "unique" verdict is
   produced), but the report dies with `AttributeError`. I did not establish whether a shipped derivation has a
   reported variable outside the objective order; the repro drives `_face` with a two-variable certificate. Fix:
   report the end as unbounded (face not unique). Refusal: a `CertificateValidationError` naming the quantity.
6. **P. `lp.verify` reads a negative multiplier index as a row from the end.** `lp.py:225` (`rows[r]`): a stage dual
   `{-2: 1}` verifies. The row it aliases is a real row, so the bound is still valid; the hole is only that Python
   accepts a certificate whose index Lean's checker cannot hold. Fix and refusal: reject keys outside
   `range(len(rows))` in `verify` (stage duals and Farkas witnesses).

## Checked and clean

- **Envelope arithmetic.** `max`, `min`, `+`, `-`, negation, scaling (zero and negative factors included), `le`,
  `witness`, `==` and hash agreed with pointwise evaluation on 124 rays for 8,000 random scale pairs (two seeds,
  three axes, boundary rays included): 0 mismatches. `Mono * 0` and `Envelope * 0` give `ONE`.
- **Stage duals.** `lp.verify` requires nonnegative multipliers, zero residual off the fixed coordinates and
  dual value equal to the primal, which together imply complementary slackness. Suboptimal points, loose duals and
  negative multipliers were rejected. `bound_problems` and `Space._optimum` apply the same test.
- **Farkas witnesses.** Checked exactly; a zero witness is rejected; rows infeasible by 2^-60, which HiGHS calls
  optimal, still get an exact witness (`_balanced_support`).
- **Degenerate and non-unique optima.** `lp.verify` certifies the objective values only and accepts any point of
  the optimal face, by design. `_face` on a bounded non-unique face returns `mu: (0, 5)`, so `face_unique` is
  False. Its bounds are over the rows without the disjunctions, an outer bound, so "unique" is never overclaimed.
- **Float handoffs in `lp.py`.** `rational` (denominator <= 1000), `rational_point`, `vertex`, `complete_point`,
  `exact_dual` and `recession` all re-check exactly; non-optimal HiGHS statuses mapped to "infeasible" are decided
  by an exact witness or raise.
- **`nonnegative_ray`.** A returned ray is exact; `None` is unverified, and its one caller
  (`affine_lineage.polynomial_dominance`) reads `None` as unproved.
- **Substitution.** `solve.substitute` and `fixpoint.substituted` are simultaneous (a value mentioning a replaced
  variable is not re-substituted) and exact for negative coefficients on envelope values. `Graph.along` maps all
  axes at once; axes absent from `rates` are dropped, as documented.
- **`intervals.py`.** Outward rounding of `+ - * /`, `exp`, `ln`, `expm1`, `-log(1-q)`, 0·inf, overflow and
  underflow ends: no unsound end found by reading.
- **`joint` / `_same_factor`.** Exact; inexact float ratios lead to the `OpenBranchConstants` refusal.
- **`search_check` / `_verify_search`.** Leaves that leave disjunctions unsplit bound a relaxation; the result must
  itself satisfy every row and disjunction.
- **`dual.py`** is the steepest-descent transform, not LP duality: no exact-rational claims in it; not audited
  further. `bounds.py` and `desiderata.py`: read, no arithmetic hole found; `graph.py` read only around `Dim`,
  counts and `along` (nested `Mono`s inside tuple-valued op attrs are not remapped by `along`; I found no such attr
  but did not enumerate them).
