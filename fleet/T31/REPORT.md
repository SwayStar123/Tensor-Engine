# F200-T31: solver-internal premises, decided exactly

Master bbf02df. Script: `fleet/T31/check_solver_premises.py` (stdlib, `Fraction`; `python fleet/T31/check_solver_premises.py`,
exit 0, three lines). No engine, test or doc file is touched.

## Verdict

Each of the three premises is decidable by exact-rational LPs with dual certificates **on the rule's exponent form on
one ray**. None is true unconditionally: each has a counterexample, which the script uses as its negative control.
The decisions are shown on models, **not on the engine's 46 release instances** (see "Not done").

| premise | stated at | decision | fails on |
|---|---|---|---|
| box corner (`BOX_CORNER_PEAK`, assumptions.py:1045) | `solve._corners` :11101, `solve._boxed` :11131, `onset._falls_reads` :1389 | rule as max of mins of affine forms; one LP per min term gives the box's largest value; compare with the corners' | `min(4x, 1-4x)` on [0,1]: corners 0, peak 1/2 at x = 1/8 |
| previous-solve fixed point (assumptions.py:569) | `solve._check_previous_solve` :5836, `frozen_reads.greatest` :25 | reads become variables; lexicographic LP maximum of each active-piece system; the greatest, re-solved, is the greatest self-consistent point | rows x <= r, x <= 1, read r = min(x, 1): the start r = 0 stays at 0, the greatest is 1 |
| slice maximal (`PER_AXIS_PRODUCT_KEPT` :597, `MAXIMALITY_UNCHECKED` :583) | `solve._held_stated` :5584, `solve._held_outcome` :5554 | one LP on the central ray; equal to the per-axis sum iff maximal on every ray, and its dual certifies every ray | x <= rho_1, x <= rho_2: per-axis 0 and 0, joint 1 |

## What each decision proves

- **Box corner.** A max-plus rule is convex, so Lemma 0 holds and the LPs agree (case 1a). A rule with a damping min
  under a normaliser's fall is outside the lemma and still decided, here discharged (1b). The control (1c) also
  passes the engine's centre probe (value -1 at x = 1/2), so the probe in `_boxed` is not a decision: an interior
  peak off the centre is missed today and the premise is the only thing covering it.
- **Fixed point.** Every self-consistent point lies in some active-piece system, so the greatest of their
  lexicographic maxima bounds them all; where it is self-consistent it is the greatest one and independent of the
  start. This needs no monotonicity: case 2c (a row that loosens as its read falls) is outside
  `frozen_reads._monotone` and is decided. Where the bound is not self-consistent the script answers `undecided`
  (no such case found; not proved impossible).
- **Slice.** The stage value is concave and homogeneous in the ray, so the per-axis product is always attainable
  and is maximal on every ray iff it is on the central one; the common dual is the cone-wide certificate.

## Not done (limits of this report)

- **The 46 release instances were not enumerated or discharged.** `tools.formalization_map.release_rules` needs the
  compiled verified core, absent on this VM; the build was still running at the time limit. The count 46 is the task's,
  unverified here. Grid golden only: `BOX_CORNER_PEAK` in 31 of 38 files, the fixed point in 16, the per-axis product in 12.
- **No engine instance is fed to the script.** The engine's rules are Python over `Scale`s, not expression trees.
  Wiring needs the rule's exponent form: for ported primitives from `rulelang`; for the rest a formal axis per box
  coordinate (as `frozen_reads.formal_system` does for reads). Not attempted.
- **One ray only.** The engine compares on every ray of the cone. A rule mixing min and max is neither convex nor
  concave in the ray, so "every ray" is not reduced to the extreme rays here; the slice decision alone is cone-wide.
- **Slice decision covers one LP stage without case splits.** Desiderata alternatives make the feasible set
  non-convex, where concavity, and so the central-ray argument, fails.
- "Slice maximality" is read as the per-axis product's joint maximality; the task did not name the constant.

## Next step

Run the census on a box with the core, then discharge instance by instance: box corners of ported primitives first
(their exponent forms exist), the fixed points `greatest` returns None for second. Per CLAUDE.md the deciders belong
in the verified core, with the LP certificate checked by the existing certificate checker.
