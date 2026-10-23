# State when these tasks were written (2026-10-23)

This is a snapshot, so always check it against `git log origin/<branch>`.

## Master
At `ef7c6ed0` or later. The last full suite on master predates the 2026-10-22/23 merges; train 1's full run doubles
as that check.

## Merge train 1 (`origin/train-1`): task 1
- **Head:** fea07612.
- **Merged:**
  - master 52f59706;
  - libprune, gramtab, bracket, bradam, stein, mapcert, tpoffset, gramleft2, initlaw2, attnball, attnpair,
    nullspread, bcast;
  - librelease, libmuonb, libperm, gpuscripts, headcollapse, symlean, adamfl4, searchsound, shiftexp, zdot.
- **Still to merge, in order:** libdiv, libtwomom, moepeff, p09docs, libsel, libtplayout, libmax, libslice.
- **Hand-resolved conflicts.** Re-check each one.
  - **Earlier:**
    - test_desiderata imports;
    - Coefficients.lean imports;
    - the claims `__init__` registry;
    - formalization_map area reasons;
    - bcast vs libprune: assumptions fields and the solve import.
  - **headcollapse:** `attend.py` keeps both new methods.
  - **symlean:** RuleCheck.lean keeps train's exact imports and adds Homogeneity.
  - **searchsound vs libprune:** in `Proofs/Solver.lean`, searchsound's three soundness proofs were adapted to
    libprune's new `baseRowCount` argument. NOT Lean-built yet.
  - **shiftexp vs bracket:**
    - SiLU/GELU under SGD go through bracket's readout bracket; everything else uses shiftexp's expectation bounds.
    - As a result, no shipped certificate uses `shift_sgd_expectation` any more. Decide whether it is dead code.
    - `CLAIMS` is imported inside the function to break an import cycle.
  - **zdot vs tpoffset:** `muon_core` keeps the (shift, k) list and threads `dependencies` through all three Muon
    paths. One stale `per_member` call in a test was updated.
- **Not run on train-1:**
  - the behaviour goldens (librelease changes all three) and the execution golden;
  - test_frontend, test_frontier_replicas, test_module_conformance;
  - test_tp_primitives, test_tp_exact_zeros, test_tp_finite_slopes;
  - Lean;
  - the full suite.
  Nobody has read through the keep-both `docs/findings.md`, and `docs/formalization_map.md` must be regenerated.
- **Helper:** a local session used a helper script (`trainmerge.sh`) that isn't in the repo. Its behaviour, for
  reference:
  - docs-only conflicts keep both sides and keep train's `docs/formalization_map.md`;
  - it stops at the first code conflict.

## Train 2 (Lean rule model): task 6
- **PR #16:** branch `claude/brave-tesla-r7mtkz`, head f8e424f1.
- **w-hdzero:** e9db2f8f is WIP, with the review fixes unverified.
  - **The flagged-query check:** on flagged queries the test now requires Lean to EQUAL `.lean` exactly.
  - **How `.lean` is defined:** not as the PROP-only run, which measured differently on depth_read because routing
    emits raw logit-change terms. It is a `_lean_reading()` context, which patches `parameter_dx_terms` to
    init + grown and reads PROP_GROWN as PROP. Judge whether this faithfully models what Lean computes, or is fitted
    to make the test pass.
  - **hyper_residual** is added to `LEAN_BELOW_MERGED`, with its own direct queries.
  - **Sweeps** on flagged graphs are also compared under the Lean reading.
  - **Test status:** the last `attributes_core` run had 7 failed and 6 errors, from a `_sweep_query` unpacking bug.
    The bug is fixed but has not been re-run. Never run: the lean tests and the lake build. The flagged set (so far
    residual, depth_push, depth_read, hyper_residual) must be re-measured.
- **w-hdlean:** 9f37675c, still on the old 4-channel model.
- **w-moeroute:** 10ad2cdf.

## P0.10 library branches: task 5
| Branch | Head | State |
|---|---|---|
| w-libbpl2 | fcc1d5a1 | review-clean; needs the full suite + rulecheck |
| w-libmaxnorm | c025ef94 | review-clean; needs the full suite |
| w-libinfeas | b2bb2b8d | review-clean; needs the full suite; expect a trivial done.md conflict with w-kngauge |
| w-libxattn2 | e2c82613 | review-clean (2 nits open); needs the full suite; carries the W_q covariance finding |
| w-libskew | e26f907a | Lean proofs to complete |
| w-libsolve | d49a401d | parked, needs review |

The first four merge master 52f59706 and pass the execution golden locally; reviews were done by local Sonnet workers.


## Lint: task 2
`w-lintlive` @ af9525f5: WIP, unreviewed; `tests/test_liveness.py` gives 82 passed. Contents:
- `tensor_engine/liveness.py`: a backward demand pass over batch / position / key axes. It treats each parameter as
  a whole; there are no feature, head or expert axes yet.
- `Primitive.demand` / `Primitive.support` rules for most primitives. Still missing (they raise): depth_*, dropout,
  feature_reduce, grouped, hyper_residual, lerp, mix, offset, route, sinkhorn, zero.
- An autograd check on 27 graphs × 3 seeds.

Not done: the random-graph test, the coverage test, `lint()`, the held-out cases, the review.

Points the review must judge:
- `positive_demand` derives demand by running a primitive on all-ones probes and taking a VJP. That is a runtime
  autograd call rather than a declared structural rule.
- A 1e-9 relative zero-gradient tolerance in the harness.
- Distinct tokens per sequence in the harness.

## Pending user decisions (don't act on them)
- **"Beat Modula" release-protocol additions, not approved:** a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning/LoRA, and a public verification table.
- **License,** before any PyPI release.
- **JUPITER Stage 1a/1b:** submitted by the user from `experiments/release/`.
