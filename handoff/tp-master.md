# Handoff: R3 / task 136 lead (tp-master), 2026-12-13

## Goal
R3 (todo): the full TP Master Theorem in Lean. Left on R3: G5's general necessity with zero pivots and
transposes, and the sharp width region beyond bounded Stein ratios (P478, P479). The paper answers are on
`origin/pro-answers` (`results/pro_answers/P478-*.md`, `P479-*.md`; prompts in `results/pro_prompts/`).
P479-referee-opus.md lists what's accepted and refuted, round by round (8 rounds). Read the givens it cites there.

## Merged on master
- `3a31840ab3` two_use_width_region (TFAE + TwoUseUniform)
- `9167616edd` borel_feedback_exec_iff (P478 T1-E, execution-level iff at zero pivots)
- `35dc5e2fb2` zero_pivot_no_program_iff + borel_feedback_support + R3/G5 docs (P478 T1-NG, T1-S)
- `25899fabd9` release manifest for the above
- `c22993d2ec` Dyck refocusing combinatorics (P479 Lemma 1, A15 fix, Lemma Z)
P478 is done, apart from the open informative necessary condition below.

## Open branches (all pushed; none landed; box `bx_wwmr7yhb` stopped, its disk kept 14 days)
Workers merged master `c22993d2ec` (C: `83ec036c3`); each reports build OK, imports exit 0, claims clean,
`529 passed` on test_claims/test_formalization_map/test_release_tree at -n 4. Don't trust that: verify the
landing commit yourself.
1. `cl-136-p479-conv` @ `81fc909740`, P479 Lemma 2c and Theorems 2b, 2c and 2 (Stein converses): claims
   vardim_stein_inner_variance, _downstream_converse, _moving_centre_converse, _inner_converse,
   _inner_witness. Statement review APPROVE (`tp-master/SR-p479-conv.md`). Code-review must-fixes
   (`tp-master/CR-p479-conv-tower.md`) applied by the worker, not yet re-reviewed. The worker strengthened the
   conclusions to pointwise probability bounds, so a statement re-check is also needed. Next: re-review → land.
2. `cl-136-p479-tower` @ `8fea3d2e52`, P479 Theorem 4 (Borel tower, margin form), window, shifted variance,
   polynomial/Borel pivot floors, plus a new concrete-slice claim vardim_borel_slice. Statement review was FIX
   (docs only: the Borel floor assumes the Stein premise, Λ free; `tp-master/SR-p479-tower.md`). The worker applied it,
   deleted cap_chernoff and ∀K, and reused master's Derivation.weight/monomial_eq/edgeRatio. Next: re-review the
   statement fix and the new slice claim → code re-review → land.
3. `cl-136-p479-thm1` @ `0b005e50e6`, P479 Theorem 1 (Borel moment-free every-order tracking on D_R) on
   Convention II (`Program.average .input` vs `Program.realLimit`): vardim_dyck_moment_free_rate,
   dyck_profile_rate, dyck_projected_*, dyck_population, and dyck_source_obstruction (the Convention I literal is
   false: it's a no-go, documented). No reviews yet. Next: statement review + code review → land.
   Its merge also added master's missing registrations, which are outside its scope (see Traps).
4. `cl-136-twouse-bridge` @ `22b8059ab6` (2 commits, `WidthRegion/ProgramLimit.lean`): bridge from the two-use
   width region to the BorelFeedback.VarDim Program. Interrupted early. Prompt: `tp-master/BRIDGE.md`.
Worker prompts: `tp-master/P479-{A,B,C}.md`. Codex conversations on the box: A b9127f72, B 0d3e1657, C 192ac1bc,
BRIDGE 479ec281 (resume with `boat prompt <box> --resume <full id> --provider codex --model gpt-6.3-astra`).

## Next, in priority order
1. Land 1-3 (review, then one landing commit each on current master; verify on one box alone at -n 4..6).
2. Finish the bridge (4).
3. P479 Lean still unformalised: Theorem 1′ (explicit bound, J₀ ≤ √ν/2), Lemmas 0*/0**/2*/2*Σ/S, Cor 2*,
   Theorem 1R (arbitrary reuse, structural and (U) zero pivots), Prop 4, Theorem 3 (θ-smooth feedback),
   the polynomial-gate iff.
4. Open maths (paper first): non-structural zero pivots failing (U); polynomial local ν_T; Borel iterated-log
   matching (Conj 2.3‴); PL with PL tests; Conj 4.3; A17 general; P478's informative program-level necessary
   condition outside determining classes. Already refuted: the P479 prompt conjecture, Conj 2.3, 2.3′, Borel 2.3″.

## File ownership
mt-consolidate (local_e828e760) owns the master-theorem consolidation. It finished its overlap edits
(RankFree/BetaStar/BorelFeedback, PR 756) and has no open branches. `Rate.RateClosed`/`Rate.FilterRate`
replace `Design.Rate`, `BorelFeedback.FilterRate`, `rateDesign` and `WindowRateAlgebra`. Square Theorems A/B
come from `FamilyInvariant`. Build on master and reuse those names.

## Traps
- Master at `abd41f8fb7` lacks registrations for `tensor_engine/sinkhorn_defect.py` (620d443e45): a
  `tools/release_files.txt` entry and the `"sub-damping Sinkhorn column defect"` disposition in
  `tools/formalization_map.py`. The thm1 worker found 5 failures from this. Fix it on master
  separately, then drop those lines from branch 3 when landing.
- Every new Lean area needs a `RESEARCH_AREA_REASONS` entry, and every new file a `tools/release_files.txt` line.
  Registration-list conflicts (formal/TensorEngine.lean, claims/__init__.py, formalization.md,
  formalization_map.py): keep both sides.
- `test_lean_dump_*` setup errors mean `PrimCheckLib` isn't built (`lean_cache.py build PrimCheckLib`); not a
  branch bug.
- On the box, several concurrent pytest runs (lean_decl_deps ~6 GB each) die without printing a summary: verify alone.
- Codex output overreaches. Diff each landing head by path against the reviewed head: workers slip in out-of-scope
  fixes. C's first prompt named Convention I objects by mistake. State conventions explicitly.
