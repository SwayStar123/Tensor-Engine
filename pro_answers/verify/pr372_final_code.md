# PR #372 final code review (cc45468ea..8127e30b8), read-only

Verdict: APPROVE WITH FIXES

## Must-fix
1. docs/findings_log.md is append-only, but the 2026-11-20 entry ("HDEPTH holds for any Adam history...") is rewritten
   in place (the "ANY Adam history ... HORTH the one remaining hypothesis ... e^(5.6e5)" paragraph is replaced). Restore it
   verbatim; the new 2026-11-21 entry already carries the update (the old entry is history, not a current belief).

## Should-fix
1. Duplication: `integral_comp_eq_zero_of_odd_law` (HorthGauss) and `Sym.integral_ind_odd` prove the same
   flip-oddness argument (hτ.integral_comp' + integral_neg + linarith). Make `integral_ind_odd` (volume, event
   indicator) a corollary of the general HasLaw lemma, or move the general one to Sym.lean and use it in both. Two
   copies of the same 6-line proof is the bloat CLAUDE.md warns about.
2. Duplication: `drawNet_jointLaw` (Witness7) re-does the injective-restriction step by hand
   (`gaussPi_map_restrict he` + `classical`) that `hasLaw_gaussPi_restrict` (HorthGauss, which Witness7 imports) wraps.
   Use the lemma (or build HasLaw of initZ from it) instead of repeating the argument.
3. Sym.lean header (lines 14-17) still says the symmetry "does NOT hold for real training ... HDEPTH remains a
   hypothesis". Now partly stale for the Gaussian pre-norm MLP; add a half-line pointer to `horth_of_gauss`/HorthGauss
   or trim it.

## Nits
- `open scoped Classical ENNReal` is file-wide in HorthGauss.lean (same style as Witness1-4, so consistent). Only
  `hasLaw_gaussPi_restrict`/`gaussPi_map_restrict` need DecidableEq; `open scoped Classical in` on those would be
  tighter, and `variable [DecidableEq ...]` is already explicit there, so the file-wide open may be unnecessary.
- Docstring of `horth_of_flipLaw` etc. are one line each (fine); the HorthGauss header (4 lines) is acceptable.
- `flipZ` has no docstring while neighbours do (one line would do).
- `measurable_initZ_w` / `measurable_gDraw` / `Zb_oneAt` / `gDraw_oneAt` lack docstrings; fine as helpers.
- findings.md index line and Strengthen-wave line line-length: second line >120 chars (reflow).

## Checked, no issue
- Stale references: no hits for blocks_hasLaw, drawNet_horth, drawNet_b, BRANCH_ORTHOGONALITY, "HORTH assumed" in code
  or docs (only formalization_map.md:470, a different init-stream claim, train-only file, and the unrelated
  INIT_STREAM_BRANCH_ORTHOGONALITY assumption in assumptions.py / claims/positivity.py, both live).
- core.py: BRANCH_ORTHOGONALITY removal has no remaining importers.
- Import-graph budgets 49000 / 27000 vs measured 48166 / 26055: ~2% headroom, rounded honestly; comment gives the
  measured numbers. No test weakened (only budget constants raised, justified by new module).
- assumptions.py / formalization.md / formalization_map.py wording is consistent with the new theorem
  (`horth_of_gauss`, `PNJointInitLaw`, HDEPTH kappa = 0, exponents only).
- Not verified (read-only, no builds): generated files (Generated/Axioms TrainedDeep.lean) vs claims/trained_deep.py
  staleness, and that the Lean compiles; rely on the cloud verify.
