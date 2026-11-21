# PR #372 code review (origin/cl-initholder-verify cc45468ea vs cl-hdepth-gauss)

Read-only static review (git show/diff/grep). No build, so compile/axiom claims are unchecked here.

## Verdict: APPROVE WITH FIXES

## Previous-review items
- sqLen duplication: DONE. No `sqLen` anywhere; InitStep bridges to `Ops.sumSq`/`Ops.meanSquare_eq` directly.
- Ticket labels: DONE in the 8 new files (no P137/P138/task-N). NOT done where the PR touches an old file (see should-fix 1).
- Honest constant text: DONE. Claim, assumptions, findings_log and formalization.md all say "exponents only, constant has no
  quantitative content" and give e^(5.6e5) / e^(O(1/eps)).
- Magic constants: 13, 33n<=p, 7/8, 3/4 in BallHolder are derived in docstrings (patch masses, telescoping, `step_const`,
  `rpow_78_le`, `two_rpow_le`); no unexplained literal found. The "300" and "5.6e5" exist only as prose in the claim text
  (no Lean statement carries them); I could not verify them against Lean here.
- No shim found: no alias, no deprecated path; `AXIOM_IMPORTS` and the `# noqa` on the claims import were removed.

## Must-fix
None.

## Should-fix
1. formal/TensorEngine/Proofs/TrainedDeep/Flow.lean:1-6,114,204,411 (and Sewing.lean:4,32): header and docstrings still say
   "P137's", "P137 (7)", "P137 (8)". Flow.lean is edited in this PR (lines 1-3 and 407-409, 531-534 touched), and the
   previous review asked for ticket labels out. Replace by what the statement says (e.g. "the init maps' dyadic Hölder bound").
2. tools/formalization_map.py:476 "depth coherence policy": now stale and false. It says the init-map prefix bound is
   "proved only in expectation under a last-matrix sign symmetry that gradient histories break". This PR proves it for any
   Adam history at jointly iid Gaussian init (HORTH assumed). Fix it in this PR (source of docs/formalization_map.md;
   the .md itself is train-only, so only the .py string). Suggested: HDEPTH proved for the gain-free pre-norm ReLU MLP at
   alpha = 1/2 with iid Gaussian blocks given HORTH (constant not quantitative); everything else (tied blocks, other
   architectures, non-Gaussian init) still assumed.
3. tensor_engine/claims/core.py:288 `BRANCH_ORTHOGONALITY` is a bare string, not a `Stated`, while
   assumptions.py already has `INIT_STREAM_BRANCH_ORTHOGONALITY` (a width-limit reading of the same quantity) and
   `DEPTH_COHERENCE` already names HORTH inside DEPTH_SUM. Not a duplicate in function (it is used once, by the new
   claim, and is the only way to say "HORTH alone"), but the trailing comment "# HORTH alone" and the long line (120+)
   should be tidied, and a one-line pointer to why the gauss claim does not use DEPTH_SUM (HDEPTH is derived there) belongs
   in the comment on line 284-285. If a `Stated` for HORTH-at-init is wanted, create it in assumptions.py rather than a
   free string; otherwise accept.
4. Overlong prose: the new claim `statement` (trained_deep.py ~540-570) repeats the constant derivation and "only exponents are
   certified" already stated in findings_log, formalization.md and DEPTH_COHERENCE; the "Not covered" in the edited
   half claim restates it again. Keep the constant in one place (the claim), shorten the other three to a pointer.
   Per CLAUDE.md "short docs". Same for the witness claim's last two sentences.
5. docs/formalization.md "Open from T1" cites `horth_of_gauss`, an identifier that does not exist. Say "no Lean name yet" or
   describe it without a backticked identifier (a reader will grep for it).

## Nits
- findings_log.md new entry: the line "(`prenorm_adam_trained_alpha_half_gauss`); a witness whose" wraps mid-clause with the
  next line short (reflow). Entry is added at top, earlier entries untouched (diff shows only additions): append-only OK.
- findings.md index line added at top in the right order; "Strengthen wave 1" bullet consistent with the log entry.
- `ms_eq_sumSq` / `sumSq_eq_ms` (InitStep.lean:55-63): both used (first at lines 84 and 107, the second at 107, and the
  second is proved from the first). `sumSq_eq_ms` has a single use; could be inlined as `ms_eq_sumSq` plus `mul_div_cancel₀`
  at that line, dropping the m = 0 case split. Marginal; keep or inline. They are not duplicates of `AbsInt.ms_eq_meanSquare`
  / `Rates.ms_eq_meanSquare` (different `ms` definitions: TrainedDeep's takes `Fin n`), but check the TrainedDeep `ms`
  against `Programs.Stab.ms`: if definitionally the same, `Rates/UsedOnceRate.lean:180` already gives half of this.
- GaussShift.lean: `continuous_sumSq`, `sumSq_shift` are small general lemmas in namespace TrainedDeep; fine.
- Budgets in tests/test_lean_import_graph.py: new values (48000, 26000) round up the measured 47753 / 25642 to the next
  thousand as the comment says; consistent.
- Axioms/TrainedDeep.lean: removal of the `Flow` import is fine since Proofs.TrainedDeep now reaches it through
  Witness7 -> InitHolderGauss; `AXIOM_IMPORTS` removal in trained_deep.py matches. Five new `#print axioms` lines match the
  five new EXTRA_THEOREMS plus two new claim identities.
- No `sorry`, `native_decide` or declared `axiom` in Proofs/TrainedDeep (grep: only a comment in Model.lean).
- `History.DRAW_DEPENDENT` is justified (witness history is a draw function, not a loss gradient; the existing members do not
  fit) and used by both new claims. Comment "(not backpropagated)" is accurate.
- DEPTH_COHERENCE text and special_cases updated consistently with the claim; the new claim is listed as a special case
  but declares `conditional_on=(BRANCH_ORTHOGONALITY,)` rather than DEPTH_SUM, which matches that HDEPTH is derived.

## Not checked
Lean compilation, `python -m tensor_engine.claims --write` staleness of Generated/Axioms (the Generated file does contain
both new claims and the extended docstrings; byte equality not verified), the numeric constants in the claim prose.
