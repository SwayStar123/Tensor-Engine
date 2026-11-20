# initholder code review: origin/cl-hdepth-gauss...origin/cl-initholder-verify (read-only, no builds run)

Verdict: APPROVE WITH FIXES (no must-fix found by static reading; nothing was compiled, so the Lean build and the
pytest claim/stale/import-graph tests remain the gate).

## Merge consistency (ea7997e55)
- B's newer BallHolder/GaussShift are the ones in the head. InitHolderGauss/InitStep use only `dyadicHolder_of_moments`
  (call order hn hp F hC hreg hm matches B's signature at BallHolder.lean:953), `DrawRegular`, `DyMom`, `PBound`,
  `gauss_shift_even` (InitStep.lean:77, same signature as GaussShift.lean:196). B's changes vs A are only
  `private` on helpers, a new private `div_le_33`, and doc edits. Import lines of both files are identical on A, B, head.
- Axioms/TrainedDeep.lean imports InitHolderGauss (transitively covers everything) and #prints the 6 new exported
  theorems; claims EXTRA_THEOREMS lists the same 6. Consistent.
- Rebuild budgets (tests/test_lean_import_graph.py:16-20): sums are line counts, measured on A with A's BallHolder;
  B's version is ~10 lines shorter, so 47507 / 25612 are slightly high but well inside 48000 / 26000. Not stale in
  any harmful way. (nit: slack is only ~500 lines on Ops.Norm.)

## Generated file / claims
- Generated/TrainedDeep.lean diff is exactly the prose delta of claims/trained_deep.py (docstring text, both
  "proved for jointly iid Gaussian ..." and the "Not covered" rewrite); looks machine-generated, not hand-edited.
  Can't run `--write` here; the stale test will confirm.

## Should-fix
1. Overstated/underspecified "Not covered" (trained_deep.py ~l.256, Generated line, assumptions.py:859-860).
   "HDEPTH outside jointly iid Gaussian blocks" implies HDEPTH is derived for every Gaussian instance. It is derived
   (`prenorm_trained_half_gauss`) only under PNBase (Adam directions, scale hypotheses), eps > 0, k^2 L, m/n and
   n(kf sd)^2 = O(1), HORTH, measurability, and the `hlaw` block-law hypothesis; the assumptions.py sentence also
   keeps the "gain-free pre-norm ReLU MLP / alpha=1/2 gains / bounded input" lead-in then says "holds at jointly iid
   Gaussian block init" - say "the init-only bound holds ...; HORTH is still assumed" explicitly in assumptions.py
   (it is only in the claim prose). `DEPTH_COHERENCE` remains Stated, correctly not removed; narrowing is honest
   but HORTH remains stated, so it should mention that.
2. `sqLen` (InitMoments.lean:~8) duplicates existing `normSq` (Proofs/LearningRateTransferSPCubic.lean:18) and
   `Ops.sumSq` (Ops/Norm.lean:26), plus a bridge `ms_eq_sqLen` / `sqLen_eq_ms` (InitStep.lean:56-62, via
   `Ops.meanSquare_eq`). A fourth sum-of-squares def in one namespace; reuse `Ops.sumSq` (or at least state why not).
3. Internal ticket labels in source docs ("P154 B1/B4/B6'", "part B") in BallHolder.lean:1, GaussShift.lean:1,
   InitMoments.lean:1, trained_deep.py comment: meaningless to a reader of the repo (CLAUDE.md: git, not manifests).
   Describe the math instead.
4. Header comments restate exported signatures (InitMoments.lean:5-11 copies two theorem statements verbatim): the
   signatures are in the file; keep one line.
5. `witness_half_gauss` is unused apart from the axiom `#print` (fine as the nondegenerate instance), but
   `Rules.TrainedDeep.Witness.witness_half_gauss` is the only caller of `pnHop_of_gauss`/`histNetH_base0` with this
   combination; ok. The sole genuinely dead-looking item is nothing else: a name-count scan found no other
   declaration in the six files that is referenced zero times.

## Nits
- Magic constants (300 in `dyadicHolder_of_moments`, 13, 33n, 64, 140 B(B^2+34B) in `pnInitHolder_of_blockLaw`):
  they appear to be proof artefacts (chaining constants), but none carries a docstring line saying where it comes from;
  add one line each at the definition of `κ0` and `chainRho`.
- 998-line BallHolder.lean and 646-line InitHolderGauss.lean are large single modules (one concept per module is the
  rule); BallHolder splits naturally into ball-average lemma / chaining. Not blocking.
- No `maxHeartbeats` bumps, `native_decide`, `decide`, `sorry`, `;`-chains found by grep. `noncomputable def` uses
  (holdQ, patchAvg, valE, chainKp, ...) are real-valued integrals/rpow: legitimate.
- Doc blocks are moderate (InitMoments header 11 lines the longest); the Generated claim docstring is one enormous
  line, as for the existing claims.
- Mathlib overlap: I did not find a Mathlib lemma obviously replacing `gauss_shift_even` or the ball-average Hölder
  (Morrey-type) chaining; hand-grepping the 1000-line file for replaceable `rpow` helpers (`rpow_inv_pow`,
  `npow_rpow_neg`, `div_rpow_neg`) suggests `ENNReal.rpow_natCast`/`Real.rpow_neg`+`div_rpow` could shorten them:
  low value.
