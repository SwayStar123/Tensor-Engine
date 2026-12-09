# Lean task: fill the G5b class-𝒜 proofs (Tensor Engine repo, your working directory)

You are a Lean 4 + Mathlib engineer. You can read and edit files; you cannot run lake/lean (no compiler here: a
later agent compiles). Write proofs that you are confident elaborate: prefer small lemmas, explicit `have`s with
types, existing repo lemmas over clever tactics, and check every lemma name you use exists (grep the repo and
Mathlib under `.lake/packages/mathlib` or `formal/.lake/packages/mathlib` if present).

Read CLAUDE.md (binding rules: no dead code, no duplication, one concept per module, short docstrings, lines ≤ 120
chars, no `;`-chained lines).

## Goal
Replace every `sorry` in these files (statements are FIXED: do not change any statement, name, binder or hypothesis
of a declaration that currently ends in `sorry`, and do not change the claim in `tensor_engine/claims/nonsmooth.py`):
- `formal/TensorEngine/Proofs/Programs/NonSmooth/Osc.lean` (oscillation lemmas, `LocReg.comp_cont`)
- `formal/TensorEngine/Proofs/Programs/NonSmooth/ClassA.lean` (`continuousAt_stacked_of_paramCtrl`, `stacked_pwFun`,
  `PExpr.ae_continuousAt_eval`, `classA_of_pw`)
- `formal/TensorEngine/Proofs/Programs/NonSmooth/ThmA.lean` (`netsorA_master`, `netsorA_moments`)
Definitions: `ClassADefs.lean`. The binding `netsor_param_controlled_master_identity_holds` in
`formal/TensorEngine/Proofs/NonSmooth.lean` must keep working.

## Maths (refereed; follow it)
`results/pro_answers/P447-neon.md` §1.1–1.5: Lemma 1.1 (open-ball oscillation: S(x, ρ) = sSup g(B(x, ρ)); for ρ ≤ 0 the
ball is empty and Mathlib's `Real.sSup_empty` gives 0; the polynomial bound makes g bounded above on each ball, so
`le_csSup` / `csSup_le` apply; {S > t} is open intersected with ρ > 0, union {ρ ≤ 0} when t < 0, hence Borel; use
`measurable_of_Ioi` or `Measurable.of_...` with `IsOpen.measurableSet`), Lemma 1.2 (`LocReg.comp_cont`: witnesses
C' = 2^(q+1) Cg (1 + Σ C_i)^q, p' = (Σ p_i) q, ρ_j(e) = Σ_i |D_ij(e)| + 1/(j+1), D'_j(e) = osc g (F(θ₀, e)) (ρ_j e);
use `LocReg.mk'` from `Reg.lean`), Cor 1.5, Cor 1.6, Thm 1.4 (proof = the piecewise proof with `LocReg.comp_cont`
in place of `LocReg.eval`). Referee notes: `results/pro_answers/P447-referee.md`.

## How to do Thm 1.4 without duplication (important)
The piecewise master theorem's chain is `NonSmooth/RowReg.lean` → `NonSmooth/Master.lean` → `NonSmooth/Thm.lean`.
Only these use the piecewise syntax: `measurable_pwFun(_joint)`, `ptAt`, `KinkAt`, `measurable_ptAt`, `kinkAt_restP`,
`locReg_inpM` (the one call to `LocReg.eval`), `locReg_newDM`, `locReg_stGM`, `locReg_inp_zGM`, `locReg_mom_zGM`
(RowReg); `measurable_momF_pw`, `meas_xM_pw`, `measurable_inp_zG`, `gramPW_succ`, `gramPW_stage`, `kink_lift`,
`kinkAt_star`, `rowPivot_measure_pw(_init_pw)`, `thetaHatPW_cvp` (Master); `netsorPW_*` (Thm). Everything else
(`lln_param_reg`, `resampleGen_law`, `rowInv_all`, `pivotsOK_of_rankStable`, `locReg_aRow`, `locReg_gamRow`,
`locReg_newGM`, `locReg_pgM`, `LocReg.comp_map`, ...) is generic in φ ψ.
Generalise this chain IN PLACE to arbitrary φ ψ with semantic hypotheses: joint measurability
(`∀ a, Measurable (stacked (φ a))`), and, instead of `KinkAt`, a stage predicate "φ_a is polynomially bounded and
continuous at `ptAt θ a` for a.e. e" (define it once, e.g. `ContAt`, next to `ptAt`). Then:
- the semantic chain proves `thetaHat_cvp` for class 𝒜 and `netsorA_master` / `netsorA_moments`;
- the existing piecewise lemmas that other files call (`locReg_stGM`, `kinkAt_star`, `thetaHatPW_cvp`,
  `netsorPW_master_pw`, `netsorPW_master`, `netsorPW_moments`, `netsorPW_moments_lt`, `netsorPW_moment_top`,
  `meas_xM_pw`, `measurable_momF_pw`, ...) keep their exact signatures (their callers in `Blocks/StatPw.lean`,
  `BatchLimit/Relu.lean`, `NonSmooth/RankPWThm.lean`, `TrainThm.lean`, `Proofs/NonSmooth.lean` etc. must not change)
  but become short corollaries of the semantic ones via `classA_of_pw`-style bridges (`stacked_pwFun`,
  `PExpr.ae_continuousAt_eval`, `PExpr.measurable_eval`, `PB.eval`). `LocReg.eval` may become a corollary of
  `LocReg.comp_cont` or stay if still used. Delete code that becomes dead. Grep all callers before changing anything.
- Keep imports acyclic; if `ClassA.lean` / `ThmA.lean` must move in the import order, change imports accordingly (and
  if a lemma must move file, move it; then list every import change you made).
If the in-place generalisation turns out too large for one pass, first finish Osc.lean and ClassA.lean completely,
then the semantic chain in new files that reuse the generic lemmas, and say precisely what duplication remains.

## Hard rules
- No `sorry`, no `admit`, no new `axiom`, no `native_decide`, no `set_option` hacks, no deriving `False` from
  hypotheses, no lemma that assumes its own conclusion. Do not weaken or edit any statement listed above.
- Do not run any build/test command. Do not touch files outside `formal/TensorEngine/Proofs/` except that you may
  not touch `tensor_engine/` at all. Do not edit `formal/TensorEngine/Generated/` or `Axioms/`.
- At the end print: the list of files changed, every new/changed declaration name, every import change, any place
  you are unsure will elaborate (name the lemma and the risk), and any remaining duplication.
