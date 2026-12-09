All `sorry`s in the G5b class-$\mathcal{A}$ chain are filled and the `RowReg` → `Master` → `ThmA` → `Thm` pipeline is generalised in place to arbitrary $(\varphi, \psi)$ with the existing piecewise theorems kept as short corollaries.

### Files changed
- [Osc.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Osc.lean)
- [ClassA.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/ClassA.lean)
- [RowReg.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/RowReg.lean)
- [Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Master.lean)
- [ThmA.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/ThmA.lean)
- [Thm.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Thm.lean)
- [PivPW.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/PivPW.lean)
- [NonSmooth.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/NonSmooth.lean)

### New, changed, and deleted declarations
- [Osc.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Osc.lean):
  - **Filled (statements unchanged):** `measurable_osc`, `abs_sub_le_osc`, `osc_nonneg`, `osc_le`, `tendsto_osc`, `LocReg.comp_cont`.
  - **New (`private`):** `supBall`, `nonneg_of_polyBdd`, `supBall_bound`, `bddAbove_image_ball`, `supBall_of_nonpos`, `le_supBall`, `supBall_le`, `isOpen_supBall_gt`, `measurable_supBall`.
- [ClassA.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/ClassA.lean):
  - **Filled (statements unchanged):** `continuousAt_stacked_of_paramCtrl`, `stacked_pwFun`, `PExpr.ae_continuousAt_eval`, `classA_of_pw`.
  - **New:** `stacked_append`, `PExpr.regAt_eval`, `private continuousAt_heav`.
- [RowReg.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/RowReg.lean):
  - **New (semantic):** `measurable_of_stacked_right`, `measurable_of_stacked_joint`, `ae_of_ae_init`, `ae_init_of_ae`, `ae_init_iff`, `ptAtA`, `ContAt`, `ptAtA_restP`, `contAt_restP`, `locReg_inpA`, `locReg_newDA`, `locReg_stGA`, `locReg_inp_zGA`, `locReg_mom_zGA`.
  - **Changed to corollaries (signatures unchanged):** `measurable_pwFun`, `ptAt_restP`, `locReg_stGM`.
  - **Kept unchanged:** `continuous_append_right`, `ptAt`, `KinkAt`, `measurable_ptAt`, `locReg_eg`, `locReg_sg`, `locReg_aRow`, `locReg_gamRow`, `locReg_newGM`, `locReg_pgM`.
  - **Deleted (dead after generalisation):** `measurable_pwFun_joint`, `kinkAt_restP`, `locReg_inpM`, `locReg_newDM`, `locReg_inp_zGM`, `locReg_mom_zGM`.
- [Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Master.lean):
  - **New (semantic):** `measurable_momF_A`, `meas_xM_A`, `measurable_inp_zGA`, `gramA_succ`, `gramA_stage`, `regAt_lift`, `contAt_star`, `private rowPivot_preimage_A`, `rowPivot_measure_A`, `rowPivot_measure_init_A`, `private cvp_newRow_h`, `private cvp_newRow_c`, `private cvp_newRow_lam`, `private cvp_newRow_mom`, `thetaHatA_cvp`.
  - **Changed to corollaries (signatures unchanged):** `measurable_momF_pw`, `meas_xM_pw`, `measurable_inp_zG`, `gramPW_stage`, `thetaHatPW_cvp`.
  - **Kept unchanged:** `integral_init_mul_last_meas`, `kink_lift`, `kinkAt_star`.
  - **Deleted (dead after generalisation):** `gramPW_succ`, `rowPivot_measure_pw`, `rowPivot_measure_init_pw`.
- [ThmA.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/ThmA.lean):
  - **Filled (statements unchanged):** `netsorA_master`, `netsorA_moments`.
  - **New:** `netsorA_master_stage`, `netsorA_moments_lt`, `netsorA_moment_top`.
- [Thm.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Thm.lean):
  - **Changed to corollaries of `ThmA.lean` (signatures unchanged):** `netsorPW_master_stage`, `netsorPW_master_pw`, `netsorPW_master`, `netsorPW_moments_lt`, `netsorPW_moment_top`, `netsorPW_moments`.

### Import changes
All project imports stay acyclic and transitively reduced for `tools/lean_imports.py`:
- [RowReg.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/RowReg.lean#L5-L8): replaced `NonSmooth.Reg` with `NonSmooth.ClassA` and `NonSmooth.Osc` (keeping `NonSmooth.NoAtom`).
- [Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Master.lean#L6-L8): removed `NonSmooth.RegLLN` (now transitively reached via `RowReg` → `ClassA` → `PB` → `RegLLN`).
- [ThmA.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/ThmA.lean#L7-L8): replaced `Degenerate.Cvp`, `NonSmooth.ClassA`, `NonSmooth.Osc` with `NonSmooth.Master` (which reaches all three).
- [Thm.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Thm.lean#L6-L7): replaced `NonSmooth.Master` with `NonSmooth.ThmA`.
- [PivPW.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/PivPW.lean#L13): removed redundant `NonSmooth.PB` (now transitively reached via `Master` → `RowReg` → `ClassA` → `PB`).
- [NonSmooth.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/NonSmooth.lean#L6-L7): removed redundant `NonSmooth.ThmA` (now transitively reached via `FrozenPW` → `MlpInitThm` → `Thm` → `ThmA`).

### Elaboration risks to watch when compiling
1. **[Osc.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Osc.lean#L52) (`supBall_of_nonpos`):** uses `Real.sSup_empty`; Mathlib's lemma name is `Real.sSup_empty`, but it wasn't grepped in `formal/`. If renamed in Lean 4.34.1's Mathlib, `simp [hemp]` or `sSup_empty` replaces it.
2. **[Osc.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Osc.lean#L91-L94) (`measurable_supBall`):** relies on `measurable_of_Iic` (verified in [UniformNet.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/VardimReal/UniformNet.lean#L57)) and `IsOpen.measurableSet` on `(Fin r → ℝ) × ℝ` with only `Mathlib.Probability.Moments.Basic`. Should synthesize via `Prod.borelSpace` / `Pi.borelSpace`, though if `measurable_of_Iic` needs an explicit Mathlib import in this module, `Mathlib.MeasureTheory.Constructions.BorelSpace.Order` is the source.
3. **[Osc.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Osc.lean#L250) (`LocReg.comp_cont`):** `rw [← Finset.sum_mul]` rewrites `∑ i, C i * (1 + ‖e‖) ^ P` to `(∑ i, C i) * (1 + ‖e‖) ^ P`, which must unify with `Ca * (1 + ‖e‖) ^ P` where `Ca` is `set`-bound; if `rw` leaves `(∑ i, C i) * ...` without closing the goal, `rfl` (or `dsimp only [Ca]`) after `rw [← Finset.sum_mul]` closes it.
4. **[RowReg.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/RowReg.lean#L49-L61) (`ae_of_ae_init`):** uses `Measure.ae_ae_of_ae_prod` (verified in [OuterAS/Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/OuterAS/Master.lean#L185)) and `hη.exists` on `gaussianReal 0 1`; relies on `IsProbabilityMeasure (gaussianReal 0 1)` synthesizing `(ae (gaussianReal 0 1)).NeBot` automatically.
5. **[Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Master.lean#L202-L330) (`cvp_newRow_*` & `thetaHatA_cvp`):**
   - `set_option maxHeartbeats 4000000` from the old `thetaHatPW_cvp` was removed after factoring the four `newRowHat` slots into private helpers (`cvp_newRow_h`, `cvp_newRow_c`, `cvp_newRow_lam`, `cvp_newRow_mom`). If `thetaHatA_cvp` still nears default heartbeats on the `Fin.lastCases` / `cholRec_cvp_deg` setup, `hpivOK` and `hL` can be factored out similarly.
   - Inside `cvp_newRow_c`, `cvp_newRow_lam`, `cvp_newRow_mom`, `simp only [newRowStar, ...]` expects `![a, b, c, d, e] 2` (etc.) to unify definitionally with the slot entry after `simp`, matching the original `Master.lean` pattern. If `newRowStar ... t 2` needs explicit reduction of `Matrix.cons_val`, `dsimp only [newRowStar]` or `show CvP _ _ (if ...)` before `by_cases` resolves it.
6. **[ClassA.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/ClassA.lean#L113-L128) (`PExpr.ae_continuousAt_eval`):** uses term-mode `match e, he, hk with` with recursive calls `PExpr.ae_continuousAt_eval (args i)` and `PExpr.ae_continuousAt_eval κ`; structural recursion should recognize both subterms (same as `PExpr.measurable_eval` and `PB.eval`).

### Remaining duplication
- `LocReg.eval` in [Reg.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Reg.lean#L312-L320) (9 lines) is kept in place because [StatPw.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Blocks/StatPw.lean#L142) calls it directly and `Reg.lean` sits below `Osc.lean` and `ClassA.lean`.
- `ptAt` in [RowReg.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/RowReg.lean#L108-L110) retains its 1-line direct definition alongside `ptAtA` so `unfold ptAt` / `simp only [..., ptAt, ...]` in [PwBlock.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Blocks/PwBlock.lean#L199) and [FrozenRowsPW.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/FrozenRowsPW.lean#L230) continue to unfold directly to `Fin.append`.
- `kink_lift` in [Master.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/Master.lean#L458-L480) stays because callers ([Axioms/Blocks.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Axioms/Blocks.lean#L184), [PwBlock.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Blocks/PwBlock.lean#L225), [Eps0SignStab.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/Adam/Eps0SignStab.lean#L151), [FrozenRowsPW.lean](file:///C:/Users/ASUS/.ccpool/worktrees/d656d26d/formal/TensorEngine/Proofs/Programs/NonSmooth/FrozenRowsPW.lean#L234)) require the syntactic `NoKinkAtom` equivalence (`↔`). No duplication remains in the row-regularity, parameter-convergence, or master-theorem proofs.
