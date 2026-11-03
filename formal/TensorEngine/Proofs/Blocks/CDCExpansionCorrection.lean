/- The expansion/backprop correction computed directly from the canonical adjoint regression. -/
import TensorEngine.Proofs.Blocks.CDCMaster

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX

/-- With one earlier opposite use and a unit input Gram, the regression has one explicit coefficient. -/
theorem canonicalDot_one_opposite {C : Type} [DecidableEq C] {D K : ℕ} (S : Spec C D)
    (hPL : BlockPL S.blocks) (hK : 1 < K)
    (hop : cls S.mat S.tr 0 = oppClass S.mat S.tr 1)
    (hGram : l2Form (K * (D * D)) (regressionInput S hPL K 0) (regressionInput S hPL K 0) = 1) :
    canonicalDot S hPL (⟨1, hK⟩ : Fin K) =
      ((S.blocks.inD 1 : ℝ) / S.blocks.outD 1) •
        (l2Form (K * (D * D)) (regressionHat S K 0) (regressionInput S hPL K 1)) •
          regressionInput S hPL K 0 := by
  let X := regressionInput S hPL K
  let H := regressionHat S K
  let B := l2Form (K * (D * D))
  have hL : cholRec (cls S.mat S.tr) (gramB B X) 0 0 = 1 := by
    rw [cholRec_diag]
    simp only [Fin.sum_univ_zero, sub_zero, gramB]
    rw [hGram]
    norm_num
  rw [canonicalDot_eq_regressionAt]
  change _ • adjointRegressionAt B B (cls S.mat S.tr) X H 1 (oppClass S.mat S.tr 1) (X 1) = _
  rw [adjointRegressionAt]
  simp only [Fin.sum_univ_one, Fin.val_zero, hop, ite_true]
  rw [cholSolve_eq, cholSolve_eq]
  simp only [Fin.sum_univ_zero, sub_zero, hL, inv_one, one_smul]
  rfl

variable (d : ℕ) (hd : 0 < d)

private theorem expansionRegular : BlockPL (expansion d hd).blocks :=
  blockPL_of_jointPL (expansion_jointPL d hd).1 (expansion_jointPL d hd).2

private theorem expansionFree : BlockMomentFree (expansion d hd).blocks :=
  momentFree_blocks (expansion_momentFree d hd)

private lemma expansion_opposite :
    cls (expansion d hd).mat (expansion d hd).tr 0 = oppClass (expansion d hd).mat (expansion d hd).tr 1 := by
  apply (GenX.cls_eq_opp_iff _ _).mpr
  constructor <;> simp [expansion]

private lemma expansion_input_zero (ξ : Fin (2 * (d * d)) → ℝ) :
    (regressionInput (expansion d hd) (expansionRegular d hd) 2 0 :
      (Fin (2 * (d * d)) → ℝ) → ℝ) ξ = 1 := by
  rw [regressionInput_apply _ _ (expansionFree d hd) (by omega)]
  simp [scalarInput, inputTest, expansion]

private lemma expansion_dot_zero (ξ : Fin (2 * (d * d)) → ℝ) :
    blockDot (expansion d hd) (0 : Fin 2) ⟨0, hd⟩ ξ = 0 := by
  rw [blockDot_eq_directions _ (expansionRegular d hd) (expansionFree d hd)
    (0 : Fin 2) ⟨0, hd⟩ (by exact hd)]
  simp

private lemma expansion_input_one :
    regressionInput (expansion d hd) (expansionRegular d hd) 2 1 =
      regressionHat (expansion d hd) 2 0 := by
  apply Subtype.ext
  funext ξ
  rw [regressionInput_apply _ _ (expansionFree d hd) (by omega), regressionHat_apply _ (by omega)]
  have hz := blockZ_eq_hat_add_dot (expansion d hd) (expansionRegular d hd) (0 : Fin 2) ⟨0, hd⟩ ξ
  rw [expansion_dot_zero d hd ξ, add_zero] at hz
  simpa [scalarInput, inputTest, Spec.history, Spec.inputClass, Spec.outputClass, expansion] using hz

private lemma expansion_input_gram :
    l2Form (2 * (d * d))
      (regressionInput (expansion d hd) (expansionRegular d hd) 2 0)
      (regressionInput (expansion d hd) (expansionRegular d hd) 2 0) = 1 := by
  rw [l2Form_apply]
  simp only [expansion_input_zero, one_mul]
  simp

private lemma expansion_hat_gram :
    l2Form (2 * (d * d)) (regressionHat (expansion d hd) 2 0)
      (regressionHat (expansion d hd) 2 0) = 1 := by
  have hc : regressionClass (expansion d hd) 1 0 = regressionClass (expansion d hd) 1 1 := by
    rw [regressionClass_lt _ (by decide), regressionClass_self]
    exact expansion_opposite d hd
  have hg := regression_gram (expansion d hd) (expansionRegular d hd) (expansionFree d hd)
    (1 : Fin 2) (i := 0) (j := 0) (by decide) (by decide) hc hc
  have hout : (expansion d hd).blocks.outD (1 : Fin 2) = 1 := by
    simp [Blocks.Spec.outD, Spec.blocks, Blocks.Spec.mk', expansion]
  rw [hout] at hg
  rw [expansion_input_gram] at hg
  simpa only [Nat.cast_one, one_mul] using hg

/-- The canonical transpose correction is rho times the original input X=1, at every Gaussian row. -/
theorem expansion_canonicalDot (ξ : Fin (2 * (d * d)) → ℝ) :
    (canonicalDot (expansion d hd) (expansionRegular d hd) (1 : Fin 2) :
      (Fin (2 * (d * d)) → ℝ) → ℝ) ξ = (d : ℝ) := by
  let S := expansion d hd
  let X := regressionInput S (expansionRegular d hd) 2
  let H := regressionHat S 2
  let B := l2Form (2 * (d * d))
  have hc : cls S.mat S.tr 0 = oppClass S.mat S.tr 1 := expansion_opposite d hd
  have hin : S.blocks.inD (1 : Fin 2) = d := by
    simp [Blocks.Spec.inD, Spec.blocks, Blocks.Spec.mk', S, expansion]
  have hout : S.blocks.outD (1 : Fin 2) = 1 := by
    simp [Blocks.Spec.outD, Spec.blocks, Blocks.Spec.mk', S, expansion]
  norm_num only [Fin.val_one, Nat.reduceMod] at hin hout
  have hdot : canonicalDot S (expansionRegular d hd) (1 : Fin 2) = (d : ℝ) • X 0 := by
    have he : (⟨1, show 1 < 2 by decide⟩ : Fin 2) = 1 := by decide
    have h := canonicalDot_one_opposite (K := 2) S (expansionRegular d hd) (by omega) hc (expansion_input_gram d hd)
    rw [he] at h
    rw [h]
    change ((S.blocks.inD 1 : ℝ) / S.blocks.outD 1) • (B (H 0) (X 1)) • X 0 = _
    rw [hin, hout]
    norm_num only [Nat.cast_one, Fin.val_one, Nat.reduceMod, div_one]
    have hX : X 1 = H 0 := expansion_input_one d hd
    have hB : B (H 0) (H 0) = 1 := expansion_hat_gram d hd
    rw [hX, hB, one_smul]
  change (canonicalDot S (expansionRegular d hd) (1 : Fin 2) :
    (Fin (2 * (d * d)) → ℝ) → ℝ) ξ = _
  rw [hdot]
  change (d : ℝ) * (X 0 : (Fin (2 * (d * d)) → ℝ) → ℝ) ξ = _
  have hX : (X 0 : (Fin (2 * (d * d)) → ℝ) → ℝ) ξ = 1 := expansion_input_zero d hd ξ
  rw [hX, mul_one]

/-- The explicit ZDot formula is rho times the original scalar input, which here is one. -/
theorem expansion_canonicalDot_eq_input (ξ : Fin (2 * (d * d)) → ℝ) :
    (canonicalDot (expansion d hd) (expansionRegular d hd) (1 : Fin 2) :
      (Fin (2 * (d * d)) → ℝ) → ℝ) ξ =
      (d : ℝ) * (regressionInput (expansion d hd) (expansionRegular d hd) 2 0 :
        (Fin (2 * (d * d)) → ℝ) → ℝ) ξ := by
  rw [expansion_canonicalDot, expansion_input_zero, mul_one]

/-- Mean of the identified scalar law, computed from its Gaussian hat and explicit correction. -/
theorem expansion_canonical_mean :
    (∫ ξ, canonicalClassRow (expansion d hd) (expansionRegular d hd) 2 false ξ (1 : Fin 2)
      ∂stdPi (2 * (d * d))) = (d : ℝ) := by
  have he (ξ : Fin (2 * (d * d)) → ℝ) :
      canonicalClassRow (expansion d hd) (expansionRegular d hd) 2 false ξ (1 : Fin 2) =
        blockHat (expansion d hd) (1 : Fin 2) ⟨0, hd⟩ ξ + (d : ℝ) := by
    unfold canonicalClassRow canonicalRow
    have hc : (expansion d hd).outputClass (1 : Fin 2) = false := by simp [Spec.outputClass, expansion]
    rw [hc, if_pos rfl, expansion_canonicalDot]
  simp_rw [he]
  have hi : Integrable (blockHat (expansion d hd) (1 : Fin 2) ⟨0, hd⟩) (stdPi (2 * (d * d))) := by
    unfold blockHat
    apply integrable_finsetSum
    intro b _
    simpa only [mul_one] using integrable_mul_plx
      (squareHat_pl (expansion d hd) (1 : Fin 2) ⟨0, hd⟩ b) (plx_const 1)
  rw [integral_add hi (integrable_const _), integral_blockHat]
  simp

/-- The empirical transpose mean tends to rho, by the canonical master theorem. -/
theorem expansion_canonical_master :
    CvP (fun m => (denseLaw (expansion d hd).blocks m).map (classRows (expansion d hd) m 2 false))
      (fun m x => (∑ q : Fin (m * (expansion d hd).size false), x q (1 : Fin 2)) /
        (m * (expansion d hd).size false : ℕ)) (d : ℝ) := by
  have h := netsor_master_vardim_commensurate (expansion d hd)
    (expansion_jointPL d hd).1 (expansion_jointPL d hd).2 (expansion_momentFree d hd)
    2 false (fun r => r (1 : Fin 2)) (PLx.coord 1)
  rw [expansion_canonical_mean] at h
  exact h

/-- The d -> 4d -> d expansion has a nonzero transpose correction equal to four. -/
theorem four_expansion_canonicalDot (ξ : Fin 32 → ℝ) :
    (canonicalDot (expansion 4 (by decide)) (expansionRegular 4 (by decide)) (1 : Fin 2) :
      (Fin 32 → ℝ) → ℝ) ξ = 4 := expansion_canonicalDot 4 (by decide) ξ

#print axioms canonicalDot_one_opposite
#print axioms expansion_canonicalDot
#print axioms expansion_canonicalDot_eq_input
#print axioms expansion_canonical_mean
#print axioms expansion_canonical_master
#print axioms four_expansion_canonicalDot

end TensorEngine.Blocks.CDC
