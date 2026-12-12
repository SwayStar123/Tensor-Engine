import TensorEngine.Proofs.RankFree.LipDeterministic
import TensorEngine.Proofs.RankFree.LipGaussian

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

private def permSeed {M n : ℕ} (π : Equiv.Perm (Fin n)) :
    (Draw M n) ≃ᵐ (Draw M n) :=
  MeasurableEquiv.piCongrLeft (fun _ : Idx M n => ℝ)
    ((Equiv.prodCongr (Equiv.refl (Fin M)) (Equiv.prodCongr π π)).symm)

private lemma permSeed_eq {M n : ℕ} (π : Equiv.Perm (Fin n)) (W : Draw M n) :
    permSeed π W = ClipMom.permW π W := by
  funext x
  rcases x with ⟨m, i, j⟩
  let e := Equiv.prodCongr (Equiv.refl (Fin M)) (Equiv.prodCongr π π)
  have he := MeasurableEquiv.piCongrLeft_apply_apply e.symm
    (β := fun _ : Idx M n => ℝ) W (e (m, i, j))
  have himage : e (m, i, j) = (m, π i, π j) := by
    simp [e, Equiv.prodCongr_apply]
  rw [Equiv.symm_apply_apply, himage] at he
  exact he

private lemma permSeed_law {M n : ℕ} (π : Equiv.Perm (Fin n)) :
    (matsLaw M n).map (permSeed π) = matsLaw M n :=
  (measurePreserving_piCongrLeft (α := fun _ : Idx M n => ℝ) (fun _ => gaussianReal 0 1)
    ((Equiv.prodCongr (Equiv.refl (Fin M)) (Equiv.prodCongr π π)).symm)).map_eq

lemma measurableSet_opEvent (M n : ℕ) : MeasurableSet (opEvent M n) := by
  apply IsClosed.measurableSet
  simp only [opEvent, Stab.OpNormLe, Set.ofPred_forall]
  exact isClosed_iInter fun _ => isClosed_iInter fun _ => isClosed_le (by fun_prop) continuous_const

private lemma opEvent_perm {M n : ℕ} (π : Equiv.Perm (Fin n)) (W : Draw M n) :
    ClipMom.permW π W ∈ opEvent M n ↔ W ∈ opEvent M n := by
  have step (π : Equiv.Perm (Fin n)) (U : Draw M n) (hU : U ∈ opEvent M n) :
      ClipMom.permW π U ∈ opEvent M n := by
    intro m v
    let f (i j : Fin n) := U (m, i, j) / √(n : ℝ)
    let z (i : Fin n) := v (π.symm i)
    have he (i : Fin n) : (∑ j, f (π i) (π j) * v j) = ∑ j, f (π i) j * z j := by
      symm
      simpa only [z, Equiv.symm_apply_apply] using
        (Equiv.sum_comp π (fun j => f (π i) j * z j)).symm
    have hz : ∑ j, z j ^ 2 = ∑ j, v j ^ 2 :=
      Equiv.sum_comp π.symm (fun j : Fin n => v j ^ 2)
    change (∑ i, (∑ j, f (π i) (π j) * v j) ^ 2) ≤ 8 ^ 2 * ∑ i, v i ^ 2
    simp only [he]
    rw [Equiv.sum_comp π (fun i => (∑ j, f i j * z j) ^ 2), ← hz]
    exact hU m z
  refine ⟨fun h => ?_, step π W⟩
  have h' := step π.symm _ h
  have he : ClipMom.permW π.symm (ClipMom.permW π W) = W := by
    funext ⟨m, i, j⟩
    simp [ClipMom.permW]
  rwa [he] at h'

variable {M K L n k : ℕ} (P : Program M K L)

lemma fixedCol_perm (a : Row L) (W : Draw M n) (π : Equiv.Perm (Fin n)) :
    GenX.colOf (P.fixedRows a (k + 1) n (ClipMom.permW π W)) k =
      fun i => GenX.colOf (P.fixedRows a (k + 1) n W) k (π i) := by
  have hX : ClipMom.Equivariant (P.atParams a) := fun _ _ _ _ => rfl
  funext i
  simp only [Program.fixedRows, ClipMom.gvarsT_perm hX, GenX.colOf,
    dite_eq_left (Nat.lt_succ_self k)]

/-- Exchangeability turns an energy cap into an integral bound for each coordinate on the event. -/
lemma coordinate_energy_on_op {B : ℝ} (a : Row L) (hn : 0 < n)
    (hB : 0 ≤ B)
    (he : ∀ W ∈ opEvent M n, euclid (GenX.colOf (P.fixedRows a (k + 1) n W) k) ≤ B * √(n : ℝ))
    (hm : ∀ i : Fin n, Integrable ((opEvent M n).indicator
      (fun W => (GenX.colOf (P.fixedRows a (k + 1) n W) k i) ^ 2)) (matsLaw M n))
    (i : Fin n) :
    (∫ W, (opEvent M n).indicator
      (fun W => (GenX.colOf (P.fixedRows a (k + 1) n W) k i) ^ 2) W ∂matsLaw M n) ≤ B ^ 2 := by
  let Y (W : Draw M n) := GenX.colOf (P.fixedRows a (k + 1) n W) k
  let f (i : Fin n) := (opEvent M n).indicator (fun W => (Y W i) ^ 2)
  have heq (j : Fin n) : ∫ W, f j W ∂matsLaw M n = ∫ W, f i W ∂matsLaw M n := by
    let π := Equiv.swap j i
    have hh (W : Draw M n) : f j (permSeed π W) = f i W := by
      rw [permSeed_eq]
      by_cases hw : W ∈ opEvent M n
      · have hw' := (opEvent_perm π W).2 hw
        simp only [f, Set.indicator_of_mem hw, Set.indicator_of_mem hw', Y,
          fixedCol_perm P, π, Equiv.swap_apply_left]
      · have hw' := fun h => hw ((opEvent_perm π W).1 h)
        simp only [f, Set.indicator_of_notMem hw, Set.indicator_of_notMem hw']
    calc
      _ = ∫ W, f j W ∂(matsLaw M n).map (permSeed π) := by rw [permSeed_law]
      _ = _ := by rw [integral_map_equiv]; simp only [hh]
  have hsum (W : Draw M n) : ∑ j, f j W ≤ (n : ℝ) * B ^ 2 := by
    by_cases hw : W ∈ opEvent M n
    · have hP := pow_le_pow_left₀ (Real.sqrt_nonneg _) (he W hw) 2
      change euclid (Y W) ^ 2 ≤ (B * √(n : ℝ)) ^ 2 at hP
      rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg n), euclid_eq_vn, ClipMom.vn_sq] at hP
      simpa only [f, Y, Set.indicator_of_mem hw, mul_comm ((n : ℝ))] using hP
    · simp only [f, Set.indicator_of_notMem hw, sum_const_zero]
      positivity
  have hL := integral_mono (integrable_finsetSum _ fun j _ => hm j) (integrable_const _) hsum
  rw [integral_finsetSum _ (fun j _ => hm j), sum_congr rfl (fun j _ => heq j)] at hL
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, integral_const, probReal_univ, one_smul] at hL
  exact le_of_mul_le_mul_left hL (Nat.cast_pos.mpr hn)

end TensorEngine.Programs.RankFree
