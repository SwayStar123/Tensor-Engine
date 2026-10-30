/- Rectangular-class Ż: the coherent gain. The per-channel Gram-Schmidt directions of one class are orthonormal or zero
   (`bDir_orth0`, no pivot hypothesis), so the second moment of the Ż term Σ_t bZdotC_t D_t of channel a is the sum of
   the squared coefficients over the directions with a nonzero pivot (`integral_sq_dir`); the Bessel bound of
   `rect_zdot_bessel` then gives the gain at fixed block sizes (`rect_zdot_gain`). -/
import TensorEngine.Proofs.Blocks.RectZdot.Coef

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

variable {D : ℕ} (S : Spec D)

/-! ### Orthonormality or zero within a class -/

/-- The per-channel directions of two uses of one class: 1 on the diagonal at a nonzero pivot, 0 otherwise. -/
lemma bDir_orth0 (hPL : BlockPL S) (K : ℕ) (b : Fin D) {t u : ℕ} (htu : cls S.mat S.tr t = cls S.mat S.tr u) :
    ∫ ξ, bDir S K b ξ t * bDir S K b ξ u ∂(stdPi (K * (D * D)))
      = if t = u ∧ bChol S K b t t ≠ 0 then 1 else 0 := by
  let D' : ℕ → plSub (K * (D * D)) := fun s =>
    gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) s
  have hD : ∀ s < t + u + 1, cls S.mat S.tr s = cls S.mat S.tr u →
      D' s = (cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s s)⁻¹ •
        (bInpPL S hPL K s b - ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t • D' t else 0 :
            plSub (K * (D * D)))) := by
    intro s _ _
    show gsVec _ _ _ _ s = _
    rw [gsVec_eq]
    have hsum : (∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t •
            gsVec (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) (cls S.mat S.tr s) t else 0 :
              plSub (K * (D * D))))
        = ∑ t : Fin s, (if cls S.mat S.tr t = cls S.mat S.tr s then
          cholRec (cls S.mat S.tr) (gramB (l2Form (K * (D * D))) (bInpPL S hPL K · b)) s t • D' t else 0 :
            plSub (K * (D * D))) := by
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs with h
      · simp only [D']
        rw [h]
      · rfl
    rw [hsum]
  have h := gs_orth_class (l2Form (K * (D * D))) (cls S.mat S.tr) (bInpPL S hPL K · b) l2Form_symm l2Form_nonneg D'
    hD t (by omega) htu u (by omega) rfl
  rw [l2Form_apply] at h
  have e : ∫ ξ, bDir S K b ξ t * bDir S K b ξ u ∂(stdPi (K * (D * D)))
      = ∫ ξ, (D' t : (Fin (K * (D * D)) → ℝ) → ℝ) ξ * (D' u : (Fin (K * (D * D)) → ℝ) → ℝ) ξ ∂(stdPi (K * (D * D))) := by
    congr 1
    funext ξ
    rw [gsVec_bDir S hPL K b t ξ, gsVec_bDir S hPL K b u ξ]
  rw [e]
  exact h

/-- The second moment of a combination of the directions of one class: the sum of the squared weights over the nonzero
    pivots. -/
lemma integral_sq_dir (hPL : BlockPL S) (K : ℕ) (b : Fin D) {k : ℕ} (v : Fin k → ℝ) (c : Fin (2 * S.M))
    (hv : ∀ t : Fin k, v t ≠ 0 → cls S.mat S.tr t = c) :
    ∫ ξ, (∑ t : Fin k, v t * bDir S K b ξ t) ^ 2 ∂(stdPi (K * (D * D)))
      = ∑ t : Fin k, if bChol S K b t t ≠ 0 then v t ^ 2 else 0 := by
  have hint : ∀ t u : Fin k, Integrable (fun ξ => bDir S K b ξ t * bDir S K b ξ u) (stdPi (K * (D * D))) :=
    fun t u => integrable_mul_plx (plx_bDir S hPL K b t) (plx_bDir S hPL K b u)
  have hsq : ∀ ξ : Fin (K * (D * D)) → ℝ, (∑ t : Fin k, v t * bDir S K b ξ t) ^ 2
      = ∑ t : Fin k, ∑ u : Fin k, v t * v u * (bDir S K b ξ t * bDir S K b ξ u) := fun ξ => by
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun u _ => by ring
  simp only [hsq]
  rw [integral_finsetSum _ fun t _ => integrable_finsetSum _ fun u _ => (hint t u).const_mul _]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [integral_finsetSum _ fun u _ => (hint t u).const_mul _]
  have hterm : ∀ u : Fin k, ∫ ξ, v t * v u * (bDir S K b ξ t * bDir S K b ξ u) ∂(stdPi (K * (D * D)))
      = v t * v u * if t = u ∧ bChol S K b t t ≠ 0 then 1 else 0 := by
    intro u
    rw [integral_const_mul]
    by_cases h : v t * v u = 0
    · simp [h]
    · have ht : v t ≠ 0 := left_ne_zero_of_mul h
      have hu : v u ≠ 0 := right_ne_zero_of_mul h
      rw [bDir_orth0 S hPL K b ((hv t ht).trans (hv u hu).symm)]
      simp only [Fin.val_inj]
  simp only [hterm]
  rw [Finset.sum_eq_single t]
  · by_cases hp : bChol S K b t t ≠ 0 <;> simp [hp, sq]
  · intro u _ hut
    have : ¬ t = u := fun h => hut h.symm
    simp [this]
  · simp

/-! ### The coherent gain -/

/-- **The coherent gain at a fixed ratio** (no nondegeneracy). The Ż term's second moment is the squared block
    coefficients over the uses with a nonzero channel pivot, and per channel at most (inD / dI w) (inD / outD) times
    the built part's: κ² n_in (n_in / n_out) for the op's factor κ = 1/√(m dI w) and fans at every width m. A statement
    at fixed block sizes, not an exponent for fans growing at different rates (`propagation_split`). -/
theorem rect_zdot_gain (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) :
    ∑ a : Fin (S.outD k), ∫ ξ, bZdot S K k (S.chO k a) ξ ^ 2 ∂(stdPi (K * (D * D)))
        = ∑ a : Fin (S.outD k), ∑ t : Fin k,
            (if OppUse S t k ∧ bChol S K (S.chO k a) t t ≠ 0 then bZdotC S K k t (S.chO k a) ^ 2 else 0) ∧
    (∑ a : Fin (S.outD k), ∫ ξ, bZdot S K k (S.chO k a) ξ ^ 2 ∂(stdPi (K * (D * D)))) / S.outD k
      ≤ (S.inD k : ℝ) / S.dI (S.mat k) * ((S.inD k : ℝ) / S.outD k)
        * ((∑ b : Fin (S.inD k), bBuilt S K k (S.chI k b)) / S.inD k) := by
  have heq : ∑ a : Fin (S.outD k), ∫ ξ, bZdot S K k (S.chO k a) ξ ^ 2 ∂(stdPi (K * (D * D)))
      = ∑ a : Fin (S.outD k), ∑ t : Fin k,
          (if OppUse S t k ∧ bChol S K (S.chO k a) t t ≠ 0 then bZdotC S K k t (S.chO k a) ^ 2 else 0) := by
    refine Finset.sum_congr rfl fun a _ => ?_
    have h1 : ∀ ξ, bZdot S K k (S.chO k a) ξ ^ 2 = (∑ t : Fin k,
        (if OppUse S t k then bZdotC S K k t (S.chO k a) else 0) * bDir S K (S.chO k a) ξ t) ^ 2 := fun ξ => by
      rw [(rect_zdot_coef S hPL hlab hk a).1 ξ]
      congr 1
      exact Finset.sum_congr rfl fun t _ => by split_ifs <;> simp
    simp only [h1]
    rw [integral_sq_dir S hPL K (S.chO k a) _ (oppClass S.mat S.tr k)]
    · refine Finset.sum_congr rfl fun t _ => ?_
      by_cases ho : OppUse S t k <;> by_cases hp : bChol S K (S.chO k a) t t ≠ 0 <;> simp [ho, hp]
    · intro t ht
      by_contra hne
      exact ht (by simp [show ¬ OppUse S t k from hne])
  refine ⟨heq, ?_⟩
  have hb := (rect_zdot_bessel S hPL hlab hk).2
  have hle : ∑ a : Fin (S.outD k), ∫ ξ, bZdot S K k (S.chO k a) ξ ^ 2 ∂(stdPi (K * (D * D)))
      ≤ (S.inD k : ℝ) / S.dI (S.mat k) * ∑ b : Fin (S.inD k), bBuilt S K k (S.chI k b) := by
    refine heq.le.trans (le_trans (Finset.sum_le_sum fun a _ => Finset.sum_le_sum fun t _ => ?_) hb)
    split_ifs with h1 h2 <;> first | exact le_rfl | positivity | exact absurd h1.1 h2
  rcases Nat.eq_zero_or_pos (S.inD k) with h0 | hpos
  · have hz : ∑ b : Fin (S.inD k), bBuilt S K k (S.chI k b) = 0 := by
      simp [h0]
    have hR : (S.inD k : ℝ) / S.dI (S.mat k) * ((S.inD k : ℝ) / S.outD k)
        * ((∑ b : Fin (S.inD k), bBuilt S K k (S.chI k b)) / S.inD k) = 0 := by
      simp [h0]
    rw [hR]
    refine div_nonpos_of_nonpos_of_nonneg ?_ (Nat.cast_nonneg _)
    calc _ ≤ (S.inD k : ℝ) / S.dI (S.mat k) * ∑ b : Fin (S.inD k), bBuilt S K k (S.chI k b) := hle
      _ = 0 := by rw [hz, mul_zero]
  · have hne : (S.inD k : ℝ) ≠ 0 := by positivity
    calc _ ≤ ((S.inD k : ℝ) / S.dI (S.mat k) * ∑ b : Fin (S.inD k), bBuilt S K k (S.chI k b)) / S.outD k :=
          div_le_div_of_nonneg_right hle (Nat.cast_nonneg _)
      _ = _ := by
        field_simp
