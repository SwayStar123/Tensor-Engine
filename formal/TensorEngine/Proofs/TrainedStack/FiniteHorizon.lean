import Mathlib.Analysis.Normed.Operator.Basic

namespace TensorEngine.Rules.TrainedDeep

section Block

variable {E : Type} [SeminormedAddCommGroup E] [NormedSpace ℝ E]

def fhBlock (φ : E → E) (A Γ B : E →L[ℝ] E) (x : E) : E := B (φ (A (Γ x)))

def finiteF (ρ K g0 uW ug : ℝ) : ℝ := ρ * (K + uW) ^ 2 * (g0 + ug)

def finiteU (ρ K g0 uW ug : ℝ) : ℝ :=
  ρ * (uW * (2 * K + uW) * (g0 + ug) + K ^ 2 * ug)

/-- A finite-horizon bound for a learned-gain block.  All map bounds are induced operator-norm
    bounds; in particular they are neither entrywise nor Frobenius norms. -/
theorem finite_block_bounds (φ : E → E) (A0 At Γ0 Γt B0 Bt : E →L[ℝ] E)
    (ρ K g0 uW ug rL : ℝ) (hρ : 0 ≤ ρ) (hK : 0 ≤ K) (hg0 : 0 ≤ g0)
    (huW : 0 ≤ uW) (hug : 0 ≤ ug) (hr : 0 ≤ rL) (hr1 : rL ≤ 1)
    (hφ0 : φ 0 = 0) (hφ : ∀ x y, ‖φ x - φ y‖ ≤ ρ * ‖x - y‖)
    (hA0 : ‖A0‖ ≤ K) (hB0 : ‖B0‖ ≤ K) (hΓ0 : ‖Γ0‖ ≤ g0)
    (hdA : ‖At - A0‖ ≤ uW * rL) (hdB : ‖Bt - B0‖ ≤ uW * rL)
    (hdΓ : ‖Γt - Γ0‖ ≤ ug * rL) (x : E) (hx : ‖x‖ ≤ 1) :
    ‖fhBlock φ At Γt Bt x‖ ≤ finiteF ρ K g0 uW ug ∧
    ‖fhBlock φ At Γt Bt x - fhBlock φ A0 Γ0 B0 x‖ ≤ finiteU ρ K g0 uW ug * rL := by
  have hAt : ‖At‖ ≤ K + uW := calc
    ‖At‖ ≤ ‖At - A0‖ + ‖A0‖ := by simpa using norm_add_le (At - A0) A0
    _ ≤ uW * rL + K := add_le_add hdA hA0
    _ ≤ K + uW := by nlinarith
  have hBt : ‖Bt‖ ≤ K + uW := calc
    ‖Bt‖ ≤ ‖Bt - B0‖ + ‖B0‖ := by simpa using norm_add_le (Bt - B0) B0
    _ ≤ uW * rL + K := add_le_add hdB hB0
    _ ≤ K + uW := by nlinarith
  have hΓt : ‖Γt‖ ≤ g0 + ug := calc
    ‖Γt‖ ≤ ‖Γt - Γ0‖ + ‖Γ0‖ := by simpa using norm_add_le (Γt - Γ0) Γ0
    _ ≤ ug * rL + g0 := add_le_add hdΓ hΓ0
    _ ≤ g0 + ug := by nlinarith
  have phi_bound (z : E) : ‖φ z‖ ≤ ρ * ‖z‖ := by simpa [hφ0] using hφ z 0
  have hΓx : ‖Γt x‖ ≤ (g0 + ug) * 1 :=
    (Γt.le_opNorm x).trans (mul_le_mul hΓt hx (norm_nonneg _) (by positivity))
  have hAx : ‖At (Γt x)‖ ≤ (K + uW) * ((g0 + ug) * 1) :=
    (At.le_opNorm _).trans (mul_le_mul hAt hΓx (norm_nonneg _) (by positivity))
  have hphix : ‖φ (At (Γt x))‖ ≤ ρ * ((K + uW) * ((g0 + ug) * 1)) :=
    (phi_bound _).trans (mul_le_mul_of_nonneg_left hAx hρ)
  have hsize : ‖fhBlock φ At Γt Bt x‖ ≤ ρ * (K + uW) ^ 2 * (g0 + ug) := by
    unfold fhBlock
    calc
      ‖Bt (φ (At (Γt x)))‖ ≤ ‖Bt‖ * ‖φ (At (Γt x))‖ := Bt.le_opNorm _
      _ ≤ (K + uW) * (ρ * ((K + uW) * ((g0 + ug) * 1))) := by
        exact mul_le_mul hBt hphix (norm_nonneg _) (by positivity)
      _ = ρ * (K + uW) ^ 2 * (g0 + ug) := by ring
  have hmove : ‖fhBlock φ At Γt Bt x - fhBlock φ A0 Γ0 B0 x‖ ≤
      ρ * (uW * (2 * K + uW) * (g0 + ug) + K ^ 2 * ug) * rL := by
    unfold fhBlock
    rw [show Bt (φ (At (Γt x))) - B0 (φ (A0 (Γ0 x))) =
      (Bt - B0) (φ (At (Γt x))) + B0 (φ (At (Γt x)) - φ (A0 (Γ0 x))) by
        simp only [sub_apply, map_sub]
        abel]
    have hinner : ‖At (Γt x) - A0 (Γ0 x)‖ ≤
        (uW * rL) * ((g0 + ug) * 1) + K * ((ug * rL) * 1) := by
      rw [show At (Γt x) - A0 (Γ0 x) = (At - A0) (Γt x) + A0 ((Γt - Γ0) x) by
        simp only [sub_apply, map_sub]
        abel]
      refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
      · exact ((At - A0).le_opNorm _).trans (mul_le_mul hdA hΓx (norm_nonneg _) (by positivity))
      · refine (A0.le_opNorm _).trans (mul_le_mul hA0 ?_ (norm_nonneg _) hK)
        exact ((Γt - Γ0).le_opNorm _).trans (mul_le_mul hdΓ hx (norm_nonneg _) (by positivity))
    have hphid : ‖φ (At (Γt x)) - φ (A0 (Γ0 x))‖ ≤
        ρ * ((uW * rL) * ((g0 + ug) * 1) + K * ((ug * rL) * 1)) :=
      (hφ _ _).trans (mul_le_mul_of_nonneg_left hinner hρ)
    calc
      _ ≤ ‖(Bt - B0) (φ (At (Γt x)))‖ + ‖B0 (φ (At (Γt x)) - φ (A0 (Γ0 x)))‖ := norm_add_le _ _
      _ ≤ (uW * rL) * (ρ * ((K + uW) * ((g0 + ug) * 1))) +
          K * (ρ * ((uW * rL) * ((g0 + ug) * 1) + K * ((ug * rL) * 1))) := by
        exact add_le_add
          (((Bt - B0).le_opNorm _).trans (mul_le_mul hdB hphix (norm_nonneg _) (by positivity)))
          ((B0.le_opNorm _).trans (mul_le_mul hB0 hphid (norm_nonneg _) hK))
      _ = ρ * (uW * (2 * K + uW) * (g0 + ug) + K ^ 2 * ug) * rL := by ring
  exact ⟨by simpa [finiteF] using hsize, by simpa [finiteU] using hmove⟩

/-- The scalar identity maps give a nondegenerate instance of the block hypotheses. -/
theorem finite_block_witness : fhBlock id (1 : ℝ →L[ℝ] ℝ) (1 : ℝ →L[ℝ] ℝ) (1 : ℝ →L[ℝ] ℝ) 1 = 1 := by
  rfl

/-- At residual exponent alpha = 1, averaging `L` uniformly bounded branches gives a
    depth-independent stream bound and the corresponding pairwise movement bound. -/
theorem finite_stream_bounds (L : ℕ) (hL : 0 < L) (h0 h0' : E) (f f' : ℕ → E)
    (F ET : ℝ) (hF : 0 ≤ F) (hE : ‖h0' - h0‖ ≤ ET)
    (hf : ∀ l < L, ‖f l‖ ≤ F) (hf' : ∀ l < L, ‖f' l‖ ≤ F) :
    (∀ l ≤ L, ‖h0' + (L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f' j‖ ≤ ‖h0‖ + ET + F) ∧
    (∀ l ≤ L, ‖(h0' + (L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f' j) -
      (h0 + (L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f j)‖ ≤ ET + 2 * F) := by
  have hsum (g : ℕ → E) (hg : ∀ j < L, ‖g j‖ ≤ F) (l : ℕ) (hl : l ≤ L) :
      ‖(L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, g j‖ ≤ F := by
    rw [norm_smul, Real.norm_eq_abs, abs_inv, abs_of_pos (by exact_mod_cast hL)]
    calc
      (L : ℝ)⁻¹ * ‖∑ j ∈ Finset.range l, g j‖ ≤ (L : ℝ)⁻¹ * ∑ j ∈ Finset.range l, ‖g j‖ := by
        gcongr
        exact norm_sum_le _ _
      _ ≤ (L : ℝ)⁻¹ * (l * F) := by
        gcongr
        simpa using Finset.sum_le_sum fun j hj => hg j (lt_of_lt_of_le (Finset.mem_range.1 hj) hl)
      _ ≤ F := by
        rw [inv_mul_le_iff₀ (by exact_mod_cast hL)]
        have hl' : (l : ℝ) ≤ L := by exact_mod_cast hl
        nlinarith
  refine ⟨fun l hl => ?_, fun l hl => ?_⟩
  · calc
      _ ≤ ‖h0'‖ + ‖(L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f' j‖ := norm_add_le _ _
      _ ≤ (‖h0‖ + ET) + F := by
        gcongr
        exact (norm_le_norm_add_norm_sub' h0' h0).trans (add_le_add le_rfl hE)
        exact hsum f' hf' l hl
      _ = ‖h0‖ + ET + F := by ring
  · rw [show (h0' + (L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f' j) -
        (h0 + (L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f j) =
        (h0' - h0) + ((L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f' j) -
          ((L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f j) by abel]
    calc
      _ ≤ ‖h0' - h0‖ + ‖(L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f' j‖ +
          ‖(L : ℝ)⁻¹ • ∑ j ∈ Finset.range l, f j‖ := by
        exact (norm_sub_le _ _).trans (add_le_add (norm_add_le _ _) le_rfl)
      _ ≤ ET + F + F := add_le_add (add_le_add hE (hsum f' hf' l hl)) (hsum f hf l hl)
      _ = ET + 2 * F := by ring

end Block

end TensorEngine.Rules.TrainedDeep
