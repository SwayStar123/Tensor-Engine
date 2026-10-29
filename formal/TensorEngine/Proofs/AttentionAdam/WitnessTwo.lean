/- A witness of the step-2 determinant with loss at every position.

   The step-0 limit outputs vanish (`momLim_fm0`): f*_0p = E[v_0 Ŷ_0p], and Ŷ_0p reads only the step-0 W_O
   coordinates (`GenX.zG_decomp`: no transposed use precedes it), so the integrand is odd in the readout coordinate.
   On `wit2Cfg` (S = d = 2, standard-basis tokens, ℓ'_0(f) = f − 1, ℓ'_1 ≡ 1) the determinant is
   P_2,11 (f_00 P_1,11 − f_10 P_0,11) and ⟨x_0, k_0⟩ = f_00 − P_0,11 = −P_0,11 at the limit (`wit2_det`,
   `wit2_x0k0`), so f*_10 ≠ 0 (`out10_sign`) and the determinant is nonzero (`wit2_hyps`). -/
import TensorEngine.Proofs.AttentionAdam.OutOne
import TensorEngine.Proofs.AttentionAdam.Relation

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

variable {S d : ℕ} {c : Cfg S d} {T : ℕ}

/-- **The step-0 limit outputs vanish**: f*_0p = E[v_0 Ŷ_0p] = 0. -/
lemma momLim_fm0 (hc : Reg c) (p : Fin S) : momLim c T (.fm 0 p) = 0 := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  have hrd : idx (.rd : Slot S d) < K S d T := idx_lt_base_of (by simp [Slot.major])
  set k := idx (.fo 0 p : Slot S d)
  have hk : k < K S d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  set r0 : Fin (K S d T) := ⟨_, hrd⟩
  have hmat : ∀ s, cls (aMat S d T) (aTr S d) s = cls (aMat S d T) (aTr S d) k → s ≠ idx (.rd : Slot S d) :=
    fun s hs e => by
      have h := congrArg Fin.val ((cls_eq_iff _ _).1 hs).1
      rw [e, aMat_init T (s0 := .rd) rfl, show ((aMat S d T k : Fin _) : ℕ) = 3 by rw [aMat_fo]] at h
      omega
  have heg : ∀ (ξ : Fin (K S d T) → ℝ) (s : ℕ), s ≠ idx (.rd : Slot S d) → eg (flipA {r0} ξ) s = eg ξ s :=
    fun ξ s hs => by
      unfold eg
      split_ifs with h
      · simp only [flipA, mem_singleton, Fin.ext_iff, r0, hs, ↓reduceIte]
      · rfl
  have hopp : ∀ t : Fin k, ¬ cls (aMat S d T) (aTr S d) t = oppClass (aMat S d T) (aTr S d) k := fun t ht => by
    obtain ⟨hm, htr⟩ := (cls_eq_opp_iff _ _).1 ht
    have hm' := congrArg Fin.val hm
    rw [aMat_fo] at hm'
    rcases WO_of_aMat (t.isLt.trans hk) hm' with ⟨t', r, e⟩ | ⟨t', e⟩
    · exact htr (by rw [e, aTr_fo, aTr_fo])
    · have := t.isLt
      rw [e] at this
      exact absurd this (not_lt.2 (idx_lt_idx (by simp only [Slot.major]; omega)).le)
  -- Ŷ_0p does not read the readout coordinate
  have hY : ∀ ξ, pRow c T (K S d T) (flipA {r0} ξ) k = pRow c T (K S d T) ξ k := fun ξ => by
    simp only [eg, hk, ↓reduceDIte]
    rw [GenX.zG_decomp _ _ _ _ _ hφ le_rfl hk, GenX.zG_decomp _ _ _ _ _ hφ le_rfl hk]
    simp only [hopp, ↓reduceIte, sum_const_zero, add_zero]
    congr 1
    · exact sum_congr rfl fun s _ => by
        split_ifs with hs
        · rw [heg ξ s (hmat s hs)]
        · rfl
    · rw [heg ξ k (hmat k rfl)]
  have hint : ∀ ξ, psiSlot c (.fm 0 p) (uStar c T (Ostar c T) ξ) (zStar c T (Ostar c T) ξ)
      = ξ r0 * pRow c T (K S d T) ξ k := fun ξ => by
    simp only [psiSlot, vR, yR, Finset.univ_eq_empty, sum_empty, mul_zero, sub_zero]
    rw [show zStar c T (Ostar c T) ξ (idx (.zf 3 0 p : Slot S d)) = 0 from z_zf0 (c := c) (T := T) _ 3 p, mul_zero, sub_zero]
    rw [show uStar c T (Ostar c T) ξ = pRow c T (K S d T) ξ from rfl, row_init (s0 := .rd) rfl hrd]
  obtain ⟨_, _, hpl⟩ := (plx_pRow hc (T := T) (K S d T) k).pl
  unfold momLim
  simp only [hint]
  refine integral_odd_zero {r0} ((continuous_apply r0).mul hpl.continuous) fun ξ => ?_
  rw [hY]
  simp [flipA]

/-! ### The two-position witness configuration -/

/-- S = d = 2, the standard-basis tokens, ℓ'_0(f) = f − 1 (squared loss with target 1), ℓ'_1 ≡ 1 (linear loss),
    the constants `witAdam`. -/
def wit2Cfg : Cfg 2 2 where
  adam := witAdam
  dl := ![fun f => f - 1, fun _ => 1]
  x := Pi.basisFun ℝ (Fin 2)

lemma wit2_reg : Reg wit2Cfg :=
  ⟨fun p => by
    fin_cases p
    · exact ⟨1, zero_le_one, fun x y => by simp [wit2Cfg]⟩
    · exact ⟨0, le_rfl, fun x y => by simp [wit2Cfg]⟩,
    by norm_num [wit2Cfg, witAdam], by norm_num [wit2Cfg, witAdam], by norm_num [wit2Cfg, witAdam]⟩

lemma attnW_00 (m : ℕ → ℝ) (t : ℕ) : attnW (S := 2) (d := 2) m t (0 : Fin 2) 0 = 1 := by
  have h := causalSoftmaxRow_sum (0 : Fin 2) (fun k => m (idx (.sc t 0 k : Slot 2 2)))
  rw [Fin.sum_univ_two, causalSoftmaxRow_masked (0 : Fin 2) _ (1 : Fin 2) (by decide), add_zero] at h
  exact h

lemma attnW_1 (m : ℕ → ℝ) (t : ℕ) : attnW (S := 2) (d := 2) m t (1 : Fin 2) 0 = 1 - attnW (S := 2) (d := 2) m t 1 1 := by
  have h := causalSoftmaxRow_sum (1 : Fin 2) (fun k => m (idx (.sc t 1 k : Slot 2 2)))
  rw [Fin.sum_univ_two] at h
  unfold attnW
  linarith

lemma wit2_kap (m : ℕ → ℝ) (r : ℕ) :
    kTok wit2Cfg (kapW wit2Cfg m r) = ![m (idx (.fm r 0 : Slot 2 2)) - attnW (S := 2) (d := 2) m r 1 1,
      attnW (S := 2) (d := 2) m r 1 1] := by
  have h01 : attnW (S := 2) (d := 2) m r (0 : Fin 2) 1 = 0 := causalSoftmaxRow_masked _ _ _ (by decide)
  funext b
  fin_cases b <;>
    simp [kTok, kapW, wit2Cfg, Fin.sum_univ_two, attnW_00, attnW_1, h01, Pi.single_apply]

/-- ⟨x_0, k_0⟩ = f_00 − P_0,11 on `wit2Cfg`. -/
lemma wit2_x0k0 (m : ℕ → ℝ) : ∑ b, wit2Cfg.x 0 b * kTok wit2Cfg (kapW wit2Cfg m 0) b
    = m (idx (.fm 0 0 : Slot 2 2)) - attnW (S := 2) (d := 2) m 0 1 1 := by
  rw [wit2_kap]
  simp [wit2Cfg, Pi.single_apply]

/-- The step-2 determinant on `wit2Cfg`: P_2,11 (f_00 P_1,11 − f_10 P_0,11). -/
lemma wit2_det (m : ℕ → ℝ) : detTwo wit2Cfg (by norm_num) m = attnW (S := 2) (d := 2) m 2 1 1
    * (m (idx (.fm 0 0 : Slot 2 2)) * attnW (S := 2) (d := 2) m 1 1 1 - m (idx (.fm 1 0 : Slot 2 2)) * attnW (S := 2) (d := 2) m 0 1 1) := by
  have hw : kTok wit2Cfg (attnW (S := 2) (d := 2) m 2 ⟨1, by norm_num⟩) = ![1 - attnW (S := 2) (d := 2) m 2 1 1, attnW (S := 2) (d := 2) m 2 1 1] := by
    funext b
    fin_cases b <;> simp [kTok, wit2Cfg, attnW_1, Pi.single_apply]
  simp only [detTwo, wit2_kap, hw]
  simp [wit2Cfg, Pi.single_apply]
  ring

/-- **On `wit2Cfg` the step-2 determinant is nonzero**, with β₁ > 0 and ⟨x_0, k_0⟩ ≠ 0. -/
theorem wit2_hyps :
    Reg wit2Cfg ∧ LinearIndependent ℝ wit2Cfg.x ∧ wit2Cfg.adam.η ≠ 0 ∧ 0 ≤ wit2Cfg.adam.β₁ ∧
      wit2Cfg.adam.β₁ < 1 ∧ 0 < wit2Cfg.adam.β₁ ∧
      ∑ b, wit2Cfg.x 0 b * kTok wit2Cfg (kapW wit2Cfg (mStar wit2Cfg 2 (Ostar wit2Cfg 2)) 0) b ≠ 0 ∧
      detTwo wit2Cfg (by norm_num) (mStar wit2Cfg 2 (Ostar wit2Cfg 2)) ≠ 0 := by
  have hm : ∀ r : ℕ, r ≤ 1 → mStar wit2Cfg 2 (Ostar wit2Cfg 2) (idx (.fm r 0 : Slot 2 2)) = momLim wit2Cfg 2 (.fm r 0) :=
    fun r hr => mStar_momLim wit2_reg (idx_lt_base_of (by simp only [Slot.major]; omega))
  have h0 := momLim_fm0 (T := 2) wit2_reg (0 : Fin 2)
  have hP : ∀ t, 0 < attnW (S := 2) (d := 2) (mStar wit2Cfg 2 (Ostar wit2Cfg 2)) t (1 : Fin 2) 1 := fun t =>
    softmax_diag_pos _ _
  have hη : wit2Cfg.adam.η = 1 := by norm_num [wit2Cfg, witAdam]
  have hk : ∑ b, wit2Cfg.x 0 b * kTok wit2Cfg (kapW wit2Cfg (mStar wit2Cfg 2 (Ostar wit2Cfg 2)) 0) b ≠ 0 := by
    rw [wit2_x0k0, hm 0 (by omega), h0, zero_sub, neg_ne_zero]
    exact (hP 0).ne'
  have hf : momLim wit2Cfg 2 (.fm 1 0) ≠ 0 := fun h => (out10_sign (T := 2) wit2_reg
    (Pi.basisFun ℝ (Fin 2)).linearIndependent (by norm_num [wit2Cfg, witAdam]) (by norm_num [wit2Cfg, witAdam])
    (by norm_num) (by rw [hη, one_mul]; exact hk)).ne (by rw [h, mul_zero])
  refine ⟨wit2_reg, (Pi.basisFun ℝ (Fin 2)).linearIndependent, by norm_num [wit2Cfg, witAdam],
    by norm_num [wit2Cfg, witAdam], by norm_num [wit2Cfg, witAdam], by norm_num [wit2Cfg, witAdam], hk, ?_⟩
  rw [wit2_det, hm 0 (by omega), hm 1 le_rfl, h0, zero_mul, zero_sub, mul_neg, neg_ne_zero]
  exact mul_ne_zero (hP 2).ne' (mul_ne_zero hf (hP 0).ne')

end TensorEngine.Programs.AttentionAdam.Prog
