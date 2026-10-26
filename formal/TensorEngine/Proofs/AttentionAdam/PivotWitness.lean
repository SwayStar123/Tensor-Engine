/- A witness for the step-1 W_O pivot of the attention Adam program with one position (S = 1).

   With S = 1 the limit step-1 input of W_O is A_1 = P_1 (V_0 − η G(κ v̂_0)) (`inp_fo1_one`), v̂_0 the Gaussian G-var of the
   transposed use of W_O at step 0, κ = P_00 ℓ'(f_0) ≠ 0 and G(a) = E[ψ(a H) H] with Adam's first step
   ψ(g) = g/(|g| + ε) (`adS_one`). G(0) = 0 < G(a) for a > 0, so A_1 depends on v̂_0, a coordinate after every earlier
   use of its class (`pivot_fo1`, via `GenX.pivot_ne_of_dep`). -/
import TensorEngine.Proofs.AttentionAdam.StepOne

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

variable {d : ℕ}

/-- Adam's first step from zero moments is g/(|g| + ε). -/
lemma adS_one (a : AdamMlp.Cfg) (hβ₁ : a.β₁ ≠ 1) (hβ₂ : a.β₂ ≠ 1) (g : Fin 1 → ℝ) :
    AdamMlp.adS a g = g 0 / (|g 0| + a.ε) := by
  have h1 : 1 - a.β₁ ≠ 0 := sub_ne_zero.2 (Ne.symm hβ₁)
  have h2 : 1 - a.β₂ ≠ 0 := sub_ne_zero.2 (Ne.symm hβ₂)
  simp only [AdamMlp.adS, Training.adamUpd, AdamMlp.ema, Fin.sum_univ_one, Fin.val_zero, Nat.sub_self, pow_zero,
    mul_one, pow_one]
  rw [mul_div_cancel_left₀ _ h1, mul_div_cancel_left₀ _ h2, Real.sqrt_mul_self_eq_abs]

variable {c : Cfg 1 d} {T : ℕ}

/-- G(a) = E[ψ(a H) H] at one position. -/
lemma Ostar_fwd_one (a : ℝ) : Ostar c T (.fwd 2 0) 1 (fun _ => a) =
    ∫ ξ, AdamMlp.adS c.adam (fun _ : Fin 1 => a * hTok c T 0 ξ) * hTok c T 0 ξ ∂(stdPi (K 1 d T)) := by
  simp only [Ostar_fwd, Fin.sum_univ_one]

/-- G(a) > 0 for a > 0. -/
lemma Ostar_fwd_pos (hc : Reg c) (hβ₁ : c.adam.β₁ ≠ 1) (hx : c.x 0 ≠ 0) {a : ℝ} (ha : 0 < a) :
    0 < Ostar c T (.fwd 2 0) 1 (fun _ => a) := by
  rw [Ostar_fwd_one]
  have hβ₂ : c.adam.β₂ ≠ 1 := hc.β₂lt.ne
  obtain ⟨L, hL⟩ := adS_pl hc 1
  have hG : Plx fun ξ => AdamMlp.adS c.adam (fun _ : Fin 1 => a * hTok c T 0 ξ) :=
    LocPL.comp_pl hL (F := fun _ _ ξ => a * hTok c T 0 ξ) fun _ => (plx_const _).mul (plx_hTok c T 0)
  have hnn : ∀ ξ, 0 ≤ AdamMlp.adS c.adam (fun _ : Fin 1 => a * hTok c T 0 ξ) * hTok c T 0 ξ := fun ξ => by
    rw [adS_one _ hβ₁ hβ₂, div_mul_eq_mul_div, mul_assoc]
    exact div_nonneg (mul_nonneg ha.le (mul_self_nonneg _)) (add_nonneg (abs_nonneg _) hc.εpos.le)
  -- at the row ξ_(emb b) = x_b the token is ‖x‖² > 0
  set ξ₀ : Fin (K 1 d T) → ℝ := fun j => ∑ b, if (j : ℕ) = idx (.emb b : Slot 1 d) then c.x 0 b else 0
  have hξ₀ : hTok c T 0 ξ₀ = ∑ b, c.x 0 b * c.x 0 b := by
    refine sum_congr rfl fun b _ => ?_
    congr 1
    simp only [ξ₀]
    rw [sum_eq_single b (fun b' _ hb' => ite_eq_right_iff.2 fun h => (hb' (by
      have := idx_inj h; simp only [Slot.emb.injEq] at this; exact this.symm)).elim) (by simp)]
    simp
  have hpos : 0 < hTok c T 0 ξ₀ := by
    rw [hξ₀]
    obtain ⟨b, hb⟩ := Function.ne_iff.1 hx
    exact sum_pos' (fun b _ => mul_self_nonneg _) ⟨b, mem_univ _, mul_self_pos.2 hb⟩
  have hne : AdamMlp.adS c.adam (fun _ : Fin 1 => a * hTok c T 0 ξ₀) * hTok c T 0 ξ₀ ≠ 0 := by
    rw [adS_one _ hβ₁ hβ₂]
    have := hc.εpos
    exact mul_ne_zero (div_ne_zero (mul_pos ha hpos).ne' (by positivity)) hpos.ne'
  have := isOpenPosMeasure_stdPi (K 1 d T)
  obtain ⟨_, _, hpl⟩ := (hG.mul (plx_hTok c T 0)).pl
  exact integral_pos_of_integrable_nonneg_nonzero hpl.continuous (integrable_mul_plx hG (plx_hTok c T 0)) hnn hne

lemma Ostar_fwd_zero (hc : Reg c) (hβ₁ : c.adam.β₁ ≠ 1) : Ostar c T (.fwd 2 0) 1 (fun _ => 0) = 0 := by
  rw [Ostar_fwd_one]
  simp [adS_one _ hβ₁ hc.β₂lt.ne]

variable (c T) in
/-- **The step-1 limit input of W_O at one position**: A_1 = P_1 (V_0 − η G(κ v̂_0)). -/
lemma inp_fo1_one {u : ℕ} (hs : idx (.fo 1 0 : Slot 1 d) ≤ u) (ξ : Fin u → ℝ) :
    GenX.inpM (fun _ => 1) (idealPhi c (Ostar c T)) (pTh c T u) u (idx (.fo 1 0 : Slot 1 d))
        (GenX.zG (aMat 1 d T) (aTr 1 d) (fun _ => 1) (idealPhi c (Ostar c T)) u (pTh c T u) ξ)
      = causalSoftmaxRow 0 (fun k => pMom c T u (idx (.sc 1 0 k : Slot 1 d))) 0
        * (pRow c T u ξ (idx (.fw 2 0 : Slot 1 d))
          - c.adam.η * Ostar c T (.fwd 2 0) 1 (fun _ => kap c T u 0 * pRow c T u ξ (idx (.bo 0 : Slot 1 d)))) := by
  rw [inp_fo1 c T 0 hs, Fin.sum_univ_one]
  congr 4
  funext k
  rw [Subsingleton.elim (unflat k).2 0]

/-- **The step-1 forward pivot of W_O is nonzero at one position** (S = 1, T ≥ 1) when ℓ' never vanishes, η ≠ 0
    and β₁ ≠ 1. -/
theorem pivot_fo1 (hc : Reg c) (hx : LinearIndependent ℝ c.x) (hη : c.adam.η ≠ 0) (hβ₁ : c.adam.β₁ ≠ 1)
    (hdl : ∀ f, c.dl 0 f ≠ 0) (hT : 1 ≤ T) : pPiv c T (idx (.fo 1 0 : Slot 1 d)) := by
  have hφ := jointPL_idealPhi hc (outerPL_star T hc)
  have hu : idx (.fo 1 0 : Slot 1 d) < K 1 d T := idx_lt_base_of (by simp only [Slot.major]; omega)
  have hju : idx (.bo 0 : Slot 1 d) < idx (.fo 1 0 : Slot 1 d) := idx_lt_idx (by simp [Slot.major])
  -- the only earlier use of the class is the step-0 forward use
  have hcls : ∀ s < idx (.fo 1 0 : Slot 1 d), cls (aMat 1 d T) (aTr 1 d) s
      = cls (aMat 1 d T) (aTr 1 d) (idx (.fo 1 0 : Slot 1 d)) → s = idx (.fo 0 0 : Slot 1 d) := by
    intro s hs h
    obtain ⟨t', r, rfl, h1 | ⟨-, hr⟩⟩ := cls_fo hu hs h
    · rw [Subsingleton.elim r 0, show t' = 0 by omega]
    · exact absurd hr (Fin.not_lt_zero _)
  refine GenX.pivot_ne_of_dep _ _ _ _ hφ hu hju (fun s hs h => ?_) (fun s hs h => ?_) ?_
  · obtain rfl := hcls s hs h
    rw [stage_piv hφ hs]
    exact pivot_fo_init T hc hx 0
  · rw [hcls s hs h]
    exact idx_lt_idx (by simp [Slot.major])
  -- moving the coordinate of v̂_0 from κ⁻¹-scaled 0 to κ changes A_1 by −η P_1 G(κ²)
  set j : Fin (idx (.fo 1 0 : Slot 1 d)) := ⟨_, hju⟩
  set L := GenX.pg (pTh c T (idx (.fo 1 0 : Slot 1 d))) 0 j j
  have hL : L ≠ 0 := slope_ne hφ hju (pivot_bo0 T hc (by omega))
  set κ := kap c T (idx (.fo 1 0 : Slot 1 d)) 0
  have hκ : κ ≠ 0 := by
    simp only [κ, kap, Fin.sum_univ_one]
    exact mul_ne_zero (softmax_diag_pos _ _).ne' (hdl _)
  set z₀ : Fin (idx (.fo 1 0 : Slot 1 d)) → ℝ := 0
  set x₁ := -pRow c T _ z₀ j / L
  set ξ := Function.update z₀ j x₁
  refine ⟨ξ, x₁ + κ / L, ?_⟩
  have h0 : pRow c T _ ξ j = 0 := by
    rw [row_update_self, show z₀ j = 0 from rfl, sub_zero]
    have : L * x₁ = -pRow c T _ z₀ j := mul_div_cancel₀ _ hL
    rw [this, add_neg_cancel]
  have h1 : pRow c T _ (Function.update ξ j (x₁ + κ / L)) j = κ := by
    rw [row_update_self, h0]
    change 0 + L * (x₁ + κ / L - Function.update z₀ j x₁ j) = κ
    rw [Function.update_self]
    field_simp
    ring
  rw [inp_fo1_one c T le_rfl, inp_fo1_one c T le_rfl, row_update_lt ξ j _ (i := idx (.fw 2 0 : Slot 1 d))
    (idx_lt_idx (by simp [Slot.major])), h1, h0, mul_zero, Ostar_fwd_zero hc hβ₁, mul_zero]
  intro h
  have hpos := Ostar_fwd_pos (T := T) hc hβ₁ (hx.ne_zero 0) (mul_self_pos.2 hκ)
  have := mul_left_cancel₀ (softmax_diag_pos _ _).ne' h
  simp only [sub_zero, sub_eq_self, mul_eq_zero, hη, false_or] at this
  exact hpos.ne' this

end TensorEngine.Programs.AttentionAdam.Prog
