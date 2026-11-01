/- The nonlinearities of the MLP training programs are Lipschitz-stable (`StableLipAt`) at EVERY moment vector, when act,
   act' and ℓ' are Lipschitz and act' is bounded: one μP SGD step (`stableLipAt_mlpPhi`, `stableLipAt_mlpPsi`) and T
   steps (`stableLipAt_tPhi`, `stableLipAt_tPsi`). The inputs are degree 0 and the moments degree 1. -/
import TensorEngine.Proofs.ProgramsAS.StableCalc
import TensorEngine.Proofs.Programs.General.RowBasic
import TensorEngine.Proofs.Programs.General.X.MlpTDefs

noncomputable section

namespace TensorEngine.ProgramsAS

open TensorEngine.Programs (eg eg_lip)
open TensorEngine.Programs.GenX (Lip mlpPhi mlpPsi hbarNew h1F h2F vF d2F tPhi tPsi stepOf posOf bIdx qIdx pIdx
  outIdx fIdx)

/-! ### Building blocks -/

section Blocks

variable {a k : ℕ} {m0 : Fin a → ℝ} {h h' h2 : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} {q : ℕ}

/-- A function of the moments that is Lipschitz at m0. -/
def MomLipAt (g : (Fin a → ℝ) → ℝ) (m0 : Fin a → ℝ) : Prop :=
  ∃ r L : ℝ, 0 < r ∧ ∀ m, ‖m - m0‖ ≤ r → |g m - g m0| ≤ L * ‖m - m0‖

theorem momLipAt_eg (j : ℕ) : MomLipAt (fun m : Fin a → ℝ => eg m j) m0 :=
  ⟨1, 1, one_pos, fun m _ => eg_lip j m m0⟩

theorem momLipAt_lip_eg {g : ℝ → ℝ} (hg : Lip g) (j : ℕ) : MomLipAt (fun m : Fin a → ℝ => g (eg m j)) m0 := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine ⟨1, L, one_pos, fun m _ => ?_⟩
  calc |g (eg m j) - g (eg m0 j)| ≤ L * |eg m j - eg m0 j| := hL _ _
    _ ≤ L * (1 * ‖m - m0‖) := mul_le_mul_of_nonneg_left (eg_lip j m m0) hL0
    _ = L * ‖m - m0‖ := by ring

theorem momLipAt_const_mul {g : (Fin a → ℝ) → ℝ} (c : ℝ) (hg : MomLipAt g m0) :
    MomLipAt (fun m => c * g m) m0 := by
  obtain ⟨r, L, hr, hL⟩ := hg
  refine ⟨r, |c| * |L|, hr, fun m hm => ?_⟩
  have h1 := hL m hm
  calc |c * g m - c * g m0| = |c| * |g m - g m0| := by rw [← mul_sub, abs_mul]
    _ ≤ |c| * (|L| * ‖m - m0‖) :=
        mul_le_mul_of_nonneg_left (h1.trans (mul_le_mul_of_nonneg_right (le_abs_self L) (norm_nonneg _)))
          (abs_nonneg c)
    _ = _ := by ring

theorem momLipAt_mul {g₁ g₂ : (Fin a → ℝ) → ℝ} (h1 : MomLipAt g₁ m0) (h2 : MomLipAt g₂ m0) :
    MomLipAt (fun m => g₁ m * g₂ m) m0 := by
  obtain ⟨rb, B, hrb, hB⟩ := momLip_bdd (k := 0) g₁ h1
  obtain ⟨r₁, L₁, hr₁, hL₁⟩ := h1
  obtain ⟨r₂, L₂, hr₂, hL₂⟩ := h2
  refine ⟨min (min r₁ r₂) rb, |B| * |L₂| + |g₂ m0| * |L₁|, lt_min (lt_min hr₁ hr₂) hrb, fun m hm => ?_⟩
  have hm1 : ‖m - m0‖ ≤ r₁ := hm.trans ((min_le_left _ _).trans (min_le_left _ _))
  have hm2 : ‖m - m0‖ ≤ r₂ := hm.trans ((min_le_left _ _).trans (min_le_right _ _))
  have hmb : ‖m - m0‖ ≤ rb := hm.trans (min_le_right _ _)
  have b1 : |g₁ m| ≤ |B| := (hB m default hmb).trans (le_abs_self B)
  have c1 : |g₁ m - g₁ m0| ≤ |L₁| * ‖m - m0‖ :=
    (hL₁ m hm1).trans (mul_le_mul_of_nonneg_right (le_abs_self L₁) (norm_nonneg _))
  have c2 : |g₂ m - g₂ m0| ≤ |L₂| * ‖m - m0‖ :=
    (hL₂ m hm2).trans (mul_le_mul_of_nonneg_right (le_abs_self L₂) (norm_nonneg _))
  calc |g₁ m * g₂ m - g₁ m0 * g₂ m0| = |g₁ m * (g₂ m - g₂ m0) + g₂ m0 * (g₁ m - g₁ m0)| :=
        congrArg abs (by ring)
    _ ≤ |g₁ m * (g₂ m - g₂ m0)| + |g₂ m0 * (g₁ m - g₁ m0)| := abs_add_le _ _
    _ ≤ |B| * (|L₂| * ‖m - m0‖) + |g₂ m0| * (|L₁| * ‖m - m0‖) := by
        rw [abs_mul, abs_mul]
        exact add_le_add (mul_le_mul b1 c2 (abs_nonneg _) (abs_nonneg _))
          (mul_le_mul_of_nonneg_left c1 (abs_nonneg _))
    _ = _ := by ring

theorem stableLipAt_congr (hh : StableLipAt q h m0) (he : ∀ m u, h m u = h' m u) : StableLipAt q h' m0 := by
  have : h = h' := funext fun m => funext fun u => he m u
  exact this ▸ hh

theorem stableLipAt_comp_lip {g : ℝ → ℝ} (hg : Lip g) (hh : StableLipAt q h m0) :
    StableLipAt q (fun m u => g (h m u)) m0 := by
  obtain ⟨L, -, hL⟩ := hg
  exact stableLipAt_comp g hL hh

theorem stableLipAt_finset_sum {ι : Type*} (S : Finset ι) {f : ι → (Fin a → ℝ) → (Fin k → ℝ) → ℝ}
    (hf : ∀ i ∈ S, StableLipAt q (f i) m0) : StableLipAt q (fun m u => ∑ i ∈ S, f i m u) m0 := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using stableLipAt_const 0
  | insert i S hi ih =>
      simp only [Finset.sum_insert hi]
      exact stableLipAt_add (hf i (Finset.mem_insert_self _ _))
        (ih fun j hj => hf j (Finset.mem_insert_of_mem hj))

/-- The product of two degree-0 members has degree 1. -/
theorem stableLipAt_mul₀ {h₁ h₂ : (Fin a → ℝ) → (Fin k → ℝ) → ℝ} (h1 : StableLipAt 0 h₁ m0)
    (h2 : StableLipAt 0 h₂ m0) : StableLipAt 1 (fun m u => h₁ m u * h₂ m u) m0 :=
  stableLipAt_mul (q₁ := 0) (q₂ := 0) h1 h2

/-- A coordinate of the row, indexed by ℕ (0 out of range). -/
theorem stableLipAt_egn (j : ℕ) : StableLipAt q (fun (_ : Fin a → ℝ) (u : Fin k → ℝ) => eg u j) m0 :=
  stableLipAt_rowLip (L := 1) _ (eg_lip j)

/-- A coefficient Lipschitz at m0 times a degree-0 member. -/
theorem stableLipAt_coef_mul {c : (Fin a → ℝ) → ℝ} (hc : MomLipAt c m0) (hh : StableLipAt 0 h m0) :
    StableLipAt 0 (fun m u => c m * h m u) m0 :=
  stableLipAt_congr (stableLipAt_mul_bdd hh (stableLipAt_momLip c hc) (momLip_bdd c hc)) fun _ _ => mul_comm _ _

/-- A bounded Lipschitz function of a member times a member. -/
theorem stableLipAt_comp_bdd_mul {g : ℝ → ℝ} (hg : Lip g) {B : ℝ} (hB : ∀ x, |g x| ≤ B)
    (s : StableLipAt 0 h m0) (s2 : StableLipAt 0 h2 m0) :
    StableLipAt 0 (fun m u => g (h m u) * h2 m u) m0 :=
  stableLipAt_congr (stableLipAt_mul_bdd s2 (stableLipAt_comp_lip hg s) ⟨1, B, one_pos, fun _ _ _ => hB _⟩)
    fun _ _ => mul_comm _ _

end Blocks

variable {act dact dl : ℝ → ℝ} {B : ℝ}
variable (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)

/-! ### One SGD step -/

section OneStep

variable (ρ s η : ℝ) {k : ℕ} (m0 : Fin k → ℝ)

include hd hB in
/-- The first-layer pre-activation on ξ̄ after the step. -/
lemma stableLipAt_hbarNew : StableLipAt 0
    (fun (_ : Fin k → ℝ) (u : Fin k → ℝ) => hbarNew dact ρ s η (eg u 0) (eg u 1) (eg u 5)) m0 := by
  refine stableLipAt_congr (stableLipAt_sub (stableLipAt_add (stableLipAt_const_mul ρ (stableLipAt_egn 0))
    (stableLipAt_const_mul s (stableLipAt_egn 1)))
    (stableLipAt_const_mul (η * ρ) (stableLipAt_comp_bdd_mul hd hB (stableLipAt_egn 0) (stableLipAt_egn 5))))
    fun m u => ?_
  simp only [hbarNew]
  ring

include hd hB hl in
/-- δh2 = ℓ'(m4) v act'(h2). -/
lemma stableLipAt_delta : StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => dl (eg m 4) * eg u 2 * dact (eg u 3)) m0 :=
  stableLipAt_congr (stableLipAt_coef_mul (momLipAt_lip_eg hl 4)
    (stableLipAt_comp_bdd_mul hd hB (stableLipAt_egn 3) (stableLipAt_egn 2))) fun m u => by ring

include ha hd hB hl in
theorem stableLipAt_mlpPhi (k : ℕ) (m0 : Fin k → ℝ) : StableLipAt 0 (mlpPhi act dact dl ρ s η k) m0 := by
  by_cases h3 : k = 3
  · exact stableLipAt_congr (stableLipAt_comp_lip ha (stableLipAt_egn 0)) fun m u => by simp only [mlpPhi, if_pos h3]
  by_cases h5 : k = 5
  · exact stableLipAt_congr (stableLipAt_delta hd hB hl m0) fun m u => by simp only [mlpPhi, if_neg h3, if_pos h5]
  by_cases h6 : k = 6
  · exact stableLipAt_congr (stableLipAt_comp_lip ha (stableLipAt_hbarNew hd hB ρ s η m0)) fun m u => by
      simp only [mlpPhi, if_neg h3, if_neg h5, if_pos h6]
  · exact stableLipAt_congr (stableLipAt_const 1) fun m u => by
      simp only [mlpPhi, if_neg h3, if_neg h5, if_neg h6]

include ha hd hB hl in
theorem stableLipAt_mlpPsi (k : ℕ) (m0 : Fin k → ℝ) : StableLipAt 1 (mlpPsi act dact dl ρ s η k) m0 := by
  by_cases h4 : k = 4
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_egn 2) (stableLipAt_comp_lip ha (stableLipAt_egn 3)))
      fun m u => by simp only [mlpPsi, if_pos h4]
  by_cases h5 : k = 5
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_delta hd hB hl m0) (stableLipAt_delta hd hB hl m0))
      fun m u => by simp only [mlpPsi, if_neg h4, if_pos h5]
  by_cases h6 : k = 6
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_comp_lip ha (stableLipAt_egn 0))
      (stableLipAt_comp_lip ha (stableLipAt_hbarNew hd hB ρ s η m0))) fun m u => by
        simp only [mlpPsi, if_neg h4, if_neg h5, if_pos h6]
  by_cases h7 : k = 7
  · have hF : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u 2 - η * dl (eg m 4) * act (eg u 3)) m0 :=
      stableLipAt_congr (stableLipAt_sub (stableLipAt_egn 2) (stableLipAt_coef_mul
        (momLipAt_const_mul η (momLipAt_lip_eg hl 4)) (stableLipAt_comp_lip ha (stableLipAt_egn 3))))
        fun m u => by ring
    have hH : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) =>
        act (eg u 6 - η * eg m 6 * dl (eg m 4) * eg u 2 * dact (eg u 3))) m0 :=
      stableLipAt_comp_lip ha (stableLipAt_congr (stableLipAt_sub (stableLipAt_egn 6) (stableLipAt_coef_mul
        (momLipAt_mul (momLipAt_const_mul η (momLipAt_eg 6)) (momLipAt_lip_eg hl 4))
        (stableLipAt_comp_bdd_mul hd hB (stableLipAt_egn 3) (stableLipAt_egn 2)))) fun m u => by ring)
    exact stableLipAt_congr (stableLipAt_mul₀ hF hH) fun m u => by
      simp only [mlpPsi, if_neg h4, if_neg h5, if_neg h6, if_pos h7]
  · exact stableLipAt_congr (stableLipAt_const 0) fun m u => by
      simp only [mlpPsi, if_neg h4, if_neg h5, if_neg h6, if_neg h7]

end OneStep

/-! ### T SGD steps -/

section TSteps

variable (η : ℝ) (T : ℕ) {k : ℕ} (m0 : Fin k → ℝ)

include ha hd hB in
lemma stableLipAt_h1F : ∀ t, StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h1F act dact η T (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero => exact stableLipAt_congr (stableLipAt_egn 0) fun m u => by conv_rhs => rw [h1F]
  | succ t =>
      have hA : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (bIdx T t)
          - η * ∑ r : Fin t, eg m (qIdx T r t) * act (h1F act dact η T (eg u) (eg m) r)) m0 :=
        stableLipAt_sub (stableLipAt_egn _) (stableLipAt_const_mul η (stableLipAt_finset_sum _ fun r _ =>
          stableLipAt_coef_mul (momLipAt_eg _) (stableLipAt_comp_lip ha (ih r (r.isLt.trans (Nat.lt_succ_self t))))))
      have hP := stableLipAt_comp_bdd_mul hd hB (ih t (Nat.lt_succ_self t)) hA
      refine stableLipAt_congr (stableLipAt_sub (ih t (Nat.lt_succ_self t)) (stableLipAt_const_mul η hP))
        fun m u => ?_
      conv_rhs => rw [h1F]
      ring

include ha hd hB hl in
lemma stableLipAt_h2F : ∀ t, StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => h2F act dact dl η T (eg u) (eg m) t) m0 := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have hterm : ∀ r : Fin t, StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg m (pIdx T r t)
      * (dl (eg m (outIdx T r)) * (eg u 1 - η * ∑ s : Fin r, dl (eg m (outIdx T s))
          * act (h2F act dact dl η T (eg u) (eg m) s)) * dact (h2F act dact dl η T (eg u) (eg m) r))) m0 := by
    intro r
    have hv : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u 1 - η * ∑ s : Fin r,
        dl (eg m (outIdx T s)) * act (h2F act dact dl η T (eg u) (eg m) s)) m0 :=
      stableLipAt_sub (stableLipAt_egn 1) (stableLipAt_const_mul η (stableLipAt_finset_sum _ fun s _ =>
        stableLipAt_coef_mul (momLipAt_lip_eg hl _) (stableLipAt_comp_lip ha (ih s (s.isLt.trans r.isLt)))))
    refine stableLipAt_congr (stableLipAt_coef_mul (momLipAt_mul (momLipAt_eg _) (momLipAt_lip_eg hl _))
      (stableLipAt_comp_bdd_mul hd hB (ih r r.isLt) hv)) fun m u => by ring
  have hsum : StableLipAt 0 (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => eg u (fIdx T t) - η * ∑ r : Fin t,
      eg m (pIdx T r t) * (dl (eg m (outIdx T r)) * (eg u 1 - η * ∑ s : Fin r, dl (eg m (outIdx T s))
          * act (h2F act dact dl η T (eg u) (eg m) s)) * dact (h2F act dact dl η T (eg u) (eg m) r))) m0 :=
    stableLipAt_sub (stableLipAt_egn _) (stableLipAt_const_mul η (stableLipAt_finset_sum Finset.univ fun r _ => hterm r))
  refine stableLipAt_congr hsum fun m u => ?_
  conv_rhs => rw [h2F]

include ha hd hB hl in
lemma stableLipAt_vF (t : ℕ) : StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => vF act dact dl η T (eg u) (eg m) t) m0 :=
  stableLipAt_congr (stableLipAt_sub (stableLipAt_egn 1) (stableLipAt_const_mul η
    (stableLipAt_finset_sum Finset.univ fun (s : Fin t) _ => stableLipAt_coef_mul (momLipAt_lip_eg hl _)
      (stableLipAt_comp_lip ha (stableLipAt_h2F ha hd hB hl η T m0 s))))) fun m u => by conv_rhs => rw [vF]

include ha hd hB hl in
lemma stableLipAt_d2F (t : ℕ) : StableLipAt 0
    (fun (m : Fin k → ℝ) (u : Fin k → ℝ) => d2F act dact dl η T (eg u) (eg m) t) m0 :=
  stableLipAt_congr (stableLipAt_coef_mul (momLipAt_lip_eg hl _)
    (stableLipAt_comp_bdd_mul hd hB (stableLipAt_h2F ha hd hB hl η T m0 t) (stableLipAt_vF ha hd hB hl η T m0 t)))
    fun m u => by conv_rhs => rw [d2F]
                  ring

include ha hd hB hl in
theorem stableLipAt_tPhi (k : ℕ) (m0 : Fin k → ℝ) : StableLipAt 0 (tPhi act dact dl η T k) m0 := by
  by_cases h1 : 2 ≤ k ∧ posOf T k = T
  · exact stableLipAt_congr (stableLipAt_comp_lip ha (stableLipAt_h1F ha hd hB η T m0 (stepOf T k))) fun m u => by
      simp only [tPhi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = 2 * T + 2 ∧ stepOf T k < T
  · exact stableLipAt_congr (stableLipAt_d2F ha hd hB hl η T m0 (stepOf T k)) fun m u => by
      simp only [tPhi, if_neg h1, if_pos h2]
  · exact stableLipAt_congr (stableLipAt_const 1) fun m u => by simp only [tPhi, if_neg h1, if_neg h2]

include ha hd hB hl in
theorem stableLipAt_tPsi (k : ℕ) (m0 : Fin k → ℝ) : StableLipAt 1 (tPsi act dact dl η T k) m0 := by
  by_cases h1 : 2 ≤ k ∧ posOf T k < T ∧ posOf T k < stepOf T k
  · exact stableLipAt_congr (stableLipAt_mul₀
      (stableLipAt_comp_lip ha (stableLipAt_h1F ha hd hB η T m0 (posOf T k)))
      (stableLipAt_comp_lip ha (stableLipAt_h1F ha hd hB η T m0 (stepOf T k)))) fun m u => by
        simp only [tPsi, if_pos h1]
  by_cases h2 : 2 ≤ k ∧ posOf T k = T + 1
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_vF ha hd hB hl η T m0 (stepOf T k))
      (stableLipAt_comp_lip ha (stableLipAt_h2F ha hd hB hl η T m0 (stepOf T k)))) fun m u => by
        simp only [tPsi, if_neg h1, if_pos h2]
  by_cases h3 : 2 ≤ k ∧ T + 2 ≤ posOf T k ∧ posOf T k < 2 * T + 2 ∧ posOf T k - (T + 2) < stepOf T k
  · exact stableLipAt_congr (stableLipAt_mul₀ (stableLipAt_d2F ha hd hB hl η T m0 (posOf T k - (T + 2)))
      (stableLipAt_d2F ha hd hB hl η T m0 (stepOf T k)))
      fun m u => by simp only [tPsi, if_neg h1, if_neg h2, if_pos h3]
  · exact stableLipAt_congr (stableLipAt_const 0) fun m u => by
      simp only [tPsi, if_neg h1, if_neg h2, if_neg h3]

end TSteps

end TensorEngine.ProgramsAS
