/- Uniform integrability by domination (round 4): if every row of A is bounded by C (1 + ‖row of H‖) and the q-th powers
   of H are empirically uniformly integrable, so are those of A (`tailUI_of_dom`); and the first G-vars of a program
   that read only constants do not depend on the input map beyond its first instructions (`gvarsT_congr_X`). -/
import TensorEngine.Proofs.Programs.InProb.Prob
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.StableDegree.Transfer
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

variable {M k k' : ℕ}

/-- The empirical tail of a dominated array is at most K times the tail of the dominating one, at the shifted level. -/
lemma tailPow_dom_le {q : ℕ} {C : ℝ} (hC : 0 < C) {n : ℕ} (a : Fin n → Fin k → ℝ)
    (h : Fin n → Fin k' → ℝ) (hdom : ∀ i, ‖a i‖ ≤ C * (1 + ‖h i‖)) {R : ℝ} (hR : (2 * C) ^ q ≤ R) :
    tailPow q R a ≤ (2 * C) ^ q * tailPow q (R / (2 * C) ^ q) h := by
  set K : ℝ := (2 * C) ^ q with hK
  have hK0 : 0 < K := by positivity
  unfold tailPow
  rw [mul_div_assoc', mul_sum]
  refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
  by_cases hi : R < ‖a i‖ ^ q
  · rw [if_pos hi]
    have h1 : ‖a i‖ ≤ 2 * C * max 1 ‖h i‖ := by
      have := hdom i
      have hm1 : (1 : ℝ) ≤ max 1 ‖h i‖ := le_max_left _ _
      have hm2 : ‖h i‖ ≤ max 1 ‖h i‖ := le_max_right _ _
      nlinarith
    have h2 : ‖a i‖ ^ q ≤ K * max 1 ‖h i‖ ^ q := by
      rw [hK, ← mul_pow]
      exact pow_le_pow_left₀ (norm_nonneg _) h1 q
    have h3 : 1 < ‖h i‖ := by
      by_contra hle
      have hle' : ‖h i‖ ≤ 1 := not_lt.1 hle
      rw [max_eq_left hle', one_pow, mul_one] at h2
      linarith
    rw [max_eq_right h3.le] at h2
    have h4 : R / K < ‖h i‖ ^ q := by
      rw [div_lt_iff₀ hK0]
      linarith
    rw [if_pos h4]
    exact h2
  · rw [if_neg hi]
    have : 0 ≤ tailPow q 0 h * 0 := by simp
    split_ifs <;> positivity

/-- **Uniform integrability by domination.** -/
theorem tailUI_of_dom {q : ℕ} {A : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ}
    {H : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k' → ℝ} {C : ℝ} (hC : 0 < C)
    (hdom : ∀ n Ws i, ‖A n Ws i‖ ≤ C * (1 + ‖H n Ws i‖)) (hH : TailUI q H) : TailUI q A := by
  intro η hη
  set K : ℝ := (2 * C) ^ q with hK
  have hK0 : 0 < K := by positivity
  obtain ⟨RH, hRH⟩ := hH (η / K) (by positivity)
  set R : ℝ := max K (K * RH) with hR
  refine ⟨R, Stab.tendsto_measure_zero_of_subset' (fun n Ws hw => ?_) hRH⟩
  have hw' : η ≤ tailPow q R (A n Ws) := hw
  show η / K ≤ tailPow q RH (H n Ws)
  have hR1 : K ≤ R := le_max_left _ _
  have hR2 : RH ≤ R / K := by
    rw [le_div_iff₀ hK0]
    calc RH * K = K * RH := by ring
      _ ≤ R := le_max_right _ _
  have h1 := tailPow_dom_le hC (A n Ws) (H n Ws) (hdom n Ws) hR1
  have h2 := tailPow_anti (k := k') q hR2 (H n Ws)
  rw [div_le_iff₀ hK0]
  nlinarith

/-- Multiplication by a uniformly bounded, matrix-dependent scalar preserves empirical uniform integrability. -/
theorem tailUI_mul_of_uniform_bound {q : ℕ}
    {H : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ}
    (a : (n : ℕ) → (Programs.Idx M n → ℝ) → ℝ) {C : ℝ} (hC : 0 < C)
    (ha : ∀ n Ws, |a n Ws| ≤ C) (hH : TailUI q H) :
    TailUI q (fun n Ws i s => a n Ws * H n Ws i s) := by
  refine tailUI_of_dom (C := C) hC (fun n Ws i => ?_) hH
  rw [show (fun s => a n Ws * H n Ws i s) = a n Ws • H n Ws i by rfl, norm_smul, Real.norm_eq_abs]
  calc
    |a n Ws| * ‖H n Ws i‖ ≤ C * ‖H n Ws i‖ := mul_le_mul_of_nonneg_right (ha n Ws) (norm_nonneg _)
    _ ≤ C * (1 + ‖H n Ws i‖) := by nlinarith

/-- A Lipschitz function of a scalar converging in probability to a deterministic limit lies below one fixed
    threshold with probability tending to one. -/
lemma eventual_bound_of_toConst_lip
    {Y : InProb.RV M} {y : ℝ} {f : ℝ → ℝ} (hY : InProb.ToConst Y y) (hf : GenX.Lip f) :
    ∃ C : ℝ, 0 < C ∧ Tendsto (fun n => Programs.matsLaw M n {Ws | C < |f (Y n Ws)|}) atTop (𝓝 0) := by
  obtain ⟨L, hL, hf⟩ := hf
  refine ⟨|f y| + 1, by positivity, Stab.tendsto_measure_zero_of_subset' (fun n Ws hw => ?_)
    (hY (1 / (L + 1)) (by positivity))⟩
  show 1 / (L + 1) ≤ |Y n Ws - y|
  have hdiff : 1 < |f (Y n Ws) - f y| := by
    change |f y| + 1 < |f (Y n Ws)| at hw
    exact (by linarith : 1 < |f (Y n Ws)| - |f y|).trans_le
      (abs_sub_abs_le_abs_sub (f (Y n Ws)) (f y))
  have hlip := hf (Y n Ws) y
  rw [div_le_iff₀ (by linarith : 0 < L + 1)]
  nlinarith [abs_nonneg (Y n Ws - y)]

/-- Multiplication by a scalar which lies below one fixed threshold with probability tending to one preserves
    empirical uniform integrability.  This is deliberately stronger than mere tightness: the probability of the
    exceptional event at the chosen threshold must vanish. -/
theorem tailUI_mul_of_eventual_bound {q : ℕ}
    {H : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ}
    (a : (n : ℕ) → (Programs.Idx M n → ℝ) → ℝ) {C : ℝ} (hC : 0 < C)
    (ha : Tendsto (fun n => Programs.matsLaw M n {Ws | C < |a n Ws|}) atTop (𝓝 0))
    (hH : TailUI q H) : TailUI q (fun n Ws i s => a n Ws * H n Ws i s) := by
  intro η hη
  set K : ℝ := (2 * C) ^ q with hK
  have hK0 : 0 < K := by positivity
  obtain ⟨RH, hRH⟩ := hH (η / K) (by positivity)
  set R : ℝ := max K (K * RH) with hRdef
  refine ⟨R, Stab.tendsto_measure_zero_of_subset (fun n Ws hw => ?_) ha hRH⟩
  by_cases hb : C < |a n Ws|
  · exact Set.mem_union_left _ hb
  · apply Set.mem_union_right
    have hdom : ∀ i, ‖(fun s => a n Ws * H n Ws i s)‖ ≤ C * (1 + ‖H n Ws i‖) := by
      intro i
      rw [show (fun s => a n Ws * H n Ws i s) = a n Ws • H n Ws i by rfl, norm_smul, Real.norm_eq_abs]
      calc
        |a n Ws| * ‖H n Ws i‖ ≤ C * ‖H n Ws i‖ :=
          mul_le_mul_of_nonneg_right (not_lt.1 hb) (norm_nonneg _)
        _ ≤ C * (1 + ‖H n Ws i‖) := by nlinarith
    have htail := tailPow_dom_le hC (fun i s => a n Ws * H n Ws i s) (H n Ws) hdom
      (le_max_left K (K * RH))
    have hlevel : RH ≤ R / K := by
      rw [le_div_iff₀ hK0]
      calc
        RH * K = K * RH := by ring
        _ ≤ R := le_max_right _ _
    have hanti := tailPow_anti (k := k) q hlevel (H n Ws)
    change η ≤ tailPow q R (fun i s => a n Ws * H n Ws i s) at hw
    rw [← hK, ← hRdef] at htail
    have hscaled : η / K ≤ tailPow q (R / K) (H n Ws) := by
      rw [div_le_iff₀ hK0]
      nlinarith
    exact hscaled.trans hanti

/-- A finite sum of two arrays dominated by the same uniformly integrable row array remains uniformly integrable. -/
theorem tailUI_add_of_dom {q : ℕ}
    {A B : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ}
    {H : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k' → ℝ}
    {CA CB : ℝ} (hCA : 0 ≤ CA) (hCB : 0 ≤ CB)
    (hA : ∀ n Ws i, ‖A n Ws i‖ ≤ CA * (1 + ‖H n Ws i‖))
    (hB : ∀ n Ws i, ‖B n Ws i‖ ≤ CB * (1 + ‖H n Ws i‖)) (hH : TailUI q H) :
    TailUI q (fun n Ws i s => A n Ws i s + B n Ws i s) := by
  refine tailUI_of_dom (C := CA + CB + 1) (by positivity) (fun n Ws i => ?_) hH
  calc
    ‖fun s => A n Ws i s + B n Ws i s‖ ≤ ‖A n Ws i‖ + ‖B n Ws i‖ := norm_add_le _ _
    _ ≤ CA * (1 + ‖H n Ws i‖) + CB * (1 + ‖H n Ws i‖) := add_le_add (hA n Ws i) (hB n Ws i)
    _ ≤ (CA + CB + 1) * (1 + ‖H n Ws i‖) := by
      have hn := norm_nonneg (H n Ws i)
      nlinarith

/-- The G-vars of a program depend on the input map only through its first K instructions. -/
lemma gvarsT_congr_X {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : GenX.InMap) (n : ℕ)
    (Ws : Idx M n → ℝ) : ∀ K : ℕ, (∀ k < K, ∀ (G : Fin n → Fin k → ℝ) (j : Fin n), X k G j = X' k G j) →
    GenX.gvarsT mat tr X n K Ws = GenX.gvarsT mat tr X' n K Ws
  | 0, _ => rfl
  | K + 1, h => by
      have ih := gvarsT_congr_X mat tr X X' n Ws K (fun k hk => h k (Nat.lt_succ_of_lt hk))
      have hx : GenX.xin X (GenX.gvarsT mat tr X' n K Ws) K = GenX.xin X' (GenX.gvarsT mat tr X' n K Ws) K := by
        rw [Stab.xin_self, Stab.xin_self]
        funext j
        exact h K (Nat.lt_succ_self K) _ j
      funext i
      show Fin.snoc (α := fun _ => ℝ) (GenX.gvarsT mat tr X n K Ws i) _
        = Fin.snoc (α := fun _ => ℝ) (GenX.gvarsT mat tr X' n K Ws i) _
      rw [ih, hx]

end TensorEngine.Programs.StableDeg
