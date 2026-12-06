import TensorEngine.Proofs.TopKLimit.Defs

noncomputable section

namespace TensorEngine.TopKLimit.FirstStepTie

/-- The bias corrections cancel the moment multipliers at the first Adam step. -/
theorem adamEntry_first (η β₁ β₂ ε g : ℝ) (h₁ : β₁ < 1) (h₂ : β₂ < 1) :
    (adamEntry β₁ β₂ ε η 0 0 0 g).2.2 = η * g / (|g| + ε) := by
  have hn₁ : 1 - β₁ ≠ 0 := sub_ne_zero.mpr h₁.ne'
  have hn₂ : 1 - β₂ ≠ 0 := sub_ne_zero.mpr h₂.ne'
  simp [adamEntry, mul_div_cancel_left₀, hn₁, hn₂, Real.sqrt_sq_eq_abs]

/-- Global Lipschitz estimate for the first-step Adam update map, including opposite signs. -/
theorem adam_first_lipschitz_bound (η ε : ℝ) (hε : 0 < ε) (x y : ℝ) :
    |η * x / (|x| + ε) - η * y / (|y| + ε)| ≤ (|η| / ε) * |x - y| := by
  have bound (z : ℝ) : |η * z / (|z| + ε)| ≤ (|η| / ε) * |z| := by
    rw [abs_div, abs_mul, abs_of_pos (by positivity : 0 < |z| + ε), div_mul_eq_mul_div]
    exact div_le_div_of_nonneg_left (by positivity) hε (le_add_of_nonneg_left (abs_nonneg _))
  have mixed (hm : |x - y| = |x| + |y|) :
      |η * x / (|x| + ε) - η * y / (|y| + ε)| ≤ (|η| / ε) * |x - y| := by
    rw [hm, mul_add]
    exact (abs_sub _ _).trans (add_le_add (bound x) (bound y))
  have same (hn : x * (|y| + ε) - y * (|x| + ε) = ε * (x - y)) :
      |η * x / (|x| + ε) - η * y / (|y| + ε)| ≤ (|η| / ε) * |x - y| := by
    have hx : 0 < |x| + ε := by positivity
    have hy : 0 < |y| + ε := by positivity
    have hf : η * x / (|x| + ε) - η * y / (|y| + ε) =
        η * (x * (|y| + ε) - y * (|x| + ε)) / ((|x| + ε) * (|y| + ε)) := by
      field_simp
      <;> ring
    rw [hf, hn, abs_div, abs_mul, abs_mul, abs_of_pos hε,
      abs_of_pos (mul_pos hx hy), div_le_iff₀ (mul_pos hx hy)]
    rw [div_mul_eq_mul_div, mul_div_assoc, mul_assoc]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg η)
    rw [div_mul_eq_mul_div, le_div_iff₀ hε]
    calc
      ε * |x - y| * ε = |x - y| * (ε * ε) := by ring
      _ ≤ |x - y| * ((|x| + ε) * (|y| + ε)) := by gcongr <;> linarith [abs_nonneg x, abs_nonneg y]
  by_cases hx : 0 ≤ x <;> by_cases hy : 0 ≤ y
  · apply same
    rw [abs_of_nonneg hx, abs_of_nonneg hy]
    ring
  · apply mixed
    rw [abs_of_nonneg hx, abs_of_nonpos (le_of_not_ge hy), abs_of_nonneg (by linarith)]
    ring
  · apply mixed
    rw [abs_of_nonpos (le_of_not_ge hx), abs_of_nonneg hy, abs_of_nonpos (by linarith)]
    ring
  · apply same
    rw [abs_of_nonpos (le_of_not_ge hx), abs_of_nonpos (le_of_not_ge hy)]
    ring

variable {B N n : ℕ} (act dact φ dφ : ℝ → ℝ)
  (dl : Fin B → ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ)
  (sel : Fin B → Finset (Fin N)) (θ : MoeW N n)

/-- Both optimizers are coordinatewise functions of the same rescaled gradients on U and Q.
    No other parameter appears in the next router logit. -/
def routerUpdate (ρ : ℝ → ℝ) : MoeW N n :=
  let g := moeBatchGrad act dact φ dφ (1 / (n : ℝ)) dl xs sel θ
  (fun j l => wU θ j l - ρ (n * wU g j l),
   fun e i => wQ θ e i - ρ (n * wQ g e i), θ.2.2)

theorem moeLogit_sgd_eq (η : ℝ) (x : Fin 2 → ℝ) (e : Fin N) :
    moeLogit act (1 / (n : ℝ))
      (moeSgdStep act dact φ dφ (1 / (n : ℝ)) η dl xs sel θ) x e =
    moeLogit act (1 / (n : ℝ))
      (routerUpdate act dact φ dφ dl xs sel θ (fun g => η * g)) x e := by
  simp only [moeLogit, moeH, moeH1, moeSgdStep, routerUpdate, wQ, wU, mul_assoc]

theorem moeLogit_adam_eq (η β₁ β₂ ε : ℝ) (h₁ : β₁ < 1) (h₂ : β₂ < 1)
    (x : Fin 2 → ℝ) (e : Fin N) :
    moeLogit act (1 / (n : ℝ))
      (moeAdamStep act dact φ dφ (1 / (n : ℝ)) η β₁ β₂ ε dl xs sel 0 (moeAdamInit θ)).1 x e =
    moeLogit act (1 / (n : ℝ))
      (routerUpdate act dact φ dφ dl xs sel θ (fun g => η * g / (|g| + ε))) x e := by
  simp only [moeLogit, moeH, moeH1, moeAdamStep, moeAdamInit, routerUpdate, wU, wQ]
  simp only [Prod.fst_zero, Prod.snd_zero, Pi.zero_apply, adamEntry_first _ _ _ _ _ h₁ h₂]

end TensorEngine.TopKLimit.FirstStepTie
