import TensorEngine.Proofs.DyckTower.Density

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable

open Real

variable {M K : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {φ : (j : ℕ) → Row j → ℝ}

/-- Polynomial envelope on the population shifts, as supplied by the coefficient estimate in Lemma 2(1). -/
def Shifts (mat : ℕ → Fin M) (tr : ℕ → Bool) (φ : (j : ℕ) → Row j → ℝ)
    (γ : ℕ → ℝ) (K a b : ℕ) (x : ℝ) :=
  ∀ i < K, ∀ u, |shift mat tr φ γ i u| ≤ x^a * (1+‖u‖)^b

private lemma absorb (c : ℝ) : ∃ d : ℕ, ∀ x : ℝ, 2 ≤ x → c ≤ x^d := by
  obtain ⟨d,h⟩ := pow_unbounded_of_one_lt c (by norm_num : (1:ℝ) < 2)
  exact ⟨d,fun _ hx => h.le.trans (pow_le_pow_left₀ (by norm_num) hx d)⟩

private lemma enlarge {x : ℝ} (hx : 2 ≤ x) (a b : ℕ) :
    1 + x^a + √(x^b) ≤ x^(a+b+2) := by
  have hx' : 1 ≤ x := by linarith
  have hl := one_le_pow₀ (n := a+b) hx'
  have ha := pow_le_pow_right₀ hx' (Nat.le_add_right a b)
  have hb : √(x^b) ≤ x^(a+b) :=
    sqrt_le_iff.mpr ⟨by linarith,
      (pow_le_pow_right₀ hx' (Nat.le_add_left _ _)).trans (le_self_pow₀ hl two_ne_zero)⟩
  rw [pow_add]
  nlinarith [mul_le_mul_of_nonneg_left (by nlinarith : 4 ≤ x^2) (by linarith : 0 ≤ x^(a+b))]

private def moment (μ : Measure (Row K)) (p : ℕ) := ∫ u, (1+‖u‖)^p ∂μ

private lemma gateUpper (hs : Once mat tr K) (hm : ∀ i, Measurable (φ i)) (hp : ∀ i, PolyBounded (φ i))
    {j : ℕ} (hj : j < K) {A : ℝ} {d : ℕ} (h : ∀ u, |φ j u| ≤ A * (1+‖u‖)^d) (γ : ℕ → ℝ) :
    pivot mat tr φ γ j ≤ A^2 * moment (law mat tr φ γ j) (d*2) := by
  rw [pivot_eq hs hj, moment, ← integral_const_mul]
  refine integral_mono (sqInt hm hp (hm j) (hp j) γ)
    ((polyMoments_limLaw hm hp _ _).const_mul _) fun u => ?_
  dsimp
  rw [← sq_abs, pow_mul, ← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (h u) _

private lemma momentStep (hm : ∀ i, Measurable (φ i)) (hp : ∀ i, PolyBounded (φ i))
    {γ : ℕ → ℝ} {A : ℝ} {b : ℕ} (hA : 0 ≤ A)
    (h : ∀ u, |shift mat tr φ γ K u| ≤ A * (1+‖u‖)^b) (p : ℕ) :
    moment (law mat tr φ γ (K+1)) p ≤
      (1+A+√(pivot mat tr φ γ K))^p * (moment (law mat tr φ γ K) ((b+1)*p) *
        ∫ z, (1+|z|)^p ∂gaussianReal 0 1) := by
  let μ := law mat tr φ γ K
  have : IsProbabilityMeasure μ := isProbabilityMeasure_limLaw hm K
  let S := stepRow mat tr 1 φ γ μ
  have hs : Measurable S := measurable_stepRow hm μ
  let F := fun u : Row (K+1) => (1+‖u‖)^p
  have hf : Measurable F := by
    unfold F
    fun_prop
  have hi : Integrable F ((μ.prod (gaussianReal 0 1)).map S) := polyMoments_limLaw hm hp _ _
  rw [integrable_map_measure hf.aestronglyMeasurable hs.aemeasurable] at hi
  change (∫ u, F u ∂(μ.prod (gaussianReal 0 1)).map S) ≤ _
  rw [integral_map hs.aemeasurable hf.aestronglyMeasurable, moment, ← integral_prod_mul, ← integral_const_mul]
  apply integral_mono hi (((polyMoments_limLaw hm hp _ _).mul_prod
    (Limits.integrable_one_add_abs_pow _ _)).const_mul _)
  intro x
  dsimp only [Function.comp_apply,F,S,stepRow]
  rw [pow_mul, ← mul_pow, ← mul_pow, ← mul_assoc]
  exact pow_le_pow_left₀ (by positivity) (one_add_norm_snoc_le hA (sqrt_nonneg _) h x.1 x.2) p

private lemma moments (hs : Once mat tr K) (hm : ∀ i, Measurable (φ i)) (hp : ∀ i, PolyBounded (φ i))
    (a b : ℕ) {j : ℕ} (hj : j ≤ K) (p : ℕ) :
    ∃ d : ℕ, ∀ γ x, 2 ≤ x → Shifts mat tr φ γ j a b x → moment (law mat tr φ γ j) p ≤ x^d := by
  induction j generalizing p with
  | zero =>
    refine ⟨0,fun γ x _ _ => ?_⟩
    have h : (Fin.elim0 : Row 0) = 0 := Subsingleton.elim _ _
    rw [moment,law,limLaw,integral_dirac,h]
    rw [norm_zero,add_zero,one_pow,pow_zero]
  | succ j ih =>
    obtain ⟨A,_,d,hg⟩ := (hp j).exists_nonneg
    obtain ⟨d₁,h₁⟩ := absorb (A^2)
    obtain ⟨d₂,h₂⟩ := ih (by omega) (d*2)
    obtain ⟨d₃,h₃⟩ := ih (by omega) ((b+1)*p)
    obtain ⟨d₄,h₄⟩ := absorb (∫ z, (1+|z|)^p ∂gaussianReal 0 1)
    refine ⟨(a+(d₁+d₂)+2)*p+(d₃+d₄),fun γ x hx h => ?_⟩
    have hx' : 0 ≤ x := by linarith
    have h' : Shifts mat tr φ γ j a b x := fun i hi => h i (by omega)
    have hq : pivot mat tr φ γ j ≤ x^(d₁+d₂) := by
      rw [pow_add]
      exact (gateUpper hs hm hp hj hg γ).trans (mul_le_mul (h₁ x hx) (h₂ γ x hx h')
        (integral_nonneg fun _ => by positivity) (by positivity))
    have hi := momentStep hm hp (pow_nonneg hx' a) (h j (Nat.lt_succ_self j)) p
    have he : 1+x^a+√(pivot mat tr φ γ j) ≤ x^(a+(d₁+d₂)+2) :=
      (add_le_add le_rfl (sqrt_le_sqrt hq)).trans (enlarge hx ..)
    rw [pow_add, pow_mul, pow_add _ d₃]
    exact hi.trans (mul_le_mul (pow_le_pow_left₀ (by positivity) he p)
      (mul_le_mul (h₃ γ x hx h') (h₄ x hx) (integral_nonneg fun _ => by positivity) (by positivity))
      (mul_nonneg (integral_nonneg fun _ => by positivity) (integral_nonneg fun _ => by positivity))
      (by positivity))

lemma upper (hs : Once mat tr K) (hm : ∀ i, Measurable (φ i)) (hp : ∀ i, PolyBounded (φ i))
    (a b : ℕ) : ∃ d : ℕ, ∀ γ x, 2 ≤ x → ∀ j < K,
      Shifts mat tr φ γ j a b x → pivot mat tr φ γ j ≤ x^d := by
  suffices ∀ᶠ d : ℕ in atTop, ∀ j ∈ range K, ∀ γ x, 2 ≤ x → Shifts mat tr φ γ j a b x →
      pivot mat tr φ γ j ≤ x^d by
    obtain ⟨d,hd⟩ := this.exists
    exact ⟨d,fun γ x hx j hj h => hd j (mem_range.mpr hj) γ x hx h⟩
  apply (eventually_all_finite (range K).finite_toSet).mpr
  intro j hj
  have hj' := mem_range.mp hj
  obtain ⟨A,_,p,hg⟩ := (hp j).exists_nonneg
  obtain ⟨d₁,h₁⟩ := absorb (A^2)
  obtain ⟨d₂,h₂⟩ := moments hs hm hp a b hj'.le (p*2)
  filter_upwards [eventually_ge_atTop (d₁+d₂)] with d hd
  intro γ x hx h
  apply le_trans _ (pow_le_pow_right₀ (by linarith : 1 ≤ x) hd)
  rw [pow_add]
  have hx' : 0 ≤ x := by linarith
  exact (gateUpper hs hm hp hj' hg γ).trans (mul_le_mul (h₁ x hx) (h₂ γ x hx h)
    (integral_nonneg fun _ => by positivity) (by positivity))

end TensorEngine.BorelFeedback.VarDim.Tower
