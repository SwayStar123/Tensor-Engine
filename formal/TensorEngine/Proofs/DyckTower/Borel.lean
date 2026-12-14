import TensorEngine.Proofs.DyckTower.Density

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable

open Real

variable {M K : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {φ : (j : ℕ) → Row j → ℝ}

/-- A fixed gate's positive mass on a bounded box, independent of all profile parameters. -/
def boxEnergy {i : ℕ} (f : Row i → ℝ) (R : ℝ) (u : Row i) :=
  if ‖u‖ ≤ R then ENNReal.ofReal (f u ^ 2) else 0

/-- One step costs at most an exponential in a polynomial of the previous inverse floor. -/
lemma logCost (hs : Once mat tr K) (hm : ∀ i, Measurable (φ i)) (hp : ∀ i, PolyBounded (φ i))
    {γ : ℕ → ℝ} {D R B : ℝ} (hD : 1 ≤ D) (hR : R ≤ D) {j : ℕ} (hj : j < K)
    (hl : ENNReal.ofReal (exp (-B)) ≤ ∫⁻ u, boxEnergy (φ j) R u ∂stdPi j)
    (hmn : ∀ i < j, ∀ u, ‖u‖ ≤ R → |shift mat tr φ γ i u| ≤ D)
    (hq : ∀ i < j, 0 < pivot mat tr φ γ i ∧ 1 ≤ pivot mat tr φ γ i * D ∧ pivot mat tr φ γ i ≤ D) :
    exp (-(j * (3*D^3) + B)) ≤ pivot mat tr φ γ j := by
  have hf : Measurable (boxEnergy (φ j) R) :=
    Measurable.ite (measurableSet_le measurable_norm measurable_const)
      ((hm j).pow_const 2).ennreal_ofReal measurable_const
  have h := boxDensity hm hD hR hmn hq hf fun u hu => ite_eq_right (not_le.mpr hu)
  rw [pivot_eq hs hj, ← ENNReal.ofReal_le_ofReal_iff (integral_nonneg fun _ => sq_nonneg _),
    ofReal_integral_eq_lintegral_ofReal (sqInt hm hp (hm j) (hp j) γ) (ae_of_all _ fun _ => sq_nonneg _)]
  rw [neg_add, ← mul_neg, exp_add, exp_nat_mul,
    ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_pow (exp_pos _).le]
  refine (mul_le_mul_right hl _).trans (h.trans (lintegral_mono fun u => ?_))
  dsimp [boxEnergy]
  split <;> simp

/-- Iteration depth, not evaluation width, controls the crude sufficient pivot bound. -/
def tower (C : ℝ) (a : ℕ) (Λ : ℝ) : ℕ → ℝ
  | 0 => 1
  | k+1 => exp (C * (Λ * tower C a Λ k)^a)

private lemma nextCost {B Λ T : ℝ} {a : ℕ} (K : ℕ) (hB : 1 ≤ B) (hΛ : 1 ≤ Λ)
    (hT : 1 ≤ T) (ha : 1 ≤ a) :
    let D := B * (Λ*T)^a
    let C := (K * 3 + 1) * B^3
    B * Λ^a ≤ D ∧ T ≤ D ∧ K * (3*D^3) + B ≤ C * (Λ*T)^(a*3) ∧ D ≤ exp (C * (Λ*T)^(a*3)) := by
  intro D C
  have h₁ : B * Λ^a ≤ D := by
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith : 0 ≤ Λ)
      (le_mul_of_one_le_right (by linarith) hT) _) (by linarith)
  have h₂ : T ≤ D := by
    have h := le_mul_of_one_le_left (by linarith : 0 ≤ T) hΛ
    exact h.trans ((le_self_pow₀ (hT.trans h) (by omega : a ≠ 0)).trans
      (le_mul_of_one_le_left (pow_nonneg (zero_le_one.trans (hT.trans h)) _) hB))
  have h₃ : B ≤ D := (le_mul_of_one_le_right (by linarith) (one_le_pow₀ hΛ)).trans h₁
  have e : C * (Λ*T)^(a*3) = K * (3*D^3) + D^3 := by
    unfold C D
    rw [pow_mul]
    ring
  rw [e]
  have h := le_self_pow₀ (hB.trans h₃) (by decide : 3 ≠ 0)
  have := hB.trans h₃
  have h₀ : 0 ≤ (K : ℝ) * (3*D^3) := by positivity
  exact ⟨h₁,h₂,by linarith, (by linarith : D ≤ K * (3*D^3) + D^3 + 1).trans (add_one_le_exp _)⟩

/-- Height-K tower floor on the pivots, given polynomial upper envelopes for q and the shifts on the gate box. -/
theorem borel_pivot_floor_of_envelopes (hs : Once mat tr K) (hm : ∀ i, Measurable (φ i))
    (hp : ∀ i, PolyBounded (φ i))
    {R B Λ : ℝ} {a : ℕ} (hR : R ≤ B) (hB : 1 ≤ B) (ha : 1 ≤ a) (hΛ : 1 ≤ Λ)
    (hl : ∀ j < K, ENNReal.ofReal (exp (-B)) ≤ ∫⁻ u, boxEnergy (φ j) R u ∂stdPi j)
    (γ : ℕ → ℝ) (hu : ∀ k ≤ K, ∀ T : ℝ, 1 ≤ T →
      (∀ j < k, 0 < pivot mat tr φ γ j ∧ (pivot mat tr φ γ j)⁻¹ ≤ T) →
      ∀ i < k, pivot mat tr φ γ i ≤ B * (Λ*T)^a ∧
        ∀ u, ‖u‖ ≤ R → |shift mat tr φ γ i u| ≤ B * (Λ*T)^a) :
    ∀ j < K, 0 < pivot mat tr φ γ j ∧
      (pivot mat tr φ γ j)⁻¹ ≤ tower ((K * 3 + 1) * B^3) (a*3) Λ K := by
  let T := tower ((K * 3 + 1) * B^3) (a*3) Λ
  suffices ∀ k ≤ K, 1 ≤ T k ∧ ∀ j < k, 0 < pivot mat tr φ γ j ∧ (pivot mat tr φ γ j)⁻¹ ≤ T k from
    (this K le_rfl).2
  intro k hk
  induction k with
  | zero => exact ⟨le_rfl, fun _ hj => (Nat.not_lt_zero _ hj).elim⟩
  | succ k ih =>
    obtain ⟨ht,h⟩ := ih (by omega)
    let D := B * (Λ * T k)^a
    obtain ⟨h₁,h₂,h₃,h₄⟩ := nextCost K hB hΛ ht ha
    have hD : 1 ≤ D := ht.trans h₂
    have hb : B ≤ D := (le_mul_of_one_le_right (by linarith) (one_le_pow₀ hΛ)).trans h₁
    have hn : D ≤ T (k+1) := h₄
    refine ⟨hD.trans hn, fun j hj => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hlt | rfl
    · exact ⟨(h j hlt).1, (h j hlt).2.trans (h₂.trans hn)⟩
    have hjK : j < K := by omega
    have hupper := hu j hjK.le _ ht h
    have hq := logCost hs hm hp hD (hR.trans hb) hjK (hl j hjK)
      (γ := γ) (fun i hi u he => (hupper i hi).2 u he) fun i hi => by
        obtain ⟨hi',he⟩ := h i hi
        exact ⟨hi', by simpa only [mul_comm D] using
          ((inv_le_iff_one_le_mul₀ hi').mp (he.trans h₂) : 1 ≤ D * _), (hupper i hi).1⟩
    have hpos := (exp_pos _).trans_le hq
    refine ⟨hpos, (one_div_le_one_div_of_le (exp_pos _) hq |>.trans' (one_div _).symm.le).trans ?_⟩
    rw [one_div, ← exp_neg, neg_neg]
    apply exp_le_exp.mpr
    apply le_trans _ h₃
    have : 0 ≤ D := by linarith
    gcongr

end TensorEngine.BorelFeedback.VarDim.Tower
