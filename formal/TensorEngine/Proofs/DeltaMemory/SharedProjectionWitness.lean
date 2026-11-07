/- Witnesses for the shared-projection theorems: Rademacher rows (`n = m = 1`, `d = 2`, entries ±1 so σ² = 2) for
   the key, value and query maps, read from disjoint coins, and the inputs `gramInputs`: E S² = 4 · 5 = 20, above the
   floor 4 · 9/2 = 18 and the independent-writes value 4 · 3 = 12; the read has E o² = 2 · 20 = 40. -/
import TensorEngine.Proofs.DeltaMemory.ErasureWitness
import TensorEngine.Proofs.DeltaMemory.SharedProjection

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DeltaMemory

open TensorEngine.Ops

/-- A fair sign. -/
def coinSign (b : Bool) : ℝ := if b then 1 else -1

/-- A Rademacher row read from the coins of slot `k` (one coin per entry). -/
def signRow (k : Slot) (ω : Coins 2) : Fin 1 → Fin 2 → ℝ := fun _ a => coinSign (ω (a, k))

lemma signs_iIndepFun : iIndepFun (fun i (ω : Coins 2) => coinSign (ω i)) (coins 2) :=
  iIndepFun_pi (μ := fun _ => coin) (X := fun _ => coinSign) (fun _ => Measurable.of_discrete.aemeasurable)

lemma measurable_sign (i : Fin 2 × Slot) : Measurable fun ω : Coins 2 => coinSign (ω i) :=
  (Measurable.of_discrete (f := coinSign)).comp (measurable_pi_apply i)

lemma sign_cov (a b : Fin 2 × Slot) :
    ∫ ω, coinSign (ω a) * coinSign (ω b) ∂coins 2 = if a = b then 1 else 0 := by
  split_ifs with h
  · subst h
    rw [integral_coins_eval a (fun c => coinSign c * coinSign c)]
    simp [coinSign]
  · rw [(signs_iIndepFun.indepFun h).integral_fun_mul_eq_mul_integral (measurable_sign a).aestronglyMeasurable
      (measurable_sign b).aestronglyMeasurable, integral_coins_eval a coinSign]
    simp [coinSign]

lemma signRow_cov (k : Slot) (i i' : Fin 1) (a b : Fin 2) :
    ∫ ω, signRow k ω i a * signRow k ω i' b ∂coins 2 = if a = b then Real.sqrt 2 ^ 2 / (2 : ℕ) else 0 := by
  simp only [signRow]
  rw [sign_cov, Real.sq_sqrt (by norm_num)]
  simp

lemma signRow_L2 (k : Slot) (i : Fin 1) (a : Fin 2) : MemLp (fun ω => signRow k ω i a) 2 (coins 2) :=
  MemLp.of_bound (measurable_sign (a, k)).aestronglyMeasurable 1
    (ae_of_all _ fun ω => by rcases h : ω (a, k) <;> simp [signRow, coinSign, h])

/-- Rows of slot `k` are independent of the rows of all other slots. -/
lemma signRow_indep (k : Slot) {X : Type} [MeasurableSpace X] (g : (Fin 2 × Slot → ℝ) → X)
    (G : Coins 2 → X) (hG : G = fun ω => g fun i => coinSign (ω i))
    (hgm : Measurable g) (hloc : ∀ f f' : Fin 2 × Slot → ℝ, (∀ i, i.2 ≠ k → f i = f' i) → g f = g f') :
    IndepFun (signRow k) G (coins 2) := by
  let L : Finset (Fin 2 × Slot) := Finset.univ.filter fun i => i.2 = k
  let R : Finset (Fin 2 × Slot) := Finset.univ.filter fun i => ¬ i.2 = k
  have h := signs_iIndepFun.indepFun_finset L R (Finset.disjoint_filter_filter_not _ _ _) measurable_sign
  have hφ : Measurable fun (f : L → ℝ) (_ : Fin 1) (a : Fin 2) => f ⟨(a, k), by simp [L]⟩ := by fun_prop
  let ext : (R → ℝ) → Fin 2 × Slot → ℝ := fun f i => if hi : i.2 = k then 0 else f ⟨i, by simp [R, hi]⟩
  have hext : Measurable ext := by
    refine measurable_pi_iff.2 fun i => ?_
    by_cases hi : i.2 = k
    · simp only [ext, hi, dite_true]
      exact measurable_const
    · simp only [ext, hi, dite_false]
      exact measurable_pi_apply _
  convert h.comp hφ (hgm.comp hext) using 1
  · rfl
  · rw [hG]
    funext ω
    exact hloc _ _ fun i hi => by simp [ext, hi]

/-- Keys from slot `key`, values from slot `value`, queries from slot `beta`. -/
lemma signKeys_indep_signValues : IndepFun (signRow .key) (signRow .value) (coins 2) :=
  signRow_indep .key (fun f _ a => f (a, .value)) _ rfl (by fun_prop)
    fun f f' h => by funext _ a; exact h _ (by simp)

lemma signQuery_indep : IndepFun (signRow .beta) (fun ω => (signRow .key ω, signRow .value ω)) (coins 2) :=
  signRow_indep .beta (fun f => (fun _ a => f (a, .key), fun _ a => f (a, .value))) _ rfl
    (by fun_prop) fun f f' h => by
      ext _ a
      exacts [h _ (by simp), h _ (by simp)]

/-- Witness for `shared_projection_state_moment`: all hypotheses hold with `σk = σv = √2`, and the final state's
    second moment is `σk² σv² · wᵀ (C ∘ C) w = 4 · 5 = 20`. -/
theorem shared_projection_witness :
    ∫ ω, deltaRuleState false (fun p c => ∑ a, signRow .key ω c a * gramInputs p a)
        (fun p c => ∑ a, signRow .value ω c a * gramInputs p a) (fun _ _ => 1) (fun _ => 1) (fun _ _ => 0) 3 0 0 ^ 2
        ∂coins 2 = 20 := by
  rw [shared_projection_state_moment (signRow .key) (signRow .value) signKeys_indep_signValues (signRow_L2 .key)
    (signRow_L2 .value) (Real.sqrt 2) (Real.sqrt 2) 0 0 (signRow_cov .key 0 0) (signRow_cov .value 0 0)
    gramInputs (fun _ => 1) le_rfl, Real.sq_sqrt (by norm_num)]
  have h : maskBeta (T := 3) 3 (fun _ => (1 : ℝ)) = fun _ => 1 := funext fun p => by simp [maskBeta, p.isLt]
  rw [h, gramQuad_witness.2.1]
  norm_num

/-- Witness for `shared_projection_read_moment`: with a Rademacher query row (`σq = √2`) the read at the last
    position has `E o² = n σq² σk² σv² · 5 = 40`. -/
theorem shared_projection_read_witness :
    ∫ ω, deltaRuleScan false (fun p c => ∑ a, signRow .beta ω c a * gramInputs p a)
        (fun p c => ∑ a, signRow .key ω c a * gramInputs p a) (fun p c => ∑ a, signRow .value ω c a * gramInputs p a)
        (fun _ _ => 1) (fun _ => 1) 2 0 ^ 2 ∂coins 2 = 40 := by
  rw [shared_projection_read_moment (signRow .beta) (signRow .key) (signRow .value) signQuery_indep
    signKeys_indep_signValues (signRow_L2 .beta) (signRow_L2 .key) (signRow_L2 .value) (Real.sqrt 2) (Real.sqrt 2)
    (Real.sqrt 2) 0 (fun i i' a b => by rw [signRow_cov]; simp [Subsingleton.elim i i'])
    (fun i => signRow_cov .key i i) (signRow_cov .value 0 0) gramInputs (fun _ => 1) 2 (by norm_num)
    (gramQuad_witness.1 2), Real.sq_sqrt (by norm_num)]
  have h : maskBeta (T := 3) ((2 : Fin 3).val + 1) (fun _ => (1 : ℝ)) = fun _ => 1 :=
    funext fun p => by simp [maskBeta, p.isLt]
  rw [h, gramQuad_witness.2.1]
  norm_num

end TensorEngine.DeltaMemory
