/- Cavity coordinate moments (task 41, C1): the algebra of row arrays with uniformly bounded moments. `MomBdd μ Y`:
   Y n W γ is measurable in W and every absolute moment of Y n · γ under the iid law is integrable, with a bound uniform
   in n and the row γ. Closed under domination, sums, products (Cauchy–Schwarz: |XY|^q ≤ (|X|^2q + |Y|^2q) / 2),
   powers and constants. -/
import TensorEngine.Proofs.Programs.Univ.Defs
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Limit

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M : ℕ} {μ : Measure ℝ}

/-- Row arrays Y n W γ, measurable in W, with every absolute moment integrable and bounded uniformly in n and γ. -/
def MomBdd (μ : Measure ℝ) (Y : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ) : Prop :=
  (∀ n γ, Measurable fun W => Y n W γ) ∧ ∀ q : ℕ, ∃ B : ℝ, ∀ n γ,
    Integrable (fun W => |Y n W γ| ^ q) (iidLaw μ M n) ∧ ∫ W, |Y n W γ| ^ q ∂iidLaw μ M n ≤ B

variable {X Y Z : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ}

lemma MomBdd.of_abs_le (hZ : MomBdd μ Z) (hY : ∀ n γ, Measurable fun W => Y n W γ)
    (h : ∀ n W γ, |Y n W γ| ≤ Z n W γ) : MomBdd μ Y := by
  refine ⟨hY, fun q => ?_⟩
  obtain ⟨B, hB⟩ := hZ.2 q
  refine ⟨B, fun n γ => ?_⟩
  have hle : ∀ W, |Y n W γ| ^ q ≤ |Z n W γ| ^ q := fun W =>
    pow_le_pow_left₀ (abs_nonneg _) ((h n W γ).trans (le_abs_self _)) q
  have hm : Measurable fun W : Idx M n → ℝ => |Y n W γ| ^ q :=
    (by fun_prop : Measurable fun x : ℝ => |x| ^ q).comp (hY n γ)
  refine ⟨(hB n γ).1.mono' hm.aestronglyMeasurable (Eventually.of_forall fun W => ?_), ?_⟩
  · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    exact hle W
  · exact (integral_mono_of_nonneg (Eventually.of_forall fun W => by positivity) (hB n γ).1
      (Eventually.of_forall hle)).trans (hB n γ).2

lemma MomBdd.abs (hY : MomBdd μ Y) : MomBdd μ fun n W γ => |Y n W γ| := by
  refine ⟨fun n γ => (by fun_prop : Measurable fun x : ℝ => |x|).comp (hY.1 n γ), fun q => ?_⟩
  obtain ⟨B, hB⟩ := hY.2 q
  exact ⟨B, fun n γ => by simpa only [abs_abs] using hB n γ⟩

lemma MomBdd.add (hX : MomBdd μ X) (hY : MomBdd μ Y) : MomBdd μ fun n W γ => X n W γ + Y n W γ := by
  refine ⟨fun n γ => (hX.1 n γ).add (hY.1 n γ), fun q => ?_⟩
  obtain ⟨B₁, hB₁⟩ := hX.2 q
  obtain ⟨B₂, hB₂⟩ := hY.2 q
  refine ⟨2 ^ (q - 1) * (B₁ + B₂), fun n γ => ?_⟩
  have hle : ∀ W : Idx M n → ℝ, |X n W γ + Y n W γ| ^ q
      ≤ 2 ^ (q - 1) * (|X n W γ| ^ q + |Y n W γ| ^ q) := fun W =>
    ((pow_le_pow_left₀ (abs_nonneg _) (abs_add_le _ _) q).trans (add_pow_le (abs_nonneg _) (abs_nonneg _) q))
  have hint : Integrable (fun W : Idx M n → ℝ => 2 ^ (q - 1) * (|X n W γ| ^ q + |Y n W γ| ^ q))
      (iidLaw μ M n) := ((hB₁ n γ).1.add (hB₂ n γ).1).const_mul _
  have hm : Measurable fun W : Idx M n → ℝ => |X n W γ + Y n W γ| ^ q := by
    exact (by fun_prop : Measurable fun x : ℝ => |x| ^ q).comp ((hX.1 n γ).add (hY.1 n γ))
  refine ⟨hint.mono' hm.aestronglyMeasurable (Eventually.of_forall fun W => ?_), ?_⟩
  · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    exact hle W
  · refine (integral_mono_of_nonneg (Eventually.of_forall fun W => by positivity) hint
      (Eventually.of_forall hle)).trans ?_
    rw [integral_const_mul, integral_add (hB₁ n γ).1 (hB₂ n γ).1]
    exact mul_le_mul_of_nonneg_left (add_le_add (hB₁ n γ).2 (hB₂ n γ).2) (by positivity)

lemma MomBdd.mul (hX : MomBdd μ X) (hY : MomBdd μ Y) : MomBdd μ fun n W γ => X n W γ * Y n W γ := by
  refine ⟨fun n γ => (hX.1 n γ).mul (hY.1 n γ), fun q => ?_⟩
  obtain ⟨B₁, hB₁⟩ := hX.2 (2 * q)
  obtain ⟨B₂, hB₂⟩ := hY.2 (2 * q)
  refine ⟨(B₁ + B₂) / 2, fun n γ => ?_⟩
  have hle : ∀ W : Idx M n → ℝ, |X n W γ * Y n W γ| ^ q
      ≤ (|X n W γ| ^ (2 * q) + |Y n W γ| ^ (2 * q)) / 2 := fun W => by
    rw [abs_mul, mul_pow, pow_mul', pow_mul']
    nlinarith [sq_nonneg (|X n W γ| ^ q - |Y n W γ| ^ q)]
  have hint : Integrable (fun W : Idx M n → ℝ => (|X n W γ| ^ (2 * q) + |Y n W γ| ^ (2 * q)) / 2)
      (iidLaw μ M n) := ((hB₁ n γ).1.add (hB₂ n γ).1).div_const 2
  have hm : Measurable fun W : Idx M n → ℝ => |X n W γ * Y n W γ| ^ q := by
    exact (by fun_prop : Measurable fun x : ℝ => |x| ^ q).comp ((hX.1 n γ).mul (hY.1 n γ))
  refine ⟨hint.mono' hm.aestronglyMeasurable (Eventually.of_forall fun W => ?_), ?_⟩
  · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    exact hle W
  · refine (integral_mono_of_nonneg (Eventually.of_forall fun W => by positivity) hint
      (Eventually.of_forall hle)).trans ?_
    rw [integral_div, integral_add (hB₁ n γ).1 (hB₂ n γ).1]
    exact div_le_div_of_nonneg_right (add_le_add (hB₁ n γ).2 (hB₂ n γ).2) (by norm_num)

lemma MomBdd.const [IsProbabilityMeasure μ] (a : ℝ) : MomBdd μ (M := M) fun _ _ _ => a := by
  refine ⟨fun _ _ => measurable_const, fun q => ⟨|a| ^ q, fun n γ => ⟨integrable_const _, ?_⟩⟩⟩
  simp

lemma MomBdd.pow [IsProbabilityMeasure μ] (hY : MomBdd μ Y) (k : ℕ) : MomBdd μ fun n W γ => Y n W γ ^ k := by
  induction k with
  | zero => simpa using MomBdd.const (M := M) (μ := μ) 1
  | succ k ih => simpa only [pow_succ] using ih.mul hY

lemma MomBdd.sum [IsProbabilityMeasure μ] {ι : Type*} (s : Finset ι) {Y : ι → (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ}
    (h : ∀ i ∈ s, MomBdd μ (Y i)) : MomBdd μ fun n W γ => ∑ i ∈ s, Y i n W γ := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using MomBdd.const (M := M) (μ := μ) 0
  | insert i s hi ih =>
    simp only [sum_insert hi]
    exact (h i (mem_insert_self i s)).add (ih fun j hj => h j (mem_insert_of_mem hj))

end TensorEngine.Programs.Univ
