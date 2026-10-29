/- Product-space conditioning for fresh-weight backward sums (`fresh_weight_conditioning` in `Proofs/Positivity.lean`):
   a contribution odd in a weight drawn independently from a negation-invariant law (the standard Gaussian init law)
   is conditionally centred against everything else, which gives the two hypotheses of `centred_sum_noncancel`. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.MeasureTheory.Constructions.Pi
import TensorEngine.OpsReal
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Positivity

/-- A measure-preserving equivalence fixing A and negating B gives E[AB] = 0 and E|A + B| = E|A - B|. -/
lemma odd_involution {X : Type*} [MeasurableSpace X] {μ : Measure X} (T : X ≃ᵐ X) (hT : MeasurePreserving T μ μ)
    (A B : X → ℝ) (hA : ∀ x, A (T x) = A x) (hB : ∀ x, B (T x) = -B x) :
    ∫ x, A x * B x ∂μ = 0 ∧ ∫ x, |A x + B x| ∂μ = ∫ x, |A x - B x| ∂μ := by
  constructor
  · have h := hT.integral_comp' (fun x => A x * B x)
    simp only [hA, hB, mul_neg, integral_neg] at h
    linarith
  · have h := hT.integral_comp' (fun x => |A x + B x|)
    simp only [hA, hB, ← sub_eq_add_neg] at h
    exact h.symm

/-- The iid standard Gaussian weight law is invariant under W ↦ -W. -/
lemma weightLaw_neg (m n : ℕ) :
    MeasurePreserving (MeasurableEquiv.neg (Fin m → Fin n → ℝ)) (Limits.weightLaw m n) (Limits.weightLaw m n) := by
  have h1 : MeasurePreserving (fun x : ℝ => -x) (gaussianReal 0 1) (gaussianReal 0 1) :=
    ⟨measurable_neg, by rw [gaussianReal_map_neg, neg_zero]⟩
  have h2 := measurePreserving_pi (fun _ : Fin n => gaussianReal 0 1) (fun _ => gaussianReal 0 1) (fun _ => h1)
  exact measurePreserving_pi _ _ (fun _ : Fin m => h2)

/-- A weight coordinate is square-integrable under the Gaussian weight law. -/
lemma weightLaw_coord_memLp (m n : ℕ) (i : Fin m) (j : Fin n) :
    MemLp (fun W : Fin m → Fin n → ℝ => W i j) 2 (Limits.weightLaw m n) := by
  have hi := measurePreserving_eval (fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 (1 : NNReal)) i
  have hj := measurePreserving_eval (fun _ : Fin n => gaussianReal 0 (1 : NNReal)) j
  exact (memLp_id_gaussianReal 2).comp_measurePreserving (hj.comp hi)

/-- Negating one weight coordinate preserves the Gaussian weight law. -/
lemma weightLaw_flip (m n : ℕ) (i : Fin m) (j : Fin n) :
    MeasurePreserving (fun W : Fin m → Fin n → ℝ => fun a b => if a = i ∧ b = j then -W a b else W a b)
      (Limits.weightLaw m n) (Limits.weightLaw m n) := by
  have hx : ∀ p : Prop, [Decidable p] →
      MeasurePreserving (fun x : ℝ => if p then -x else x) (gaussianReal 0 1) (gaussianReal 0 1) := by
    intro p _
    by_cases hp : p
    · simp only [hp, ite_true]
      exact ⟨measurable_neg, by rw [gaussianReal_map_neg, neg_zero]⟩
    · simp only [hp, ite_false]
      exact MeasurePreserving.id _
  exact measurePreserving_pi _ _ fun a =>
    measurePreserving_pi (fun _ : Fin n => gaussianReal 0 1) (fun _ => gaussianReal 0 1) fun b => hx (a = i ∧ b = j)

/-- Gaussian weight coordinates are orthonormal: E[W_ij W_i'j'] = 1 if (i, j) = (i', j'), else 0. -/
lemma weightLaw_cross (m n : ℕ) (p q : Fin m × Fin n) :
    ∫ W, W p.1 p.2 * W q.1 q.2 ∂(Limits.weightLaw m n) = if p = q then 1 else 0 := by
  by_cases hpq : p = q
  · subst hpq
    have hi := measurePreserving_eval (fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 (1 : NNReal)) p.1
    have hj := measurePreserving_eval (fun _ : Fin n => gaussianReal 0 (1 : NNReal)) p.2
    simp only [ite_true]
    have hmp : MeasurePreserving (Function.eval p.2 ∘ Function.eval p.1) (Limits.weightLaw m n)
        (gaussianReal 0 1) := hj.comp hi
    have hmap := integral_map (μ := Limits.weightLaw m n) hmp.measurable.aemeasurable
      (f := fun x : ℝ => x ^ 2) (by fun_prop)
    rw [hmp.map_eq, integral_sq_gaussianReal_zero] at hmap
    simpa [sq] using hmap.symm
  · simp only [hpq, ite_false]
    have hT := weightLaw_flip m n p.1 p.2
    have hmap := integral_map (μ := Limits.weightLaw m n) hT.measurable.aemeasurable
      (f := fun W : Fin m → Fin n → ℝ => W p.1 p.2 * W q.1 q.2) (by fun_prop)
    rw [hT.map_eq] at hmap
    have hq : ¬(q.1 = p.1 ∧ q.2 = p.2) := fun h => hpq (Prod.ext h.1.symm h.2.symm)
    simp only [and_self, ite_true, hq, ite_false, neg_mul, integral_neg] at hmap
    linarith

/-- B(ω, W) = c(ω) · linearT k(ω) W g(ω) is the finite sum Σ_i Σ_j (k c_j g_i)(ω) W_ij. -/
lemma fresh_expand {Ω : Type*} {m n : ℕ} (k : Ω → ℝ) (c : Ω → Fin n → ℝ) (g : Ω → Fin m → ℝ)
    (z : Ω × (Fin m → Fin n → ℝ)) :
    Ops.dot n (c z.1) (Ops.linearT (k z.1) z.2 (g z.1)) = ∑ i, ∑ j, k z.1 * c z.1 j * g z.1 i * z.2 i j := by
  simp only [Ops.dot_eq, Ops.linearT_apply, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- The fresh contribution is square-integrable on the product space when each k c_j g_i is. -/
lemma fresh_memLp {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] {m n : ℕ}
    (k : Ω → ℝ) (c : Ω → Fin n → ℝ) (g : Ω → Fin m → ℝ)
    (h : ∀ i j, MemLp (fun ω => k ω * c ω j * g ω i) 2 μ) :
    MemLp (fun z : Ω × (Fin m → Fin n → ℝ) => Ops.dot n (c z.1) (Ops.linearT (k z.1) z.2 (g z.1))) 2
      (μ.prod (Limits.weightLaw m n)) := by
  simp_rw [fresh_expand]
  refine memLp_finsetSum _ fun i _ => memLp_finsetSum _ fun j _ => ?_
  have hf := h i j
  have hw := weightLaw_coord_memLp m n i j
  have hmeas : AEStronglyMeasurable (fun z : Ω × (Fin m → Fin n → ℝ) => k z.1 * c z.1 j * g z.1 i * z.2 i j)
      (μ.prod (Limits.weightLaw m n)) :=
    hf.aestronglyMeasurable.comp_fst.mul hw.aestronglyMeasurable.comp_snd
  refine (memLp_two_iff_integrable_sq hmeas).2 ?_
  have := hf.integrable_sq.mul_prod hw.integrable_sq
  simpa only [mul_pow] using this

/-- E B² = E[k² |c|² |g|²]: the fresh contribution's second moment is the Gaussian weight averaged out. -/
lemma fresh_sq {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] {m n : ℕ}
    (k : Ω → ℝ) (c : Ω → Fin n → ℝ) (g : Ω → Fin m → ℝ)
    (h : ∀ i j, MemLp (fun ω => k ω * c ω j * g ω i) 2 μ) :
    ∫ z, (Ops.dot n (c z.1) (Ops.linearT (k z.1) z.2 (g z.1))) ^ 2 ∂(μ.prod (Limits.weightLaw m n))
      = ∫ ω, k ω ^ 2 * (∑ j, c ω j ^ 2) * ∑ i, g ω i ^ 2 ∂μ := by
  set F : Fin m × Fin n → Ω → ℝ := fun p ω => k ω * c ω p.2 * g ω p.1
  have hF : ∀ p, MemLp (F p) 2 μ := fun p => h p.1 p.2
  have hw : ∀ p : Fin m × Fin n, MemLp (fun W : Fin m → Fin n → ℝ => W p.1 p.2) 2 (Limits.weightLaw m n) :=
    fun p => weightLaw_coord_memLp m n p.1 p.2
  have hB : ∀ z : Ω × (Fin m → Fin n → ℝ), (Ops.dot n (c z.1) (Ops.linearT (k z.1) z.2 (g z.1))) ^ 2
      = ∑ p, ∑ q, (F p z.1 * F q z.1) * (z.2 p.1 p.2 * z.2 q.1 q.2) := by
    intro z
    rw [fresh_expand, ← Fintype.sum_prod_type', sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => by simp only [F]; ring
  have hint : ∀ p q, Integrable (fun z : Ω × (Fin m → Fin n → ℝ) => (F p z.1 * F q z.1) * (z.2 p.1 p.2 * z.2 q.1 q.2))
      (μ.prod (Limits.weightLaw m n)) := fun p q =>
    ((hF p).integrable_mul (hF q)).mul_prod ((hw p).integrable_mul (hw q))
  simp_rw [hB]
  rw [integral_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ => hint p q]
  rw [Finset.sum_congr rfl fun p _ => integral_finsetSum _ fun q _ => hint p q]
  rw [Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ =>
    integral_prod_mul (μ := μ) (ν := Limits.weightLaw m n) (fun ω => F p ω * F q ω)
      (fun W => W p.1 p.2 * W q.1 q.2)]
  simp_rw [weightLaw_cross, mul_ite, mul_one,
    mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  have hpt : ∀ ω, k ω ^ 2 * (∑ j, c ω j ^ 2) * ∑ i, g ω i ^ 2 = ∑ p, F p ω * F p ω := by
    intro ω
    rw [Fintype.sum_prod_type, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by simp only [F]; ring
  simp_rw [hpt]
  exact (integral_finsetSum _ fun p _ => (hF p).integrable_mul (hF p)).symm

/-- On μ ⊗ weightLaw, A(ω) and B(ω, W) = c(ω) · linearT k(ω) W g(ω) satisfy E[AB] = 0 and E|A + B| = E|A - B|. -/
lemma fresh_centred {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] {m n : ℕ}
    (A k : Ω → ℝ) (c : Ω → Fin n → ℝ) (g : Ω → Fin m → ℝ) :
    let B := fun z : Ω × (Fin m → Fin n → ℝ) => Ops.dot n (c z.1) (Ops.linearT (k z.1) z.2 (g z.1))
    ∫ z, A z.1 * B z ∂(μ.prod (Limits.weightLaw m n)) = 0 ∧
      ∫ z, |A z.1 + B z| ∂(μ.prod (Limits.weightLaw m n))
        = ∫ z, |A z.1 - B z| ∂(μ.prod (Limits.weightLaw m n)) := by
  intro B
  let T := MeasurableEquiv.prodCongr (MeasurableEquiv.refl Ω) (MeasurableEquiv.neg (Fin m → Fin n → ℝ))
  have hT : MeasurePreserving T (μ.prod (Limits.weightLaw m n)) (μ.prod (Limits.weightLaw m n)) :=
    (MeasurePreserving.id μ).prod (weightLaw_neg m n)
  refine odd_involution T hT (fun z => A z.1) B (fun _ => rfl) fun z => ?_
  have hz : T z = (z.1, -z.2) := rfl
  simp only [B, hz, fresh_expand, Pi.neg_apply, mul_neg, Finset.sum_neg_distrib]

end TensorEngine.Positivity
