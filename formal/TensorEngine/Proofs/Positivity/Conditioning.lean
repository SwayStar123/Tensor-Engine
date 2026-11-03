/- Product-space conditioning for fresh-weight backward sums (`fresh_weight_conditioning` and
   `fresh_weight_conditioning_sum` in `Proofs/Positivity.lean`): a contribution odd in a weight drawn independently from
   a negation-invariant law (the standard Gaussian init law) is conditionally centred against everything else, which
   gives the two hypotheses of `centred_sum_noncancel`; several such contributions, one weight each, by induction. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Poincare.EfronStein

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

/-- E[AB] = 0 and E|A + B| = E|A - B| give E(A + B)² = EA² + EB² and E|A| ≤ E|A + B|. -/
lemma centred_sum {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (A B : Ω → ℝ)
    (hA : MemLp A 2) (hB : MemLp B 2) (hcross : ∫ ω, A ω * B ω = 0)
    (hsymm : ∫ ω, |A ω + B ω| = ∫ ω, |A ω - B ω|) :
    ∫ ω, (A ω + B ω) ^ 2 = (∫ ω, (A ω) ^ 2) + ∫ ω, (B ω) ^ 2 ∧ ∫ ω, |A ω| ≤ ∫ ω, |A ω + B ω| := by
  constructor
  · rw [Poincare.integral_add_sq hA hB, hcross]
    ring
  · have hab : Integrable (fun ω => |A ω + B ω|) := (hA.add hB).integrable (by norm_num) |>.norm
    have hdiff : Integrable (fun ω => |A ω - B ω|) := (hA.sub hB).integrable (by norm_num) |>.norm
    have hpoint : ∀ ω, 2 * |A ω| ≤ |A ω + B ω| + |A ω - B ω| := by
      intro ω
      calc
        2 * |A ω| = |(A ω + B ω) + (A ω - B ω)| := by
          rw [show (A ω + B ω) + (A ω - B ω) = 2 * A ω by ring, abs_mul]
          norm_num
        _ ≤ _ := abs_add_le _ _
    have hint := integral_mono ((hA.integrable (by norm_num)).norm.const_mul 2) (hab.add hdiff) hpoint
    rw [integral_const_mul] at hint
    change 2 * ∫ ω, |A ω| ≤ ∫ ω, |A ω + B ω| + |A ω - B ω| at hint
    rw [integral_add hab hdiff, hsymm] at hint
    linarith

/-- Parts B_i, each odd under its own measure-preserving T_i and invariant under the others' T_j, around an A invariant
under every T_i: E(A + Σ_S B_i)² = EA² + Σ_S EB_i² and E|A| ≤ E|A + Σ_S B_i| (`centred_sum` once per part). -/
lemma odd_sum {Z ι : Type*} [MeasureSpace Z] [IsProbabilityMeasure (volume : Measure Z)] [DecidableEq ι]
    (T : ι → Z ≃ᵐ Z) (hT : ∀ i, MeasurePreserving (T i) volume volume) (A : Z → ℝ) (B : ι → Z → ℝ)
    (hA : MemLp A 2) (hB : ∀ i, MemLp (B i) 2) (hAT : ∀ i z, A (T i z) = A z)
    (hBT : ∀ i j z, B j (T i z) = if j = i then -B j z else B j z) (S : Finset ι) :
    ∫ z, (A z + ∑ i ∈ S, B i z) ^ 2 = (∫ z, (A z) ^ 2) + ∑ i ∈ S, ∫ z, (B i z) ^ 2 ∧
      ∫ z, |A z| ≤ ∫ z, |A z + ∑ i ∈ S, B i z| := by
  induction S using Finset.induction_on with
  | empty => simp
  | insert j S hj ih =>
    have hA' : MemLp (fun z => A z + ∑ i ∈ S, B i z) 2 := hA.add (memLp_finsetSum _ fun i _ => hB i)
    have hinv : ∀ z, A (T j z) + ∑ i ∈ S, B i (T j z) = A z + ∑ i ∈ S, B i z := by
      intro z
      rw [hAT]
      congr 1
      refine Finset.sum_congr rfl fun i hi => ?_
      simp [hBT, show i ≠ j from fun h => hj (h ▸ hi)]
    have hodd : ∀ z, B j (T j z) = -B j z := fun z => by simp [hBT]
    obtain ⟨hc, hs⟩ := odd_involution (T j) (hT j) (fun z => A z + ∑ i ∈ S, B i z) (B j) hinv hodd
    obtain ⟨hsq, habs⟩ := centred_sum _ (B j) hA' (hB j) hc hs
    have hsplit : ∀ z, A z + ∑ i ∈ insert j S, B i z = (A z + ∑ i ∈ S, B i z) + B j z := fun z => by
      rw [Finset.sum_insert hj]
      ring
    simp_rw [hsplit, Finset.sum_insert hj]
    refine ⟨?_, ih.2.trans habs⟩
    rw [hsq, ih.1]
    ring

/-- Negating the i-th weight of a family preserves the product of the Gaussian weight laws. -/
lemma weightLaws_flip {K : ℕ} (m n : Fin K → ℕ) (i : Fin K) :
    MeasurePreserving (fun (W : (j : Fin K) → Fin (m j) → Fin (n j) → ℝ) j => if j = i then -W j else W j)
      (Measure.pi fun j => Limits.weightLaw (m j) (n j)) (Measure.pi fun j => Limits.weightLaw (m j) (n j)) := by
  have hx : ∀ (a b : ℕ) (p : Prop) [Decidable p],
      MeasurePreserving (fun w : Fin a → Fin b → ℝ => if p then -w else w) (Limits.weightLaw a b)
        (Limits.weightLaw a b) := by
    intro a b p _
    by_cases hp : p
    · simp only [hp, ite_true]
      exact weightLaw_neg a b
    · simp only [hp, ite_false]
      exact MeasurePreserving.id _
  exact measurePreserving_pi _ _ fun j => hx (m j) (n j) (j = i)

/-- `weightLaws_flip` as a measurable involution. -/
def weightsFlip {K : ℕ} (m n : Fin K → ℕ) (i : Fin K) :
    ((j : Fin K) → Fin (m j) → Fin (n j) → ℝ) ≃ᵐ ((j : Fin K) → Fin (m j) → Fin (n j) → ℝ) where
  toFun W j := if j = i then -W j else W j
  invFun W j := if j = i then -W j else W j
  left_inv W := funext fun j => by by_cases h : j = i <;> simp [h]
  right_inv W := funext fun j => by by_cases h : j = i <;> simp [h]
  measurable_toFun := (weightLaws_flip m n i).measurable
  measurable_invFun := (weightLaws_flip m n i).measurable

lemma dot_linearT_neg {m n : ℕ} (k : ℝ) (W : Fin m → Fin n → ℝ) (c : Fin n → ℝ) (g : Fin m → ℝ) :
    Ops.dot n c (Ops.linearT k (-W) g) = -Ops.dot n c (Ops.linearT k W g) := by
  simp only [Ops.dot_eq, Ops.linearT_apply, Pi.neg_apply, mul_neg, neg_mul, Finset.sum_neg_distrib]

/-- K fresh parts B_i = c_i · linearT k_i W_i g_i, one independent Gaussian weight each (the product of the K weight
laws), (k_i, c_i, g_i) and A functions of ω only: E B_i² = E[k_i² |c_i|² |g_i|²], E(A + Σ B_i)² = EA² + Σ EB_i² and
E|A + Σ B_i| ≥ E|A|. -/
lemma fresh_sum {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] {K : ℕ}
    (m n : Fin K → ℕ) (A : Ω → ℝ) (k : Fin K → Ω → ℝ) (c : (i : Fin K) → Ω → Fin (n i) → ℝ)
    (g : (i : Fin K) → Ω → Fin (m i) → ℝ) (hA : MemLp A 2 μ)
    (hF : ∀ i a b, MemLp (fun ω => k i ω * c i ω b * g i ω a) 2 μ) :
    let P := μ.prod (Measure.pi fun i => Limits.weightLaw (m i) (n i))
    let B := fun (i : Fin K) (z : Ω × ((j : Fin K) → Fin (m j) → Fin (n j) → ℝ)) =>
      Ops.dot (n i) (c i z.1) (Ops.linearT (k i z.1) (z.2 i) (g i z.1))
    (∀ i, ∫ z, (B i z) ^ 2 ∂P = ∫ ω, k i ω ^ 2 * (∑ b, c i ω b ^ 2) * ∑ a, g i ω a ^ 2 ∂μ) ∧
    ∫ z, (A z.1 + ∑ i, B i z) ^ 2 ∂P = (∫ ω, (A ω) ^ 2 ∂μ) + ∑ i, ∫ z, (B i z) ^ 2 ∂P ∧
    ∫ ω, |A ω| ∂μ ≤ ∫ z, |A z.1 + ∑ i, B i z| ∂P := by
  intro P B
  have hproj : ∀ i, MeasurePreserving (Prod.map id (fun W : (j : Fin K) → Fin (m j) → Fin (n j) → ℝ => W i)) P
      (μ.prod (Limits.weightLaw (m i) (n i))) := fun i =>
    (MeasurePreserving.id μ).prod (measurePreserving_eval (fun j => Limits.weightLaw (m j) (n j)) i)
  have hB : ∀ i, MemLp (B i) 2 P := fun i =>
    (fresh_memLp μ (k i) (c i) (g i) (hF i)).comp_measurePreserving (hproj i)
  have hsq : ∀ i, ∫ z, (B i z) ^ 2 ∂P = ∫ ω, k i ω ^ 2 * (∑ b, c i ω b ^ 2) * ∑ a, g i ω a ^ 2 ∂μ := by
    intro i
    have hmeas : AEStronglyMeasurable
        (fun z : Ω × (Fin (m i) → Fin (n i) → ℝ) => (Ops.dot (n i) (c i z.1) (Ops.linearT (k i z.1) z.2 (g i z.1))) ^ 2)
        (Measure.map (Prod.map id fun W : (j : Fin K) → Fin (m j) → Fin (n j) → ℝ => W i) P) := by
      rw [(hproj i).map_eq]
      exact (fresh_memLp μ (k i) (c i) (g i) (hF i)).aestronglyMeasurable.pow 2
    have h := integral_map (hproj i).measurable.aemeasurable hmeas
    rw [(hproj i).map_eq] at h
    rw [← fresh_sq μ (k i) (c i) (g i) (hF i)]
    exact h.symm
  let T : Fin K → (Ω × ((j : Fin K) → Fin (m j) → Fin (n j) → ℝ)) ≃ᵐ
      (Ω × ((j : Fin K) → Fin (m j) → Fin (n j) → ℝ)) := fun i =>
    MeasurableEquiv.prodCongr (MeasurableEquiv.refl Ω) (weightsFlip m n i)
  have hT : ∀ i, MeasurePreserving (T i) P P := fun i => (MeasurePreserving.id μ).prod (weightLaws_flip m n i)
  have hBT : ∀ i j z, B j (T i z) = if j = i then -B j z else B j z := by
    intro i j z
    have hz : T i z = (z.1, fun l => if l = i then -z.2 l else z.2 l) := rfl
    by_cases h : j = i
    · subst h
      simp only [hz, B, ite_true, dot_linearT_neg]
    · simp only [hz, B, h, ite_false]
  -- `odd_sum` is stated on `volume`: make P the volume of the product space
  let _ : MeasureSpace (Ω × ((j : Fin K) → Fin (m j) → Fin (n j) → ℝ)) := ⟨P⟩
  have : IsProbabilityMeasure (volume : Measure (Ω × ((j : Fin K) → Fin (m j) → Fin (n j) → ℝ))) :=
    inferInstanceAs (IsProbabilityMeasure P)
  obtain ⟨hsum, habs⟩ := odd_sum T hT (fun z => A z.1) B (hA.comp_fst _) hB (fun _ _ => rfl) hBT Finset.univ
  have hfst : ∀ f : Ω → ℝ, ∫ z, f z.1 ∂P = ∫ ω, f ω ∂μ := fun f => by
    simp [P, integral_fun_fst]
  refine ⟨hsq, ?_, ?_⟩
  · rw [← hfst fun ω => (A ω) ^ 2]
    exact hsum
  · rw [← hfst fun ω => |A ω|]
    exact habs

end TensorEngine.Positivity
