/- Dropout: bounded-mask integrability, the product of two independent masks, and the three parts of
   `dropout_fresh_pair` (coherent mean, self term, variance). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Dropout.Basic

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.DropoutProofs

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- A bounded measurable factor keeps a product integrable. -/
lemma bdd_mul_integrable {a b : Ω → ℝ} (ha : Measurable a) (C : ℝ) (hC : ∀ ω, |a ω| ≤ C)
    (hb : Integrable b (volume : Measure Ω)) : Integrable (fun ω => a ω * b ω) :=
  hb.bdd_mul ha.aestronglyMeasurable
    (Filter.Eventually.of_forall fun ω => by simpa [Real.norm_eq_abs] using hC ω)

/-- `|m / q| ≤ 1 / q` for a {0, 1}-mask. -/
lemma mask_div_bound {m : Ω → ℝ} {q : ℝ} (hq : 0 < q) (h01 : ∀ ω, m ω = 0 ∨ m ω = 1) (ω : Ω) :
    |m ω / q| ≤ 1 / q := by
  rcases h01 ω with h | h <;> simp [h, abs_of_pos hq, hq.le]

/-- `|m / q - 1| ≤ 1 / q + 1`. -/
lemma centred_bound {m : Ω → ℝ} {q : ℝ} (hq : 0 < q) (h01 : ∀ ω, m ω = 0 ∨ m ω = 1) (ω : Ω) :
    |m ω / q - 1| ≤ 1 / q + 1 := by
  calc |m ω / q - 1| ≤ |m ω / q| + |(1 : ℝ)| := abs_sub _ _
    _ ≤ 1 / q + 1 := by
      rw [abs_one]
      linarith [mask_div_bound hq h01 ω]

/-- The mean of the product of two independent normalised masks is 1. -/
lemma mask_pair_integral {m m' : Ω → ℝ} {q : ℝ} (hq : 0 < q) (hm : Measurable m)
    (hm' : Measurable m') (hmq : ∫ ω, m ω = q) (hmq' : ∫ ω, m' ω = q) (hind : IndepFun m m') :
    ∫ ω, (m ω / q) * (m' ω / q) = 1 := by
  have hφ : Measurable (fun t : ℝ => t / q) := by fun_prop
  have := (hind.comp hφ hφ).integral_fun_mul_eq_mul_integral (hφ.comp hm).aestronglyMeasurable
    (hφ.comp hm').aestronglyMeasurable
  simp only [Function.comp] at this
  rw [this, integral_div, integral_div, hmq, hmq']
  field_simp

/-- The mean of the square of a normalised mask is `1 / q`. -/
lemma mask_sq_integral {m : Ω → ℝ} {q : ℝ} (hq : 0 < q)
    (h01 : ∀ ω, m ω = 0 ∨ m ω = 1) (hmq : ∫ ω, m ω = q) :
    ∫ ω, (m ω / q) ^ 2 = 1 / q := by
  have : (fun ω => (m ω / q) ^ 2) = fun ω => (1 / q ^ 2) * m ω := by
    funext ω
    have := mask_sq h01 ω
    field_simp
    linarith
  rw [this, integral_const_mul, hmq]
  field_simp

variable {n : ℕ} {q : ℝ} {m m' x x' : Fin n → Ω → ℝ}

/-- (1) the coherent mean survives a fresh mask: `E[∑ y y'] = E[∑ x x']`. -/
lemma fp_cross (hq : 0 < q)
    (hm : ∀ i, Measurable (m i)) (hm' : ∀ i, Measurable (m' i))
    (hx : ∀ i, Measurable (x i)) (hx' : ∀ i, Measurable (x' i))
    (hx2 : ∀ i, MemLp (x i) 2) (hx2' : ∀ i, MemLp (x' i) 2)
    (h01 : ∀ i ω, m i ω = 0 ∨ m i ω = 1) (h01' : ∀ i ω, m' i ω = 0 ∨ m' i ω = 1)
    (hmq : ∀ i, ∫ ω, m i ω = q) (hmq' : ∀ i, ∫ ω, m' i ω = q)
    (hI : iIndepFun (Sum.elim m m'))
    (hind : IndepFun (fun ω (p : Fin n ⊕ Fin n) => Sum.elim m m' p ω) (fun ω j => (x j ω, x' j ω))) :
    ∫ ω, ∑ i, (m i ω * x i ω / q) * (m' i ω * x' i ω / q) = ∫ ω, ∑ i, x i ω * x' i ω := by
  have hMeas : Measurable (fun ω (p : Fin n ⊕ Fin n) => Sum.elim m m' p ω) :=
    Measurable.of_eval fun p => by cases p <;> simp [hm, hm']
  have hZ : Measurable (fun ω j => (x j ω, x' j ω)) :=
    Measurable.of_eval fun j => (hx j).prodMk (hx' j)
  have hxx : ∀ i, Integrable (fun ω => x i ω * x' i ω) (volume : Measure Ω) :=
    fun i => (hx2 i).integrable_mul (hx2' i)
  have hpair : ∀ i, IndepFun (m i) (m' i) := fun i => hI.indepFun Sum.inl_ne_inr
  have e : ∀ i, (fun ω => (m i ω * x i ω / q) * (m' i ω * x' i ω / q))
      = fun ω => (m i ω / q * (m' i ω / q)) * (x i ω * x' i ω) := by
    intro i; funext ω; ring
  have hint : ∀ i, Integrable (fun ω => (m i ω * x i ω / q) * (m' i ω * x' i ω / q))
      (volume : Measure Ω) := by
    intro i
    rw [e i]
    refine bdd_mul_integrable (by have := hm i; have := hm' i; fun_prop) (1 / q * (1 / q))
      (fun ω => ?_) (hxx i)
    rw [abs_mul]
    exact mul_le_mul (mask_div_bound hq (h01 i) ω) (mask_div_bound hq (h01' i) ω) (abs_nonneg _)
      (by positivity)
  rw [integral_finsetSum _ (fun i _ => hint i), integral_finsetSum _ (fun i _ => hxx i)]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hg : Measurable (fun v : Fin n ⊕ Fin n → ℝ => v (Sum.inl i) / q * (v (Sum.inr i) / q)) := by
    fun_prop
  have hh : Measurable (fun v : Fin n → ℝ × ℝ => (v i).1 * (v i).2) := by fun_prop
  have := factor hMeas hZ hind hg hh
  simp only [Sum.elim_inl, Sum.elim_inr] at this
  rw [e i, this]
  have h1 := mask_pair_integral hq (hm i) (hm' i) (hmq i) (hmq' i) (hpair i)
  rw [h1, one_mul]

/-- (2) the self term is inflated by `1 / q = 1 + r²`. -/
lemma fp_self (hq : 0 < q)
    (hm : ∀ i, Measurable (m i)) (hm' : ∀ i, Measurable (m' i))
    (hx : ∀ i, Measurable (x i)) (hx' : ∀ i, Measurable (x' i))
    (hx2 : ∀ i, MemLp (x i) 2)
    (h01 : ∀ i ω, m i ω = 0 ∨ m i ω = 1)
    (hmq : ∀ i, ∫ ω, m i ω = q)
    (hind : IndepFun (fun ω (p : Fin n ⊕ Fin n) => Sum.elim m m' p ω) (fun ω j => (x j ω, x' j ω))) :
    ∫ ω, ∑ i, (m i ω * x i ω / q) ^ 2 = (1 + (1 - q) / q) * ∫ ω, ∑ i, (x i ω) ^ 2 := by
  have hMeas : Measurable (fun ω (p : Fin n ⊕ Fin n) => Sum.elim m m' p ω) :=
    Measurable.of_eval fun p => by cases p <;> simp [hm, hm']
  have hZ : Measurable (fun ω j => (x j ω, x' j ω)) :=
    Measurable.of_eval fun j => (hx j).prodMk (hx' j)
  have hxx : ∀ i, Integrable (fun ω => (x i ω) ^ 2) (volume : Measure Ω) :=
    fun i => (hx2 i).integrable_sq
  have e : ∀ i, (fun ω => (m i ω * x i ω / q) ^ 2)
      = fun ω => (m i ω / q) ^ 2 * (x i ω) ^ 2 := by
    intro i; funext ω; ring
  have hint : ∀ i, Integrable (fun ω => (m i ω * x i ω / q) ^ 2) (volume : Measure Ω) := by
    intro i
    rw [e i]
    refine bdd_mul_integrable (by have := hm i; fun_prop) (1 / q * (1 / q)) (fun ω => ?_) (hxx i)
    rw [← sq, abs_pow]
    have := mask_div_bound hq (h01 i) ω
    exact pow_le_pow_left₀ (abs_nonneg _) this 2
  rw [integral_finsetSum _ (fun i _ => hint i), integral_finsetSum _ (fun i _ => hxx i),
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hg : Measurable (fun v : Fin n ⊕ Fin n → ℝ => (v (Sum.inl i) / q) ^ 2) := by fun_prop
  have hh : Measurable (fun v : Fin n → ℝ × ℝ => (v i).1 ^ 2) := by fun_prop
  have := factor hMeas hZ hind hg hh
  simp only [Sum.elim_inl] at this
  rw [e i, this]
  have h1 := mask_sq_integral hq (h01 i) (hmq i)
  rw [h1]
  have : 1 + (1 - q) / q = 1 / q := by field_simp; ring
  rw [this]

/-- (3) the variance of the fresh-mask sum with deterministic inputs. -/
lemma fp_variance (hq : 0 < q)
    (hm : ∀ i, Measurable (m i)) (hm' : ∀ i, Measurable (m' i))
    (h01 : ∀ i ω, m i ω = 0 ∨ m i ω = 1) (h01' : ∀ i ω, m' i ω = 0 ∨ m' i ω = 1)
    (hmq : ∀ i, ∫ ω, m i ω = q) (hmq' : ∀ i, ∫ ω, m' i ω = q)
    (hI : iIndepFun (Sum.elim m m')) (a b : Fin n → ℝ) :
    variance (fun ω => ∑ i, (m i ω * a i / q) * (m' i ω * b i / q)) volume
      = ∑ i, (a i) ^ 2 * (b i) ^ 2 * (1 / q ^ 2 - 1) := by
  set k : Fin n → ℝ := fun i => a i * b i / q ^ 2 with hk
  set X : Fin n → Ω → ℝ := fun i ω => k i * (m i ω * m' i ω) with hX
  have hfun : (fun ω => ∑ i, (m i ω * a i / q) * (m' i ω * b i / q))
      = ∑ i ∈ Finset.univ, X i := by
    funext ω
    rw [Finset.sum_apply]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [hX, hk]
    field_simp
  have hP : ∀ i, Measurable (fun ω => m i ω * m' i ω) := fun i => (hm i).mul (hm' i)
  have hPbound : ∀ i ω, |m i ω * m' i ω| ≤ 1 := by
    intro i ω
    rcases h01 i ω with h | h <;> rcases h01' i ω with h' | h' <;> simp [h, h']
  have hmem : ∀ i, MemLp (X i) 2 (volume : Measure Ω) := by
    intro i
    refine MemLp.of_bound (((hP i).const_mul (k i)).aestronglyMeasurable) (|k i|)
      (Filter.Eventually.of_forall fun ω => ?_)
    simp only [hX, Real.norm_eq_abs]
    rw [abs_mul (k i)]
    calc |k i| * |m i ω * m' i ω| ≤ |k i| * 1 :=
          mul_le_mul_of_nonneg_left (hPbound i ω) (abs_nonneg _)
      _ = |k i| := mul_one _
  have hMeasE : ∀ p, Measurable (Sum.elim m m' p) := fun p => by cases p <;> simp [hm, hm']
  have hpair : Set.Pairwise (↑(Finset.univ : Finset (Fin n))) fun i j => IndepFun (X i) (X j) := by
    intro i _ j _ hij
    have hST : Disjoint ({Sum.inl i, Sum.inr i} : Finset (Fin n ⊕ Fin n))
        {Sum.inl j, Sum.inr j} := by
      simp [Finset.disjoint_left]
      intro h
      exact absurd h hij
    have := hI.indepFun_finset _ _ hST hMeasE
    have hφ : ∀ l : Fin n, Measurable
        (fun u : ({Sum.inl l, Sum.inr l} : Finset (Fin n ⊕ Fin n)) → ℝ =>
          k l * (u ⟨Sum.inl l, by simp⟩ * u ⟨Sum.inr l, by simp⟩)) := by
      intro l
      fun_prop
    exact this.comp (hφ i) (hφ j)
  rw [hfun, IndepFun.variance_sum (fun i _ => hmem i) hpair]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hmm : ∫ ω, m i ω * m' i ω = q * q := by
    have := (hI.indepFun (Sum.inl_ne_inr (a := i) (b := i))).integral_fun_mul_eq_mul_integral
      (hm i).aestronglyMeasurable (hm' i).aestronglyMeasurable
    simpa [hmq i, hmq' i] using this
  have hPmem : MemLp (fun ω => m i ω * m' i ω) 2 (volume : Measure Ω) := by
    refine MemLp.of_bound ((hP i).aestronglyMeasurable) 1 (Filter.Eventually.of_forall fun ω => ?_)
    simpa [Real.norm_eq_abs] using hPbound i ω
  have hsq : ∫ ω, (m i ω * m' i ω) ^ 2 = q * q := by
    rw [← hmm]
    refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
    simp only
    rcases h01 i ω with h | h <;> rcases h01' i ω with h' | h' <;> simp [h, h']
  have hv : variance (X i) volume = k i ^ 2 * variance (fun ω => m i ω * m' i ω) volume :=
    variance_const_mul (k i) _ _
  rw [hv, variance_eq_sub hPmem]
  simp only [Pi.pow_apply]
  rw [hsq, hmm]
  simp only [hk]
  field_simp

end TensorEngine.DropoutProofs
