/- Polynomial moments of the limit row law (P76 §5.2; gap G5a).

   Polynomially bounded functions form an algebra containing the constants, the coordinates and, for polynomially
   bounded φ, the inputs and m_*. The limit law μ_k has every polynomial moment E(1 + ‖u‖)^p < ∞
   (`polyMoments_limLaw`): with |m_*(u)| ≤ A(1 + ‖u‖)^d,
   1 + ‖(u, m_*(u) + √q_* z)‖ ≤ (1 + A + √q_*)(1 + ‖u‖)^(d+1)(1 + |z|).
   So every Borel polynomially bounded function is μ_k-integrable. -/
import TensorEngine.Proofs.Programs.Measurable.Limit
import TensorEngine.Proofs.Limits.GaussianRows

open Finset MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- |f(u)| ≤ A(1 + ‖u‖)^p. -/
def PolyBounded {k : ℕ} (f : (Fin k → ℝ) → ℝ) : Prop := ∃ A : ℝ, ∃ p : ℕ, ∀ u, |f u| ≤ A * (1 + ‖u‖) ^ p

section PB

variable {k : ℕ} {f g : (Fin k → ℝ) → ℝ}

lemma one_le_one_add_norm (u : Fin k → ℝ) : 1 ≤ 1 + ‖u‖ := le_add_of_nonneg_right (norm_nonneg u)

/-- A polynomial bound with a nonnegative constant. -/
lemma PolyBounded.exists_nonneg (hf : PolyBounded f) : ∃ A, 0 ≤ A ∧ ∃ p : ℕ, ∀ u, |f u| ≤ A * (1 + ‖u‖) ^ p := by
  obtain ⟨A, p, h⟩ := hf
  exact ⟨A, nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (h 0)) (by positivity), p, h⟩

lemma bound_mono_pow {A : ℝ} {p q : ℕ} (hA : 0 ≤ A) (h : ∀ u, |f u| ≤ A * (1 + ‖u‖) ^ p) (hpq : p ≤ q) (u : Fin k → ℝ) :
    |f u| ≤ A * (1 + ‖u‖) ^ q :=
  (h u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (one_le_one_add_norm u) hpq) hA)

lemma PolyBounded.const (a : ℝ) : PolyBounded fun _ : Fin k → ℝ => a := ⟨|a|, 0, fun u => by simp⟩

lemma PolyBounded.add (hf : PolyBounded f) (hg : PolyBounded g) : PolyBounded fun u => f u + g u := by
  obtain ⟨A, hA, p, hp⟩ := hf.exists_nonneg
  obtain ⟨B, hB, q, hq⟩ := hg.exists_nonneg
  refine ⟨A + B, p + q, fun u => (abs_add_le _ _).trans ?_⟩
  rw [add_mul]
  exact add_le_add (bound_mono_pow hA hp (by omega) u) (bound_mono_pow hB hq (by omega) u)

lemma PolyBounded.mul (hf : PolyBounded f) (hg : PolyBounded g) : PolyBounded fun u => f u * g u := by
  obtain ⟨A, hA, p, hp⟩ := hf.exists_nonneg
  obtain ⟨B, -, q, hq⟩ := hg.exists_nonneg
  refine ⟨A * B, p + q, fun u => ?_⟩
  rw [abs_mul, pow_add, mul_mul_mul_comm]
  exact mul_le_mul (hp u) (hq u) (abs_nonneg _) (by positivity)

lemma PolyBounded.sum {ι : Type*} (S : Finset ι) {F : ι → (Fin k → ℝ) → ℝ} (hF : ∀ j ∈ S, PolyBounded (F j)) :
    PolyBounded fun u => ∑ j ∈ S, F j u := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using PolyBounded.const (k := k) 0
  | insert a S ha ih =>
    simp_rw [sum_insert ha]
    exact (hF a (mem_insert_self a S)).add (ih fun j hj => hF j (mem_insert_of_mem hj))

/-- f ∘ r is polynomially bounded for a polynomially bounded f and ‖r(u)‖ ≤ ‖u‖. -/
lemma PolyBounded.comp {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : PolyBounded f) (r : (Fin k → ℝ) → Fin m → ℝ)
    (hr : ∀ u, ‖r u‖ ≤ ‖u‖) : PolyBounded fun u => f (r u) := by
  obtain ⟨A, hA, p, h⟩ := hf.exists_nonneg
  exact ⟨A, p, fun u => (h (r u)).trans (by
    gcongr
    exact hr u)⟩

lemma PolyBounded.sub (hf : PolyBounded f) (hg : PolyBounded g) : PolyBounded fun u => f u - g u := by
  simpa [sub_eq_add_neg] using hf.add ((PolyBounded.const (-1)).mul hg)

lemma PolyBounded.pow (hf : PolyBounded f) (q : ℕ) : PolyBounded fun u => f u ^ q := by
  induction q with
  | zero => simpa using PolyBounded.const (k := k) 1
  | succ q ih => simpa only [pow_succ] using ih.mul hf

lemma PolyBounded.of_abs_le (hg : PolyBounded g) (h : ∀ u, |f u| ≤ |g u|) : PolyBounded f := by
  obtain ⟨A, p, hp⟩ := hg
  exact ⟨A, p, fun u => (h u).trans (hp u)⟩

/-- f ∘ r is polynomially bounded for a polynomially bounded f and a polynomially bounded norm of r. -/
lemma PolyBounded.comp_norm {m : ℕ} {f : (Fin m → ℝ) → ℝ} {r : (Fin k → ℝ) → Fin m → ℝ} (hf : PolyBounded f)
    (hr : PolyBounded fun u => ‖r u‖) : PolyBounded fun u => f (r u) := by
  obtain ⟨A, hA, p, hp⟩ := hf.exists_nonneg
  obtain ⟨B, hB, e, he⟩ := hr.exists_nonneg
  refine ⟨A * (1 + B) ^ p, e * p, fun u => ?_⟩
  have hx : 1 ≤ (1 + ‖u‖) ^ e := one_le_pow₀ (one_le_one_add_norm u)
  have hn : ‖r u‖ ≤ B * (1 + ‖u‖) ^ e := by simpa only [abs_norm] using he u
  have h1 : 1 + ‖r u‖ ≤ (1 + B) * (1 + ‖u‖) ^ e := by nlinarith
  calc |f (r u)| ≤ A * (1 + ‖r u‖) ^ p := hp _
    _ ≤ A * ((1 + B) * (1 + ‖u‖) ^ e) ^ p := by gcongr
    _ = _ := by
      rw [mul_pow, ← pow_mul]
      ring

lemma polyBounded_eg (j : ℕ) : PolyBounded fun u : Fin k → ℝ => eg u j := by
  refine ⟨1, 1, fun u => ?_⟩
  unfold eg
  split_ifs
  · simpa using (norm_le_pi_norm u _).trans (le_add_of_nonneg_left zero_le_one)
  · simp only [abs_zero, pow_one, one_mul]
    positivity

lemma polyBounded_inp {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} (hφ : ∀ a, PolyBounded (φ a)) (a : ℕ) :
    PolyBounded (inp σ φ k a) := by
  unfold inp
  by_cases h : a ≤ k
  · obtain ⟨A, hA, p, hp⟩ := (hφ a).exists_nonneg
    refine ⟨|σ a| * A, p, fun u => ?_⟩
    have hres : ‖fun i => u (Fin.castLE h i)‖ ≤ ‖u‖ :=
      (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _
    simp only [h, dite_true, abs_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left ((hp _).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith) p) hA)) (abs_nonneg _)
  · simpa [h] using PolyBounded.const (k := k) 0

/-- Every polynomial moment E(1 + ‖u‖)^p is finite. -/
def PolyMoments (μ : Measure (Fin k → ℝ)) : Prop := ∀ p : ℕ, Integrable (fun u => (1 + ‖u‖) ^ p) μ

variable {μ : Measure (Fin k → ℝ)}

lemma PolyMoments.integrable (hμ : PolyMoments μ) (hm : AEStronglyMeasurable f μ) (hf : PolyBounded f) :
    Integrable f μ := by
  obtain ⟨A, p, h⟩ := hf
  exact ((hμ p).const_mul A).mono' hm (Eventually.of_forall fun u => by
    rw [Real.norm_eq_abs]
    exact h u)

end PB

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ}
  (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))

include hφ in
lemma polyBounded_meanStar {k : ℕ} (ν : Measure (Fin k → ℝ)) : PolyBounded (meanStar mat tr σ φ θ ν) :=
  (PolyBounded.sum _ fun j _ => (PolyBounded.const _).mul (polyBounded_eg j)).add
    (PolyBounded.sum _ fun t _ => (PolyBounded.const _).mul (polyBounded_inp hφ t))

/-- 1 + ‖(u, m(u) + sz)‖ ≤ (1 + A + s)(1 + ‖u‖)^(d+1)(1 + |z|) for |m(u)| ≤ A(1 + ‖u‖)^d. -/
lemma one_add_norm_snoc_le {k d : ℕ} {m : (Fin k → ℝ) → ℝ} {A s : ℝ} (hA : 0 ≤ A) (hs : 0 ≤ s)
    (hm : ∀ u, |m u| ≤ A * (1 + ‖u‖) ^ d) (u : Fin k → ℝ) (z : ℝ) :
    1 + ‖Fin.snoc (α := fun _ => ℝ) u (m u + s * z)‖ ≤ (1 + A + s) * (1 + ‖u‖) ^ (d + 1) * (1 + |z|) := by
  set T := 1 + ‖u‖
  have hT : 1 ≤ T := one_le_one_add_norm u
  have hTd : T ^ d ≤ T ^ (d + 1) := pow_le_pow_right₀ hT (by omega)
  have hT1 : T ≤ T ^ (d + 1) := le_self_pow₀ hT (by omega)
  have hT0 : 1 ≤ T ^ (d + 1) := one_le_pow₀ hT
  have hz := abs_nonneg z
  have hmz : |m u + s * z| ≤ A * T ^ d + s * |z| := by
    refine (abs_add_le _ _).trans (add_le_add (hm u) ?_)
    rw [abs_mul, abs_of_nonneg hs]
  have hn := Limits.norm_snoc_le u (m u + s * z)
  nlinarith [mul_le_mul_of_nonneg_left hTd hA, mul_nonneg hA (mul_nonneg (sub_nonneg.2 hT0) hz),
    mul_nonneg (sub_nonneg.2 hT1) hz, mul_nonneg hs (mul_nonneg (sub_nonneg.2 hT0) hz),
    mul_nonneg hA (mul_nonneg (by positivity : (0 : ℝ) ≤ T ^ (d + 1)) hz), mul_nonneg hs (sub_nonneg.2 hT0),
    mul_nonneg (by positivity : (0 : ℝ) ≤ T ^ (d + 1)) hz]

/-- A Gaussian step `(u, z) ↦ (u, m u + s z)` with a polynomially bounded mean keeps every polynomial moment finite. -/
lemma polyMoments_step {k d : ℕ} {μ : Measure (Fin k → ℝ)} (hμ : PolyMoments μ) {m : (Fin k → ℝ) → ℝ} {s A : ℝ}
    (hS : Measurable fun x : (Fin k → ℝ) × ℝ => Fin.snoc (α := fun _ => ℝ) x.1 (m x.1 + s * x.2)) (hA : 0 ≤ A)
    (hs : 0 ≤ s) (hb : ∀ u, |m u| ≤ A * (1 + ‖u‖) ^ d) :
    PolyMoments ((μ.prod (gaussianReal 0 1)).map fun x => Fin.snoc (α := fun _ => ℝ) x.1 (m x.1 + s * x.2)) := by
  intro p
  refine (integrable_map_measure (by fun_prop) hS.aemeasurable).2 ?_
  refine Integrable.mono' (((hμ ((d + 1) * p)).mul_prod (Limits.integrable_one_add_abs_pow p 1)).const_mul
    ((1 + A + s) ^ p)) ((by fun_prop : Continuous fun u : Fin (k + 1) → ℝ => (1 + ‖u‖) ^ p).measurable.comp
      hS).aestronglyMeasurable (Eventually.of_forall fun x => ?_)
  rw [Function.comp_apply, Real.norm_eq_abs, abs_of_nonneg (by positivity), pow_mul, ← mul_pow, ← mul_pow,
    ← mul_assoc]
  exact pow_le_pow_left₀ (by positivity) (one_add_norm_snoc_le hA hs hb x.1 x.2) p

include hφm hφ in
/-- **Polynomial moments of the limit law** (P76 §5.2): E_μ_k(1 + ‖u‖)^p < ∞ for every p. -/
theorem polyMoments_limLaw : ∀ k, PolyMoments (limLaw mat tr σ φ θ k)
  | 0 => fun p => by
    have h : (fun u : Fin 0 → ℝ => (1 + ‖u‖) ^ p) = fun _ => 1 :=
      funext fun u => by rw [Subsingleton.elim u 0, norm_zero, add_zero, one_pow]
    rw [h, limLaw]
    exact integrable_const 1
  | k + 1 => fun p => by
    have ih := polyMoments_limLaw k
    set ν := limLaw mat tr σ φ θ k
    obtain ⟨A, hA, d, hm⟩ := (polyBounded_meanStar (mat := mat) (tr := tr) (σ := σ) (θ := θ) hφ ν).exists_nonneg
    set s := √(qStar mat tr σ φ ν)
    rw [limLaw]
    exact polyMoments_step ih (measurable_stepRow hφm ν) hA (Real.sqrt_nonneg _) hm p

end TensorEngine.Programs.Measurable
