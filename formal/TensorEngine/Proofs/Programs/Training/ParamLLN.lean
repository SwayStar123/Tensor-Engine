/- A law of large numbers with a random scalar parameter, for the rows of an iid N(0, 1) array (the analytic
   core of one training step; Tensor Programs' "Moment" instruction in its simplest form).

   * `lln_memLp`: (1/n) Σ_i f(E i) → E f(ξ) in probability, f ∈ L²(N(0, I_k)) (Chebyshev).
   * `lln_param`: if θ_n → θ* in probability and |Ψ(θ, r) − Ψ(θ*, r)| ≤ |θ − θ*| K(r) near θ*, with
     Ψ(θ*, ·), K ∈ L², then (1/n) Σ_i Ψ(θ_n, E i) → E Ψ(θ*, ξ). θ_n may depend on the whole array (it is
     e.g. the loss gradient χ = ℓ'(f), f itself a row average): no independence between θ_n and the rows is
     needed, only the local Lipschitz bound in θ.
   * `lln_affine`: the instance Ψ(θ, r) = (a(r) − θ b(r)) φ(e(r) − θ g(r)) with φ Lipschitz and a, b, e, g
     measurable of linear growth (no continuity of a, b, e, g needed: g may contain relu'). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Master

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

/-- LLN for the rows: (1/n) Σ_i f(E i) → E f(ξ) in probability, f square integrable. -/
lemma lln_memLp {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : MemLp f 2 (stdPi k)) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => (∑ i, f (E i)) / n) (∫ r, f r ∂(stdPi k)) := by
  refine CvP.of_le (fun ε n => ENNReal.ofReal (Var[f; stdPi k] / (n * ε ^ 2))) (fun ε hε => ?_)
    (fun ε hε => ?_)
  · rw [← ENNReal.ofReal_zero]
    refine ENNReal.tendsto_ofReal ?_
    have : Tendsto (fun n : ℕ => Var[f; stdPi k] / ε ^ 2 / (n : ℝ)) atTop (𝓝 0) :=
      tendsto_const_div_atTop_nhds_zero_nat _
    refine this.congr fun n => ?_
    rw [div_div, mul_comm (ε ^ 2)]
  · filter_upwards [eventually_gt_atTop 0] with n hn
    rw [weightLaw_eq_pi]
    exact lln_pi_gen (stdPi k) hf hn hε

/-- A function bounded by C (1 + ‖r‖)² is square integrable under N(0, I_k). -/
lemma memLp_of_sq_bound {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : AEStronglyMeasurable f (stdPi k)) (C : ℝ)
    (hb : ∀ r, |f r| ≤ C * (1 + ‖r‖) ^ 2) : MemLp f 2 (stdPi k) := by
  have hg : MemLp (fun r : Fin k → ℝ => C * (1 + ‖r‖) ^ (1 + 1)) 2 (stdPi k) :=
    (memLp_two_of_pl (Limits.pseudoLipschitz_one_add_norm_pow (k := k) 1)).const_mul C
  refine hg.of_le hf (Eventually.of_forall fun r => ?_)
  rw [Real.norm_eq_abs, Real.norm_eq_abs]
  exact (hb r).trans (le_abs_self _)

lemma continuous_of_lip {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) : Continuous φ :=
  (LipschitzWith.of_dist_le_mul (K := Lφ.toNNReal) fun x y => by
    rw [Real.dist_eq, Real.dist_eq]
    exact (hφ x y).trans (mul_le_mul_of_nonneg_right (Real.le_coe_toNNReal Lφ) (abs_nonneg _))).continuous

lemma lip_nonneg {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) : 0 ≤ Lφ := by
  have h := hφ 1 0
  norm_num at h
  exact (abs_nonneg _).trans h

lemma abs_le_of_lip {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (x : ℝ) :
    |φ x| ≤ |φ 0| + Lφ * |x| := by
  have h := hφ x 0
  rw [sub_zero] at h
  have := abs_sub_abs_le_abs_sub (φ x) (φ 0)
  linarith

/-- **LLN with a random scalar parameter.** -/
theorem lln_param {k : ℕ} (Ψ : ℝ → (Fin k → ℝ) → ℝ) (θs : ℝ) (K : (Fin k → ℝ) → ℝ)
    (hΨ : MemLp (Ψ θs) 2 (stdPi k)) (hK : MemLp K 2 (stdPi k))
    (hlip : ∀ θ r, |θ - θs| ≤ 1 → |Ψ θ r - Ψ θs r| ≤ |θ - θs| * K r)
    {θ : ∀ n, (Fin n → Fin k → ℝ) → ℝ} (hθ : CvP (fun n => Limits.weightLaw n k) θ θs) :
    CvP (fun n => Limits.weightLaw n k) (fun n E => (∑ i, Ψ (θ n E) (E i)) / n)
      (∫ r, Ψ θs r ∂(stdPi k)) := by
  have hA := lln_memLp hΨ
  have hB := lln_memLp hK
  set a := ∫ r, Ψ θs r ∂(stdPi k)
  set b := ∫ r, K r ∂(stdPi k)
  intro ε hε
  set δ : ℝ := min 1 (ε / (2 * (|b| + 1))) with hδ
  have hδ0 : 0 < δ := lt_min one_pos (div_pos hε (by positivity))
  have hδ1 : δ ≤ 1 := min_le_left _ _
  have hδb : δ * (|b| + 1) ≤ ε / 2 := by
    have h1 : δ ≤ ε / (2 * (|b| + 1)) := min_le_right _ _
    calc δ * (|b| + 1) ≤ ε / (2 * (|b| + 1)) * (|b| + 1) := by gcongr
      _ = ε / 2 := by field_simp
  have hsub : ∀ n, {E : Fin n → Fin k → ℝ | ε ≤ |(∑ i, Ψ (θ n E) (E i)) / n - a|}
      ⊆ ({E | ε / 2 ≤ |(∑ i, Ψ θs (E i)) / n - a|} ∪ {E | δ ≤ |θ n E - θs|})
        ∪ {E | 1 ≤ |(∑ i, K (E i)) / n - b|} := by
    intro n E hE
    by_contra hc
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hc hE
    obtain ⟨⟨hA', hθ'⟩, hB'⟩ := hc
    have hθ1 : |θ n E - θs| ≤ 1 := hθ'.le.trans hδ1
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have hBle : (∑ i, K (E i)) / n ≤ |b| + 1 := by
      have := (abs_lt.1 hB').2
      linarith [le_abs_self b]
    have hdiff : |(∑ i, Ψ (θ n E) (E i)) / n - (∑ i, Ψ θs (E i)) / n|
        ≤ |θ n E - θs| * ((∑ i, K (E i)) / n) := by
      rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib, mul_div_assoc', Finset.mul_sum]
      exact div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
        (sum_le_sum fun i _ => hlip _ _ hθ1)) hn
    have h1 : |θ n E - θs| * ((∑ i, K (E i)) / n) ≤ |θ n E - θs| * (|b| + 1) :=
      mul_le_mul_of_nonneg_left hBle (abs_nonneg _)
    have h2 : |θ n E - θs| * (|b| + 1) < δ * (|b| + 1) := mul_lt_mul_of_pos_right hθ' (by positivity)
    have h3 := abs_sub_le ((∑ i, Ψ (θ n E) (E i)) / n) ((∑ i, Ψ θs (E i)) / n) a
    linarith
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using ((hA (ε / 2) (by positivity)).add (hθ δ hδ0)).add (hB 1 one_pos))
    (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => (measure_mono (hsub n)).trans
      ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _)))

/-- The local Lipschitz bound in θ for Ψ(θ) = (a − θ b) φ(e − θ g), φ Lipschitz. -/
lemma affine_bound {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (a b e g θ θs : ℝ)
    (h1 : |θ - θs| ≤ 1) :
    |(a - θ * b) * φ (e - θ * g) - (a - θs * b) * φ (e - θs * g)|
      ≤ |θ - θs| * ((|a| + (|θs| + 1) * |b|) * Lφ * |g| + |b| * (|φ 0| + Lφ * (|e| + |θs| * |g|))) := by
  have hL := lip_nonneg hφ
  have e1 : (a - θ * b) * φ (e - θ * g) - (a - θs * b) * φ (e - θs * g)
      = (a - θ * b) * (φ (e - θ * g) - φ (e - θs * g)) + (θs - θ) * b * φ (e - θs * g) := by ring
  have hθ : |θ| ≤ |θs| + 1 := by
    have := abs_sub_abs_le_abs_sub θ θs
    linarith
  have t1 : |a - θ * b| ≤ |a| + (|θs| + 1) * |b| := by
    calc |a - θ * b| ≤ |a| + |θ * b| := abs_sub _ _
      _ = |a| + |θ| * |b| := by rw [abs_mul]
      _ ≤ |a| + (|θs| + 1) * |b| := by gcongr
  have t2 : |φ (e - θ * g) - φ (e - θs * g)| ≤ Lφ * (|θ - θs| * |g|) := by
    refine (hφ _ _).trans (le_of_eq ?_)
    rw [show e - θ * g - (e - θs * g) = -((θ - θs) * g) by ring, abs_neg, abs_mul]
  have t3 : |φ (e - θs * g)| ≤ |φ 0| + Lφ * (|e| + |θs| * |g|) := by
    refine (abs_le_of_lip hφ _).trans ?_
    gcongr
    calc |e - θs * g| ≤ |e| + |θs * g| := abs_sub _ _
      _ = |e| + |θs| * |g| := by rw [abs_mul]
  rw [e1]
  calc |(a - θ * b) * (φ (e - θ * g) - φ (e - θs * g)) + (θs - θ) * b * φ (e - θs * g)|
      ≤ |a - θ * b| * |φ (e - θ * g) - φ (e - θs * g)| + |θ - θs| * |b| * |φ (e - θs * g)| := by
        refine (abs_add_le _ _).trans (le_of_eq ?_)
        rw [abs_mul, abs_mul, abs_mul, abs_sub_comm θs θ]
    _ ≤ (|a| + (|θs| + 1) * |b|) * (Lφ * (|θ - θs| * |g|))
        + |θ - θs| * |b| * (|φ 0| + Lφ * (|e| + |θs| * |g|)) := by gcongr
    _ = _ := by ring

/-- **LLN for (a − θ b) φ(e − θ g) at a random θ.** φ Lipschitz; a, b, e, g measurable with linear growth. -/
theorem lln_affine {k : ℕ} {φ : ℝ → ℝ} {Lφ : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    {a b e g : (Fin k → ℝ) → ℝ} (ha : Measurable a) (hb : Measurable b) (he : Measurable e)
    (hg : Measurable g) {D : ℝ} (hab : ∀ r, |a r| ≤ D * (1 + ‖r‖)) (hbb : ∀ r, |b r| ≤ D * (1 + ‖r‖))
    (heb : ∀ r, |e r| ≤ D * (1 + ‖r‖)) (hgb : ∀ r, |g r| ≤ D * (1 + ‖r‖))
    (θs : ℝ) {θ : ∀ n, (Fin n → Fin k → ℝ) → ℝ} (hθ : CvP (fun n => Limits.weightLaw n k) θ θs) :
    CvP (fun n => Limits.weightLaw n k)
      (fun n E => (∑ i, (a (E i) - θ n E * b (E i)) * φ (e (E i) - θ n E * g (E i))) / n)
      (∫ r, (a r - θs * b r) * φ (e r - θs * g r) ∂(stdPi k)) := by
  have hL := lip_nonneg hφ
  have hφc := continuous_of_lip hφ
  have hD : 0 ≤ D := by
    have := hab 0
    simp only [norm_zero, add_zero, mul_one] at this
    exact (abs_nonneg _).trans this
  set K : (Fin k → ℝ) → ℝ := fun r =>
    (|a r| + (|θs| + 1) * |b r|) * Lφ * |g r| + |b r| * (|φ 0| + Lφ * (|e r| + |θs| * |g r|)) with hKdef
  have hK0 : ∀ r, 0 ≤ K r := fun r => by positivity
  -- the quadratic bounds
  have hsq : ∀ r : Fin k → ℝ, (1 + ‖r‖) ≤ (1 + ‖r‖) ^ 2 := fun r => by
    have : 1 ≤ 1 + ‖r‖ := by linarith [norm_nonneg r]
    nlinarith
  have hKb : ∀ r, |K r| ≤ ((2 + |θs|) * D ^ 2 * Lφ + D ^ 2 * Lφ * (1 + |θs|) + D * |φ 0|) * (1 + ‖r‖) ^ 2 := by
    intro r
    set s := 1 + ‖r‖
    have hs := hsq r
    have hs0 : 0 ≤ s := by positivity
    rw [abs_of_nonneg (hK0 r)]
    calc K r ≤ (D * s + (|θs| + 1) * (D * s)) * Lφ * (D * s)
          + (D * s) * (|φ 0| + Lφ * (D * s + |θs| * (D * s))) := by
          simp only [K]
          gcongr
          · exact hab r
          · exact hbb r
          · exact hgb r
          · exact hbb r
          · exact heb r
          · exact hgb r
      _ = s ^ 2 * ((2 + |θs|) * D ^ 2 * Lφ + D ^ 2 * Lφ * (1 + |θs|)) + s * (D * |φ 0|) := by ring
      _ ≤ s ^ 2 * ((2 + |θs|) * D ^ 2 * Lφ + D ^ 2 * Lφ * (1 + |θs|)) + s ^ 2 * (D * |φ 0|) := by
          gcongr
      _ = _ := by ring
  have hΨb : ∀ r, |(a r - θs * b r) * φ (e r - θs * g r)|
      ≤ ((1 + |θs|) * D * |φ 0| + (1 + |θs|) ^ 2 * D ^ 2 * Lφ) * (1 + ‖r‖) ^ 2 := by
    intro r
    set s := 1 + ‖r‖
    have hs := hsq r
    have hs0 : 0 ≤ s := by positivity
    have t1 : |a r - θs * b r| ≤ (1 + |θs|) * (D * s) := by
      calc |a r - θs * b r| ≤ |a r| + |θs| * |b r| := by
            refine (abs_sub _ _).trans (le_of_eq ?_)
            rw [abs_mul]
        _ ≤ D * s + |θs| * (D * s) := by gcongr; exact hab r; exact hbb r
        _ = (1 + |θs|) * (D * s) := by ring
    have t3 : |φ (e r - θs * g r)| ≤ |φ 0| + Lφ * ((1 + |θs|) * (D * s)) := by
      refine (abs_le_of_lip hφ _).trans ?_
      gcongr
      calc |e r - θs * g r| ≤ |e r| + |θs| * |g r| := by
            refine (abs_sub _ _).trans (le_of_eq ?_)
            rw [abs_mul]
        _ ≤ D * s + |θs| * (D * s) := by gcongr; exact heb r; exact hgb r
        _ = (1 + |θs|) * (D * s) := by ring
    rw [abs_mul]
    calc |a r - θs * b r| * |φ (e r - θs * g r)|
        ≤ (1 + |θs|) * (D * s) * (|φ 0| + Lφ * ((1 + |θs|) * (D * s))) := by gcongr
      _ = s * ((1 + |θs|) * D * |φ 0|) + s ^ 2 * ((1 + |θs|) ^ 2 * D ^ 2 * Lφ) := by ring
      _ ≤ s ^ 2 * ((1 + |θs|) * D * |φ 0|) + s ^ 2 * ((1 + |θs|) ^ 2 * D ^ 2 * Lφ) := by gcongr
      _ = _ := by ring
  have hKm : Measurable K := by
    simp only [K]
    fun_prop
  have hΨm : Measurable fun r => (a r - θs * b r) * φ (e r - θs * g r) :=
    (ha.sub (hb.const_mul θs)).mul (hφc.measurable.comp (he.sub (hg.const_mul θs)))
  exact lln_param (fun θ r => (a r - θ * b r) * φ (e r - θ * g r)) θs K
    (memLp_of_sq_bound hΨm.aestronglyMeasurable _ hΨb) (memLp_of_sq_bound hKm.aestronglyMeasurable _ hKb)
    (fun θ' r h1 => affine_bound hφ (a r) (b r) (e r) (g r) θ' θs h1) hθ

end TensorEngine.Programs.Training
