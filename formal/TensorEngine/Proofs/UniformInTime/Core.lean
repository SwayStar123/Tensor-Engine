import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecificLimits.Basic
import TensorEngine.Proofs.Programs.Plumbing

/-! Gradient alignment gives residual decay; fixed-time limits and geometric tails give all-time convergence. -/

open Filter MeasureTheory Set TensorEngine.Programs
open scoped Topology BigOperators

namespace TensorEngine.UniformInTime

noncomputable section

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

private lemma secant (F : H → ℝ) (G : H → H) (x : H) (η y : ℝ)
    (hF : ∀ s ∈ Icc (0 : ℝ) 1,
      HasFDerivAt F (innerSL ℝ (G (x - (s * (η * (F x - y))) • G x)))
        (x - (s * (η * (F x - y))) • G x)) :
    ∃ s ∈ Ioo (0 : ℝ) 1,
      F (x - (η * (F x - y)) • G x) - y =
        (F x - y) * (1 - η * inner ℝ (G (x - (s * (η * (F x - y))) • G x)) (G x)) := by
  let v := (η * (F x - y)) • G x
  have hd (s : ℝ) (hs : s ∈ Icc (0 : ℝ) 1) : HasDerivAt (fun s : ℝ => F (x - s • v))
      (inner ℝ (G (x - s • v)) (-v)) s := by
    simpa only [Function.comp_def, Pi.sub_apply, id_eq, zero_sub, one_smul,
      innerSL_apply_apply] using
      (by simpa [v, smul_smul] using hF s hs :
        HasFDerivAt F (innerSL ℝ (G (x - s • v))) (x - s • v)).comp_hasDerivAt s
        ((hasDerivAt_const s x).sub ((hasDerivAt_id s).smul_const v))
  obtain ⟨s, hs, he⟩ := exists_hasDerivAt_eq_slope
    (fun s : ℝ => F (x - s • v))
    (fun s => inner ℝ (G (x - s • v)) (-v)) (by norm_num : (0 : ℝ) < 1)
    (fun s hs => (hd s hs).continuousAt.continuousWithinAt)
    (fun s hs => hd s ⟨hs.1.le, hs.2.le⟩)
  refine ⟨s, hs, ?_⟩
  simp [v, inner_smul_right, smul_smul] at he
  nlinarith [he]

/-- Lemma (8): local gradient alignment certifies residual decay and the entire SGD path. -/
theorem residual_contraction (F : H → ℝ) (G : H → H) (θ : ℕ → H)
    (y R B k η : ℝ) (hR : 0 ≤ R) (hk : 0 < k) (hη : 0 < η)
    (hstep : η ≤ (B ^ 2)⁻¹)
    (hF : ∀ x ∈ Metric.closedBall (θ 0) R, HasFDerivAt F (innerSL ℝ (G x)) x)
    (hB : ∀ x ∈ Metric.closedBall (θ 0) R, ‖G x‖ ≤ B)
    (halign : ∀ x ∈ Metric.closedBall (θ 0) R,
      ∀ z ∈ Metric.closedBall (θ 0) R, k ≤ inner ℝ (G x) (G z))
    (hinit : |F (θ 0) - y| ≤ R * k / (2 * B))
    (hθ : ∀ t, θ (t + 1) = θ t - (η * (F (θ t) - y)) • G (θ t)) :
    (∀ t, θ t ∈ Metric.closedBall (θ 0) R) ∧
    (∀ t s, s ∈ Icc (0 : ℝ) 1 →
      θ t - (s * (η * (F (θ t) - y))) • G (θ t) ∈ Metric.closedBall (θ 0) R) ∧
    (∀ t, |F (θ t) - y| ≤ |F (θ 0) - y| * (1 - η * k) ^ t) ∧
    (∀ t, ∑ j ∈ Finset.range t, ‖θ (j + 1) - θ j‖ ≤ B * |F (θ 0) - y| / k) ∧
    B * |F (θ 0) - y| / k ≤ R / 2 := by
  have hzero : θ 0 ∈ Metric.closedBall (θ 0) R := Metric.mem_closedBall_self hR
  have hBn : 0 ≤ B := (norm_nonneg _).trans (hB _ hzero)
  have hkB : k ≤ B ^ 2 := by
    have := halign _ hzero _ hzero
    rw [real_inner_self_eq_norm_sq] at this
    nlinarith [hB _ hzero, norm_nonneg (G (θ 0))]
  have hBp : 0 < B := by nlinarith
  have hηB : η * B ^ 2 ≤ 1 := by
    apply (le_div_iff₀ (sq_pos_of_pos hBp)).mp
    simpa only [one_div] using hstep
  have hηk : η * k ≤ 1 := (mul_le_mul_of_nonneg_left hkB hη.le).trans hηB
  have hbudget : B * |F (θ 0) - y| / k ≤ R / 2 := by
    have := (le_div_iff₀ (by positivity : 0 < 2 * B)).mp hinit
    apply (div_le_iff₀ hk).mpr
    nlinarith
  let a (t : ℕ) := |F (θ t) - y|
  let S (t : ℕ) := ∑ j ∈ Finset.range t, ‖θ (j + 1) - θ j‖
  have hdist (t : ℕ) : dist (θ t) (θ 0) ≤ S t := by
    simpa [S, dist_eq_norm, norm_sub_rev] using dist_le_range_sum_dist θ t
  have hinv : ∀ t, S t + B * a t / k ≤ B * a 0 / k ∧
      a t ≤ a 0 * (1 - η * k) ^ t := by
    intro t
    induction t with
    | zero => simp [S]
    | succ t ih =>
      have hseg : ∀ s ∈ Icc (0 : ℝ) 1,
          θ t - (s * (η * (F (θ t) - y))) • G (θ t) ∈ Metric.closedBall (θ 0) R := by
        intro s hs
        have ht : θ t ∈ Metric.closedBall (θ 0) R := by
          apply (Metric.mem_closedBall).mpr
          calc
            dist (θ t) (θ 0) ≤ S t := hdist t
            _ ≤ S t + B * a t / k := le_add_of_nonneg_right (by positivity)
            _ ≤ B * a 0 / k := ih.1
            _ ≤ R := hbudget.trans (by linarith)
        have hn : ‖(s * (η * (F (θ t) - y))) • G (θ t)‖ ≤ η * B * a t := by
          rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_mul, abs_of_nonneg hs.1,
            abs_of_pos hη]
          calc
            s * (η * a t) * ‖G (θ t)‖ ≤ 1 * (η * a t) * B :=
              mul_le_mul (mul_le_mul_of_nonneg_right hs.2 (by positivity)) (hB _ ht)
                (norm_nonneg _) (by positivity)
            _ = η * B * a t := by ring
        apply Metric.mem_closedBall.mpr
        calc
          dist (θ t - (s * (η * (F (θ t) - y))) • G (θ t)) (θ 0)
              ≤ dist (θ t) (θ 0) + ‖(s * (η * (F (θ t) - y))) • G (θ t)‖ := by
                simpa [dist_eq_norm, sub_sub, add_comm] using
                  norm_sub_le (θ t - θ 0) ((s * (η * (F (θ t) - y))) • G (θ t))
          _ ≤ S t + η * B * a t := add_le_add (hdist t) hn
          _ ≤ S t + B * a t / k := by
            have := mul_le_mul_of_nonneg_right hηk (by positivity : 0 ≤ B * a t)
            apply add_le_add le_rfl
            apply (le_div_iff₀ hk).mpr
            nlinarith
          _ ≤ B * a 0 / k := ih.1
          _ ≤ R := hbudget.trans (by linarith)
      have ht := hseg 0 (by norm_num)
      simp only [zero_mul, zero_smul, sub_zero] at ht
      obtain ⟨s, hs, he⟩ := secant F G (θ t) η y (fun s hs => hF _ (hseg s hs))
      let I := inner ℝ (G (θ t - (s * (η * (F (θ t) - y))) • G (θ t))) (G (θ t))
      have hIlo : k ≤ I := halign _ (hseg s ⟨hs.1.le, hs.2.le⟩) _ ht
      have hIhi : I ≤ B ^ 2 := by
        calc
          I ≤ ‖G (θ t - (s * (η * (F (θ t) - y))) • G (θ t))‖ * ‖G (θ t)‖ :=
            real_inner_le_norm _ _
          _ ≤ B * B := mul_le_mul (hB _ (hseg s ⟨hs.1.le, hs.2.le⟩)) (hB _ ht)
            (norm_nonneg _) hBn
          _ = B ^ 2 := by ring
      have hfac : 0 ≤ 1 - η * I := by nlinarith
      have ha : a (t + 1) ≤ a t * (1 - η * k) := by
        dsimp [a]
        rw [hθ t, he, abs_mul, abs_of_nonneg hfac]
        exact mul_le_mul_of_nonneg_left (by nlinarith) (abs_nonneg _)
      have hlen : ‖θ (t + 1) - θ t‖ ≤ η * B * a t := by
        rw [hθ t, sub_sub_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs,
          abs_mul, abs_of_pos hη]
        calc
          η * |F (θ t) - y| * ‖G (θ t)‖ ≤ η * |F (θ t) - y| * B :=
            mul_le_mul_of_nonneg_left (hB _ ht) (by positivity)
          _ = η * B * a t := by ring
      constructor
      · have ha' : B * a (t + 1) / k ≤ B * (a t * (1 - η * k)) / k :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left ha hBn) hk.le
        have hS : S (t + 1) = S t + ‖θ (t + 1) - θ t‖ := by simp [S, Finset.sum_range_succ]
        rw [hS]
        calc
          S t + ‖θ (t + 1) - θ t‖ + B * a (t + 1) / k
              ≤ S t + η * B * a t + B * (a t * (1 - η * k)) / k := by
                exact add_le_add (add_le_add le_rfl hlen) ha'
          _ = S t + B * a t / k := by
            field_simp [ne_of_gt hk]
            ring
          _ ≤ B * a 0 / k := ih.1
      · calc
          a (t + 1) ≤ a t * (1 - η * k) := ha
          _ ≤ (a 0 * (1 - η * k) ^ t) * (1 - η * k) :=
            mul_le_mul_of_nonneg_right ih.2 (by linarith)
          _ = a 0 * (1 - η * k) ^ (t + 1) := by
            rw [pow_succ]
            ring
  have hpath (t : ℕ) : S t ≤ B * a 0 / k := by
    exact (le_add_of_nonneg_right (by positivity : 0 ≤ B * a t / k)).trans (hinv t).1
  have hball (t : ℕ) : θ t ∈ Metric.closedBall (θ 0) R := by
    exact Metric.mem_closedBall.mpr ((hdist t).trans ((hpath t).trans (hbudget.trans (by linarith))))
  refine ⟨hball, ?_, fun t => (hinv t).2, hpath, hbudget⟩
  intro t s hs
  have hc := (convex_closedBall (θ 0) R).segment_subset (hball t) (hball (t + 1))
  have hm := hc (show (1 - s) • θ t + s • θ (t + 1) ∈ segment ℝ (θ t) (θ (t + 1)) from
    ⟨1 - s, s, by linarith [hs.2], hs.1, by ring, rfl⟩)
  convert hm using 1
  rw [hθ t]
  module

/-- Lemma (11): fixed-time convergence and a high-probability geometric tail imply all-time convergence. -/
theorem all_time_from_fixed_time {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
    (f : ℕ → ∀ n, Ω n → ℝ) (fLimit : ℕ → ℝ) (E : ∀ n, Set (Ω n)) (y C q : ℝ)
    (hq : 0 ≤ q ∧ q < 1)
    (hfixed : ∀ t, CvP μ (f t) (fLimit t))
    (hE : Tendsto (fun n => μ n (E n)ᶜ) atTop (𝓝 0))
    (htail : ∀ n, ∀ ω ∈ E n, ∀ t, |f t n ω - y| ≤ C * q ^ t) :
    ∀ ε > 0, Tendsto (fun n => μ n {ω | ∃ t, ε ≤ |f t n ω - fLimit t|})
      atTop (𝓝 0) := by
  have hlimit (t : ℕ) : |fLimit t - y| ≤ C * q ^ t := by
    by_contra hn
    have hδ : 0 < (|fLimit t - y| - C * q ^ t) / 2 := by linarith
    have hle (n : ℕ) : (1 : ENNReal) ≤ μ n (E n)ᶜ +
        μ n {ω | (|fLimit t - y| - C * q ^ t) / 2 ≤ |f t n ω - fLimit t|} := by
      calc
        (1 : ENNReal) = μ n Set.univ := (measure_univ).symm
        _ ≤ μ n ((E n)ᶜ ∪
            {ω | (|fLimit t - y| - C * q ^ t) / 2 ≤ |f t n ω - fLimit t|}) := by
          apply measure_mono
          intro ω _
          by_cases hω : ω ∈ E n
          · right
            have hab := abs_sub_le (fLimit t) (f t n ω) y
            rw [abs_sub_comm (fLimit t) (f t n ω)] at hab
            have := htail n ω hω t
            dsimp
            linarith
          · exact Or.inl hω
        _ ≤ _ := measure_union_le _ _
    have hh := le_of_tendsto_of_tendsto tendsto_const_nhds
      (hE.add (hfixed t _ hδ)) (Eventually.of_forall hle)
    norm_num at hh
  intro ε hε
  have hp := tendsto_pow_atTop_nhds_zero_of_lt_one hq.1 hq.2
  have hdecay : Tendsto (fun t : ℕ => 2 * C * q ^ t) atTop (𝓝 (0 : ℝ)) := by
    simpa using hp.const_mul (2 * C)
  obtain ⟨T, hT⟩ := eventually_atTop.mp (hdecay.eventually (gt_mem_nhds hε))
  have hbound (n : ℕ) : μ n {ω | ∃ t, ε ≤ |f t n ω - fLimit t|} ≤
      μ n (E n)ᶜ + ∑ t ∈ Finset.range T, μ n {ω | ε ≤ |f t n ω - fLimit t|} := by
    calc
      μ n {ω | ∃ t, ε ≤ |f t n ω - fLimit t|}
          ≤ μ n ((E n)ᶜ ∪ ⋃ t ∈ Finset.range T, {ω | ε ≤ |f t n ω - fLimit t|}) := by
            apply measure_mono
            rintro ω ⟨t, ht⟩
            by_cases hω : ω ∈ E n
            · apply Or.inr
              have htT : t < T := by
                by_contra hnt
                have hh := abs_sub_le (f t n ω) y (fLimit t)
                rw [abs_sub_comm y] at hh
                have := htail n ω hω t
                have := hlimit t
                have := hT t (by omega)
                linarith
              exact mem_iUnion.mpr ⟨t, mem_iUnion.mpr ⟨Finset.mem_range.mpr htT, ht⟩⟩
            · exact Or.inl hω
      _ ≤ μ n (E n)ᶜ + μ n (⋃ t ∈ Finset.range T, {ω | ε ≤ |f t n ω - fLimit t|}) :=
        measure_union_le _ _
      _ ≤ _ := add_le_add le_rfl (measure_biUnion_finset_le _ _)
  have hsum : Tendsto (fun n => ∑ t ∈ Finset.range T, μ n {ω | ε ≤ |f t n ω - fLimit t|})
      atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.range T) (fun t _ => hfixed t ε hε)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (by simpa using hE.add hsum) (fun _ => zero_le) hbound
private abbrev Plane := EuclideanSpace ℝ (Fin 2)

private def witnessF (x : Plane) : ℝ := x 0 + (x 1) ^ 2 / 16

private def witnessG (x : Plane) : Plane := WithLp.toLp 2 ![1, x 1 / 8]

private def witnessPath : ℕ → Plane
  | 0 => WithLp.toLp 2 ![1 / 16, 1 / 4]
  | t + 1 => witnessPath t - ((1 / 8) * witnessF (witnessPath t)) • witnessG (witnessPath t)

private lemma witness_step (t : ℕ) : witnessPath (t + 1) = witnessPath t -
    ((1 / 8) * (witnessF (witnessPath t) - 0)) • witnessG (witnessPath t) := by
  simp only [witnessPath, sub_zero]

private lemma witness_deriv (x : Plane) :
    HasFDerivAt witnessF (innerSL ℝ (witnessG x)) x := by
  have h0 := (EuclideanSpace.proj (𝕜 := ℝ) (0 : Fin 2)).hasFDerivAt (x := x)
  have h1 := (EuclideanSpace.proj (𝕜 := ℝ) (1 : Fin 2)).hasFDerivAt (x := x)
  convert h0.add ((h1.mul h1).mul_const (1 / 16 : ℝ)) using 1
  · funext v
    simp [witnessF, div_eq_mul_inv, pow_two]
  · ext v
    simp [witnessG, innerSL_apply_apply, PiLp.inner_apply, Fin.sum_univ_two]
    ring

private lemma witness_coord {x : Plane} (hx : x ∈ Metric.closedBall (witnessPath 0) 1) :
    |x 1| ≤ 2 := by
  have h := (PiLp.norm_apply_le (x - witnessPath 0) (1 : Fin 2)).trans
    (show ‖x - witnessPath 0‖ ≤ 1 from by simpa [dist_eq_norm] using hx)
  have hh : |x 1 - 1 / 4| ≤ 1 := by simpa [witnessPath] using h
  exact abs_le.mpr ⟨by linarith [(abs_le.mp hh).1], by linarith [(abs_le.mp hh).2]⟩

private lemma witness_bound (x : Plane) (hx : x ∈ Metric.closedBall (witnessPath 0) 1) :
    ‖witnessG x‖ ≤ 2 := by
  have h := witness_coord hx
  have he := EuclideanSpace.real_norm_sq_eq (witnessG x)
  simp [witnessG, Fin.sum_univ_two] at he
  have hs : (x 1) ^ 2 ≤ 4 := by
    nlinarith [(abs_le.mp h).1, (abs_le.mp h).2, sq_abs (x 1)]
  change ‖witnessG x‖ ^ 2 = _ at he
  nlinarith [norm_nonneg (witnessG x)]

private lemma witness_align (x : Plane) (hx : x ∈ Metric.closedBall (witnessPath 0) 1)
    (z : Plane) (hz : z ∈ Metric.closedBall (witnessPath 0) 1) :
    (1 / 2 : ℝ) ≤ inner ℝ (witnessG x) (witnessG z) := by
  have h := abs_le.mp (witness_coord hx)
  have h' := abs_le.mp (witness_coord hz)
  simp [witnessG, PiLp.inner_apply, Fin.sum_univ_two]
  nlinarith [mul_nonneg (by linarith : 0 ≤ 2 + x 1) (by linarith : 0 ≤ 2 + z 1),
    mul_nonneg (by linarith : 0 ≤ 2 - x 1) (by linarith : 0 ≤ 2 - z 1)]

/-- A recursive off-axis SGD path exercises nonlinearity and never reaches zero residual. -/
theorem nonlinear_witness :
    ∃ (F : EuclideanSpace ℝ (Fin 2) → ℝ)
      (G : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
      (θ : ℕ → EuclideanSpace ℝ (Fin 2)),
    (∀ x ∈ Metric.closedBall (θ 0) 1, HasFDerivAt F (innerSL ℝ (G x)) x) ∧
    (∀ x ∈ Metric.closedBall (θ 0) 1, ‖G x‖ ≤ 2) ∧
    (∀ x ∈ Metric.closedBall (θ 0) 1, ∀ z ∈ Metric.closedBall (θ 0) 1,
      (1 / 2 : ℝ) ≤ inner ℝ (G x) (G z)) ∧
    |F (θ 0)| ≤ (1 : ℝ) * (1 / 2) / (2 * 2) ∧
    (∀ t, θ (t + 1) = θ t - ((1 / 8) * (F (θ t) - 0)) • G (θ t)) ∧
    F (θ 0 + θ 0) + F 0 ≠ 2 * F (θ 0) ∧
    (∀ a : ℝ, G (θ 1) ≠ a • G (θ 0)) ∧
    (∀ t, 0 < |F (θ t)|) := by
  have hc := residual_contraction witnessF witnessG witnessPath 0 1 2 (1 / 2) (1 / 8)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun x _ => witness_deriv x) witness_bound witness_align
    (by norm_num [witnessF, witnessPath]) witness_step
  have hpos : ∀ t, 0 < witnessF (witnessPath t) := by
    intro t
    induction t with
    | zero => norm_num [witnessF, witnessPath]
    | succ t ih =>
      let r := witnessF (witnessPath t)
      let v := witnessPath t 1
      have hv := abs_le.mp (witness_coord (hc.1 t))
      have hv2 : v ^ 2 ≤ 4 := by
        dsimp [v]
        nlinarith [sq_abs (witnessPath t 1)]
      have he : witnessF (witnessPath (t + 1)) =
          r * (7 / 8 - v ^ 2 / 512 + r * v ^ 2 / 65536) := by
        rw [witness_step]
        simp [witnessF, witnessG, r, v]
        ring
      rw [he]
      apply mul_pos ih
      have : 0 ≤ r * v ^ 2 := mul_nonneg ih.le (sq_nonneg v)
      nlinarith
  refine ⟨witnessF, witnessG, witnessPath, fun x _ => witness_deriv x,
    witness_bound, witness_align, by norm_num [witnessF, witnessPath], witness_step,
    ?_, ?_, fun t => by
      rw [abs_of_pos (hpos t)]
      exact hpos t⟩
  · norm_num [witnessF, witnessPath]
  · intro a ha
    have h0 := congrArg (fun v : Plane => v 0) ha
    have h1 := congrArg (fun v : Plane => v 1) ha
    norm_num [witnessPath, witnessF, witnessG] at h0 h1
    linarith

end

end TensorEngine.UniformInTime

#print axioms TensorEngine.UniformInTime.residual_contraction
#print axioms TensorEngine.UniformInTime.all_time_from_fixed_time
#print axioms TensorEngine.UniformInTime.nonlinear_witness
