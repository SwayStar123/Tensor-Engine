import Mathlib

/-! Conditional tools for the engine's squared-loss SGD assumptions; no network estimates are claimed. -/

open Filter MeasureTheory Set
open scoped Topology BigOperators

namespace TensorEngine.UniformInTime

noncomputable section

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] [CompleteSpace H]

private lemma secant (F : H → ℝ) (G : H → H) (x : H) (η y : ℝ)
    (hF : ∀ z, HasGradientAt F (G z) z) :
    ∃ s ∈ Ioo (0 : ℝ) 1,
      F (x - (η * (F x - y)) • G x) - y =
        (F x - y) * (1 - η * inner ℝ (G (x - (s * (η * (F x - y))) • G x)) (G x)) := by
  let v := (η * (F x - y)) • G x
  have hd (s : ℝ) : HasDerivAt (fun s : ℝ => F (x - s • v))
      (inner ℝ (G (x - s • v)) (-v)) s := by
    simpa only [Function.comp_def, Pi.sub_apply, id_eq, zero_sub, one_smul,
      InnerProductSpace.toDual_apply_apply] using
      (hF (x - s • v)).hasFDerivAt.comp_hasDerivAt s
        ((hasDerivAt_const s x).sub ((hasDerivAt_id s).smul_const v))
  obtain ⟨s, hs, he⟩ := exists_hasDerivAt_eq_slope
    (fun s : ℝ => F (x - s • v))
    (fun s => inner ℝ (G (x - s • v)) (-v)) (by norm_num : (0 : ℝ) < 1)
    (fun s _ => (hd s).continuousAt.continuousWithinAt) (fun s _ => hd s)
  refine ⟨s, hs, ?_⟩
  simp [v, inner_smul_right, smul_smul] at he
  nlinarith [he]

/-- Lemma (8): local gradient alignment certifies residual decay and the entire SGD path. -/
theorem residual_contraction (F : H → ℝ) (G : H → H) (θ : ℕ → H)
    (y R B k η : ℝ) (hR : 0 ≤ R) (hk : 0 < k) (hη : 0 < η)
    (hstep : η ≤ (B ^ 2)⁻¹) (hF : ∀ x, HasGradientAt F (G x) x)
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
      obtain ⟨s, hs, he⟩ := secant F G (θ t) η y hF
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
theorem all_time_from_fixed_time {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : ℕ → ℕ → Ω → ℝ) (fLimit : ℕ → ℝ) (E : ℕ → Set Ω) (y C q : ℝ)
    (hq : 0 < q ∧ q < 1)
    (hfixed : ∀ t, TendstoInMeasure μ (f t) atTop (fun _ => fLimit t))
    (hEm : ∀ n, MeasurableSet (E n))
    (hE : Tendsto (fun n => μ (E n)) atTop (𝓝 1))
    (htail : ∀ n ω, ω ∈ E n → ∀ t, |f t n ω - y| ≤ C * q ^ t) :
    ∀ ε > 0, Tendsto (fun n => μ {ω | ∃ t, ε < |f t n ω - fLimit t|}) atTop (𝓝 0) := by
  have hfixed' (t : ℕ) (ε : ℝ) (hε : 0 < ε) :
      Tendsto (fun n => μ {ω | ε ≤ |f t n ω - fLimit t|}) atTop (𝓝 0) := by
    simpa only [Real.dist_eq] using (tendstoInMeasure_iff_dist.mp (hfixed t)) ε hε
  have hlimit (t : ℕ) : |fLimit t - y| ≤ C * q ^ t := by
    by_contra hn
    have hδ : 0 < (|fLimit t - y| - C * q ^ t) / 2 := by linarith
    have hle (n : ℕ) : μ (E n) ≤
        μ {ω | (|fLimit t - y| - C * q ^ t) / 2 ≤ |f t n ω - fLimit t|} := by
      apply measure_mono
      intro ω hω
      have hab := abs_sub_le (fLimit t) (f t n ω) y
      rw [abs_sub_comm (fLimit t) (f t n ω)] at hab
      have := htail n ω hω t
      dsimp
      linarith
    have := le_of_tendsto_of_tendsto hE (hfixed' t _ hδ) (Eventually.of_forall hle)
    norm_num at this
  have hEc : Tendsto (fun n => μ (E n)ᶜ) atTop (𝓝 0) := by
    have hh := ENNReal.Tendsto.sub tendsto_const_nhds hE (Or.inl ENNReal.one_ne_top)
    simpa only [measure_compl (hEm _) (measure_ne_top _ _), measure_univ, tsub_self] using hh
  intro ε hε
  have hp := tendsto_pow_atTop_nhds_zero_of_lt_one hq.1.le hq.2
  have hdecay : Tendsto (fun t : ℕ => 2 * C * q ^ t) atTop (𝓝 (0 : ℝ)) := by
    simpa using hp.const_mul (2 * C)
  obtain ⟨T, hT⟩ := eventually_atTop.mp (hdecay.eventually (gt_mem_nhds hε))
  have hbound (n : ℕ) : μ {ω | ∃ t, ε < |f t n ω - fLimit t|} ≤
      μ (E n)ᶜ + ∑ t ∈ Finset.range T, μ {ω | ε ≤ |f t n ω - fLimit t|} := by
    calc
      μ {ω | ∃ t, ε < |f t n ω - fLimit t|}
          ≤ μ ((E n)ᶜ ∪ ⋃ t ∈ Finset.range T, {ω | ε ≤ |f t n ω - fLimit t|}) := by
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
              exact mem_iUnion.mpr ⟨t, mem_iUnion.mpr ⟨Finset.mem_range.mpr htT, ht.le⟩⟩
            · exact Or.inl hω
      _ ≤ μ (E n)ᶜ + μ (⋃ t ∈ Finset.range T, {ω | ε ≤ |f t n ω - fLimit t|}) := measure_union_le _ _
      _ ≤ μ (E n)ᶜ + ∑ t ∈ Finset.range T, μ {ω | ε ≤ |f t n ω - fLimit t|} :=
        add_le_add le_rfl (measure_biUnion_finset_le _ _)
  have hsum : Tendsto (fun n => ∑ t ∈ Finset.range T, μ {ω | ε ≤ |f t n ω - fLimit t|})
      atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (Finset.range T) (fun t _ => hfixed' t ε hε)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (by simpa using hEc.add hsum) (fun _ => zero_le) hbound

/-- A linear scalar model has sharp alignment and a nonzero residual at every finite time. -/
theorem linear_witness :
    let F : ℝ → ℝ := id
    let G : ℝ → ℝ := fun _ => 1
    let θ : ℕ → ℝ := fun t => (1 / 4) * (1 / 2) ^ t
    (∀ x, HasGradientAt F (G x) x) ∧
    (∀ x ∈ Metric.closedBall (θ 0) 1, ‖G x‖ ≤ 1) ∧
    (∀ x ∈ Metric.closedBall (θ 0) 1, ∀ z ∈ Metric.closedBall (θ 0) 1,
      (1 : ℝ) ≤ inner ℝ (G x) (G z)) ∧
    (0 : ℝ) < 1 ∧ (0 : ℝ) < 1 / 2 ∧ (1 / 2 : ℝ) ≤ ((1 : ℝ) ^ 2)⁻¹ ∧
    |F (θ 0) - 0| ≤ (1 : ℝ) * 1 / (2 * 1) ∧
    (∀ t, θ (t + 1) = θ t - ((1 / 2) * (F (θ t) - 0)) • G (θ t)) ∧
    (∀ t, 0 < |F (θ t) - 0|) ∧
    (∀ t, θ t ∈ Metric.closedBall (θ 0) 1) ∧
    (∀ t s, s ∈ Icc (0 : ℝ) 1 →
      θ t - (s * ((1 / 2) * (F (θ t) - 0))) • G (θ t) ∈ Metric.closedBall (θ 0) 1) ∧
    (∀ t, |F (θ t) - 0| ≤ |F (θ 0) - 0| * (1 - (1 / 2) * 1) ^ t) ∧
    (∀ t, ∑ j ∈ Finset.range t, ‖θ (j + 1) - θ j‖ ≤ 1 * |F (θ 0) - 0| / 1) := by
  dsimp only
  have hF (x : ℝ) : HasGradientAt (id : ℝ → ℝ) 1 x := by
    simpa using (hasDerivAt_id x).hasGradientAt
  have hB (x : ℝ) (_ : x ∈ Metric.closedBall ((1 / 4 : ℝ) * (1 / 2) ^ (0 : ℕ)) 1) :
      ‖(1 : ℝ)‖ ≤ 1 := by norm_num
  have hA (x : ℝ) (_ : x ∈ Metric.closedBall ((1 / 4 : ℝ) * (1 / 2) ^ (0 : ℕ)) 1)
      (z : ℝ) (_ : z ∈ Metric.closedBall ((1 / 4 : ℝ) * (1 / 2) ^ (0 : ℕ)) 1) :
      (1 : ℝ) ≤ inner ℝ (1 : ℝ) (1 : ℝ) := by norm_num
  have hθ (t : ℕ) : (1 / 4 : ℝ) * (1 / 2) ^ (t + 1) =
      (1 / 4 : ℝ) * (1 / 2) ^ t - ((1 / 2) * (id ((1 / 4 : ℝ) * (1 / 2) ^ t) - 0)) • (1 : ℝ) := by
    simp only [pow_succ, id_eq, sub_zero, smul_eq_mul]
    ring
  have hc := residual_contraction (id : ℝ → ℝ) (fun _ => (1 : ℝ))
    (fun t => (1 / 4 : ℝ) * (1 / 2) ^ t) 0 1 1 1 (1 / 2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) hF hB hA (by norm_num) hθ
  refine ⟨hF, hB, hA, by norm_num, by norm_num, by norm_num, by norm_num, hθ,
    ?_, hc.1, hc.2.1, hc.2.2.1, hc.2.2.2.1⟩
  intro t
  simp only [id_eq, sub_zero]
  positivity

end

end TensorEngine.UniformInTime

#print axioms TensorEngine.UniformInTime.residual_contraction
#print axioms TensorEngine.UniformInTime.all_time_from_fixed_time
#print axioms TensorEngine.UniformInTime.linear_witness
