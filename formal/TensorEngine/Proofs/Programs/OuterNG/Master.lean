import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import TensorEngine.Proofs.Programs.OuterNG.Concentration

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open Rate OuterAS OuterRate

variable {M V d K : ℕ} (P : PrimitiveProgram M V d) (E : EntryLaws M)
    {f : (Fin (K + K) → ℝ) → ℝ} {c₀ : Fin d → ℝ}

/-- Joint measurability allows evaluation at scalar inputs dependent on the primitive draw. -/
theorem measurable_readout (hf : Continuous f) (n : ℕ) :
    Measurable (fun z : VectorInput M V d n => P.avg f z.2 z.1) :=
  by
  unfold PrimitiveProgram.avg
  refine Measurable.div_const (Finset.measurable_fun_sum Finset.univ fun i _ => ?_) _
  exact hf.measurable.comp ((measurable_pi_apply i).comp (measurable_primitive_rows P K n))

/-- The same exceptional set works for all scalar values in a deterministic neighborhood [TP4b:5416-5430]. -/
theorem local_readout_control (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f) (c₀ : Fin d → ℝ) :
    ∃ (A : ℝ) (U : ∀ n, PrimitiveDraw M V n → ℝ), (∀ n, Measurable (U n)) ∧
      RootRate (drawLaw E V) U ∧ CvI InvSqRate (drawLaw E V) U 0 ∧
      ∀ n c x, ‖c - c₀‖ ≤ 1 →
        |P.avg f c x - P.encoded.ketAvg f c₀| ≤ A * ‖c - c₀‖ + |U n x| := by
  let m := readoutMean P E f
  let b (n : ℕ) := m n c₀ - P.encoded.ketAvg f c₀
  let F (n : ℕ) (c : Fin d → ℝ) (x : PrimitiveDraw M V n) := |P.avg f c x - m n c|
  obtain ⟨hMean, _, B, D, hBD⟩ := mean_scalar_stability P E hs hf
  have hBias := mean_ket_bias P E hs hf c₀
  let L := {c : Fin d → ℝ // ‖c - c₀‖ ≤ 1}
  letI : Nonempty L := ⟨⟨c₀, by simp⟩⟩
  let a := TopologicalSpace.denseSeq L
  let S (n : ℕ) (x : PrimitiveDraw M V n) := ⨆ j : ℕ, F n (a j).val x
  have hball (c : Fin d → ℝ) (hc : ‖c - c₀‖ ≤ 1) : ‖c‖ ≤ ‖c₀‖ + 1 := calc
    ‖c‖ = ‖(c - c₀) + c₀‖ := by rw [sub_add_cancel]
    _ ≤ ‖c - c₀‖ + ‖c₀‖ := norm_add_le _ _
    _ ≤ _ := by linarith only [hc]
  have hballBound {J : ℕ} {Z : ∀ n, PrimitiveDraw M V n → ℝ}
      (hZ : ∀ n c x, F n c x ≤ |Z n x| * (1 + ‖c‖) ^ J)
      (n : ℕ) (x : PrimitiveDraw M V n) (c : L) :
      F n c.val x ≤ |Z n x| * (2 + ‖c₀‖) ^ J :=
    (hZ n c.val x).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith only [hball c.val c.property]) J)
      (abs_nonneg _))
  obtain ⟨J, _, Z, _, _, hZ⟩ := uniform_fluctuations P E hs hf 1 Nat.one_pos
  have hBdd (n : ℕ) (x : PrimitiveDraw M V n) :
      BddAbove (Set.range fun j : ℕ => F n (a j).val x) :=
    ⟨|Z n x| * (2 + ‖c₀‖) ^ J, by
      rintro _ ⟨j, rfl⟩
      exact hballBound hZ n x (a j)⟩
  have hS₀ (n : ℕ) (x : PrimitiveDraw M V n) : 0 ≤ S n x :=
    (abs_nonneg _).trans (le_ciSup (hBdd n x) 0)
  have hSm (n : ℕ) : Measurable (S n) := by
    apply Measurable.iSup
    intro j
    exact (((measurable_readout P hf.1.continuous n).comp
      (measurable_id.prodMk (measurable_const (a := (a j).val)))).sub measurable_const).abs
  have hSup (n : ℕ) (x : PrimitiveDraw M V n) (c : L) : F n c.val x ≤ S n x := by
    obtain ⟨lift, _, hmatch⟩ := gaussian_completion M V n
    have ht := (readout_partials P.encoded hs hf (fun _ => 0)).1.smooth n ()
    have hAvg : Continuous (fun u : Fin d → ℝ => P.avg f u x) := by
      have h := ht.continuous.comp (continuous_id.prodMk
        (continuous_const (y := lift (x, 0))))
      exact h.congr fun u => avg_of_completion P (hmatch x 0) f u
    have hF : Continuous (fun u : L => F n u.val x) :=
      ((hAvg.sub (hMean n).continuous).abs).comp continuous_subtype_val
    exact (TopologicalSpace.denseRange_denseSeq L).induction_on c
      (isClosed_le hF continuous_const) (fun j => le_ciSup (hBdd n x) j)
  have hMom (k : ℕ) (hk : 0 < k) : ∃ C : ℝ, ∀ n, 0 < n →
      Integrable (fun x => |S n x| ^ (2 * k)) (drawLaw E V n) ∧
      (∫ x, |S n x| ^ (2 * k) ∂drawLaw E V n) ≤ C / (n : ℝ) ^ k := by
    obtain ⟨J, C, W, _, hW, hbound⟩ := uniform_fluctuations P E hs hf k hk
    let r : ℝ := (2 + ‖c₀‖) ^ J
    have hr : 0 ≤ r := by
      dsimp only [r]
      positivity
    refine ⟨r ^ (2 * k) * max C 0, fun n hn => ?_⟩
    obtain ⟨hi, hmean⟩ := hW n
    have hle (x : PrimitiveDraw M V n) :
        |S n x| ^ (2 * k) ≤ r ^ (2 * k) * |W n x| ^ (2 * k) := calc
      |S n x| ^ (2 * k) = (S n x) ^ (2 * k) := by rw [abs_of_nonneg (hS₀ n x)]
      _ ≤ (|W n x| * r) ^ (2 * k) :=
        pow_le_pow_left₀ (hS₀ n x) (ciSup_le fun j => hballBound hbound n x (a j)) _
      _ = _ := by rw [mul_pow, mul_comm]
    have hi' := hi.const_mul (r ^ (2 * k))
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    refine ⟨hi'.mono' ((hSm n).abs.pow_const _).aestronglyMeasurable (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) _)]
      exact hle x), ?_⟩
    calc
      _ ≤ ∫ x, r ^ (2 * k) * |W n x| ^ (2 * k) ∂drawLaw E V n :=
        integral_mono_of_nonneg (ae_of_all _ fun x => pow_nonneg (abs_nonneg _) _) hi' (ae_of_all _ hle)
      _ ≤ r ^ (2 * k) * (max C 0 / ((n : ℝ) + 1) ^ k) := by
        rw [integral_const_mul]
        exact mul_le_mul_of_nonneg_left (hmean.trans
          (div_le_div_of_nonneg_right (le_max_left _ _) (by positivity))) (pow_nonneg hr _)
      _ = (r ^ (2 * k) * max C 0) / ((n : ℝ) + 1) ^ k := by
        simp only [div_eq_mul_inv, mul_assoc]
      _ ≤ _ := div_le_div_of_nonneg_left (mul_nonneg (pow_nonneg hr _) (le_max_right _ _))
        (pow_pos hn' _) (pow_le_pow_left₀ hn'.le (by linarith) _)
  have hSr : RootRate (drawLaw E V) S := rootRate_of_even_moments hMom
  have hSi : CvI InvSqRate (drawLaw E V) S 0 := by
    intro ε hε
    obtain ⟨C, hC⟩ := hMom 2 (by norm_num)
    refine rateIdeal_invSqRate.ofReal_inv_sq (fun _ => prob_le_one) (C := C / ε ^ 4) (fun n hn => ?_)
    obtain ⟨hi, hmean⟩ := hC n hn
    simp only [sub_zero]
    calc
      _ ≤ drawLaw E V n {x | ε ^ 4 ≤ |S n x| ^ 4} :=
        measure_mono fun x hx => pow_le_pow_left₀ hε.le hx 4
      _ ≤ ENNReal.ofReal ((∫ x, |S n x| ^ 4 ∂drawLaw E V n) / ε ^ 4) :=
        Univ.meas_ge_le_ofReal_integral hi (fun x => pow_nonneg (abs_nonneg _) _) (pow_pos hε _)
      _ ≤ ENNReal.ofReal ((C / (n : ℝ) ^ 2) / ε ^ 4) :=
        ENNReal.ofReal_le_ofReal (div_le_div_of_nonneg_right hmean (pow_nonneg hε.le _))
      _ = _ := by
        rw [div_div C ((n : ℝ) ^ 2) (ε ^ 4), div_div C (ε ^ 4) ((n : ℝ) ^ 2),
          mul_comm ((n : ℝ) ^ 2) (ε ^ 4)]
  let U (n : ℕ) (x : PrimitiveDraw M V n) := S n x + |b n|
  have hU (n : ℕ) (x : PrimitiveDraw M V n) : |U n x| = |S n x| + |b n| := by
    rw [abs_of_nonneg (show 0 ≤ U n x from add_nonneg (hS₀ n x) (abs_nonneg _)),
      abs_of_nonneg (hS₀ n x)]
  have hmove (ε : ℝ) (hε : 0 < ε) (δ : ℝ) (hδ : 0 < δ) :
      ∀ᶠ n : ℕ in atTop, |b n| < (δ / 2) * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) := by
    have ht : Tendsto (fun n : ℕ => |(n : ℝ) ^ ((1 / 2 : ℝ) - ε) * b n|) atTop (𝓝 0) := by
      simpa only [abs_zero] using (hBias ε hε).abs
    filter_upwards [ht.eventually (gt_mem_nhds (show 0 < δ / 2 by positivity)),
      eventually_gt_atTop (0 : ℕ)] with n h hn
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    have hw := Real.rpow_pos_of_pos hn' ((1 / 2 : ℝ) - ε)
    change |(n : ℝ) ^ ((1 / 2 : ℝ) - ε) * b n| < δ / 2 at h
    rw [abs_mul, abs_of_nonneg hw.le] at h
    have hprod : δ / 2 * (n : ℝ) ^ (-(1 / 2 : ℝ) + ε) * (n : ℝ) ^ ((1 / 2 : ℝ) - ε) = δ / 2 := by
      rw [mul_assoc, ← Real.rpow_add hn', show -(1 / 2 : ℝ) + ε + ((1 / 2 : ℝ) - ε) = 0 by ring,
        Real.rpow_zero, mul_one]
    by_contra hcon
    have hge := mul_le_mul_of_nonneg_right (not_lt.mp hcon) hw.le
    rw [hprod] at hge
    linarith only [hge, h, mul_comm ((n : ℝ) ^ ((1 / 2 : ℝ) - ε)) |b n|]
  let A : ℝ := |B| * (2 + 2 * ‖c₀‖) ^ D
  refine ⟨A, U, fun n => (hSm n).add measurable_const, ?_, ?_, ?_⟩
  · intro ε hε δ hδ
    refine rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one) ?_
      (hSr ε hε (δ / 2) (by positivity))
    obtain ⟨N, hN⟩ := eventually_atTop.1 (hmove ε hε δ hδ)
    filter_upwards [eventually_ge_atTop N] with j hj
    have hb := hN (j + 1) (hj.trans (Nat.le_succ j))
    apply measure_mono
    intro x hx
    let t := ((j + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ) + ε)
    have hsplit : δ * t = δ / 2 * t + δ / 2 * t := by ring
    change δ * t ≤ |U (j + 1) x| at hx
    change |b (j + 1)| < δ / 2 * t at hb
    rw [hU, hsplit] at hx
    change δ / 2 * t ≤ |S (j + 1) x|
    linarith only [hx, hb]
  · intro ε hε
    refine rateIdeal_invSqRate.mono_eventually (fun _ => prob_le_one) ?_ (hSi (ε / 2) (by positivity))
    have hb : Tendsto (fun n => |b n|) atTop (𝓝 0) := by
      simpa only [sub_self, Real.rpow_zero, one_mul, abs_zero] using
        (hBias (1 / 2) (by norm_num)).abs
    filter_upwards [hb.eventually (gt_mem_nhds (show 0 < ε / 2 by positivity))] with n hn
    change |b n| < ε / 2 at hn
    apply measure_mono
    intro x hx
    change ε ≤ |U n x - 0| at hx
    rw [sub_zero, hU] at hx
    change ε / 2 ≤ |S n x - 0|
    rw [sub_zero]
    linarith only [hx, hn]
  · intro n c x hc
    have hmean : |m n c - m n c₀| ≤ A * ‖c - c₀‖ :=
      (hBD n c c₀).trans (mul_le_mul_of_nonneg_right
        (mul_le_mul (le_abs_self B)
          (pow_le_pow_left₀ (by positivity) (by linarith only [hball c hc]) D)
          (by positivity) (abs_nonneg _)) (norm_nonneg _))
    have hcenter := hSup n x ⟨c, hc⟩
    calc
      |P.avg f c x - P.encoded.ketAvg f c₀| =
          |((P.avg f c x - m n c) + (m n c - m n c₀)) + b n| := by
        congr 1
        dsimp only [b]
        ring
      _ ≤ F n c x + |m n c - m n c₀| + |b n| :=
        (abs_add_le _ _).trans ((add_le_add_iff_right _).2 (abs_add_le _ _))
      _ ≤ _ := by
        have hcenter' : F n c x ≤ S n x := hcenter
        rw [hU, abs_of_nonneg (hS₀ n x)]
        linarith only [hcenter', hmean]

section WidthLaws

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → PrimitiveDraw M V n}
    {θ : ∀ n, Ω n → Fin d → ℝ}

/-- Transfer the uniform local estimate to the realized, possibly dependent initial scalars. -/
theorem readout_cvI (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : ∀ a, CvI I μ (fun n ω => θ n ω a) (c₀ a)) :
    CvI I μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀) := by
  intro ε hε
  obtain ⟨A, U, _, _, hUi, hU⟩ := local_readout_control P E hs hf c₀
  let δ : ℝ := min 1 (ε / (2 * (|A| + 1)))
  have hden : 0 < 2 * (|A| + 1) := by positivity
  have hδ : 0 < δ := lt_min zero_lt_one (div_pos hε hden)
  have hδ₁ : δ ≤ 1 := min_le_left _ _
  have hδ₂ : δ ≤ ε / (2 * (|A| + 1)) := min_le_right _ _
  let bad (n : ℕ) := {x : PrimitiveDraw M V n | ε / 2 ≤ |U n x - 0|}
  have hbad : I (fun n => drawLaw E V n (bad n)) := by
    obtain ⟨C, hC, hbound⟩ := hUi (ε / 2) (by positivity)
    exact hI.of_inv_sq (fun _ => prob_le_one) hC hbound
  refine hI.mono (fun n => ?_) (hI.add ((CvI.norm_pi hI hθ) δ hδ) hbad)
  have hsub : {ω | ε ≤ |P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀|} ⊆
      {ω | δ ≤ |‖θ n ω - c₀‖ - 0|} ∪ (X n) ⁻¹' bad n := by
    intro ω hω
    by_cases hc : ‖θ n ω - c₀‖ < δ
    · right
      change ε / 2 ≤ |U n (X n ω) - 0|
      change ε ≤ |P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀| at hω
      have hsmall : A * ‖θ n ω - c₀‖ < ε / 2 := calc
        _ ≤ (|A| + 1) * ‖θ n ω - c₀‖ :=
          mul_le_mul_of_nonneg_right (by linarith only [le_abs_self A]) (norm_nonneg _)
        _ < ε / 2 := by
          have ht := (lt_div_iff₀ hden).mp (hc.trans_le hδ₂)
          calc
            _ = (‖θ n ω - c₀‖ * (2 * (|A| + 1))) / 2 := by ring
            _ < _ := div_lt_div_of_pos_right ht (by norm_num)
      have hu := hU n (θ n ω) (X n ω) (hc.le.trans hδ₁)
      rw [sub_zero]
      linarith only [hu, hω, hsmall]
    · left
      change δ ≤ |‖θ n ω - c₀‖ - 0|
      rw [sub_zero, abs_of_nonneg (norm_nonneg _)]
      exact le_of_not_gt hc
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    (add_le_add le_rfl ((hX n).measure_preimage_le (bad n))))

/-- Setup 2.6.4 in probability, with a smooth Avg readout [TP4b:1219-1239]. -/
theorem nongaussian_scalar_in_probability (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (c₀ a)) :
    CvP μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀) :=
  readout_cvI P E hs hf rateIdeal_probRate hX hθ

/-- Complete initial scalars give complete scalar convergence, P73 (iii) for [TP4b:1073-1090]. -/
theorem nongaussian_scalar_complete (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : ∀ a, CvI SummableRate μ (fun n ω => θ n ω a) (c₀ a)) :
    CvI SummableRate μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀) :=
  readout_cvI P E hs hf rateIdeal_summableRate hX hθ

/-- Adding one to a nonnegative observable preserves its uniform moment bound. -/
private lemma one_add_moment {T : Type*} [MeasurableSpace T] {ν : Measure T}
    [IsProbabilityMeasure ν] {Y : T → ℝ} (hY : AEMeasurable Y ν) (h₀ : ∀ x, 0 ≤ Y x)
    {p : ℕ} {C : ℝ} (hi : Integrable (fun x => Y x ^ p) ν)
    (hC : (∫ x, Y x ^ p ∂ν) ≤ C) :
    Integrable (fun x => (1 + Y x) ^ p) ν ∧
      (∫ x, (1 + Y x) ^ p ∂ν) ≤ 2 ^ p * (1 + C) := by
  have hle (x : T) : (1 + Y x) ^ p ≤ 2 ^ p * (1 + Y x ^ p) := by
    have hx := h₀ x
    rcases le_total (Y x) 1 with h | h
    · exact (pow_le_pow_left₀ (add_nonneg zero_le_one hx) (by linarith only [h] : 1 + Y x ≤ 2) p).trans
        (le_mul_of_one_le_right (by positivity) (by linarith only [pow_nonneg (h₀ x) p]))
    · calc
        _ ≤ (2 * Y x) ^ p :=
          pow_le_pow_left₀ (add_nonneg zero_le_one hx) (by linarith only [h]) p
        _ = 2 ^ p * Y x ^ p := mul_pow _ _ _
        _ ≤ _ := mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) (by positivity)
  have hconst : Integrable (fun _ : T => (1 : ℝ)) ν := integrable_const 1
  have hd := (hconst.add hi).const_mul (2 ^ p : ℝ)
  refine ⟨hd.mono' ((aemeasurable_const.add hY).pow_const p).aestronglyMeasurable
    (ae_of_all _ fun x => by
      rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (add_nonneg zero_le_one (h₀ x)) p)]
      exact hle x), ?_⟩
  calc
    _ ≤ ∫ x, 2 ^ p * (1 + Y x ^ p) ∂ν :=
      integral_mono_of_nonneg (ae_of_all _ fun x => pow_nonneg (add_nonneg zero_le_one (h₀ x)) p)
        hd (ae_of_all _ hle)
    _ ≤ _ := by
      rw [integral_const_mul, integral_add hconst hi]
      simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
      exact mul_le_mul_of_nonneg_left (by linarith only [hC]) (by positivity)

/-- Uniform integrability at a random scalar input follows from the global polynomial envelope. -/
theorem readout_moment_bound (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hm : ∀ n, AEMeasurable (θ n) (μ n)) (hθ : ScalarMoments μ θ) (k : ℕ) :
    ∃ B : ℝ, ∀ n, Integrable (fun ω => |P.avg f (θ n ω) (X n ω)| ^ k) (μ n) ∧
      ∫ ω, |P.avg f (θ n ω) (X n ω)| ^ k ∂μ n ≤ B := by
  by_cases hk : k = 0
  · subst k
    refine ⟨1, fun n => ?_⟩
    simp only [pow_zero]
    exact ⟨integrable_const 1, by simp⟩
  obtain ⟨D, C, Z, hZ, hmZ, hfluct⟩ := uniform_fluctuations P E hs hf k (Nat.pos_of_ne_zero hk)
  obtain ⟨_, _, B, J, hstab⟩ := mean_scalar_stability P E hs hf
  let m := readoutMean P E f
  have hlim : Tendsto (fun n => m n 0) atTop (𝓝 (P.encoded.ketAvg f 0)) := by
    have h : Tendsto (fun n => m n 0 - P.encoded.ketAvg f 0) atTop (𝓝 0) := by
      simpa only [sub_self, Real.rpow_zero, one_mul] using
        mean_ket_bias P E hs hf 0 (1 / 2) (by norm_num)
    simpa only [zero_add, sub_add_cancel] using h.add (tendsto_const_nhds (x := P.encoded.ketAvg f 0))
  obtain ⟨C₀, hC₀⟩ := Metric.isBounded_range_iff.mp
    (Metric.isBounded_range_of_tendsto (fun n => m n 0) hlim)
  let Q := |C₀| + |m 0 0|
  have hQ : 0 ≤ Q := add_nonneg (abs_nonneg _) (abs_nonneg _)
  have hm₀ (n : ℕ) : |m n 0| ≤ Q := by
    have hd := hC₀ n 0
    rw [Real.dist_eq] at hd
    calc
      |m n 0| = |(m n 0 - m 0 0) + m 0 0| := by rw [sub_add_cancel]
      _ ≤ |m n 0 - m 0 0| + |m 0 0| := abs_add_le _ _
      _ ≤ Q := (add_le_add_iff_right _).2 (hd.trans (le_abs_self _))
  let L := max D (J + 1)
  let H := 1 + Q + |B|
  have hH : 0 ≤ H := add_nonneg (add_nonneg zero_le_one hQ) (abs_nonneg _)
  have henvelope (n : ℕ) (c : Fin d → ℝ) (x : PrimitiveDraw M V n) :
      |P.avg f c x| ≤ H * ((1 + |Z n x|) * (1 + ‖c‖) ^ L) := by
    let t := 1 + ‖c‖
    have ht : 1 ≤ t := le_add_of_nonneg_right (norm_nonneg _)
    have hp : 1 ≤ t ^ L := by
      simpa only [one_pow] using pow_le_pow_left₀ zero_le_one ht L
    have hj : t ^ J * ‖c‖ ≤ t ^ L := calc
      _ ≤ t ^ J * t := mul_le_mul_of_nonneg_left
        (le_add_of_nonneg_left zero_le_one) (pow_nonneg (zero_le_one.trans ht) _)
      _ = t ^ (J + 1) := (pow_succ _ _).symm
      _ ≤ _ := pow_le_pow_right₀ ht (le_max_right _ _)
    have hmean : |m n c - m n 0| ≤ |B| * t ^ L := calc
      _ ≤ B * t ^ J * ‖c‖ := by
        simpa only [norm_zero, add_zero, sub_zero] using hstab n c 0
      _ = B * (t ^ J * ‖c‖) := mul_assoc _ _ _
      _ ≤ |B| * (t ^ J * ‖c‖) := mul_le_mul_of_nonneg_right (le_abs_self _) (by positivity)
      _ ≤ _ := mul_le_mul_of_nonneg_left hj (abs_nonneg _)
    have hcenter : |P.avg f c x - m n c| ≤ |Z n x| * t ^ L :=
      (hfluct n c x).trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_right₀ ht (le_max_left _ _)) (abs_nonneg _))
    have hcoef : |Z n x| + |B| + Q ≤ H * (1 + |Z n x|) := by
      dsimp only [H]
      nlinarith only [hQ, abs_nonneg B, mul_nonneg hQ (abs_nonneg (Z n x)),
        mul_nonneg (abs_nonneg B) (abs_nonneg (Z n x))]
    calc
      |P.avg f c x| = |((P.avg f c x - m n c) + (m n c - m n 0)) + m n 0| := by
        congr 1
        ring
      _ ≤ |P.avg f c x - m n c| + |m n c - m n 0| + |m n 0| :=
        (abs_add_le _ _).trans ((add_le_add_iff_right _).2 (abs_add_le _ _))
      _ ≤ |Z n x| * t ^ L + |B| * t ^ L + Q * t ^ L :=
        add_le_add (add_le_add hcenter hmean) ((hm₀ n).trans (le_mul_of_one_le_right hQ hp))
      _ = (|Z n x| + |B| + Q) * t ^ L := by ring
      _ ≤ _ := (mul_le_mul_of_nonneg_right hcoef (by positivity)).trans_eq (mul_assoc _ _ _)
  obtain ⟨Cθ, hmθ⟩ := hθ (2 * k * L)
  let C' : ℝ := 2 ^ (2 * k) * (1 + max C 0)
  let Cθ' : ℝ := 2 ^ (2 * k * L) * (1 + Cθ)
  refine ⟨max 0 (H ^ k * (C' + Cθ')), fun n => ?_⟩
  by_cases hn : 0 < n
  · obtain ⟨hiZ, hmeanZ⟩ := hmZ n
    obtain ⟨hiθ, hmeanθ⟩ := hmθ n hn
    let a (ω : Ω n) := 1 + |Z n (X n ω)|
    let v (ω : Ω n) := 1 + ‖θ n ω‖
    have hZi := (hX n).integrable_comp_of_integrable hiZ
    have hZmean : (∫ ω, |Z n (X n ω)| ^ (2 * k) ∂μ n) ≤ max C 0 := calc
      _ = ∫ x, |Z n x| ^ (2 * k) ∂drawLaw E V n := by
        rw [← (hX n).map_eq]
        exact (integral_map (hX n).measurable.aemeasurable
          ((hZ n).abs.pow_const _).aestronglyMeasurable).symm
      _ ≤ C / ((n : ℝ) + 1) ^ k := hmeanZ
      _ ≤ max C 0 / ((n : ℝ) + 1) ^ k :=
        div_le_div_of_nonneg_right (le_max_left _ _) (by positivity)
      _ ≤ max C 0 := div_le_self (le_max_right _ _) (by
        simpa only [one_pow] using
          pow_le_pow_left₀ zero_le_one (le_add_of_nonneg_left (Nat.cast_nonneg n : (0 : ℝ) ≤ n)) k)
    have haM : AEMeasurable (fun ω => |Z n (X n ω)|) (μ n) :=
      ((hZ n).comp (hX n).measurable).abs.aemeasurable
    obtain ⟨ha, hA⟩ := one_add_moment haM (fun _ => abs_nonneg _) hZi hZmean
    obtain ⟨hv, hV⟩ := one_add_moment (hm n).norm (fun _ => norm_nonneg _) hiθ hmeanθ
    let G (ω : Ω n) := H ^ k * (a ω ^ (2 * k) + v ω ^ (2 * k * L))
    have hG : Integrable G (μ n) := (ha.add hv).const_mul _
    have hle (ω : Ω n) : |P.avg f (θ n ω) (X n ω)| ^ k ≤ G ω := calc
      _ ≤ (H * (a ω * v ω ^ L)) ^ k :=
        pow_le_pow_left₀ (abs_nonneg _) (henvelope n (θ n ω) (X n ω)) k
      _ = H ^ k * (a ω ^ k * (v ω ^ L) ^ k) := by rw [mul_pow, mul_pow]
      _ ≤ G ω := by
        apply mul_le_mul_of_nonneg_left _ (pow_nonneg hH _)
        have hpos : 0 ≤ a ω ^ k * (v ω ^ L) ^ k := by
          dsimp only [a, v]
          positivity
        calc
          _ ≤ 2 * a ω ^ k * (v ω ^ L) ^ k := by nlinarith only [hpos]
          _ ≤ (a ω ^ k) ^ 2 + ((v ω ^ L) ^ k) ^ 2 := two_mul_le_add_sq _ _
          _ = _ := by
            rw [← pow_mul (a ω) k 2, ← pow_mul (v ω ^ L) k 2, ← pow_mul (v ω) L (k * 2),
              Nat.mul_comm k 2, Nat.mul_comm L (2 * k)]
    have hinput : AEMeasurable (fun ω => ((X n ω, θ n ω) : VectorInput M V d n)) (μ n) :=
      (hX n).measurable.aemeasurable.prodMk (hm n)
    have hread := measurable_readout (K := K) P hf.1.continuous n
    have hy : AEMeasurable (fun ω => P.avg f (θ n ω) (X n ω)) (μ n) :=
      hread.comp_aemeasurable (f := fun ω => ((X n ω, θ n ω) : VectorInput M V d n)) hinput
    have hmeas : AEStronglyMeasurable (fun ω => |P.avg f (θ n ω) (X n ω)| ^ k) (μ n) :=
      (hy.abs.pow_const k).aestronglyMeasurable
    refine ⟨hG.mono' hmeas (ae_of_all _ fun ω => ?_), ?_⟩
    · rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) _)]
      exact hle ω
    calc
      _ ≤ ∫ ω, G ω ∂μ n :=
        integral_mono_of_nonneg (ae_of_all _ fun ω => pow_nonneg (abs_nonneg _) _) hG (ae_of_all _ hle)
      _ ≤ H ^ k * (C' + Cθ') := by
        dsimp only [G]
        rw [integral_const_mul, integral_add ha hv]
        exact mul_le_mul_of_nonneg_left (add_le_add hA hV) (pow_nonneg hH _)
      _ ≤ _ := le_max_right _ _
  · have hz : n = 0 := by omega
    subst n
    simp only [PrimitiveProgram.avg, Nat.cast_zero, div_zero, abs_zero, zero_pow hk]
    refine ⟨integrable_const _, ?_⟩
    simpa only [integral_zero] using le_max_left (0 : ℝ) (H ^ k * (C' + Cθ'))

/-- A higher uniform absolute moment upgrades convergence in probability on varying width spaces. -/
theorem eLpNorm_of_moment {Y : ∀ n, Ω n → ℝ} {a p : ℝ} (hp : 1 ≤ p)
    {k : ℕ} (hk : p < k) (hm : ∀ n, AEMeasurable (Y n) (μ n))
    (hY : CvP μ Y a) (hM : ∃ B : ℝ, ∀ n, Integrable (fun ω => |Y n ω| ^ k) (μ n) ∧
      ∫ ω, |Y n ω| ^ k ∂μ n ≤ B) :
    (∀ n, MemLp (Y n) (ENNReal.ofReal p) (μ n)) ∧
      Tendsto (fun n => eLpNorm (fun ω => Y n ω - a) (ENNReal.ofReal p) (μ n)) atTop (𝓝 0) := by
  classical
  have hp0 : 0 < p := zero_lt_one.trans_le hp
  have hkpos : 0 < (k : ℝ) := hp0.trans hk
  have hp1 : 1 ≤ ENNReal.ofReal p := by
    simpa only [ENNReal.ofReal_one] using ENNReal.ofReal_le_ofReal hp
  have hpk : ENNReal.ofReal p ≤ (k : ℝ≥0∞) := by
    simpa only [ENNReal.ofReal_natCast] using ENNReal.ofReal_le_ofReal hk.le
  have hk0 : (k : ℝ≥0∞) ≠ 0 := (zero_lt_one.trans_le (hp1.trans hpk)).ne'
  have hkTop := ENNReal.natCast_ne_top k
  obtain ⟨B, hB⟩ := hM
  have hYk (n : ℕ) : MemLp (Y n) k (μ n) := by
    apply (integrable_norm_rpow_iff (hm n).aestronglyMeasurable hk0 hkTop).1
    simpa only [Real.norm_eq_abs, ENNReal.toReal_natCast, Real.rpow_natCast] using (hB n).1
  refine ⟨fun n => (hYk n).mono_exponent hpk, ?_⟩
  let err (n : ℕ) (ω : Ω n) := Y n ω - a
  have herr (n : ℕ) : MemLp (err n) k (μ n) := (hYk n).sub (memLp_const a)
  let C : ℝ≥0∞ := ENNReal.ofReal (B ^ (k : ℝ)⁻¹) + ‖a‖ₑ
  have hC : C ≠ ∞ := by
    exact ENNReal.add_ne_top.2 ⟨ENNReal.ofReal_ne_top, by simp⟩
  have hbound (n : ℕ) : eLpNorm (err n) k (μ n) ≤ C := by
    have hYn : eLpNorm (Y n) k (μ n) ≤ ENNReal.ofReal (B ^ (k : ℝ)⁻¹) := by
      rw [MemLp.eLpNorm_eq_integral_rpow_norm hk0 hkTop (hYk n)]
      simp only [Real.norm_eq_abs, ENNReal.toReal_natCast, Real.rpow_natCast]
      exact ENNReal.ofReal_le_ofReal (Real.rpow_le_rpow
        (integral_nonneg fun ω => pow_nonneg (abs_nonneg (Y n ω)) k) (hB n).2
        (inv_nonneg.mpr hkpos.le))
    calc
      eLpNorm (err n) k (μ n) ≤ eLpNorm (Y n) k (μ n) + eLpNorm (fun _ : Ω n => a) k (μ n) :=
        eLpNorm_sub_le (hp1.trans hpk)
      _ ≤ C := by
        simpa only [C, eLpNorm_const' a hk0 hkTop, measure_univ, ENNReal.one_rpow, mul_one] using
          add_le_add hYn (le_refl ‖a‖ₑ)
  apply ENNReal.tendsto_nhds_zero.2
  intro ε hε
  obtain ⟨r, _, hr, hrε⟩ := ENNReal.lt_iff_exists_real_btwn.1 hε
  let t : ℝ := r / 2
  have ht : 0 < t := half_pos (ENNReal.ofReal_pos.1 hr)
  let s (n : ℕ) := toMeasurable (μ n) {ω : Ω n | t ≤ |err n ω|}
  have hs (n : ℕ) : MeasurableSet (s n) := measurableSet_toMeasurable _ _
  have hprob : Tendsto (fun n => μ n (s n)) atTop (𝓝 0) := by
    simpa only [s, measure_toMeasurable] using hY t ht
  let b : ℝ := 1 / p - 1 / (k : ℝ)
  have hb : 0 < b := sub_pos.mpr (one_div_lt_one_div_of_lt hp0 hk)
  have hpow : Tendsto (fun n => μ n (s n) ^ b) atTop (𝓝 0) := by
    simpa only [Function.comp_def, ENNReal.zero_rpow_of_pos hb] using
      (ENNReal.continuous_rpow_const (y := b)).continuousAt.tendsto.comp hprob
  have htail : Tendsto (fun n => C * μ n (s n) ^ b) atTop (𝓝 0) := by
    simpa only [Function.comp_def, mul_zero] using
      (ENNReal.continuous_const_mul hC).continuousAt.tendsto.comp hpow
  filter_upwards [ENNReal.tendsto_nhds_zero.1 htail _ (ENNReal.ofReal_pos.2 ht)] with n hn
  have hsmall : eLpNorm ((s n)ᶜ.indicator (err n)) (ENNReal.ofReal p) (μ n) ≤ ENNReal.ofReal t := by
    have hmSmall := (herr n).aestronglyMeasurable.indicator (hs n).compl
    have hpoint : ∀ ω, ‖(s n)ᶜ.indicator (err n) ω‖ ≤ t := by
      intro ω
      by_cases hω : ω ∈ s n
      · have hc : ω ∉ (s n)ᶜ := fun hnot => hnot hω
        simpa only [Set.indicator_of_notMem hc, norm_zero] using ht.le
      · have hlt : |err n ω| < t := lt_of_not_ge fun hω' =>
          hω (subset_toMeasurable (μ n) {ω : Ω n | t ≤ |err n ω|} hω')
        have hc : ω ∈ (s n)ᶜ := hω
        simpa only [Set.indicator_of_mem hc, Real.norm_eq_abs] using hlt.le
    simpa only [measure_univ, ENNReal.one_rpow, one_mul] using
      eLpNorm_le_of_ae_bound (p := ENNReal.ofReal p) hmSmall (ae_of_all _ hpoint)
  -- Hölder on the restricted tail measure gives the positive power of its mass.
  have hlarge : eLpNorm ((s n).indicator (err n)) (ENNReal.ofReal p) (μ n) ≤ C * μ n (s n) ^ b := by
    rw [eLpNorm_indicator_eq_eLpNorm_restrict (hs n)]
    calc
      _ ≤ eLpNorm (err n) k ((μ n).restrict (s n)) * μ n (s n) ^ b := by
        simpa only [Measure.restrict_apply_univ, ENNReal.toReal_ofReal hp0.le, ENNReal.toReal_natCast, b] using
          eLpNorm_le_eLpNorm_mul_rpow_measure_univ (μ := (μ n).restrict (s n)) hpk
            ((herr n).aestronglyMeasurable.mono_measure Measure.restrict_le_self)
      _ ≤ _ := mul_le_mul' ((eLpNorm_mono_measure (ν := (μ n).restrict (s n))
        (err n) Measure.restrict_le_self).trans (hbound n)) le_rfl
  have hsplit : (s n)ᶜ.indicator (err n) + (s n).indicator (err n) = err n := by
    funext ω
    by_cases hω : ω ∈ s n
    · have hc : ω ∉ (s n)ᶜ := fun hnot => hnot hω
      simp only [Pi.add_apply, Set.indicator_of_notMem hc, Set.indicator_of_mem hω, zero_add]
    · have hc : ω ∈ (s n)ᶜ := hω
      simp only [Pi.add_apply, Set.indicator_of_mem hc, Set.indicator_of_notMem hω, add_zero]
  change eLpNorm (err n) (ENNReal.ofReal p) (μ n) ≤ ε
  calc
    _ = eLpNorm ((s n)ᶜ.indicator (err n) + (s n).indicator (err n)) (ENNReal.ofReal p) (μ n) :=
      congrArg (fun g => eLpNorm g (ENNReal.ofReal p) (μ n)) hsplit.symm
    _ ≤ eLpNorm ((s n)ᶜ.indicator (err n)) (ENNReal.ofReal p) (μ n) +
        eLpNorm ((s n).indicator (err n)) (ENNReal.ofReal p) (μ n) := eLpNorm_add_le hp1
    _ ≤ ENNReal.ofReal t + ENNReal.ofReal t := add_le_add hsmall (hlarge.trans hn)
    _ ≤ ε := by
      have htadd : t + t = r := by
        dsimp only [t]
        ring
      rw [← ENNReal.ofReal_add ht.le ht.le, htadd]
      exact hrε.le

/-- Every finite real p in [1,∞) is covered by the Lᵖ clause [TP4b:1219-1239]. -/
theorem nongaussian_scalar_lp (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hm : ∀ n, AEMeasurable (θ n) (μ n)) (hM : ScalarMoments μ θ)
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (c₀ a)) {p : ℝ} (hp : 1 ≤ p) :
    (∀ n, MemLp (fun ω => P.avg f (θ n ω) (X n ω)) (ENNReal.ofReal p) (μ n)) ∧
      Tendsto (fun n => eLpNorm (fun ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)
        (ENNReal.ofReal p) (μ n)) atTop (𝓝 0) := by
  obtain ⟨k, hk⟩ := exists_nat_gt p
  have hY := nongaussian_scalar_in_probability P E hs hf hX hθ
  have hB := readout_moment_bound P E hs hf hX hm hM k
  have hmeas (n : ℕ) : AEMeasurable (fun ω => P.avg f (θ n ω) (X n ω)) (μ n) := by
    have hz : AEMeasurable (fun ω => ((X n ω, θ n ω) : VectorInput M V d n)) (μ n) :=
      (hX n).measurable.aemeasurable.prodMk (hm n)
    have hc : Continuous f := hf.1.continuous
    have hr := measurable_readout (K := K) (f := f) P hc n
    have h2 : AEMeasurable ((fun z : VectorInput M V d n => P.avg f z.2 z.1) ∘
        fun ω => ((X n ω, θ n ω) : VectorInput M V d n)) (μ n) := hr.comp_aemeasurable hz
    exact h2
  exact eLpNorm_of_moment hp hk hmeas hY hB

/-- A local linear error bound preserves complete root rates under a pullback of the error law. -/
theorem rootRate_of_local_bound {T : ℕ → Type*} [∀ n, MeasurableSpace (T n)]
    {ρ : ∀ n, Measure (T n)} {Z : ∀ n, Ω n → T n} (hZ : ∀ n, MeasurePreserving (Z n) (μ n) (ρ n))
    {U : ∀ n, T n → ℝ} (hU : RootRate ρ U)
    {H Y : ∀ n, Ω n → ℝ} (hH : RootRate μ H) {A : ℝ}
    (h : ∀ n ω, |H n ω| ≤ 1 → |Y n ω| ≤ A * |H n ω| + |U n (Z n ω)|) : RootRate μ Y := by
  classical
  intro ε hε δ hδ
  have hA : 0 < |A| + 1 := by linarith only [abs_nonneg A]
  let d := δ / (|A| + 1)
  have hd : 0 < d := div_pos hδ hA
  let w (n : ℕ) : ℝ := (n : ℝ) ^ (-(1 / 2 : ℝ) + ε)
  let bad (n : ℕ) : Set (Ω n) := {ω | 1 ≤ |H n ω|}
  let hTail (n : ℕ) : Set (Ω n) := {ω | d * w n ≤ |H n ω|}
  let uTail (n : ℕ) : Set (T n) := {z | d * w n ≤ |U n z|}
  have hbad : SummableRate (fun m => μ (m + 1) (bad (m + 1))) := by
    simpa only [bad, neg_add_cancel, Real.rpow_zero, one_mul] using
      hH (1 / 2) (by norm_num) 1 one_pos
  refine rateIdeal_summableRate.mono (fun m => ?_)
    (rateIdeal_summableRate.add (rateIdeal_summableRate.add hbad (hH ε hε d hd)) (hU ε hε d hd))
  let n := m + 1
  change μ n {ω | δ * w n ≤ |Y n ω|} ≤ (μ n (bad n) + μ n (hTail n)) + ρ n (uTail n)
  have hsub : {ω : Ω n | δ * w n ≤ |Y n ω|} ⊆
      (bad n ∪ hTail n) ∪ (Z n) ⁻¹' uTail n := by
    intro ω hω
    by_contra hout
    have hgood : |H n ω| < 1 := lt_of_not_ge fun ht => hout (Or.inl (Or.inl ht))
    have hh : |H n ω| < d * w n := lt_of_not_ge fun ht => hout (Or.inl (Or.inr ht))
    have hu : |U n (Z n ω)| < d * w n := lt_of_not_ge fun ht => hout (Or.inr ht)
    change δ * w n ≤ |Y n ω| at hω
    apply not_lt_of_ge hω
    calc
      |Y n ω| ≤ A * |H n ω| + |U n (Z n ω)| := h n ω hgood.le
      _ < |A| * (d * w n) + d * w n :=
        add_lt_add_of_le_of_lt (mul_le_mul (le_abs_self A) hh.le (abs_nonneg _) (abs_nonneg A)) hu
      _ = (d * (|A| + 1)) * w n := by ring
      _ = δ * w n := by rw [show d * (|A| + 1) = δ from div_mul_cancel₀ _ hA.ne']
  calc
    _ ≤ μ n (bad n ∪ hTail n) + μ n ((Z n) ⁻¹' uTail n) :=
      (measure_mono hsub).trans (measure_union_le _ _)
    _ ≤ _ := add_le_add (measure_union_le _ _) ((hZ n).measure_preimage_le (uTail n))

/-- P74's coupling-free scalar rate transfers under complete-rate inputs [TP4b:1219-1239]. -/
theorem nongaussian_scalar_rate (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (drawLaw E V n))
    (hθ : RootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    RootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀) := by
  obtain ⟨A, U, _, hu, _, h⟩ := local_readout_control P E hs hf c₀
  apply rootRate_of_local_bound hX hu hθ (A := A)
  intro n ω hn
  simpa only [abs_of_nonneg (norm_nonneg _)] using
    h n (θ n ω) (X n ω) (by simpa only [abs_of_nonneg (norm_nonneg _)] using hn)

end WidthLaws

variable {S : Type*} [MeasurableSpace S] {μ : Measure S} [IsProbabilityMeasure μ]
    {X : ∀ n, S → PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ}

/-- On the given space the summable fluctuation is eventually negligible on the scalar neighborhood. -/
theorem readout_ae_control (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n)) (c₀ : Fin d → ℝ) :
    ∃ (A : ℝ) (U : ℕ → S → ℝ), ASRootRate μ U ∧
      ∀ n c ω, ‖c - c₀‖ ≤ 1 →
        |P.avg f c (X n ω) - P.encoded.ketAvg f c₀| ≤ A * ‖c - c₀‖ + |U n ω| := by
  obtain ⟨A, U, _, hu, _, h⟩ := local_readout_control P E hs hf c₀
  exact ⟨A, fun n ω => U n (X n ω),
    asRootRate_of_complete (ρ := μ) hu X (fun n => (hX n).measurable) (fun n => (hX n).map_eq),
    fun n c ω hc => h n c (X n ω) hc⟩

/-- Setup 2.6.4 preserves a.s. convergence on the original probability space [TP4b:1219-1239]. -/
theorem nongaussian_scalar_ae (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => P.avg f (θ n ω) (X n ω)) atTop (𝓝 (P.encoded.ketAvg f c₀)) := by
  obtain ⟨A, U, hu, h⟩ := readout_ae_control P E hs hf hX c₀
  filter_upwards [hu, hθ] with ω hU ht
  have hzero := hU (1 / 2) (by norm_num)
  simp only [sub_self, Real.rpow_zero, one_mul] at hzero
  have hd := (ht.sub (tendsto_const_nhds (x := c₀))).norm
  simp only [sub_self, norm_zero] at hd
  apply tendsto_iff_norm_sub_tendsto_zero.2
  refine squeeze_zero' (g := fun n => A * ‖θ n ω - c₀‖ + |U n ω|)
    (Eventually.of_forall fun _ => norm_nonneg _) ?_ ?_
  · filter_upwards [hd.eventually (gt_mem_nhds zero_lt_one)] with n hn
    exact h n _ ω hn.le
  · simpa only [mul_zero, abs_zero, add_zero] using
      ((tendsto_const_nhds (x := A)).mul hd).add hzero.abs

/-- The moving-threshold a.s. conclusion uses the same coupling as its input rate [TP4b:1219-1239]. -/
theorem nongaussian_scalar_rate_as (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hθ : ASRootRate μ (fun n ω => ‖θ n ω - c₀‖)) :
    ASRootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀) := by
  obtain ⟨A, U, hu, h⟩ := readout_ae_control P E hs hf hX c₀
  filter_upwards [hθ, hu] with ω hθω hUω
  have hsmall := hθω (1 / 2) (by norm_num)
  simp only [sub_self, Real.rpow_zero, one_mul] at hsmall
  intro ε hε
  let w (n : ℕ) : ℝ := (n : ℝ) ^ ((1 / 2 : ℝ) - ε)
  have hup : Tendsto (fun n => A * (w n * ‖θ n ω - c₀‖) + |w n * U n ω|) atTop (𝓝 0) := by
    simpa only [mul_zero, abs_zero, add_zero] using
      ((tendsto_const_nhds (x := A)).mul (hθω ε hε)).add (hUω ε hε).abs
  apply tendsto_zero_iff_norm_tendsto_zero.2
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ hup
  filter_upwards [hsmall.eventually (gt_mem_nhds zero_lt_one)] with n hn
  have hw : 0 ≤ w n := Real.rpow_nonneg (Nat.cast_nonneg n) _
  change ‖w n * (P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)‖ ≤ _
  simp only [Real.norm_eq_abs, abs_mul, abs_of_nonneg hw]
  calc
    _ ≤ w n * (A * ‖θ n ω - c₀‖ + |U n ω|) :=
      mul_le_mul_of_nonneg_left (h n _ ω hn.le) hw
    _ = _ := by ring

/-- All three scalar conclusions of Theorem 2.6.10 on the supplied Setup 2.6.4 space [TP4b:1219-1239]. -/
theorem nongaussian_master (hs : SmoothPrefix P.encoded K) (hf : Univ.PolySmooth f)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n))
    (hm : ∀ n, AEMeasurable (θ n) μ) (hM : ScalarMoments (fun _ => μ) θ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    (∀ᵐ ω ∂μ, Tendsto (fun n => P.avg f (θ n ω) (X n ω)) atTop (𝓝 (P.encoded.ketAvg f c₀))) ∧
      (∀ p : ℝ, 1 ≤ p →
        (∀ n, MemLp (fun ω => P.avg f (θ n ω) (X n ω)) (ENNReal.ofReal p) μ) ∧
        Tendsto (fun n => eLpNorm (fun ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)
          (ENNReal.ofReal p) μ) atTop (𝓝 0)) ∧
      (ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
        ASRootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)) := by
  refine ⟨nongaussian_scalar_ae P E hs hf hX hθ, fun p hp => ?_,
    nongaussian_scalar_rate_as P E hs hf hX⟩
  refine nongaussian_scalar_lp P E hs hf hX hm hM ?_ hp
  intro a
  have ht : TendstoInMeasure μ (fun n ω => θ n ω a) atTop (fun _ => c₀ a) :=
    tendstoInMeasure_of_tendsto_ae
      (fun n => ((measurable_pi_apply a).comp_aemeasurable (hm n)).aestronglyMeasurable)
      (hθ.mono fun _ h => tendsto_pi_nhds.1 h a)
  simpa only [CvP, Real.dist_eq] using tendstoInMeasure_iff_dist.1 ht

end TensorEngine.Programs.OuterNG
