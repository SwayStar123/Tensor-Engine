/- One block step of the layered universality proof (task 41), abstractly. Rows i = 1..n of an iid block array a (law
   `blockLaw μ n`) act on inputs X_j ∈ ℝ^B that depend on an independent sample ω: S_i = Σ_j a_ij X_j = `rowS X (a i)`.
   For test functions f_i(S) (C³ with bounded derivatives, depending on ω and i) the average (1/n) Σ_i f_i(S_i)
   converges in probability to c as soon as (1) the Gram matrix of X tends to that of a reference array Xs, (2)
   Σ_j ‖X_j‖³ → 0, (3) the average of E f_i(rowS Xs g), g ~ N(0, I), tends to c. Route: conditional LLN over the rows
   (`rows_lln`), Lindeberg replacement by Gaussian weights (`lindeberg_sum`), and the Gaussian interpolation
   `gauss_gram_lip`. -/
import TensorEngine.Proofs.Programs.Univ.Layered.Interp
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Sum

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

variable {B n' : ℕ}

/-- If |Y| ≤ Z and Z → 0 in probability then Y → 0 in probability. -/
lemma CvP.of_abs_le {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}
    {Y Z : ∀ n, Ω n → ℝ} (hZ : CvP P Z 0) (h : ∀ n ω, |Y n ω| ≤ Z n ω) : CvP P Y 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hZ ε hε)
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => measure_mono fun ω hω => ?_)
  have := (h n ω)
  simp only [Set.mem_ofPred_eq, sub_zero] at hω ⊢
  exact hω.trans (this.trans (le_abs_self _))

/-- A partial second derivative is bounded by the norm of the second Fréchet derivative. -/
lemma abs_hess_le {f : (Fin B → ℝ) → ℝ} (c a : Fin B) (x : Fin B → ℝ) :
    |hess f c a x| ≤ ‖iteratedFDeriv ℝ 2 f x‖ := by
  have h := (iteratedFDeriv ℝ 2 f x).le_opNorm ![Pi.single c 1, Pi.single a 1]
  rw [iteratedFDeriv_two_apply] at h
  simp only [Fin.prod_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Pi.norm_single, norm_one, mul_one,
    Real.norm_eq_abs] at h
  exact h

lemma measurable_rowS_joint {Ω : Type*} [MeasurableSpace Ω] {n : ℕ} {X : Ω → Fin n → Fin B → ℝ}
    (hX : Measurable X) : Measurable fun q : Ω × (Fin n → ℝ) => rowS (X q.1) q.2 := by
  refine measurable_pi_iff.2 fun b => Finset.measurable_sum _ fun j _ => ?_
  exact ((measurable_pi_apply j).comp measurable_snd).mul
    (((measurable_pi_apply b).comp (measurable_pi_apply j)).comp (hX.comp measurable_fst))


/-- Transfer a limit in probability along the second factor of a product with a probability law. -/
lemma CvP.prod_snd {Ω₁ Ω₂ : ℕ → Type*} [∀ n, MeasurableSpace (Ω₁ n)] [∀ n, MeasurableSpace (Ω₂ n)]
    {μ₁ : ∀ n, Measure (Ω₁ n)} [∀ n, IsProbabilityMeasure (μ₁ n)] {μ₂ : ∀ n, Measure (Ω₂ n)}
    [∀ n, SFinite (μ₂ n)] {Y : ∀ n, Ω₂ n → ℝ} {c : ℝ} (h : CvP μ₂ Y c) :
    CvP (fun n => (μ₁ n).prod (μ₂ n)) (fun n q => Y n q.2) c := by
  intro ε hε
  refine (h ε hε).congr fun n => ?_
  have : {q : Ω₁ n × Ω₂ n | ε ≤ |Y n q.2 - c|} = Set.univ ×ˢ {ω | ε ≤ |Y n ω - c|} := by
    ext q
    simp
  rw [this, Measure.prod_prod, measure_univ, one_mul]

/-- The converse: an observable of the second factor converging under the product law converges under that factor. -/
lemma CvP.of_prod_snd {Ω₁ Ω₂ : ℕ → Type*} [∀ n, MeasurableSpace (Ω₁ n)] [∀ n, MeasurableSpace (Ω₂ n)]
    {μ₁ : ∀ n, Measure (Ω₁ n)} [∀ n, IsProbabilityMeasure (μ₁ n)] {μ₂ : ∀ n, Measure (Ω₂ n)}
    [∀ n, SFinite (μ₂ n)] {Y : ∀ n, Ω₂ n → ℝ} {c : ℝ}
    (h : CvP (fun n => (μ₁ n).prod (μ₂ n)) (fun n q => Y n q.2) c) : CvP μ₂ Y c := by
  intro ε hε
  refine (h ε hε).congr fun n => ?_
  have : {q : Ω₁ n × Ω₂ n | ε ≤ |Y n q.2 - c|} = Set.univ ×ˢ {ω | ε ≤ |Y n ω - c|} := by
    ext q
    simp
  rw [this, Measure.prod_prod, measure_univ, one_mul]

/-- A nonnegative sequence converging in probability, damped by n^(-1/2), tends to 0 in probability. -/
lemma cvp_zero_of_sqrt {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}
    {Y : ∀ n, Ω n → ℝ} {τ : ℝ} (hY : CvP P Y τ) (h0 : ∀ n ω, 0 ≤ Y n ω) :
    CvP P (fun n ω => (Real.sqrt n)⁻¹ * Y n ω) 0 := by
  intro ε hε
  have hlim : Tendsto (fun n : ℕ => (Real.sqrt n)⁻¹ * (|τ| + 1)) atTop (𝓝 0) := by
    have : Tendsto (fun n : ℕ => (Real.sqrt n)⁻¹) atTop (𝓝 0) :=
      tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
    simpa using this.mul_const (|τ| + 1)
  have hev := hlim.eventually (gt_mem_nhds hε)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hY 1 one_pos)
    (Eventually.of_forall fun n => zero_le) (hev.mono fun n hn => measure_mono fun ω hω => ?_)
  simp only [Set.mem_ofPred_eq, sub_zero] at hω ⊢
  by_contra hc
  push Not at hc
  have hY1 : Y n ω < |τ| + 1 := by
    have := (abs_lt.1 hc).2
    linarith [le_abs_self τ]
  have hs : 0 ≤ (Real.sqrt n)⁻¹ := by positivity
  rw [abs_of_nonneg (mul_nonneg hs (h0 n ω))] at hω
  nlinarith [mul_le_mul_of_nonneg_left hY1.le hs]

/-- The average of the nonnegative-error terms: |Σ d_i / n| ≤ b when every |d_i| ≤ b. -/
lemma abs_avg_le {n : ℕ} {d : Fin n → ℝ} {b : ℝ} (hb : 0 ≤ b) (h : ∀ i, |d i| ≤ b) : |(∑ i, d i) / n| ≤ b := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simpa using hb
  rw [abs_div, Nat.abs_cast, div_le_iff₀ (Nat.cast_pos.2 hn)]
  calc |∑ i, d i| ≤ ∑ i, |d i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i : Fin n, b := Finset.sum_le_sum fun i _ => h i
    _ = b * n := by simp [mul_comm]

section Block

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (P : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (P n)]
  {μ : Measure ℝ}

/-- **Conditional LLN over the rows.** Given the sample ω, the row average of bounded f_i(rowS X (a i)) is within
    ε of its conditional mean with probability at least 1 - C₀² / (ε² n). -/
lemma block_lln (hμ : Std μ) {X : ∀ n, Ω n → Fin n → Fin B → ℝ} (hX : ∀ n, Measurable (X n))
    {f : ∀ n, Ω n → Fin n → (Fin B → ℝ) → ℝ}
    (hfm : ∀ n i, Measurable fun q : Ω n × (Fin B → ℝ) => f n q.1 i q.2) {C0 : ℝ}
    (h0 : ∀ n ω i s, |f n ω i s| ≤ C0) :
    CvP (fun n => (blockLaw μ n).prod (P n))
      (fun n q => (∑ i, f n q.2 i (rowS (X n q.2) (q.1 i))) / n
        - (∑ i, ∫ w, f n q.2 i (rowS (X n q.2) w) ∂rowLaw μ n) / n) 0 := by
  have := hμ.prob
  refine CvP.of_le (fun ε n => ENNReal.ofReal (C0 ^ 2 / (ε ^ 2 * n))) (fun ε hε => ?_) fun ε hε => ?_
  · rw [← ENNReal.ofReal_zero]
    refine ENNReal.tendsto_ofReal ?_
    have : Tendsto (fun n : ℕ => C0 ^ 2 / ε ^ 2 / (n : ℝ)) atTop (𝓝 0) := tendsto_const_div_atTop_nhds_zero_nat _
    refine this.congr fun n => ?_
    rw [div_div, mul_comm (ε ^ 2)]
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hmeas : ∀ i, Measurable fun p : Ω n × (Fin n → ℝ) => f n p.1 i (rowS (X n p.1) p.2) := fun i =>
    (hfm n i).comp (measurable_fst.prodMk (measurable_rowS_joint (hX n)))
  have hA : Measurable fun q : (Fin n → Fin n → ℝ) × Ω n => (∑ i, f n q.2 i (rowS (X n q.2) (q.1 i))) / n := by
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact (hfm n i).comp (measurable_snd.prodMk ((measurable_rowS_joint (hX n)).comp
      (measurable_snd.prodMk ((measurable_pi_apply i).comp measurable_fst))))
  have hE : Measurable fun ω : Ω n => (∑ i, ∫ w, f n ω i (rowS (X n ω) w) ∂rowLaw μ n) / n :=
    (Finset.measurable_sum _ fun i _ =>
      (hmeas i).stronglyMeasurable.integral_prod_right'.measurable).div_const _
  have hset : MeasurableSet {q : (Fin n → Fin n → ℝ) × Ω n | ε ≤ |(∑ i, f n q.2 i (rowS (X n q.2) (q.1 i))) / n
      - (∑ i, ∫ w, f n q.2 i (rowS (X n q.2) w) ∂rowLaw μ n) / n - 0|} :=
    measurableSet_le measurable_const (((hA.sub (hE.comp measurable_snd)).sub measurable_const).abs)
  rw [Measure.prod_apply_symm hset]
  refine le_trans (lintegral_mono (g := fun _ => ENNReal.ofReal (C0 ^ 2 / (ε ^ 2 * n))) fun ω => ?_)
    (le_of_eq (by simp))
  show blockLaw μ n {a | ε ≤ |(∑ i, f n ω i (rowS (X n ω) (a i))) / n
      - (∑ i, ∫ w, f n ω i (rowS (X n ω) w) ∂rowLaw μ n) / n - 0|} ≤ _
  simp only [sub_zero]
  have hf : ∀ i, Measurable (f n ω i) := fun i => (hfm n i).comp (measurable_const.prodMk measurable_id)
  have hf2 : ∀ i, Integrable (fun w => f n ω i (rowS (X n ω) w) ^ 2) (rowLaw μ n) := fun i =>
    Integrable.of_bound (((hf i).comp (measurable_rowS (X n ω))).pow_const 2).aestronglyMeasurable (C0 ^ 2)
      (ae_of_all _ fun w => by
        rw [Real.norm_eq_abs, abs_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) (h0 n ω i _) 2)
  have hlln := rows_lln μ (X n ω) hf hf2 hε
  have hint : ∀ i, ∫ w, f n ω i (rowS (X n ω) w) ^ 2 ∂rowLaw μ n ≤ C0 ^ 2 := fun i => by
    have := norm_integral_le_of_norm_le_const (μ := rowLaw μ n) (f := fun w => f n ω i (rowS (X n ω) w) ^ 2)
      (C := C0 ^ 2) (ae_of_all _ fun w => by
        rw [Real.norm_eq_abs, abs_pow]
        exact pow_le_pow_left₀ (abs_nonneg _) (h0 n ω i _) 2)
    simpa [Real.norm_eq_abs] using (le_abs_self _).trans this
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.2 hn
  calc blockLaw μ n _ = ENNReal.ofReal ((blockLaw μ n).real _) := (ENNReal.ofReal_toReal (measure_ne_top _ _)).symm
    _ ≤ ENNReal.ofReal (C0 ^ 2 / (ε ^ 2 * n)) := by
        refine ENNReal.ofReal_le_ofReal (hlln.trans ?_)
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        calc (∑ i, ∫ w, f n ω i (rowS (X n ω) w) ^ 2 ∂rowLaw μ n) * (ε ^ 2 * n)
            ≤ (n * C0 ^ 2) * (ε ^ 2 * n) := by
              refine mul_le_mul_of_nonneg_right ?_ (by positivity)
              calc _ ≤ ∑ _i : Fin n, C0 ^ 2 := Finset.sum_le_sum fun i _ => hint i
                _ = n * C0 ^ 2 := by simp
          _ = C0 ^ 2 * (ε ^ 2 * n ^ 2) := by ring

/-- **One block step.** See the module header. -/
theorem block_step (hμ : Std μ) (hmom : ∀ k : ℕ, Integrable (fun x => |x| ^ k) μ) {X : ∀ n, Ω n → Fin n → Fin B → ℝ} (hX : ∀ n, Measurable (X n))
    {f : ∀ n, Ω n → Fin n → (Fin B → ℝ) → ℝ}
    (hfm : ∀ n i, Measurable fun q : Ω n × (Fin B → ℝ) => f n q.1 i q.2) {C0 C1 C2 C3 : ℝ}
    (hfd : ∀ n ω i, ContDiff ℝ 3 (f n ω i)) (h0 : ∀ n ω i s, |f n ω i s| ≤ C0)
    (h1 : ∀ n ω i s, ‖fderiv ℝ (f n ω i) s‖ ≤ C1) (h2 : ∀ n ω i s, ‖iteratedFDeriv ℝ 2 (f n ω i) s‖ ≤ C2)
    (h3 : ∀ n ω i s, ‖iteratedFDeriv ℝ 3 (f n ω i) s‖ ≤ C3) (Xs : Fin n' → Fin B → ℝ)
    (hgram : ∀ a d, CvP P (fun n ω => gram (X n ω) a d) (gram Xs a d))
    (hcube : CvP P (fun n ω => ∑ j, ‖X n ω j‖ ^ 3) 0) {c : ℝ}
    (hlim : CvP P (fun n ω => (∑ i, ∫ g, f n ω i (rowS Xs g) ∂stdPi n') / n) c) :
    CvP (fun n => (blockLaw μ n).prod (P n))
      (fun n q => (∑ i, f n q.2 i (rowS (X n q.2) (q.1 i))) / n) c := by
  have := hμ.prob
  obtain ⟨K0, hK0, hLind⟩ := lindeberg_sum B 0 hμ hmom
  have : Nonempty (Ω 1) := nonempty_of_isProbabilityMeasure (P 1)
  obtain ⟨ω₀⟩ := this
  have hC3 : 0 ≤ C3 := (norm_nonneg _).trans (h3 1 ω₀ 0 0)
  have hC2 : 0 ≤ C2 := (norm_nonneg _).trans (h2 1 ω₀ 0 0)
  set E1 : ∀ n, Ω n → ℝ := fun n ω => (∑ i, ∫ w, f n ω i (rowS (X n ω) w) ∂rowLaw μ n) / n with hE1
  set E2 : ∀ n, Ω n → ℝ := fun n ω => (∑ i, ∫ g, f n ω i (rowS (X n ω) g) ∂stdPi n) / n with hE2
  set E3 : ∀ n, Ω n → ℝ := fun n ω => (∑ i, ∫ g, f n ω i (rowS Xs g) ∂stdPi n') / n with hE3
  have t1 := block_lln P hμ hX hfm h0
  -- Lindeberg: E1 - E2
  have t2 : CvP P (fun n ω => E1 n ω - E2 n ω) 0 := by
    have hZ : CvP P (fun n ω => K0 * C3 * ∑ j, ‖X n ω j‖ ^ 3) 0 := by
      have := (CvP.const (μ := P) (K0 * C3)).mul hcube
      simpa using this
    refine CvP.of_abs_le hZ fun n ω => ?_
    simp only [hE1, hE2]
    rw [← sub_div, ← Finset.sum_sub_distrib]
    refine abs_avg_le (by positivity) fun i => ?_
    have := hLind (hfd n ω i) (C := C3) (fun u => by simpa using h3 n ω i u) n (X n ω)
    simp only [pow_zero, mul_one] at this
    exact this
  -- Gaussian interpolation: E2 - E3
  have t3 : CvP P (fun n ω => E2 n ω - E3 n ω) 0 := by
    have hZ : CvP P (fun n ω => C2 / 2 * ∑ a, ∑ d, |gram (X n ω) a d - gram Xs a d|) 0 := by
      have hsum : CvP P (fun n ω => ∑ a, ∑ d, |gram (X n ω) a d - gram Xs a d|) 0 := by
        have := CvP.finset_sum (μ := P) Finset.univ (X := fun (a : Fin B) n ω => ∑ d, |gram (X n ω) a d - gram Xs a d|)
          (a := fun _ => 0) fun a _ => by
            have := CvP.finset_sum (μ := P) Finset.univ
              (X := fun (d : Fin B) n ω => |gram (X n ω) a d - gram Xs a d|) (a := fun _ => 0) fun d _ => by
                have := ((hgram a d).sub (CvP.const (μ := P) (gram Xs a d))).comp _ continuous_abs.continuousAt
                simpa using this
            simpa using this
        simpa using this
      have := (CvP.const (μ := P) (C2 / 2)).mul hsum
      simpa using this
    refine CvP.of_abs_le hZ fun n ω => ?_
    simp only [hE2, hE3]
    rw [← sub_div, ← Finset.sum_sub_distrib]
    refine abs_avg_le (by positivity) fun i => ?_
    exact gauss_gram_lip (X n ω) Xs ((hfd n ω i).of_le (by norm_num)) (C0 := C0) (C1 := C1) (C2 := C2)
      (h0 n ω i) (h1 n ω i) fun x c a => (abs_hess_le c a x).trans (h2 n ω i x)
  have t4 : CvP P (fun n ω => E3 n ω - c) 0 := by
    have := hlim.sub (CvP.const (μ := P) c)
    simpa using this
  have t5 : CvP P (fun n ω => E1 n ω - c) 0 := by
    have := (t2.add t3).add t4
    rw [show (0 : ℝ) + 0 + 0 = 0 by norm_num] at this
    exact CvP.congr (fun n ω => by ring) this
  have t6 := (CvP.prod_snd (μ₁ := fun n => blockLaw μ n) t5).add t1
  have := t6.add (CvP.const (μ := fun n => (blockLaw μ n).prod (P n)) c)
  rw [show (0 : ℝ) + 0 + c = c by norm_num] at this
  exact CvP.congr (fun n q => by simp only [hE1]; ring) this

end Block

end TensorEngine.Programs.Univ
