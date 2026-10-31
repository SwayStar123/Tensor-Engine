/- Backprop at init at x* for every depth: `backpropInit_all` (n · rms(∂f/∂h_m) ≳ 1) by induction down from the
   readout, and `backpropDeloc_all` (tight normalised fourth moment of ∂f/∂h_m), each step the Gaussian conditioning
   of one weight (`BackpropStep`) with the forward limits of `DeepInit`. -/
import TensorEngine.Soundness.BackpropStep
import TensorEngine.Soundness.DeepInit
import TensorEngine.Soundness.Grad

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP stdG)

variable {k d n : ℕ}

/-! ### Facts on φ' -/

section Dphi

variable (S : Setup k d)

/-- φ' is bounded. -/
lemma exists_dphi_bound (hS : Hyp S) : ∃ L : ℝ, 0 < L ∧ ∀ t, |deriv S.φ t| ≤ L := by
  obtain ⟨L, hL⟩ := hS.lip
  exact ⟨L + 1, by positivity, fun t => (S.abs_deriv_phi_le hL t).trans (by linarith)⟩

/-- The second moment of φ' under a nonzero scale is positive (φ' vanishes only on a null set). -/
lemma integral_dphi_pos (hS : Hyp S) {s : ℝ} (hs : s ≠ 0) : 0 < ∫ y, deriv S.φ (s * y) ^ 2 ∂gaussianReal 0 1 := by
  obtain ⟨L, hL⟩ := hS.lipDeriv
  have hm := ((PL1.of_lipschitz hL).sq.memLp_scale s 1).integrable one_le_two
  rw [integral_pos_iff_support_of_nonneg (fun y => sq_nonneg _) hm, pos_iff_ne_zero]
  intro h0
  have hnull : gaussianReal 0 1 {y : ℝ | deriv S.φ (s * y) = 0} = 0 := by
    refine gaussianReal_absolutelyContinuous 0 one_ne_zero ?_
    have := Real.volume_preimage_mul_left hs {t : ℝ | deriv S.φ t = 0}
    rw [hS.derivNull, mul_zero] at this
    exact this
  obtain ⟨y, h1, h3⟩ := ((measure_eq_zero_iff_ae_notMem.1 hnull).and (measure_eq_zero_iff_ae_notMem.1 h0)).exists
  exact h3 (by simpa using h1)

end Dphi

/-! ### The forward quantities of a split draw -/

section Forward

variable (S : Setup k d) (m : Fin (k - 1)) (p : Coord k → ℝ)

lemma hidD_split (z : Par k d n → ℝ) : hidD S m p (hidSplit m z).1 = fun j => deriv S.φ (S.hInit p z m j) := by
  funext j
  simp only [hidD, hInit_hidSplit S m p z]

lemma topD_split (z : Par k d n → ℝ) :
    topD S p (splitOut k d n z).1 = fun j => deriv S.φ (S.hInit p z (k - 1) j) := by
  have e : outAsm (splitOut k d n z).1 (splitOut k d n z).2 = z := (splitOut k d n).symm_apply_apply z
  funext j
  simp only [topD]
  conv_rhs => rw [← e]
  rw [hInit_outAsm S p (splitOut k d n z).1 (splitOut k d n z).2 0 (k - 1)]

end Forward

/-! ### Transport of the forward limits to the conditioned spaces -/

section Past

variable (m : Fin (k - 1))

/-- The past (the draw outside weight m, and `G`) and its law. -/
abbrev Past (k d n : ℕ) (m : Fin (k - 1)) := (HidRest k d n m → ℝ) × (Fin n → ℝ)

/-- The law of the past. -/
abbrev pastLaw (k d n : ℕ) (m : Fin (k - 1)) : Measure (Past k d n m) :=
  (stdG (HidRest k d n m)).prod (stdG (Fin n))

/-- A limit of a function of the draw outside weight m, under the past's law. -/
lemma cvP_past {X : ∀ n, (HidRest k d n m → ℝ) → ℝ} (hX : ∀ n, Measurable (X n)) {c : ℝ}
    (h : CvP (law k d) (fun n z => X n (hidSplit m z).1) c) :
    CvP (fun n => pastLaw k d n m) (fun n q => X n q.1) c :=
  (cvP_of_mp (μ := fun n => stdG (HidRest k d n m)) (μ' := fun n => law k d n)
    (f := fun n z => (hidSplit m z).1) (fun n => measurePreserving_fst.comp (mp_hidSplit m n)) hX h).transport
    (fun _ => measurable_fst) fun n => by rw [Measure.map_fst_prod, measure_univ, one_smul]

/-- Tightness of a function of the draw outside weight m, under the law of `(r, G, ζ)`. -/
lemma tight_nu {X : ∀ n, (HidRest k d n m → ℝ) → ℝ} (hX : ∀ n, Measurable (X n))
    (h : Tight (law k d) (fun n z => X n (hidSplit m z).1)) :
    Tight (fun n => (pastLaw k d n m).prod (stdG (Fin n))) (fun _ (q : Past k d _ m × (Fin _ → ℝ)) => X _ q.1.1) :=
  tight_transport (μ := fun n => stdG (HidRest k d n m)) (f := fun _ (q : Past k d _ m × (Fin _ → ℝ)) => q.1.1)
    (fun _ => measurable_fst.comp measurable_fst)
    (fun _ => (measurePreserving_fst.comp measurePreserving_fst).map_eq)
    (tight_of_mp (f := fun _ z => (hidSplit m z).1) (fun n => measurePreserving_fst.comp (mp_hidSplit m n)) hX h)

end Past

/-! ### The fresh Gaussians -/

section Gauss

variable (m : Fin (k - 1))

/-- `rms G → 1`. -/
lemma cvP_rms_G : CvP (fun n => (pastLaw k d n m).prod (stdG (Fin n)))
    (fun n (q : Past k d n m × (Fin n → ℝ)) => rms q.1.2) 1 :=
  cvP_rms_gauss.transport (f := fun _ (q : Past k d _ m × (Fin _ → ℝ)) => q.1.2)
    (fun _ => measurable_snd.comp measurable_fst) fun n =>
    ((measurePreserving_snd (μ := stdG (HidRest k d n m)) (ν := stdG (Fin n))).comp
      (measurePreserving_fst (μ := pastLaw k d n m) (ν := stdG (Fin n)))).map_eq

end Gauss

/-! ### Delocalisation of `bp_m` -/

section Deloc

variable {S : Setup k d} (m : Fin (k - 1)) {p : Coord k → ℝ}

/-- `bp_m` of a draw, through its split. -/
lemma bp_hid_split (hn : 0 < n) (z : Par k d n → ℝ) (j : Fin n) :
    S.bp (S.init p z) m j = S.c (hidL m, .sigma) * (n : ℝ) ^ p (hidL m, .sigma) *
      (hidD S m p (hidSplit m z).1 j * (stepMap S m p (hidSplit m z).1 (hidSplit m z).2).2 j) := by
  conv_lhs => rw [← hidAsm_hidSplit m z]
  exact bp_hid m p hn _ _ j

/-- `bp_{m+1}` of a draw, through its split. -/
lemma bp_above_split (hn : 0 < n) (z : Par k d n → ℝ) :
    S.bp (S.init p z) (m + 1) = hidY S m p (hidSplit m z).1 (stepMap S m p (hidSplit m z).1 (hidSplit m z).2).1.2 := by
  conv_lhs => rw [← hidAsm_hidSplit m z]
  exact bp_above m p hn _ _

lemma kurt_bp_hid_split (hS : Hyp S) (hn : 0 < n) (z : Par k d n → ℝ) :
    kurt (S.bp (S.init p z) m) = kurt fun j => hidD S m p (hidSplit m z).1 j *
      (stepMap S m p (hidSplit m z).1 (hidSplit m z).2).2 j := by
  rw [show S.bp (S.init p z) m = fun j => S.c (hidL m, .sigma) * (n : ℝ) ^ p (hidL m, .sigma) *
    (hidD S m p (hidSplit m z).1 j * (stepMap S m p (hidSplit m z).1 (hidSplit m z).2).2 j) from
    funext (bp_hid_split m hn z), kurt_const_mul (coef_pos S p hS hn _ .sigma).ne']

lemma cvP_Dsq (hS : Hyp S) (hp : ∀ l : Fin (k + 1), l.val ≤ m.val → p (l, .sigma) = xstar k (l, .sigma)) :
    CvP (fun n => pastLaw k d n m) (fun n q => (∑ j, hidD S m p q.1 j ^ 2) / n)
      (∫ y, deriv S.φ (S.scale m * y) ^ 2 ∂gaussianReal 0 1) := by
  obtain ⟨L, hL⟩ := hS.lipDeriv
  have h := cvP_hInit S hS (m := m) (by omega) (F := fun t => deriv S.φ t ^ 2) (PL1.of_lipschitz hL).sq
  refine cvP_past m (X := fun n r => (∑ j, hidD S m p r j ^ 2) / n) (fun n => ?_) (CvP.congr (fun n z => ?_) h)
  · exact (Finset.measurable_sum _ fun j _ => (measurable_hidD m p hS j).pow_const 2).div_const _
  · simp only [hidD_split, S.hInit_congr _ hp z]

lemma tight_kappa (hS : Hyp S) (hp : ∀ l : Fin (k + 1), l.val ≤ m.val → p (l, .sigma) = xstar k (l, .sigma)) :
    Tight (fun n => (pastLaw k d n m).prod (stdG (Fin n)))
      (fun n (q : Past k d n m × (Fin n → ℝ)) => kurt (hidIn m S p q.1.1) + 1) := by
  have hdi := (deepInit_all k d S hS ⟨m, by omega⟩).2
  refine tight_nu m (X := fun _ r => kurt (hidIn m S p r) + 1)
    (fun _ => (measurable_kurt fun i => measurable_hidIn_apply m p hS.smooth.continuous i).add_const 1)
    ((hdi.add (Programs.tight_const 1)).mono (Eventually.of_forall fun n z => le_of_eq ?_))
  simp only [hidIn_split, S.hInit_congr _ hp z]

/-- `bp_m` for `m < k - 1`: tight normalised fourth moment. -/
theorem tight_kurt_hid (hS : Hyp S) (hp : ∀ l : Fin (k + 1), l.val ≤ m.val → p (l, .sigma) = xstar k (l, .sigma)) :
    Tight (law k d) (fun _ z => kurt (S.bp (S.init p z) m)) := by
  obtain ⟨L, hL, hDb⟩ := exists_dphi_bound S hS
  set P := ∫ y, deriv S.φ (S.scale m * y) ^ 2 ∂gaussianReal 0 1 with hPdef
  have hP : 0 < P := integral_dphi_pos S hS (S.scale_pos hS hS.input m).ne'
  have hφ := hS.smooth.continuous
  have hDm : ∀ n, Measurable fun q : Past k d n m => hidD S m p q.1 := fun n =>
    measurable_pi_iff.2 fun j => (measurable_hidD m p hS j).comp measurable_fst
  have hUm : ∀ n, Measurable fun q : Past k d n m => hidU S m p q.1 := fun n =>
    measurable_pi_iff.2 fun j => (measurable_hidU m p hφ j).comp measurable_fst
  have hlam := tendsto_lam_bad (μ := fun n => pastLaw k d n m) hL hP (fun n q => hidD S m p q.1)
    (fun n q => hidU S m p q.1) hDm hUm (fun n q j => hDb _) (cvP_Dsq m hS hp)
  set C := 8 * L ^ 4 / (P / 2) ^ 2 with hC
  have hBound : Tight (fun n => (pastLaw k d n m).prod (stdG (Fin n)))
      (fun n (q : Past k d n m × (Fin n → ℝ)) =>
        C * ((∑ j, q.2 j ^ 4) / n + (rms q.1.2 + rms q.2) ^ 4 * (kurt (hidIn m S p q.1.1) + 1))) := by
    refine ((tight_zeta4 fun n => pastLaw k d n m).add ?_).const_mul (by positivity)
    refine Tight.mul ?_ (tight_kappa m hS hp) fun n q => ?_
    · exact ((tight_of_cvP (cvP_rms_G m)).add (tight_of_cvP (cvP_rms_zeta fun n => pastLaw k d n m))).pow
        (fun n q => add_nonneg (rms_nonneg _) (rms_nonneg _)) 4
    · have := kurt_nonneg (hidIn m S p q.1.1)
      linarith
  have hbad : Tendsto (fun n => ((pastLaw k d n m).prod (stdG (Fin n)))
      {q | C * ((∑ j, q.2 j ^ 4) / n + (rms q.1.2 + rms q.2) ^ 4 * (kurt (hidIn m S p q.1.1) + 1))
        < kurt fun j => hidD S m p q.1.1 j * lawVec (hidU S m p q.1.1) q.1.2 (hidY S m p q.1.1 q.1.2) q.2 j})
      atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlam
      (Eventually.of_forall fun _ => zero_le) ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    refine measure_mono fun q hq => ?_
    by_contra hc
    have hΛ := not_lt.1 (show ¬ _ < P / 2 from hc)
    have := kurt_lawVec_le hn (D := hidD S m p q.1.1) (fun j => hDb _) (sum_sq_unitDir hn _) q.1.2
      (hidY S m p q.1.1 q.1.2) q.2 (Λ := P / 2) (κ := kurt (hidIn m S p q.1.1) + 1) (by positivity) hΛ
      (sum_pow4_unitDir hn _)
    exact absurd hq (not_lt.2 (this.trans_eq (by
      rw [hC]
      ring)))
  intro δ hδ
  obtain ⟨B, hB⟩ := tight_of_bad hBound hbad δ hδ
  refine ⟨B, ?_⟩
  filter_upwards [hB, eventually_gt_atTop 0] with n h1 hn
  refine le_trans ?_ h1
  have hT : MeasurableSet {x : Past k d n m × (Fin n → ℝ) | B < kurt fun j => hidD S m p x.1.1 j * x.2 j} :=
    measurableSet_lt measurable_const (measurable_kurt fun j =>
      (((measurable_hidD m p hS j).comp (measurable_fst.comp measurable_fst))).mul
        ((measurable_pi_apply j).comp measurable_snd))
  refine le_trans (measure_mono fun z hz => ?_) (law_step m p hS hn hT)
  show B < kurt fun j => hidD S m p (hidSplit m z).1 j * (stepMap S m p (hidSplit m z).1 (hidSplit m z).2).2 j
  rw [← kurt_bp_hid_split m hS hn z]
  exact hz

/-- The readout's `D` is measurable in the draw outside it. -/
lemma measurable_topD (hS : Hyp S) (j : Fin n) : Measurable fun r : Rest k d n → ℝ => topD S p r j :=
  (hS.smooth.continuous_deriv le_rfl).measurable.comp ((measurable_hInit S hS.smooth.continuous p (k - 1) j).comp
    ((splitOut k d n).symm.measurable.comp (measurable_id.prodMk measurable_const)))

/-- `bp_{k-1}` of a draw, through its split. -/
lemma kurt_bp_top_split (hS : Hyp S) (hn : 0 < n) (z : Par k d n → ℝ) :
    kurt (S.bp (S.init p z) (k - 1)) = kurt fun j => topD S p (splitOut k d n z).1 j * (splitOut k d n z).2 j := by
  have e : outAsm (splitOut k d n z).1 (splitOut k d n z).2 = z := (splitOut k d n).symm_apply_apply z
  rw [show S.bp (S.init p z) (k - 1) = fun j => S.c (Fin.last k, .sigma) * (n : ℝ) ^ p (Fin.last k, .sigma) *
    (topD S p (splitOut k d n z).1 j * (splitOut k d n z).2 j) from funext fun j => by
      conv_lhs => rw [← e]
      exact bp_top S p _ _ j, kurt_const_mul (coef_pos S p hS hn _ .sigma).ne']

/-- `bp_{k-1}`: tight normalised fourth moment. -/
theorem tight_kurt_top (hS : Hyp S) (hp : ∀ l : Fin (k + 1), l.val ≤ k - 1 → p (l, .sigma) = xstar k (l, .sigma)) :
    Tight (law k d) (fun _ z => kurt (S.bp (S.init p z) (k - 1))) := by
  obtain ⟨L, hL, hDb⟩ := exists_dphi_bound S hS
  have hk : k - 1 < k := by
    have := hS.depth
    omega
  set P := ∫ y, deriv S.φ (S.scale (k - 1) * y) ^ 2 ∂gaussianReal 0 1 with hPdef
  have hP : 0 < P := integral_dphi_pos S hS (S.scale_pos hS hS.input (k - 1)).ne'
  have hDm : ∀ n, Measurable fun r : Rest k d n → ℝ => topD S p r := fun n =>
    measurable_pi_iff.2 fun j => measurable_topD hS j
  have hF : CvP (fun n => Measure.pi fun _ : Rest k d n => gaussianReal 0 1)
      (fun n r => (∑ j, topD S p r j ^ 2) / n) P := by
    obtain ⟨L', hL'⟩ := hS.lipDeriv
    have h := cvP_hInit S hS hk (F := fun t => deriv S.φ t ^ 2) (PL1.of_lipschitz hL').sq
    exact cvP_of_mp (f := fun _ z => (splitOut k d _ z).1)
      (fun n => measurePreserving_fst.comp (mp_splitOut n))
      (fun n => (Finset.measurable_sum _ fun j _ => (measurable_topD hS j).pow_const 2).div_const _)
      (CvP.congr (fun n z => by simp only [topD_split, S.hInit_congr _ hp z]) h)
  have hchi := cvP_chi2 (fun n => Measure.pi fun _ : Rest k d n => gaussianReal 0 1) (fun n r => topD S p r) hDm
    (fun n r j => hDb _) hF
  have hlam : Tendsto (fun n => ((Measure.pi fun _ : Rest k d n => gaussianReal 0 1).prod (stdG (Fin n)))
      {q | (∑ j, topD S p q.1 j ^ 2 * q.2 j ^ 2) / n < P / 2}) atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hchi (P / 2) (by positivity))
      (Eventually.of_forall fun _ => zero_le) (Eventually.of_forall fun n => measure_mono fun q hq => ?_)
    simp only [Set.mem_ofPred_eq] at hq ⊢
    rw [abs_sub_comm]
    exact (by linarith : P / 2 ≤ P - (∑ j, topD S p q.1 j ^ 2 * q.2 j ^ 2) / n).trans (le_abs_self _)
  have hBound := (tight_zeta4 fun n => Measure.pi fun _ : Rest k d n => gaussianReal 0 1).const_mul
    (show 0 ≤ L ^ 4 / (P / 2) ^ 2 by positivity)
  have hbad : Tendsto (fun n => ((Measure.pi fun _ : Rest k d n => gaussianReal 0 1).prod (stdG (Fin n)))
      {q | L ^ 4 / (P / 2) ^ 2 * ((∑ j, q.2 j ^ 4) / n) < kurt fun j => topD S p q.1 j * q.2 j})
      atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlam
      (Eventually.of_forall fun _ => zero_le) ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    refine measure_mono fun q hq => ?_
    by_contra hc
    have := kurt_mul_le hn (D := topD S p q.1) (fun j => hDb _) (Λ := P / 2) (by positivity)
      (not_lt.1 (show ¬ _ < P / 2 from hc))
    exact absurd hq (not_lt.2 (this.trans_eq (by ring)))
  intro δ hδ
  obtain ⟨B, hB⟩ := tight_of_bad hBound hbad δ hδ
  refine ⟨B, ?_⟩
  filter_upwards [hB, eventually_gt_atTop 0] with n h1 hn
  refine le_trans ?_ h1
  calc law k d n {z | B < kurt (S.bp (S.init p z) (k - 1))}
      ≤ law k d n (splitOut k d n ⁻¹' {q | B < kurt fun j => topD S p q.1 j * q.2 j}) :=
        measure_mono fun z hz => by
          show B < kurt fun j => topD S p (splitOut k d n z).1 j * (splitOut k d n z).2 j
          rw [← kurt_bp_top_split hS hn z]
          exact hz
    _ ≤ (Measure.map (splitOut k d n) (law k d n)) {q | B < kurt fun j => topD S p q.1 j * q.2 j} :=
        Measure.le_map_apply (splitOut k d n).measurable.aemeasurable _
    _ = _ := by rw [(mp_splitOut n).map_eq]

end Deloc

/-! ### The size of `bp_m` -/

section Init

variable {S : Setup k d}

/-- `n · rms` of `c n^{-1} w`. -/
private lemma n_mul_rms_top (hn : 0 < n) {c : ℝ} (hc : 0 < c) (w : Fin n → ℝ) :
    (n : ℝ) * rms (fun j => c * (n : ℝ) ^ (-1 : ℝ) * w j) = c * rms w := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [rms_smul, Real.rpow_neg_one, abs_of_pos (by positivity)]
  field_simp

/-- `n · rms` of `c n^{-1/2} w`. -/
private lemma n_mul_rms_hid (hn : 0 < n) {c : ℝ} (hc : 0 < c) (w : Fin n → ℝ) :
    (n : ℝ) * rms (fun j => c * (n : ℝ) ^ (-(1 / 2) : ℝ) * w j) = c * Real.sqrt n * rms w := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  rw [rms_smul, Real.rpow_neg hn'.le, ← Real.sqrt_eq_rpow, abs_of_pos (by positivity)]
  calc (n : ℝ) * (c * (Real.sqrt n)⁻¹ * rms w) = (Real.sqrt n * Real.sqrt n) * (c * (Real.sqrt n)⁻¹ * rms w) := by
        rw [Real.mul_self_sqrt hn'.le]
    _ = c * Real.sqrt n * rms w := by field_simp

/-- The readout's `bp_{k-1}` is ≳ 1/n. -/
theorem aboveP_top (hS : Hyp S) :
    AboveP (law k d) (fun n z => n * rms (S.bp (S.init (xstar k) z) (k - 1))) fun _ _ => 1 := by
  obtain ⟨L, hL, hDb⟩ := exists_dphi_bound S hS
  have hk : k - 1 < k := by
    have := hS.depth
    omega
  set p := xstar k with hpdef
  set P := ∫ y, deriv S.φ (S.scale (k - 1) * y) ^ 2 ∂gaussianReal 0 1 with hPdef
  have hP : 0 < P := integral_dphi_pos S hS (S.scale_pos hS hS.input (k - 1)).ne'
  have hc := hS.consts (Fin.last k, .sigma)
  have hDm : ∀ n, Measurable fun r : Rest k d n → ℝ => topD S p r := fun n =>
    measurable_pi_iff.2 fun j => measurable_topD hS j
  have hF : CvP (fun n => Measure.pi fun _ : Rest k d n => gaussianReal 0 1)
      (fun n r => (∑ j, topD S p r j ^ 2) / n) P := by
    obtain ⟨L', hL'⟩ := hS.lipDeriv
    have h := cvP_hInit S hS hk (F := fun t => deriv S.φ t ^ 2) (PL1.of_lipschitz hL').sq
    exact cvP_of_mp (f := fun _ z => (splitOut k d _ z).1)
      (fun n => measurePreserving_fst.comp (mp_splitOut n))
      (fun n => (Finset.measurable_sum _ fun j _ => (measurable_topD hS j).pow_const 2).div_const _)
      (CvP.congr (fun n z => by simp only [topD_split, hpdef]) h)
  have hchi := cvP_chi2 (fun n => Measure.pi fun _ : Rest k d n => gaussianReal 0 1) (fun n r => topD S p r) hDm
    (fun n r j => hDb _) hF
  have hlam : Tendsto (fun n => ((Measure.pi fun _ : Rest k d n => gaussianReal 0 1).prod (stdG (Fin n)))
      {q | (∑ j, topD S p q.1 j ^ 2 * q.2 j ^ 2) / n < P / 2}) atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hchi (P / 2) (by positivity))
      (Eventually.of_forall fun _ => zero_le) (Eventually.of_forall fun n => measure_mono fun q hq => ?_)
    simp only [Set.mem_ofPred_eq] at hq ⊢
    rw [abs_sub_comm]
    exact (by linarith : P / 2 ≤ P - (∑ j, topD S p q.1 j ^ 2 * q.2 j ^ 2) / n).trans (le_abs_self _)
  intro δ hδ
  refine ⟨S.c (Fin.last k, .sigma) * Real.sqrt (P / 2), mul_pos hc (Real.sqrt_pos.2 (by positivity)), ?_⟩
  filter_upwards [ENNReal.tendsto_nhds_zero.1 hlam δ hδ, eventually_gt_atTop 0] with n h1 hn
  refine le_trans ?_ h1
  calc law k d n {z | (n : ℝ) * rms (S.bp (S.init p z) (k - 1)) < S.c (Fin.last k, .sigma) * Real.sqrt (P / 2) * 1}
      ≤ law k d n (splitOut k d n ⁻¹' {q | (∑ j, topD S p q.1 j ^ 2 * q.2 j ^ 2) / n < P / 2}) := by
        refine measure_mono fun z hz => ?_
        have e : outAsm (splitOut k d n z).1 (splitOut k d n z).2 = z := (splitOut k d n).symm_apply_apply z
        have hb : S.bp (S.init p z) (k - 1) = fun j => S.c (Fin.last k, .sigma) * (n : ℝ) ^ (-1 : ℝ) *
            (topD S p (splitOut k d n z).1 j * (splitOut k d n z).2 j) := funext fun j => by
          conv_lhs => rw [← e]
          rw [bp_top S p, hpdef, xstar_last_sigma hS.depth]
        simp only [Set.mem_ofPred_eq, hb, n_mul_rms_top hn hc, mul_one] at hz
        by_contra hge
        have hA : P / 2 ≤ (∑ j, topD S p (splitOut k d n z).1 j ^ 2 * (splitOut k d n z).2 j ^ 2) / n :=
          not_lt.1 hge
        have h2 : Real.sqrt (P / 2) ≤ rms fun j => topD S p (splitOut k d n z).1 j * (splitOut k d n z).2 j := by
          rw [rms]
          exact Real.sqrt_le_sqrt (by simpa only [mul_pow] using hA)
        exact absurd hz (not_lt.2 (mul_le_mul_of_nonneg_left h2 hc.le))
    _ ≤ (Measure.map (splitOut k d n) (law k d n)) {q | (∑ j, topD S p q.1 j ^ 2 * q.2 j ^ 2) / n < P / 2} :=
        Measure.le_map_apply (splitOut k d n).measurable.aemeasurable _
    _ = _ := by rw [(mp_splitOut n).map_eq]


/-- Step down through hidden weight m: `n · rms(bp_m) ≳ n · rms(bp_{m+1})`. -/
theorem aboveP_hid (hS : Hyp S) (m : Fin (k - 1))
    (hup : AboveP (law k d) (fun n z => n * rms (S.bp (S.init (xstar k) z) (m + 1))) fun _ _ => 1) :
    AboveP (law k d) (fun n z => n * rms (S.bp (S.init (xstar k) z) m)) fun _ _ => 1 := by
  obtain ⟨L, hL, hDb⟩ := exists_dphi_bound S hS
  have hφ := hS.smooth.continuous
  have hp : ∀ l : Fin (k + 1), l.val ≤ m.val → xstar k (l, .sigma) = xstar k (l, .sigma) := fun _ _ => rfl
  set p := xstar k with hpdef
  set P := ∫ y, deriv S.φ (S.scale m * y) ^ 2 ∂gaussianReal 0 1 with hPdef
  have hP : 0 < P := integral_dphi_pos S hS (S.scale_pos hS hS.input m).ne'
  have hc := hS.consts (hidL m, .sigma)
  have hDm : ∀ n, Measurable fun q : Past k d n m => hidD S m p q.1 := fun n =>
    measurable_pi_iff.2 fun j => (measurable_hidD m p hS j).comp measurable_fst
  have hUm : ∀ n, Measurable fun q : Past k d n m => hidU S m p q.1 := fun n =>
    measurable_pi_iff.2 fun j => (measurable_hidU m p hφ j).comp measurable_fst
  have hlam := tendsto_lam_bad (μ := fun n => pastLaw k d n m) hL hP (fun n q => hidD S m p q.1)
    (fun n q => hidU S m p q.1) hDm hUm (fun n q j => hDb _) (cvP_Dsq m hS hp)
  set κ := S.c (hidL m, .sigma) * Real.sqrt (P / 2) with hκ
  have hκ0 : 0 < κ := mul_pos hc (Real.sqrt_pos.2 (by positivity))
  refine aboveP_of_bad (aboveP_mul (aboveP_const hκ0) hup fun _ _ => hκ0.le) ?_
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlam
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hrmsY : Measurable fun x : Past k d n m × (Fin n → ℝ) => rms (hidY S m p x.1.1 x.1.2) :=
    measurable_rms fun i => (measurable_hidY m p hS i).comp measurable_fst
  have hrmsV : Measurable fun x : Past k d n m × (Fin n → ℝ) =>
      rms fun j => S.c (hidL m, .sigma) * (n : ℝ) ^ (-(1 / 2) : ℝ) * (hidD S m p x.1.1 j * x.2 j) :=
    measurable_rms fun j => measurable_const.mul
      ((((measurable_hidD m p hS j).comp (measurable_fst.comp measurable_fst))).mul
        ((measurable_pi_apply j).comp measurable_snd))
  have hT : MeasurableSet {x : Past k d n m × (Fin n → ℝ) |
      (n : ℝ) * rms (fun j => S.c (hidL m, .sigma) * (n : ℝ) ^ (-(1 / 2) : ℝ) * (hidD S m p x.1.1 j * x.2 j))
        < κ * ((n : ℝ) * rms (hidY S m p x.1.1 x.1.2))} :=
    measurableSet_lt (measurable_const.mul hrmsV) (measurable_const.mul (measurable_const.mul hrmsY))
  refine le_trans (measure_mono fun z hz => ?_) ((law_step m p hS hn hT).trans (measure_mono fun q hq => ?_))
  · simp only [Set.mem_ofPred_eq] at hz ⊢
    have e1 : S.bp (S.init p z) m = fun j => S.c (hidL m, .sigma) * (n : ℝ) ^ (-(1 / 2) : ℝ) *
        (hidD S m p (hidSplit m z).1 j * (stepMap S m p (hidSplit m z).1 (hidSplit m z).2).2 j) :=
      funext fun j => by rw [bp_hid_split m hn z j, hpdef, xstar_hid_sigma, show (-1 / 2 : ℝ) = -(1 / 2) by ring]
    rw [e1, bp_above_split m hn z] at hz
    exact hz
  · by_contra hc'
    have hΛ := not_lt.1 (show ¬ _ < P / 2 from hc')
    have hrms := rms_lawVec_ge hn (D := hidD S m p q.1.1) (u := hidU S m p q.1.1) (fun j => hDb _) q.1.2
      (hidY S m p q.1.1 q.1.2) q.2 (Λ := P / 2) hΛ
    simp only [Set.mem_ofPred_eq] at hq
    rw [n_mul_rms_hid hn hc] at hq
    have key : κ * ((n : ℝ) * rms (hidY S m p q.1.1 q.1.2)) =
        S.c (hidL m, .sigma) * Real.sqrt n * (rms (hidY S m p q.1.1 q.1.2) * Real.sqrt n * Real.sqrt (P / 2)) := by
      rw [hκ]
      calc _ = S.c (hidL m, .sigma) * Real.sqrt (P / 2) * (Real.sqrt n ^ 2 * rms (hidY S m p q.1.1 q.1.2)) := by
            rw [Real.sq_sqrt hn'.le]
        _ = _ := by ring
    have := mul_le_mul_of_nonneg_left hrms (mul_nonneg hc.le (Real.sqrt_nonneg (n : ℝ)))
    linarith

/-- Every layer: `n · rms(bp_m) ≳ 1`, by induction down from the readout. -/
theorem aboveP_bp (hS : Hyp S) : ∀ (r : ℕ) (m : Fin k), m.val + r = k - 1 →
    AboveP (law k d) (fun n z => n * rms (S.bp (S.init (xstar k) z) m)) fun _ _ => 1 := by
  intro r
  induction r with
  | zero =>
    intro m hm
    have : (m : ℕ) = k - 1 := by omega
    rw [this]
    exact aboveP_top hS
  | succ r ih =>
    intro m hm
    have h : m.val < k - 1 := by omega
    exact aboveP_hid hS ⟨m.val, h⟩ (ih ⟨m.val + 1, by omega⟩ (by
      simp only
      omega))

end Init

/-- Backprop at init at x*, every depth. -/
theorem backpropInit_all (k : ℕ) : BackpropInit k := by
  intro d S hS m
  exact aboveP_bp hS (k - 1 - m) m (by omega)

/-- Delocalised backprop at init, every depth. -/
theorem backpropDeloc_all (k : ℕ) : BackpropDeloc k := by
  intro d S hS m p hp
  by_cases h : m.val < k - 1
  · exact tight_kurt_hid (m := ⟨m.val, h⟩) hS hp
  · have hm : (m : ℕ) = k - 1 := by omega
    rw [hm]
    exact tight_kurt_top hS fun l hl => hp l (by omega)

end TensorEngine.Soundness
