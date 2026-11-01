/- Stage 1 at every depth, unconditionally: the row model's limits transfer to the draw through the trace's law
   (`law_drawTr`) off the NonDeg bad set, giving `Coherence k`, `OutChange k` and `ChangeLower k`. -/
import TensorEngine.Soundness.K1Step
import TensorEngine.Soundness.LlnKTarget
import TensorEngine.Soundness.ModelK
import TensorEngine.Soundness.NonDegK
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.RunExact
import TensorEngine.Soundness.Stage1One

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP)

section Targets

variable {k d : ℕ}

/-- No layer gradient vanishes (`nonDeg_all k`, probability 0 at every n ≥ 1). -/
lemma tendsto_badZK (S : Setup k d) (hS : Hyp S) : Tendsto (fun n => law k d n (badZK S n)) atTop (𝓝 0) := by
  refine tendsto_of_null ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have : badZK S n = ⋃ l, {z | layerRms (S.grad (S.init (xstar k) z)) l = 0} := by
    ext z
    simp [badZK]
  rw [this]
  exact measure_iUnion_null fun l => (nonDeg_all k d S hS n hn _).1 l

/-- The rows' bad set has the law of the draw's (`law_drawTr`, `drawTr_bad`). -/
lemma tendsto_rows_bad (S : Setup k d) (hS : Hyp S) (hk : 2 ≤ k) :
    Tendsto (fun n => rowsLaw k d n (gaussTr S ⁻¹' trBad S)) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (tendsto_badZK S hS)
    (Eventually.of_forall fun n => zero_le) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hm := congrArg (fun m => m (trBad S)) (law_drawTr S hS hk hn)
  simp only [Measure.map_apply (measurable_drawTr S hS) (measurableSet_trBad S hS),
    Measure.map_apply (measurable_gaussTr S hS) (measurableSet_trBad S hS)] at hm
  rw [← hm]
  exact measure_mono fun z hz => drawTr_bad S hS hn z hz

variable (S : Setup k d)

/-- The rows' `|Φ|` is bounded away from 0 when `Φ` is one of two averages with nonzero limits off the bad set. -/
private lemma aboveP_rows (hS : Hyp S) (hk : 2 ≤ k) {Φ : ∀ n, Tr k n → ℝ}
    {Y : ℝ → ∀ n, RowsK k d n → ℝ} {c : ℝ → ℝ}
    (hY : ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → CvP (rowsLaw k d) (Y σ) (c σ))
    (hc : ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → c σ ≠ 0)
    (hΦ : ∀ n, 0 < n → ∀ Q : RowsK k d n, gaussTr S Q ∉ trBad S →
      Φ n (gaussTr S Q) = Y (Real.sign (gaussTr S Q).2.2) n Q) :
    AboveP (rowsLaw k d) (fun n Q => |Φ n (gaussTr S Q)|) fun _ _ => 1 := by
  refine aboveP_abs_of_two (B := fun n => gaussTr S ⁻¹' trBad S) (tendsto_rows_bad S hS hk) (hY 1 (Or.inl rfl))
    (hY (-1) (Or.inr rfl)) (hc 1 (Or.inl rfl)) (hc (-1) (Or.inr rfl)) ?_
  filter_upwards [eventually_gt_atTop 0] with n hn Q hq
  rw [hΦ n hn Q hq]
  have hne : (gaussTr S Q).2.2 ≠ 0 := fun h => hq (Or.inr h)
  rcases Real.sign_apply_eq_of_ne_zero _ hne with h | h
  · exact Or.inr (by rw [h])
  · exact Or.inl (by rw [h])

/-! ### Polynomially Lipschitz integrands -/

private lemma abs_phi_le (hS : Hyp S) {K : NNReal} (hK : LipschitzWith K S.φ) (x : ℝ) : |S.φ x| ≤ K * |x| := by
  have := hK.dist_le_mul x 0
  simpa [Real.dist_eq, hS.odd.map_zero] using this

private lemma phi_sub_le {K : NNReal} (hK : LipschitzWith K S.φ) (x y : ℝ) : |S.φ x - S.φ y| ≤ K * |x - y| := by
  simpa [Real.dist_eq] using hK.dist_le_mul x y

/-- z (φ h' - φ h) is locally Lipschitz with polynomial weight. -/
private lemma polyLip_coh (hS : Hyp S) : PolyLip3 fun h h' z => z * (S.φ h' - S.φ h) := by
  obtain ⟨K, hK⟩ := hS.lip
  refine ⟨2 * K, by positivity, 1, fun x y z x' y' z' => ?_⟩
  have h1 := abs_phi_le S hS hK x
  have h2 := abs_phi_le S hS hK y
  have h3 := phi_sub_le S hK y y'
  have h4 := phi_sub_le S hK x x'
  have e : z * (S.φ y - S.φ x) - z' * (S.φ y' - S.φ x') =
      (z - z') * (S.φ y - S.φ x) + z' * ((S.φ y - S.φ y') - (S.φ x - S.φ x')) := by ring
  have hK0 : (0 : ℝ) ≤ K := K.2
  have b1 : |(z - z') * (S.φ y - S.φ x)| ≤ |z - z'| * (K * (|x| + |y|)) := by
    rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ((abs_sub _ _).trans ?_) (abs_nonneg _)
    nlinarith
  have b2 : |z' * ((S.φ y - S.φ y') - (S.φ x - S.φ x'))| ≤ |z'| * (K * (|y - y'| + |x - x'|)) := by
    rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ((abs_sub _ _).trans ?_) (abs_nonneg _)
    nlinarith
  have hx := abs_nonneg x
  have hy := abs_nonneg y
  have hz := abs_nonneg z
  have hx' := abs_nonneg x'
  have hy' := abs_nonneg y'
  have hz' := abs_nonneg z'
  have hz1 := abs_nonneg (z - z')
  have hy1 := abs_nonneg (y - y')
  have hx1 := abs_nonneg (x - x')
  show |z * (S.φ y - S.φ x) - z' * (S.φ y' - S.φ x')| ≤ _
  rw [e]
  refine (abs_add_le _ _).trans ?_
  rw [pow_one]
  nlinarith [mul_nonneg hK0 hz1, mul_nonneg hK0 hy1, mul_nonneg hK0 hx1, mul_nonneg hz1 hx, mul_nonneg hz1 hy,
    mul_nonneg hz' hy1, mul_nonneg hz' hx1, mul_nonneg hK0 (mul_nonneg hz1 hx), mul_nonneg hK0 (mul_nonneg hz1 hy),
    mul_nonneg hK0 (mul_nonneg hz' hy1), mul_nonneg hK0 (mul_nonneg hz' hx1)]

/-- (φ h' - φ h)² is locally Lipschitz with polynomial weight. -/
private lemma polyLip_change (hS : Hyp S) : PolyLip3 fun h h' _ => (S.φ h' - S.φ h) ^ 2 := by
  obtain ⟨K, hK⟩ := hS.lip
  refine ⟨2 * K ^ 2, by positivity, 1, fun x y z x' y' z' => ?_⟩
  have hK0 : (0 : ℝ) ≤ K := K.2
  have e : (S.φ y - S.φ x) ^ 2 - (S.φ y' - S.φ x') ^ 2 =
      ((S.φ y - S.φ y') - (S.φ x - S.φ x')) * ((S.φ y - S.φ x) + (S.φ y' - S.φ x')) := by ring
  have hA : |(S.φ y - S.φ y') - (S.φ x - S.φ x')| ≤ K * (|y - y'| + |x - x'|) := by
    refine (abs_sub _ _).trans ?_
    linarith [phi_sub_le S hK y y', phi_sub_le S hK x x']
  have hB : |(S.φ y - S.φ x) + (S.φ y' - S.φ x')| ≤ K * (|x| + |y| + |x'| + |y'|) := by
    refine (abs_add_le _ _).trans ?_
    linarith [abs_sub (S.φ y) (S.φ x), abs_sub (S.φ y') (S.φ x'), abs_phi_le S hS hK x, abs_phi_le S hS hK y,
      abs_phi_le S hS hK x', abs_phi_le S hS hK y']
  have hW : |x| + |y| + |x'| + |y'| ≤ 1 + |x| + |y| + |z| + |x'| + |y'| + |z'| := by
    linarith [abs_nonneg z, abs_nonneg z']
  have hD : |y - y'| + |x - x'| ≤ |x - x'| + |y - y'| + |z - z'| := by
    linarith [abs_nonneg (z - z')]
  have h1 : |(S.φ y - S.φ x) ^ 2 - (S.φ y' - S.φ x') ^ 2| ≤
      (K * (|y - y'| + |x - x'|)) * (K * (|x| + |y| + |x'| + |y'|)) := by
    rw [e, abs_mul]
    exact mul_le_mul hA hB (abs_nonneg _) (by positivity)
  show |(S.φ y - S.φ x) ^ 2 - (S.φ y' - S.φ x') ^ 2| ≤ _
  refine h1.trans ?_
  rw [pow_one]
  have h2 : (|y - y'| + |x - x'|) * (|x| + |y| + |x'| + |y'|) ≤
      (|x - x'| + |y - y'| + |z - z'|) * (1 + |x| + |y| + |z| + |x'| + |y'| + |z'|) :=
    mul_le_mul hD hW (by positivity) (by positivity)
  have hK2 : 0 ≤ (K : ℝ) ^ 2 := by positivity
  have h3 : 0 ≤ (|y - y'| + |x - x'|) * (|x| + |y| + |x'| + |y'|) := by positivity
  nlinarith [mul_le_mul_of_nonneg_left h2 hK2, mul_nonneg hK2 h3]

/-! ### The targets -/

private lemma abs_rms {w : ℕ} (v : Fin w → ℝ) : |rms v| = rms v := abs_of_nonneg (rms_nonneg v)

theorem coherence_k (hk : 2 ≤ k) : Coherence k := by
  intro d S hS
  refine aboveP_of_model (ν := rowsLaw k d) (f := fun n => drawTr S (n := n)) (g := fun n => gaussTr S (n := n))
    (fun n => measurable_drawTr S hS) (fun n => measurable_gaussTr S hS) ?_
    (Φ := fun n => trCoh S ⟨k - 1, by omega⟩ (n := n)) (fun n => measurable_trCoh S hS _)
    (tendsto_badZK S hS) ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with n hn using law_drawTr S hS hk hn
  · filter_upwards [eventually_gt_atTop 0] with n hn z hz using coh_drawTr S hS hn (by omega) z hz
  · refine aboveP_rows S hS hk (Y := fun σ n Q => layAvg S Q σ (k - 1) fun h h' z => z * (S.φ h' - S.φ h))
      (c := cohL S) (fun σ hσ => cvP_layAvg S hS hσ (by omega) (polyLip_coh S hS))
      (fun σ hσ => right_ne_zero_of_mul (sigma_cohL_neg S hS hσ hk).ne) ?_
    intro n hn Q hq
    obtain ⟨h1, -, h3⟩ := gaussTr_model S Q hS hn hk hq ⟨k - 1, by omega⟩
    unfold trCoh layAvg
    rw [h1, h3]
    rfl

theorem outChange_k (hk : 2 ≤ k) : OutChange k := by
  intro d S hS
  refine aboveP_of_model (ν := rowsLaw k d) (f := fun n => drawTr S (n := n)) (g := fun n => gaussTr S (n := n))
    (fun n => measurable_drawTr S hS) (fun n => measurable_gaussTr S hS) ?_
    (Φ := fun n => trOut S ⟨k - 1, by omega⟩ (n := n)) (fun n => measurable_trOut S hS _)
    (tendsto_badZK S hS) ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with n hn using law_drawTr S hS hk hn
  · filter_upwards [eventually_gt_atTop 0] with n hn z hz using out_drawTr S hS hn (by omega) z hz
  · refine aboveP_rows S hS hk
      (Y := fun σ n Q => S.c (Fin.last k, .sigma) * layAvg S Q σ (k - 1) (fun h h' z => z * (S.φ h' - S.φ h)) -
        S.c (Fin.last k, .mu) * σ * ((∑ j, S.dnK (S.φ (kH S Q (k - 1) j) / kSu S Q (k - 1)) *
          S.φ (kH' S Q σ (k - 1) j)) / n))
      (c := fun σ => S.c (Fin.last k, .sigma) * cohL S σ - S.c (Fin.last k, .mu) * σ * outTL S σ)
      (fun σ hσ => cvP_kOut S hS hσ) (fun σ hσ => outL_ne S hS hσ hk) ?_
    intro n hn Q hq
    obtain ⟨h1, -, h3⟩ := gaussTr_model S Q hS hn hk hq ⟨k - 1, by omega⟩
    unfold trOut trCoh layAvg
    rw [h1, h3]
    rfl

theorem changeLower_k : ChangeLower k := by
  intro d S hS m hm
  have hk : 2 ≤ k := by omega
  have h : AboveP (law k d) (fun _ z => |rms fun i => S.φ (S.hStep (xstar k) z m i) -
      S.φ (S.hInit (xstar k) z m i)|) fun _ _ => 1 := by
    refine aboveP_of_model (ν := rowsLaw k d) (f := fun n => drawTr S (n := n)) (g := fun n => gaussTr S (n := n))
      (fun n => measurable_drawTr S hS) (fun n => measurable_gaussTr S hS) ?_ (Φ := fun n => trChange S m (n := n))
      (fun n => measurable_trChange S hS m) (tendsto_badZK S hS) ?_ ?_
    · filter_upwards [eventually_gt_atTop 0] with n hn using law_drawTr S hS hk hn
    · filter_upwards [eventually_gt_atTop 0] with n hn z hz
      rw [change_drawTr S hS hn z hz m]
    · refine aboveP_rows S hS hk
        (Y := fun σ n Q => Real.sqrt (layAvg S Q σ m fun h h' _ => (S.φ h' - S.φ h) ^ 2))
        (c := fun σ => Real.sqrt (changeL S σ m))
        (fun σ hσ => (cvP_layAvg S hS hσ (by omega) (polyLip_change S hS)).sqrt)
        (fun σ hσ => (Real.sqrt_pos.2 (changeL_pos S hS hσ hm.1 (by omega))).ne') ?_
      intro n hn Q hq
      obtain ⟨h1, -, h3⟩ := gaussTr_model S Q hS hn hk hq m
      unfold trChange layAvg rms
      rw [h1, h3]
  intro δ hδ
  obtain ⟨b, hb, hev⟩ := h δ hδ
  exact ⟨b, hb, by simpa only [abs_rms] using hev⟩

theorem stage1At_k (hk : 2 ≤ k) : Stage1At k := stage1At_of_step k (coherence_k hk) changeLower_k (outChange_k hk)

end Targets

/-- Stage 1 at every depth (k = 0: `Hyp` needs 1 ≤ k; k = 1: `stage1One`). -/
theorem stage1_all : Stage1 := by
  intro k
  rcases k with _ | _ | k
  · intro d S hS
    have := hS.depth
    omega
  · exact stage1One
  · exact stage1At_k (by omega)

end TensorEngine.Soundness
