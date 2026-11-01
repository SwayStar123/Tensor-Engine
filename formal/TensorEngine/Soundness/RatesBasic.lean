/- The in-probability algebra of `BigOP` / `AboveP` / `ThetaP` (`Soundness/Defs.lean`): tightness and lower bounds
   from convergence in probability, products, ratios, domination off a vanishing set, and the growth rejection
   (`not_tight_of_growth`). -/
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Soundness.Defs
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP)

section RatesBasic

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- A vanishing probability is eventually below any positive level. -/
lemma eventually_le_of_tendsto {f : ℕ → ENNReal} (h : Tendsto f atTop (𝓝 0)) {δ : ENNReal}
    (hδ : 0 < δ) : ∀ᶠ n in atTop, f n ≤ δ :=
  ((tendsto_order.1 h).2 δ hδ).mono fun _ => le_of_lt

lemma measure_le_of_union {α : Type*} {_ : MeasurableSpace α} {ν : Measure α} {s t u : Set α} {δ : ENNReal}
    (h1 : ν s ≤ δ / 2) (h2 : ν t ≤ δ / 2) (h : u ⊆ s ∪ t) : ν u ≤ δ :=
  (measure_mono h).trans ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))

lemma bigOP_zero_iff {Y : ∀ n, Ω n → ℝ} : BigOP μ Y 0 ↔ Tight μ Y := by
  simp [BigOP]

lemma tight_of_bad {X Y : ∀ n, Ω n → ℝ} (hX : Tight μ X)
    (h : Tendsto (fun n => μ n {ω | X n ω < Y n ω}) atTop (𝓝 0)) : Tight μ Y := by
  intro δ hδ
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨B, hB⟩ := hX (δ / 2) hδ2
  refine ⟨B, ?_⟩
  filter_upwards [hB, eventually_le_of_tendsto h hδ2] with n h1 h2
  refine measure_le_of_union h1 h2 fun ω hω => ?_
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc hω
  linarith [hc.1, hc.2]

lemma aboveP_of_bad {X Y W : ∀ n, Ω n → ℝ} (hX : AboveP μ X W)
    (h : Tendsto (fun n => μ n {ω | Y n ω < X n ω}) atTop (𝓝 0)) : AboveP μ Y W := by
  intro δ hδ
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨b, hb, hB⟩ := hX (δ / 2) hδ2
  refine ⟨b, hb, ?_⟩
  filter_upwards [hB, eventually_le_of_tendsto h hδ2] with n h1 h2
  refine measure_le_of_union h1 h2 fun ω hω => ?_
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc hω
  linarith [hc.1, hc.2]

lemma aboveP_of_cvP {X : ∀ n, Ω n → ℝ} {c : ℝ} (hc : 0 < c) (h : CvP μ X c) :
    AboveP μ X fun _ _ => 1 := by
  intro δ hδ
  refine ⟨c / 2, by positivity, ?_⟩
  filter_upwards [eventually_le_of_tendsto (h (c / 2) (by positivity)) hδ] with n hn
  refine (measure_mono fun ω (hω : X n ω < c / 2 * 1) => ?_).trans hn
  show c / 2 ≤ |X n ω - c|
  rw [abs_sub_comm]
  linarith [le_abs_self (c - X n ω)]

lemma aboveP_abs_of_cvP [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → ℝ} {c : ℝ} (hc : c ≠ 0)
    (h : CvP μ X c) :
    AboveP μ (fun n ω => |X n ω|) fun _ _ => 1 :=
  aboveP_of_cvP (abs_pos.2 hc) (h.comp abs continuous_abs.continuousAt)

lemma aboveP_min_one {X Y : ∀ n, Ω n → ℝ} (h : AboveP μ X fun _ _ => 1) :
    AboveP μ X fun n ω => min (Y n ω) 1 := by
  intro δ hδ
  obtain ⟨b, hb, hB⟩ := h δ hδ
  refine ⟨b, hb, hB.mono fun n hn => (measure_mono fun ω (hω : X n ω < b * min (Y n ω) 1) => ?_).trans hn⟩
  show X n ω < b * 1
  exact hω.trans_le (mul_le_mul_of_nonneg_left (min_le_right _ _) hb.le)

lemma aboveP_const {c : ℝ} (hc : 0 < c) : AboveP μ (fun _ _ => c) fun _ _ => 1 := by
  intro δ _
  refine ⟨c / 2, by positivity, Eventually.of_forall fun n => ?_⟩
  rw [show {ω : Ω n | c < c / 2 * 1} = ∅ from Set.eq_empty_of_forall_notMem fun ω h => by
    simp only [Set.mem_ofPred_eq] at h
    linarith]
  simp

lemma aboveP_mul {X Y : ∀ n, Ω n → ℝ} (hX : AboveP μ X fun _ _ => 1) (hY : AboveP μ Y fun _ _ => 1)
    (hX0 : ∀ n ω, 0 ≤ X n ω) : AboveP μ (fun n ω => X n ω * Y n ω) fun _ _ => 1 := by
  intro δ hδ
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨b, hb, hB⟩ := hX (δ / 2) hδ2
  obtain ⟨b', hb', hB'⟩ := hY (δ / 2) hδ2
  refine ⟨b * b', mul_pos hb hb', ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine measure_le_of_union h1 h2 fun ω hω => ?_
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, mul_one] at hc hω
  have := mul_le_mul hc.1 hc.2 hb'.le (hX0 n ω)
  linarith

lemma thetaP_of {X Y : ∀ n, Ω n → ℝ} {e : ℝ} (hY : Tight μ Y) (hY' : AboveP μ Y fun _ _ => 1)
    (h : ∀ᶠ n in atTop, ∀ ω, X n ω = (n : ℝ) ^ e * Y n ω) : ThetaP μ X e := by
  have hpos : ∀ᶠ n : ℕ in atTop, 0 < (n : ℝ) ^ e := by
    filter_upwards [eventually_gt_atTop 0] with n hn
    exact Real.rpow_pos_of_pos (by exact_mod_cast hn) e
  refine ⟨hY.mono ?_, ?_⟩
  · filter_upwards [h, hpos] with n hn hp ω
    rw [hn ω, mul_div_cancel_left₀ _ hp.ne']
  · intro δ hδ
    obtain ⟨b, hb, hB⟩ := hY' δ hδ
    refine ⟨b, hb, ?_⟩
    filter_upwards [h, hpos, hB] with n hn hp hB'
    refine (measure_mono fun ω (hω : X n ω < b * (n : ℝ) ^ e) => ?_).trans hB'
    show Y n ω < b * 1
    rw [hn ω] at hω
    nlinarith

/-- The rejection engine: Y ≥ a_n X − V with a_n → ∞, X ≳ 1, V tight, off a vanishing set, is not tight. -/
lemma not_tight_of_growth [∀ n, IsProbabilityMeasure (μ n)] {X Y V : ∀ n, Ω n → ℝ} {a : ℕ → ℝ}
    (ha : Tendsto a atTop atTop) (hX : AboveP μ X fun _ _ => 1) (hV : Tight μ V)
    (h : Tendsto (fun n => μ n {ω | Y n ω < a n * X n ω - V n ω}) atTop (𝓝 0)) : ¬ Tight μ Y := by
  intro hY
  have hδ : (0 : ENNReal) < ENNReal.ofReal (1 / 8) := by simp
  obtain ⟨B, hB⟩ := hY _ hδ
  obtain ⟨C, hC⟩ := hV _ hδ
  obtain ⟨b, hb, hb'⟩ := hX _ hδ
  have hA := eventually_le_of_tendsto h hδ
  have hlarge : ∀ᶠ n in atTop, (|B| + |C|) / b < a n := ha.eventually_gt_atTop _
  obtain ⟨n, h1, h2, h3, h4, h5⟩ := (hB.and (hC.and (hb'.and (hA.and hlarge)))).exists
  have hcov : (Set.univ : Set (Ω n)) ⊆ {ω | B < Y n ω} ∪ {ω | C < V n ω} ∪ {ω | X n ω < b * 1}
      ∪ {ω | Y n ω < a n * X n ω - V n ω} := by
    intro ω _
    by_contra hc
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, mul_one] at hc
    obtain ⟨⟨⟨hY', hV'⟩, hX'⟩, hG⟩ := hc
    have hb2 : 0 ≤ a n := (div_nonneg (add_nonneg (abs_nonneg B) (abs_nonneg C)) hb.le).trans h5.le
    have h6 : a n * b ≤ a n * X n ω := mul_le_mul_of_nonneg_left hX' hb2
    have h7 : (|B| + |C|) < a n * b := (div_lt_iff₀ hb).1 h5
    linarith [le_abs_self B, neg_abs_le C, le_abs_self C]
  have hsum : (1 : ENNReal) ≤ 4 * ENNReal.ofReal (1 / 8) :=
    calc (1 : ENNReal) = μ n Set.univ := measure_univ.symm
      _ ≤ _ := measure_mono hcov
      _ ≤ _ := (measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans
          (add_le_add ((measure_union_le _ _).trans (add_le_add h1 h2)) h3)) h4)
      _ = 4 * ENNReal.ofReal (1 / 8) := by ring
  have h8 : (4 : ENNReal) * ENNReal.ofReal (1 / 8) = ENNReal.ofReal (1 / 2) := by
    rw [show (4 : ENNReal) = ENNReal.ofReal 4 by simp, ← ENNReal.ofReal_mul (by norm_num)]
    norm_num
  rw [h8] at hsum
  exact absurd hsum (not_le.2 (ENNReal.ofReal_lt_one.2 (by norm_num)))

lemma tight_of_cvP {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP μ X c) : Tight μ X := by
  intro δ hδ
  refine ⟨c + 1, ?_⟩
  filter_upwards [eventually_le_of_tendsto (h 1 one_pos) hδ] with n hn
  refine (measure_mono fun ω (hω : c + 1 < X n ω) => ?_).trans hn
  show 1 ≤ |X n ω - c|
  linarith [le_abs_self (X n ω - c)]


lemma tendsto_mul_rpow {c e : ℝ} (hc : 0 < c) (he : 0 < e) :
    Tendsto (fun n : ℕ => c * (n : ℝ) ^ e) atTop atTop :=
  ((tendsto_rpow_atTop he).comp tendsto_natCast_atTop_atTop).const_mul_atTop hc

/-- `Y ≥ c n^e X` off a vanishing set, with `c, e > 0` and `X ≳ 1`: `Y` is not tight. -/
lemma not_tight_of_pow [∀ n, IsProbabilityMeasure (μ n)] {X Y : ∀ n, Ω n → ℝ} {E : ∀ n, Set (Ω n)}
    {c e : ℝ} (hc : 0 < c) (he : 0 < e) (hX : AboveP μ X fun _ _ => 1)
    (hE : Tendsto (fun n => μ n (E n)) atTop (𝓝 0))
    (h : ∀ᶠ n : ℕ in atTop, ∀ ω, ω ∉ E n → c * (n : ℝ) ^ e * X n ω ≤ Y n ω) : ¬ Tight μ Y := by
  refine not_tight_of_growth (tendsto_mul_rpow hc he) hX (Programs.tight_const 0) ?_
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hE
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [h] with n hn
  refine measure_mono fun ω hω => ?_
  by_contra hc'
  have := hn ω hc'
  simp only [Set.mem_ofPred_eq, sub_zero] at hω
  linarith

/-- `Y ≤ L X` and `Y ≳ 1` give `X ≳ 1`. -/
lemma aboveP_of_le {X Y : ∀ n, Ω n → ℝ} {L : ℝ} (hL : 0 ≤ L) (hle : ∀ n ω, Y n ω ≤ L * X n ω)
    (hY : AboveP μ Y fun _ _ => 1) : AboveP μ X fun _ _ => 1 := by
  intro δ hδ
  obtain ⟨b, hb, hB⟩ := hY δ hδ
  refine ⟨b / (L + 1), by positivity, hB.mono fun n hn => (measure_mono fun ω hω => ?_).trans hn⟩
  have hω' : X n ω < b / (L + 1) * 1 := hω
  show Y n ω < b * 1
  have h1 : L * X n ω ≤ L * (b / (L + 1)) := mul_le_mul_of_nonneg_left (by linarith) hL
  have h2 : L * (b / (L + 1)) < b := by
    rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
    nlinarith
  linarith [hle n ω]

lemma aboveP_min {X Y : ∀ n, Ω n → ℝ} (hX : AboveP μ X fun _ _ => 1) (hY : AboveP μ Y fun _ _ => 1) :
    AboveP μ (fun n ω => min (X n ω) (Y n ω)) fun _ _ => 1 := by
  intro δ hδ
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨b, hb, hB⟩ := hX (δ / 2) hδ2
  obtain ⟨b', hb', hB'⟩ := hY (δ / 2) hδ2
  refine ⟨min b b', lt_min hb hb', ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine measure_le_of_union h1 h2 fun ω hω => ?_
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, mul_one] at hc hω
  exact (not_lt.2 (min_le_min hc.1 hc.2)) hω

lemma tendsto_zero_of_aboveP {X : ∀ n, Ω n → ℝ} (hX : AboveP μ X fun _ _ => 1) :
    Tendsto (fun n => μ n {ω | X n ω = 0}) atTop (𝓝 0) := by
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨b, hb, hB⟩ := hX δ hδ
  filter_upwards [hB] with n hn
  exact (measure_mono fun ω (hω : X n ω = 0) => show X n ω < b * 1 by linarith).trans hn

lemma tendsto_of_subset {E E' : ∀ n, Set (Ω n)} (hE : Tendsto (fun n => μ n (E n)) atTop (𝓝 0))
    (h : ∀ n, E' n ⊆ E n) : Tendsto (fun n => μ n (E' n)) atTop (𝓝 0) :=
  tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hE (fun _ => zero_le)
    fun n => measure_mono (h n)

/-- `|X| ≳ 1` when X is, off a vanishing set, one of two variables with nonzero limits in probability. -/
lemma aboveP_abs_of_two {X Y₁ Y₂ : ∀ n, Ω n → ℝ} {c₁ c₂ : ℝ} {B : ∀ n, Set (Ω n)}
    (hB : Tendsto (fun n => μ n (B n)) atTop (𝓝 0)) (h₁ : CvP μ Y₁ c₁) (h₂ : CvP μ Y₂ c₂)
    (hc₁ : c₁ ≠ 0) (hc₂ : c₂ ≠ 0)
    (hX : ∀ᶠ n in atTop, ∀ ω, ω ∉ B n → X n ω = Y₁ n ω ∨ X n ω = Y₂ n ω) :
    AboveP μ (fun n ω => |X n ω|) fun _ _ => 1 := by
  set b := min |c₁| |c₂| / 2 with hb
  have hb0 : 0 < b := by
    have := abs_pos.2 hc₁
    have := abs_pos.2 hc₂
    positivity
  have hb1 : b ≤ |c₁| / 2 := by
    have := min_le_left |c₁| |c₂|
    linarith
  have hb2 : b ≤ |c₂| / 2 := by
    have := min_le_right |c₁| |c₂|
    linarith
  have hlim : Tendsto (fun n => μ n {ω | |X n ω| < b * 1}) atTop (𝓝 0) := by
    have hs : Tendsto (fun n => μ n (B n) + μ n {ω | |c₁| / 2 ≤ |Y₁ n ω - c₁|} +
        μ n {ω | |c₂| / 2 ≤ |Y₂ n ω - c₂|}) atTop (𝓝 0) := by
      simpa using ((hB.add (h₁ (|c₁| / 2) (half_pos (abs_pos.2 hc₁)))).add
        (h₂ (|c₂| / 2) (half_pos (abs_pos.2 hc₂))))
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hs
      (Eventually.of_forall fun n => zero_le) ?_
    filter_upwards [hX] with n hn
    refine (measure_mono fun ω (hω : |X n ω| < b * 1) => ?_).trans
      ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _))
    by_cases hωB : ω ∈ B n
    · exact Or.inl (Or.inl hωB)
    · rcases hn ω hωB with h | h
      · refine Or.inl (Or.inr ?_)
        rw [h, mul_one] at hω
        show |c₁| / 2 ≤ |Y₁ n ω - c₁|
        have := abs_sub_abs_le_abs_sub c₁ (Y₁ n ω)
        rw [abs_sub_comm] at this
        linarith
      · refine Or.inr ?_
        rw [h, mul_one] at hω
        show |c₂| / 2 ≤ |Y₂ n ω - c₂|
        have := abs_sub_abs_le_abs_sub c₂ (Y₂ n ω)
        rw [abs_sub_comm] at this
        linarith
  intro δ hδ
  exact ⟨b, hb0, ((tendsto_order.1 hlim).2 δ hδ).mono fun n hn => hn.le⟩

end RatesBasic

section Model

/-- `|Y| ≳ 1` from the same for a model with the same law of the tuple (Φ measurable), off a vanishing set. -/
lemma aboveP_of_model {Ω Ω' X : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] [∀ n, MeasurableSpace (Ω' n)]
    [∀ n, MeasurableSpace (X n)] {μ : ∀ n, Measure (Ω n)} {ν : ∀ n, Measure (Ω' n)}
    {f : ∀ n, Ω n → X n} {g : ∀ n, Ω' n → X n} (hf : ∀ n, Measurable (f n)) (hg : ∀ n, Measurable (g n))
    (hmap : ∀ᶠ n in atTop, (μ n).map (f n) = (ν n).map (g n)) {Φ : ∀ n, X n → ℝ} (hΦ : ∀ n, Measurable (Φ n))
    {Y : ∀ n, Ω n → ℝ} {B : ∀ n, Set (Ω n)} (hB : Tendsto (fun n => μ n (B n)) atTop (𝓝 0))
    (hY : ∀ᶠ n in atTop, ∀ ω, ω ∉ B n → Y n ω = Φ n (f n ω))
    (h : AboveP ν (fun n ω => |Φ n (g n ω)|) fun _ _ => 1) : AboveP μ (fun n ω => |Y n ω|) fun _ _ => 1 := by
  intro δ hδ
  obtain ⟨b, hb, hev⟩ := h (δ / 2) (ENNReal.half_pos hδ.ne')
  have hB' := (tendsto_order.1 hB).2 (δ / 2) (ENNReal.half_pos hδ.ne')
  refine ⟨b, hb, ?_⟩
  filter_upwards [hev, hB', hmap, hY] with n hn hBn hm hYn
  have hT : MeasurableSet {x | |Φ n x| < b * 1} := measurableSet_lt (hΦ n).abs measurable_const
  have hsub : {ω | |Y n ω| < b * 1} ⊆ B n ∪ f n ⁻¹' {x | |Φ n x| < b * 1} := fun ω hω => by
    by_cases hωB : ω ∈ B n
    · exact Or.inl hωB
    · refine Or.inr ?_
      simpa [hYn ω hωB] using hω
  have hpre : μ n (f n ⁻¹' {x | |Φ n x| < b * 1}) = ν n (g n ⁻¹' {x | |Φ n x| < b * 1}) := by
    rw [← Measure.map_apply (hf n) hT, hm, Measure.map_apply (hg n) hT]
  calc μ n {ω | |Y n ω| < b * 1} ≤ μ n (B n) + μ n (f n ⁻¹' {x | |Φ n x| < b * 1}) :=
        (measure_mono hsub).trans (measure_union_le _ _)
    _ ≤ δ / 2 + δ / 2 := add_le_add hBn.le (hpre ▸ hn)
    _ = δ := ENNReal.add_halves δ

end Model

end TensorEngine.Soundness
