/- Raising one exponent past x* leaves the stable set: the generic growth and gain lemmas, and the rejections of
   σ_in, μ_in, the hidden σ and μ, and μ_out (a probe at least `c n^e X` with `X ≳ 1` is not O_P(1)). -/
import TensorEngine.Soundness.Blocks
import TensorEngine.Soundness.Grad
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.StableBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight)

/-! ### Rates: growth against a vanishing exceptional set, and gains from a bounded fourth moment -/

section Generic

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

private lemma ev_le {f : ℕ → ENNReal} (h : Tendsto f atTop (𝓝 0)) {δ : ENNReal} (hδ : 0 < δ) :
    ∀ᶠ n in atTop, f n ≤ δ :=
  ((tendsto_order.1 h).2 δ hδ).mono fun _ => le_of_lt

private lemma measure_le_of_union {α : Type*} {_ : MeasurableSpace α} {ν : Measure α} {s t u : Set α}
    {δ : ENNReal} (h : u ⊆ s ∪ t) (h1 : ν s ≤ δ / 2) (h2 : ν t ≤ δ / 2) : ν u ≤ δ :=
  (measure_mono h).trans ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))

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

/-- `Y ≥ a_n X - V` with `a_n → ∞`, `X ≳ 1` and `V` tight: `Y` is not tight. -/
lemma not_tight_of_ge [∀ n, IsProbabilityMeasure (μ n)] {X Y V : ∀ n, Ω n → ℝ} {a : ℕ → ℝ}
    (ha : Tendsto a atTop atTop) (hX : AboveP μ X fun _ _ => 1) (hV : Tight μ V)
    (h : ∀ᶠ n : ℕ in atTop, ∀ ω, a n * X n ω - V n ω ≤ Y n ω) : ¬ Tight μ Y := by
  refine not_tight_of_growth ha hX hV (tendsto_const_nhds.congr' ?_)
  filter_upwards [h] with n hn
  have : {ω | Y n ω < a n * X n ω - V n ω} = ∅ :=
    Set.eq_empty_of_forall_notMem fun ω hω => absurd (hn ω) (not_le.2 hω)
  simp [this]

lemma aboveP_const {c : ℝ} (hc : 0 < c) : AboveP μ (fun _ _ => c) fun _ _ => 1 := by
  intro δ _
  refine ⟨c / 2, by positivity, Eventually.of_forall fun n => ?_⟩
  rw [show {ω : Ω n | c < c / 2 * 1} = ∅ from Set.eq_empty_of_forall_notMem fun ω h => by
    simp only [Set.mem_ofPred_eq] at h
    linarith]
  simp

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
  refine measure_le_of_union (s := {ω | X n ω < b * 1}) (t := {ω | Y n ω < b' * 1}) (fun ω hω => ?_) h1 h2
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

/-- A gain `G` that is bounded below on vectors of bounded fourth moment is `≳ 1` on a tight family of such vectors
    that are nonzero with probability → 1. -/
lemma aboveP_of_kurt {v : ∀ n, Ω n → Fin n → ℝ} {G : ∀ w : ℕ, (Fin w → ℝ) → ℝ}
    (hG : ∀ K : ℝ, ∃ b > 0, ∀ (w : ℕ) (y : Fin w → ℝ), 0 < w → rms y ≠ 0 → kurt y ≤ K →
      b ≤ G w y)
    (h0 : Tendsto (fun n => μ n {ω | rms (v n ω) = 0}) atTop (𝓝 0))
    (hK : Tight μ fun n ω => kurt (v n ω)) : AboveP μ (fun n ω => G n (v n ω)) fun _ _ => 1 := by
  intro δ hδ
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨K, hK'⟩ := hK (δ / 2) hδ2
  obtain ⟨b, hb, hGb⟩ := hG K
  refine ⟨b / 2, by positivity, ?_⟩
  filter_upwards [hK', ev_le h0 hδ2, eventually_gt_atTop 0] with n h1 h2 hn
  refine measure_le_of_union (s := {ω | K < kurt (v n ω)}) (t := {ω | rms (v n ω) = 0}) (fun ω hω => ?_) h1 h2
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt] at hc
  have := hGb n (v n ω) hn hc.2 hc.1
  have hω' : G n (v n ω) < b / 2 * 1 := hω
  linarith

end Generic

/-! ### Normalised vectors -/

section Gain

variable {w : ℕ}

private lemma rms_normalise {v : Fin w → ℝ} (hv : rms v ≠ 0) : rms (fun i => v i / rms v) = 1 := by
  have : (fun i => v i / rms v) = fun i => (rms v)⁻¹ * v i := funext fun i => by ring
  rw [this, rms_smul, abs_inv, abs_of_nonneg (rms_nonneg v), inv_mul_cancel₀ hv]

private lemma kurt_normalise {v : Fin w → ℝ} (hv : rms v ≠ 0) : kurt (fun i => v i / rms v) = kurt v := by
  unfold kurt
  rw [rms_normalise hv]
  simp only [div_pow, ← Finset.sum_div, one_pow, div_one]
  exact div_right_comm _ _ _

private lemma min_sq (a : ℝ) : min (a ^ 2) 1 = (min |a| 1) ^ 2 := by
  rcases le_total |a| 1 with h | h
  · rw [min_eq_left h, min_eq_left (by rw [← sq_abs]; nlinarith [abs_nonneg a]), sq_abs]
  · rw [min_eq_right h, min_eq_right (by rw [← sq_abs]; nlinarith [abs_nonneg a]), one_pow]

/-- Normalised backprop entries are not small: `rms (min |b / rms b| 1) ≳ 1` for bounded kurtosis. -/
private lemma minGain_ge (hw : 0 < w) {b : Fin w → ℝ} (hb : rms b ≠ 0) {K : ℝ} (hK : kurt b ≤ K) :
    Real.sqrt (1 / (4 * K)) ≤ rms fun i => min |b i / rms b| 1 := by
  have h1 := sum_min_sq_ge hw (fun i => b i / rms b) (rms_normalise hb) (K := K) (by rwa [kurt_normalise hb])
  refine Real.sqrt_le_sqrt (h1.trans (le_of_eq ?_))
  simp only [min_sq]

lemma aboveP_minGain {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {v : ∀ n, Ω n → Fin n → ℝ} (h0 : Tendsto (fun n => μ n {ω | rms (v n ω) = 0}) atTop (𝓝 0))
    (hK : Tight μ fun n ω => kurt (v n ω)) :
    AboveP μ (fun n ω => rms fun i => min |v n ω i / rms (v n ω)| 1) fun _ _ => 1 := by
  refine aboveP_of_kurt (G := fun w y => rms fun i => min |y i / rms y| 1) (fun K => ?_) h0 hK
  have hK1 : 0 < max K 1 := lt_max_of_lt_right one_pos
  exact ⟨Real.sqrt (1 / (4 * max K 1)), Real.sqrt_pos.2 (by positivity), fun w y hw hy hk =>
    minGain_ge hw hy (hk.trans (le_max_left _ _))⟩

lemma aboveP_adamL {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {ε : ℝ}
    (hε : 0 < ε) {v : ∀ n, Ω n → Fin n → ℝ}
    (h0 : Tendsto (fun n => μ n {ω | rms (v n ω) = 0}) atTop (𝓝 0))
    (hK : Tight μ fun n ω => kurt (v n ω)) :
    AboveP μ (fun n ω => adamL ε fun j => v n ω j / rms (v n ω)) fun _ _ => 1 := by
  refine aboveP_of_kurt (G := fun w y => adamL ε fun j => y j / rms y) (fun K => ?_) h0 hK
  exact ⟨1 / (2 * (Real.sqrt (2 * K) + ε)), by positivity, fun w y hw hy hk =>
    adamL_ge hw _ (rms_normalise hy) hε (by rwa [kurt_normalise hy])⟩

lemma adamL_nonneg {ε : ℝ} (hε : 0 ≤ ε) (y : Fin w → ℝ) : 0 ≤ adamL ε y :=
  div_nonneg (Finset.sum_nonneg fun _ _ => div_nonneg (sq_nonneg _) (add_nonneg (abs_nonneg _) hε))
    (Nat.cast_nonneg w)

lemma sum_sq_pos {v : Fin w → ℝ} (hv : v ≠ 0) : 0 < ∑ a, v a ^ 2 := by
  obtain ⟨a, ha⟩ := Function.ne_iff.1 hv
  exact Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨a, Finset.mem_univ a,
    lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 ha))⟩

lemma rms_pos_of_ne {v : Fin w → ℝ} (hv : v ≠ 0) : 0 < rms v := by
  obtain ⟨a, -⟩ := Function.ne_iff.1 hv
  exact Real.sqrt_pos.2 (div_pos (sum_sq_pos hv) (Nat.cast_pos.2 (Fin.pos a)))

end Gain

/-! ### The coordinates -/

section Coordinate

variable {k d : ℕ} (S : Setup k d)

namespace Setup

private lemma probe_action_nonneg (p : Coord k → ℝ) (l : Fin (k + 1)) (n : ℕ) (z : Par k d n → ℝ) :
    0 ≤ S.probe p (.action l) n z := by
  unfold probe probeAt
  dsimp only
  split_ifs <;> exact rms_nonneg _

private lemma hInit_zero (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) :
    S.hInit p z 0 =
      fun i => (S.c (0, .sigma) * (n : ℝ) ^ p (0, .sigma)) * ∑ a, z (.inl (i, a)) * S.x a := by
  funext i
  simp only [hInit, pre_zero, Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [init, layer]
  ring

end Setup

private lemma pos_dim (hS : Hyp S) : 0 < d := by
  rcases Nat.eq_zero_or_pos d with rfl | h
  · exact absurd (Subsingleton.elim _ _) hS.input
  · exact h

lemma ne_last_of_le {l : Fin (k + 1)} (hk : 1 ≤ k) (h : l.val ≤ k - 1) : l ≠ Fin.last k := by
  intro hl
  have := congrArg Fin.val hl
  simp only [Fin.val_last] at this
  omega

theorem reject_in_sigma (hS : Hyp S) {p : Coord k → ℝ} (hp : 0 < p (0, .sigma)) : ¬ S.Stable p := by
  intro hst
  have hk := hS.depth
  have hx : 0 < Real.sqrt (∑ a, S.x a ^ 2) := Real.sqrt_pos.2 (sum_sq_pos hS.input)
  refine not_tight_of_pow (μ := law k d) (X := fun _ z => rms fun i => ∑ a, z (.inl (i, a)) * S.x a)
    (E := fun _ => ∅) (hS.consts (0, .sigma)) hp (aboveP_of_cvP hx (cvP_rms_in S.x)) (by simp)
    (Eventually.of_forall fun n z _ => ?_) (bigOP_zero_iff.1 (hst (.init (.pre ⟨0, hk⟩))))
  show _ ≤ rms (S.hInit p z 0)
  rw [S.hInit_zero, rms_smul, abs_of_nonneg (mul_nonneg (hS.consts _).le (Real.rpow_nonneg (Nat.cast_nonneg n) _))]

theorem reject_in_mu (hS : Hyp S) (hND : NonDeg k) (hBD : BackpropDeloc k) {p : Coord k → ℝ}
    (h0 : p (0, .sigma) = 0) (hp : 0 < p (0, .mu)) : ¬ S.Stable p := by
  intro hst
  have hk := hS.depth
  have hpre : ∀ m : Fin (k + 1), m ≤ 0 → p (m, .sigma) = xstar k (m, .sigma) := fun m hm => by
    obtain rfl : m = 0 := le_antisymm hm (Fin.zero_le _)
    rw [h0, xstar_zero_sigma]
  have hxr : 0 < (d : ℝ) * rms S.x := mul_pos (Nat.cast_pos.2 (pos_dim S hS)) (rms_pos_of_ne hS.input)
  have hE := (hND d S hS).1 0 p hpre
  have hge : ∃ X : ∀ n, (Par k d n → ℝ) → ℝ, AboveP (law k d) X (fun _ _ => 1) ∧
      ∀ᶠ n : ℕ in atTop, ∀ z, z ∉ {z | layerRms (S.grad (S.init p z)) 0 = 0} →
        S.c (0, .mu) * (n : ℝ) ^ p (0, .mu) * X n z ≤ S.probe p (.action 0) n z := by
    cases hopt : S.opt with
    | sgd =>
      exact ⟨fun _ _ => d * rms S.x, aboveP_const hxr,
        Eventually.of_forall fun n z hz => (S.action_in_sgd hS hopt p z hz).ge⟩
    | adam =>
      have hy := rms_normalise (ne_of_gt (rms_pos_of_ne hS.input))
      have hL := lt_of_lt_of_le (by have := hS.eps; positivity)
        (adamL_ge (pos_dim S hS) (fun a => S.x a / rms S.x) hy hS.eps (le_refl _))
      have hb0 : Tendsto (fun n => law k d n {z | rms (S.bp (S.init p z) 0) = 0}) atTop (𝓝 0) :=
        tendsto_of_subset hE fun n z hz => by
          simp only [Set.mem_ofPred_eq] at hz ⊢
          rw [S.layerRms_grad_in hS, hz]
          simp
      have hF := aboveP_minGain (v := fun n z => S.bp (S.init p z) 0) hb0
        (hBD d S hS ⟨0, hk⟩ p fun l hl => hpre l (Fin.le_def.2 hl))
      refine ⟨fun n z => (d * rms S.x * adamL S.ε₀ (fun a => S.x a / rms S.x)) *
          rms fun i => min |S.bp (S.init p z) 0 i / rms (S.bp (S.init p z) 0)| 1,
        aboveP_mul (aboveP_const (mul_pos hxr hL)) hF (fun _ _ => (mul_pos hxr hL).le),
        Eventually.of_forall fun n z hz => ?_⟩
      calc _ = S.c (0, .mu) * (n : ℝ) ^ p (0, .mu) * (d * rms S.x) * adamL S.ε₀ (fun a => S.x a / rms S.x) *
            rms fun i => min |S.bp (S.init p z) 0 i / rms (S.bp (S.init p z) 0)| 1 := by ring
        _ ≤ _ := (S.action_in_adam hS hopt p z hz).2
  obtain ⟨X, hX, h⟩ := hge
  exact not_tight_of_pow (μ := law k d) (hS.consts (0, .mu)) hp hX hE h (bigOP_zero_iff.1 (hst (.action 0)))

theorem reject_hid_sigma (hS : Hyp S) (hDI : DeepInit k) (m : Fin (k - 1)) {p : Coord k → ℝ}
    (hpre : ∀ l : Fin (k + 1), l.val ≤ m.val → ∀ κ, p (l, κ) = xstar k (l, κ))
    (hp : -1 / 2 < p (hidL m, .sigma)) : ¬ S.Stable p := by
  intro hst
  have hm := m.isLt
  obtain ⟨hA, -⟩ := hDI d S hS ⟨m.val + 1, by omega⟩
  obtain ⟨L, hL⟩ := hS.lip
  have hX : AboveP (law k d) (fun _ z => rms (S.hInit (xstar k) z (m.val + 1))) fun _ _ => 1 :=
    aboveP_of_le (L := L) L.2 (fun n z => S.rms_phi_le hS hL _) hA
  refine not_tight_of_pow (μ := law k d) (E := fun _ => ∅) (c := 1) one_pos (e := p (hidL m, .sigma) + 1 / 2)
    (by linarith) hX (by simp) ?_ (bigOP_zero_iff.1 (hst (.init (.pre ⟨m.val + 1, by omega⟩))))
  filter_upwards [eventually_gt_atTop 0] with n hn z _
  have hs := S.hInit_scale (p := p) (q := xstar k) (m.val + 1) (by omega)
    (fun l hl => hpre l (by omega) .sigma) hn z
  change S.hInit p z (m.val + 1) = fun i =>
    (n : ℝ) ^ (p (hidL m, .sigma) - xstar k (hidL m, .sigma)) * S.hInit (xstar k) z (m.val + 1) i at hs
  rw [xstar_hid_sigma, show p (hidL m, .sigma) - -1 / 2 = p (hidL m, .sigma) + 1 / 2 by ring] at hs
  show _ ≤ rms (S.hInit p z (m.val + 1))
  rw [hs, rms_smul, abs_of_nonneg (Real.rpow_nonneg (Nat.cast_nonneg n) _), one_mul]

theorem reject_hid_mu (hS : Hyp S) (hDI : DeepInit k) (hND : NonDeg k) (hBD : BackpropDeloc k)
    (m : Fin (k - 1)) {p : Coord k → ℝ}
    (hpre : ∀ l : Fin (k + 1), l.val ≤ m.val → ∀ κ, p (l, κ) = xstar k (l, κ))
    (hσ : p (hidL m, .sigma) = -1 / 2) (hp : -1 < p (hidL m, .mu)) : ¬ S.Stable p := by
  intro hst
  have hm := m.isLt
  have hσ' : ∀ l : Fin (k + 1), l.val ≤ m.val + 1 → p (l, .sigma) = xstar k (l, .sigma) := fun l hl => by
    rcases Nat.lt_or_ge l.val (m.val + 1) with h | h
    · exact hpre l (by omega) .sigma
    · obtain rfl : l = hidL m := Fin.ext (by simp only [hidL]; omega)
      rw [hσ, xstar_hid_sigma]
  have hcongr : ∀ {n : ℕ} (z : Par k d n → ℝ), S.hInit p z m.val = S.hInit (xstar k) z m.val :=
    fun z => S.hInit_congr m.val (fun l hl => hpre l hl .sigma) z
  obtain ⟨hA, hKu⟩ := hDI d S hS ⟨m.val, by omega⟩
  have hA' : AboveP (law k d) (fun _ z => rms (S.φ ∘ S.hInit p z m.val)) fun _ _ => 1 := by
    simpa only [hcongr] using hA
  have hKu' : Tight (law k d) fun _ z => kurt (S.φ ∘ S.hInit p z m.val) := by
    simpa only [hcongr] using hKu
  have hE := (hND d S hS).1 (hidL m) p fun l hl => hσ' l (Fin.le_def.1 hl)
  have hb0 : Tendsto (fun n => law k d n {z | rms (S.bp (S.init p z) (m.val + 1)) = 0}) atTop (𝓝 0) :=
    tendsto_of_subset hE fun n z hz => by
      simp only [Set.mem_ofPred_eq] at hz ⊢
      rw [S.layerRms_grad_hid hS, hz]
      simp
  have hF3 := aboveP_minGain (v := fun n z => S.bp (S.init p z) (m.val + 1)) hb0
    (hBD d S hS ⟨m.val + 1, by omega⟩ p fun l hl => hσ' l hl)
  have hge : ∃ X : ∀ n, (Par k d n → ℝ) → ℝ, AboveP (law k d) X (fun _ _ => 1) ∧
      ∀ᶠ n : ℕ in atTop, ∀ z, z ∉ {z | layerRms (S.grad (S.init p z)) (hidL m) = 0} →
        S.c (hidL m, .mu) * (n : ℝ) ^ (p (hidL m, .mu) + 1) * X n z ≤ S.probe p (.action (hidL m)) n z := by
    cases hopt : S.opt with
    | sgd =>
      refine ⟨fun _ z => rms (S.φ ∘ S.hInit p z m.val), hA', ?_⟩
      filter_upwards [eventually_gt_atTop 0] with n hn z hz
      calc _ = S.c (hidL m, .mu) * (n : ℝ) ^ p (hidL m, .mu) * (n * rms (S.φ ∘ S.hInit p z m.val)) := by
            rw [Real.rpow_add_one (Nat.cast_pos.2 hn).ne']
            ring
        _ ≤ _ := (S.action_hid_sgd hS hopt p z m hz).ge
    | adam =>
      have hF2 := aboveP_adamL hS.eps (v := fun n z => S.φ ∘ S.hInit p z m.val)
        (tendsto_zero_of_aboveP hA') hKu'
      refine ⟨fun n z => (rms (S.φ ∘ S.hInit p z m.val) *
          adamL S.ε₀ fun j => (S.φ ∘ S.hInit p z m.val) j / rms (S.φ ∘ S.hInit p z m.val)) *
          rms fun i => min |S.bp (S.init p z) (m.val + 1) i / rms (S.bp (S.init p z) (m.val + 1))| 1,
        aboveP_mul (aboveP_mul hA' hF2 fun _ _ => rms_nonneg _) hF3
          fun _ _ => mul_nonneg (rms_nonneg _) (adamL_nonneg hS.eps.le _), ?_⟩
      filter_upwards [eventually_gt_atTop 0] with n hn z hz
      obtain ⟨-, hlow⟩ := S.action_hid_adam hS hopt p z m hz
      refine le_trans (le_of_eq ?_) hlow
      rw [Real.rpow_add_one (Nat.cast_pos.2 hn).ne']
      ring
  obtain ⟨X, hX, h⟩ := hge
  exact not_tight_of_pow (μ := law k d) (hS.consts (hidL m, .mu)) (by linarith) hX hE h
    (bigOP_zero_iff.1 (hst (.action (hidL m))))

theorem reject_out_mu (hS : Hyp S) (hDI : DeepInit k) (hND : NonDeg k) {p : Coord k → ℝ}
    (hpre : ∀ l : Fin (k + 1), l ≠ Fin.last k → ∀ κ, p (l, κ) = xstar k (l, κ))
    (hp : -1 < p (Fin.last k, .mu)) : ¬ S.Stable p := by
  intro hst
  have hk := hS.depth
  have hcongr : ∀ {n : ℕ} (z : Par k d n → ℝ), S.hInit p z (k - 1) = S.hInit (xstar k) z (k - 1) :=
    fun z => S.hInit_congr (k - 1) (fun l hl => hpre l (ne_last_of_le hk hl) .sigma) z
  obtain ⟨hA, hKu⟩ := hDI d S hS ⟨k - 1, by omega⟩
  have hA' : AboveP (law k d) (fun _ z => rms (S.φ ∘ S.hInit p z (k - 1))) fun _ _ => 1 := by
    simpa only [hcongr] using hA
  have hKu' : Tight (law k d) fun _ z => kurt (S.φ ∘ S.hInit p z (k - 1)) := by
    simpa only [hcongr] using hKu
  have hE := (hND d S hS).2 p fun m hm => hpre m hm .sigma
  have hge : ∃ X : ∀ n, (Par k d n → ℝ) → ℝ, AboveP (law k d) X (fun _ _ => 1) ∧
      ∀ᶠ n : ℕ in atTop, ∀ z, z ∉ {z | deriv S.ℓ (S.f0 p z) = 0} →
        S.c (Fin.last k, .mu) * (n : ℝ) ^ (p (Fin.last k, .mu) + 1) * X n z ≤
          S.probe p (.action (Fin.last k)) n z := by
    have hr : ∀ {n : ℕ} (z : Par k d n → ℝ), deriv S.ℓ (S.f0 p z) ≠ 0 →
        rms (S.φ ∘ S.hInit p z (k - 1)) ≠ 0 → layerRms (S.grad (S.init p z)) (Fin.last k) ≠ 0 :=
      fun z h1 h2 => by
        rw [S.layerRms_grad_out hS]
        exact mul_ne_zero (abs_ne_zero.2 h1) h2
    cases hopt : S.opt with
    | sgd =>
      refine ⟨fun _ z => rms (S.φ ∘ S.hInit p z (k - 1)), hA', ?_⟩
      filter_upwards [eventually_gt_atTop 0] with n hn z hz
      by_cases hu : rms (S.φ ∘ S.hInit p z (k - 1)) = 0
      · rw [hu, mul_zero]
        exact S.probe_action_nonneg p _ n z
      · calc _ = S.c (Fin.last k, .mu) * (n : ℝ) ^ p (Fin.last k, .mu) *
              (n * rms (S.φ ∘ S.hInit p z (k - 1))) := by
              rw [Real.rpow_add_one (Nat.cast_pos.2 hn).ne']
              ring
          _ ≤ _ := (S.action_out_sgd hS hopt p z (hr z hz hu)).ge
    | adam =>
      have hF2 := aboveP_adamL hS.eps (v := fun n z => S.φ ∘ S.hInit p z (k - 1))
        (tendsto_zero_of_aboveP hA') hKu'
      refine ⟨fun n z => rms (S.φ ∘ S.hInit p z (k - 1)) *
          adamL S.ε₀ fun j => (S.φ ∘ S.hInit p z (k - 1)) j / rms (S.φ ∘ S.hInit p z (k - 1)),
        aboveP_mul hA' hF2 fun _ _ => rms_nonneg _, ?_⟩
      filter_upwards [eventually_gt_atTop 0] with n hn z hz
      by_cases hu : rms (S.φ ∘ S.hInit p z (k - 1)) = 0
      · rw [hu, zero_mul, mul_zero]
        exact S.probe_action_nonneg p _ n z
      · refine le_trans (le_of_eq ?_) (S.action_out_adam hS hopt p z (hr z hz hu)).ge
        rw [Real.rpow_add_one (Nat.cast_pos.2 hn).ne']
        ring
  obtain ⟨X, hX, h⟩ := hge
  exact not_tight_of_pow (μ := law k d) (hS.consts (Fin.last k, .mu)) (by linarith) hX hE h
    (bigOP_zero_iff.1 (hst (.action (Fin.last k))))

end Coordinate

end TensorEngine.Soundness
