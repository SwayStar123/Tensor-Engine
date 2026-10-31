/- The engine's point x* itself: every weight's local action is Θ_P(1) (maximal update), the first activation's change
   is Θ_P(1), every tensor changes and every action is not small next to `min(init, 1)` (desired), the gradient RMS
   per layer is Θ_P(n^gradExp), and the assembly `stage1_of : DeepFacts k → Stage1At k`. -/
import TensorEngine.Soundness.Reject

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight CvP tight_const)

section Generic

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- `Y ≥ X` off a vanishing set, with `X ≳ 1`, gives `Y ≳ 1`. -/
private lemma aboveP_of_ge_off {X Y : ∀ n, Ω n → ℝ} {E : ∀ n, Set (Ω n)} (hX : AboveP μ X fun _ _ => 1)
    (hE : Tendsto (fun n => μ n (E n)) atTop (𝓝 0))
    (h : ∀ᶠ n : ℕ in atTop, ∀ ω, ω ∉ E n → X n ω ≤ Y n ω) : AboveP μ Y fun _ _ => 1 := by
  refine aboveP_of_bad hX (tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hE
    (Eventually.of_forall fun _ => zero_le) ?_)
  filter_upwards [h] with n hn
  refine measure_mono fun ω hω => ?_
  by_contra hc
  exact absurd (hn ω hc) (not_le.2 hω)

/-- Δφ is ≳ 1 when Δ is, and h and Δ have tight normalised fourth moments (`rms_dphi_ge`). -/
lemma aboveP_dphi {φ : ℝ → ℝ} (hφ : StrictMono φ) (hc : Continuous φ) {h Δ : ∀ n, Ω n → Fin n → ℝ}
    (hΔ : AboveP μ (fun n ω => rms (Δ n ω)) fun _ _ => 1)
    (hh : Tight μ fun n ω => (∑ i, h n ω i ^ 4) / n) (hD : Tight μ fun n ω => (∑ i, Δ n ω i ^ 4) / n) :
    AboveP μ (fun n ω => rms fun i => φ (h n ω i + Δ n ω i) - φ (h n ω i)) fun _ _ => 1 := by
  intro δ hδ
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨b, hb, hB⟩ := hΔ (δ / 2) hδ2
  obtain ⟨K, hK⟩ := (hh.add hD) (δ / 2) hδ2
  obtain ⟨c, hc0, hcK⟩ := rms_dphi_ge hφ hc (K := K) hb
  refine ⟨c, hc0, ?_⟩
  filter_upwards [hB, hK, eventually_gt_atTop 0] with n h1 h2 hn
  refine (measure_mono (t := {ω | rms (Δ n ω) < b * 1} ∪
    {ω | K < (∑ i, h n ω i ^ 4) / n + (∑ i, Δ n ω i ^ 4) / n}) fun ω hω => ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, mul_one] at hcon hω
  have p1 : 0 ≤ (∑ i, h n ω i ^ 4) / n := by positivity
  have p2 : 0 ≤ (∑ i, Δ n ω i ^ 4) / n := by positivity
  have := hcK n (h n ω) (Δ n ω) hn hcon.1 (by linarith [hcon.2]) (by linarith [hcon.2])
  linarith

end Generic

variable {k d : ℕ} (S : Setup k d)

private lemma pos_dim (hS : Hyp S) : 0 < d :=
  Nat.pos_of_ne_zero fun h => by
    subst h
    exact hS.input (Subsingleton.elim _ _)

private lemma layer_cases (hk : 1 ≤ k) (l : Fin (k + 1)) :
    l = 0 ∨ l = Fin.last k ∨ ∃ m : Fin (k - 1), l = hidL m := by
  have hl := l.isLt
  by_cases h0 : l.val = 0
  · exact Or.inl (Fin.ext h0)
  by_cases hk' : l.val = k
  · exact Or.inr (Or.inl (Fin.ext hk'))
  refine Or.inr (Or.inr ⟨⟨l.val - 1, by omega⟩, Fin.ext ?_⟩)
  simp only [hidL]
  omega

private lemma rms_div_self {w : ℕ} {v : Fin w → ℝ} (hv : rms v ≠ 0) : rms (fun i => v i / rms v) = 1 := by
  have : (fun i => v i / rms v) = fun i => (rms v)⁻¹ * v i := funext fun i => by ring
  rw [this, rms_smul, abs_inv, abs_of_nonneg (rms_nonneg v), inv_mul_cancel₀ hv]

private lemma rpow_neg_one_mul_mul {n : ℕ} (hn : 0 < n) (a : ℝ) : (n : ℝ) ^ (-1 : ℝ) * (n * a) = a := by
  rw [← mul_assoc, Real.rpow_neg_one, inv_mul_cancel₀ (Nat.cast_pos.2 hn).ne', one_mul]

namespace Setup

private lemma probe_action_nonneg (p : Coord k → ℝ) (l : Fin (k + 1)) (n : ℕ) (z : Par k d n → ℝ) :
    0 ≤ S.probe p (.action l) n z := by
  unfold probe probeAt
  dsimp only
  split_ifs <;> exact rms_nonneg _

end Setup

/-! ### Every weight's local action is ≳ 1 at x* -/

section Actions

variable {S}

private lemma aboveP_action_in (hS : Hyp S) (hND : NonDeg k) (hBD : BackpropDeloc k) :
    AboveP (law k d) (S.probe (xstar k) (.action 0)) fun _ _ => 1 := by
  have hk := hS.depth
  have hxr : 0 < (d : ℝ) * rms S.x := mul_pos (Nat.cast_pos.2 (pos_dim S hS)) (rms_pos_of_ne hS.input)
  have hE := (hND d S hS).1 0 (xstar k) fun _ _ => rfl
  have hc := hS.consts (0, .mu)
  have hF : ∃ X : ∀ n, (Par k d n → ℝ) → ℝ, AboveP (law k d) X (fun _ _ => 1) ∧
      ∀ᶠ n : ℕ in atTop, ∀ z, z ∉ {z | layerRms (S.grad (S.init (xstar k) z)) 0 = 0} →
        X n z ≤ S.probe (xstar k) (.action 0) n z := by
    cases hopt : S.opt with
    | sgd =>
      refine ⟨fun _ _ => S.c (0, .mu) * (d * rms S.x), aboveP_const (mul_pos hc hxr), ?_⟩
      refine Eventually.of_forall fun n z hz => ?_
      rw [S.action_in_sgd hS hopt _ z hz, xstar_zero_mu, Real.rpow_zero, mul_one]
    | adam =>
      have hy := rms_div_self (ne_of_gt (rms_pos_of_ne hS.input))
      have hL := lt_of_lt_of_le (by have := hS.eps; positivity)
        (adamL_ge (pos_dim S hS) (fun a => S.x a / rms S.x) hy hS.eps (le_refl _))
      have hb0 : Tendsto (fun n => law k d n {z | rms (S.bp (S.init (xstar k) z) 0) = 0}) atTop (𝓝 0) :=
        tendsto_of_subset hE fun n z hz => by
          simp only [Set.mem_ofPred_eq] at hz ⊢
          rw [S.layerRms_grad_in hS, hz]
          simp
      have hF := aboveP_minGain (v := fun n z => S.bp (S.init (xstar k) z) 0) hb0
        (hBD d S hS ⟨0, hk⟩ (xstar k) fun _ _ => rfl)
      have hpos : 0 < S.c (0, .mu) * (d * rms S.x) * adamL S.ε₀ (fun a => S.x a / rms S.x) :=
        mul_pos (mul_pos hc hxr) hL
      refine ⟨fun n z => (S.c (0, .mu) * (d * rms S.x) * adamL S.ε₀ (fun a => S.x a / rms S.x)) *
          rms fun i => min |S.bp (S.init (xstar k) z) 0 i / rms (S.bp (S.init (xstar k) z) 0)| 1,
        aboveP_mul (aboveP_const hpos) hF (fun _ _ => hpos.le), Eventually.of_forall fun n z hz => ?_⟩
      have := (S.action_in_adam hS hopt (xstar k) z hz).2
      rwa [xstar_zero_mu, Real.rpow_zero, mul_one] at this
  obtain ⟨X, hX, h⟩ := hF
  exact aboveP_of_ge_off hX hE h

private lemma aboveP_action_hid (hS : Hyp S) (hDI : DeepInit k) (hND : NonDeg k) (hBD : BackpropDeloc k)
    (m : Fin (k - 1)) : AboveP (law k d) (S.probe (xstar k) (.action (hidL m))) fun _ _ => 1 := by
  have hm := m.isLt
  have hc := hS.consts (hidL m, .mu)
  obtain ⟨hA, hKu⟩ := hDI d S hS ⟨m.val, by omega⟩
  have hA : AboveP (law k d) (fun _ z => rms (S.φ ∘ S.hInit (xstar k) z m.val)) fun _ _ => 1 := hA
  have hKu : Tight (law k d) fun _ z => kurt (S.φ ∘ S.hInit (xstar k) z m.val) := hKu
  have hE := (hND d S hS).1 (hidL m) (xstar k) fun _ _ => rfl
  have hb0 : Tendsto (fun n => law k d n {z | rms (S.bp (S.init (xstar k) z) (m.val + 1)) = 0}) atTop (𝓝 0) :=
    tendsto_of_subset hE fun n z hz => by
      simp only [Set.mem_ofPred_eq] at hz ⊢
      rw [S.layerRms_grad_hid hS, hz]
      simp
  have hF3 := aboveP_minGain (v := fun n z => S.bp (S.init (xstar k) z) (m.val + 1)) hb0
    (hBD d S hS ⟨m.val + 1, by omega⟩ (xstar k) fun _ _ => rfl)
  have hge : ∃ X : ∀ n, (Par k d n → ℝ) → ℝ, AboveP (law k d) X (fun _ _ => 1) ∧
      ∀ᶠ n : ℕ in atTop, ∀ z, z ∉ {z | layerRms (S.grad (S.init (xstar k) z)) (hidL m) = 0} →
        X n z ≤ S.probe (xstar k) (.action (hidL m)) n z := by
    cases hopt : S.opt with
    | sgd =>
      refine ⟨fun _ z => S.c (hidL m, .mu) * rms (S.φ ∘ S.hInit (xstar k) z m.val),
        aboveP_mul (aboveP_const hc) hA fun _ _ => hc.le, ?_⟩
      filter_upwards [eventually_gt_atTop 0] with n hn z hz
      rw [S.action_hid_sgd hS hopt _ z m hz, xstar_hid_mu, mul_assoc, rpow_neg_one_mul_mul hn]
    | adam =>
      have hF2 := aboveP_adamL hS.eps (v := fun n z => S.φ ∘ S.hInit (xstar k) z m.val)
        (tendsto_zero_of_aboveP hA) hKu
      have h0 : ∀ (n : ℕ) (z : Par k d n → ℝ), 0 ≤ S.c (hidL m, .mu) *
          (rms (S.φ ∘ S.hInit (xstar k) z m.val) *
            adamL S.ε₀ fun j => (S.φ ∘ S.hInit (xstar k) z m.val) j / rms (S.φ ∘ S.hInit (xstar k) z m.val)) :=
        fun _ _ => mul_nonneg hc.le (mul_nonneg (rms_nonneg _) (adamL_nonneg hS.eps.le _))
      refine ⟨fun n z => S.c (hidL m, .mu) * (rms (S.φ ∘ S.hInit (xstar k) z m.val) *
          adamL S.ε₀ fun j => (S.φ ∘ S.hInit (xstar k) z m.val) j / rms (S.φ ∘ S.hInit (xstar k) z m.val)) *
          rms fun i => min |S.bp (S.init (xstar k) z) (m.val + 1) i /
            rms (S.bp (S.init (xstar k) z) (m.val + 1))| 1,
        aboveP_mul (aboveP_mul (aboveP_const hc) (aboveP_mul hA hF2 fun _ _ => rms_nonneg _) fun _ _ => hc.le)
          hF3 h0, ?_⟩
      filter_upwards [eventually_gt_atTop 0] with n hn z hz
      refine le_trans (le_of_eq ?_) (S.action_hid_adam hS hopt (xstar k) z m hz).2
      rw [xstar_hid_mu]
      have h1 := rpow_neg_one_mul_mul hn (rms (S.φ ∘ S.hInit (xstar k) z m.val))
      calc _ = S.c (hidL m, .mu) * ((n : ℝ) ^ (-1 : ℝ) * (n * rms (S.φ ∘ S.hInit (xstar k) z m.val))) *
            (adamL S.ε₀ fun j => (S.φ ∘ S.hInit (xstar k) z m.val) j / rms (S.φ ∘ S.hInit (xstar k) z m.val)) *
            rms fun i => min |S.bp (S.init (xstar k) z) (m.val + 1) i /
              rms (S.bp (S.init (xstar k) z) (m.val + 1))| 1 := by
            rw [h1]
            ring
        _ = _ := by ring
  obtain ⟨X, hX, h⟩ := hge
  exact aboveP_of_ge_off hX hE h

private lemma aboveP_action_out (hS : Hyp S) (hDI : DeepInit k) (hND : NonDeg k) :
    AboveP (law k d) (S.probe (xstar k) (.action (Fin.last k))) fun _ _ => 1 := by
  have hk := hS.depth
  have hc := hS.consts (Fin.last k, .mu)
  obtain ⟨hA, hKu⟩ := hDI d S hS ⟨k - 1, by omega⟩
  have hA : AboveP (law k d) (fun _ z => rms (S.φ ∘ S.hInit (xstar k) z (k - 1))) fun _ _ => 1 := hA
  have hKu : Tight (law k d) fun _ z => kurt (S.φ ∘ S.hInit (xstar k) z (k - 1)) := hKu
  have hE := (hND d S hS).2 (xstar k) fun _ _ => rfl
  have hr : ∀ {n : ℕ} (z : Par k d n → ℝ), deriv S.ℓ (S.f0 (xstar k) z) ≠ 0 →
      rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) ≠ 0 → layerRms (S.grad (S.init (xstar k) z)) (Fin.last k) ≠ 0 :=
    fun z h1 h2 => by
      rw [S.layerRms_grad_out hS]
      exact mul_ne_zero (abs_ne_zero.2 h1) h2
  have hge : ∃ X : ∀ n, (Par k d n → ℝ) → ℝ, AboveP (law k d) X (fun _ _ => 1) ∧
      ∀ᶠ n : ℕ in atTop, ∀ z, z ∉ {z | deriv S.ℓ (S.f0 (xstar k) z) = 0} →
        X n z ≤ S.probe (xstar k) (.action (Fin.last k)) n z := by
    cases hopt : S.opt with
    | sgd =>
      refine ⟨fun _ z => S.c (Fin.last k, .mu) * rms (S.φ ∘ S.hInit (xstar k) z (k - 1)),
        aboveP_mul (aboveP_const hc) hA fun _ _ => hc.le, ?_⟩
      filter_upwards [eventually_gt_atTop 0] with n hn z hz
      by_cases hu : rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) = 0
      · rw [hu, mul_zero]
        exact S.probe_action_nonneg _ _ n z
      · rw [S.action_out_sgd hS hopt _ z (hr z hz hu), xstar_last_mu hk, mul_assoc, rpow_neg_one_mul_mul hn]
    | adam =>
      have hF2 := aboveP_adamL hS.eps (v := fun n z => S.φ ∘ S.hInit (xstar k) z (k - 1))
        (tendsto_zero_of_aboveP hA) hKu
      refine ⟨fun n z => S.c (Fin.last k, .mu) * (rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) *
          adamL S.ε₀ fun j => (S.φ ∘ S.hInit (xstar k) z (k - 1)) j / rms (S.φ ∘ S.hInit (xstar k) z (k - 1))),
        aboveP_mul (aboveP_const hc) (aboveP_mul hA hF2 fun _ _ => rms_nonneg _) fun _ _ => hc.le, ?_⟩
      filter_upwards [eventually_gt_atTop 0] with n hn z hz
      by_cases hu : rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) = 0
      · rw [hu, zero_mul, mul_zero]
        exact S.probe_action_nonneg _ _ n z
      · refine le_trans (le_of_eq ?_) (S.action_out_adam hS hopt _ z (hr z hz hu)).ge
        rw [xstar_last_mu hk]
        have h1 := rpow_neg_one_mul_mul hn (rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) *
          adamL S.ε₀ fun j => (S.φ ∘ S.hInit (xstar k) z (k - 1)) j / rms (S.φ ∘ S.hInit (xstar k) z (k - 1)))
        rw [mul_assoc _ ((n : ℝ) ^ (-1 : ℝ)), mul_assoc (n : ℝ), h1]
  obtain ⟨X, hX, h⟩ := hge
  exact aboveP_of_ge_off hX hE h

/-- Every weight's local action is ≳ 1 at x*. -/
theorem aboveP_action (hS : Hyp S) (hDI : DeepInit k) (hBD : BackpropDeloc k) (hND : NonDeg k)
    (l : Fin (k + 1)) : AboveP (law k d) (S.probe (xstar k) (.action l)) fun _ _ => 1 := by
  rcases layer_cases hS.depth l with rfl | rfl | ⟨m, rfl⟩
  · exact aboveP_action_in hS hND hBD
  · exact aboveP_action_out hS hDI hND
  · exact aboveP_action_hid hS hDI hND hBD m

end Actions

/-! ### The first activation's change -/

section FirstLayer

variable {n : ℕ}

private lemma fourth_le {w : ℕ} (v : Fin w → ℝ) {C : ℝ} (h : ∀ i, |v i| ≤ C) :
    (∑ i, v i ^ 4) / w ≤ C ^ 4 := by
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · simp only [Nat.cast_zero, div_zero]
    positivity
  rw [div_le_iff₀ (Nat.cast_pos.2 hw)]
  have : ∀ i, v i ^ 4 ≤ C ^ 4 := fun i => by
    rw [← Even.pow_abs (by decide : Even 4)]
    exact pow_le_pow_left₀ (abs_nonneg _) (h i) 4
  have h := Finset.sum_le_card_nsmul Finset.univ (fun i => v i ^ 4) (C ^ 4) fun i _ => this i
  rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
  linarith

private lemma hInit_zero_star (hS : Hyp S) (z : Par k d n → ℝ) :
    S.hInit (xstar k) z 0 = fun i => S.c (0, .sigma) * ∑ a, z (.inl (i, a)) * S.x a := by
  funext i
  simp only [Setup.hInit, Setup.pre_zero, S.init_in (fun _ _ _ => rfl) hS.depth, Finset.mul_sum, mul_assoc]

/-- The input weight's step entry, with its gradient and the gradient's RMS written out. -/
private lemma step_in_eq (hS : Hyp S) (p : Coord k → ℝ) (θ : Par k d n → ℝ) (i : Fin n) (a : Fin d) :
    S.step p θ (.inl (i, a)) = -(S.c (0, .mu) * (n : ℝ) ^ p (0, .mu)) *
      S.opt.dir S.ε₀ (|deriv S.ℓ (S.out θ θ 0)| * rms (S.bp θ 0) * rms S.x)
        (deriv S.ℓ (S.out θ θ 0) * (S.bp θ 0 i * S.x a)) := by
  rw [Setup.step, show layer (.inl (i, a) : Par k d n) = 0 from rfl, S.layerRms_grad_in hS, S.grad_eq hS]
  rfl

private lemma change_zero_eq (z : Par k d n → ℝ) :
    (fun i => S.hStep (xstar k) z 0 i - S.hInit (xstar k) z 0 i) =
      fun i => ∑ a, S.step (xstar k) (S.init (xstar k) z) (.inl (i, a)) * S.x a := by
  funext i
  simp only [Setup.hStep, Setup.hInit, Setup.θ1, Setup.pre_zero, Pi.add_apply, add_mul, Finset.sum_add_distrib]
  ring

private lemma probe_action_zero (hS : Hyp S) (z : Par k d n → ℝ) :
    S.probe (xstar k) (.action 0) n z = rms fun i => S.hStep (xstar k) z 0 i - S.hInit (xstar k) z 0 i := by
  have hlt : 0 < k := hS.depth
  rw [change_zero_eq]
  simp only [Setup.probe, Setup.probeAt, Fin.val_zero, hlt, ite_true, Setup.pre_zero, add_sub_cancel_left]

private lemma abs_adamDir_le_one' {ε : ℝ} (hε : 0 ≤ ε) (g : ℝ) : |Programs.Training.adamDir ε g| ≤ 1 := by
  unfold Programs.Training.adamDir
  rw [abs_div, abs_of_nonneg (add_nonneg (abs_nonneg g) hε)]
  exact div_le_one_of_le₀ (by linarith) (add_nonneg (abs_nonneg g) hε)

/-- Adam: the input weight's step has bounded entries, so the first activation's change has a bounded fourth moment. -/
private lemma adam_row_fourth (hS : Hyp S) (hopt : S.opt = .adam) (θ : Par k d n → ℝ) :
    (∑ i, (∑ a, S.step (xstar k) θ (.inl (i, a)) * S.x a) ^ 4) / n ≤ (S.c (0, .mu) * ∑ a, |S.x a|) ^ 4 := by
  have hc := (hS.consts (0, .mu)).le
  refine fourth_le _ fun i => ?_
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun a _ => ?_
  rw [abs_mul]
  refine mul_le_mul_of_nonneg_right ?_ (abs_nonneg _)
  rw [step_in_eq S hS, hopt, xstar_zero_mu, Real.rpow_zero, mul_one, abs_mul, abs_neg, abs_of_nonneg hc]
  exact mul_le_of_le_one_right hc (abs_adamDir_le_one' (mul_nonneg hS.eps.le
    (mul_nonneg (mul_nonneg (abs_nonneg _) (rms_nonneg _)) (rms_nonneg _))) _)

/-- SGD: the input weight's step is the normalised backprop vector times a constant. -/
private lemma sgd_row_fourth (hS : Hyp S) (hopt : S.opt = .sgd) (θ : Par k d n → ℝ) :
    (∑ i, (∑ a, S.step (xstar k) θ (.inl (i, a)) * S.x a) ^ 4) / n ≤
      (S.c (0, .mu) * (d * rms S.x)) ^ 4 * kurt (S.bp θ 0) := by
  have hx := rms_pos_of_ne hS.input
  have hK : 0 ≤ (S.c (0, .mu) * (d * rms S.x)) ^ 4 * kurt (S.bp θ 0) := by
    unfold kurt
    positivity
  have hstep := step_in_eq S hS (xstar k) θ
  simp only [hopt, xstar_zero_mu, Real.rpow_zero, mul_one, Opt.dir] at hstep
  have hkurt : kurt (S.bp θ 0) = ((∑ i, S.bp θ 0 i ^ 4) / n) / rms (S.bp θ 0) ^ 4 := rfl
  generalize deriv S.ℓ (S.out θ θ 0) = ℓ' at hstep
  generalize rms (S.bp θ 0) = B at hstep hkurt
  by_cases hr : |ℓ'| * B * rms S.x = 0
  · have : ∀ i a, S.step (xstar k) θ (.inl (i, a)) = 0 := fun i a => by
      rw [hstep, hr]
      simp
    simpa [this] using hK
  have hℓ0 : ℓ' ≠ 0 := fun h => hr (by simp [h])
  have hB0 : B ≠ 0 := fun h => hr (by simp [h])
  have hℓ1 : |ℓ'| ≠ 0 := abs_ne_zero.2 hℓ0
  have hΔ : ∀ i, ∑ a, S.step (xstar k) θ (.inl (i, a)) * S.x a =
      -S.c (0, .mu) * (ℓ' / |ℓ'|) * (d * rms S.x) * (S.bp θ 0 i / B) := fun i => by
    simp only [hstep]
    have : ∑ a, -S.c (0, .mu) * (ℓ' * (S.bp θ 0 i * S.x a) / (|ℓ'| * B * rms S.x)) * S.x a =
        -S.c (0, .mu) * (ℓ' * S.bp θ 0 i / (|ℓ'| * B * rms S.x)) * ∑ a, S.x a ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun a _ => by ring
    rw [this, sum_sq_eq_rms]
    field_simp
  have h4 : ∀ i, (∑ a, S.step (xstar k) θ (.inl (i, a)) * S.x a) ^ 4 =
      (S.c (0, .mu) * (d * rms S.x)) ^ 4 * (S.bp θ 0 i ^ 4 / B ^ 4) := fun i => by
    rw [hΔ i]
    have : (ℓ' / |ℓ'|) ^ 4 = 1 := by
      rw [div_pow, Even.pow_abs (by decide : Even 4)]
      exact div_self (pow_ne_zero 4 hℓ0)
    calc _ = (S.c (0, .mu) * (d * rms S.x)) ^ 4 * (ℓ' / |ℓ'|) ^ 4 * (S.bp θ 0 i / B) ^ 4 := by ring
      _ = _ := by rw [this, mul_one, div_pow]
  simp only [h4, ← Finset.mul_sum, ← Finset.sum_div, hkurt]
  exact le_of_eq (by ring)

/-- The first activation changes by Θ(1): `rms_dphi_ge` with the W_in action as `rms Δ`; `h_0`'s fourth moment is
    bounded by the input rows, `Δ`'s by the step's bounded entries (Adam) or `BackpropDeloc` (SGD). -/
theorem change_act0_lower (hS : Hyp S) (hDI : DeepInit k) (hBD : BackpropDeloc k) (hND : NonDeg k) :
    AboveP (law k d) (fun _ z => rms fun i => S.φ (S.hStep (xstar k) z 0 i) - S.φ (S.hInit (xstar k) z 0 i))
      (fun _ _ => 1) := by
  have hk := hS.depth
  have hΔ : AboveP (law k d) (fun _ z => rms fun i => S.hStep (xstar k) z 0 i - S.hInit (xstar k) z 0 i)
      fun _ _ => 1 := by
    have e : S.probe (xstar k) (.action 0) = fun _ z => rms fun i =>
        S.hStep (xstar k) z 0 i - S.hInit (xstar k) z 0 i :=
      funext fun _ => funext fun z => probe_action_zero S hS z
    simpa only [e] using aboveP_action hS hDI hBD hND 0
  have hh : Tight (law k d) fun n z => (∑ i, S.hInit (xstar k) z 0 i ^ 4) / n := by
    refine ((tight_fourth_in (k := k) S.x).const_mul (pow_nonneg (hS.consts (0, .sigma)).le 4)).mono
      (Eventually.of_forall fun n z => le_of_eq ?_)
    rw [hInit_zero_star S hS z]
    simp only [mul_pow, ← Finset.mul_sum]
    ring
  have hD : Tight (law k d) fun n z => (∑ i, (S.hStep (xstar k) z 0 i - S.hInit (xstar k) z 0 i) ^ 4) / n := by
    cases hopt : S.opt with
    | sgd =>
      refine ((hBD d S hS ⟨0, hk⟩ (xstar k) fun _ _ => rfl).const_mul
        (a := (S.c (0, .mu) * (d * rms S.x)) ^ 4)
        (pow_nonneg (mul_nonneg (hS.consts (0, .mu)).le (mul_nonneg (Nat.cast_nonneg d) (rms_nonneg _))) 4)).mono
        (Eventually.of_forall fun n z => ?_)
      simpa only [← congrFun (change_zero_eq S z)] using sgd_row_fourth S hS hopt (S.init (xstar k) z)
    | adam =>
      refine (tight_const ((S.c (0, .mu) * ∑ a, |S.x a|) ^ 4)).mono (Eventually.of_forall fun n z => ?_)
      simpa only [← congrFun (change_zero_eq S z)] using adam_row_fourth S hS hopt (S.init (xstar k) z)
  have := aboveP_dphi (h := fun _ z => S.hInit (xstar k) z 0)
    (Δ := fun _ z i => S.hStep (xstar k) z 0 i - S.hInit (xstar k) z 0 i) hS.mono hS.smooth.continuous hΔ hh hD
  simpa only [add_sub_cancel] using this

end FirstLayer

theorem maximal_xstar (hS : Hyp S) (hDI : DeepInit k) (hBD : BackpropDeloc k) (hND : NonDeg k) :
    S.Maximal (xstar k) := fun l =>
  ⟨stable_xstar S hS (.action l), by simpa using aboveP_action hS hDI hBD hND l⟩

/-! ### The desiderata at x* -/

private lemma probe_change_out (p : Coord k → ℝ) {n : ℕ} (z : Par k d n → ℝ) :
    S.probe p (.change .out) n z = |S.f1 p z - S.f0 p z| := by
  show rms (fun i : Fin 1 => S.out (S.θ1 p z) (S.θ1 p z) i - S.out (S.init p z) (S.init p z) i) = _
  rw [rms_fin_one]
  rfl

theorem desired_xstar (hS : Hyp S) (hF : DeepFacts k) : S.Desired (xstar k) := by
  obtain ⟨hDI, -, hBD, hND, -, hCL, hOC⟩ := hF
  obtain ⟨L, hL⟩ := hS.lip
  have hact : ∀ m : Fin k, AboveP (law k d) (fun _ z => rms fun i =>
      S.φ (S.hStep (xstar k) z m i) - S.φ (S.hInit (xstar k) z m i)) fun _ _ => 1 := fun m => by
    rcases Nat.eq_zero_or_pos m.val with h0 | h0
    · simp only [h0]
      exact change_act0_lower S hS hDI hBD hND
    · exact hCL d S hS m h0
  have hpre : ∀ m : Fin k, AboveP (law k d) (fun _ z => rms fun i =>
      S.hStep (xstar k) z m i - S.hInit (xstar k) z m i) fun _ _ => 1 := fun m =>
    aboveP_of_le (L := L) L.2
      (fun n z => S.rms_phi_sub_le hL (S.hStep (xstar k) z m) (S.hInit (xstar k) z m)) (hact m)
  refine ⟨fun t => aboveP_min_one ?_, fun l => aboveP_min_one (aboveP_action hS hDI hBD hND l),
    fun _ m => aboveP_of_le (L := 1) zero_le_one (fun n z => ?_) (hpre m)⟩
  · rcases t with m | m | _
    · exact hpre m
    · exact hact m
    · have e : S.probe (xstar k) (.change .out) = fun _ z => |S.f1 (xstar k) z - S.f0 (xstar k) z| :=
        funext fun _ => funext fun z => probe_change_out S _ z
      rw [e]
      exact hOC d S hS
  · rw [one_mul]
    exact le_max_right _ _

/-! ### The gradient RMS at x* -/

private lemma gradExp_ne_last {l : Fin (k + 1)} (h : l ≠ Fin.last k) : gradExp k l = -1 := by
  simp [gradExp, gradExpQ, h]

private lemma zero_ne_last (hk : 1 ≤ k) : (0 : Fin (k + 1)) ≠ Fin.last k := by
  simp [Fin.ext_iff]
  omega

private lemma gradExp_last : gradExp k (Fin.last k) = 0 := by
  simp [gradExp, gradExpQ]

private lemma cvP_dloss (hS : Hyp S) :
    CvP (law k d) (fun _ z => deriv S.ℓ (S.f0 (xstar k) z)) (deriv S.ℓ 0) :=
  (f0_cvP S hS).comp (deriv S.ℓ) (hS.loss.continuous_deriv le_rfl).continuousAt

theorem gradRms_xstar (hS : Hyp S) (hDI : DeepInit k) (hBI : BackpropInit k) :
    ∀ l, ThetaP (law k d) (S.gradRms (xstar k) l) (gradExp k l) := by
  have hk := hS.depth
  obtain ⟨L, hL⟩ := hS.lip
  have hx := rms_pos_of_ne hS.input
  have hAt : Tight (law k d) fun _ z => |deriv S.ℓ (S.f0 (xstar k) z)| :=
    tight_of_cvP ((cvP_dloss S hS).comp abs continuous_abs.continuousAt)
  have hAa : AboveP (law k d) (fun _ z => |deriv S.ℓ (S.f0 (xstar k) z)|) fun _ _ => 1 :=
    aboveP_abs_of_cvP hS.loss0 (cvP_dloss S hS)
  have hn0 : ∀ (n : ℕ) (a : ℝ), 0 ≤ a → 0 ≤ (n : ℝ) * a := fun n a ha => mul_nonneg (Nat.cast_nonneg n) ha
  intro l
  rcases layer_cases hk l with rfl | rfl | ⟨m, rfl⟩
  · have hbpT := bigOP_zero_iff.1 (bigOP_bp S hS 0)
    have hbpA : AboveP (law k d) (fun n z => n * rms (S.bp (S.init (xstar k) z) 0)) fun _ _ => 1 :=
      hBI d S hS ⟨0, hk⟩
    refine thetaP_of (Tight.mul (Tight.mul hAt hbpT fun n z => hn0 n _ (rms_nonneg _)) (tight_const (rms S.x))
      fun _ _ => rms_nonneg _) (aboveP_mul (aboveP_mul hAa hbpA fun _ _ => abs_nonneg _) (aboveP_const hx)
      fun n z => mul_nonneg (abs_nonneg _) (hn0 n _ (rms_nonneg _))) ?_
    filter_upwards [eventually_gt_atTop 0] with n hn z
    have hn' : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
    show layerRms (S.grad (S.init (xstar k) z)) 0 = _
    rw [S.layerRms_grad_in hS, gradExp_ne_last (zero_ne_last hk),
      Real.rpow_neg_one]
    simp only [Setup.f0]
    field_simp
  · obtain ⟨hDA, -⟩ := hDI d S hS ⟨k - 1, by omega⟩
    have hDA : AboveP (law k d) (fun _ z => rms (S.φ ∘ S.hInit (xstar k) z (k - 1))) fun _ _ => 1 := hDA
    have hDT : Tight (law k d) fun _ z => rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) :=
      ((bigOP_zero_iff.1 (bigOP_hInit S hS (k - 1))).const_mul L.2).mono
        (Eventually.of_forall fun n z => S.rms_phi_le hS hL _)
    refine thetaP_of (Tight.mul hAt hDT fun _ _ => rms_nonneg _) (aboveP_mul hAa hDA fun _ _ => abs_nonneg _) ?_
    refine Eventually.of_forall fun n z => ?_
    show layerRms (S.grad (S.init (xstar k) z)) (Fin.last k) = _
    rw [S.layerRms_grad_out hS, gradExp_last, Real.rpow_zero, one_mul]
    rfl
  · have hm := m.isLt
    have hbpT := bigOP_zero_iff.1 (bigOP_bp S hS (m.val + 1))
    have hbpA : AboveP (law k d) (fun n z => n * rms (S.bp (S.init (xstar k) z) (m.val + 1))) fun _ _ => 1 :=
      hBI d S hS ⟨m.val + 1, by omega⟩
    obtain ⟨hDA, -⟩ := hDI d S hS ⟨m.val, by omega⟩
    have hDA : AboveP (law k d) (fun _ z => rms (S.φ ∘ S.hInit (xstar k) z m.val)) fun _ _ => 1 := hDA
    have hDT : Tight (law k d) fun _ z => rms (S.φ ∘ S.hInit (xstar k) z m.val) :=
      ((bigOP_zero_iff.1 (bigOP_hInit S hS m.val)).const_mul L.2).mono
        (Eventually.of_forall fun n z => S.rms_phi_le hS hL _)
    refine thetaP_of (Tight.mul (Tight.mul hAt hbpT fun n z => hn0 n _ (rms_nonneg _)) hDT
      fun _ _ => rms_nonneg _) (aboveP_mul (aboveP_mul hAa hbpA fun _ _ => abs_nonneg _) hDA
      fun n z => mul_nonneg (abs_nonneg _) (hn0 n _ (rms_nonneg _))) ?_
    filter_upwards [eventually_gt_atTop 0] with n hn z
    have hn' : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
    show layerRms (S.grad (S.init (xstar k) z)) (hidL m) = _
    rw [S.layerRms_grad_hid hS, gradExp_ne_last (hidL_ne_last' m), Real.rpow_neg_one]
    simp only [Setup.f0, Setup.hInit]
    field_simp

/-! ### Assembly -/

/-- Stage 1 at depth `k`, from the deep facts: x* is stable and desired, lexicographically maximal by `reject`,
    maximal, and its gradient RMS has the engine's exponents. -/
theorem stage1_of (k : ℕ) (hF : DeepFacts k) : Stage1At k := by
  intro d S hS
  obtain ⟨hDI, hBI, hBD, hND, -⟩ := id hF
  have hmem : xstar k ∈ S.SemS := ⟨stable_xstar S hS, desired_xstar S hS hF⟩
  obtain ⟨hLs, hLb⟩ := lexMax_of_reject (A := S.SemS) (B := {p | S.Stable p}) (fun p hp => hp.1) hmem
    (reject S hS hF)
  exact ⟨And.intro (maximal_xstar S hS hDI hBD hND) hLs, hLb, gradRms_xstar S hS hDI hBI⟩

end TensorEngine.Soundness
