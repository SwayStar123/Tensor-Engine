/- The network at every ε_norm ≥ 0, in particular ε_norm = 0, through clipped programs.

   At ε_norm = 0 the norm's scale 1/sqrt(μ) is not Lipschitz at μ = 0, so the network's own program is not a valid
   NETSOR⊤+ program. The clipped program `clip c δ` (scale 1/sqrt(max μ δ + ε_norm), Lipschitz for δ > 0,
   `reg_clip`) has the executed scale wherever its moments μ_t are ≥ δ (`scaleOK_clip`), and there the network is
   its program (`toIR_run`, with `ScaleOK` at the states of the run). What the transfer needs is a lower bound on the
   moments uniform in δ; a sufficient proof device is act bounded away from 0 on a half-line: Adam moves h1_t at most
   R from the Gaussian h1_0 (`h1_sub_le`: Adam's updates are bounded), so every moment is at least the average of a
   ramp φ(±h1_0) ≤ act(h1_t)² (`ramp_le_aa`), which converges to I = E φ(±ξ₀) > 0 for every clip. For every δ ≤ I/2,
   P(some μ_t < δ) → 0 and the network's output and degree-1 averages converge to the limit of `clip c δ`, whose
   moments μ*_t ≥ I exceed δ (`norm_adam_eps0_limit`). -/
import TensorEngine.Proofs.NormAdam.Tanh

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits InProb Stab

/-! ### The clipped program -/

/-- The clipped program of the network c: scale 1/sqrt(max μ δ + ε_norm). -/
def clip (c : NormAdam.Cfg) (δ : ℝ) : Cfg := ⟨c, fun m => NormNet.sN (c.εNorm + δ) (m - δ)⟩

variable {c : NormAdam.Cfg} {δ : ℝ}

lemma reg_clip (hc : AdamMlp.RegA c.adam) (hε : 0 ≤ c.εNorm) (hδ : 0 < δ) : RegA (clip c δ) := by
  obtain ⟨L, hL, hlip⟩ := NormNet.sN_lip (add_pos_of_nonneg_of_pos hε hδ)
  exact ⟨hc.act, hc.dl, hc.β₂pos, hc.β₂lt, hc.εpos,
    ⟨L, hL, fun x y => by
      show |NormNet.sN _ (x - δ) - NormNet.sN _ (y - δ)| ≤ L * |x - y|
      simpa only [sub_sub_sub_cancel_right] using hlip (x - δ) (y - δ)⟩,
    fun _ => sN_pos (add_pos_of_nonneg_of_pos hε hδ) _⟩

/-- At a moment μ ≥ δ the clipped scale is the executed 1/sqrt(μ + ε_norm). -/
lemma clip_scale {m : ℝ} (hm : δ ≤ m) : (clip c δ).scale m = 1 / Real.sqrt (m + c.εNorm) := by
  show NormNet.sN (c.εNorm + δ) (m - δ) = _
  rw [NormNet.sN_of_nonneg _ (sub_nonneg.2 hm), show m - δ + (c.εNorm + δ) = m + c.εNorm by ring]

/-- At a state whose executed moment is ≥ δ, the clipped scale is the executed one. -/
lemma scaleOK_clip {n : ℕ} {S : Net n} (h : δ ≤ Ops.meanSquare n (NormAdam.actN c S)) :
    AsNet.ScaleOK (clip c δ) S := clip_scale h

/-! ### A lower bound on the moments -/

/-- Adam moves h1 a bounded distance: |h1_t − h1_0| ≤ R (t ≤ T) for every program of the network c and every
    row. -/
lemma h1_sub_le (hc : AdamMlp.RegA c.adam) (T : ℕ) :
    ∃ R, ∀ p : Cfg, p.toCfg = c → ∀ t ≤ T, ∀ u z, |h1 p u z t - u 0| ≤ R := by
  choose B hB0 hB using fun t => AdamMlp.Uf_bound hc t
  refine ⟨|c.η| * ∑ t ∈ range (T + 1), B t, fun p hp t ht u z => ?_⟩
  subst hp
  rw [h1_eq_Uf, sub_sub_cancel_left, abs_neg, abs_mul]
  exact mul_le_mul_of_nonneg_left ((hB t _).trans
    (single_le_sum (fun s _ => hB0 s) (mem_range.2 (Nat.lt_succ_of_le ht)))) (abs_nonneg _)

/-- The ramp m² min(1, max(0, x − a)): 0 up to a, m² from a + 1 on. -/
def ramp (m a x : ℝ) : ℝ := m ^ 2 * min 1 (max 0 (x - a))

variable {m a s : ℝ}

lemma ramp_nonneg (x : ℝ) : 0 ≤ ramp m a x :=
  mul_nonneg (sq_nonneg m) (le_min zero_le_one (le_max_left _ _))

lemma ramp_le (x : ℝ) : ramp m a x ≤ m ^ 2 :=
  mul_le_of_le_one_right (sq_nonneg m) (min_le_left _ _)

lemma ramp_lip (x y : ℝ) : |ramp m a x - ramp m a y| ≤ m ^ 2 * |x - y| := by
  rw [ramp, ramp, ← mul_sub, abs_mul, abs_of_nonneg (sq_nonneg m)]
  refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg m)
  refine (abs_min_sub_min_le_max _ _ _ _).trans ?_
  rw [sub_self, abs_zero, max_eq_right (abs_nonneg _)]
  refine (abs_max_sub_max_le_max _ _ _ _).trans ?_
  rw [sub_self, abs_zero, max_eq_right (abs_nonneg _), sub_sub_sub_cancel_right]

lemma ramp_continuous (m a : ℝ) : Continuous (ramp m a) :=
  continuous_const.mul (continuous_const.min (continuous_const.max (continuous_id.sub continuous_const)))

/-- The ramp of the sign-s coordinate, s = ±1. -/
lemma ramp_pl (m a : ℝ) (hs : |s| = 1) : PseudoLipschitz (fun v : Fin 1 → ℝ => ramp m a (s * v 0)) (m ^ 2) 1 :=
  fun u u' => by
    have h1 : |s * u 0 - s * u' 0| ≤ ‖u - u'‖ := by
      rw [← mul_sub, abs_mul, hs, one_mul]
      simpa using norm_le_pi_norm (u - u') 0
    have h2 : 1 ≤ (1 + ‖u‖ + ‖u'‖) ^ 1 := by rw [pow_one]; linarith [norm_nonneg u, norm_nonneg u']
    calc |ramp m a (s * u 0) - ramp m a (s * u' 0)| ≤ m ^ 2 * |s * u 0 - s * u' 0| := ramp_lip _ _
      _ ≤ m ^ 2 * ‖u - u'‖ := mul_le_mul_of_nonneg_left h1 (sq_nonneg m)
      _ ≤ m ^ 2 * (1 + ‖u‖ + ‖u'‖) ^ 1 * ‖u - u'‖ := by
          nlinarith [mul_nonneg (sq_nonneg m) (norm_nonneg (u - u'))]

lemma ramp_integral_pos (hm : 0 < m) (hs : |s| = 1) {k : ℕ} (j : Fin k) :
    0 < ∫ ξ, ramp m a (s * ξ j) ∂(stdPi k) := by
  have := isOpenPosMeasure_stdPi k
  have hss : s * s = 1 := by rw [← sq, ← sq_abs, hs, one_pow]
  have hcont : Continuous fun ξ : Fin k → ℝ => ramp m a (s * ξ j) :=
    (ramp_continuous m a).comp (continuous_const.mul (continuous_apply j))
  refine integral_pos_of_integrable_nonneg_nonzero (x := fun _ => s * (a + 1)) hcont
    (Integrable.of_bound hcont.aestronglyMeasurable (m ^ 2) (ae_of_all _ fun ξ => ?_)) (fun ξ => ramp_nonneg _) ?_
  · rw [Real.norm_eq_abs, abs_of_nonneg (ramp_nonneg _)]
    exact ramp_le _
  · simp only [← mul_assoc, hss, one_mul, ramp, add_sub_cancel_left, max_eq_right zero_le_one, min_self, mul_one]
    exact pow_ne_zero 2 hm.ne'

/-- If |act y| ≥ m whenever s y ≥ y₀ (s = ±1) and h1 moves at most R, the ramp at a = y₀ + R of s h1_0 is below
    act(h1_t)². -/
lemma ramp_le_aa {p : Cfg} {y₀ R : ℝ} (hs : |s| = 1) (hy : ∀ y, y₀ ≤ s * y → m ≤ |p.act y|) (hm : 0 ≤ m)
    {t : ℕ} {u z : ℕ → ℝ} (hR : |h1 p u z t - u 0| ≤ R) : ramp m (y₀ + R) (s * u 0) ≤ aa p u z t ^ 2 := by
  by_cases hu : s * u 0 ≤ y₀ + R
  · rw [ramp, max_eq_left (by linarith), min_eq_right zero_le_one, mul_zero]
    exact sq_nonneg _
  · have hsR : |s * h1 p u z t - s * u 0| ≤ R := by rwa [← mul_sub, abs_mul, hs, one_mul]
    have hh : y₀ ≤ s * h1 p u z t := by linarith [neg_abs_le (s * h1 p u z t - s * u 0)]
    refine (ramp_le _).trans ?_
    rw [aa, ← sq_abs (p.act _)]
    exact pow_le_pow_left₀ hm (hy _ hh) 2

lemma trainQ_h1_zero (p : Cfg) (u z : ℕ → ℝ) : trainQ p 0 0 u z = u 0 := by
  simp [trainQ, h1_zero]

/-- Whatever the arrays, the ramp of s h1_0 of the net's run is below act(h1_t)² at every neuron. -/
lemma ramp_le_progQ {p : Cfg} {e : NonSmooth.PExpr 1} {y₀ R m s : ℝ} {T t n : ℕ}
    (hde : ∀ x, e.eval ![x] = p.dact x) (hs : |s| = 1) (hy : ∀ y, y₀ ≤ s * y → m ≤ |p.act y|) (hm : 0 ≤ m)
    (hR : ∀ u z, |h1 p u z t - u 0| ≤ R) (ht : t ≤ T) (Ws : Idx (K T + 1) n → ℝ) (i : Fin n) :
    ramp m (y₀ + R) (s * AsNet.progQ p e T Ws 0 0 i) ≤ p.act (AsNet.progQ p e T Ws 0 t i) ^ 2 := by
  obtain ⟨Ws, rfl⟩ := AdamNet.Net.exists_embedArr (AsNet.K_eq (c := p) (e := e) T) Ws
  rw [AsNet.progQ_res hde (Nat.zero_le T), AsNet.progQ_res hde ht, trainQ_h1_zero]
  exact ramp_le_aa hs hy hm (hR _ _)

/-! ### The limit at ε_norm ≥ 0 -/

/-- The conclusion of the limit at ε_norm ≥ 0 for the floor δ: δ lies below every limit moment μ*_t of `clip c δ`
    (t ≤ T), the network's moments are all ≥ δ with probability → 1, and the output and every degree-1
    pseudo-Lipschitz average of the trained quantities converge in probability to the limit of `clip c δ`. -/
def Eps0Limit (c : NormAdam.Cfg) (T : ℕ) (δ : ℝ) : Prop :=
  (∀ t ≤ T, ∀ ξ, δ < zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ (5 * t) ∧
    zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ (5 * t)
      = ∫ ξ', aa (clip c δ) (uStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ')
        (zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ') t ^ 2 ∂(stdPi (K T))) ∧
  Tendsto (fun n => matsLaw (K T + 1) n
    {Ws | ∃ t ≤ T, Ops.meanSquare n (NormAdam.actN c (run c (init c T Ws) t)) < δ}) atTop (𝓝 0) ∧
  (∀ t ≤ T, CvP (matsLaw (K T + 1)) (fun _ Ws => NormAdam.outN c (run c (init c T Ws) t))
    (∫ ξ, vv (clip c δ) (uStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ)
        (zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ) t
      * c.act (h2 (clip c δ) (uStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ)
        (zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ) t) ∂(stdPi (K T)))) ∧
  (∀ {D : ℕ} (sel : Fin D → Fin 6 × ℕ), (∀ d, (sel d).2 ≤ T) →
    ∀ {f : (Fin D → ℝ) → ℝ} {L : ℝ}, PseudoLipschitz f L 1 →
    CvP (matsLaw (K T + 1)) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ (clip c δ) (sel d).1 (sel d).2
        (uStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ)
        (zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ)) ∂(stdPi (K T))))

/-- **The network's limit at ε_norm ≥ 0 (in particular ε_norm = 0).** For a network whose Adam part is regular
    (act' a bounded Lipschitz piecewise expression e), ε_norm ≥ 0 and act bounded away from 0 on a half-line, if e
    has no atom along the limit pre-activations of the clipped programs `clip c δ`, δ ∈ (0, δ₁], there is
    δ₀ > 0 such that for every floor δ ∈ (0, δ₀]: δ lies below every limit moment μ*_t = E[act(h1*_t)²] (t ≤ T)
    that the limit of `clip c δ` reads, the network's moments ms(act(h1_t)) (t ≤ T) are all ≥ δ with probability
    → 1, and the executed output and every degree-1 pseudo-Lipschitz average of the trained quantities after t ≤ T
    executed Adam steps converge in probability to the limit of `clip c δ`. -/
theorem norm_adam_pw_eps0_limit {e : NonSmooth.PExpr 1} (hc : AdamMlp.RegA c.adam)
    (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (he : e.LipWF) (hde : ∀ x, e.eval ![x] = c.dact x) (hε : 0 ≤ c.εNorm)
    (hact : ∃ y₀ m, 0 < m ∧ ((∀ y, y₀ ≤ y → m ≤ |c.act y|) ∨ ∀ y, y ≤ y₀ → m ≤ |c.act y|)) (T : ℕ)
    (hk : ∃ δ₁, 0 < δ₁ ∧ ∀ δ, 0 < δ → δ ≤ δ₁ →
      KinkFree (clip c δ) T e (Fstar (clip c δ) T) (Gstar (clip c δ) T)) :
    ∃ δ₀, 0 < δ₀ ∧ ∀ δ, 0 < δ → δ ≤ δ₀ → Eps0Limit c T δ := by
  obtain ⟨δ₁, hδ₁, hkf⟩ := hk
  obtain ⟨y₁, m, hm, hy₁⟩ := hact
  obtain ⟨y₀, s, hs, hy⟩ : ∃ y₀ s, |s| = 1 ∧ ∀ y, y₀ ≤ s * y → m ≤ |c.act y| := by
    rcases hy₁ with h | h
    · exact ⟨y₁, 1, abs_one, fun y hy => h y (by linarith)⟩
    · exact ⟨-y₁, -1, by simp, fun y hy => h y (by linarith)⟩
  obtain ⟨R, hR⟩ := h1_sub_le hc T
  have hK : 0 < K T := by
    unfold K
    omega
  set I := ∫ ξ, ramp m (y₀ + R) (s * ξ ⟨0, hK⟩) ∂(stdPi (K T)) with hIdef
  have hI : 0 < I := ramp_integral_pos hm hs _
  refine ⟨min (I / 2) δ₁, lt_min (half_pos hI) hδ₁, fun δ hδ hδm => ?_⟩
  have hδI : δ ≤ I / 2 := hδm.trans (min_le_left _ _)
  unfold Eps0Limit
  set p := clip c δ with hp
  have hpc : p.toCfg = c := rfl
  have hreg : RegA p := reg_clip hc hε hδ
  have hkδ := hkf δ hδ (hδm.trans (min_le_right _ _))
  -- the ramp average of ±h1_0 converges to I and bounds every moment μ_t from below
  have hY : CvP (matsLaw (K T + 1))
      (fun n Ws => (∑ i, ramp m (y₀ + R) (s * AsNet.progQ p e T Ws 0 0 i)) / n) I := by
    have h := AsNet.prog_pw_avg_limit hreg hb he hde hkδ (D := 1) (fun _ => (0, 0))
      (fun _ => Nat.zero_le T) (ramp_pl m (y₀ + R) hs)
    simp only [trainQ_h1_zero] at h
    have hu : ∀ ξ, uStar p T (Fstar p T) (Gstar p T) ξ 0 = ξ ⟨0, hK⟩ := fun ξ =>
      piv_row_first p T (Fstar p T) (Gstar p T) (show 0 < 3 by omega) hK ξ
    simp only [hu] at h
    exact h
  have hge : ∀ t ≤ T, ∀ n (Ws : Idx (K T + 1) n → ℝ),
      (∑ i, ramp m (y₀ + R) (s * AsNet.progQ p e T Ws 0 0 i)) / n
        ≤ (∑ i, p.act (AsNet.progQ p e T Ws 0 t i) ^ 2) / n := fun t ht n Ws =>
    div_le_div_of_nonneg_right
      (sum_le_sum fun i _ => ramp_le_progQ hde hs hy hm.le (fun u z => hR p rfl t ht u z) ht Ws i) (Nat.cast_nonneg n)
  -- the first executed moment below δ is the program's, hence above the ramp average
  have hsub : ∀ n (Ws : Idx (K T + 1) n → ℝ),
      (∃ t ≤ T, Ops.meanSquare n (NormAdam.actN c (run c (init c T Ws) t)) < δ) →
      (∑ i, ramp m (y₀ + R) (s * AsNet.progQ p e T Ws 0 0 i)) / n < δ := fun n Ws hex => by
    classical
    obtain ⟨ht0, hlt⟩ := Nat.find_spec hex
    have hsc : ∀ s < Nat.find hex, AsNet.ScaleOK p (run p.toCfg (init p.toCfg T Ws) s) := fun s hs' =>
      scaleOK_clip (not_lt.1 fun h => Nat.find_min hex hs' ⟨by omega, h⟩)
    have hmu : Ops.meanSquare n (NormAdam.actN c (run c (init c T Ws) (Nat.find hex)))
        = (∑ i, p.act (AsNet.progQ p e T Ws 0 (Nat.find hex) i) ^ 2) / n := by
      rw [Ops.meanSquare_eq]
      refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
      rw [← AsNet.netH1_prog hde Ws _ hsc i]
      rfl
    exact (hge _ ht0 n Ws).trans_lt (hmu ▸ hlt)
  have hbad : Tendsto (fun n => matsLaw (K T + 1) n
      {Ws | ∃ t ≤ T, Ops.meanSquare n (NormAdam.actN c (run c (init c T Ws) t)) < δ}) atTop (𝓝 0) :=
    tendsto_measure_zero_of_subset' (fun n Ws hw => by
      have h := hsub n Ws hw
      show I / 2 ≤ |(∑ i, ramp m (y₀ + R) (s * AsNet.progQ p e T Ws 0 0 i)) / n - I|
      rw [abs_sub_comm]
      exact (by linarith : I / 2 ≤ I - (∑ i, ramp m (y₀ + R) (s * AsNet.progQ p e T Ws 0 0 i)) / n).trans
        (le_abs_self _)) (hY _ (half_pos hI))
  -- off the bad set the network is the clipped program
  have hgood : ∀ n (Ws : Idx (K T + 1) n → ℝ),
      Ws ∉ {Ws | ∃ t ≤ T, Ops.meanSquare n (NormAdam.actN c (run c (init c T Ws) t)) < δ} →
      ∀ t ≤ T, ∀ s ≤ t, AsNet.ScaleOK p (run p.toCfg (init p.toCfg T Ws) s) := fun n Ws hWs t ht s hst =>
    scaleOK_clip (not_lt.1 fun h => hWs ⟨s, hst.trans ht, h⟩)
  refine ⟨fun t ht ξ => ?_, hbad, fun t ht => ?_, fun sel hsel f L hf => ?_⟩
  · have hz : zStar p T (Fstar p T) (Gstar p T) ξ (5 * t) = mStar p T (Fstar p T) (Gstar p T) (muI t) :=
      idealZ_mu _ _ _ _ t
    have hle := CvP.le hY (AsNet.prog_mu_limit hreg hb he hde hkδ ht) (hge t ht)
    rw [hz]
    exact ⟨by linarith, AsNet.mStar_mu hreg hb he hde ht⟩
  · exact Rate.CvI.congr_off Rate.rateClosed_probRate hbad
      (fun n Ws hWs => outN_prog hde Ws t (hgood n Ws hWs t ht)) (AsNet.prog_pw_out_limit hreg hb he hde hkδ ht)
  · refine Rate.CvI.congr_off Rate.rateClosed_probRate hbad (fun n Ws hWs => ?_)
      (AsNet.prog_pw_avg_limit hreg hb he hde hkδ sel hsel hf)
    congr 1
    exact sum_congr rfl fun i _ => congrArg f (funext fun d =>
      netQ_prog hde Ws _ _ i (hgood n Ws hWs _ (hsel d)))

/-- **The network's limit at ε_norm ≥ 0 for a Lipschitz act'** (the step-free expression, no kink): the instance of
    `norm_adam_pw_eps0_limit` with no atom condition. -/
theorem norm_adam_eps0_limit (hc : AdamMlp.RegA c.adam) (hb : ∃ B, ∀ x, |c.dact x| ≤ B) (hd : Lip c.dact)
    (hε : 0 ≤ c.εNorm)
    (hact : ∃ y₀ m, 0 < m ∧ ((∀ y, y₀ ≤ y → m ≤ |c.act y|) ∨ ∀ y, y ≤ y₀ → m ≤ |c.act y|)) (T : ℕ) :
    ∃ δ₀, 0 < δ₀ ∧ ∀ δ, 0 < δ → δ ≤ δ₀ → Eps0Limit c T δ :=
  norm_adam_pw_eps0_limit hc hb (AdamMlp.lipWF_fnE hd) (fun _ => rfl) hε hact T
    ⟨1, one_pos, fun _ _ _ => kinkFree_fnE _ _⟩

/-- tanh with the logistic loss meets the hypotheses of `norm_adam_eps0_limit` under hyperparameter ranges. -/
lemma tanh_eps0_hyps {η β₁ β₂ εA εN γ ηG : ℝ} (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hεA : 0 < εA) :
    AdamMlp.Reg (tanhCfg η β₁ β₂ εA εN γ ηG).adam ∧
      ∃ y₀ m, 0 < m ∧ ((∀ y, y₀ ≤ y → m ≤ |(tanhCfg η β₁ β₂ εA εN γ ηG).act y|) ∨
        ∀ y, y ≤ y₀ → m ≤ |(tanhCfg η β₁ β₂ εA εN γ ηG).act y|) :=
  ⟨AdamMlp.reg_tanhCfg hβ₂ hβ₂' hεA, 1, 1 / 2, by norm_num, Or.inl fun y hy =>
    ActLower.half_le_abs_tanh (hy.trans (le_abs_self y))⟩

end TensorEngine.Programs.NormAdamExec
