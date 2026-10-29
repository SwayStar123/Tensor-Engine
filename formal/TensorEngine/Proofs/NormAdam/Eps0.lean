/- The network at every ε_norm ≥ 0, in particular ε_norm = 0, through a clipped program.

   At ε_norm = 0 the norm's scale 1/sqrt(μ) is not Lipschitz at μ = 0, so the network's own program is not a valid
   NETSOR⊤+ program. The clipped program `clip c δ` (scale 1/sqrt(max μ δ + ε_norm), Lipschitz for δ > 0,
   `reg_clip`) has the executed scale wherever its moments μ_t are ≥ δ (`scaleOK_clip`), and there the network is
   its program (`run_identity`). If act is bounded away from 0 on a half-line [y₀, ∞), Adam moves h1_t at most R
   from the Gaussian h1_0 (`h1_sub_le`: Adam's updates are bounded), so every moment is at least the average of a
   ramp φ(h1_0) ≤ act(h1_t)² (`ramp_le_aa`), which converges to E φ(ξ₀) > 0 for every clip. With δ half of it,
   P(some μ_t < δ) → 0 and the network's output and degree-1 averages converge to the clipped program's limit, whose
   moments exceed δ (`norm_adam_eps0_limit`). -/
import TensorEngine.Proofs.ActLower.Pointwise
import TensorEngine.Proofs.NormAdam.Limit
import TensorEngine.Proofs.NormAdam.Pivots

open MeasureTheory ProbabilityTheory Filter Finset Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX Limits InProb Stab

/-! ### Limits in probability -/

section InProb

variable {M : ℕ}

/-- Variables that agree off events of vanishing probability have the same limit in probability. -/
lemma toConst_of_eq_off {X X' : RV M} {L : ℝ} {B : (n : ℕ) → Set (Idx M n → ℝ)} (h : ToConst X' L)
    (hB : Tendsto (fun n => matsLaw M n (B n)) atTop (𝓝 0)) (hX : ∀ n Ws, Ws ∉ B n → X n Ws = X' n Ws) :
    ToConst X L :=
  ToConst.of_toZero h fun ε hε => tendsto_measure_zero_of_subset' (fun n Ws hw => by
    by_contra hb
    have hw' : ε ≤ |X n Ws - X' n Ws| := hw
    rw [hX n Ws hb, sub_self, abs_zero] at hw'
    linarith) hB

/-- Limits in probability preserve ≤. -/
lemma le_of_toConst {X Y : RV M} {a b : ℝ} (hX : ToConst X a) (hY : ToConst Y b) (h : ∀ n Ws, X n Ws ≤ Y n Ws) :
    a ≤ b := by
  have hd : CvP (fun n => matsLaw M n) (fun n Ws => Y n Ws - X n Ws) (b - a) := fun ε hε =>
    (toZero_add hY (toZero_neg hX) ε hε).congr' (Eventually.of_forall fun n => by
      congr 1
      ext Ws
      simp only [Set.mem_setOf_eq]
      ring_nf)
  linarith [NormNet.cvp_nonneg hd fun n Ws => sub_nonneg.2 (h n Ws)]

end InProb

/-! ### The clipped program -/

/-- The clipped program of the network c: scale 1/sqrt(max μ δ + ε_norm). -/
def clip (c : NormAdam.Cfg) (δ : ℝ) : Cfg := ⟨c, fun m => NormNet.sN (c.εNorm + δ) (m - δ)⟩

variable {c : NormAdam.Cfg} {δ : ℝ}

@[simp] lemma clip_toCfg : (clip c δ).toCfg = c := rfl

lemma reg_clip (hc : AdamMlp.Reg c.adam) (hε : 0 ≤ c.εNorm) (hδ : 0 < δ) : Reg (clip c δ) := by
  obtain ⟨L, hL, hlip⟩ := NormNet.sN_lip (add_pos_of_nonneg_of_pos hε hδ)
  exact ⟨hc.act, hc.dact, hc.dl, hc.actB, hc.dactB, hc.β₂pos, hc.β₂lt, hc.εpos,
    ⟨L, hL, fun x y => by
      show |NormNet.sN _ (x - δ) - NormNet.sN _ (y - δ)| ≤ L * |x - y|
      simpa only [sub_sub_sub_cancel_right] using hlip (x - δ) (y - δ)⟩,
    fun _ => sN_pos (add_pos_of_nonneg_of_pos hε hδ) _⟩

/-- At a moment μ ≥ δ the clipped scale is the executed 1/sqrt(μ + ε_norm). -/
lemma clip_scale {m : ℝ} (hm : δ ≤ m) : (clip c δ).scale m = 1 / Real.sqrt (m + c.εNorm) := by
  show NormNet.sN (c.εNorm + δ) (m - δ) = _
  rw [NormNet.sN_of_nonneg _ (sub_nonneg.2 hm), show m - δ + (c.εNorm + δ) = m + c.εNorm by ring]

/-- Where every moment μ_t (t ≤ T) of the clipped program is ≥ δ, its scale is the executed one. -/
lemma scaleOK_clip {T n : ℕ} {Ws : Idx (K T + 1) n → ℝ}
    (h : ∀ t ≤ T, δ ≤ momE (clip c δ) T (muI t) n Ws) : ScaleOK (clip c δ) T Ws := fun t ht i => by
  rw [aZ_mom (Or.inl (by omega)), show 5 * t + 2 = muI t by unfold muI; omega]
  exact clip_scale (h t ht)

/-! ### A lower bound on the moments -/

/-- Adam moves h1 a bounded distance: |h1_t − h1_0| ≤ R (t ≤ T) for every program of the network c and every
    row. -/
lemma h1_sub_le (hc : AdamMlp.Reg c.adam) (T : ℕ) :
    ∃ R, ∀ p : Cfg, p.toCfg = c → ∀ t ≤ T, ∀ u z, |h1 p u z t - u 0| ≤ R := by
  choose B hB0 hB using fun t => AdamMlp.Uf_bound hc t
  refine ⟨|c.η| * ∑ t ∈ range (T + 1), B t, fun p hp t ht u z => ?_⟩
  subst hp
  rw [h1_eq_Uf, sub_sub_cancel_left, abs_neg, abs_mul]
  exact mul_le_mul_of_nonneg_left ((hB t _).trans
    (single_le_sum (fun s _ => hB0 s) (mem_range.2 (Nat.lt_succ_of_le ht)))) (abs_nonneg _)

/-- The ramp m² min(1, max(0, x − a)): 0 up to a, m² from a + 1 on. -/
def ramp (m a x : ℝ) : ℝ := m ^ 2 * min 1 (max 0 (x - a))

variable {m a : ℝ}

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

lemma ramp_pl (m a : ℝ) : PseudoLipschitz (fun v : Fin 1 → ℝ => ramp m a (v 0)) (m ^ 2) 1 := fun u u' => by
  have h1 : |u 0 - u' 0| ≤ ‖u - u'‖ := by simpa using norm_le_pi_norm (u - u') 0
  have h2 : 1 ≤ (1 + ‖u‖ + ‖u'‖) ^ 1 := by rw [pow_one]; linarith [norm_nonneg u, norm_nonneg u']
  calc |ramp m a (u 0) - ramp m a (u' 0)| ≤ m ^ 2 * |u 0 - u' 0| := ramp_lip _ _
    _ ≤ m ^ 2 * ‖u - u'‖ := mul_le_mul_of_nonneg_left h1 (sq_nonneg m)
    _ ≤ m ^ 2 * (1 + ‖u‖ + ‖u'‖) ^ 1 * ‖u - u'‖ := by
        nlinarith [mul_nonneg (sq_nonneg m) (norm_nonneg (u - u'))]

lemma ramp_integral_pos (hm : 0 < m) {k : ℕ} (j : Fin k) : 0 < ∫ ξ, ramp m a (ξ j) ∂(stdPi k) := by
  have := isOpenPosMeasure_stdPi k
  have hcont : Continuous fun ξ : Fin k → ℝ => ramp m a (ξ j) := (ramp_continuous m a).comp (continuous_apply j)
  refine integral_pos_of_integrable_nonneg_nonzero (x := fun _ => a + 1) hcont
    (Integrable.of_bound hcont.aestronglyMeasurable (m ^ 2) (ae_of_all _ fun ξ => ?_)) (fun ξ => ramp_nonneg _) ?_
  · rw [Real.norm_eq_abs, abs_of_nonneg (ramp_nonneg _)]
    exact ramp_le _
  · simp only [ramp, add_sub_cancel_left, max_eq_right zero_le_one, min_self, mul_one]
    exact pow_ne_zero 2 hm.ne'

/-- If |act| ≥ m on [y₀, ∞) and h1 moves at most R, the ramp at a = y₀ + R of h1_0 is below act(h1_t)². -/
lemma ramp_le_aa {p : Cfg} {y₀ R : ℝ} (hy : ∀ y, y₀ ≤ y → m ≤ |p.act y|) (hm : 0 ≤ m) {t : ℕ}
    {u z : ℕ → ℝ} (hR : |h1 p u z t - u 0| ≤ R) : ramp m (y₀ + R) (u 0) ≤ aa p u z t ^ 2 := by
  by_cases hu : u 0 ≤ y₀ + R
  · rw [ramp, max_eq_left (by linarith), min_eq_right zero_le_one, mul_zero]
    exact sq_nonneg _
  · have hh : y₀ ≤ h1 p u z t := by linarith [neg_abs_le (h1 p u z t - u 0)]
    refine (ramp_le _).trans ?_
    rw [aa, ← sq_abs (p.act _)]
    exact pow_le_pow_left₀ hm (hy _ hh) 2

lemma trainQ_h1_zero (p : Cfg) (u z : ℕ → ℝ) : trainQ p 0 0 u z = u 0 := by
  simp [trainQ, h1_zero]

/-! ### The limit at ε_norm ≥ 0 -/

/-- **The network's limit at ε_norm ≥ 0 (in particular ε_norm = 0).** For a network whose Adam part is regular,
    ε_norm ≥ 0, act bounded away from 0 on a half-line, and nonzero pivots of every clipped program, some floor
    δ > 0 lies below every limit moment μ*_t (t ≤ T) of the clipped program `clip c δ`, and the executed output and
    every degree-1 pseudo-Lipschitz average of the trained quantities after t ≤ T executed Adam steps converge in
    probability to that program's limit. -/
theorem norm_adam_eps0_limit (hc : AdamMlp.Reg c.adam) (hε : 0 ≤ c.εNorm)
    (hact : ∃ y₀ m, 0 < m ∧ ∀ y, y₀ ≤ y → m ≤ |c.act y|) (T : ℕ)
    (hP : ∀ δ, 0 < δ → AllPivots (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T)) :
    ∃ δ, 0 < δ ∧
      (∀ t ≤ T, δ < ∫ ξ, aa (clip c δ) (uStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ)
          (zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ) t ^ 2 ∂(stdPi (K T))) ∧
      (∀ t ≤ T, ToConst (M := K T + 1) (fun _ Ws => NormAdam.outN c (run c (init c T Ws) t))
        (∫ ξ, vv (clip c δ) (uStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ)
            (zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ) t
          * c.act (h2 (clip c δ) (uStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ)
            (zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ) t) ∂(stdPi (K T)))) ∧
      (∀ {D : ℕ} (sel : Fin D → Fin 6 × ℕ), (∀ d, (sel d).2 ≤ T) →
        ∀ {f : (Fin D → ℝ) → ℝ} {L : ℝ}, PseudoLipschitz f L 1 →
        ToConst (M := K T + 1) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
          (∫ ξ, f (fun d => trainQ (clip c δ) (sel d).1 (sel d).2
            (uStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ)
            (zStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) ξ)) ∂(stdPi (K T)))) := by
  obtain ⟨y₀, m, hm, hy⟩ := hact
  obtain ⟨R, hR⟩ := h1_sub_le hc T
  have hK : 0 < K T := by unfold K; omega
  set I := ∫ ξ, ramp m (y₀ + R) (ξ ⟨0, hK⟩) ∂(stdPi (K T)) with hIdef
  have hI : 0 < I := ramp_integral_pos hm _
  refine ⟨I / 2, half_pos hI, ?_⟩
  set p := clip c (I / 2) with hp
  have hpc : p.toCfg = c := rfl
  have hreg : Reg p := reg_clip hc hε (half_pos hI)
  have hRS := rankStable_of_pivots hreg T (outerPL_star T hreg).1 (outerPL_star T hreg).2 (hP _ (half_pos hI))
  -- the ramp average of h1_0 converges to I and bounds every moment μ_t from below
  have hY : ToConst (M := K T + 1) (fun n Ws => (∑ i, ramp m (y₀ + R) (aA p T Ws i 0)) / n) I := by
    have h := prog_avg_limit hreg hRS (D := 1) (fun _ => (0, 0)) (fun _ => Nat.zero_le T) (ramp_pl m (y₀ + R))
    simp only [trainQ_h1_zero] at h
    have hu : ∀ ξ, uStar p T (Fstar p T) (Gstar p T) ξ 0 = ξ ⟨0, hK⟩ := fun ξ =>
      piv_row_first p T (Fstar p T) (Gstar p T) (show 0 < 2 by omega) hK ξ
    simp only [hu] at h
    exact h
  have hge : ∀ t ≤ T, ∀ n (Ws : Idx (K T + 1) n → ℝ),
      (∑ i, ramp m (y₀ + R) (aA p T Ws i 0)) / n ≤ momE p T (muI t) n Ws := fun t ht n Ws => by
    unfold momE
    simp_rw [psiRow_muI]
    exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => ramp_le_aa hy hm.le (hR p rfl t ht _ _))
      (Nat.cast_nonneg n)
  -- so the moments stay above I / 2 with probability → 1
  have hbad : Tendsto (fun n => matsLaw (K T + 1) n {Ws | ¬ ∀ t ≤ T, I / 2 ≤ momE p T (muI t) n Ws}) atTop
      (𝓝 0) := tendsto_measure_zero_of_subset' (fun n Ws hw => by
        simp only [Set.mem_setOf_eq, not_forall, not_le] at hw
        obtain ⟨t, ht, hlt⟩ := hw
        show I / 2 ≤ |(∑ i, ramp m (y₀ + R) (aA p T Ws i 0)) / n - I|
        rw [abs_sub_comm]
        exact (by linarith [hge t ht n Ws] : I / 2 ≤ I - (∑ i, ramp m (y₀ + R) (aA p T Ws i 0)) / n).trans
          (le_abs_self _)) (hY _ (half_pos hI))
  refine ⟨fun t ht => ?_, fun t ht => ?_, fun sel hsel f L hf => ?_⟩
  · have hμ := ToConst.of_toZero (momI_lim hreg (outerPL_star T hreg).1 (outerPL_star T hreg).2 hRS (muI t))
      (fwd_close_star hreg hRS ht).2.2.2.1
    simp_rw [psiRow_muI] at hμ
    linarith [le_of_toConst hY hμ (hge t ht)]
  · refine toConst_of_eq_off (prog_out_limit hreg hRS ht) hbad fun n Ws hWs => ?_
    have h := (run_identity (scaleOK_clip (not_not.1 hWs)) ht).1
    rw [init_toCfg, hpc] at h
    exact h
  · refine toConst_of_eq_off (prog_avg_limit hreg hRS sel hsel hf) hbad fun n Ws hWs => ?_
    congr 1
    exact sum_congr rfl fun i _ =>
      congrArg f (funext fun d => netQ_eq (scaleOK_clip (not_not.1 hWs)) (hsel d) _ i)

/-- The pivots of every clipped program, under the conditions of `allPivots_star`. -/
lemma allPivots_clip (hc : AdamMlp.Reg c.adam) (hε : 0 ≤ c.εNorm) (T : ℕ) (hη : c.η ≠ 0) (hγ : c.γ ≠ 0)
    (hzero : c.ηG = 0 ∨ ∃ z, c.act z = 0) (hinj : Function.Injective c.act)
    (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2) (hdl : ∀ f, c.dl f ≠ 0)
    (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) :
    ∀ δ, 0 < δ → AllPivots (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) :=
  fun _ hδ => allPivots_star (reg_clip hc hε hδ) T hη hγ hzero hinj hdact hdact2 hdl hβ0 hβ1

/-- tanh is at least 1/2 in absolute value on [1, ∞): x² ≤ tanh² x (1 + x²). -/
lemma half_le_abs_tanh {y : ℝ} (hy : 1 ≤ y) : 1 / 2 ≤ |Real.tanh y| := by
  have h := ActLower.sq_le_tanh_sq_mul y
  by_contra hge
  have hlt := lt_of_not_ge hge
  have h2 : Real.tanh y ^ 2 < 1 / 4 := by nlinarith [abs_nonneg (Real.tanh y), sq_abs (Real.tanh y)]
  nlinarith

end TensorEngine.Programs.NormAdamExec
