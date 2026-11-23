import TensorEngine.Proofs.TP4Class.Analytic.FirstStep
import TensorEngine.Soundness.Vec
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.Calculus.TangentCone.Real

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory
open scoped Topology

variable {k d : ℕ}

def DiagonalWitness (N : Network k d) (l : Layer k) (kind : Feature) (t : ℕ) : Prop :=
  ∃ (ξ : Input d) (a c : ℝ), ξ ≠ 0 ∧ 0 < a ∧ c ≠ 0 ∧
    AtLimit (gramChange N kind (probe ξ a) t l ξ ξ) c

/-- Constancy on the right half-line forces zero curvature at its endpoint. -/
private theorem exists_pos_of_curvature {F : ℝ → ℝ} (hF : ContDiffAt ℝ 2 F 0)
    (h₂ : iteratedDeriv 2 F 0 ≠ 0) : ∃ a : ℝ, 0 < a ∧ F a - F 0 ≠ 0 := by
  by_contra h
  have heq : Set.EqOn F (fun _ => F 0) (Set.Ici 0) := by
    intro a ha
    have ha' : 0 ≤ a := ha
    rcases eq_or_lt_of_le ha' with hzero | hpos
    · rw [← hzero]
    · apply sub_eq_zero.mp
      by_contra hne
      exact h ⟨a, hpos, hne⟩
  have hzero : (0 : ℝ) ∈ Set.Ici 0 := le_rfl
  apply h₂
  calc
    iteratedDeriv 2 F 0 = iteratedDerivWithin 2 F (Set.Ici 0) 0 :=
      (iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_Ici 0) hF hzero).symm
    _ = iteratedDerivWithin 2 (fun _ : ℝ => F 0) (Set.Ici 0) 0 :=
      iteratedDerivWithin_congr (n := 2) heq hzero
    _ = 0 := by rw [iteratedDerivWithin_const, if_neg (Nat.succ_ne_zero 1)]

/-- Curvature of the same-input feature energy, thm:d2LambdaGammaRec and thm:prefeaturekernelmoves [MP:918–969]. -/
theorem immediate_diagonal (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)) (l : Layer k) (hl : prefixRate p l = 0) :
    ∀ᶠ φ in paperActivations, ∀ kind, DiagonalWitness (model p d φ) l kind 1 := by
  have hmin : p.r ≤ prefixRate p l := by
    unfold prefixRate
    have hne : (Finset.univ.filter (· ≤ l)).Nonempty := ⟨l, by simp⟩
    exact (Finset.le_inf'_iff hne p.layerR).mpr fun i _ =>
      Finset.inf'_le p.layerR (Finset.mem_univ i)
  rw [hl] at hmin
  have hr : p.r = 0 := le_antisymm hmin hp.2.1
  filter_upwards [smooth_paper, first_energy_curvature p d hp hn l hl] with φ hφ hcurvature
  obtain ⟨ξ, hx, hcurvature⟩ := hcurvature
  intro kind
  let F : ℝ → ℝ := fun a => energy kind (firstMoments (model p d φ) ξ a l)
  have hF : ContDiffAt ℝ 2 F 0 ∧ 0 < iteratedDeriv 2 F 0 := hcurvature kind
  obtain ⟨a, ha, hc⟩ := exists_pos_of_curvature hF.1 (ne_of_gt hF.2)
  exact ⟨ξ, a, F a - F 0, hx, ha, hc, first_energy_limit (model p d φ) hφ hp hr hn ξ a kind l⟩

inductive LagTest (k : ℕ) where
  | diagonal (l : Layer k) (kind : Feature)
  | overlap

def LagTest.layer : LagTest k → Layer k
  | .diagonal l _ => l
  | .overlap => Fin.last k

/-- Compare the second-step row with either itself or its frozen initial value. -/
def lagChange (N : Network k d) (ξ : Input d) (a : ℝ) :
    LagTest k → ℕ → Statistic k d
  | .diagonal l kind, t => gramChange N kind (probe ξ a) t l ξ ξ
  | .overlap, t => fun _ z => Programs.Training.gram
      ((initWeights N.param z).x N.act ξ (Fin.last k)) (change N .post (probe ξ a) t (Fin.last k) ξ z)

/-- Positive two-step energy and frozen-overlap variations beyond A6 [MP:292–296]. -/
theorem lag_variation (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, ∀ test : LagTest k, prefixRate p test.layer = 0 → ∃ (ξ : Input d) (a c : ℝ),
      ξ ≠ 0 ∧ 0 < a ∧ 0 < c ∧ 0 < featureCov φ (k + 1) ξ ξ ∧
        AtLimit (lagChange (model p d φ) ξ a test 1) 0 ∧
        AtLimit (lagChange (model p d φ) ξ a test 2) c := by
  sorry

theorem delayed_diagonal (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) (l : Layer k) (hl : prefixRate p l = 0) :
    ∀ᶠ φ in paperActivations, ∀ kind, DiagonalWitness (model p d φ) l kind 2 := by
  filter_upwards [lag_variation p d hp hn] with φ h
  intro kind
  obtain ⟨ξ, a, c, hx, ha, hc, _, _, h₂⟩ := h (.diagonal l kind) hl
  exact ⟨ξ, a, c, hx, ha, hc.ne', h₂⟩

/-- The diagonal Gram change is controlled by the initial RMS and the displacement. -/
private theorem abs_gram_self_sub_le {n : ℕ} (x y : Fin n → ℝ) :
    |Programs.Training.gram x x - Programs.Training.gram y y| ≤
      Soundness.rms (x - y) * (2 * Soundness.rms y + Soundness.rms (x - y)) := by
  have hgram (v : Fin n → ℝ) : Programs.Training.gram v v = Soundness.rms v ^ 2 := by
    simp only [Programs.Training.gram, Soundness.rms_sq, pow_two]
  have hx : (fun i => y i + (x - y) i) = x := by
    funext i
    change y i + (x i - y i) = x i
    ring
  have hy : (fun i => x i + (-(x - y)) i) = y := by
    funext i
    change x i + -(x i - y i) = y i
    ring
  have hneg : Soundness.rms (-(x - y)) = Soundness.rms (x - y) := by
    simp only [Soundness.rms, Pi.neg_apply, neg_sq]
  have hxy : Soundness.rms x ≤ Soundness.rms y + Soundness.rms (x - y) := by
    simpa only [hx] using Soundness.rms_add_le y (x - y)
  have hyx : Soundness.rms y ≤ Soundness.rms x + Soundness.rms (x - y) := by
    simpa only [hy, hneg] using Soundness.rms_add_le x (-(x - y))
  have habs : |Soundness.rms x - Soundness.rms y| ≤ Soundness.rms (x - y) :=
    abs_le.mpr ⟨by linarith only [hyx], by linarith only [hxy]⟩
  have hsum := add_nonneg (Soundness.rms_nonneg x) (Soundness.rms_nonneg y)
  rw [hgram x, hgram y, show Soundness.rms x ^ 2 - Soundness.rms y ^ 2 =
    (Soundness.rms x - Soundness.rms y) * (Soundness.rms x + Soundness.rms y) by ring,
    abs_mul, abs_of_nonneg hsum]
  calc
    _ ≤ Soundness.rms (x - y) * (Soundness.rms x + Soundness.rms y) :=
      mul_le_mul_of_nonneg_right habs hsum
    _ ≤ Soundness.rms (x - y) * (2 * Soundness.rms y + Soundness.rms (x - y)) :=
      mul_le_mul_of_nonneg_left (by linarith only [hxy]) (Soundness.rms_nonneg _)

/-- A changed diagonal and bounded norms witness both definitions in that layer [MP:89–128]. -/
theorem moves_of_diagonal (N : Network k d) (hs : Stable N) {l kind t} (ht : 0 < t)
    (hw : DiagonalWitness N l kind t) : ∀ o, Moves N kind o l := by
  obtain ⟨ξ, a, c, hx, _, hc, hlim⟩ := hw
  let u := probe ξ a
  let s := gramChange N kind u t l ξ ξ
  have hcpos : 0 < |c| := abs_pos.mpr hc
  have hlow : ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, |c| / 2 ≤ |s n (z n)| := by
    change ∀ᵐ z ∂widthLaw k d, Tendsto (fun n => s n (z n)) atTop (𝓝 c) at hlim
    filter_upwards [hlim] with z hz
    have hcont : Continuous (fun r : ℝ => |r|) := continuous_abs
    have habs : Tendsto (fun n => |s n (z n)|) atTop (𝓝 |c|) := (hcont.tendsto c).comp hz
    exact (habs.eventually (eventually_gt_nhds (half_lt_self_iff.mpr hcpos))).mono fun _ hn => hn.le
  intro o
  refine ⟨u, t, ht, ?_⟩
  cases o with
  | kernel =>
    exact ⟨ξ, ξ, fun _ => |c| / 2, hlow.mono fun _ hz => ⟨half_pos hcpos, hz⟩⟩
  | displacement =>
    obtain ⟨B, hB, hinit⟩ := ((hs.1 ξ hx).1 kind l).1
    obtain ⟨C, hdisp⟩ := (hs.2 u t ξ).1 kind l
    let bound (f : ℕ → Input d → ℝ) : ℝ := 2 * B + |C f| + 1
    refine ⟨ξ, fun f => (|c| / 2) / bound f, ?_⟩
    filter_upwards [hlow, hinit, hdisp] with z hz hi hd
    have hbpos : 0 < bound (initialHistory N z) := by
      dsimp only [bound]
      linarith only [hB, abs_nonneg (C (initialHistory N z))]
    refine ⟨div_pos (half_pos hcpos) hbpos, ?_⟩
    filter_upwards [hz, hi, hd] with n hn hb hdelta
    apply (div_le_iff₀ hbpos).2
    let x := vector N kind (state N u t (z n)) l ξ
    let y := vector N kind (initWeights N.param (z n)) l ξ
    have hy : Soundness.rms y ≤ B := (le_abs_self _).trans (by
      simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using hb)
    have hxy : Soundness.rms (x - y) ≤ C (initialHistory N z) :=
      (le_abs_self _).trans hdelta
    calc
      |c| / 2 ≤ |s n (z n)| := hn
      _ ≤ Soundness.rms (x - y) * (2 * Soundness.rms y + Soundness.rms (x - y)) :=
        abs_gram_self_sub_le x y
      _ ≤ Soundness.rms (x - y) * bound (initialHistory N z) :=
        mul_le_mul_of_nonneg_left (by
          dsimp only [bound]
          linarith only [hy, hxy, le_abs_self (C (initialHistory N z))]) (Soundness.rms_nonneg _)

def CubicResponse (N : Network k d) : Prop :=
  ∃ (ξ : Input d) (F : ℝ → ℝ), ξ ≠ 0 ∧ ContDiffAt ℝ 3 F 0 ∧ iteratedDeriv 3 F 0 ≠ 0 ∧
    ∀ a, AtLimit (logits N (probe ξ a) 1 ξ) (F a)

/-- Nonzero cubic coefficient from thm:tanhfunctionmoves / thm:geluFunctionMoves [MP:1003–1076]. -/
theorem immediate_cubic (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hr : p.r = 0) (hf : p.ReadoutTight) (hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, CubicResponse (model p d φ) := by
  filter_upwards [smooth_paper, first_logit_cubic p d hp hr hf hn] with φ hφ hw
  obtain ⟨ξ, hx, hC, hD⟩ := hw
  exact ⟨ξ, _, hx, hC, hD, first_logit_limit (model p d φ) hφ hp hr hn ξ⟩

def DelayedResponse (N : Network k d) : Prop :=
  ∃ (ξ : Input d) (a c₁ c₂ : ℝ), ξ ≠ 0 ∧ 0 < a ∧ c₁ ≠ 0 ∧ c₂ ≠ 2 * c₁ ∧
    AtLimit (logits N (probe ξ a) 1 ξ) c₁ ∧ AtLimit (logits N (probe ξ a) 2 ξ) c₂

/-- On the lag update facet the second logit reads the frozen-feature overlap, twice [MP:498–509]. -/
theorem lag_readout_limits (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hr : N.param.r = 0) (hq : N.param.ReadoutMaxUpdate)
    (hn : N.param.stepCost (Fin.last _) < N.param.initCost (Fin.last _))
    (ξ : Input d) (a : ℝ) :
    let Q := featureCov N.act (k + 1) ξ ξ
    AtLimit (logits N (probe ξ a) 1 ξ) (-a * Q) ∧
      ∀ c, AtLimit (lagChange N ξ a .overlap 2) c →
        AtLimit (logits N (probe ξ a) 2 ξ) (-2 * a * (Q + c)) := by
  sorry

/-- Constant slopes force equal increments for a fixed kernel [MP:139]. -/
theorem delayed_response (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (hr : p.r = 0) (hf : p.ReadoutTight)
    (hn : p.stepCost (Fin.last _) < p.initCost (Fin.last _)) :
    ∀ᶠ φ in paperActivations, DelayedResponse (model p d φ) := by
  have hq : p.ReadoutMaxUpdate := by
    rcases hf with hi | hu
    · have h := hp.2.2.1
      unfold AbcParam.ReadoutMaxInit at hi
      linarith
    · exact hu
  have hl : prefixRate p (Fin.last k) = 0 := by
    simpa [prefixRate, AbcParam.r, Fin.le_last] using hr
  filter_upwards [smooth_paper, lag_variation p d hp hn] with φ hφ hv
  obtain ⟨ξ, a, c, hx, ha, hc, hQ, _, hov⟩ := hv .overlap hl
  obtain ⟨h₁, h₂⟩ := lag_readout_limits (model p d φ) hφ hp hr hq hn ξ a
  let Q := featureCov φ (k + 1) ξ ξ
  exact ⟨ξ, a, -a * Q, -2 * a * (Q + c), hx, ha,
    mul_ne_zero (neg_ne_zero.mpr ha.ne') hQ.ne', by nlinarith [mul_pos ha hc], h₁, h₂ c hov⟩

/-- A fixed kernel has zero cubic response and equal increments on the constant-gradient probe [MP:139, 1103]. -/
theorem excludes_kernel (N : Network k d) (hz : ∀ ξ, AtLimit (initialLogit N ξ) 0)
    (hw : CubicResponse N ∨ DelayedResponse N) : Nontrivial N ∧ ¬ KernelRegime N := by
  sorry

/-- A surviving positive diagonal on the tangent face changes the logit [MP:766–772]. -/
theorem positive_r_nontrivial (N : Network k d) [NeZero d] (hφ : Smooth N.act)
    (hne : ∃ x, deriv N.act x ≠ 0)
    (hp : N.param.Pseudostable) (hr : 0 < N.param.r) (hf : N.param.ReadoutTight) : Nontrivial N := by
  sorry

theorem zero_r_response (p : AbcParam (k + 1)) (d : ℕ) [NeZero d]
    (hp : p.Pseudostable) (hr : p.r = 0) (hf : p.ReadoutTight) :
    ∀ᶠ φ in paperActivations, Nontrivial (model p d φ) ∧ ¬ KernelRegime (model p d φ) := by
  by_cases hn : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)
  · filter_upwards [smooth_paper, immediate_cubic p d hp hr hf hn] with φ hφ h
    exact excludes_kernel _ (deterministic_of_zero_r _ hφ hp hr).1 (.inl h)
  · filter_upwards [smooth_paper, delayed_response p d hp hr hf (lt_of_not_ge hn)] with φ hφ h
    exact excludes_kernel _ (deterministic_of_zero_r _ hφ hp hr).1 (.inr h)

end TensorEngine.TP4Class.Analytic
