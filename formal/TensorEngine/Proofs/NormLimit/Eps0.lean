/- ε = 0 at initialisation. With the RMSNorm's eps = 0 the map a ↦ a/sqrt(ms(a)) is not Lipschitz at 0, so the program
   with scale 1/sqrt(m) is outside the master theorems. At initialisation (T = 0) the only moment the scale reads is
   μ_0 = ms(act(h1_0)), which tends to μ* = E act(Z)² > 0 (positive for act continuous and not identically 0: the
   Gaussian charges open sets, `muStar_pos`). The program with the truncated scale s_δ(m) = 1/sqrt(max(m, δ)), δ = μ*/2
   (Lipschitz) agrees with the executed eps = 0 network on the event {μ_0 ≥ δ}, whose probability tends to 1
   (`cvp_of_good`), so the executed forward and backward quantities have the limits of the truncated program. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.InitScale
import TensorEngine.Proofs.NormLimit.NetDefs
import TensorEngine.Proofs.NormLimit.ScaleFn

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

/-- The truncated scale 1/sqrt(max(m, δ)). -/
def sD (δ m : ℝ) : ℝ := 1 / Real.sqrt (max m δ)

lemma sD_eq_sN (δ m : ℝ) : sD δ m = sN δ (m - δ) := by
  unfold sD sN
  have : max (m - δ) 0 + δ = max m δ := by
    rcases le_total m δ with h | h
    · rw [max_eq_right (by linarith), max_eq_right h]; ring
    · rw [max_eq_left (by linarith), max_eq_left h]; ring
  rw [this]

lemma sD_lip {δ : ℝ} (hδ : 0 < δ) : Lip (sD δ) := by
  obtain ⟨L, hL0, hL⟩ := sN_lip hδ
  refine ⟨L, hL0, fun x y => ?_⟩
  rw [sD_eq_sN, sD_eq_sN]
  have := hL (x - δ) (y - δ)
  simpa using this

lemma sD_of_le {δ m : ℝ} (h : δ ≤ m) : sD δ m = 1 / Real.sqrt (m + 0) := by
  simp [sD, max_eq_left h]

/-- Probability of a bad event tending to 0: convergence in probability transfers across an event of probability → 1. -/
lemma cvp_of_good {M : ℕ} {B : (n : ℕ) → Set (Idx M n → ℝ)} (hB : Tendsto (fun n => matsLaw M n (B n)) atTop (𝓝 0))
    {X Y : (n : ℕ) → (Idx M n → ℝ) → ℝ} {c : ℝ} (hXY : ∀ n Ws, Ws ∉ B n → X n Ws = Y n Ws)
    (hY : CvP (fun n => matsLaw M n) Y c) : CvP (fun n => matsLaw M n) X c := by
  intro ζ hζ
  have hsum := (hY ζ hζ).add hB
  rw [add_zero] at hsum
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le) fun n => ?_
  refine (measure_mono fun Ws hW => ?_).trans (measure_union_le _ _)
  by_cases hb : Ws ∈ B n
  · exact Or.inr hb
  · left
    simp only [Set.mem_setOf_eq] at hW ⊢
    rwa [← hXY n Ws hb]

/-- E act(Z)² > 0 when act is continuous (Lipschitz) and not identically 0. -/
lemma muStar_pos {act : ℝ → ℝ} (ha : Lip act) (hne : ∃ x, act x ≠ 0) :
    0 < ∫ z, act z * act z ∂(gaussianReal 0 1) := by
  obtain ⟨x0, hx0⟩ := hne
  have hF : Plx fun ξ : Fin 1 → ℝ => act (ξ 0) := (plx_coord (0 : Fin 1)).comp ha
  obtain ⟨L, p, hpl⟩ := hF.pl
  have := isOpenPosMeasure_stdPi 1
  have hp := integral_pos_of_integrable_nonneg_nonzero (μ := stdPi 1) (x := fun _ => x0)
    (hpl.continuous.mul hpl.continuous) (integrable_sq_of_pl hpl) (fun ξ => mul_self_nonneg _) (mul_ne_zero hx0 hx0)
  rw [← NonSmooth.integral_stdPi_coord (0 : Fin 1) (f := fun z => act z * act z)
    (ha.continuous.mul ha.continuous).measurable]
  exact hp

lemma two_le_kN (T : ℕ) : 2 ≤ kN T := by unfold kN; omega

section State0

variable (act dact dl : ℝ → ℝ) (η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

/-- The first two G-vars are the executed ops on the constant input 1, whatever the scale function s. -/
lemma GN_first_cols (s : ℝ → ℝ) {k : ℕ} (hk : k < 2) (i : Fin n) :
    GN act dact dl s η γ T Ws i ⟨k, by have := two_le_kN T; omega⟩
      = Ops.linear (1 / Real.sqrt n) (blk Ws (matN T k)) (fun _ => (1 : ℝ)) i := by
  have hkN : k < kN T := by have := two_le_kN T; omega
  have h := GN_col act dact dl s η γ T Ws hkN i
  have htr : trN T k = false := by
    unfold trN
    simp only [decide_eq_false_iff_not, not_and]
    intro h2
    omega
  rw [htr] at h
  simp only [Bool.false_eq_true, if_false] at h
  rw [h]
  congr 1
  funext j
  exact phiN_lt_two act dact dl s η γ T hk _ _

lemma stateN_zero_indep (s s' : ℝ → ℝ) (ε : ℝ) :
    stateN act dact dl s ε η γ T Ws 0 = stateN act dact dl s' ε η γ T Ws 0 := by
  have h0 := fun i => GN_first_cols act dact dl η γ T Ws s (k := 0) (by omega) i
  have h1 := fun i => GN_first_cols act dact dl η γ T Ws s' (k := 0) (by omega) i
  have h0' := fun i => GN_first_cols act dact dl η γ T Ws s (k := 1) (by omega) i
  have h1' := fun i => GN_first_cols act dact dl η γ T Ws s' (k := 1) (by omega) i
  have hk0 : 0 < kN T := by have := two_le_kN T; omega
  have hk1 : 1 < kN T := by have := two_le_kN T; omega
  simp only [stateN, RwN, eg, dif_pos hk0, dif_pos hk1]
  refine Prod.ext ?_ (Prod.ext rfl ?_)
  · funext i
    dsimp only
    rw [h0 i, h1 i]
  · funext i
    dsimp only
    rw [h0' i, h1' i]

end State0

end TensorEngine.Programs.NormNet
