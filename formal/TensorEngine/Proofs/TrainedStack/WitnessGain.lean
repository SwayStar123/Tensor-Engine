/- Non-vacuity witness for the learned-gain theorems of the trained pre-norm stack: the growing width-and-depth ray of
   `TrainedDeep.Witness1` (n = m = L = ceil(N) + 1, Gaussian init at the engine's scales, input 1, norm eps 1) with a NONZERO
   Adam history on every matrix (the frozen-gradient histories of `Witness5` / `Witness6`) AND on every gain vector (Adam on
   the frozen gradient 1: the blocks' gains with learning rate c (alpha = 1) or c N^(-1/2) = c depth^(-1/2) (alpha = 1/2),
   the final gain c). The histories are deterministic, so the gain vectors are invariant under the sign symmetry of
   every block's second init matrix, and `prenorm_trained_one_gain_natural` / `prenorm_trained_half_sym_gain_natural` apply:
   the hypotheses (Gaussian init, base scales, `PNGainAdam`, the symmetry) are jointly satisfiable on a growing ray with
   nonzero gain steps. The mixed Muon-matrix statement is instantiated with the nonzero Muon history of `Witness`
   (`Hist.muon`) and the same nonzero gains. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedStack.GainThm
import TensorEngine.Proofs.TrainedStack.Witness

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-- A constant gain vector (the same at every coordinate and every draw). -/
def constGain (g s : ℝ → ℝ) : GainVec Om n := { G := fun N _ _ => g N, Δ := fun N _ _ => s N }

/-- The last step and the grown part of Adam on the frozen gradient 1 with learning rate c N^a, t steps. -/
noncomputable def gstep (b1 b2 ε : ℝ) (t : ℕ) (c a : ℝ) (N : ℝ) : ℝ := -(c * N ^ a) * hd b1 b2 ε t
noncomputable def ggrown (b1 b2 ε : ℝ) (t : ℕ) (c a : ℝ) (N : ℝ) : ℝ :=
  -∑ s ∈ Finset.Ico 1 t, c * N ^ a * hd b1 b2 ε s

/-- The gain vector after t Adam steps on the frozen gradient 1 with learning rate c N^a. -/
noncomputable def gainHist (b1 b2 ε : ℝ) (t : ℕ) (c a : ℝ) : GainVec Om n :=
  constGain (ggrown b1 b2 ε t c a) (gstep b1 b2 ε t c a)

theorem ub_abs_rpow_sq (c a : ℝ) : UB (fun N => |c * N ^ a| ^ 2) (2 * a) := by
  refine ⟨c ^ 2, sq_nonneg _, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) ≤ N := by linarith
  calc |c * N ^ a| ^ 2 = c ^ 2 * (N ^ a) ^ 2 := by rw [sq_abs, mul_pow]
    _ ≤ c ^ 2 * N ^ (2 * a) := by rw [rpow_sq' N a hN0]

/-- The gain histories are Adam's step form with the engine's gain scales. -/
theorem pngain_gainHist {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c a : ℝ) {uS : ℝ} (h : uS = 2 * a) :
    PNGainAdam (fun _ => gainHist b1 b2 ε t c a) (gainHist b1 b2 ε t c 0) uS := by
  have hup : UB (fun N => |c * N ^ a| ^ 2) uS := by rw [h]; exact ub_abs_rpow_sq c a
  have hupF : UB (fun N => |c * N ^ (0 : ℝ)| ^ 2) 0 := by simpa using ub_abs_rpow_sq c 0
  have hb1' : b1 < 1 := by nlinarith [sq_nonneg b1]
  have hb2' : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
  exact ⟨b1, b2, ε, t, fun _ N => c * N ^ a, fun _ N => c * N ^ (0 : ℝ), fun N => |c * N ^ a|,
    fun N => |c * N ^ (0 : ℝ)|, hb1, hb1', hb2', hb2, hε, ht, fun s _ _ N => ⟨le_rfl, le_rfl⟩,
    fun l => ⟨fun _ _ _ _ => 1, fun N ω j => rfl, fun N ω j => rfl⟩,
    ⟨fun _ _ _ _ => 1, fun N ω j => rfl, fun N ω j => rfl⟩, hup, hupF⟩

theorem gainHist_measurable (b1 b2 ε : ℝ) (t : ℕ) (c a : ℝ) : GainMeas (gainHist b1 b2 ε t c a) :=
  fun N => ⟨aestronglyMeasurable_const, aestronglyMeasurable_const⟩

theorem gainHist_fix (b1 b2 ε : ℝ) (t : ℕ) (c a : ℝ) (N : ℝ) (τ : Om N → Om N) :
    GainFix (gainHist b1 b2 ε t c a) N τ := fun ω => ⟨rfl, rfl⟩

/-- **The gain steps are nonzero**: for c ≠ 0 at every width N > 0 (and the grown part when t >= 2). -/
theorem gain_nonzero {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) {c : ℝ} (hc : c ≠ 0) (a : ℝ) {N : ℝ} (hN : 0 < N) :
    gstep b1 b2 ε t c a N ≠ 0 ∧ (2 ≤ t → ggrown b1 b2 ε t c a N ≠ 0) := by
  have hb1' : b1 < 1 := by nlinarith [sq_nonneg b1]
  have hb2' : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
  have hd1 : 0 < 1 / (1 + ε) := by positivity
  have hp : 0 < N ^ a := Real.rpow_pos_of_pos hN _
  have hc' : c * N ^ a ≠ 0 := mul_ne_zero hc hp.ne'
  refine ⟨?_, fun h2 => ?_⟩
  · show -(c * N ^ a) * hd b1 b2 ε t ≠ 0
    rw [hd_eq hb1 hb1' hb2' hb2 hε ht]
    exact mul_ne_zero (neg_ne_zero.2 hc') hd1.ne'
  · show -∑ s ∈ Finset.Ico 1 t, c * N ^ a * hd b1 b2 ε s ≠ 0
    rw [Finset.sum_congr rfl fun s hs => by rw [hd_eq hb1 hb1' hb2' hb2 hε (Finset.mem_Ico.1 hs).1]]
    simp only [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul]
    have : (0 : ℝ) < (t - 1 : ℕ) := by exact_mod_cast (by omega : 0 < t - 1)
    have : (t - 1 : ℕ) * (c * N ^ a * (1 / (1 + ε))) ≠ 0 := mul_ne_zero this.ne' (mul_ne_zero hc' hd1.ne')
    exact neg_ne_zero.2 this

/-- **`prenorm_gain_adam_trained_alpha_one` has instances with nonzero histories** on every matrix and every gain. -/
theorem witness_one_gain {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r (((histNet b1 b2 ε t c).absorb (fun _ => gainHist b1 b2 ε t c 0) (gainHist b1 b2 ε t c 0)).q
        (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) := by
  have hb1' : b1 < 1 := by nlinarith [sq_nonneg b1]
  have hb2' : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
  exact prenorm_trained_one_gain_natural r_nonneg (histNet_base0 hb1 hb1' hb2' hb2 hε ht c)
    (pngain_gainHist hb1 hb hb2 hε ht c 0 (uS := 0) (by ring)) (wnet_isGauss _ _) indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl)
    (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo

/-- **`prenorm_gain_adam_trained_alpha_half_sym` has instances with nonzero histories** (the blocks' gains' lr c depth^-1/2). -/
theorem witness_half_gain {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (((histNetH b1 b2 ε t c).absorb (fun _ => gainHist b1 b2 ε t c (-(1 / 2))) (gainHist b1 b2 ε t c 0)).q
        (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) := by
  have hb1' : b1 < 1 := by nlinarith [sq_nonneg b1]
  have hb2' : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
  exact prenorm_trained_half_sym_gain_natural r_nonneg (histNetH_base0 hb1 hb1' hb2' hb2 hε ht c)
    (pngain_gainHist hb1 hb hb2 hε ht c (-(1 / 2)) (by rw [val_depth]; push_cast; ring)) (wnet_isGauss _ _)
    measurable_Ze (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo (wnet_measM _ _).toAE (fun _ => gainHist_measurable b1 b2 ε t c _)
    (gainHist_measurable b1 b2 ε t c 0)
    (fun N l hl => by
      obtain ⟨τ, hτ⟩ := wnet_bsym (fun N => N ^ (-(1 / 2 : ℝ))) (Hist.adamHalf b1 b2 ε t c) N l hl
      exact ⟨τ, hτ, fun j => gainHist_fix b1 b2 ε t c _ N τ⟩)

/-- **The mixed statement (Muon matrices, Adam gains) has instances**, alpha = 1: nonzero Muon and gain histories. -/
theorem witness_one_muon_gain {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) (ks : ℕ) {εm : ℝ} (hεm : 0 ≤ εm) :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r (((muonNet ks εm t c).absorb (fun _ => gainHist b1 b2 ε t c 0) (gainHist b1 b2 ε t c 0)).q
        (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_one_muon_gain_natural r_nonneg (muonNet_core0 ks εm t c) (muonNet_muon ks hεm ht c)
    (pngain_gainHist hb1 hb hb2 hε ht c 0 (uS := 0) (by ring)) (wnet_isGauss _ _) indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl)
    (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo

/-- The same, alpha = 1/2 (sign-symmetric). -/
theorem witness_half_muon_gain {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) (ks : ℕ) {εm : ℝ} (hεm : 0 ≤ εm) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (((muonNetH ks εm t c).absorb (fun _ => gainHist b1 b2 ε t c (-(1 / 2))) (gainHist b1 b2 ε t c 0)).q
        (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_muon_sym_gain_natural r_nonneg (muonNetH_core0 ks εm t c) (muonNetH_muon ks hεm ht c)
    (pngain_gainHist hb1 hb hb2 hε ht c (-(1 / 2)) (by rw [val_depth]; push_cast; ring)) (wnet_isGauss _ _)
    measurable_Ze (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo (wnet_measM _ _).toAE (fun _ => gainHist_measurable b1 b2 ε t c _)
    (gainHist_measurable b1 b2 ε t c 0)
    (fun N l hl => by
      obtain ⟨τ, hτ⟩ := wnet_bsym (fun N => N ^ (-(1 / 2 : ℝ))) (Hist.muon ks εm t c (-(1 / 2))) N l hl
      exact ⟨τ, hτ, fun j => gainHist_fix b1 b2 ε t c _ N τ⟩)

/-! Non-vacuity witness for the alpha = 1/2 Muon and learned-gain theorems under HORTH and HDEPTH
   (`prenorm_trained_half_muon_natural`, `prenorm_trained_half_gain_natural`, `prenorm_trained_half_muon_gain_natural`):
   the alpha = 1/2 witness network with the NONZERO frozen-gradient Muon (`muonNetH`) or Adam (`histNetH`) matrix
   history and nonzero Adam gain histories (`gainHist`), any t >= 1. The histories are deterministic, so the sign
   symmetry holds and gives HORTH and HDEPTH (κ = 1, exact orthogonality of the init-map parts: `PNHalfS.toHalf`,
   `PNHalfSG.toG0`). This shows the hypotheses jointly satisfiable with nonzero histories, not that a gradient-based
   history satisfies HDEPTH. -/

open TensorEngine.Rules Exp Trained.Witness

/-- The alpha = 1/2 event. -/
abbrev EvH : ∀ N, Set (Om N) := PNEvent Lb Ze Za Zb Zo

theorem measurableSet_evH : ∀ N, MeasurableSet (EvH N) :=
  measurableSet_pnEvent measurable_Ze (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo

theorem muonNetH_core (ks : ℕ) (ε : ℝ) (t : ℕ) (c : ℝ) :
    PNCore (muonNetH ks ε t c) Lb EvH A r (PreNorm.depth (-1/2)) :=
  ⟨muonNetH_core0 ks ε t c, pnHop_of_gauss (wnet_isGauss _ _)⟩

/-- **HDEPTH and HORTH of the nonzero Muon history** (any t >= 1): the history is deterministic, so the sign symmetry
    holds and gives them (`PNHalfS.toHalf`, κ = 1). -/
theorem muonNetH_half0 (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ) :
    PNHalf0 (muonNetH ks ε t c) Lb EvH := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ :=
    gs_of_muon r_nonneg (muonNetH_core ks ε t c) (muonNetH_muon ks hε ht c)
  have Hs : PNHalfS (muonNetH ks ε t c) Lb EvH :=
    ⟨(wnet_measM _ _).toAE, measurableSet_evH, fun N l hl => wnet_bsym _ _ N l hl⟩
  exact (Hs.toHalf (muonNetH_core ks ε t c).hX (muonNetH_core ks ε t c).heps G).toPNHalf0

/-- The blocks' gain histories at the alpha = 1/2 scale. -/
theorem pngainH {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t)
    (c : ℝ) : PNGainAdam (fun _ => gainHist b1 b2 ε t c (-(1 / 2))) (gainHist b1 b2 ε t c 0)
      (2 * val A r (PreNorm.depth (-1/2))) :=
  pngain_gainHist hb1 hb hb2 hε ht c (-(1 / 2)) (by rw [val_depth]; push_cast; ring)

/-- The sign symmetry of the witness with the (deterministic) gain histories. -/
theorem wnet_halfSG (κ : ℝ → ℝ) (hs : Hist) (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) :
    PNHalfSG (wnet κ hs) Lb EvH (fun _ => gainHist b1 b2 ε t c (-(1 / 2))) (gainHist b1 b2 ε t c 0) :=
  ⟨(wnet_measM _ _).toAE, fun _ => gainHist_measurable b1 b2 ε t c _, gainHist_measurable b1 b2 ε t c 0,
    measurableSet_evH, fun N l hl => by
      obtain ⟨τ, hτ⟩ := wnet_bsym κ hs N l hl
      exact ⟨τ, hτ, fun j => gainHist_fix b1 b2 ε t c _ N τ⟩⟩

/-- **HDEPTH and HORTH of the absorbed network, nonzero Muon matrix and Adam gain histories.** -/
theorem muonNetH_halfG0 {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) (ks : ℕ) {εm : ℝ} (hεm : 0 ≤ εm) :
    PNHalfG0 (muonNetH ks εm t c) Lb EvH (fun _ => gainHist b1 b2 ε t c (-(1 / 2))) (gainHist b1 b2 ε t c 0) := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ :=
    gs_of_muon r_nonneg (muonNetH_core ks εm t c) (muonNetH_muon ks hεm ht c)
  obtain ⟨sA', tA', sO', tO', G'⟩ :=
    gs_absorb G (pngainH hb1 hb hb2 hε ht c)
  have H := (muonNetH_core ks εm t c).absorb (muonNetH ks εm t c) (fun _ => gainHist b1 b2 ε t c (-(1 / 2)))
    (gainHist b1 b2 ε t c 0)
  exact (wnet_halfSG _ _ b1 b2 ε t c).toG0 H.hX H.heps G'

/-- **HDEPTH and HORTH of the absorbed network, nonzero Adam matrix and gain histories.** -/
theorem histNetH_halfG0 {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) :
    PNHalfG0 (histNetH b1 b2 ε t c) Lb EvH (fun _ => gainHist b1 b2 ε t c (-(1 / 2))) (gainHist b1 b2 ε t c 0) := by
  have hb1' : b1 < 1 := by nlinarith [sq_nonneg b1]
  have hb2' : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
  have HB : PNBase (histNetH b1 b2 ε t c) Lb EvH A r muHalf (PreNorm.depth (-1/2)) :=
    ⟨histNetH_base0 hb1 hb1' hb2' hb2 hε ht c, pnHop_of_gauss (wnet_isGauss _ _)⟩
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base r_nonneg HB
  obtain ⟨sA', tA', sO', tO', G'⟩ :=
    gs_absorb G (pngain_gainHist hb1 hb hb2 hε ht c (-(1 / 2)) (by rw [val_muHalf, val_width]; push_cast; ring))
  have H := HB.toCore.absorb (histNetH b1 b2 ε t c) (fun _ => gainHist b1 b2 ε t c (-(1 / 2)))
    (gainHist b1 b2 ε t c 0)
  exact (wnet_halfSG _ _ b1 b2 ε t c).toG0 H.hX H.heps G'

/-- **`prenorm_trained_half_muon_natural` has instances with a nonzero Muon history.** -/
theorem witness_half_muon_hdepth (ks : ℕ) {ε : ℝ} (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((muonNetH ks ε t c).q EvH Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (EvH N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_muon_natural r_nonneg (muonNetH_core0 ks ε t c) (muonNetH_muon ks hε ht c) (wnet_isGauss _ _)
    measurable_Ze (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo (muonNetH_half0 ks hε ht c)

/-- **`prenorm_trained_half_gain_natural` has instances with nonzero matrix and gain histories.** -/
theorem witness_half_gain_hdepth {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (((histNetH b1 b2 ε t c).absorb (fun _ => gainHist b1 b2 ε t c (-(1 / 2)))
        (gainHist b1 b2 ε t c 0)).q EvH Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (EvH N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) := by
  have hb1' : b1 < 1 := by nlinarith [sq_nonneg b1]
  have hb2' : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
  exact prenorm_trained_half_gain_natural r_nonneg (histNetH_base0 hb1 hb1' hb2' hb2 hε ht c)
    (pngainH hb1 hb hb2 hε ht c) (wnet_isGauss _ _)
    measurable_Ze (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo (histNetH_halfG0 hb1 hb hb2 hε ht c)

/-- **`prenorm_trained_half_muon_gain_natural` has instances with nonzero Muon and gain histories.** -/
theorem witness_half_muon_gain_hdepth {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε)
    {t : ℕ} (ht : 1 ≤ t) (c : ℝ) (ks : ℕ) {εm : ℝ} (hεm : 0 ≤ εm) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (((muonNetH ks εm t c).absorb (fun _ => gainHist b1 b2 ε t c (-(1 / 2)))
        (gainHist b1 b2 ε t c 0)).q EvH Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (EvH N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_muon_gain_natural r_nonneg (muonNetH_core0 ks εm t c) (muonNetH_muon ks hεm ht c)
    (pngainH hb1 hb hb2 hε ht c) (wnet_isGauss _ _)
    measurable_Ze (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo (muonNetH_halfG0 hb1 hb hb2 hε ht c ks hεm)

end TensorEngine.Rules.TrainedDeep.Witness
