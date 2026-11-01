/- Non-vacuity witness for the alpha = 1/2 Muon and learned-gain theorems under HORTH and HDEPTH
   (`prenorm_trained_half_muon_natural`, `prenorm_trained_half_gain_natural`, `prenorm_trained_half_muon_gain_natural`):
   the alpha = 1/2 witness network with the NONZERO frozen-gradient Muon (`muonNetH`) or Adam (`histNetH`) matrix
   history and nonzero Adam gain histories (`gainHist`), any t >= 1. The histories are deterministic, so the sign
   symmetry holds and gives HORTH and HDEPTH (κ = 1, exact orthogonality of the init-map parts: `PNHalfS.toHalf`,
   `PNHalfSG.toG0`). This shows the hypotheses jointly satisfiable with nonzero histories, not that a gradient-based
   history satisfies HDEPTH. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedStack.WitnessGain

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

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
