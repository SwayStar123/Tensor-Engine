/- Non-vacuity witness, part 6 (alpha = 1/2): a NONZERO training history, with HDEPTH and HORTH DERIVED (not assumed).
   Every layer is trained by Adam for t >= 1 steps on a frozen gradient (as `Witness5`, alpha = 1) with the alpha = 1/2
   learning-rate scales: embedding c, blocks c N^(-3/2) (= depth^-1/2 width^-1 on the ray where both axes grow like N),
   readout c N^-1. The history is deterministic, so each block's second init matrix has the sign symmetry
   (`flipE l`, part 4: a measure-preserving flip fixing the event, the stream, the steps and every other matrix) and
   `prenorm_trained_half_sym_natural` applies: the engine's alpha = 1/2 exponents bound every tensor and change, with
   no hypothesis on the depth sums of the propagated changes. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.ThmHalfSym
import TensorEngine.Proofs.TrainedDeep.Witness4
import TensorEngine.Proofs.TrainedDeep.Witness5

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

theorem val_muHalf : val A r muHalf = -3 / 2 := by
  simp only [Exp.val, A, r, muHalf, Exp.get, Finset.sum_pair]
  norm_num

/-- The history of t Adam steps on the frozen gradient with the alpha = 1/2 learning-rate scales. -/
noncomputable def Hist.adamHalf (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) : Hist :=
  { stE := fun _ => -c * hd b1 b2 ε t, grE := fun _ => -∑ s ∈ Finset.Ico 1 t, c * hd b1 b2 ε s,
    stA := fun N => -(c * N ^ (-(3 / 2) : ℝ)) * hd b1 b2 ε t,
    grA := fun N => -∑ s ∈ Finset.Ico 1 t, c * N ^ (-(3 / 2) : ℝ) * hd b1 b2 ε s,
    stB := fun N => -(c * N ^ (-(3 / 2) : ℝ)) * hd b1 b2 ε t,
    grB := fun N => -∑ s ∈ Finset.Ico 1 t, c * N ^ (-(3 / 2) : ℝ) * hd b1 b2 ε s,
    stO := fun N => -(c * N ^ (-1 : ℝ)) * hd b1 b2 ε t,
    grO := fun N => -∑ s ∈ Finset.Ico 1 t, c * N ^ (-1 : ℝ) * hd b1 b2 ε s }

/-- Training by Adam on the frozen gradient is Adam's step form with the alpha = 1/2 scales. -/
theorem hist_adamHalf (b1 b2 ε : ℝ) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (t : ℕ)
    (ht : 1 ≤ t) (c : ℝ) (κ : ℝ → ℝ) : PNAdam (wnet κ (Hist.adamHalf b1 b2 ε t c)) A r muHalf := by
  have hu : 2 * val A r muHalf = 2 * (-(3 / 2) : ℝ) := by rw [val_muHalf]; ring
  have hup := upper_abs_rpow_sq c (-(3 / 2)) muHalf hu
  have huO : 2 * val A r (PreNorm.width (-1)) = 2 * (-1 : ℝ) := by rw [val_width]; push_cast; ring
  have hupO := upper_abs_rpow_sq c (-1) _ huO
  refine ⟨b1, b2, ε, t, fun _ _ => c, fun _ N => c * N ^ (-(3 / 2) : ℝ), fun _ N => c * N ^ (-(3 / 2) : ℝ),
    fun _ N => c * N ^ (-1 : ℝ), fun _ => |c|, fun N => |c * N ^ (-(3 / 2) : ℝ)|, fun N => |c * N ^ (-(3 / 2) : ℝ)|,
    fun N => |c * N ^ (-1 : ℝ)|, hb1, hb1', hb2, hb2', hε, ht, fun s _ _ N => ⟨le_rfl, le_rfl, le_rfl, le_rfl⟩,
    ⟨fun _ _ _ _ _ => 1, fun N ω i j => rfl, fun N ω i j => rfl⟩,
    fun l => ⟨fun _ _ _ _ _ => 1, fun N ω i j => rfl, fun N ω i j => rfl⟩,
    fun l => ⟨fun _ _ _ _ _ => 1, fun N ω i j => rfl, fun N ω i j => rfl⟩,
    ⟨fun _ _ _ _ _ => 1, fun N ω i j => rfl, fun N ω i j => rfl⟩, upper_const_sq |c|, hup, hup, hupO⟩

/-- **The steps are nonzero**: for c ≠ 0 every group's step is nonzero at every width N > 0 (and every group's grown part
    is nonzero when t >= 2). -/
theorem histHalf_nonzero {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) {c : ℝ} (hc : c ≠ 0) {N : ℝ} (hN : 0 < N) :
    (Hist.adamHalf b1 b2 ε t c).stE N ≠ 0 ∧ (Hist.adamHalf b1 b2 ε t c).stA N ≠ 0 ∧
    (Hist.adamHalf b1 b2 ε t c).stB N ≠ 0 ∧ (Hist.adamHalf b1 b2 ε t c).stO N ≠ 0 ∧
    (2 ≤ t → (Hist.adamHalf b1 b2 ε t c).grE N ≠ 0 ∧ (Hist.adamHalf b1 b2 ε t c).grA N ≠ 0 ∧
      (Hist.adamHalf b1 b2 ε t c).grB N ≠ 0 ∧ (Hist.adamHalf b1 b2 ε t c).grO N ≠ 0) := by
  have hd1 : 0 < 1 / (1 + ε) := by positivity
  have hp1 : 0 < N ^ (-1 : ℝ) := Real.rpow_pos_of_pos hN _
  have hp2 : 0 < N ^ (-(3 / 2) : ℝ) := Real.rpow_pos_of_pos hN _
  have hc1 : c * N ^ (-1 : ℝ) ≠ 0 := mul_ne_zero hc hp1.ne'
  have hc2 : c * N ^ (-(3 / 2) : ℝ) ≠ 0 := mul_ne_zero hc hp2.ne'
  have hsum : ∀ c' : ℝ, c' ≠ 0 → 2 ≤ t → -∑ s ∈ Finset.Ico 1 t, c' * hd b1 b2 ε s ≠ 0 := fun c' hc' h2 => by
    rw [Finset.sum_congr rfl fun s hs => by rw [hd_eq hb1 hb1' hb2 hb2' hε (Finset.mem_Ico.1 hs).1]]
    simp only [Finset.sum_const, Nat.card_Ico, nsmul_eq_mul]
    have : (0 : ℝ) < (t - 1 : ℕ) := by exact_mod_cast (by omega : 0 < t - 1)
    have : (t - 1 : ℕ) * (c' * (1 / (1 + ε))) ≠ 0 := mul_ne_zero this.ne' (mul_ne_zero hc' hd1.ne')
    exact neg_ne_zero.2 this
  refine ⟨?_, ?_, ?_, ?_, fun h2 => ⟨?_, ?_, ?_, ?_⟩⟩
  · show -c * hd b1 b2 ε t ≠ 0
    rw [hd_eq hb1 hb1' hb2 hb2' hε ht]
    exact mul_ne_zero (neg_ne_zero.2 hc) hd1.ne'
  · show -(c * N ^ (-(3 / 2) : ℝ)) * hd b1 b2 ε t ≠ 0
    rw [hd_eq hb1 hb1' hb2 hb2' hε ht]
    exact mul_ne_zero (neg_ne_zero.2 hc2) hd1.ne'
  · show -(c * N ^ (-(3 / 2) : ℝ)) * hd b1 b2 ε t ≠ 0
    rw [hd_eq hb1 hb1' hb2 hb2' hε ht]
    exact mul_ne_zero (neg_ne_zero.2 hc2) hd1.ne'
  · show -(c * N ^ (-1 : ℝ)) * hd b1 b2 ε t ≠ 0
    rw [hd_eq hb1 hb1' hb2 hb2' hε ht]
    exact mul_ne_zero (neg_ne_zero.2 hc1) hd1.ne'
  · exact hsum c hc h2
  · exact hsum _ hc2 h2
  · exact hsum _ hc2 h2
  · exact hsum _ hc1 h2

/-- The alpha = 1/2 network trained by Adam on the frozen gradient. -/
noncomputable def histNetH (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) : PNNet Om d0 n m d3 :=
  wnet (fun N => N ^ (-(1 / 2 : ℝ))) (Hist.adamHalf b1 b2 ε t c)

theorem histNetH_base0 {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) :
    PNBase0 (histNetH b1 b2 ε t c) Lb A r muHalf (PreNorm.depth (-1/2)) :=
  wnet_base0 _ _ _ _ upper_kres_half (hist_adamHalf b1 b2 ε hb1 hb1' hb2 hb2' hε t ht c _)

/-- **The sign symmetry of every block's second matrix** in the witness: the flip of part 4, for ANY history that does
    not depend on the draw (the layers' steps and grown parts are constants in the draw). -/
theorem wnet_bsym (κ : ℝ → ℝ) (hs : Hist) (N : ℝ) (l : ℕ) (hl : l < Lb N) :
    BSym (wnet κ hs) (PNEvent Lb Ze Za Zb Zo) N l :=
  ⟨flipE l N,
    { mp := flipE_mp l N
      ev := mem_event_flip hl
      x0 := fun _ => rfl
      fe := fun ω => ⟨flip_W0_E κ hs l N ω, rfl, rfl⟩
      fa := fun j ω => ⟨flip_W0_A κ hs l j N ω, rfl, rfl⟩
      fb := fun j hj ω => ⟨flip_W0_B_other κ hs hj N ω, rfl, rfl⟩
      flip := fun ω => ⟨flip_W0_B_same κ hs hl ω, rfl, rfl⟩ }⟩

/-- **`prenorm_trained_half_sym_natural` has instances with a nonzero training history**, HDEPTH and HORTH derived. -/
theorem witness_half_hist {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((histNetH b1 b2 ε t c).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_sym_natural r_nonneg (histNetH_base0 hb1 hb1' hb2 hb2' hε ht c) (wnet_isGauss _ _) measurable_Ze
    (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo (wnet_measM _ _).toAE (fun N l hl => wnet_bsym _ _ N l hl)

/-- **`prenorm_trained_half_natural`'s hypotheses HORTH and HDEPTH hold with a nonzero training history**: on the
    frozen-gradient Adam witness the sign symmetry gives `PNHalf0` (`pnHalf_of_sym`, kappa = 1). -/
theorem histNetH_half0 {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) : PNHalf0 (histNetH b1 b2 ε t c) Lb (PNEvent Lb Ze Za Zb Zo) := by
  have H : PNBase (histNetH b1 b2 ε t c) Lb (PNEvent Lb Ze Za Zb Zo) A r muHalf (PreNorm.depth (-1/2)) :=
    ⟨histNetH_base0 hb1 hb1' hb2 hb2' hε ht c, pnHop_of_gauss (wnet_isGauss _ _)⟩
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base r_nonneg H
  exact (pnHalf_of_sym ⟨(wnet_measM _ _).toAE, measurableSet_pnEvent measurable_Ze
    (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo,
    fun N l hl => wnet_bsym _ _ N l hl⟩ H.hX H.heps G).toPNHalf0

end TensorEngine.Rules.TrainedDeep.Witness
