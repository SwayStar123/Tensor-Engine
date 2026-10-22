/- Non-vacuity witness, part 5 (alpha = 1): a NONZERO training history. Every layer is trained by Adam for t >= 1 steps on
   a frozen gradient (the constant sequence 1, any betas 0 <= b1 < 1, 0 < b2 < 1, any epsilon >= 0, any nonzero scale c),
   with the engine's learning-rate scales eta = c (embedding), c N^-1 (blocks, readout): the step at count t is
   -eta adamDir and the grown part the sum of the t - 1 earlier steps (`Hist.adam`). Adam's executed direction on a
   frozen gradient gamma is gamma / (|gamma| + epsilon), so the steps are nonzero. The history is deterministic (it
   does not depend on the init weights, unlike `trained_nonvacuous_history` of the MLP), which is all the alpha = 1
   base hypotheses need: they involve no integrability, and the readout's row stays independent of the stream. The
   conclusions of `prenorm_adam_trained_alpha_one` hold for it. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Witness3

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-! ### Adam's direction on a frozen gradient -/

theorem mom1_frozen (b γ : ℝ) (t : ℕ) : Actions.mom1 b (fun _ => γ) t = γ * (1 - b ^ t) := by
  induction t with
  | zero => simp [Actions.mom1]
  | succ t ih => simp only [Actions.mom1, ih]; ring

theorem mom2_frozen (b γ : ℝ) (t : ℕ) : Actions.mom2 b (fun _ => γ) t = γ ^ 2 * (1 - b ^ t) := by
  induction t with
  | zero => simp [Actions.mom2]
  | succ t ih => simp only [Actions.mom2, ih]; ring

theorem adamDir_frozen {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) {t : ℕ} (ht : 1 ≤ t)
    (γ : ℝ) : Actions.adamDir b1 b2 ε (fun _ => γ) t = γ / (|γ| + ε) := by
  have h1 : 1 - b1 ^ t ≠ 0 := (sub_pos.2 (pow_lt_one₀ hb1 hb1' (by omega))).ne'
  have h2 : 1 - b2 ^ t ≠ 0 := (sub_pos.2 (pow_lt_one₀ hb2.le hb2' (by omega))).ne'
  unfold Actions.adamDir
  rw [mom1_frozen, mom2_frozen, mul_div_assoc, div_self h1, mul_one, mul_div_assoc, div_self h2, mul_one,
    Real.sqrt_sq_eq_abs]

/-- Adam's direction on the frozen gradient 1 at step count s. -/
noncomputable def hd (b1 b2 ε : ℝ) (s : ℕ) : ℝ := Actions.adamDir b1 b2 ε (fun _ => (1 : ℝ)) s

/-- The history of t Adam steps on the frozen gradient: the step at count t and the sum of the t - 1 earlier ones. -/
noncomputable def Hist.adam (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) : Hist :=
  { stE := fun _ => -c * hd b1 b2 ε t, grE := fun _ => -∑ s ∈ Finset.Ico 1 t, c * hd b1 b2 ε s,
    stA := fun N => -(c * N ^ (-1 : ℝ)) * hd b1 b2 ε t,
    grA := fun N => -∑ s ∈ Finset.Ico 1 t, c * N ^ (-1 : ℝ) * hd b1 b2 ε s,
    stB := fun N => -(c * N ^ (-1 : ℝ)) * hd b1 b2 ε t,
    grB := fun N => -∑ s ∈ Finset.Ico 1 t, c * N ^ (-1 : ℝ) * hd b1 b2 ε s,
    stO := fun N => -(c * N ^ (-1 : ℝ)) * hd b1 b2 ε t,
    grO := fun N => -∑ s ∈ Finset.Ico 1 t, c * N ^ (-1 : ℝ) * hd b1 b2 ε s }

theorem rpow_sq' (N a : ℝ) (hN0 : 0 ≤ N) : (N ^ a) ^ 2 = N ^ (2 * a) := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN0]
  norm_num [mul_comm]

theorem upper_abs_rpow_sq (c a : ℝ) (e : Exp) (hv : 2 * val A r e = 2 * a) :
    Upper A r (fun N => (fun N : ℝ => |c * N ^ a|) N ^ 2) e := by
  refine ⟨c ^ 2, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) ≤ N := by linarith
  show |c * N ^ a| ^ 2 ≤ c ^ 2 * N ^ (2 * val A r e)
  calc |c * N ^ a| ^ 2 = c ^ 2 * (N ^ a) ^ 2 := by rw [sq_abs, mul_pow]
    _ = c ^ 2 * N ^ (2 * val A r e) := by rw [rpow_sq' N a hN0, hv]
    _ ≤ _ := le_rfl

/-- Training by Adam on the frozen gradient is Adam's step form, with the engine's learning-rate scales. -/
theorem hist_adam (b1 b2 ε : ℝ) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) (t : ℕ) (ht : 1 ≤ t)
    (c : ℝ) (κ : ℝ → ℝ) : PNAdam (wnet κ (Hist.adam b1 b2 ε t c)) A r (PreNorm.width (-1)) := by
  have hu : 2 * val A r (PreNorm.width (-1)) = 2 * (-1 : ℝ) := by rw [val_width]; push_cast; ring
  have hup := upper_abs_rpow_sq c (-1) _ hu
  refine ⟨b1, b2, ε, t, fun _ _ => c, fun _ N => c * N ^ (-1 : ℝ), fun _ N => c * N ^ (-1 : ℝ),
    fun _ N => c * N ^ (-1 : ℝ), fun _ => |c|, fun N => |c * N ^ (-1 : ℝ)|, fun N => |c * N ^ (-1 : ℝ)|,
    fun N => |c * N ^ (-1 : ℝ)|, hb1, hb1', hb2, hb2', hε, ht, fun s _ _ N => ⟨le_rfl, le_rfl, le_rfl, le_rfl⟩,
    ⟨fun _ _ _ _ _ => 1, fun N ω i j => rfl, fun N ω i j => rfl⟩,
    fun l => ⟨fun _ _ _ _ _ => 1, fun N ω i j => rfl, fun N ω i j => rfl⟩,
    fun l => ⟨fun _ _ _ _ _ => 1, fun N ω i j => rfl, fun N ω i j => rfl⟩,
    ⟨fun _ _ _ _ _ => 1, fun N ω i j => rfl, fun N ω i j => rfl⟩, upper_const_sq |c|, hup, hup, hup⟩

theorem hd_eq {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) {s : ℕ} (hs : 1 ≤ s) :
    hd b1 b2 ε s = 1 / (1 + ε) := by
  unfold hd
  rw [adamDir_frozen hb1 hb1' hb2 hb2' hs, abs_one]

/-- **The steps are nonzero**: for c ≠ 0 every group's step is nonzero at every width N > 0 (and every group's grown
    part is nonzero when t >= 2). -/
theorem hist_adam_nonzero {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) {c : ℝ} (hc : c ≠ 0) {N : ℝ} (hN : 0 < N) :
    (Hist.adam b1 b2 ε t c).stE N ≠ 0 ∧ (Hist.adam b1 b2 ε t c).stA N ≠ 0 ∧
    (Hist.adam b1 b2 ε t c).stB N ≠ 0 ∧ (Hist.adam b1 b2 ε t c).stO N ≠ 0 ∧
    (2 ≤ t → (Hist.adam b1 b2 ε t c).grE N ≠ 0 ∧ (Hist.adam b1 b2 ε t c).grA N ≠ 0 ∧
      (Hist.adam b1 b2 ε t c).grB N ≠ 0 ∧ (Hist.adam b1 b2 ε t c).grO N ≠ 0) := by
  have hd1 : 0 < 1 / (1 + ε) := by positivity
  have hp : 0 < N ^ (-1 : ℝ) := Real.rpow_pos_of_pos hN _
  have hcp : c * N ^ (-1 : ℝ) ≠ 0 := mul_ne_zero hc hp.ne'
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
  · show -(c * N ^ (-1 : ℝ)) * hd b1 b2 ε t ≠ 0
    rw [hd_eq hb1 hb1' hb2 hb2' hε ht]
    exact mul_ne_zero (neg_ne_zero.2 hcp) hd1.ne'
  · show -(c * N ^ (-1 : ℝ)) * hd b1 b2 ε t ≠ 0
    rw [hd_eq hb1 hb1' hb2 hb2' hε ht]
    exact mul_ne_zero (neg_ne_zero.2 hcp) hd1.ne'
  · show -(c * N ^ (-1 : ℝ)) * hd b1 b2 ε t ≠ 0
    rw [hd_eq hb1 hb1' hb2 hb2' hε ht]
    exact mul_ne_zero (neg_ne_zero.2 hcp) hd1.ne'
  · exact hsum c hc h2
  · exact hsum _ hcp h2
  · exact hsum _ hcp h2
  · exact hsum _ hcp h2

/-- The alpha = 1 network trained by Adam on the frozen gradient. -/
noncomputable def histNet (b1 b2 ε : ℝ) (t : ℕ) (c : ℝ) : PNNet Om d0 n m d3 :=
  wnet (fun N => N ^ (-1 : ℝ)) (Hist.adam b1 b2 ε t c)

theorem histNet_base0 {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) :
    PNBase0 (histNet b1 b2 ε t c) Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)) :=
  wnet_base0 _ _ _ _ upper_kres_one (hist_adam b1 b2 ε hb1 hb1' hb2 hb2' hε t ht c _)

/-- **`prenorm_trained_one_natural` has instances with a nonzero training history.** -/
theorem witness_one_hist {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε) {t : ℕ}
    (ht : 1 ≤ t) (c : ℝ) :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r ((histNet b1 b2 ε t c).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_one_natural r_nonneg (histNet_base0 hb1 hb1' hb2 hb2' hε ht c) (wnet_isGauss _ _) indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl)
    (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo

end TensorEngine.Rules.TrainedDeep.Witness
