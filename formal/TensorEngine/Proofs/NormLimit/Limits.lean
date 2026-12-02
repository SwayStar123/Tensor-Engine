/- The executed normalised network's forward and backward quantities converge, with the engine's norm rules in the limit
   (`normNet_executed_limits`; `Final.lean` has the finite-width identity). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Final
import TensorEngine.Proofs.NormLimit.Limit

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX
open Limits (PseudoLipschitz)

/-- The limit of the norm backward's mean square from the limits of υ = ms(γ δx1), τ = ⟨γ δx1, a⟩_n, μ = ms(a). -/
def dAStar (ε υ τ μ : ℝ) : ℝ := υ / (μ + ε) - τ ^ 2 * (μ + 2 * ε) / (μ + ε) ^ 3

lemma dAStar_le {ε υ τ μ : ℝ} (hε : 0 < ε) (hμ : 0 ≤ μ) : dAStar ε υ τ μ ≤ υ / (μ + ε) := by
  unfold dAStar
  have : 0 ≤ τ ^ 2 * (μ + 2 * ε) / (μ + ε) ^ 3 := by positivity
  linarith

lemma dAStar_eq_iff {ε υ τ μ : ℝ} (hε : 0 < ε) (hμ : 0 ≤ μ) : dAStar ε υ τ μ = υ / (μ + ε) ↔ τ = 0 := by
  unfold dAStar
  have hp : 0 < (μ + 2 * ε) / (μ + ε) ^ 3 := by positivity
  constructor
  · intro h
    have h0 : τ ^ 2 * ((μ + 2 * ε) / (μ + ε) ^ 3) = 0 := by
      have : τ ^ 2 * (μ + 2 * ε) / (μ + ε) ^ 3 = 0 := by linarith
      rw [mul_div_assoc] at this
      exact this
    rcases mul_eq_zero.1 h0 with h1 | h1
    · exact pow_eq_zero_iff (two_ne_zero) |>.1 h1
    · exact absurd h1 hp.ne'
  · intro h
    simp [h]

variable {act dact dl : ℝ → ℝ} {B : ℝ}

/-- **The executed normalised network at infinite width.** For ε > 0 and every step t ≤ T of the μP SGD training (T steps,
    `stateN`), with μ*, τ*, υ* the limit moments of μ_t = ms(act(h1_t)), τ_t = ⟨γ δx1_t, act(h1_t)⟩_n, υ_t = ms(γ δx1_t):
    the executed output, the norm's output scale, the gradient arriving at the norm and the gradient leaving it converge. -/
theorem normNet_executed_limits (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)
    {ε : ℝ} (hε : 0 < ε) (η γ : ℝ) (T : ℕ) {t : ℕ} (htT : t ≤ T) :
    let μs := momStarN act dact dl (sN ε) η γ T (muI T t)
    let τs := momStarN act dact dl (sN ε) η γ T (tauI T t)
    let υs := momStarN act dact dl (sN ε) η γ T (upI T t)
    0 ≤ μs ∧
    CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => netOutN act ε (fun _ => γ)
        (stateN act dact dl (sN ε) ε η γ T Ws t).2.1 (stateN act dact dl (sN ε) ε η γ T Ws t).1
        (stateN act dact dl (sN ε) ε η γ T Ws t).2.2 ![1, 0]) (momStarN act dact dl (sN ε) η γ T (oI T t)) ∧
    CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => Ops.meanSquare n
        (netAN act (stateN act dact dl (sN ε) ε η γ T Ws t).1 ![1, 0])) μs ∧
    CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => Ops.meanSquare n
        (netX1 act ε (fun _ => γ) (stateN act dact dl (sN ε) ε η γ T Ws t).1 ![1, 0])) (γ ^ 2 * (μs / (μs + ε))) ∧
    CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => Ops.meanSquare n (fun j => γ *
        netDx1N act dact dl ε (fun _ => γ) (stateN act dact dl (sN ε) ε η γ T Ws t).2.1
          (stateN act dact dl (sN ε) ε η γ T Ws t).1 (stateN act dact dl (sN ε) ε η γ T Ws t).2.2 ![1, 0] j)) υs ∧
    CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => (∑ j, γ *
        netDx1N act dact dl ε (fun _ => γ) (stateN act dact dl (sN ε) ε η γ T Ws t).2.1
          (stateN act dact dl (sN ε) ε η γ T Ws t).1 (stateN act dact dl (sN ε) ε η γ T Ws t).2.2 ![1, 0] j
        * netAN act (stateN act dact dl (sN ε) ε η γ T Ws t).1 ![1, 0] j) / n) τs ∧
    CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => Ops.meanSquare n
        (netDAN act dact dl ε (fun _ => γ) (stateN act dact dl (sN ε) ε η γ T Ws t).2.1
          (stateN act dact dl (sN ε) ε η γ T Ws t).1 (stateN act dact dl (sN ε) ε η γ T Ws t).2.2 ![1, 0]))
      (dAStar ε υs τs μs) ∧
    momStarN act dact dl (sN ε) η γ T (dI T t) = dAStar ε υs τs μs ∧
    dAStar ε υs τs μs ≤ υs / (μs + ε) ∧ (dAStar ε υs τs μs = υs / (μs + ε) ↔ τs = 0) := by
  intro μs τs υs
  have hlim := (normNet_limit ha hd hB hl (sN_lip hε) η γ T).2
  have hMo : ∀ b ≤ kN T, CvP (fun n => matsLaw (kN T + 1) n)
      (fun n Ws => MoN act dact dl (sN ε) η γ T Ws b) (momStarN act dact dl (sN ε) η γ T b) :=
    fun b hb ζ hζ => hlim b hb ζ hζ
  have hkμ : muI T t ≤ kN T := (idx_lt_kN T (by unfold bzN; omega) htT).le
  have hkτ : tauI T t ≤ kN T := (idx_lt_kN T (by unfold bzN; omega) htT).le
  have hkυ : upI T t ≤ kN T := (idx_lt_kN T (by unfold bzN; omega) htT).le
  have hko : oI T t ≤ kN T := (idx_lt_kN T (by unfold bzN; omega) htT).le
  have hkd : dI T t ≤ kN T := (idx_lt_kN T (by unfold bzN; omega) htT).le
  have hμ := hMo _ hkμ
  have hτ := hMo _ hkτ
  have hυ := hMo _ hkυ
  have hμ0 : 0 ≤ μs := CvP.nonneg hμ fun n Ws => MoN_mu_nonneg act dact dl ε η γ T Ws htT
  have hR : μs + ε ≠ 0 := by linarith
  have hmoms : ∀ {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ), True := fun _ => trivial
  have hid := fun {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ) =>
    stateN_identity (scaleOK_sN act dact dl ε η γ T Ws) htT
  -- finite-width facts about the executed quantities
  have e_out : ∀ {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ), netOutN act ε (fun _ => γ)
      (stateN act dact dl (sN ε) ε η γ T Ws t).2.1 (stateN act dact dl (sN ε) ε η γ T Ws t).1
      (stateN act dact dl (sN ε) ε η γ T Ws t).2.2 ![1, 0] = MoN act dact dl (sN ε) η γ T Ws (oI T t) :=
    fun Ws => (hid Ws).1
  have e_mu : ∀ {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ), Ops.meanSquare n
      (netAN act (stateN act dact dl (sN ε) ε η γ T Ws t).1 ![1, 0]) = MoN act dact dl (sN ε) η γ T Ws (muI T t) :=
    fun Ws => (hid Ws).2.2.2.2.2.2.2.2
  have e_x1 : ∀ {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ), Ops.meanSquare n
      (netX1 act ε (fun _ => γ) (stateN act dact dl (sN ε) ε η γ T Ws t).1 ![1, 0])
      = γ ^ 2 * (MoN act dact dl (sN ε) η γ T Ws (muI T t) / (MoN act dact dl (sN ε) η γ T Ws (muI T t) + ε)) := by
    intro n Ws
    have h := (rms_norm_output_identity_holds n ε γ
      (netAN act (stateN act dact dl (sN ε) ε η γ T Ws t).1 ![1, 0]) hε.le
      (add_pos_of_nonneg_of_pos (Ops.meanSquare_nonneg _ _) hε)).1
    rw [e_mu] at h
    exact h
  have e_up : ∀ {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ), Ops.meanSquare n (fun j => γ *
      netDx1N act dact dl ε (fun _ => γ) (stateN act dact dl (sN ε) ε η γ T Ws t).2.1
        (stateN act dact dl (sN ε) ε η γ T Ws t).1 (stateN act dact dl (sN ε) ε η γ T Ws t).2.2 ![1, 0] j)
      = MoN act dact dl (sN ε) η γ T Ws (upI T t) := by
    intro n Ws
    rw [MoN_up act dact dl (sN ε) η γ T Ws htT, Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [(hid Ws).2.2.2.2.2.2.1 j, sq]
  have e_tau : ∀ {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ), (∑ j, γ *
      netDx1N act dact dl ε (fun _ => γ) (stateN act dact dl (sN ε) ε η γ T Ws t).2.1
        (stateN act dact dl (sN ε) ε η γ T Ws t).1 (stateN act dact dl (sN ε) ε η γ T Ws t).2.2 ![1, 0] j
      * netAN act (stateN act dact dl (sN ε) ε η γ T Ws t).1 ![1, 0] j) / n
      = MoN act dact dl (sN ε) η γ T Ws (tauI T t) := by
    intro n Ws
    have hI := invN_all (scaleOK_sN act dact dl ε η γ T Ws) t htT
    rw [MoN_tau act dact dl (sN ε) η γ T Ws htT]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [(hid Ws).2.2.2.2.2.2.1 j, invN_a hI]
  have e_dA : ∀ {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ), Ops.meanSquare n
      (netDAN act dact dl ε (fun _ => γ) (stateN act dact dl (sN ε) ε η γ T Ws t).2.1
        (stateN act dact dl (sN ε) ε η γ T Ws t).1 (stateN act dact dl (sN ε) ε η γ T Ws t).2.2 ![1, 0])
      = MoN act dact dl (sN ε) η γ T Ws (dI T t) := by
    intro n Ws
    rw [MoN_d act dact dl (sN ε) η γ T Ws htT, Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [(hid Ws).2.2.2.2.2.2.2.1 j, sq]
  -- limits
  have h_x1 : CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => γ ^ 2 * (MoN act dact dl (sN ε) η γ T Ws (muI T t)
      / (MoN act dact dl (sN ε) η γ T Ws (muI T t) + ε))) (γ ^ 2 * (μs / (μs + ε))) :=
    hμ.comp (fun x => γ ^ 2 * (x / (x + ε)))
      (continuousAt_const.mul (continuousAt_id.div (continuousAt_id.add continuousAt_const) hR))
  have h_form : CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => dAStar ε
      (MoN act dact dl (sN ε) η γ T Ws (upI T t)) (MoN act dact dl (sN ε) η γ T Ws (tauI T t))
      (MoN act dact dl (sN ε) η γ T Ws (muI T t))) (dAStar ε υs τs μs) := by
    have hμε : CvP (fun n => matsLaw (kN T + 1) n)
        (fun n Ws => MoN act dact dl (sN ε) η γ T Ws (muI T t) + ε) (μs + ε) := hμ.add (CvP.const ε)
    have hμ2 : CvP (fun n => matsLaw (kN T + 1) n)
        (fun n Ws => MoN act dact dl (sN ε) η γ T Ws (muI T t) + 2 * ε) (μs + 2 * ε) := hμ.add (CvP.const (2 * ε))
    have hden : CvP (fun n => matsLaw (kN T + 1) n)
        (fun n Ws => (MoN act dact dl (sN ε) η γ T Ws (muI T t) + ε) * (MoN act dact dl (sN ε) η γ T Ws (muI T t) + ε)
          * (MoN act dact dl (sN ε) η γ T Ws (muI T t) + ε)) ((μs + ε) * (μs + ε) * (μs + ε)) :=
      (hμε.mul hμε).mul hμε
    have hnum : CvP (fun n => matsLaw (kN T + 1) n)
        (fun n Ws => MoN act dact dl (sN ε) η γ T Ws (tauI T t) * MoN act dact dl (sN ε) η γ T Ws (tauI T t)
          * (MoN act dact dl (sN ε) η γ T Ws (muI T t) + 2 * ε)) (τs * τs * (μs + 2 * ε)) :=
      (hτ.mul hτ).mul hμ2
    have h1 := hυ.div hμε hR
    have h2 := hnum.div hden (by positivity)
    have h3 := h1.sub h2
    refine CvP.congr_lim ?_ (CvP.congr (fun n Ws => ?_) h3)
    · unfold dAStar
      ring
    · unfold dAStar
      ring
  have h_dA : CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => Ops.meanSquare n
      (netDAN act dact dl ε (fun _ => γ) (stateN act dact dl (sN ε) ε η γ T Ws t).2.1
        (stateN act dact dl (sN ε) ε η γ T Ws t).1 (stateN act dact dl (sN ε) ε η γ T Ws t).2.2 ![1, 0]))
      (dAStar ε υs τs μs) :=
    CvP.congr (fun n Ws => (ms_dA_formula act dact dl ε η γ T Ws hε htT).symm) h_form
  have h_dI : CvP (fun n => matsLaw (kN T + 1) n) (fun n Ws => MoN act dact dl (sN ε) η γ T Ws (dI T t))
      (dAStar ε υs τs μs) := CvP.congr (fun n Ws => e_dA Ws) h_dA
  refine ⟨hμ0, CvP.congr (fun n Ws => (e_out Ws).symm) (hMo _ hko), CvP.congr (fun n Ws => (e_mu Ws).symm) hμ,
    CvP.congr (fun n Ws => (e_x1 Ws).symm) h_x1, CvP.congr (fun n Ws => (e_up Ws).symm) hυ,
    CvP.congr (fun n Ws => (e_tau Ws).symm) hτ, h_dA, CvP.unique (hMo _ hkd) h_dI,
    dAStar_le hε hμ0, dAStar_eq_iff hε hμ0⟩

end TensorEngine.Programs.NormNet
