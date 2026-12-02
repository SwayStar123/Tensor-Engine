/- ε = 0 at initialisation, the limit theorem (`normNet_init_eps0`; definitions and the truncated scale in `Eps0.lean`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.Eps0
import TensorEngine.Proofs.NormLimit.Limits

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Gen

variable (act dact dl s : ℝ → ℝ) (ε η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

local notation "Mo" => MoN act dact dl s η γ T Ws
local notation "St" => stateN act dact dl s ε η γ T Ws

/-- The finite-width norm backward identity in terms of the program's moments, for any scale function satisfying the
    scale hypothesis at this weight (`ScaleOK`) and ε ≥ 0 with ms(a) + ε > 0 (`ms_dA_formula` for ε > 0). -/
lemma ms_dA_formula_gen (hε : 0 ≤ ε) (hS : ScaleOK act dact dl s ε η γ T Ws) {t : ℕ} (htT : t ≤ T)
    (hR : 0 < Mo (muI T t) + ε) :
    Ops.meanSquare n (netDAN act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0])
      = Mo (upI T t) / (Mo (muI T t) + ε)
        - Mo (tauI T t) ^ 2 * (Mo (muI T t) + 2 * ε) / (Mo (muI T t) + ε) ^ 3 := by
  have hI := invN_all hS t htT
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [Ops.meanSquare_eq, MoN_up act dact dl s η γ T Ws htT, MoN_tau act dact dl s η γ T Ws htT]
  have hR' : 0 < Ops.meanSquare n (netAN act (St t).1 ![1, 0]) + ε := by
    rw [invN_ms hI htT]; exact hR
  have h := (rms_norm_backward_identity_holds n ε (fun j => netDx1N act dact dl ε (fun _ => γ)
    (St t).2.1 (St t).1 (St t).2.2 ![1, 0] j * γ) (netAN act (St t).1 ![1, 0]) hn hε hR').1
  have hdA : netDAN act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0]
      = Ops.rmsnormVjp ε (fun j => netDx1N act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0] j * γ)
          (netAN act (St t).1 ![1, 0]) := rfl
  rw [hdA, h, invN_ms hI htT]
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have hup : Ops.meanSquare n (fun j => netDx1N act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0] j * γ)
      = Mo (upI T t) := by
    rw [MoN_up act dact dl s η γ T Ws htT, Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [invN_dx1 hI hS htT, sq]
    ring
  have htau : ∑ j, netDx1N act dact dl ε (fun _ => γ)
      (St t).2.1 (St t).1 (St t).2.2 ![1, 0] j * γ * netAN act (St t).1 ![1, 0] j = n * Mo (tauI T t) := by
    rw [MoN_tau act dact dl s η γ T Ws htT]
    field_simp
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [invN_dx1 hI hS htT, invN_a hI]
    ring
  rw [hup, htau]
  have hR'' : Mo (muI T t) + ε ≠ 0 := hR.ne'
  field_simp
  ring

end Gen

section Main

variable {act dact dl : ℝ → ℝ} {B : ℝ}

/-- The truncated program's executed quantities at ε = 0 and t = 0 (the auxiliary form of `normNet_init_eps0`, for a
    truncation level δ ∈ (0, E act(Z)²)). -/
theorem init_eps0_aux (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) {δ : ℝ} (hδ : 0 < δ)
    (hδμ : δ < ∫ z, act z * act z ∂(gaussianReal 0 1)) (η γ : ℝ) :
    let μs := ∫ z, act z * act z ∂(gaussianReal 0 1)
    let τs := momStarN act dact dl (sD δ) η γ 0 (tauI 0 0)
    let υs := momStarN act dact dl (sD δ) η γ 0 (upI 0 0)
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
        (netAN act (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).1 ![1, 0])) μs ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
        (netX1 act 0 (fun _ => γ) (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).1 ![1, 0])) (γ ^ 2) ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n (fun j => γ *
        netDx1N act dact dl 0 (fun _ => γ)
          (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).2.1 (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).1
          (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).2.2 ![1, 0] j)) υs ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => (∑ j, γ *
        netDx1N act dact dl 0 (fun _ => γ)
          (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).2.1 (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).1
          (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).2.2 ![1, 0] j
        * netAN act (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).1 ![1, 0] j) / n) τs ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
        (netDAN act dact dl 0 (fun _ => γ)
          (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).2.1 (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).1
          (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).2.2 ![1, 0])) (dAStar 0 υs τs μs) := by
  intro μs τs υs
  have hlim := (normNet_limit ha hd hB hl (sD_lip hδ) η γ 0).2
  have hMo : ∀ b ≤ kN 0, CvP (fun n => matsLaw (kN 0 + 1) n)
      (fun n Ws => MoN act dact dl (sD δ) η γ 0 Ws b) (momStarN act dact dl (sD δ) η γ 0 b) :=
    fun b hb ζ hζ => hlim b hb ζ hζ
  have hk : ∀ {p : ℕ}, p < bzN 0 → idxN 0 0 p ≤ kN 0 := fun {p} hp => (idx_lt_kN 0 hp le_rfl).le
  have hμs : momStarN act dact dl (sD δ) η γ 0 (muI 0 0) = μs := momStarN_mu_zero act dact dl (sD δ) η γ 0 ha
  have hμ := hMo (muI 0 0) (hk (by unfold bzN; omega))
  rw [hμs] at hμ
  have hτ := hMo (tauI 0 0) (hk (by unfold bzN; omega))
  have hυ := hMo (upI 0 0) (hk (by unfold bzN; omega))
  have hμpos : 0 < μs := lt_trans hδ hδμ
  -- the bad event: μ_0 < δ
  set Bn : (n : ℕ) → Set (Idx (kN 0 + 1) n → ℝ) :=
    fun n => {Ws | MoN act dact dl (sD δ) η γ 0 Ws (muI 0 0) < δ} with hBn
  have hBprob : Tendsto (fun n => matsLaw (kN 0 + 1) n (Bn n)) atTop (𝓝 0) := by
    have h := hμ (μs - δ) (by linarith)
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h (fun _ => zero_le) fun n => ?_
    refine measure_mono fun Ws hW => ?_
    simp only [hBn, Set.mem_setOf_eq] at hW ⊢
    rw [abs_sub_comm, abs_of_pos (by linarith)]
    linarith
  have good : ∀ (n : ℕ) (Ws : Idx (kN 0 + 1) n → ℝ), Ws ∉ Bn n → ScaleOK act dact dl (sD δ) 0 η γ 0 Ws := by
    intro n Ws hW t ht
    have : t = 0 := by omega
    subst this
    exact sD_of_le (not_lt.1 hW)
  have hmupos : ∀ (n : ℕ) (Ws : Idx (kN 0 + 1) n → ℝ), Ws ∉ Bn n → 0 < MoN act dact dl (sD δ) η γ 0 Ws (muI 0 0) := by
    intro n Ws hW
    exact lt_of_lt_of_le hδ (not_lt.1 hW)
  have hid := fun (n : ℕ) (Ws : Idx (kN 0 + 1) n → ℝ) (hW : Ws ∉ Bn n) =>
    stateN_identity (ε := 0) (good n Ws hW) (le_refl 0)
  refine ⟨cvp_of_good hBprob (fun n Ws hW => (hid n Ws hW).2.2.2.2.2.2.2.2) hμ, ?_, ?_, ?_, ?_⟩
  · -- the norm's output: ms(x1) = γ² μ/μ = γ²
    refine cvp_of_good hBprob (Y := fun n Ws => γ ^ 2 * (MoN act dact dl (sD δ) η γ 0 Ws (muI 0 0)
        / (MoN act dact dl (sD δ) η γ 0 Ws (muI 0 0) + 0))) (fun n Ws hW => ?_) ?_
    · have hpos : 0 < Ops.meanSquare n
          (netAN act (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).1 ![1, 0]) + 0 := by
        rw [add_zero, (hid n Ws hW).2.2.2.2.2.2.2.2]
        exact hmupos n Ws hW
      have h := (rms_norm_output_identity_holds n 0 γ
        (netAN act (stateN act dact dl (sD δ) 0 η γ 0 Ws 0).1 ![1, 0]) le_rfl hpos).1
      rw [(hid n Ws hW).2.2.2.2.2.2.2.2] at h
      exact h
    · have := hμ.comp (fun x => γ ^ 2 * (x / (x + 0)))
        (continuousAt_const.mul (continuousAt_id.div (continuousAt_id.add continuousAt_const) (by simpa using hμpos.ne')))
      refine CvP.congr_lim ?_ this
      rw [add_zero, div_self hμpos.ne', mul_one]
  · refine cvp_of_good hBprob (fun n Ws hW => ?_) hυ
    rw [MoN_up act dact dl (sD δ) η γ 0 Ws le_rfl, Ops.meanSquare_eq]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [(hid n Ws hW).2.2.2.2.2.2.1 j, sq]
  · refine cvp_of_good hBprob (fun n Ws hW => ?_) hτ
    have hI := invN_all (good n Ws hW) 0 le_rfl
    rw [MoN_tau act dact dl (sD δ) η γ 0 Ws le_rfl]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [(hid n Ws hW).2.2.2.2.2.2.1 j, invN_a hI]
  · have hden : CvP (fun n => matsLaw (kN 0 + 1) n)
        (fun n Ws => (MoN act dact dl (sD δ) η γ 0 Ws (muI 0 0) + 0) * (MoN act dact dl (sD δ) η γ 0 Ws (muI 0 0) + 0)
          * (MoN act dact dl (sD δ) η γ 0 Ws (muI 0 0) + 0)) ((μs + 0) * (μs + 0) * (μs + 0)) :=
      ((hμ.add (CvP.const 0)).mul (hμ.add (CvP.const 0))).mul (hμ.add (CvP.const 0))
    have hnum : CvP (fun n => matsLaw (kN 0 + 1) n)
        (fun n Ws => MoN act dact dl (sD δ) η γ 0 Ws (tauI 0 0) * MoN act dact dl (sD δ) η γ 0 Ws (tauI 0 0)
          * (MoN act dact dl (sD δ) η γ 0 Ws (muI 0 0) + 2 * 0)) (momStarN act dact dl (sD δ) η γ 0 (tauI 0 0)
            * momStarN act dact dl (sD δ) η γ 0 (tauI 0 0) * (μs + 2 * 0)) :=
      (hτ.mul hτ).mul (hμ.add (CvP.const (2 * 0)))
    have h1 := hυ.div (hμ.add (CvP.const 0)) (by simpa using hμpos.ne')
    have h2 := hnum.div hden (by simpa using hμpos.ne')
    have h3 := h1.sub h2
    refine cvp_of_good hBprob (Y := fun n Ws => dAStar 0 (MoN act dact dl (sD δ) η γ 0 Ws (upI 0 0))
        (MoN act dact dl (sD δ) η γ 0 Ws (tauI 0 0)) (MoN act dact dl (sD δ) η γ 0 Ws (muI 0 0))) (fun n Ws hW => ?_)
      (CvP.congr_lim ?_ (CvP.congr (fun n Ws => ?_) h3))
    · have := ms_dA_formula_gen act dact dl (sD δ) 0 η γ 0 Ws le_rfl (good n Ws hW) (t := 0) le_rfl
        (by simpa using hmupos n Ws hW)
      rw [this]
      rfl
    · unfold dAStar
      ring
    · unfold dAStar
      ring

/-- **The RMSNorm with eps = 0 at initialisation.** act Lipschitz and not identically 0, act' bounded Lipschitz, ℓ' Lipschitz:
    the executed network's initial state (any scale function s: the state at step 0 is the program's first two G-vars and
    W_0) has ms(act(h1)) → μ* = E act(Z)² > 0, ms(x1) → γ² and ms(dA) → υ*/μ* − τ*²/μ*², with υ*, τ* the limits of
    ms(γ δx1), ⟨γ δx1, a⟩_n. -/
theorem normNet_init_eps0 (ha : Lip act) (hd : Lip dact) (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl)
    (hne : ∃ x, act x ≠ 0) (η γ : ℝ) (s : ℝ → ℝ) :
    ∃ μs τs υs : ℝ, μs = ∫ z, act z * act z ∂(gaussianReal 0 1) ∧ 0 < μs ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
        (netAN act (stateN act dact dl s 0 η γ 0 Ws 0).1 ![1, 0])) μs ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
        (netX1 act 0 (fun _ => γ) (stateN act dact dl s 0 η γ 0 Ws 0).1 ![1, 0])) (γ ^ 2) ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n (fun j => γ *
        netDx1N act dact dl 0 (fun _ => γ) (stateN act dact dl s 0 η γ 0 Ws 0).2.1 (stateN act dact dl s 0 η γ 0 Ws 0).1
          (stateN act dact dl s 0 η γ 0 Ws 0).2.2 ![1, 0] j)) υs ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => (∑ j, γ *
        netDx1N act dact dl 0 (fun _ => γ) (stateN act dact dl s 0 η γ 0 Ws 0).2.1 (stateN act dact dl s 0 η γ 0 Ws 0).1
          (stateN act dact dl s 0 η γ 0 Ws 0).2.2 ![1, 0] j
        * netAN act (stateN act dact dl s 0 η γ 0 Ws 0).1 ![1, 0] j) / n) τs ∧
    CvP (fun n => matsLaw (kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
        (netDAN act dact dl 0 (fun _ => γ) (stateN act dact dl s 0 η γ 0 Ws 0).2.1 (stateN act dact dl s 0 η γ 0 Ws 0).1
          (stateN act dact dl s 0 η γ 0 Ws 0).2.2 ![1, 0])) (dAStar 0 υs τs μs) := by
  have hμpos := muStar_pos ha hne
  set μs := ∫ z, act z * act z ∂(gaussianReal 0 1) with hμs
  have hδ : 0 < μs / 2 := by linarith
  obtain ⟨c1, c2, c3, c4, c5⟩ := init_eps0_aux ha hd hB hl hδ (by linarith) η γ
  have ind : ∀ {n : ℕ} (Ws : Idx (kN 0 + 1) n → ℝ), stateN act dact dl (sD (μs / 2)) 0 η γ 0 Ws 0
      = stateN act dact dl s 0 η γ 0 Ws 0 := fun {n} Ws => stateN_zero_indep act dact dl η γ 0 Ws _ _ 0
  refine ⟨μs, momStarN act dact dl (sD (μs / 2)) η γ 0 (tauI 0 0), momStarN act dact dl (sD (μs / 2)) η γ 0 (upI 0 0),
    rfl, hμpos, ?_, ?_, ?_, ?_, ?_⟩
  · exact CvP.congr (fun n Ws => by rw [ind Ws]) c1
  · exact CvP.congr (fun n Ws => by rw [ind Ws]) c2
  · exact CvP.congr (fun n Ws => by rw [ind Ws]) c3
  · exact CvP.congr (fun n Ws => by rw [ind Ws]) c4
  · exact CvP.congr (fun n Ws => by rw [ind Ws]) c5

end Main

end TensorEngine.Programs.NormNet
