/- The no-atom hypothesis `NullTop` for the relu Adam program: the limit pre-activations h1*_s, h2*_t have no atom
   at the kink 0 (the zero set of relu' arguments).

   * `null_h2`: h2*_t = Z_(fI t) − η Fs_t(…) is affine in the Gaussian coordinate ξ_(fI t) with slope the (nonzero)
     pivot of the forward use, the other terms reading earlier coordinates only (Fubini over one coordinate,
     `stdPi_zero_null_of_affine`);
   * `null_h1_beta0` (Adam without momentum, β₁ = 0): h1*_(s+1) = h1*_s on {h1*_s ≤ 0} (the newest gradient entry is
     0 and Adam's update of a history with newest entry 0 is 0 when β₁ = 0), and on {h1*_s > 0} it is
     h1*_s − η adS(g, newest entry affine in the coordinate ξ_(bI s)), an injective function of the coordinate
     (`ratio_inj`: a ↦ a/(√(D + δa²) + ε) is strictly increasing), so its zero set has one point per section.
     For β₁ > 0 the update keeps moving the pre-activation after a zero gradient entry (momentum): the argument
     needs the level sets of a sum of such functions; proved in round 5 in `NullMom.lean` (`null_h1_mom`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamRelu.PivPos

open MeasureTheory ProbabilityTheory Finset Filter Topology

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open AdamMlp GenX GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### The top-stage row is the stage-K T row -/

section Top

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns}

lemma mStar_eq_pMom : mStar c T Fs Gs = pMom c T Fs Gs (K T) := by
  funext b
  unfold mStar pMom eg
  by_cases hb : b < K T
  · rw [dif_pos hb]
    rfl
  · rw [dif_neg hb]
    unfold GenX.pg
    rw [dif_neg hb]

lemma zStar_eq_top (ξ : Fin (K T) → ℝ) :
    zStar c T Fs Gs ξ = idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T)) := by
  unfold zStar
  rw [mStar_eq_pMom]
  rfl

lemma uStar_eq_top (ξ : Fin (K T) → ℝ) : uStar c T Fs Gs ξ = pRow c T Fs Gs (K T) ξ := rfl

end Top

/-! ### h2 -/

section H2

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs)

include H0

/-- **No atom at 0 for h2*_t** (t ≤ T), from the nonzero pivot of the forward use at step t. -/
theorem null_h2 {t : ℕ} (ht : t ≤ T) (hp : pPiv c T Fs Gs (fI t)) :
    stdPi (K T) {ξ | h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t = 0} = 0 := by
  have hjlt : fI t < K T := by unfold fI K; omega
  set j : Fin (K T) := ⟨fI t, hjlt⟩ with hjdef
  have hL : GenX.pg (pTh c T Fs Gs (K T)) 0 (fI t) (fI t) ≠ 0 := piv_slope_pw H0.pair.prog hjlt hp
  have e : {ξ : Fin (K T) → ℝ | h2 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) t = 0}
      = {ξ | (fun ξ : Fin (K T) → ℝ => h2 c (pRow c T Fs Gs (K T) ξ)
          (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) t) ξ = 0} := by
    ext ξ
    simp only [Set.mem_setOf_eq, zStar_eq_top, uStar_eq_top]
  rw [e]
  refine stdPi_zero_null_of_affine j
    (meas_row H0.pair.prog (Ev := idealZ c Fs Gs) (a := K T) (q := fun u z => h2 c u z t)
      (pw_h2 pw_rowV (E := 3 * t + 1) (fun e _ => H0.pair.pw0Z e) (by omega)))
    fun ξ => ⟨GenX.pg (pTh c T Fs Gs (K T)) 0 (fI t) (fI t),
      h2 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) t
        - GenX.pg (pTh c T Fs Gs (K T)) 0 (fI t) (fI t) * ξ j, hL, fun x => ?_⟩
  have hsh := piv_shift_fI (c := c) (Fs := Fs) (Gs := Gs) (pRow c T Fs Gs (K T) ξ)
    (pRow c T Fs Gs (K T) (Function.update ξ j x)) (pMom c T Fs Gs (K T)) t
    (GenX.pg (pTh c T Fs Gs (K T)) 0 (fI t) (fI t) * (x - ξ j))
    (fun i hi => (piv_row_update_lt ξ j x hi).symm) (piv_row_update_self ξ j x)
  beta_reduce
  rw [hsh.1]
  ring

end H2

/-! ### Adam without momentum: the update is a strictly increasing function of the newest entry -/

section Beta0

variable {c : Cfg}

/-- a ↦ a/(√(D + δa²) + ε) is strictly increasing on [0, ∞). -/
lemma ratio_strict_nonneg {D δ ε : ℝ} (hD : 0 ≤ D) (hδ : 0 < δ) (hε : 0 < ε) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) :
    a / (Real.sqrt (D + δ * a ^ 2) + ε) < b / (Real.sqrt (D + δ * b ^ 2) + ε) := by
  have hb : 0 < b := ha.trans_lt hab
  have hNa : 0 ≤ Real.sqrt (D + δ * a ^ 2) := Real.sqrt_nonneg _
  have hNb : 0 ≤ Real.sqrt (D + δ * b ^ 2) := Real.sqrt_nonneg _
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  have hsq : a * Real.sqrt (D + δ * b ^ 2) ≤ b * Real.sqrt (D + δ * a ^ 2) := by
    have h1 : a * Real.sqrt (D + δ * b ^ 2) = Real.sqrt (a ^ 2 * (D + δ * b ^ 2)) := by
      rw [Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq ha]
    have h2 : b * Real.sqrt (D + δ * a ^ 2) = Real.sqrt (b ^ 2 * (D + δ * a ^ 2)) := by
      rw [Real.sqrt_mul (sq_nonneg b), Real.sqrt_sq hb.le]
    rw [h1, h2]
    refine Real.sqrt_le_sqrt ?_
    have : a ^ 2 ≤ b ^ 2 := by nlinarith
    nlinarith [mul_le_mul_of_nonneg_left this hD]
  nlinarith

lemma ratio_inj {D δ ε : ℝ} (hD : 0 ≤ D) (hδ : 0 < δ) (hε : 0 < ε) :
    Function.Injective fun a : ℝ => a / (Real.sqrt (D + δ * a ^ 2) + ε) := by
  have hmono : StrictMono fun a : ℝ => a / (Real.sqrt (D + δ * a ^ 2) + ε) := by
    intro a b hab
    simp only
    by_cases ha : 0 ≤ a
    · exact ratio_strict_nonneg hD hδ hε ha hab
    · push Not at ha
      by_cases hb : 0 < b
      · have h1 : a / (Real.sqrt (D + δ * a ^ 2) + ε) < 0 :=
          div_neg_of_neg_of_pos ha (by positivity)
        have h2 : 0 < b / (Real.sqrt (D + δ * b ^ 2) + ε) := div_pos hb (by positivity)
        linarith
      · push Not at hb
        have h := ratio_strict_nonneg hD hδ hε (a := -b) (b := -a) (by linarith) (by linarith)
        simp only [neg_sq, neg_div] at h
        linarith
  exact hmono.injective

lemma ema_zero {t : ℕ} (h : Fin (t + 1) → ℝ) : ema 0 h = h (Fin.last t) := by
  rw [piv_ema_split]
  have : (∑ r : Fin t, (1 - (0 : ℝ)) * 0 ^ (t - (r : ℕ)) * h (Fin.castSucc r)) = 0 :=
    Finset.sum_eq_zero fun r _ => by
      rw [zero_pow (by have := r.isLt; omega)]
      ring
  rw [this]
  ring

/-- With β₁ = 0, Adam's update of a history whose newest entry is a is a/(√(D + δa²) + ε), D ≥ 0, δ > 0
    (D and δ depend on the earlier entries only). -/
lemma adS_beta0 (hc : RegR c) (hβ : c.β₁ = 0) {s : ℕ} (g : Fin (s + 1) → ℝ) :
    ∃ D δ : ℝ, 0 ≤ D ∧ 0 < δ ∧ ∀ a : ℝ,
      adS c (fun r : Fin (s + 1) => if (r : ℕ) = s then a else g r)
        = a / (Real.sqrt (D + δ * a ^ 2) + c.ε) := by
  have hβ2 : c.β₂ ^ (s + 1) < 1 := pow_lt_one₀ hc.β₂pos.le hc.β₂lt (by omega)
  have hd : 0 < 1 - c.β₂ ^ (s + 1) := by linarith
  have h1b : 0 < 1 - c.β₂ := by linarith [hc.β₂lt]
  refine ⟨(∑ r : Fin s, (1 - c.β₂) * c.β₂ ^ (s - (r : ℕ)) * (g (Fin.castSucc r) * g (Fin.castSucc r)))
      / (1 - c.β₂ ^ (s + 1)), (1 - c.β₂) / (1 - c.β₂ ^ (s + 1)), ?_, by positivity, fun a => ?_⟩
  · refine div_nonneg (sum_nonneg fun r _ => ?_) hd.le
    exact mul_nonneg (mul_nonneg h1b.le (pow_nonneg hc.β₂pos.le _)) (mul_self_nonneg _)
  · set h : Fin (s + 1) → ℝ := fun r => if (r : ℕ) = s then a else g r with hh
    have hls : h (Fin.last s) = a := by simp [hh]
    have hcs : ∀ r : Fin s, h (Fin.castSucc r) = g (Fin.castSucc r) := fun r => by
      simp [hh, Nat.ne_of_lt r.isLt]
    unfold adS Training.adamUpd
    rw [hβ, ema_zero, hls, piv_ema_split c.β₂ (fun r => h r * h r)]
    simp only [hls, hcs]
    rw [zero_pow (Nat.succ_ne_zero s), sub_zero, div_one]
    have hq : ((∑ r : Fin s, (1 - c.β₂) * c.β₂ ^ (s - (r : ℕ)) * (g (Fin.castSucc r) * g (Fin.castSucc r)))
        + (1 - c.β₂) * (a * a)) / (1 - c.β₂ ^ (s + 1))
        = (∑ r : Fin s, (1 - c.β₂) * c.β₂ ^ (s - (r : ℕ)) * (g (Fin.castSucc r) * g (Fin.castSucc r)))
          / (1 - c.β₂ ^ (s + 1)) + (1 - c.β₂) / (1 - c.β₂ ^ (s + 1)) * a ^ 2 := by ring
    rw [hq]

end Beta0

/-! ### h1 without momentum -/

section H1

variable {c : Cfg} {T : ℕ} {Fs Gs : OuterFns} (H0 : Hyp0 c Fs Gs)

/-- The first-layer pre-activation after the step, with the coordinate j = bI s of the driving row moved. -/
lemma h1_succ_update {a s : ℕ} (ξ : Fin a → ℝ) (j : Fin a) (hj : (j : ℕ) = bI s) (x : ℝ) :
    h1 c (pRow c T Fs Gs a (Function.update ξ j x))
        (idealZ c Fs Gs (pRow c T Fs Gs a (Function.update ξ j x)) (pMom c T Fs Gs a)) (s + 1)
      = h1 c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s
        - c.η * adS c (fun r : Fin (s + 1) => if (r : ℕ) = s then
            (pRow c T Fs Gs a ξ (bI s) + GenX.pg (pTh c T Fs Gs a) 0 (bI s) (bI s) * (x - ξ j)
              - c.η * idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a) (3 * s + 2))
              * c.dact (h1 c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) s)
          else d1 c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) r
            * c.dact (h1 c (pRow c T Fs Gs a ξ) (idealZ c Fs Gs (pRow c T Fs Gs a ξ) (pMom c T Fs Gs a)) r)) := by
  have hself := piv_row_update_self (c := c) (T := T) (Fs := Fs) (Gs := Gs) ξ j x
  rw [hj] at hself
  rw [piv_h1_succ (pRow c T Fs Gs a ξ) _ (pMom c T Fs Gs a) s
    (fun i hi => (piv_row_update_lt ξ j x (by rw [hj]; exact hi)).symm), hself]

/-- The stage-K T first-layer pre-activation h1_s of the driving row ξ. -/
def kap (c : Cfg) (T : ℕ) (Fs Gs : OuterFns) (s : ℕ) (ξ : Fin (K T) → ℝ) : ℝ :=
  h1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) s

include H0 in
/-- **No atom at 0 for h1*_s without momentum** (β₁ = 0; η ≠ 0; the transposed uses have nonzero pivots). -/
theorem null_h1_beta0 (hβ : c.β₁ = 0) (hη : c.η ≠ 0) (hpiv : ∀ t < T, pPiv c T Fs Gs (bI t)) :
    ∀ s ≤ T, stdPi (K T) {ξ | h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) s = 0} = 0 := by
  have e : ∀ s, {ξ : Fin (K T) → ℝ | h1 c (uStar c T Fs Gs ξ) (zStar c T Fs Gs ξ) s = 0}
      = {ξ | kap c T Fs Gs s ξ = 0} := fun s => by
    ext ξ
    simp only [Set.mem_setOf_eq, zStar_eq_top, uStar_eq_top, kap]
  intro s
  induction s with
  | zero =>
      intro _
      rw [e]
      have h0u : 0 < K T := by
        unfold K
        omega
      refine stdPi_zero_null_of_affine (⟨0, h0u⟩ : Fin (K T)) (meas_h1 H0 (K T) 0)
        fun ξ => ⟨1, 0, one_ne_zero, fun x => ?_⟩
      show kap c T Fs Gs 0 (Function.update ξ (⟨0, h0u⟩ : Fin (K T)) x) = 1 * x + 0
      unfold kap
      rw [h1_zero, piv_row_first c T Fs Gs (k := 0) (by norm_num) h0u]
      simp
  | succ s ih =>
      intro hs
      have hsT : s < T := hs
      rw [e]
      have hjlt : bI s < K T := by unfold bI K; omega
      set j : Fin (K T) := ⟨bI s, hjlt⟩ with hjdef
      have hL : GenX.pg (pTh c T Fs Gs (K T)) 0 (bI s) (bI s) ≠ 0 := piv_slope_pw H0.pair.prog hjlt (hpiv s hsT)
      have hN0 := ih hsT.le
      rw [e] at hN0
      have hm0 : Measurable (kap c T Fs Gs s) := meas_h1 H0 (K T) s
      have hm1 : Measurable (kap c T Fs Gs (s + 1)) := meas_h1 H0 (K T) (s + 1)
      -- on {h1_s ≤ 0}, h1_(s+1) = h1_s
      have hstay : ∀ ξ, kap c T Fs Gs s ξ ≤ 0 → kap c T Fs Gs (s + 1) ξ = kap c T Fs Gs s ξ := by
        intro ξ hξ
        unfold kap at hξ ⊢
        rw [h1_succ]
        have hx : c.dact (h1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ)
            (pMom c T Fs Gs (K T))) s) = 0 := by
          rw [H0.hc.dact]
          exact if_neg (not_lt.2 hξ)
        obtain ⟨D, δ, hD, hδ, hform⟩ := adS_beta0 H0.hc hβ (fun r : Fin (s + 1) =>
          d1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) r
            * c.dact (h1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ)
              (pMom c T Fs Gs (K T))) r))
        beta_reduce at hform
        have hhist : (fun r : Fin (s + 1) => d1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs
            (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) r * c.dact (h1 c (pRow c T Fs Gs (K T) ξ)
              (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) r))
            = fun r : Fin (s + 1) => if (r : ℕ) = s then 0 else d1 c (pRow c T Fs Gs (K T) ξ)
              (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) r
              * c.dact (h1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ)
                (pMom c T Fs Gs (K T))) r) := by
          funext r
          by_cases hr : (r : ℕ) = s
          · have : r = ⟨s, Nat.lt_succ_self s⟩ := Fin.ext hr
            subst this
            simp [hx]
          · simp [hr]
        rw [hhist, hform 0]
        simp
      set N2 : Set (Fin (K T) → ℝ) := {ξ | 0 < kap c T Fs Gs s ξ ∧ kap c T Fs Gs (s + 1) ξ = 0} with hN2def
      have hN2m : MeasurableSet N2 :=
        (measurableSet_lt measurable_const hm0).inter (hm1 (measurableSet_singleton 0))
      have hsub : {ξ | kap c T Fs Gs (s + 1) ξ = 0} ⊆ {ξ | kap c T Fs Gs s ξ = 0} ∪ N2 := by
        intro ξ hξ
        simp only [Set.mem_setOf_eq] at hξ
        by_cases hpos : 0 < kap c T Fs Gs s ξ
        · exact Or.inr ⟨hpos, hξ⟩
        · left
          have := hstay ξ (not_lt.1 hpos)
          simp only [Set.mem_setOf_eq]
          linarith
      have hconst : ∀ ξ x, kap c T Fs Gs s (Function.update ξ j x) = kap c T Fs Gs s ξ := fun ξ x => by
        unfold kap
        exact h1_update ξ j x s (by show fI s ≤ bI s; unfold fI bI; omega)
      have hN2 : stdPi (K T) N2 = 0 := by
        refine stdPi_null_of_sections j hN2m fun ξ => ?_
        by_cases hpos : 0 < kap c T Fs Gs s ξ
        · have hDh : c.dact (h1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ)
              (pMom c T Fs Gs (K T))) s) = 1 := by
            rw [H0.hc.dact]
            exact if_pos hpos
          obtain ⟨D, δ, hD, hδ, hform⟩ := adS_beta0 H0.hc hβ (fun r : Fin (s + 1) =>
            d1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T))) r
              * c.dact (h1 c (pRow c T Fs Gs (K T) ξ) (idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ)
                (pMom c T Fs Gs (K T))) r))
          beta_reduce at hform
          have hψinj : Function.Injective (fun a : ℝ => a / (Real.sqrt (D + δ * a ^ 2) + c.ε)) :=
            ratio_inj hD hδ H0.hc.εpos
          have hq : ∀ x : ℝ, kap c T Fs Gs (s + 1) (Function.update ξ j x) = 0 →
              c.η * ((pRow c T Fs Gs (K T) ξ (bI s) + GenX.pg (pTh c T Fs Gs (K T)) 0 (bI s) (bI s) * (x - ξ j)
                - c.η * idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T)) (3 * s + 2)) * 1
                / (Real.sqrt (D + δ * ((pRow c T Fs Gs (K T) ξ (bI s) + GenX.pg (pTh c T Fs Gs (K T)) 0 (bI s) (bI s)
                  * (x - ξ j) - c.η * idealZ c Fs Gs (pRow c T Fs Gs (K T) ξ) (pMom c T Fs Gs (K T)) (3 * s + 2)) * 1)
                  ^ 2) + c.ε))
              = kap c T Fs Gs s ξ := by
            intro x hx
            unfold kap at hx ⊢
            rw [h1_succ_update ξ j rfl x, hDh, hform] at hx
            linarith
          refine measure_mono_null (t := {x : ℝ | kap c T Fs Gs (s + 1) (Function.update ξ j x) = 0}) ?_ ?_
          · intro x hx
            exact hx.2
          have hsub1 : Set.Subsingleton {x : ℝ | kap c T Fs Gs (s + 1) (Function.update ξ j x) = 0} := by
            intro x1 hx1 x2 hx2
            have h1' := hq x1 hx1
            have h2' := hq x2 hx2
            have h3 := mul_left_cancel₀ hη (h1'.trans h2'.symm)
            have h4 := hψinj h3
            have h5 : GenX.pg (pTh c T Fs Gs (K T)) 0 (bI s) (bI s) * (x1 - ξ j)
                = GenX.pg (pTh c T Fs Gs (K T)) 0 (bI s) (bI s) * (x2 - ξ j) := by linarith
            have h6 := mul_left_cancel₀ hL h5
            linarith
          exact hsub1.measure_zero volume
        · have : {x : ℝ | Function.update ξ j x ∈ N2} = ∅ := by
            ext x
            simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, hN2def]
            intro hx
            apply hpos
            have := hx.1
            rwa [hconst ξ x] at this
          rw [this]
          simp
      exact measure_mono_null hsub (measure_union_null hN0 hN2)

end H1

end TensorEngine.Programs.AdamRelu
