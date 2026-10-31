/- The one-hidden-layer network (k = 1) after one step at x*, exactly at every width: the input layer's step is the
   response Λ = `lamK` to the normalised backprop entry (`hStep_one`), and the output change is the readout's
   coherence plus its own update (`f1_sub_f0`). -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Soundness.K1Init
import TensorEngine.Soundness.StableBasic

noncomputable section

namespace TensorEngine.Soundness

/-- A positive gradient scale only rescales the entry: `dir ε₀ r g = dir ε₀ 1 (g / r)`. -/
private lemma dir_div (o : Opt) {r : ℝ} (hr : 0 < r) (ε g : ℝ) : o.dir ε r g = o.dir ε 1 (g / r) := by
  have := Opt.dir_smul o hr ε 1 (g / r)
  rwa [mul_one, mul_div_cancel₀ _ hr.ne'] at this

variable {d : ℕ} (S : Setup 1 d)

/-! ### The step of the input layer -/

private lemma arg_eq {ℓ s m A ρ rx W X : ℝ} (hℓ : ℓ = s * m) (hm : m ≠ 0) (hA : A ≠ 0) (hρ : ρ ≠ 0)
    (hrx : rx ≠ 0) : ℓ * (A * W * X) / (m * (A * ρ) * rx) = s * (W / ρ * (X / rx)) := by
  subst hℓ
  field_simp

private lemma sign_mul_abs_eq {ℓ : ℝ} (h : ℓ ≠ 0) :
    ℓ = Real.sign ℓ * |ℓ| ∧ (Real.sign ℓ = 1 ∨ Real.sign ℓ = -1) := by
  rcases lt_or_gt_of_ne h with h | h
  · simp [Real.sign_of_neg h, abs_of_neg h]
  · simp [Real.sign_of_pos h, abs_of_pos h]

/-- The backprop vector at init is the readout's scale times `w_j = Z_out,j φ'(h_j)`. -/
private lemma bp_eq_smul {n : ℕ} (z : Par 1 d n → ℝ) :
    S.bp (S.init (xstar 1) z) 0 = fun j => (S.c (Fin.last 1, .sigma) * (n : ℝ) ^ xstar 1 (Fin.last 1, .sigma)) *
      (z (.inr (.inr j)) * deriv S.φ (S.hInit (xstar 1) z 0 j)) :=
  funext fun j => by
    rw [bp_one]
    ring

lemma hStep_one (hS : Hyp S) {n : ℕ} (hn : 0 < n) (z : Par 1 d n → ℝ)
    (hr : layerRms (S.grad (S.init (xstar 1) z)) 0 ≠ 0) (i : Fin n) :
    S.hStep (xstar 1) z 0 i = S.hInit (xstar 1) z 0 i -
      Real.sign (deriv S.ℓ (S.f0 (xstar 1) z)) *
        S.lamK (z (.inr (.inr i)) * deriv S.φ (S.hInit (xstar 1) z 0 i) /
          rms fun j => z (.inr (.inr j)) * deriv S.φ (S.hInit (xstar 1) z 0 j)) := by
  set θ0 := S.init (xstar 1) z with hθ0
  set ℓ0 := deriv S.ℓ (S.f0 (xstar 1) z) with hℓ0
  set w : Fin n → ℝ := fun j => z (.inr (.inr j)) * deriv S.φ (S.hInit (xstar 1) z 0 j) with hw
  set A := S.c (Fin.last 1, .sigma) * (n : ℝ) ^ xstar 1 (Fin.last 1, .sigma) with hA
  have hA0 : 0 < A := mul_pos (hS.consts _) (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _)
  have hbp : S.bp θ0 0 = fun j => A * w j := bp_eq_smul S z
  have hrbp : rms (S.bp θ0 0) = A * rms w := by
    rw [hbp, rms_smul, abs_of_pos hA0]
  have hℓ : ℓ0 = deriv S.ℓ (S.out θ0 θ0 0) := rfl
  have hr' := hr
  rw [S.layerRms_grad_in hS, ← hℓ, hrbp] at hr'
  obtain ⟨h1, hrx⟩ := mul_ne_zero_iff.1 hr'
  obtain ⟨hl0, h2⟩ := mul_ne_zero_iff.1 h1
  obtain ⟨-, hρ⟩ := mul_ne_zero_iff.1 h2
  have hℓne : ℓ0 ≠ 0 := fun h => hl0 (by simp [h])
  obtain ⟨hsgn, hs1⟩ := sign_mul_abs_eq hℓne
  set s := Real.sign ℓ0 with hs
  set ρ := rms w with hρdef
  have hdn : ∀ u, S.opt.dir S.ε₀ 1 (s * u) = s * S.dnK u := by
    intro u
    rcases hs1 with h | h
    · simp [h, Setup.dnK]
    · rw [h, neg_one_mul, neg_one_mul]
      exact dnK_odd S u
  have hpos : 0 < |ℓ0| * rms (S.bp θ0 0) * rms S.x :=
    lt_of_le_of_ne (mul_nonneg (mul_nonneg (abs_nonneg _) (rms_nonneg _)) (rms_nonneg _)) (by
      rw [hrbp]
      exact hr'.symm)
  have hbi : S.bp θ0 0 i = A * w i := congrFun hbp i
  have hstep : ∀ a, S.step (xstar 1) θ0 (.inl (i, a)) =
      -S.c (0, .mu) * (s * S.dnK (w i / ρ * (S.x a / rms S.x))) := by
    intro a
    rw [S.step_in hS, ← hℓ, xstar_zero_mu 1, Real.rpow_zero, mul_one, dir_div _ hpos, hbi, hrbp,
      arg_eq hsgn hl0 hA0.ne' hρ hrx, hdn]
  have hsum : ∑ a, S.step (xstar 1) θ0 (.inl (i, a)) * S.x a = -s * S.lamK (w i / ρ) := by
    rw [lamK_eq S hS, mul_assoc, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [hstep a]
    field_simp
  have hpre : S.hStep (xstar 1) z 0 i =
      S.hInit (xstar 1) z 0 i + ∑ a, S.step (xstar 1) θ0 (.inl (i, a)) * S.x a := by
    simp only [Setup.hStep, Setup.θ1, Setup.pre, Ops.linear_apply, mul_one, Setup.hInit, Pi.add_apply, add_mul,
      Finset.sum_add_distrib]
    rfl
  rw [hpre, hsum]
  ring

/-- The output change of the step: the readout's coherence plus the readout's own update on the new activations. -/
lemma f1_sub_f0 (hS : Hyp S) {n : ℕ} (hn : 0 < n) (z : Par 1 d n → ℝ)
    (hℓ : deriv S.ℓ (S.f0 (xstar 1) z) ≠ 0) (hr : rms (S.φ ∘ S.hInit (xstar 1) z 0) ≠ 0) :
    S.f1 (xstar 1) z - S.f0 (xstar 1) z = S.c (Fin.last 1, .sigma) * S.coh (xstar 1) z -
      S.c (Fin.last 1, .mu) * Real.sign (deriv S.ℓ (S.f0 (xstar 1) z)) *
        ((∑ j, S.dnK (S.φ (S.hInit (xstar 1) z 0 j) / rms (S.φ ∘ S.hInit (xstar 1) z 0)) *
          S.φ (S.hStep (xstar 1) z 0 j)) / n) := by
  set θ0 := S.init (xstar 1) z with hθ0
  set ℓ0 := deriv S.ℓ (S.f0 (xstar 1) z) with hℓ0
  set r := rms (S.φ ∘ S.hInit (xstar 1) z 0) with hrdef
  obtain ⟨hsgn, hs1⟩ := sign_mul_abs_eq hℓ
  set s := Real.sign ℓ0 with hs
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hr0 : 0 < r := lt_of_le_of_ne (rms_nonneg _) hr.symm
  have hl0 : |ℓ0| ≠ 0 := abs_ne_zero.2 hℓ
  have hdn : ∀ u, S.opt.dir S.ε₀ 1 (s * u) = s * S.dnK u := by
    intro u
    rcases hs1 with h | h
    · simp [h, Setup.dnK]
    · rw [h, neg_one_mul, neg_one_mul]
      exact dnK_odd S u
  have hstep : ∀ j, S.step (xstar 1) θ0 (.inr (.inr j)) =
      -S.c (Fin.last 1, .mu) * (n : ℝ) ^ (-1 : ℝ) * (s * S.dnK (S.φ (S.hInit (xstar 1) z 0 j) / r)) := by
    intro j
    have hpos : 0 < |ℓ0| * r := mul_pos (abs_pos.2 hℓ) hr0
    have hstep := S.step_out hS (xstar 1) θ0 j
    have hrr : rms (S.φ ∘ S.pre θ0 θ0 (1 - 1)) = r := rfl
    rw [show S.out θ0 θ0 0 = S.f0 (xstar 1) z from rfl, ← hℓ0, xstar_last_mu (k := 1) le_rfl, hrr, dir_div _ hpos] at hstep
    have harg : ℓ0 * (S.φ ∘ S.pre θ0 θ0 (1 - 1)) j / (|ℓ0| * r) = s * (S.φ (S.hInit (xstar 1) z 0 j) / r) := by
      rw [show (S.φ ∘ S.pre θ0 θ0 (1 - 1)) j = S.φ (S.hInit (xstar 1) z 0 j) from rfl]
      nth_rewrite 1 [hsgn]
      field_simp
    rw [harg, hdn] at hstep
    rw [hstep]
    ring
  have hsum : ∑ j, S.step (xstar 1) θ0 (.inr (.inr j)) * S.φ (S.hStep (xstar 1) z 0 j) =
      -(S.c (Fin.last 1, .mu) * s) * ((∑ j, S.dnK (S.φ (S.hInit (xstar 1) z 0 j) / r) *
        S.φ (S.hStep (xstar 1) z 0 j)) / n) := by
    simp only [hstep, Real.rpow_neg_one, Finset.sum_div, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [S.f1_sub_f0_coh (xstar 1) hn z, hsum, xstar_last_sigma (k := 1) le_rfl, Real.rpow_neg_one]
  field_simp
  ring

end TensorEngine.Soundness
