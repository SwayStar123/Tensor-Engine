/- The network after one step at x*, exactly at every width: at any depth the input layer's step is the response
   Λ = `lamK` to the normalised backprop entry (`hStep_zero_gen`, `hStep_one` at k = 1) and the output change is the
   readout's coherence plus its own update (`f1_sub_f0_gen`). -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Soundness.K1Init
import TensorEngine.Soundness.StableBasic

noncomputable section

namespace TensorEngine.Soundness

/-- A positive gradient scale only rescales the entry: `dir ε₀ r g = dir ε₀ 1 (g / r)`. -/
lemma dir_div (o : Opt) {r : ℝ} (hr : 0 < r) (ε g : ℝ) : o.dir ε r g = o.dir ε 1 (g / r) := by
  have := Opt.dir_smul o hr ε 1 (g / r)
  rwa [mul_one, mul_div_cancel₀ _ hr.ne'] at this

section Gen

variable {k d : ℕ} (S : Setup k d)

lemma sign_mul_abs_eq {ℓ : ℝ} (h : ℓ ≠ 0) :
    ℓ = Real.sign ℓ * |ℓ| ∧ (Real.sign ℓ = 1 ∨ Real.sign ℓ = -1) := by
  refine ⟨by rw [mul_comm, abs_mul_realSign], ?_⟩
  rcases lt_or_gt_of_ne h with h | h
  · simp [Real.sign_of_neg h]
  · simp [Real.sign_of_pos h]

/-- The input layer's step at any depth: `h₀ - s Λ(bp₀ / rms bp₀)`. -/
lemma hStep_zero_gen (hS : Hyp S) {n : ℕ} (p : Coord k → ℝ) (hp : p (0, .mu) = 0) (z : Par k d n → ℝ)
    (hr : layerRms (S.grad (S.init p z)) 0 ≠ 0) (i : Fin n) :
    S.hStep p z 0 i = S.hInit p z 0 i - Real.sign (deriv S.ℓ (S.f0 p z)) *
      S.lamK (S.bp (S.init p z) 0 i / rms (S.bp (S.init p z) 0)) := by
  set θ0 := S.init p z with hθ0
  set ℓ0 := deriv S.ℓ (S.f0 p z) with hℓ0
  have hℓ : ℓ0 = deriv S.ℓ (S.out θ0 θ0 0) := rfl
  have hr' := hr
  rw [S.layerRms_grad_in hS, ← hℓ] at hr'
  obtain ⟨h1, hrx⟩ := mul_ne_zero_iff.1 hr'
  obtain ⟨hl0, hρ⟩ := mul_ne_zero_iff.1 h1
  have hℓne : ℓ0 ≠ 0 := fun h => hl0 (by simp [h])
  obtain ⟨hsgn, hs1⟩ := sign_mul_abs_eq hℓne
  set s := Real.sign ℓ0 with hs
  set ρ := rms (S.bp θ0 0) with hρdef
  have hpos : 0 < |ℓ0| * ρ * rms S.x :=
    lt_of_le_of_ne (mul_nonneg (mul_nonneg (abs_nonneg _) (rms_nonneg _)) (rms_nonneg _)) hr'.symm
  have hstep : ∀ a, S.step p θ0 (.inl (i, a)) =
      -S.c (0, .mu) * (s * S.dnK (S.bp θ0 0 i / ρ * (S.x a / rms S.x))) := by
    intro a
    have harg : ℓ0 * (S.bp θ0 0 i * S.x a) / (|ℓ0| * ρ * rms S.x) = s * (S.bp θ0 0 i / ρ * (S.x a / rms S.x)) := by
      nth_rewrite 1 [hsgn]
      field_simp
    rw [S.step_in hS, ← hℓ, hp, Real.rpow_zero, mul_one, dir_div _ hpos, harg, dir_sign_mul S hs1]
  have hsum : ∑ a, S.step p θ0 (.inl (i, a)) * S.x a = -s * S.lamK (S.bp θ0 0 i / ρ) := by
    rw [lamK_eq S hS, mul_assoc, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [hstep a]
    field_simp
  have hpre : S.hStep p z 0 i = S.hInit p z 0 i + ∑ a, S.step p θ0 (.inl (i, a)) * S.x a := by
    simp only [Setup.hStep, Setup.θ1, Setup.pre, Ops.linear_apply, mul_one, Setup.hInit, Pi.add_apply, add_mul,
      Finset.sum_add_distrib]
    rfl
  rw [hpre, hsum]
  ring

/-- The output change of the step at any depth (`m = k - 1`, the last hidden layer): the readout's coherence plus the
    readout's own update on the new activations. -/
lemma f1_sub_f0_gen (hS : Hyp S) {n m : ℕ} (hk : 1 ≤ k) (hm : m = k - 1) (hn : 0 < n) (z : Par k d n → ℝ)
    (hℓ : deriv S.ℓ (S.f0 (xstar k) z) ≠ 0) (hr : rms (S.φ ∘ S.hInit (xstar k) z m) ≠ 0) :
    S.f1 (xstar k) z - S.f0 (xstar k) z = S.c (Fin.last k, .sigma) * S.coh (xstar k) z -
      S.c (Fin.last k, .mu) * Real.sign (deriv S.ℓ (S.f0 (xstar k) z)) *
        ((∑ j, S.dnK (S.φ (S.hInit (xstar k) z m j) / rms (S.φ ∘ S.hInit (xstar k) z m)) *
          S.φ (S.hStep (xstar k) z m j)) / n) := by
  subst hm
  set θ0 := S.init (xstar k) z with hθ0
  set ℓ0 := deriv S.ℓ (S.f0 (xstar k) z) with hℓ0
  set r := rms (S.φ ∘ S.hInit (xstar k) z (k - 1)) with hrdef
  obtain ⟨hsgn, hs1⟩ := sign_mul_abs_eq hℓ
  set s := Real.sign ℓ0 with hs
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hr0 : 0 < r := lt_of_le_of_ne (rms_nonneg _) hr.symm
  have hl0 : |ℓ0| ≠ 0 := abs_ne_zero.2 hℓ
  have hstep : ∀ j, S.step (xstar k) θ0 (.inr (.inr j)) =
      -S.c (Fin.last k, .mu) * (n : ℝ) ^ (-1 : ℝ) * (s * S.dnK (S.φ (S.hInit (xstar k) z (k - 1) j) / r)) := by
    intro j
    have hpos : 0 < |ℓ0| * r := mul_pos (abs_pos.2 hℓ) hr0
    have hstep := S.step_out hS (xstar k) θ0 j
    have hrr : rms (S.φ ∘ S.pre θ0 θ0 (k - 1)) = r := rfl
    rw [show S.out θ0 θ0 0 = S.f0 (xstar k) z from rfl, ← hℓ0, xstar_last_mu hk, hrr, dir_div _ hpos] at hstep
    have harg : ℓ0 * (S.φ ∘ S.pre θ0 θ0 (k - 1)) j / (|ℓ0| * r) =
        s * (S.φ (S.hInit (xstar k) z (k - 1) j) / r) := by
      rw [show (S.φ ∘ S.pre θ0 θ0 (k - 1)) j = S.φ (S.hInit (xstar k) z (k - 1) j) from rfl]
      nth_rewrite 1 [hsgn]
      field_simp
    rw [harg, dir_sign_mul S hs1] at hstep
    rw [hstep]
    ring
  have hsum : ∑ j, S.step (xstar k) θ0 (.inr (.inr j)) * S.φ (S.hStep (xstar k) z (k - 1) j) =
      -(S.c (Fin.last k, .mu) * s) * ((∑ j, S.dnK (S.φ (S.hInit (xstar k) z (k - 1) j) / r) *
        S.φ (S.hStep (xstar k) z (k - 1) j)) / n) := by
    simp only [hstep, Real.rpow_neg_one, Finset.sum_div, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [S.f1_sub_f0_coh (xstar k) hn z, hsum, xstar_last_sigma hk, Real.rpow_neg_one]
  field_simp
  ring

end Gen

variable {d : ℕ} (S : Setup 1 d)

/-! ### The step of the input layer -/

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
  have hA0 : 0 < S.c (Fin.last 1, .sigma) * (n : ℝ) ^ xstar 1 (Fin.last 1, .sigma) :=
    mul_pos (hS.consts _) (Real.rpow_pos_of_pos (Nat.cast_pos.2 hn) _)
  rw [hStep_zero_gen S hS (xstar 1) (xstar_zero_mu 1) z hr i, bp_eq_smul S z, rms_smul, abs_of_pos hA0]
  beta_reduce
  rw [mul_div_mul_left _ _ hA0.ne']

end TensorEngine.Soundness
