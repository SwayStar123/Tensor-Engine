/- ∂(ℓ ∘ f)/∂U_ij of the executed normalised network is act'(h1_i) dA_i x_j / n, dA = the executed norm backward
   `Ops.rmsnormGainVjp` of δx1 (`netGradUN_hasDerivAt`): the perturbation of U_ij moves a_i = act(h1_i) only, and the norm
   couples it to every coordinate of x1 (`hasDerivAt_rmsGain_path`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormLimit.NetGrad

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section GradU

variable {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {ℓ dl : ℝ → ℝ}
  (hℓ : ∀ f, HasDerivAt ℓ (dl f) f) {ε γ : ℝ} {n : ℕ}

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂U_ij = act'(h1_i) dA_i x_j / n (the norm's ms(a) + ε must be positive: ε > 0, or a ≢ 0). -/
theorem netGradUN_hasDerivAt (hn : 0 < n) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ)
    (x : Fin 2 → ℝ) (hpos : 0 < Ops.meanSquare n (netAN act U x) + ε) (i : Fin n) (j : Fin 2) :
    HasDerivAt (fun t => ℓ (netOutN act ε γ W (fun k l => U k l + if k = i ∧ l = j then t else 0) v x))
      (netGradUN act dact dl ε γ W U v x i j) 0 := by
  have hnr : (0 : ℝ) < n := Nat.cast_pos.2 hn
  set w : Fin n → ℝ := fun k => if k = i then dact (netH1 U x k) * x j else 0 with hw
  set Up : ℝ → Fin n → Fin 2 → ℝ := fun t k l => U k l + if k = i ∧ l = j then t else 0 with hUp
  -- the path of a = act(h1)
  have hapath : ∀ t, netAN act (Up t) x = fun k => act (netH1 U x k + if k = i then t * x j else 0) := by
    intro t
    funext k
    simp only [netAN_apply, hUp, netH1_perturbU]
  have hak : ∀ k, HasDerivAt (fun t => netAN act (Up t) x k) (w k) 0 := by
    intro k
    have hform : (fun t => netAN act (Up t) x k) = fun t => act (netH1 U x k + if k = i then t * x j else 0) := by
      funext t
      rw [hapath t]
    rw [hform]
    by_cases hk : k = i
    · simp only [hk, ite_true, hw]
      exact (hact (netH1 U x i)).comp_of_eq 0 (hasDerivAt_affine' (netH1 U x i) (x j)) (by simp)
    · simp only [hk, ite_false, add_zero, hw]
      exact hasDerivAt_const _ _
  have ha0 : netAN act (Up 0) x = netAN act U x := by
    funext k
    simp [hUp, netAN_apply]
  have hpos' : 0 < Ops.meanSquare n (netAN act (Up 0) x) + ε := by rw [ha0]; exact hpos
  set r := Real.sqrt (Ops.meanSquare n (netAN act U x) + ε) with hr
  have hrpos : 0 < r := Real.sqrt_pos.2 hpos
  set a0 := netAN act U x with ha0def
  set S := ∑ k, a0 k * w k with hS
  -- derivative of x1_k
  have hX : ∀ k, HasDerivAt (fun t => netX1 act ε γ (Up t) x k)
      (γ * (w k / r - a0 k * S / (n * r ^ 3))) 0 := by
    intro k
    have := hasDerivAt_rmsGain_path hn ε γ (fun t => netAN act (Up t) x) w hak
      (by simpa only [ha0] using hpos) k
    simp only [ha0] at this
    exact this
  -- derivative of h2_l
  set dX : Fin n → ℝ := fun k => γ * (w k / r - a0 k * S / (n * r ^ 3)) with hdX
  have hh2 : ∀ l, HasDerivAt (fun t => netH2N act ε γ W (Up t) x l)
      ((∑ k, W l k * dX k) * (1 / Real.sqrt n)) 0 := by
    intro l
    have hfun : (fun t => netH2N act ε γ W (Up t) x l)
        = fun t => (∑ k, W l k * netX1 act ε γ (Up t) x k) * (1 / Real.sqrt n) := by
      funext t
      rw [netH2N_apply]
    rw [hfun]
    exact (HasDerivAt.fun_sum fun k _ => (hX k).const_mul (W l k)).mul_const _
  have hh20 : ∀ l, netH2N act ε γ W (Up 0) x l = netH2N act ε γ W U x l := by
    intro l
    simp [hUp]
  have hout : HasDerivAt (fun t => netOutN act ε γ W (Up t) v x)
      ((∑ l, v l * (dact (netH2N act ε γ W U x l) * ((∑ k, W l k * dX k) * (1 / Real.sqrt n)))) * (1 / (n : ℝ))) 0 := by
    have hfun : (fun t => netOutN act ε γ W (Up t) v x)
        = fun t => (∑ l, v l * act (netH2N act ε γ W (Up t) x l)) * (1 / (n : ℝ)) := by
      funext t
      rw [netOutN_apply]
    rw [hfun]
    refine (HasDerivAt.fun_sum fun l _ => ?_).mul_const _
    have := (hact _).comp_of_eq 0 (hh2 l) rfl
    rw [hh20 l] at this
    exact this.const_mul (v l)
  have h0 : netOutN act ε γ W U v x = (fun t => netOutN act ε γ W (Up t) v x) 0 := by
    simp [hUp]
  have h := (hℓ (netOutN act ε γ W U v x)).comp_of_eq 0 hout h0
  show HasDerivAt (fun t => ℓ (netOutN act ε γ W (Up t) v x)) _ 0
  refine h.congr_deriv ?_
  -- algebra: ℓ'(f) f' = act'(h1_i) dA_i x_j / n
  set δ := netDelta2N act dact dl ε γ W U v x with hδ
  set dx1 := netDx1N act dact dl ε γ W U v x with hdx1
  have hdx1k : ∀ k, dx1 k = (∑ l, δ l * W l k) * (1 / Real.sqrt n) := fun k => netDx1N_apply W U v x k
  have step1 : dl (netOutN act ε γ W U v x)
        * ((∑ l, v l * (dact (netH2N act ε γ W U x l) * ((∑ k, W l k * dX k) * (1 / Real.sqrt n))))
            * (1 / (n : ℝ)))
      = (1 / (n : ℝ)) * ∑ k, dx1 k * dX k := by
    have e1 : ∀ l, dl (netOutN act ε γ W U v x) * (v l * (dact (netH2N act ε γ W U x l)
        * ((∑ k, W l k * dX k) * (1 / Real.sqrt n)))) = δ l * ((∑ k, W l k * dX k) * (1 / Real.sqrt n)) := by
      intro l
      simp only [hδ, netDelta2N]
      ring
    have e2 : dl (netOutN act ε γ W U v x)
        * ((∑ l, v l * (dact (netH2N act ε γ W U x l) * ((∑ k, W l k * dX k) * (1 / Real.sqrt n))))
            * (1 / (n : ℝ)))
        = (∑ l, δ l * ((∑ k, W l k * dX k) * (1 / Real.sqrt n))) * (1 / (n : ℝ)) := by
      rw [← mul_assoc, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun l _ => e1 l
    have e3 : ∑ l, δ l * ((∑ k, W l k * dX k) * (1 / Real.sqrt n)) = ∑ k, dx1 k * dX k := by
      simp_rw [hdx1k]
      simp only [Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun l _ => by ring
    rw [e2, e3]
    ring
  rw [step1]
  have e4 : ∑ k, dx1 k * dX k
      = dact (netH1 U x i) * x j * (dx1 i * γ / r - a0 i * (∑ k, dx1 k * γ * a0 k) / (n * r ^ 3)) := by
    have hS' : S = a0 i * (dact (netH1 U x i) * x j) := by
      simp only [hS, hw, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    simp only [hdX, hw, hS']
    have e5 : ∀ k, dx1 k * (γ * ((if k = i then dact (netH1 U x k) * x j else 0) / r
        - a0 k * (a0 i * (dact (netH1 U x i) * x j)) / (n * r ^ 3)))
        = (if k = i then dx1 k * γ * (dact (netH1 U x k) * x j) / r else 0)
          - (dact (netH1 U x i) * x j * a0 i / (n * r ^ 3)) * (dx1 k * γ * a0 k) := by
      intro k
      by_cases hk : k = i
      · simp only [hk, ite_true]
        ring
      · simp only [hk, ite_false]
        ring
    rw [Finset.sum_congr rfl fun k _ => e5 k, Finset.sum_sub_distrib, ← Finset.mul_sum]
    simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    ring
  rw [e4]
  unfold netGradUN
  rw [netDAN_apply]
  simp only [hdx1, ha0def, hr]
  ring

end GradU

end TensorEngine.Programs.NormNet
-- 
