/- The backward map of the executed normalised network is the gradient (`NetDefs.lean`): `netGradVN_hasDerivAt`,
   `netGradWN_hasDerivAt`, `netGradGN_hasDerivAt` (the gain's), `netGradUN_hasDerivAt` (`NetGradU.lean`; coordinate
   derivatives of the executed forward pass; the U-gradient goes through the norm: its derivative along a path is
   `Ops.rmsnormGainVjp`'s, `hasDerivAt_rmsGain_path`), for act
   differentiable with derivative act', ℓ differentiable with derivative ℓ'. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal.Norm
import TensorEngine.Proofs.NormLimit.NetDefs
import TensorEngine.Proofs.Programs.General.X.MlpNet

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

/-! ### Derivative of the executed RMSNorm along a path -/

/-- Derivative at 0 of coordinate k of `Ops.rmsnormGain ε g (a t)` along a path with derivative w: the Jacobian of the
    executed norm, g_k (w_k / r − a_k (Σ a w) / (n r³)), r = sqrt(ms(a) + ε). -/
lemma hasDerivAt_rmsGain_path {n : ℕ} (hn : 0 < n) (eps : ℝ) (g : Fin n → ℝ) (a : ℝ → Fin n → ℝ) (w : Fin n → ℝ)
    (ha : ∀ j, HasDerivAt (fun t => a t j) (w j) 0) (hpos : 0 < Ops.meanSquare n (a 0) + eps) (k : Fin n) :
    HasDerivAt (fun t => Ops.rmsnormGain eps g (a t) k)
      (g k * (w k / Real.sqrt (Ops.meanSquare n (a 0) + eps)
        - a 0 k * (∑ j, a 0 j * w j) / (n * Real.sqrt (Ops.meanSquare n (a 0) + eps) ^ 3))) 0 := by
  have hnr : (0 : ℝ) < n := Nat.cast_pos.2 hn
  set r := Real.sqrt (Ops.meanSquare n (a 0) + eps) with hr
  have hrpos : 0 < r := Real.sqrt_pos.2 hpos
  have hr2 : r ^ 2 = Ops.meanSquare n (a 0) + eps := Real.sq_sqrt hpos.le
  have hterm : ∀ j, HasDerivAt (fun t => (a t j) ^ 2) (2 * a 0 j * w j) 0 := by
    intro j
    simpa [mul_assoc] using (ha j).fun_pow 2
  have hsq : HasDerivAt (fun t => ∑ j, (a t j) ^ 2) (∑ j, 2 * a 0 j * w j) 0 :=
    HasDerivAt.fun_sum (u := Finset.univ) fun j _ => hterm j
  have hq : HasDerivAt (fun t => (∑ j, (a t j) ^ 2) / n + eps) ((∑ j, 2 * a 0 j * w j) / n) 0 :=
    (hsq.div_const _).add_const eps
  have hq0 : (∑ j, (a 0 j) ^ 2) / n + eps = r ^ 2 := by rw [hr2, Ops.meanSquare_eq]
  have hsqrt : HasDerivAt (fun t => Real.sqrt ((∑ j, (a t j) ^ 2) / n + eps))
      (((∑ j, 2 * a 0 j * w j) / n) / (2 * r)) 0 := by
    have := hq.sqrt (by rw [hq0]; positivity)
    rw [hq0, Real.sqrt_sq hrpos.le] at this
    exact this
  have hdiv := ((ha k).div hsqrt (by rw [hq0, Real.sqrt_sq hrpos.le]; exact hrpos.ne')).mul_const (g k)
  have hfun : (fun t => Ops.rmsnormGain eps g (a t) k)
      = fun t => a t k / Real.sqrt ((∑ j, (a t j) ^ 2) / n + eps) * g k := by
    funext t
    rw [Ops.rmsnormGain_apply, Ops.meanSquare_eq]
  rw [hfun]
  refine hdiv.congr_deriv ?_
  rw [hq0, Real.sqrt_sq hrpos.le]
  have hS : ∑ j, 2 * a 0 j * w j = 2 * ∑ j, a 0 j * w j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hS]
  field_simp

/-! ### Coordinates -/

section Coord

variable {act dact dl : ℝ → ℝ} {ε : ℝ} {n : ℕ} {g : Fin n → ℝ}

lemma netAN_apply (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) (j : Fin n) : netAN act U x j = act (netH1 U x j) := rfl

lemma netX1_apply (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) (i : Fin n) :
    netX1 act ε g U x i = act (netH1 U x i) / Real.sqrt (Ops.meanSquare n (netAN act U x) + ε) * g i := by
  simp only [netX1, Ops.rmsnormGain_apply]
  rfl

lemma netH2N_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) (i : Fin n) :
    netH2N act ε g W U x i = (∑ j, W i j * netX1 act ε g U x j) * (1 / Real.sqrt n) := by
  simp [netH2N]

lemma netOutN_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) :
    netOutN act ε g W U v x = (∑ i, v i * act (netH2N act ε g W U x i)) * (1 / (n : ℝ)) := by
  simp [netOutN]

lemma netDx1N_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) (i : Fin n) :
    netDx1N act dact dl ε g W U v x i
      = (∑ l, netDelta2N act dact dl ε g W U v x l * W l i) * (1 / Real.sqrt n) := by
  simp [netDx1N]

lemma netDAN_apply (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) (i : Fin n) :
    netDAN act dact dl ε g W U v x i
      = netDx1N act dact dl ε g W U v x i * g i / Real.sqrt (Ops.meanSquare n (netAN act U x) + ε)
        - netAN act U x i * (∑ j, netDx1N act dact dl ε g W U v x j * g j * netAN act U x j)
          / (n * Real.sqrt (Ops.meanSquare n (netAN act U x) + ε) ^ 3) := by
  simp only [netDAN, Ops.rmsnormGainVjp, Ops.rmsnormVjp_apply]

end Coord

/-! ### The backward map is the gradient -/

section Grad

variable {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {ℓ dl : ℝ → ℝ}
  (hℓ : ∀ f, HasDerivAt ℓ (dl f) f) {ε : ℝ} {n : ℕ} {g : Fin n → ℝ}

include hℓ in
/-- ∂(ℓ ∘ f)/∂v_i = ℓ'(f) act(h2_i)/n. -/
theorem netGradVN_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ)
    (i : Fin n) :
    HasDerivAt (fun t => ℓ (netOutN act ε g W U (fun k => v k + if k = i then t else 0) x))
      (netGradVN act dl ε g W U v x i) 0 := by
  have hf : (fun t => netOutN act ε g W U (fun k => v k + if k = i then t else 0) x)
      = fun t => netOutN act ε g W U v x + t * (act (netH2N act ε g W U x i) * (1 / (n : ℝ))) := by
    funext t
    simp only [netOutN_apply, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hin : HasDerivAt (fun t => netOutN act ε g W U (fun k => v k + if k = i then t else 0) x)
      (act (netH2N act ε g W U x i) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact hasDerivAt_affine' _ _
  have h := (hℓ (netOutN act ε g W U v x)).comp_of_eq 0 hin (by simp)
  unfold netGradVN
  exact h.congr_deriv (by ring)

lemma netH2N_perturbW (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (x : Fin 2 → ℝ) (i j k : Fin n) (t : ℝ) :
    netH2N act ε g (fun k' l => W k' l + if k' = i ∧ l = j then t else 0) U x k
      = netH2N act ε g W U x k + if k = i then t * (netX1 act ε g U x j * (1 / Real.sqrt n)) else 0 := by
  rw [netH2N_apply, netH2N_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
    ring
  · simp [hk]

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂W_ij = δh2_i x1_j/(n √n). -/
theorem netGradWN_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ)
    (i j : Fin n) :
    HasDerivAt (fun t => ℓ (netOutN act ε g (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x))
      (netGradWN act dact dl ε g W U v x i j) 0 := by
  set c := netX1 act ε g U x j * (1 / Real.sqrt n) with hc
  have hf : (fun t => netOutN act ε g (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      = fun t => (∑ k, v k * act (netH2N act ε g W U x k + if k = i then t * c else 0)) * (1 / (n : ℝ)) := by
    funext t
    rw [netOutN_apply]
    simp only [netH2N_perturbW]
    rfl
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
      HasDerivAt (fun t => v k * act (netH2N act ε g W U x k + if k = i then t * c else 0))
        (if k = i then v k * (dact (netH2N act ε g W U x k) * c) else 0) 0 := by
    intro k _
    by_cases hk : k = i
    · simp only [hk, ite_true]
      have ha := (hact (netH2N act ε g W U x i)).comp_of_eq 0
        (hasDerivAt_affine' (netH2N act ε g W U x i) c) (by simp)
      exact ha.const_mul (v i)
    · simp only [hk, ite_false, add_zero]
      exact hasDerivAt_const _ _
  have hin : HasDerivAt (fun t => netOutN act ε g (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x)
      ((∑ k, if k = i then v k * (dact (netH2N act ε g W U x k) * c) else 0) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact (HasDerivAt.fun_sum hterm).mul_const _
  have h0 : netOutN act ε g W U v x
      = (fun t => netOutN act ε g (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x) 0 := by
    simp
  have h := (hℓ (netOutN act ε g W U v x)).comp_of_eq 0 hin h0
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] at h
  unfold netGradWN netDelta2N
  exact h.congr_deriv (by rw [hc]; ring)

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂g_j = δx1_j rms(a)_j/n. -/
theorem netGradGN_hasDerivAt (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ)
    (j : Fin n) :
    HasDerivAt (fun t => ℓ (netOutN act ε (fun k => g k + if k = j then t else 0) W U v x))
      (netGradGN act dact dl ε g W U v x j) 0 := by
  set e := Ops.rmsnorm ε (netAN act U x) j * (1 / Real.sqrt n) with he
  have hh2 : ∀ t k, netH2N act ε (fun k => g k + if k = j then t else 0) W U x k
      = netH2N act ε g W U x k + t * (W k j * e) := by
    intro t k
    rw [netH2N_apply, netH2N_apply, he, Ops.rmsnorm_apply]
    simp only [netX1_apply, netAN_apply]
    simp only [mul_add, mul_ite, mul_zero, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true,
      add_mul]
    ring
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
      HasDerivAt (fun t => v k * act (netH2N act ε g W U x k + t * (W k j * e)))
        (v k * (dact (netH2N act ε g W U x k) * (W k j * e))) 0 := fun k _ =>
    ((hact _).comp_of_eq 0 (hasDerivAt_affine' (netH2N act ε g W U x k) (W k j * e)) (by simp)).const_mul (v k)
  have hin : HasDerivAt (fun t => netOutN act ε (fun k => g k + if k = j then t else 0) W U v x)
      ((∑ k, v k * (dact (netH2N act ε g W U x k) * (W k j * e))) * (1 / (n : ℝ))) 0 := by
    have hf : (fun t => netOutN act ε (fun k => g k + if k = j then t else 0) W U v x)
        = fun t => (∑ k, v k * act (netH2N act ε g W U x k + t * (W k j * e))) * (1 / (n : ℝ)) := by
      funext t
      rw [netOutN_apply]
      simp_rw [hh2]
    rw [hf]
    exact (HasDerivAt.fun_sum hterm).mul_const _
  have h := (hℓ (netOutN act ε g W U v x)).comp_of_eq 0 hin (by simp)
  refine h.congr_deriv ?_
  unfold netGradGN
  rw [netDx1N_apply, he]
  unfold netDelta2N
  simp only [Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => by ring

end Grad

end TensorEngine.Programs.NormNet
