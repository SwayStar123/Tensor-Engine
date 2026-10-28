/- The gradients of the normalised network with a trained gain are the derivatives of ℓ(f(x0)) (`gradU_hasDerivAt`,
   `gradW_hasDerivAt`, `gradV_hasDerivAt`, `gradG_hasDerivAt`).

   The gain folds into the matrix: x1 = g ⊙ rms(a), so W x1 = (W diag g) rms(a), and the network is `NormNet`'s with
   gain 1 and matrix W' = W diag g (`outN_eq_net`). The U, W, v derivatives follow from `NormNet`'s (a W_ij shift is
   a g_j-scaled W'_ij shift); the gain shift moves column j of W' and is differentiated directly. -/
import TensorEngine.Proofs.NormAdam.Backward
import TensorEngine.Proofs.NormLimit.NetGradU

open Finset

noncomputable section

namespace TensorEngine.Programs.NormAdam

open TensorEngine.Programs GenX

variable {c : Cfg} {n : ℕ}

/-- The matrix with the gain folded in: W' = W diag g. -/
def wFold (S : Net n) : Fin n → Fin n → ℝ := fun k l => S.W k l * S.g l

lemma h2N_eq_net (S : Net n) (k : Fin n) : h2N c S k = NormNet.netH2N c.act c.εNorm 1 (wFold S) S.U x0 k := by
  rw [h2N_apply, NormNet.netH2N_apply]
  congr 1
  refine sum_congr rfl fun l _ => ?_
  rw [x1N_apply, NormNet.netX1_apply]
  unfold wFold actN NormNet.netAN
  ring

lemma outN_eq_net (S : Net n) : outN c S = NormNet.netOutN c.act c.εNorm 1 (wFold S) S.U S.v x0 := by
  rw [outN_apply, NormNet.netOutN_apply]
  simp_rw [h2N_eq_net]

lemma delta2N_eq_net (S : Net n) (k : Fin n) :
    delta2N c S k = NormNet.netDelta2N c.act c.dact c.dl c.εNorm 1 (wFold S) S.U S.v x0 k := by
  unfold delta2N NormNet.netDelta2N
  rw [outN_eq_net, h2N_eq_net]

lemma gradU_eq_net (S : Net n) (i : Fin n) (j : Fin 2) :
    gradU c S i j = NormNet.netGradUN c.act c.dact c.dl c.εNorm 1 (wFold S) S.U S.v x0 i j := by
  unfold gradU NormNet.netGradUN
  congr 3
  rw [dAN_apply, NormNet.netDAN_apply]
  have hdx : ∀ k, NormNet.netDx1N c.act c.dact c.dl c.εNorm 1 (wFold S) S.U S.v x0 k = dx1N c S k * S.g k := by
    intro k
    rw [NormNet.netDx1N_apply, dx1N_apply]
    simp_rw [delta2N_eq_net]
    unfold wFold
    simp only [sum_mul]
    exact sum_congr rfl fun l _ => by ring
  simp_rw [hdx]
  unfold actN
  simp only [mul_one]

variable (S : Net n) {ℓ : ℝ → ℝ} (hact : ∀ x, HasDerivAt c.act (c.dact x) x) (hℓ : ∀ f, HasDerivAt ℓ (c.dl f) f)
include hℓ

/-- ∂(ℓ ∘ f)/∂v_i = ℓ'(f) act(h2_i)/n. -/
theorem gradV_hasDerivAt (i : Fin n) :
    HasDerivAt (fun t => ℓ (outN c { S with v := fun k => S.v k + if k = i then t else 0 })) (gradV c S i) 0 := by
  have h := NormNet.netGradVN_hasDerivAt (act := c.act) (ε := c.εNorm) (γ := 1) hℓ (wFold S) S.U S.v x0 i
  simp_rw [outN_eq_net]
  refine h.congr_deriv ?_
  unfold NormNet.netGradVN gradV
  rw [outN_eq_net, h2N_eq_net]

include hact

/-- ∂(ℓ ∘ f)/∂W_ij = δh2_i x1_j/(n √n). -/
theorem gradW_hasDerivAt (i j : Fin n) :
    HasDerivAt (fun t => ℓ (outN c { S with W := fun k l => S.W k l + if k = i ∧ l = j then t else 0 }))
      (gradW c S i j) 0 := by
  have h := NormNet.netGradWN_hasDerivAt (ε := c.εNorm) (γ := 1) hact hℓ (wFold S) S.U S.v x0 i j
  have hc := h.comp_of_eq (0 : ℝ) ((hasDerivAt_id (0 : ℝ)).const_mul (S.g j)) (by simp)
  have hfun : (fun t => ℓ (outN c { S with W := fun k l => S.W k l + if k = i ∧ l = j then t else 0 })) =
      (fun s => ℓ (NormNet.netOutN c.act c.εNorm 1 (fun k l => wFold S k l + if k = i ∧ l = j then s else 0) S.U S.v
        x0)) ∘ fun t => S.g j * t := by
    funext t
    simp only [Function.comp, outN_eq_net]
    congr 2
    funext k l
    unfold wFold
    dsimp only
    split_ifs with hkl
    · rw [hkl.2]
      ring
    · ring
  rw [hfun]
  refine hc.congr_deriv ?_
  unfold NormNet.netGradWN gradW
  rw [delta2N_eq_net, x1N_apply, NormNet.netX1_apply]
  unfold actN NormNet.netAN
  ring

/-- ∂(ℓ ∘ f)/∂g_j = δx1_j rms(a)_j / n. -/
theorem gradG_hasDerivAt (j : Fin n) :
    HasDerivAt (fun t => ℓ (outN c { S with g := fun k => S.g k + if k = j then t else 0 })) (gradG c S j) 0 := by
  obtain ⟨e, he⟩ : ∃ e, e = Ops.rmsnorm c.εNorm (actN c S) j * (1 / Real.sqrt n) := ⟨_, rfl⟩
  have hh2 : ∀ t k, h2N c { S with g := fun k => S.g k + if k = j then t else 0 } k
      = h2N c S k + t * (S.W k j * e) := by
    intro t k
    rw [h2N_apply, h2N_apply, he, Ops.rmsnorm_apply]
    simp only [x1N_apply, actN]
    simp only [mul_add, mul_ite, mul_zero, sum_add_distrib, sum_ite_eq', mem_univ, ite_true, add_mul]
    ring
  have hf : (fun t => outN c { S with g := fun k => S.g k + if k = j then t else 0 })
      = fun t => (∑ k, S.v k * c.act (h2N c S k + t * (S.W k j * e))) * (1 / (n : ℝ)) := by
    funext t
    rw [outN_apply]
    simp_rw [hh2]
  have hterm : ∀ k ∈ (univ : Finset (Fin n)), HasDerivAt (fun t => S.v k * c.act (h2N c S k + t * (S.W k j * e)))
      (S.v k * (c.dact (h2N c S k) * (S.W k j * e))) 0 := by
    intro k _
    have ha := (hact (h2N c S k)).comp_of_eq 0 (hasDerivAt_affine' (h2N c S k) (S.W k j * e)) (by simp)
    exact ha.const_mul (S.v k)
  have hin : HasDerivAt (fun t => outN c { S with g := fun k => S.g k + if k = j then t else 0 })
      ((∑ k, S.v k * (c.dact (h2N c S k) * (S.W k j * e))) * (1 / (n : ℝ))) 0 := by
    rw [hf]
    exact (HasDerivAt.fun_sum hterm).mul_const _
  have h := (hℓ (outN c S)).comp_of_eq 0 hin (by simp)
  refine h.congr_deriv ?_
  unfold gradG
  rw [dx1N_apply, he]
  unfold delta2N
  simp only [sum_mul, mul_sum]
  refine sum_congr rfl fun k _ => by ring

/-- ∂(ℓ ∘ f)/∂U_ij = act'(h1_i) dA_i x0_j / n (the norm's ms(a) + ε positive). -/
theorem gradU_hasDerivAt (hn : 0 < n) (hpos : 0 < Ops.meanSquare n (actN c S) + c.εNorm) (i : Fin n) (j : Fin 2) :
    HasDerivAt (fun t => ℓ (outN c { S with U := fun k l => S.U k l + if k = i ∧ l = j then t else 0 }))
      (gradU c S i j) 0 := by
  have h := NormNet.netGradUN_hasDerivAt (ε := c.εNorm) (γ := 1) hact hℓ hn (wFold S) S.U S.v x0 hpos i j
  simp_rw [outN_eq_net]
  rw [gradU_eq_net]
  exact h

end TensorEngine.Programs.NormAdam
