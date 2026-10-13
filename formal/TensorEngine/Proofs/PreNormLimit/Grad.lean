/- The backward recursion `netDk` of the executed PRE-NORM residual network is the gradient of the loss (coordinate
   derivatives of ℓ ∘ f through the executed ops, norm included): ∂L/∂u_i = δ_0,i/n, ∂L/∂v_i = ℓ'(f) x_L,i/n,
   ∂L/∂W_l,ij = c δ_(l+1),i act(nz(x_l)_j)/(n √n) (`gradU`, `gradV`, `gradW`), for 0 < ε, act differentiable with
   derivative act' and ℓ differentiable with derivative ℓ'. The U-gradient goes through the norm: along the forward
   trajectory the path-gradient `tailG` of `GradTail.lean` is `netDk`/n. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.GradTail

open Finset

noncomputable section

namespace TensorEngine.Programs.PreNorm

section Congr

variable (act : ℝ → ℝ) (ε γ c : ℝ) {n : ℕ}

/-- The stream x_l only depends on the blocks W_j, j < l. -/
lemma netX_congr {W W' : ℕ → Fin n → Fin n → ℝ} (u : Fin n → ℝ) :
    ∀ l, (∀ j, j < l → W j = W' j) → netX act ε γ c W u l = netX act ε γ c W' u l := by
  intro l
  induction l with
  | zero => intro _; rfl
  | succ l ih =>
      intro h
      have h1 := ih fun j hj => h j (Nat.lt_succ_of_lt hj)
      show blockMap act ε γ c (W l) (netX act ε γ c W u l)
        = blockMap act ε γ c (W' l) (netX act ε γ c W' u l)
      rw [h l (Nat.lt_succ_self l), h1]

/-- The tail loss with k blocks remaining only depends on the blocks W_j, L - k ≤ j < L. -/
lemma tailF_congr (L : ℕ) (ℓ : ℝ → ℝ) {W W' : ℕ → Fin n → Fin n → ℝ} (v : Fin n → ℝ) :
    ∀ k, k ≤ L → (∀ j, L - k ≤ j → j < L → W j = W' j) →
      tailF act ε γ c L ℓ W v k = tailF act ε γ c L ℓ W' v k := by
  intro k
  induction k with
  | zero => intro _ _; rfl
  | succ k ih =>
      intro hk h
      have h1 := ih (by omega) fun j hj hjL => h j (by omega) hjL
      funext x
      show tailF act ε γ c L ℓ W v k (blockMap act ε γ c (W (L - (k + 1))) x)
        = tailF act ε γ c L ℓ W' v k (blockMap act ε γ c (W' (L - (k + 1))) x)
      rw [h (L - (k + 1)) le_rfl (by omega), h1]

end Congr

lemma linearT_smul' (κ a : ℝ) {n : ℕ} (Wm : Fin n → Fin n → ℝ) (y : Fin n → ℝ) (j : Fin n) :
    Ops.linearT κ Wm (fun i => a * y i) j = a * Ops.linearT κ Wm y j := by
  simp only [Ops.linearT_apply, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The executed norm backward is linear in the incoming gradient. -/
lemma rmsnormGainVjp_smul (ε γ a : ℝ) {n : ℕ} (y x : Fin n → ℝ) (i : Fin n) :
    Ops.rmsnormGainVjp ε (fun _ => γ) (fun j => a * y j) x i
      = a * Ops.rmsnormGainVjp ε (fun _ => γ) y x i := by
  simp only [Ops.rmsnormGainVjp, Ops.rmsnormVjp_apply]
  have h : ∑ j, a * y j * γ * x j = a * ∑ j, y j * γ * x j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [h]
  ring

/-- The branch gradient is linear in the incoming gradient. -/
lemma branchGrad_smul (dact : ℝ → ℝ) (ε γ c a : ℝ) {n : ℕ} (Wm : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) :
    branchGrad dact ε γ c Wm x (fun i => a * y i) = fun j => a * branchGrad dact ε γ c Wm x y j := by
  funext j
  simp only [branchGrad, linearT_smul']
  ring

section Traj

variable (act : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) {n : ℕ}

/-- Along the forward trajectory the tail loss with k blocks remaining is the loss. -/
lemma tailF_netX (ℓ : ℝ → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    ∀ k, k ≤ L →
      tailF act ε γ c L ℓ W v k (netX act ε γ c W u (L - k)) = ℓ (netOut act ε γ c L W u v) := by
  intro k
  induction k with
  | zero => intro _; rfl
  | succ k ih =>
      intro hk
      show tailF act ε γ c L ℓ W v k (netX act ε γ c W u (L - (k + 1) + 1)) = _
      rw [show L - (k + 1) + 1 = L - k by omega]
      exact ih (by omega)

/-- The gradient along the forward trajectory is the backprop signal divided by n. -/
lemma tailG_netX (dact dl : ℝ → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    ∀ k, k ≤ L → ∀ i,
      tailG act dact dl ε γ c L W v k (netX act ε γ c W u (L - k)) i
        = 1 / (n : ℝ) * netDk act dact dl ε γ c L W u v k i := by
  intro k
  induction k with
  | zero => intro _ i; rfl
  | succ k ih =>
      intro hk i
      have hx : blockMap act ε γ c (W (L - (k + 1))) (netX act ε γ c W u (L - (k + 1)))
          = netX act ε γ c W u (L - k) := by
        show netX act ε γ c W u (L - (k + 1) + 1) = _
        rw [show L - (k + 1) + 1 = L - k by omega]
      have hf : tailG act dact dl ε γ c L W v k (netX act ε γ c W u (L - k))
          = fun i => 1 / (n : ℝ) * netDk act dact dl ε γ c L W u v k i := funext fun i => ih (by omega) i
      show tailG act dact dl ε γ c L W v k
            (blockMap act ε γ c (W (L - (k + 1))) (netX act ε γ c W u (L - (k + 1)))) i
          + Ops.rmsnormGainVjp ε (fun _ => γ)
              (branchGrad dact ε γ c (W (L - (k + 1))) (netX act ε γ c W u (L - (k + 1)))
                (tailG act dact dl ε γ c L W v k
                  (blockMap act ε γ c (W (L - (k + 1))) (netX act ε γ c W u (L - (k + 1))))))
              (netX act ε γ c W u (L - (k + 1))) i
        = 1 / (n : ℝ) * (netDk act dact dl ε γ c L W u v k i + Ops.rmsnormGainVjp ε (fun _ => γ)
              (branchGrad dact ε γ c (W (L - (k + 1))) (netX act ε γ c W u (L - (k + 1)))
                (netDk act dact dl ε γ c L W u v k))
              (netX act ε γ c W u (L - (k + 1))) i)
      rw [hx, hf, branchGrad_smul, rmsnormGainVjp_smul]
      ring

end Traj

section Param

variable {act dact dl ℓ : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) (hℓ : ∀ f, HasDerivAt ℓ (dl f) f)
  {ε : ℝ} (hε : 0 < ε) (γ c : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

/-- The coordinate line t ↦ z + t e_i has derivative e_i at 0. -/
lemma hasDerivAt_line (z : Fin n → ℝ) (i : Fin n) :
    HasDerivAt (fun t : ℝ => fun k => z k + if k = i then t else 0) (Pi.single i 1) 0 := by
  rw [hasDerivAt_pi]
  intro k
  by_cases hk : k = i
  · subst hk
    simpa using (hasDerivAt_id (0 : ℝ)).const_add (z k)
  · simpa [hk, Pi.single_eq_of_ne hk] using hasDerivAt_const (0 : ℝ) (z k)

include hact hℓ hε in
/-- ∂(ℓ ∘ f)/∂u_i = δ_0,i / n (0 < ε; act, ℓ differentiable). -/
theorem gradU_hasDerivAt (i : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act ε γ c L W (fun k => u k + if k = i then t else 0) v))
      (gradU act dact dl ε γ c L W u v i) 0 := by
  have hF : ∀ u' : Fin n → ℝ, ℓ (netOut act ε γ c L W u' v) = tailF act ε γ c L ℓ W v L u' := fun u' => by
    have := tailF_netX act ε γ c L ℓ W u' v L le_rfl
    rw [Nat.sub_self] at this
    exact this.symm
  have hfun : (fun t => ℓ (netOut act ε γ c L W (fun k => u k + if k = i then t else 0) v))
      = fun t => tailF act ε γ c L ℓ W v L (fun k => u k + if k = i then t else 0) := funext fun t => hF _
  rw [hfun]
  have hp : ∀ j, HasDerivAt (fun t : ℝ => (fun k => u k + if k = i then t else 0) j)
      ((Pi.single i 1 : Fin n → ℝ) j) 0 := by
    have := hasDerivAt_line u i
    rw [hasDerivAt_pi] at this
    exact this
  have hd := tail_hasDerivAt hact hℓ hε γ c L W v L (fun t k => u k + if k = i then t else 0) _ hp
  refine hd.congr_deriv ?_
  have h0 : (fun k => u k + if k = i then (0 : ℝ) else 0) = u := by funext k; simp
  simp only [h0, Pi.single_apply, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have := tailG_netX act ε γ c L dact dl W u v L le_rfl i
  rw [Nat.sub_self] at this
  unfold gradU
  rw [← this]
  rfl

include hℓ in
/-- ∂(ℓ ∘ f)/∂v_i = ℓ'(f) x_L,i / n (needs only ℓ differentiable). -/
theorem gradV_hasDerivAt (i : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act ε γ c L W u (fun k => v k + if k = i then t else 0)))
      (gradV act dl ε γ c L W u v i) 0 := by
  have hf : (fun t => netOut act ε γ c L W u (fun k => v k + if k = i then t else 0))
      = fun t => netOut act ε γ c L W u v + t * (netX act ε γ c W u L i * (1 / (n : ℝ))) := by
    funext t
    simp only [netOut, Ops.linear_apply, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hin : HasDerivAt (fun t => netOut act ε γ c L W u (fun k => v k + if k = i then t else 0))
      (netX act ε γ c W u L i * (1 / (n : ℝ))) 0 := by
    rw [hf]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (netX act ε γ c W u L i * (1 / (n : ℝ)))).const_add
      (netOut act ε γ c L W u v)
  have h := (hℓ (netOut act ε γ c L W u v)).comp_of_eq 0 hin (by simp)
  unfold gradV
  exact h.congr_deriv (by ring)

include hact hℓ hε in
/-- ∂(ℓ ∘ f)/∂W_l,ij = c δ_(l+1),i act(nz(x_l)_j) / (n √n) (0 < ε; act, ℓ differentiable; l < L). -/
theorem gradW_hasDerivAt {l : ℕ} (hl : l < L) (i j : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act ε γ c L
        (fun l' k m => W l' k m + if l' = l ∧ k = i ∧ m = j then t else 0) u v))
      (gradW act dact dl ε γ c L W u v l i j) 0 := by
  have hkL : L - (l + 1) + 1 ≤ L := by omega
  have hlk : L - (L - (l + 1) + 1) = l := by omega
  have hL1 : L - (L - (l + 1)) = l + 1 := by omega
  set k := L - (l + 1) with hk
  set W' : ℝ → ℕ → Fin n → Fin n → ℝ :=
    fun t l' k' m => W l' k' m + if l' = l ∧ k' = i ∧ m = j then t else 0 with hW'
  have hloss : ∀ t, ℓ (netOut act ε γ c L (W' t) u v)
      = tailF act ε γ c L ℓ W v k (blockMap act ε γ c (W' t l) (netX act ε γ c W u l)) := by
    intro t
    have e1 := tailF_netX act ε γ c L ℓ (W' t) u v (k + 1) hkL
    rw [hlk] at e1
    rw [← e1]
    show tailF act ε γ c L ℓ (W' t) v k
        (blockMap act ε γ c (W' t (L - (k + 1))) (netX act ε γ c (W' t) u l)) = _
    rw [hlk]
    have hx : netX act ε γ c (W' t) u l = netX act ε γ c W u l :=
      netX_congr act ε γ c u l (fun j' hj' => by
        funext a b; simp [hW', Nat.ne_of_lt hj'])
    have hT : tailF act ε γ c L ℓ (W' t) v k = tailF act ε γ c L ℓ W v k :=
      tailF_congr act ε γ c L ℓ v k (by omega) (fun j' hj1 hj2 => by
        have : j' ≠ l := by omega
        funext a b; simp [hW', this])
    rw [hx, hT]
  have hβ : ∀ a, HasDerivAt (fun t : ℝ => blockMap act ε γ c (W' t l) (netX act ε γ c W u l) a)
      (if a = i then c * (act (nz ε γ (netX act ε γ c W u l) j) * (1 / Real.sqrt n)) else 0) 0 := by
    intro a
    have hco : (fun t : ℝ => blockMap act ε γ c (W' t l) (netX act ε γ c W u l) a)
        = fun t => blockMap act ε γ c (W' 0 l) (netX act ε γ c W u l) a
            + t * (if a = i then c * (act (nz ε γ (netX act ε γ c W u l) j) * (1 / Real.sqrt n)) else 0) := by
      funext t
      by_cases ha : a = i
      · simp only [blockMap, Ops.residualAdd, Ops.linear_apply, hW', ha, true_and, ite_true]
        simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
        ring
      · simp [blockMap, Ops.residualAdd, Ops.linear_apply, hW', ha]
    rw [hco]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (if a = i then c * (act (nz ε γ (netX act ε γ c W u l) j) * (1 / Real.sqrt n)) else 0)).const_add
        (blockMap act ε γ c (W' 0 l) (netX act ε γ c W u l) a)
  have hd := tail_hasDerivAt hact hℓ hε γ c L W v k
    (fun t => blockMap act ε γ c (W' t l) (netX act ε γ c W u l)) _ hβ
  have hfun : (fun t => ℓ (netOut act ε γ c L
        (fun l' k m => W l' k m + if l' = l ∧ k = i ∧ m = j then t else 0) u v))
      = fun t => tailF act ε γ c L ℓ W v k (blockMap act ε γ c (W' t l) (netX act ε γ c W u l)) :=
    funext hloss
  rw [hfun]
  refine hd.congr_deriv ?_
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have hW0 : W' 0 l = W l := by funext a b; simp [hW']
  have hy : blockMap act ε γ c (W' 0 l) (netX act ε γ c W u l) = netX act ε γ c W u (L - k) := by
    rw [hW0, hL1]; rfl
  rw [hy, tailG_netX act ε γ c L dact dl W u v k (by omega) i]
  unfold gradW
  ring

end Param

end TensorEngine.Programs.PreNorm
