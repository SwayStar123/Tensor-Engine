/- The backward recursion of the executed residual network is the gradient of the loss (coordinate derivatives of
   ℓ ∘ f through the executed ops): ∂L/∂u_i = δ_0,i/n, ∂L/∂v_i = ℓ'(f) x_L,i/n, ∂L/∂W_l,ij = c δ_(l+1),i act(x_l,j)/(n √n)
   (`gradU`, `gradV`, `gradW`), for act differentiable with derivative act' and ℓ differentiable with derivative ℓ'. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Prod
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import TensorEngine.Proofs.ResidualLimit.GradTail

open Finset

noncomputable section

namespace TensorEngine.Programs.ResNet

lemma netX_congr (act : ℝ → ℝ) (c : ℝ) {n : ℕ} {W W' : ℕ → Fin n → Fin n → ℝ} (u : Fin n → ℝ) :
    ∀ l, (∀ j, j < l → W j = W' j) → netX act c W u l = netX act c W' u l := by
  intro l
  induction l with
  | zero => intro _; rfl
  | succ l ih =>
      intro h
      have h1 := ih fun j hj => h j (Nat.lt_succ_of_lt hj)
      show blockMap act c (W l) (netX act c W u l) = blockMap act c (W' l) (netX act c W' u l)
      rw [h l (Nat.lt_succ_self l), h1]

lemma tailF_congr (act : ℝ → ℝ) (c : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) {n : ℕ} {W W' : ℕ → Fin n → Fin n → ℝ}
    (v : Fin n → ℝ) :
    ∀ k, k ≤ L → (∀ j, L - k ≤ j → j < L → W j = W' j) →
      tailF act c L ℓ W v k = tailF act c L ℓ W' v k := by
  intro k
  induction k with
  | zero => intro _ _; rfl
  | succ k ih =>
      intro hk h
      have h1 := ih (by omega) fun j hj hjL => h j (by omega) hjL
      funext x
      show tailF act c L ℓ W v k (blockMap act c (W (L - (k + 1))) x)
        = tailF act c L ℓ W' v k (blockMap act c (W' (L - (k + 1))) x)
      rw [h (L - (k + 1)) le_rfl (by omega), h1]

lemma linearT_smul' (κ a : ℝ) {n : ℕ} (Wm : Fin n → Fin n → ℝ) (y : Fin n → ℝ) (j : Fin n) :
    Ops.linearT κ Wm (fun i => a * y i) j = a * Ops.linearT κ Wm y j := by
  simp only [Ops.linearT_apply, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Along the forward trajectory the tail loss with k blocks remaining is the loss. -/
lemma tailF_netX (act : ℝ → ℝ) (c : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    ∀ k, k ≤ L →
      tailF act c L ℓ W v k (netX act c W u (L - k)) = ℓ (netOut act c L W u v) := by
  intro k
  induction k with
  | zero => intro _; rfl
  | succ k ih =>
      intro hk
      show tailF act c L ℓ W v k (netX act c W u (L - (k + 1) + 1)) = _
      rw [show L - (k + 1) + 1 = L - k by omega]
      exact ih (by omega)

/-- The gradient along the forward trajectory is the backprop signal divided by n. -/
lemma tailG_netX (act dact dl : ℝ → ℝ) (c : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    ∀ k, k ≤ L → ∀ i,
      tailG act dact dl c L W v k (netX act c W u (L - k)) i
        = 1 / (n : ℝ) * netDk act dact dl c L W u v k i := by
  intro k
  induction k with
  | zero => intro _ i; rfl
  | succ k ih =>
      intro hk i
      have hx : blockMap act c (W (L - (k + 1))) (netX act c W u (L - (k + 1))) = netX act c W u (L - k) := by
        show netX act c W u (L - (k + 1) + 1) = _
        rw [show L - (k + 1) + 1 = L - k by omega]
      show tailG act dact dl c L W v k (blockMap act c (W (L - (k + 1))) (netX act c W u (L - (k + 1)))) i
          + c * dact (netX act c W u (L - (k + 1)) i) * Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1)))
              (tailG act dact dl c L W v k (blockMap act c (W (L - (k + 1))) (netX act c W u (L - (k + 1))))) i
        = 1 / (n : ℝ) * (netDk act dact dl c L W u v k i + c * dact (netX act c W u (L - (k + 1)) i)
              * Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1))) (netDk act dact dl c L W u v k) i)
      rw [hx]
      have hf : tailG act dact dl c L W v k (netX act c W u (L - k))
          = fun i => 1 / (n : ℝ) * netDk act dact dl c L W u v k i := funext fun i => ih (by omega) i
      rw [hf, linearT_smul']
      ring

section Param

variable {act dact dl ℓ : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) (hℓ : ∀ f, HasDerivAt ℓ (dl f) f)
  (c : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ)

lemma hasDerivAt_line (z : Fin n → ℝ) (i : Fin n) :
    HasDerivAt (fun t : ℝ => fun k => z k + if k = i then t else 0) (Pi.single i 1) 0 := by
  rw [hasDerivAt_pi]
  intro k
  by_cases hk : k = i
  · subst hk
    simpa using (hasDerivAt_id (0 : ℝ)).const_add (z k)
  · simpa [hk, Pi.single_eq_of_ne hk] using hasDerivAt_const (0 : ℝ) (z k)

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂u_i = δ_0,i / n. -/
theorem gradU_hasDerivAt (i : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act c L W (fun k => u k + if k = i then t else 0) v))
      (gradU act dact dl c L W u v i) 0 := by
  have hF : ∀ u' : Fin n → ℝ, ℓ (netOut act c L W u' v) = tailF act c L ℓ W v L u' := fun u' => by
    have := tailF_netX act c L ℓ W u' v L le_rfl
    rw [Nat.sub_self] at this
    exact this.symm
  have hfun : (fun t => ℓ (netOut act c L W (fun k => u k + if k = i then t else 0) v))
      = fun t => tailF act c L ℓ W v L (fun k => u k + if k = i then t else 0) := funext fun t => hF _
  rw [hfun]
  have h0 : u = (fun k => u k + if k = i then (0 : ℝ) else 0) := by funext k; simp
  have hd := (tail_hasFDerivAt hact hℓ c L W v L u).comp_hasDerivAt_of_eq (x := (0 : ℝ))
    (hasDerivAt_line u i) h0
  refine hd.congr_deriv ?_
  rw [dotL_apply]
  have := tailG_netX act dact dl c L W u v L le_rfl i
  rw [Nat.sub_self] at this
  simp only [Pi.single_apply, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  unfold gradU
  rw [← this]
  rfl

include hℓ in
/-- ∂(ℓ ∘ f)/∂v_i = ℓ'(f) x_L,i / n. -/
theorem gradV_hasDerivAt (i : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act c L W u (fun k => v k + if k = i then t else 0)))
      (gradV act dl c L W u v i) 0 := by
  have hf : (fun t => netOut act c L W u (fun k => v k + if k = i then t else 0))
      = fun t => netOut act c L W u v + t * (netX act c W u L i * (1 / (n : ℝ))) := by
    funext t
    simp only [netOut, Ops.linear_apply, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hin : HasDerivAt (fun t => netOut act c L W u (fun k => v k + if k = i then t else 0))
      (netX act c W u L i * (1 / (n : ℝ))) 0 := by
    rw [hf]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (netX act c W u L i * (1 / (n : ℝ)))).const_add
      (netOut act c L W u v)
  have h := (hℓ (netOut act c L W u v)).comp_of_eq 0 hin (by simp [hf])
  unfold gradV
  exact h.congr_deriv (by ring)

include hact hℓ in
/-- ∂(ℓ ∘ f)/∂W_l,ij = c δ_(l+1),i act(x_l,j) / (n √n). -/
theorem gradW_hasDerivAt {l : ℕ} (hl : l < L) (i j : Fin n) :
    HasDerivAt (fun t => ℓ (netOut act c L
        (fun l' k m => W l' k m + if l' = l ∧ k = i ∧ m = j then t else 0) u v))
      (gradW act dact dl c L W u v l i j) 0 := by
  have hkL : L - (l + 1) + 1 ≤ L := by omega
  have hlk : L - (L - (l + 1) + 1) = l := by omega
  have hL1 : L - (L - (l + 1)) = l + 1 := by omega
  set k := L - (l + 1) with hk
  set W' : ℝ → ℕ → Fin n → Fin n → ℝ :=
    fun t l' k' m => W l' k' m + if l' = l ∧ k' = i ∧ m = j then t else 0 with hW'
  have hloss : ∀ t, ℓ (netOut act c L (W' t) u v)
      = tailF act c L ℓ W v k (blockMap act c (W' t l) (netX act c W u l)) := by
    intro t
    have e1 := tailF_netX act c L ℓ (W' t) u v (k + 1) hkL
    rw [hlk] at e1
    rw [← e1]
    show tailF act c L ℓ (W' t) v k (blockMap act c (W' t (L - (k + 1))) (netX act c (W' t) u l)) = _
    rw [hlk]
    have hx : netX act c (W' t) u l = netX act c W u l :=
      netX_congr act c u l (fun j' hj' => by
        funext a b; simp [hW', Nat.ne_of_lt hj'])
    have hT : tailF act c L ℓ (W' t) v k = tailF act c L ℓ W v k :=
      tailF_congr act c L ℓ v k (by omega) (fun j' hj1 hj2 => by
        have : j' ≠ l := by omega
        funext a b; simp [hW', this])
    rw [hx, hT]
  have hβ : HasDerivAt (fun t : ℝ => blockMap act c (W' t l) (netX act c W u l))
      (fun a => if a = i then c * (act (netX act c W u l j) * (1 / Real.sqrt n)) else 0) 0 := by
    rw [hasDerivAt_pi]
    intro a
    have hco : (fun t : ℝ => blockMap act c (W' t l) (netX act c W u l) a)
        = fun t => blockMap act c (W' 0 l) (netX act c W u l) a
            + t * (if a = i then c * (act (netX act c W u l j) * (1 / Real.sqrt n)) else 0) := by
      funext t
      by_cases ha : a = i
      · simp only [blockMap, Ops.residualAdd, Ops.linear_apply, hW', ha, true_and, ite_true]
        simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
        ring
      · simp [blockMap, Ops.residualAdd, Ops.linear_apply, hW', ha]
    rw [hco]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const
      (if a = i then c * (act (netX act c W u l j) * (1 / Real.sqrt n)) else 0)).const_add
        (blockMap act c (W' 0 l) (netX act c W u l) a)
  have hF := tail_hasFDerivAt hact hℓ c L W v k (blockMap act c (W' 0 l) (netX act c W u l))
  have hd := hF.comp_hasDerivAt (x := (0 : ℝ)) hβ
  have hfun : (fun t => ℓ (netOut act c L (fun l' k m => W l' k m + if l' = l ∧ k = i ∧ m = j then t else 0) u v))
      = (tailF act c L ℓ W v k) ∘ (fun t : ℝ => blockMap act c (W' t l) (netX act c W u l)) :=
    funext hloss
  rw [hfun]
  refine hd.congr_deriv ?_
  rw [dotL_apply]
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have hW0 : W' 0 l = W l := by funext a b; simp [hW']
  have hy : blockMap act c (W' 0 l) (netX act c W u l) = netX act c W u (L - k) := by
    rw [hW0, hL1]; rfl
  rw [hy, tailG_netX act dact dl c L W u v k (by omega) i]
  unfold gradW
  ring

end Param

end TensorEngine.Programs.ResNet
