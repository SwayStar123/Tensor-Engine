/- The row functions of the pre-norm residual network's training program: the stream x_l^t, the readout weights v_t and the
   backprop signals δ_l^t at step t, as functions of the G-var row `u` and the moment vector `m` (both by index).

   Slots of step t (all numbers of ℕ, no division): s = l (0 ≤ l ≤ L): x_l^t; s = L + 1: v_t; s = 2L + 2 − l (0 ≤ l ≤ L):
   δ_l^t. The branch input of block l is z_l^t = act(a_l^t), a_l^t = γ sc(M(l,t)) x_l^t (the executed RMSNorm with the scale
   function sc(m) = 1/sqrt(m + ε) at the moment M(l,t) = ms(x_l^t)). With W_l^(t) = W_l − η_W c Σ_(r<t) δ_(l+1)^r z_l^rᵀ/√n,
   the stream recursion reads
     x_0^t = u_0 − η_u Σ_(r<t) δ_0^r,   x_(l+1)^t = x_l^t + c (g_l^t − η_W c Σ_(r<t) P(l, r, t) δ_(l+1)^r)
   (g_l^t = the G-var of the forward use of W_l, P = the moment ⟨z_l^r, z_l^t⟩_n) and backwards
     δ_L^t = ℓ'(f_t) v_t,
     δ_l^t = δ_(l+1)^t + γ sc(M(l,t)) (w_l^t − x_l^t sc(M(l,t))² τ(l,t))
   with w_l^t = c act'(a_l^t) (b_l^t − η_W c Σ_(r<t) Q(l, r, t) z_l^r) (b_l^t = the G-var of the transposed use of W_l,
   Q = ⟨δ_(l+1)^r, δ_(l+1)^t⟩_n) and τ(l,t) = ⟨w_l^t, x_l^t⟩_n: the executed norm backward `Ops.rmsnormGainVjp`,
   v_t = v_0 − η_v Σ_(r<t) ℓ'(f_r) x_L^r. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.Layout

noncomputable section

namespace TensorEngine.Programs.PreNorm

section Rows

variable (act dact dl sc : ℝ → ℝ) (c ηu ηW ηv γ : ℝ) (L T : ℕ)

/-- The row value of slot s at step t (u: G-vars of the row, m: moments). -/
def val (u m : ℕ → ℝ) (t s : ℕ) : ℝ :=
  if h0 : s = 0 then u 0 - ηu * ∑ r : Fin t, val u m r (2 * L + 2)
  else if h1 : s ≤ L then val u m t (s - 1) + c * (u (iF L T (s - 1) t) - ηW * c * ∑ r : Fin t,
      m (iP L T (s - 1) r t) * val u m r (2 * L + 2 - s))
  else if h2 : s = L + 1 then u 1 - ηv * ∑ r : Fin t, dl (m (iO L T r)) * val u m r L
  else if h3 : s = L + 2 then dl (m (iO L T t)) * val u m t (L + 1)
  else val u m t (s - 1) + γ * sc (m (iM L T (2 * L + 2 - s) t)) *
      (c * dact (γ * sc (m (iM L T (2 * L + 2 - s) t)) * val u m t (2 * L + 2 - s))
        * (u (iB L T (2 * L + 2 - s) t) - ηW * c * ∑ r : Fin t, m (iQ L T (2 * L + 2 - s) r t)
          * act (γ * sc (m (iM L T (2 * L + 2 - s) r)) * val u m r (2 * L + 2 - s)))
       - val u m t (2 * L + 2 - s) * sc (m (iM L T (2 * L + 2 - s) t)) ^ 2 * m (iA L T (2 * L + 2 - s) t))
termination_by (t, s)
decreasing_by
  all_goals first
    | exact Prod.Lex.left _ _ r.isLt
    | exact Prod.Lex.right _ (by omega)

/-- The gradient at the norm's output of block l at step t, w_l^t = c act'(a_l^t) (b_l^t − η_W c Σ_(r<t) Q(l,r,t) z_l^r)
    (the radial moment τ(l,t) is the mean of w_l^t x_l^t). -/
def wRow (u m : ℕ → ℝ) (t l : ℕ) : ℝ :=
  c * dact (γ * sc (m (iM L T l t)) * val act dact dl sc c ηu ηW ηv γ L T u m t l)
    * (u (iB L T l t) - ηW * c * ∑ r : Fin t, m (iQ L T l r t)
      * act (γ * sc (m (iM L T l r)) * val act dact dl sc c ηu ηW ηv γ L T u m r l))

/-! ### Unfolding -/

variable {act dact dl sc : ℝ → ℝ} {c ηu ηW ηv γ : ℝ} {L T : ℕ} {u m : ℕ → ℝ}

lemma val_X0 (t : ℕ) :
    val act dact dl sc c ηu ηW ηv γ L T u m t 0
      = u 0 - ηu * ∑ r : Fin t, val act dact dl sc c ηu ηW ηv γ L T u m r (2 * L + 2) := by
  rw [val, dif_pos rfl]

lemma val_X (t : ℕ) {s : ℕ} (h1 : 1 ≤ s) (h2 : s ≤ L) :
    val act dact dl sc c ηu ηW ηv γ L T u m t s = val act dact dl sc c ηu ηW ηv γ L T u m t (s - 1)
      + c * (u (iF L T (s - 1) t) - ηW * c * ∑ r : Fin t,
        m (iP L T (s - 1) r t) * val act dact dl sc c ηu ηW ηv γ L T u m r (2 * L + 2 - s)) := by
  rw [val, dif_neg (by omega), dif_pos h2]

lemma val_V (t : ℕ) :
    val act dact dl sc c ηu ηW ηv γ L T u m t (L + 1)
      = u 1 - ηv * ∑ r : Fin t, dl (m (iO L T r)) * val act dact dl sc c ηu ηW ηv γ L T u m r L := by
  rw [val, dif_neg (by omega), dif_neg (by omega), dif_pos rfl]

lemma val_DL (t : ℕ) :
    val act dact dl sc c ηu ηW ηv γ L T u m t (L + 2)
      = dl (m (iO L T t)) * val act dact dl sc c ηu ηW ηv γ L T u m t (L + 1) := by
  rw [val, dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_pos rfl]

/-- The backward step through block l = 2L + 2 − s (s ≥ L + 3): δ_l = δ_(l+1) + γ sc(M) (w − x sc(M)² τ). -/
lemma val_D (t : ℕ) {s : ℕ} (h : L + 3 ≤ s) :
    val act dact dl sc c ηu ηW ηv γ L T u m t s = val act dact dl sc c ηu ηW ηv γ L T u m t (s - 1)
      + γ * sc (m (iM L T (2 * L + 2 - s) t)) *
        (wRow act dact dl sc c ηu ηW ηv γ L T u m t (2 * L + 2 - s)
          - val act dact dl sc c ηu ηW ηv γ L T u m t (2 * L + 2 - s) * sc (m (iM L T (2 * L + 2 - s) t)) ^ 2
            * m (iA L T (2 * L + 2 - s) t)) := by
  rw [val, dif_neg (by omega), dif_neg (by omega), dif_neg (by omega), dif_neg (by omega)]
  rfl

end Rows

end TensorEngine.Programs.PreNorm
