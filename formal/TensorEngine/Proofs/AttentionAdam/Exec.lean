/- T executed Adam steps of the attention network ARE the executed attention program (exact, every width, every
   weight value). Starting from the program's arrays (`W0`: matrices 0-3, v_0 = g^rd; tokens `Htok` from the
   embedding G-vars; moments 0), the shipped Adam run `AttentionAdam.run` with the μP rates `lrv`, `epsv` keeps the
   entry form `EF` (induction: the gradients of every earlier step are the program's outer products, `grad_of_ef`,
   and Adam's width factors cancel, `weight_of_grad`), so the outputs, scores, attention weights and attendBackP
   moments of every step t ≤ T are the program's moments (`t_steps_executed`). -/
import TensorEngine.Proofs.AttentionAdam.Step

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops AttnNet

variable {S d : ℕ} (c : Cfg S d) (T : ℕ) {n : ℕ} (Ws : Idx (K S d T + 4) n → ℝ)

local notation "Aa" => aA c T Ws
local notation "Zz" => aZ c T Ws
local notation "Hh" => Htok c T Ws

/-- If the gradients of all earlier steps are the program's outer products, the weights have the entry form. -/
lemma ef_of_grad (t : ℕ) (h : ∀ r < t, GradId c T Ws r) : EF c T Ws t := by
  obtain ⟨hQ, hK, hV, hO, hv⟩ := run_matrix_invariant c.adam (lrv c n) (epsv c n) c.dl Hh (W0 c T Ws) t
  have hlr : ∀ u : Fin 5, u ≠ 4 → lrv c n u = c.adam.η / Real.sqrt n := fun u hu => by simp [lrv, hu]
  have heps : ∀ u : Fin 5, u ≠ 4 → epsv c n u = c.adam.ε / (n * Real.sqrt n) := fun u hu => by simp [epsv, hu]
  dsimp only [EF]
  refine ⟨fun i j => ?_, fun i j => ?_, fun i j => ?_, fun i j => ?_, fun i => ?_⟩
  · have hC := mul_pos (cast_pos_of i) (sqrt_pos_of i)
    show (exRun c T Ws t).WQ.weight i j = _
    rw [exRun, hQ, heps 0 (by decide), hlr 0 (by decide)]
    exact weight_of_grad c.adam _ hC _ _ _ (fun r hr => (h r hr).1) i j
  · have hC := mul_pos (cast_pos_of i) (sqrt_pos_of i)
    show (exRun c T Ws t).WK.weight i j = _
    rw [exRun, hK, heps 1 (by decide), hlr 1 (by decide)]
    exact weight_of_grad c.adam _ hC _ _ _ (fun r hr => (h r hr).2.1) i j
  · have hC := mul_pos (cast_pos_of i) (sqrt_pos_of i)
    show (exRun c T Ws t).WV.weight i j = _
    rw [exRun, hV, heps 2 (by decide), hlr 2 (by decide)]
    exact weight_of_grad c.adam _ hC _ _ _ (fun r hr => (h r hr).2.2.1) i j
  · have hC := mul_pos (cast_pos_of i) (sqrt_pos_of i)
    show (exRun c T Ws t).WO.weight i j = _
    rw [exRun, hO, heps 3 (by decide), hlr 3 (by decide)]
    exact weight_of_grad c.adam _ hC _ _ _ (fun r hr => (h r hr).2.2.2.1) i j
  · show (exRun c T Ws t).v.weight i 0 = _
    rw [exRun, hv, show epsv c n 4 = c.adam.ε / n by simp [epsv], show lrv c n 4 = c.adam.η by simp [lrv]]
    exact weight_of_grad c.adam _ (cast_pos_of i) _ _ (fun r i _ => gvR c (Aa i) (Zz i) r)
      (fun r hr i _ => (h r hr).2.2.2.2 i) i 0

/-- The entry form holds after every t ≤ T executed steps. -/
theorem ef_all : ∀ t ≤ T, EF c T Ws t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih => exact fun ht => ef_of_grad c T Ws t fun r hr => grad_of_ef (ih r hr (by omega)) (by omega)

/-- **T executed Adam steps of attention are the executed program.** Every G-var is the executed op of its
    matrix on its input, every event is its exact average over the rows, and after t ≤ T steps the outputs, the
    scores and the attention weights are the program's moments (and their causal softmax), the attention outputs
    Y_tp and readout v_t are the program's rows, and for t < T the executed attendBackP is the moment
    ⟨gA_tp, V_tq⟩_n. -/
theorem t_steps_executed :
    (∀ k, k < K S d T → ∀ i : Fin n, Aa i k = (if aTr S d k then
        Ops.linearT (1 / Real.sqrt n) (blk Ws (aMat S d T k)) (fun j => phiRow c k (Aa j) (Zz j))
      else Ops.linear (1 / Real.sqrt n) (blk Ws (aMat S d T k)) (fun j => phiRow c k (Aa j) (Zz j))) i) ∧
    (∀ (s : Slot S d) (i : Fin n), Zz i (idx s) = evSlot c Aa Zz s i) ∧
    ∀ t ≤ T, let W := (exRun c T Ws t).weights
      (∀ p, nF W Hh p = (∑ l, vR c (Aa l) (Zz l) t * yR c (Aa l) (Zz l) t p) / n) ∧
      (∀ p q, nSc W Hh p q = (∑ l, xR c (Aa l) (Zz l) 0 t p * xR c (Aa l) (Zz l) 1 t q) / n) ∧
      (∀ p q, nP W Hh p q =
        causalSoftmaxRow p (fun k => (∑ l, xR c (Aa l) (Zz l) 0 t p * xR c (Aa l) (Zz l) 1 t k) / n) q) ∧
      (∀ p i, nY W Hh p i = yR c (Aa i) (Zz i) t p) ∧ (∀ i, W.v i = vR c (Aa i) (Zz i) t) ∧
      (t < T → ∀ p q, bPm c.dl W Hh p q = (∑ l, gAR c (Aa l) (Zz l) t p * xR c (Aa l) (Zz l) 2 t q) / n) := by
  refine ⟨fun k hk i => aA_col c T Ws hk i, fun s i => aZ_idx c T Ws s i, fun t ht => ?_⟩
  have hE := ef_all c T Ws t ht
  have hSc : ∀ p q, nSc (exRun c T Ws t).weights Hh p q
      = (∑ l, xR c (Aa l) (Zz l) 0 t p * xR c (Aa l) (Zz l) 1 t q) / n := fun p q => by
    rw [nSc_apply]
    simp only [fwd_Q hE, fwd_K hE]
    ring
  refine ⟨fun p => ?_, hSc, fun p q => ?_, fwd_Y hE ht, hE.2.2.2.2, fun hT p q => ?_⟩
  · rw [nF_apply]
    simp only [hE.2.2.2.2, fwd_Y hE ht]
    ring
  · rw [nP_apply]
    exact congrArg (fun s => causalSoftmaxRow p s q) (funext (hSc p))
  · rw [bPm_apply]
    simp only [bwd_A hE hT, fwd_V hE, div_mul_eq_mul_div, ← Finset.sum_div]

end TensorEngine.Programs.AttentionAdam.Prog
