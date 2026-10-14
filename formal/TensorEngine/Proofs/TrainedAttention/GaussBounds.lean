/- The Gaussian attention witness, part 4: deterministic facts about the witness network, valid for every draw or on the
   operator-norm events of single arrays: the embedding output is a column of the Gaussian embedding, the normalised
   vectors have squared norm at most d_model, the attention rows are probability vectors, and the values and the
   attention output are bounded on the operator-norm events of W_v and the embedding. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.GaussScales
import TensorEngine.Proofs.TrainedAttention.Local3
import TensorEngine.Proofs.TrainedAttention.NormDet

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

/-- The embedding output at position s is the Gaussian embedding's column of that position's token. -/
theorem h_eq (N : ℝ) (ω : Om N) (s : Fin (T N)) (i : Fin (H N * D N)) :
    (net N ω).h s i = Ze N i ⟨s.1, s.2⟩ ω := by
  simp only [Inst.h, x_net, linear_apply, net_We, net_ke]
  simp [onehot]

/-- The number of coordinates of the stream. -/
noncomputable abbrev nn (N : ℝ) : ℕ := H N * D N

theorem H_pos (N : ℝ) : 0 < H N := by have := Cfg.hH; show 0 < Cfg.Hn; omega
theorem T_pos (N : ℝ) : 0 < T N := by have := Cfg.hT; show 0 < Cfg.Tn; omega
theorem V_pos (N : ℝ) : 0 < V N := by have := Cfg.hT; show 0 < Cfg.Tn; omega

theorem nn_pos (N : ℝ) : 0 < nn N := Nat.mul_pos (H_pos N) (D_pos N)

/-- The normalised vector (gain 1) has squared norm at most d_model. -/
theorem sumsq_le_of_ms {n : ℕ} (hn : 0 < n) (x : Fin n → ℝ) (c : ℝ) (h : meanSquare n x ≤ c) :
    ∑ i, x i ^ 2 ≤ n * c := by
  rw [meanSquare_eq, div_le_iff₀ (by exact_mod_cast hn)] at h
  linarith

theorem xh_sumsq_le (N : ℝ) (ω : Om N) (s : Fin (T N)) : ∑ i, ((net N ω).xh s i) ^ 2 ≤ (nn N : ℝ) := by
  have h := ms_rmsnormGain_le (nn N) (net N ω).eps (by simp) (net N ω).Γ ((net N ω).h s) 1
    (fun i => by simp)
  have := sumsq_le_of_ms (nn_pos N) _ _ h
  simpa [Inst.xh] using this

theorem y_sumsq_le (N : ℝ) (ω : Om N) : ∑ i, ((net N ω).y i) ^ 2 ≤ (nn N : ℝ) := by
  have h := ms_rmsnormGain_le (nn N) (net N ω).epsf (by simp) (net N ω).Γf (net N ω).res 1
    (fun i => by simp)
  have := sumsq_le_of_ms (nn_pos N) _ _ h
  simpa [Inst.y] using this

theorem xh_sq_le (N : ℝ) (ω : Om N) (s : Fin (T N)) (i) : ((net N ω).xh s i) ^ 2 ≤ (nn N : ℝ) :=
  le_trans (Finset.single_le_sum (f := fun i => ((net N ω).xh s i) ^ 2) (fun j _ => sq_nonneg _) (Finset.mem_univ i))
    (xh_sumsq_le N ω s)

theorem y_sq_le (N : ℝ) (ω : Om N) (i) : ((net N ω).y i) ^ 2 ≤ (nn N : ℝ) :=
  le_trans (Finset.single_le_sum (f := fun i => ((net N ω).y i) ^ 2) (fun j _ => sq_nonneg _) (Finset.mem_univ i))
    (y_sumsq_le N ω)

/-- On the operator-norm event of the embedding the embedding output has squared norm at most 64 (V + d_model). -/
theorem h_sumsq_le (N : ℝ) (ω : Om N) (hω : ω ∈ Trained.GaussEv Ze N) (s : Fin (T N)) :
    ∑ i, ((net N ω).h s i) ^ 2 ≤ 64 * ((V N : ℝ) + nn N) := by
  have h := hω (fun j => if j = (⟨s.1, s.2⟩ : Fin (V N)) then (1 : ℝ) else 0)
  have e1 : ∀ i, (∑ j, Ze N i j ω * (if j = (⟨s.1, s.2⟩ : Fin (V N)) then (1 : ℝ) else 0)) = Ze N i ⟨s.1, s.2⟩ ω := by
    intro i; simp
  have e2 : ∑ j : Fin (V N), (if j = (⟨s.1, s.2⟩ : Fin (V N)) then (1 : ℝ) else 0) ^ 2 = 1 := by
    simp [Finset.sum_ite_eq']
  simp only [e1, e2, mul_one] at h
  simp only [h_eq]
  linarith

/-! ### the attention rows -/

theorem P_nonneg (N : ℝ) (ω : Om N) (hd : Fin (H N)) (s : Fin (T N)) : 0 ≤ (net N ω).P hd s :=
  csr_nonneg _ _ s

theorem P_sum (N : ℝ) (ω : Om N) (hd : Fin (H N)) : ∑ s, (net N ω).P hd s = 1 :=
  causalSoftmaxRow_sum _ _

theorem P_le_one (N : ℝ) (ω : Om N) (hd : Fin (H N)) (s : Fin (T N)) : (net N ω).P hd s ≤ 1 := by
  rw [← P_sum N ω hd]
  exact Finset.single_le_sum (f := fun s => (net N ω).P hd s) (fun j _ => P_nonneg N ω hd j) (Finset.mem_univ s)

/-- On the operator-norm event of W_v a value vector has squared norm at most 128 d_model² / N. -/
theorem v_sumsq_le (N : ℝ) (hN : 0 < N) (ω : Om N) (hω : ω ∈ Trained.GaussEv Zv N) (s : Fin (T N)) :
    ∑ i, ((net N ω).v s i) ^ 2 ≤ 128 * (nn N : ℝ) ^ 2 / N := by
  have h := hω ((net N ω).xh s)
  have e : ∀ i, (net N ω).v s i = (Real.sqrt N)⁻¹ * ∑ j, Zv N i j ω * (net N ω).xh s j := by
    intro i
    simp only [Inst.v, linear_apply, net_Wv, net_kv, mul_one, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [e, mul_pow]
  rw [← Finset.mul_sum, inv_pow, Real.sq_sqrt hN.le]
  have := xh_sumsq_le N ω s
  have h64 : ∑ i, (∑ j, Zv N i j ω * (net N ω).xh s j) ^ 2 ≤ 64 * ((nn N : ℝ) + nn N) * (nn N : ℝ) :=
    h.trans (mul_le_mul_of_nonneg_left this (by positivity))
  calc N⁻¹ * ∑ i, (∑ j, Zv N i j ω * (net N ω).xh s j) ^ 2 ≤ N⁻¹ * (64 * ((nn N : ℝ) + nn N) * nn N) :=
        mul_le_mul_of_nonneg_left h64 (inv_nonneg.2 hN.le)
    _ = 128 * (nn N : ℝ) ^ 2 / N := by field_simp; ring

/-- On the operator-norm event of W_v the attention output has squared norm at most 256 d_model² / N. -/
theorem Z_sumsq_le (N : ℝ) (hN : 0 < N) (ω : Om N) (hω : ω ∈ Trained.GaussEv Zv N) :
    ∑ i, ((net N ω).Z i) ^ 2 ≤ 128 * (T N : ℝ) * (nn N : ℝ) ^ 2 / N := by
  have h := sum_sq_jensen_head (H := H N) (D := D N) (T := T N) (fun hd s => (net N ω).P hd s)
    (fun s => (net N ω).v s) 1 (fun hd s => P_nonneg N ω hd s) (fun hd => P_sum N ω hd)
    (fun hd s => P_le_one N ω hd s)
  have e : ∑ i, ((net N ω).Z i) ^ 2 = ∑ i, (∑ s, (net N ω).P (headOf i) s * (net N ω).v s i) ^ 2 := rfl
  rw [e]
  refine h.trans ?_
  rw [one_mul, Finset.sum_comm]
  have : ∀ s, ∑ i, ((net N ω).v s i) ^ 2 ≤ 128 * (nn N : ℝ) ^ 2 / N := fun s => v_sumsq_le N hN ω hω s
  calc ∑ i, ∑ s, ((net N ω).v s i) ^ 2 = ∑ s, ∑ i, ((net N ω).v s i) ^ 2 := Finset.sum_comm
    _ ≤ ∑ _s : Fin (T N), 128 * (nn N : ℝ) ^ 2 / N := Finset.sum_le_sum fun s _ => this s
    _ = 128 * (T N : ℝ) * (nn N : ℝ) ^ 2 / N := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring

end TensorEngine.Rules.TrainedAttn.Gw
