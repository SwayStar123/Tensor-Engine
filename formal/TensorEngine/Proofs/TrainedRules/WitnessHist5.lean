/- Non-vacuity witness with a NONZERO training history, part 5: the history really is nonzero, and the earlier layers'
   steps depend on the LATER layers' init weights (the very dependence that gradient independence would forbid).

   For every width N ≥ 1 there are two draws ω, ω' of the Gaussian init, both on the operator-norm event E_N, that
   agree on the init matrices W_in and W_h1 (the coordinates of Z1 and Z2) and differ only in the readout (Z3 is zeroed
   in ω'): the Adam steps of W_in and W_h1 at the (0, 0) entry vanish at ω' (the backprop gradient is zero) and, for
   c ≠ 0, do not vanish at ω; so are the (0,0) steps of W_out. The draws are the "single-entry" init: the matrices
   with a one in their (0,0) entry and zeros elsewhere (scaled by the init scales), so the check is explicit.
   Hence the steps are neither zero nor functions of the earlier layers' init alone. (Only the (0, 0) entries are
   checked: this shows non-triviality, not the size of the step; the size is the theorem's content.) -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.WitnessHist4

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp Claims TensorEngine.Rules

/-! ### Adam's direction on a constant gradient sequence -/

theorem mom1_const (b γ : ℝ) (t : ℕ) : Actions.mom1 b (fun _ => γ) t = γ * (1 - b ^ t) := by
  induction t with
  | zero => simp [Actions.mom1]
  | succ t ih => simp only [Actions.mom1, ih]; ring

theorem mom2_const (b γ : ℝ) (t : ℕ) : Actions.mom2 b (fun _ => γ) t = γ ^ 2 * (1 - b ^ t) := by
  induction t with
  | zero => simp [Actions.mom2]
  | succ t ih => simp only [Actions.mom2, ih]; ring

/-- With the gradient frozen, Adam's direction is γ / (|γ| + ε) at every step count t ≥ 1. -/
theorem adamDir_const {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) {t : ℕ} (ht : 1 ≤ t) (γ : ℝ) :
    Actions.adamDir b1 b2 ε (fun _ => γ) t = γ / (|γ| + ε) := by
  have hb1l : b1 < 1 := by nlinarith
  have hb2p : 0 < b2 := lt_of_le_of_lt (sq_nonneg b1) hb
  have h1 : 1 - b1 ^ t ≠ 0 := (sub_pos.2 (pow_lt_one₀ hb1 hb1l (by omega))).ne'
  have h2 : 1 - b2 ^ t ≠ 0 := (sub_pos.2 (pow_lt_one₀ hb2p.le hb2 (by omega))).ne'
  unfold Actions.adamDir
  rw [mom1_const, mom2_const, mul_div_assoc, div_self h1, mul_one, mul_div_assoc, div_self h2, mul_one,
    Real.sqrt_sq_eq_abs]

/-! ### the single-entry draws -/

/-- The draw with a one in the (0,0) entry of Z1 and Z2 and `a` in the (0,0) entry of Z3, zeros elsewhere. -/
noncomputable def pt (N : ℝ) (a : ℝ) : Om N := fun s =>
  match s with
  | Sum.inl (i, j) => if i.val = 0 ∧ j.val = 0 then 1 else 0
  | Sum.inr (Sum.inl (i, j)) => if i.val = 0 ∧ j.val = 0 then 1 else 0
  | Sum.inr (Sum.inr (i, j)) => if i.val = 0 ∧ j.val = 0 then a else 0

theorem sum_fin_zero_index {n : ℕ} (h : 0 < n) (f : Fin n → ℝ) (hf : ∀ j : Fin n, j.val ≠ 0 → f j = 0) :
    ∑ j, f j = f ⟨0, h⟩ :=
  Finset.sum_eq_single _ (fun j _ hj => hf j (fun h0 => hj (Fin.ext h0))) (fun h => absurd (Finset.mem_univ _) h)

theorem ev_of_single {m nn : ℝ → ℕ} (Z : ∀ N, Fin (m N) → Fin (nn N) → Om N → ℝ) (N : ℝ) (ω : Om N) (a : ℝ)
    (ha : a ^ 2 ≤ 1) (hZ : ∀ i j, Z N i j ω = if i.val = 0 ∧ j.val = 0 then a else 0) (hm : 0 < m N)
    (hn : 0 < nn N) : ω ∈ GaussEv Z N := by
  intro u
  have hsum : ∀ i : Fin (m N), ∑ j, Z N i j ω * u j = if i.val = 0 then a * u ⟨0, hn⟩ else 0 := by
    intro i
    by_cases hi : i.val = 0
    · rw [if_pos hi]
      rw [Finset.sum_eq_single (⟨0, hn⟩ : Fin (nn N))]
      · simp [hZ, hi]
      · intro j _ hj
        have : j.val ≠ 0 := fun h0 => hj (Fin.ext h0)
        simp [hZ, this]
      · intro h; exact absurd (Finset.mem_univ _) h
    · rw [if_neg hi]
      exact Finset.sum_eq_zero fun j _ => by simp [hZ, hi]
  simp only [hsum]
  have e : ∑ i : Fin (m N), (if i.val = 0 then a * u ⟨0, hn⟩ else 0) ^ 2 = (a * u ⟨0, hn⟩) ^ 2 := by
    rw [Finset.sum_eq_single (⟨0, hm⟩ : Fin (m N))]
    · simp
    · intro i _ hi
      have : i.val ≠ 0 := fun h0 => hi (Fin.ext h0)
      simp [this]
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [e]
  have h1 : u ⟨0, hn⟩ ^ 2 ≤ ∑ j, u j ^ 2 :=
    Finset.single_le_sum (f := fun j => u j ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ _)
  have h2 : (a * u ⟨0, hn⟩) ^ 2 ≤ ∑ j, u j ^ 2 := by
    rw [mul_pow]
    nlinarith [sq_nonneg (u ⟨0, hn⟩)]
  have h3 : (1 : ℝ) ≤ 64 * ((nn N : ℝ) + m N) := by
    have : (1 : ℝ) ≤ nn N := by exact_mod_cast hn
    have : (0 : ℝ) ≤ m N := Nat.cast_nonneg _
    linarith
  have h4 : 0 ≤ ∑ j, u j ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  nlinarith

theorem pt_mem_event (N : ℝ) (a : ℝ) (ha : a ^ 2 ≤ 1) : pt N a ∈ Mlp2Event Z1 Z2 Z3 N := by
  refine ⟨⟨ev_of_single Z1 N (pt N a) 1 (by norm_num) (fun i j => rfl) (Nat.succ_pos _) Nat.one_pos,
    ev_of_single Z2 N (pt N a) 1 (by norm_num) (fun i j => rfl) (Nat.succ_pos _) (Nat.succ_pos _)⟩,
    ev_of_single Z3 N (pt N a) a ha (fun i j => rfl) Nat.one_pos (Nat.succ_pos _)⟩

/-! ### the forward values and the gradients at the single-entry draw -/

theorem y1_pt (N a : ℝ) (j : Fin (n1 N)) : net.y1 N (pt N a) j = if j.val = 0 then 1 else 0 := by
  rw [y1_eq, sum_fin_zero_index (show 0 < d0 N from Nat.one_pos)]
  · simp [pt]
  · intro k hk; simp [pt, hk]

theorem h1_pt (N a : ℝ) (j : Fin (n1 N)) : net.h1 N (pt N a) j = if j.val = 0 then 1 else 0 := by
  rw [h1_eq, y1_pt]
  by_cases hj : j.val = 0 <;> simp [hj]

theorem y2_pt (N a : ℝ) (j : Fin (n2 N)) :
    net.y2 N (pt N a) j = if j.val = 0 then N ^ (-(1 / 2 : ℝ)) else 0 := by
  rw [y2_eq, sum_fin_zero_index (show 0 < n1 N from Nat.succ_pos _)]
  · by_cases hj : j.val = 0
    · simp [pt, hj, h1_pt]
    · simp [pt, hj]
  · intro k hk; simp [pt, hk]

theorem h2_pt (N a : ℝ) (hN : 0 < N) (j : Fin (n2 N)) :
    net.h2 N (pt N a) j = if j.val = 0 then N ^ (-(1 / 2 : ℝ)) else 0 := by
  rw [h2_eq, y2_pt]
  by_cases hj : j.val = 0
  · simp [hj, (Real.rpow_pos_of_pos hN _).le]
  · simp [hj]

theorem del2_pt (N a : ℝ) (hN : 0 < N) (j : Fin (n2 N)) :
    del2 N (pt N a) j = if j.val = 0 then a * N ^ (-1 : ℝ) else 0 := by
  unfold del2
  have hs : ∑ i : Fin (n3 N), lay3.W0 N i j (pt N a) = if j.val = 0 then N ^ (-1 : ℝ) * a else 0 := by
    rw [sum_fin_zero_index (show 0 < n3 N from Nat.one_pos)]
    · by_cases hj : j.val = 0
      · simp [lay3, Z3, pt, hj]
      · simp [lay3, Z3, pt, hj]
    · intro i hi; simp [lay3, Z3, pt, hi]
  rw [hs]
  by_cases hj : j.val = 0
  · have : 0 < net.y2 N (pt N a) j := by
      rw [y2_pt]; simp [hj, Real.rpow_pos_of_pos hN]
    simp [hj, drelu, this, mul_comm]
  · simp [hj]

theorem del1_pt (N a : ℝ) (hN : 0 < N) (i : Fin (n1 N)) :
    del1 N (pt N a) i = if i.val = 0 then a * (N ^ (-1 : ℝ) * N ^ (-(1 / 2 : ℝ))) else 0 := by
  unfold del1
  have hs : ∑ j : Fin (n2 N), del2 N (pt N a) j * lay2.W0 N j i (pt N a)
      = if i.val = 0 then a * (N ^ (-1 : ℝ) * N ^ (-(1 / 2 : ℝ))) else 0 := by
    rw [sum_fin_zero_index (show 0 < n2 N from Nat.succ_pos _)]
    · by_cases hi : i.val = 0
      · simp [del2_pt N a hN, lay2, Z2, pt, hi, mul_comm, mul_left_comm] <;> ring
      · simp [del2_pt N a hN, lay2, Z2, pt, hi]
    · intro j hj; simp [del2_pt N a hN, hj]
  rw [hs]
  by_cases hi : i.val = 0
  · have : 0 < net.y1 N (pt N a) i := by rw [y1_pt]; simp [hi]
    simp [hi, drelu, this]
  · simp [hi]

theorem grad1_pt (N a : ℝ) (hN : 0 < N) (i : Fin (n1 N)) (k : Fin (d0 N)) (hi : i.val = 0) :
    grad1 N (pt N a) i k = a * (N ^ (-1 : ℝ) * N ^ (-(1 / 2 : ℝ))) := by
  simp [grad1, del1_pt N a hN, hi, net]

theorem grad2_pt (N a : ℝ) (hN : 0 < N) (j : Fin (n2 N)) (k : Fin (n1 N)) (hj : j.val = 0) (hk : k.val = 0) :
    grad2 N (pt N a) j k = a * N ^ (-1 : ℝ) := by
  simp [grad2, del2_pt N a hN, h1_pt, hj, hk]

theorem grad3_pt (N a : ℝ) (hN : 0 < N) (i : Fin (n3 N)) (k : Fin (n2 N)) (hk : k.val = 0) :
    grad3 N (pt N a) i k = N ^ (-(1 / 2 : ℝ)) := by
  simp [grad3, h2_pt N a hN, hk]

/-- The steps of the network `M` at width N are nonzero and depend on the readout's init: there are two draws on the
    operator-norm event that agree on the init of W_in and W_h1 (Z1, Z2) and differ in the readout's (Z3), at which the
    (0, 0) entries of the steps of W_in and W_h1 are nonzero in the first and zero in the second, and the (0, 0) entry
    of the step of W_out is nonzero in the first. -/
def StepsNonzero (M : Mlp2Net Om d0 n1 n2 n3) (N : ℝ) : Prop :=
  ∃ ω ω' : Om N, ω ∈ Mlp2Event Z1 Z2 Z3 N ∧ ω' ∈ Mlp2Event Z1 Z2 Z3 N ∧
    (∀ i j, Z1 N i j ω = Z1 N i j ω') ∧ (∀ i j, Z2 N i j ω = Z2 N i j ω') ∧
    (∀ (i : Fin (n1 N)) (j : Fin (d0 N)), i.val = 0 → j.val = 0 →
      M.L1.ΔW N ω i j ≠ 0 ∧ M.L1.ΔW N ω' i j = 0) ∧
    (∀ (i : Fin (n2 N)) (j : Fin (n1 N)), i.val = 0 → j.val = 0 →
      M.L2.ΔW N ω i j ≠ 0 ∧ M.L2.ΔW N ω' i j = 0) ∧
    (∀ (i : Fin (n3 N)) (j : Fin (n2 N)), i.val = 0 → j.val = 0 → M.L3.ΔW N ω i j ≠ 0)

/-! ### the Adam steps at the two draws -/

section Steps

variable {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1) (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ)

include hb1 hb hb2 ht

theorem dW1_eq (N : ℝ) (ω : Om N) (i : Fin (n1 N)) (j : Fin (d0 N)) :
    (histAdamE b1 b2 ε t c).L1.ΔW N ω i j = -c * (grad1 N ω i j / (|grad1 N ω i j| + ε)) := by
  show -(c) * Actions.adamDir b1 b2 ε (fun _ => grad1 N ω i j) t = _
  rw [adamDir_const hb1 hb hb2 ht]

theorem dW2_eq (N : ℝ) (ω : Om N) (i : Fin (n2 N)) (j : Fin (n1 N)) :
    (histAdamE b1 b2 ε t c).L2.ΔW N ω i j = -(c * N ^ (-1 : ℝ)) * (grad2 N ω i j / (|grad2 N ω i j| + ε)) := by
  show -(c * N ^ (-1 : ℝ)) * Actions.adamDir b1 b2 ε (fun _ => grad2 N ω i j) t = _
  rw [adamDir_const hb1 hb hb2 ht]

theorem dW3_eq (N : ℝ) (ω : Om N) (i : Fin (n3 N)) (j : Fin (n2 N)) :
    (histAdamE b1 b2 ε t c).L3.ΔW N ω i j = -(c * N ^ (-1 : ℝ)) * (grad3 N ω i j / (|grad3 N ω i j| + ε)) := by
  show -(c * N ^ (-1 : ℝ)) * Actions.adamDir b1 b2 ε (fun _ => grad3 N ω i j) t = _
  rw [adamDir_const hb1 hb hb2 ht]

omit hb1 hb hb2 ht

theorem ne_zero_step {s γ : ℝ} (hs : s ≠ 0) (hγ : 0 < γ) (hε : 0 ≤ ε) : -s * (γ / (|γ| + ε)) ≠ 0 := by
  rw [abs_of_pos hγ]
  exact mul_ne_zero (neg_ne_zero.2 hs) (div_pos hγ (by linarith)).ne'

include hb1 hb hb2 hε ht

/-- **The history is nonzero and the earlier layers' steps depend on the readout's init**: at every width N ≥ 1 there
    are two draws on the operator-norm event that agree on W_in's and W_h1's init (Z1, Z2) and differ in the readout's
    (Z3 zeroed in the second), where for c ≠ 0 the (0,0) steps of W_in and W_h1 are nonzero at the first and zero at
    the second, and the (0, 0) step of W_out is nonzero at the first. -/
theorem histAdamE_nonzero (hc : c ≠ 0) (N : ℝ) (hN : 1 ≤ N) : StepsNonzero (histAdamE b1 b2 ε t c) N := by
  have hN0 : 0 < N := by linarith
  have hp1 : 0 < N ^ (-1 : ℝ) := Real.rpow_pos_of_pos hN0 _
  have hp2 : 0 < N ^ (-(1 / 2 : ℝ)) := Real.rpow_pos_of_pos hN0 _
  unfold StepsNonzero
  refine ⟨pt N 1, pt N 0, pt_mem_event N 1 (by norm_num), pt_mem_event N 0 (by norm_num), fun _ _ => rfl,
    fun _ _ => rfl, ?_, ?_, ?_⟩
  · intro i j hi hj
    refine ⟨?_, ?_⟩
    · rw [dW1_eq hb1 hb hb2 ht, grad1_pt N 1 hN0 i j hi]
      exact ne_zero_step hc (by simp; positivity) hε
    · rw [dW1_eq hb1 hb hb2 ht, grad1_pt N 0 hN0 i j hi]; simp
  · intro i j hi hj
    refine ⟨?_, ?_⟩
    · rw [dW2_eq hb1 hb hb2 ht, grad2_pt N 1 hN0 i j hi hj]
      exact ne_zero_step (mul_ne_zero hc hp1.ne') (by simpa using hp1) hε
    · rw [dW2_eq hb1 hb hb2 ht, grad2_pt N 0 hN0 i j hi hj]; simp
  · intro i j hi hj
    rw [dW3_eq hb1 hb hb2 ht, grad3_pt N 1 hN0 i j hj]
    exact ne_zero_step (mul_ne_zero hc hp1.ne') hp2 hε

end Steps

end TensorEngine.Rules.Trained.Witness
