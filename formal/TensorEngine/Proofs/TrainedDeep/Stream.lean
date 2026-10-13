/- The stream of the trained pre-norm stack at one draw on the operator-norm event: given every block's gains (the same
   constants for all L blocks), the base-point stream stays bounded with the coherent depth sum (Cauchy–Schwarz) and the
   stream's change obeys the discrete Gronwall inequality a_j ≤ A0 + 4 k² L G Σ_{l<j} a_l (coherent depth sums of every
   channel, no orthogonality), so a_j ≤ A0 (1 + 4 k² L G)^j: bounded uniformly in L when k² L² is (alpha = 1). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Bounds

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

namespace PNNet

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3)

/-- Block l's gains at the draw ω of width N. -/
def BlockGains (N : ℝ) (ω : Ω N) (l : ℕ) (gA sA tA gB sB tB : ℝ) : Prop :=
  Gains ((M.Wa l).kf N) ((M.Wa l).W0' N ω) ((M.Wa l).G N ω) ((M.Wa l).ΔW N ω) gA sA tA ∧
  Gains ((M.Wb l).kf N) ((M.Wb l).W0' N ω) ((M.Wb l).G N ω) ((M.Wb l).ΔW N ω) gB sB tB

/-- `block_bounds` at block l of the net, reading the stream x_l with its change s_l. -/
theorem blk_at (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {l : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : M.BlockGains N ω l gA sA tA gB sB tB) :
    ms (n N) (M.u N ω l) ≤ 1 ∧ ms (m N) (M.a N ω l) ≤ gA ∧ ms (m N) (M.h N ω l) ≤ gA ∧
    ms (n N) (M.b N ω l) ≤ gB * gA ∧
    ms (n N) (M.du N ω l 0) = 0 ∧ ms (n N) (M.du N ω l 1) = 0 ∧
    ms (n N) (M.du N ω l 2) ≤ 4 / M.eps * ms (n N) (M.ss N ω l) ∧
    ms (m N) (M.da N ω l 0) ≤ 3 * sA ∧ ms (m N) (M.da N ω l 1) = 0 ∧
    ms (m N) (M.da N ω l 2) ≤ 3 * (gA + tA) * (4 / M.eps) * ms (n N) (M.ss N ω l) ∧
    ms (m N) (M.dh N ω l 0) ≤ 3 * sA ∧ ms (m N) (M.dh N ω l 1) = 0 ∧
    ms (m N) (M.dh N ω l 2) ≤ 3 * (gA + tA) * (4 / M.eps) * ms (n N) (M.ss N ω l) ∧
    ms (n N) (M.db N ω l 0) ≤ blkU0 gA sA tA gB sB tB ∧ ms (n N) (M.db N ω l 1) ≤ blkU1 gA sA tA gB sB tB ∧
    ms (n N) (M.db N ω l 2) ≤ blkG M.eps gA sA tA gB sB tB * ms (n N) (M.ss N ω l) :=
  block_bounds M.eps heps _ _ _ _ _ _ _ _ gA sA tA gB sB tB hg.1 hg.2 (M.xs N ω l) (M.ss N ω l)

/-- **The base-point stream, coherent depth sum**: ms x_j ≤ 2 ms x_0 + 2 k² L² gB gA for j ≤ L. -/
theorem xs_bound (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {L : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) (hgA : 0 ≤ gA) (hgB : 0 ≤ gB) {j : ℕ} (hj : j ≤ L) :
    ms (n N) (M.xs N ω j) ≤ 2 * ms (n N) (M.xs N ω 0) + 2 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (gB * gA))) := by
  rw [M.xs_eq N ω j]
  have h1 := ms_add2 (n N) (M.xs N ω 0) (fun i => M.kres N * ∑ l ∈ range j, M.b N ω l i)
  rw [ms_smul] at h1
  have h2 := ms_sum_range_le (n N) j (M.b N ω)
  have h3 : ∑ l ∈ range j, ms (n N) (M.b N ω l) ≤ j * (gB * gA) := by
    calc ∑ l ∈ range j, ms (n N) (M.b N ω l) ≤ ∑ _l ∈ range j, gB * gA :=
          Finset.sum_le_sum fun l hl => (M.blk_at heps (hg l (by have := Finset.mem_range.1 hl; omega))).2.2.2.1
      _ = j * (gB * gA) := by simp
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  have hp : 0 ≤ gB * gA := mul_nonneg hgB hgA
  have h4 : (j : ℝ) * (j * (gB * gA)) ≤ (L : ℝ) ^ 2 * (gB * gA) := by
    have : (j : ℝ) * j ≤ L ^ 2 := by nlinarith
    nlinarith
  have hs0 := ms_nonneg (n N) (fun i => ∑ l ∈ range j, M.b N ω l i)
  have hk := sq_nonneg (M.kres N)
  have h5 : ms (n N) (fun i => ∑ l ∈ range j, M.b N ω l i) ≤ (L : ℝ) ^ 2 * (gB * gA) :=
    h2.trans ((mul_le_mul_of_nonneg_left h3 hj0).trans h4)
  nlinarith [mul_le_mul_of_nonneg_left h5 hk]

/-- One step of the change recursion: ms s_j ≤ 4 ms s_0 + 4 k² (ms Σ db_S + ms Σ db_L + ms Σ db_P). -/
theorem ss_split (N : ℝ) (ω : Ω N) (j : ℕ) :
    ms (n N) (M.ss N ω j) ≤ 4 * ms (n N) (M.ss N ω 0)
      + 4 * (M.kres N ^ 2 * ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 0 i))
      + 4 * (M.kres N ^ 2 * ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 1 i))
      + 4 * (M.kres N ^ 2 * ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) := by
  rw [M.ss_eq N ω j]
  have h := ms_add4 (n N) (M.ss N ω 0) (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 0 i)
    (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 1 i) (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 2 i)
  rw [ms_smul, ms_smul, ms_smul] at h
  have e : (fun i => M.ss N ω 0 i + (M.kres N * ∑ l ∈ range j, M.db N ω l 0 i
      + M.kres N * ∑ l ∈ range j, M.db N ω l 1 i + M.kres N * ∑ l ∈ range j, M.db N ω l 2 i))
      = fun i => M.ss N ω 0 i + M.kres N * ∑ l ∈ range j, M.db N ω l 0 i
      + M.kres N * ∑ l ∈ range j, M.db N ω l 1 i + M.kres N * ∑ l ∈ range j, M.db N ω l 2 i := by
    funext i; ring
  rw [e]; exact h

theorem db_bounds (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {l : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : M.BlockGains N ω l gA sA tA gB sB tB) :
    ms (n N) (M.db N ω l 0) ≤ blkU0 gA sA tA gB sB tB ∧ ms (n N) (M.db N ω l 1) ≤ blkU1 gA sA tA gB sB tB ∧
    ms (n N) (M.db N ω l 2) ≤ blkG M.eps gA sA tA gB sB tB * ms (n N) (M.ss N ω l) := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, h0, h1, h2⟩ := M.blk_at heps hg
  exact ⟨h0, h1, h2⟩

/-- **The stream's change, pointwise, coherent depth sums**: for j ≤ L,
    ms s_j ≤ (4 ms s_0 + 4 k² L² (U0 + U1)) (1 + 4 k² L G)^j. -/
theorem ss_bound (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {L : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) (hU0 : 0 ≤ blkU0 gA sA tA gB sB tB)
    (hU1 : 0 ≤ blkU1 gA sA tA gB sB tB) (hG : 0 ≤ blkG M.eps gA sA tA gB sB tB)
    {j : ℕ} (hj : j ≤ L) :
    ms (n N) (M.ss N ω j) ≤ (4 * ms (n N) (M.ss N ω 0)
      + 4 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (blkU0 gA sA tA gB sB tB + blkU1 gA sA tA gB sB tB))))
      * (1 + 4 * M.kres N ^ 2 * L * blkG M.eps gA sA tA gB sB tB) ^ j := by
  set U0 := blkU0 gA sA tA gB sB tB
  set U1 := blkU1 gA sA tA gB sB tB
  set G := blkG M.eps gA sA tA gB sB tB
  have hk := sq_nonneg (M.kres N)
  have hL0 : (0 : ℝ) ≤ L := Nat.cast_nonneg _
  refine gronwall_sum (a := fun j => ms (n N) (M.ss N ω j)) (by positivity) L (fun j hj => ?_) j hj
  have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
  have hjj : (j : ℝ) * j ≤ L ^ 2 := by nlinarith
  have hb : ∀ l ∈ range j, l < L := fun l hl => by have := Finset.mem_range.1 hl; omega
  have hS : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 0 i) ≤ (L : ℝ) ^ 2 * U0 := by
    have h1 := ms_sum_range_le (n N) j (fun l => M.db N ω l 0)
    have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 0) ≤ j * U0 := by
      calc _ ≤ ∑ _l ∈ range j, U0 := Finset.sum_le_sum fun l hl => (M.db_bounds heps (hg l (hb l hl))).1
        _ = _ := by simp
    calc _ ≤ (j : ℝ) * (j * U0) := h1.trans (mul_le_mul_of_nonneg_left h2 hj0)
      _ ≤ (L : ℝ) ^ 2 * U0 := by nlinarith
  have hLc : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 1 i) ≤ (L : ℝ) ^ 2 * U1 := by
    have h1 := ms_sum_range_le (n N) j (fun l => M.db N ω l 1)
    have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 1) ≤ j * U1 := by
      calc _ ≤ ∑ _l ∈ range j, U1 := Finset.sum_le_sum fun l hl => (M.db_bounds heps (hg l (hb l hl))).2.1
        _ = _ := by simp
    calc _ ≤ (j : ℝ) * (j * U1) := h1.trans (mul_le_mul_of_nonneg_left h2 hj0)
      _ ≤ (L : ℝ) ^ 2 * U1 := by nlinarith
  have hP : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)
      ≤ L * G * ∑ l ∈ range j, ms (n N) (M.ss N ω l) := by
    have h1 := ms_sum_range_le (n N) j (fun l => M.db N ω l 2)
    have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 2) ≤ G * ∑ l ∈ range j, ms (n N) (M.ss N ω l) := by
      rw [Finset.mul_sum]
      exact Finset.sum_le_sum fun l hl => (M.db_bounds heps (hg l (hb l hl))).2.2
    have h3 : 0 ≤ ∑ l ∈ range j, ms (n N) (M.db N ω l 2) := Finset.sum_nonneg fun l _ => ms_nonneg _ _
    calc _ ≤ (j : ℝ) * ∑ l ∈ range j, ms (n N) (M.db N ω l 2) := h1
      _ ≤ (L : ℝ) * ∑ l ∈ range j, ms (n N) (M.db N ω l 2) := mul_le_mul_of_nonneg_right hjL h3
      _ ≤ (L : ℝ) * (G * ∑ l ∈ range j, ms (n N) (M.ss N ω l)) := mul_le_mul_of_nonneg_left h2 hL0
      _ = _ := by ring
  have hsplit := M.ss_split N ω j
  have e1 := mul_le_mul_of_nonneg_left hS hk
  have e2 := mul_le_mul_of_nonneg_left hLc hk
  have e3 := mul_le_mul_of_nonneg_left hP hk
  show ms (n N) (M.ss N ω j) ≤ _ + _ * ∑ l ∈ range j, ms (n N) (M.ss N ω l)
  nlinarith

end PNNet

end TensorEngine.Rules.TrainedDeep
