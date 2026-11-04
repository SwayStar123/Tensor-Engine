/- The residual stream alone, uniformly over depth: the stream's forward scale and accumulated change stay O(1) at EVERY
   block index l <= L (not only on average over the blocks, which is how the model's representative block reads
   them): E[1_E ms x_l] <= C and E[1_E ms s_l] <= C for all N >= 1 and l <= L(N), the same constant. A corollary of
   the streams' controls `stream_one` (alpha = 1, no orthogonality) and `stream_half` (alpha = 1/2, depth-sum
   hypothesis), in the Gaussian natural form. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Gauss
import TensorEngine.Proofs.TrainedDeep.ThmHalf

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

/-- From a stream control (`StreamCtrl`) and a bound of the base-point stream: both uniform in the block index. -/
theorem uniform_of_ctrl {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {S Xs : ℝ → ℝ} (hS : UB S 0)
    (hX : UB Xs 0) (hSc : StreamCtrl M E Lb S)
    (hXc : ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N, EQT E (fun N ω => M.xs N ω l) N ≤ Xs N) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N,
      EQT E (fun N ω => M.xs N ω l) N ≤ C ∧ EQT E (fun N ω => M.ss N ω l) N ≤ C := by
  obtain ⟨CS, hCS0, hCS⟩ := hS
  obtain ⟨CX, hCX0, hCX⟩ := hX
  refine ⟨CS + CX, add_nonneg hCS0 hCX0, fun N hN l hl => ⟨?_, ?_⟩⟩
  · have h1 := hXc N hN l hl
    have h2 := hCX N hN
    rw [Real.rpow_zero, mul_one] at h2
    linarith
  · have h1 : EQT E (fun N ω => M.ss N ω l) N ≤ S N := by
      have := hSc N hN l hl (n N) (fun ω => M.ss N ω l) 1 zero_le_one (fun ω _ => by rw [one_mul])
      rw [one_mul] at this
      exact this
    have h2 := hCS N hN
    rw [Real.rpow_zero, mul_one] at h2
    linarith

theorem prenorm_stream_uniform_one (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r (PreNorm.width (-1)) (PreNorm.depth (-1))) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N,
      EQT E (fun N ω => M.xs N ω l) N ≤ C ∧ EQT E (fun N ω => M.ss N ω l) N ≤ C := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  have hu : 2 * val A r (PreNorm.width (-1)) + 2 * val A r (PreNorm.width 1) = 0 := by
    rw [val_width (-1)]; push_cast; ring
  rw [hu] at G
  have hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ) ^ 2) 0 := by
    have a := ub_of_upper H.kres
    have b := (ub_size H.hL).pow_two (size_nonneg Lb)
    rw [val_depth] at a
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => by positivity)).mono (by push_cast; linarith)
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_one hr H G le_rfl hk
  exact uniform_of_ctrl hS hX hSc hXc

theorem prenorm_stream_uniform_half (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (Hh : PNHalf M Lb E) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N,
      EQT E (fun N ω => M.xs N ω l) N ≤ C ∧ EQT E (fun N ω => M.ss N ω l) N ≤ C := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  have hvm : val A r muHalf = -1/2 * val A r (PreNorm.depth 1) + -1 * val A r (PreNorm.width 1) := by
    unfold muHalf
    have := val_pair (A := A) (r := r) "depth" "width" (by decide) (-1/2) (-1)
    push_cast at this
    exact this
  have hvd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
    rw [val_depth]; push_cast; ring
  have hu : 2 * val A r muHalf + 2 * val A r (PreNorm.width 1) = 2 * val A r (PreNorm.depth (-1/2)) := by
    rw [hvm, hvd]; ring
  rw [hu] at G
  have hnd : 0 ≤ val A r (PreNorm.depth 1) := val_nonneg_single hr "depth"
  have huS0 : 2 * val A r (PreNorm.depth (-1/2)) ≤ 0 := by rw [hvd]; linarith
  have hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0 := by
    have a := ub_of_upper H.kres
    have b := ub_size H.hL
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => Nat.cast_nonneg _)).mono (by rw [hvd]; linarith)
  have hLU : UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0 := by
    have s1 : UB (fun N => sA N + tA N + sB N + tB N) (2 * val A r (PreNorm.depth (-1/2))) :=
      ((G.uA.2.1.add G.uA.2.2).add G.uB.2.1).add G.uB.2.2
    have := UB.mul (ub_size H.hL) s1 (fun N _ => Nat.cast_nonneg _) (fun N _ => by
      obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity)
    exact this.mono (by rw [hvd]; linarith)
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_half hr H.toCore G huS0 Hh hk hLU
  exact uniform_of_ctrl hS hX hSc hXc

/-- The residual stream alone, alpha = 1, Gaussian init: the stream's forward scale and accumulated change are O(1)
    at every block index, on the operator-norm event. -/
theorem prenorm_stream_uniform_one_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N,
      EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => M.xs N ω l) N ≤ C ∧
      EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => M.ss N ω l) N ≤ C :=
  prenorm_stream_uniform_one hr ⟨H0, pnHop_of_gauss hg⟩

/-- The residual stream alone, alpha = 1/2, Gaussian init, depth-sum hypothesis. -/
theorem prenorm_stream_uniform_half_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r muHalf (PreNorm.depth (-1/2)))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (Hh : PNHalf0 M Lb (PNEvent Lb Ze Za Zb Zo)) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N,
      EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => M.xs N ω l) N ≤ C ∧
      EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => M.ss N ω l) N ≤ C :=
  prenorm_stream_uniform_half hr ⟨H0, pnHop_of_gauss hg⟩ ⟨Hh, measurableSet_pnEvent hme hma hmb hmo⟩

/-- The largest over the block indices l ≤ L(N) of E[1_E ms X_l]: the stream's quantity uniformly over depth. -/
noncomputable def supT {n : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (Lb : ℝ → ℕ) (X : ∀ N, Ω N → ℕ → Fin (n N) → ℝ) :
    ℝ → ℝ :=
  fun N => (range (Lb N + 1)).sup' nonempty_range_add_one fun l => EQT E (fun N ω => X N ω l) N

/-- The stream tensors' quantities (`stream`, `res`: q 2, q 7) at their worst block index: forward x_l, change s_l
    in the prop_grown channel. -/
noncomputable def PNNet.qStream (M : PNNet Ω d0 n m d3) (E : ∀ N, Set (Ω N)) (Lb : ℝ → ℕ) : ChangeQ :=
  (supT E Lb M.xs, fun _ => 0, fun _ => 0, fun _ => 0, supT E Lb M.ss)

/-- Every block index's quantity is at most the maximum. -/
theorem le_supT {n : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {Lb : ℝ → ℕ} (X : ∀ N, Ω N → ℕ → Fin (n N) → ℝ) (N : ℝ)
    {l : ℕ} (hl : l ≤ Lb N) : EQT E (fun N ω => X N ω l) N ≤ supT E Lb X N :=
  Finset.le_sup' (fun l => EQT E (fun N ω => X N ω l) N) (mem_range.mpr (Nat.lt_succ_of_le hl))

theorem avgT_le_supT {n : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {Lb : ℝ → ℕ} (X : ∀ N, Ω N → ℕ → Fin (n N) → ℝ) (N : ℝ) :
    avgT E Lb X N ≤ supT E Lb X N := by
  have h0 : 0 ≤ supT E Lb X N := le_trans
    (integral_nonneg fun ω => Set.indicator_nonneg (fun ω _ => ms_nonneg _ _) ω) (le_supT X N (Nat.zero_le _))
  unfold avgT
  rcases Nat.eq_zero_or_pos (Lb N) with h | h
  · simp [h, h0]
  · rw [div_le_iff₀ (by exact_mod_cast h)]
    calc _ ≤ ∑ l ∈ range (Lb N), supT E Lb X N := sum_le_sum fun l hl => le_supT X N (mem_range.mp hl).le
      _ = _ := by rw [sum_const, card_range, nsmul_eq_mul, mul_comm]

/-- `qStream` dominates both stream tensors' quantities (forward and prop_grown change; shared, local and prop are
    0). -/
theorem q_le_qStream (M : PNNet Ω d0 n m d3) (E : ∀ N, Set (Ω N)) (Lb : ℝ → ℕ) (N : ℝ) : ∀ i ∈ [2, 7],
    (M.q E Lb i).1 N ≤ (M.qStream E Lb).1 N ∧ (M.q E Lb i).2.2.2.2 N ≤ (M.qStream E Lb).2.2.2.2 N := by
  intro i hi
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hi
  rcases hi with rfl | rfl
  · exact ⟨avgT_le_supT _ N, avgT_le_supT _ N⟩
  · exact ⟨le_supT M.xs N le_rfl, le_supT M.ss N le_rfl⟩

/-- A bound on the stream uniform in the block index is `qStream` at the stream's evaluated scale (any prop entry
    `p` bounds its zero prop quantity). -/
theorem changeR_qStream {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} (p : Option Exp)
    (h : ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N,
      EQT E (fun N ω => M.xs N ω l) N ≤ C ∧ EQT E (fun N ω => M.ss N ω l) N ≤ C) :
    ChangeR A r (M.qStream E Lb) (one, none, none, p, some one) := by
  obtain ⟨C, -, hC⟩ := h
  have hb : ∀ X : ∀ N, Ω N → ℕ → Fin (n N) → ℝ, (∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N, EQT E (fun N ω => X N ω l) N ≤ C) →
      Upper A r (supT E Lb X) one := fun X hX =>
    ⟨C, fun N hN => by
      simp only [val_one, mul_zero, Real.rpow_zero, mul_one]
      exact Finset.sup'_le _ _ fun l hl => hX N hN l (Nat.lt_succ_iff.mp (mem_range.mp hl))⟩
  have hp : OptScale A r (fun _ => 0) p := by
    cases p with
    | none => exact fun _ _ => rfl
    | some e => exact ⟨0, fun N _ => by simp⟩
  exact ⟨hb _ fun N hN l hl => (hC N hN l hl).1, fun _ _ => rfl, fun _ _ => rfl, hp,
    hb _ fun N hN l hl => (hC N hN l hl).2⟩

end TensorEngine.Rules.TrainedDeep
