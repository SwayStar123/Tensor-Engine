/- The stream's change through the blocks' INIT maps at alpha = 1: the part the engine reads in the prop channel,
   independent over depth (`rules.depth_coherence`), of scale depth^-1/2. The trained stack's decomposition (`PNNet.q`)
   reads the stream's whole change through the grown maps, so its stream tensors' prop entry is zero; this file bounds
   the init-map part itself, s^P_j = k Σ_(l<j) db_l,P (the blocks' prop changes, `PNNet.db_two`: db_l,P = dbW_l; the
   embedding's change has none), under the sign symmetry of the blocks' second init matrices (`BSym`): `E_ms_Sw` makes
   the blocks' parts orthogonal, each is at most gB Gc times the stream change it reads (bounded by the stream control
   S of `stream_one`), so E[1_E ms s^P_j] ≤ k² L gB Gc S with k² L = depth^-1 at alpha = 1. Without the symmetry the parts may add coherently (k² L² = O(1): the depth^-1/2 reading
   is the engine's independence assumption, not implied by `PNBase`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.ThmHalfSym

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

/-- Block l's prop change (channel 2: through the init matrix of its second layer) is `dbW`. -/
theorem PNNet.db_two (M : PNNet Ω d0 n m d3) (N : ℝ) (ω : Ω N) (l : ℕ) : M.db N ω l 2 = M.dbW N ω l := by
  funext i
  simp only [PNNet.db, PNNet.bdb, PNNet.chgAt, linChg, PNNet.dbW, PNNet.dh, propSum, add_zero, Ops.linear_apply,
    mul_add, Finset.sum_add_distrib, add_mul]

/-- The stream's change before block j through the blocks' init maps: k Σ_(l<j) db_l,P (the blocks' prop changes). -/
noncomputable def PNNet.ssP (M : PNNet Ω d0 n m d3) (N : ℝ) (ω : Ω N) (j : ℕ) : Fin (n N) → ℝ :=
  fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 2 i

/-- **alpha = 1: the stream's change through the init maps is depth^-1/2** under the blocks' sign symmetry: for every
    network of the shape whose hypotheses `PNBase` hold with the engine's alpha = 1 scales and whose blocks have the
    sign symmetry (`PNHalfS`), the truncated expected mean square of s^P at every block index j ≤ L is at most a
    constant times N^(2 val depth^-1/2), the engine's exponent of the stream's prop channel (`PreNorm.vals`). -/
theorem prenorm_stream_init_part_one (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    {E : ∀ N, Set (Ω N)} (H : PNBase M Lb E A r (PreNorm.width (-1)) (PreNorm.depth (-1))) (Hs : PNHalfS M Lb E) :
    ∃ B : ℝ → ℝ, Upper A r B (PreNorm.depth (-1/2)) ∧
      ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N, EQT E (fun N ω => M.ssP N ω j) N ≤ B N := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  have hu : 2 * val A r (PreNorm.width (-1)) + 2 * val A r (PreNorm.width 1) = 0 := by
    rw [val_width (-1)]; push_cast; ring
  rw [hu] at G
  have hk2 : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ) ^ 2) 0 := by
    have a := ub_of_upper H.kres
    have b := (ub_size H.hL).pow_two (size_nonneg Lb)
    rw [val_depth] at a
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => by positivity)).mono (by push_cast; linarith)
  obtain ⟨S, -, hS, -, hSc, -⟩ := stream_one hr H G le_rfl hk2
  have heps := H.heps
  have hS0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ S N := fun N hN => S_nonneg H hSc hN
  set Gc := fun N => 2 * (3 * (gA N + tA N) * (4 / M.eps))
  have nGc : ∀ N, 0 ≤ Gc N := fun N => by
    simp only [Gc]; obtain ⟨_, _, _⟩ := G.nA N; positivity
  -- per block on E: the init part acts on the propagated relu change, itself at most Gc times the stream's change
  have hW : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N, ms (n N) (M.dbW N ω l) ≤ gB N * Gc N * ms (n N) (M.ss N ω l) := by
    intro N ω hω l hl
    obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, ⟨h2, h3⟩, -⟩ := M.blk_at heps (G.gb N ω hω l hl)
    have hs := ms_add2 (m N) (M.dh N ω l 2) (M.dh N ω l 3)
    have hdh : ms (m N) (propSum (M.dh N ω l)) ≤ Gc N * ms (n N) (M.ss N ω l) := by
      show ms (m N) (fun i => M.dh N ω l 2 i + M.dh N ω l 3 i) ≤ _
      simp only [Gc]
      linarith
    calc ms (n N) (M.dbW N ω l) ≤ gB N * ms (m N) (propSum (M.dh N ω l)) := (G.gb N ω hω l hl).2.g0 _
      _ ≤ gB N * (Gc N * ms (n N) (M.ss N ω l)) := mul_le_mul_of_nonneg_left hdh (G.nB N).1
      _ = _ := by ring
  -- the bound: k² L gB Gc S, of the scale depth^-1
  have hkL : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) (2 * val A r (PreNorm.depth (-1/2))) := by
    have a := ub_of_upper H.kres
    have b := ub_size H.hL
    have hd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
      rw [val_depth]; push_cast; ring
    have hd1 : val A r (PreNorm.depth (-1)) = -1 * val A r (PreNorm.depth 1) := by
      rw [val_depth]; push_cast; ring
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => Nat.cast_nonneg _)).mono (by rw [hd, hd1]; linarith)
  have hcB : UB (fun N => gB N * Gc N) 0 := by
    have a := ub_prod (w := 0) G.uB.1 (UB.add G.uA.1 G.uA.2.2) (fun N => (G.nB N).1)
      (fun N _ => add_nonneg (G.nA N).1 (G.nA N).2.2) (by norm_num)
    refine (UB.const_mul (2 * 3 * (4 / M.eps)) (by positivity) a).of_le fun N _ => le_of_eq ?_
    simp only [Gc]; ring
  refine ⟨fun N => M.kres N ^ 2 * (Lb N : ℝ) * (gB N * Gc N * S N), ?_, fun N hN j hj => ?_⟩
  · refine upper_of_bound (ub_prod hkL (ub_prod (w := 0) hcB hS (fun N => mul_nonneg (G.nB N).1 (nGc N)) hS0
      (by norm_num)) (fun N => by positivity) (fun N hN => mul_nonneg (mul_nonneg (G.nB N).1 (nGc N)) (hS0 N hN))
      (by norm_num)) fun N _ => le_rfl
  -- E_ms_Sw needs a pointwise bound of the blocks' parts on E: the pointwise stream bound
  obtain ⟨Cx0, hCx0⟩ := H.hX
  set Cx := max Cx0 0
  have hCx : ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx := fun N ω => (hCx0 N ω).trans (le_max_left _ _)
  set L := Lb N
  set U0 := blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set U1 := blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set GG := blkG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  have nU0 : 0 ≤ U0 := by simp only [U0]; unfold blkU0; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nU1 : 0 ≤ U1 := by simp only [U1]; unfold blkU1; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nG : 0 ≤ GG := by simp only [GG]; unfold blkG; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  set Bpt := (4 * (9 * (sE N * Cx)) + 4 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1)))) * (1 + 4 * M.kres N ^ 2 * L * GG) ^ L
  have hbase : (1 : ℝ) ≤ 1 + 4 * M.kres N ^ 2 * L * GG := by
    have : 0 ≤ 4 * M.kres N ^ 2 * (L : ℝ) * GG := by positivity
    linarith
  have nBpt : 0 ≤ Bpt := mul_nonneg (by have := (G.nE N).2.1; have := le_max_right Cx0 0; positivity)
    (pow_nonneg (by linarith) _)
  have p1 : ∀ ω ∈ E N, ∀ l ≤ L, ms (n N) (M.ss N ω l) ≤ Bpt := by
    intro ω hω l hl
    have h := M.ss_bound heps (fun l hl => G.gb N ω hω l hl) nU0 nU1 nG hl
    have h0 := M.ss0_bound (G.ge N ω hω) (hCx N ω)
    have hpow := pow_le_pow_right₀ hbase hl
    have hA : 4 * ms (n N) (M.ss N ω 0) + 4 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1)))
        ≤ 4 * (9 * (sE N * Cx)) + 4 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1))) := by linarith
    have hA0 : 0 ≤ 4 * (9 * (sE N * Cx)) + 4 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (U0 + U1))) := by
      have := (G.nE N).2.1; have := le_max_right Cx0 0; positivity
    calc _ ≤ _ := h
      _ ≤ Bpt := mul_le_mul hA hpow (pow_nonneg (by linarith) _) hA0
  have nc : 0 ≤ gB N * Gc N := mul_nonneg (G.nB N).1 (nGc N)
  obtain ⟨-, hsw⟩ := E_ms_Sw Hs.meas Hs.hEm heps N (fun l hl => Hs.sym N l hl) (Bw := gB N * Gc N * Bpt)
    (mul_nonneg nc nBpt) (fun ω hω l hl => (hW N ω hω l hl).trans (mul_le_mul_of_nonneg_left (p1 ω hω l hl.le) nc))
    j hj
  -- E[1_E ms s^P_j] = k² Σ_(l<j) E[1_E ms dbW_l] ≤ k² j gB Gc S
  have e : (E N).indicator (fun ω => ms (n N) (M.ssP N ω j))
      = fun ω => M.kres N ^ 2 * (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω := by
    funext ω
    by_cases hω : ω ∈ E N
    · have e2 : M.ssP N ω j = fun i => M.kres N * ∑ l ∈ range j, M.dbW N ω l i := by
        funext i
        show M.kres N * ∑ l ∈ range j, M.db N ω l 2 i = _
        simp only [M.db_two]
      simp only [Set.indicator_of_mem hω]
      rw [e2, ms_smul]
    · simp only [Set.indicator_of_notMem hω, mul_zero]
  have hblk : ∀ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.dbW N ω l)) ω ≤ gB N * Gc N * S N :=
    fun l hl => hSc N hN l (by have := Finset.mem_range.1 hl; omega) (n N) (fun ω => M.dbW N ω l) _ nc
      fun ω hω => hW N ω hω l (by have := Finset.mem_range.1 hl; omega)
  have hsum : ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.dbW N ω l)) ω ≤ L * (gB N * Gc N * S N) :=
    calc _ ≤ ∑ _l ∈ range j, gB N * Gc N * S N := Finset.sum_le_sum hblk
      _ = j * (gB N * Gc N * S N) := by simp
      _ ≤ _ := mul_le_mul_of_nonneg_right (by exact_mod_cast hj) (mul_nonneg nc (hS0 N hN))
  show ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ssP N ω j)) ω ≤ _
  rw [e, integral_const_mul, hsw]
  calc M.kres N ^ 2 * _ ≤ M.kres N ^ 2 * (L * (gB N * Gc N * S N)) := mul_le_mul_of_nonneg_left hsum (sq_nonneg _)
    _ = _ := by ring

end TensorEngine.Rules.TrainedDeep
