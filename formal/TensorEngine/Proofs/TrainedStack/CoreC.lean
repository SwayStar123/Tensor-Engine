/- The stack theorems of `TrainedDeep` (the core bounds `core_bounds`, the alpha = 1 coherent Gronwall control `stream_one`, the
   alpha = 1/2 control from the sign symmetry `stream_half_sym`) restated for `PNCore` (the base hypotheses without the Adam
   field), so that they apply to ANY optimizer that supplies the layers' gains (`Gs`): here Muon (`gs_of_muon`). The proofs
   are those of `TrainedDeep/Core.lean`, `ThmOne.lean` and `ThmHalfSym.lean` verbatim except for the type of `H`
   (they read the optimizer only through `Gs`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.ThmHalfSym
import TensorEngine.Proofs.TrainedStack.Muon

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

section CoreC

variable {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {kexp own : Exp} {uS : ℝ}
  {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} {S Xs : ℝ → ℝ}

theorem S_nonneg_c (H : PNCore M Lb E A r kexp) (hSc : StreamCtrl M E Lb S) {N : ℝ} (hN : 1 ≤ N) : 0 ≤ S N := by
  have h := hSc N hN 0 (Nat.zero_le _) (n N) (fun ω => M.ss N ω 0) 1 zero_le_one (fun ω _ => by rw [one_mul])
  rw [one_mul] at h
  exact le_trans (integral_nonneg fun ω => Set.indicator_nonneg (fun ω _ => ms_nonneg _ _) ω) h


theorem core_bounds_c (hr : ∀ a, 0 ≤ r a) (H : PNCore M Lb E A r kexp)
    (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) (huS : uS = 2 * val A r own) (huS0 : uS ≤ 0)
    (hS : UB S 0) (hX : UB Xs 0) (hSc : StreamCtrl M E Lb S)
    (hXc : ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N, EQT E (fun N ω => M.xs N ω l) N ≤ Xs N) :
    ∀ sp i (hi : i < (valsOf own sp).length), ChangeR A r (M.q E Lb i) (valsOf own sp)[i] := by
  obtain ⟨Cx0, hCx0⟩ := H.hX
  set Cx := max Cx0 0
  have hCx : ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx := fun N ω => (hCx0 N ω).trans (le_max_left _ _)
  have hCxn : 0 ≤ Cx := le_max_right _ _
  have heps := H.heps
  have v0 : val A r one = 0 := val_one A r
  have Lpos : ∀ N, 0 < Lb N := fun N => (H.pos N).2.2.2.2
  have hS0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ S N := fun N hN => S_nonneg_c H hSc hN
  have c4 : (0 : ℝ) ≤ 4 / M.eps := by positivity
  -- block bounds at every block on E
  have blk := fun N ω (hω : ω ∈ E N) l (hl : l < Lb N) => M.blk_at heps (G.gb N ω hω l hl)
  -- the stream controls: bounds c(N) S(N) with c of exponent 0
  have ctrl : ∀ (k : ℝ → ℕ) (Y : ∀ N, Ω N → ℕ → Fin (k N) → ℝ) (c : ℝ → ℝ), UB c 0 → (∀ N, 0 ≤ c N) →
      (∀ N : ℝ, 1 ≤ N → ∀ l < Lb N, ∀ ω ∈ E N, ms (k N) (Y N ω l) ≤ c N * ms (n N) (M.ss N ω l)) →
      Upper A r (avgT E Lb Y) one := by
    intro k Y c hc hc0 h
    refine upper_of_bound (B := fun N => c N * S N) ?_ fun N hN => avgT_le_of E Lb Y N _ (Lpos N) fun l hl =>
      hSc N hN l hl.le (k N) (fun ω => Y N ω l) (c N) (hc0 N) (h N hN l hl)
    rw [v0]; exact ub_prod hc hS hc0 hS0 (by norm_num)
  -- and with an exponent of `own` (the grown parts' gains)
  have ctrlOwn : ∀ (k : ℝ → ℕ) (Y : ∀ N, Ω N → ℕ → Fin (k N) → ℝ) (c : ℝ → ℝ), UB c uS → (∀ N, 0 ≤ c N) →
      (∀ N : ℝ, 1 ≤ N → ∀ l < Lb N, ∀ ω ∈ E N, ms (k N) (Y N ω l) ≤ c N * ms (n N) (M.ss N ω l)) →
      Upper A r (avgT E Lb Y) own := by
    intro k Y c hc hc0 h
    refine upper_of_bound (B := fun N => c N * S N) ?_ fun N hN => avgT_le_of E Lb Y N _ (Lpos N) fun l hl =>
      hSc N hN l hl.le (k N) (fun ω => Y N ω l) (c N) (hc0 N) (h N hN l hl)
    rw [← huS]; exact ub_prod hc hS hc0 hS0 (by norm_num)
  -- a quantity that vanishes on E meets any exponent
  have zeroAvg : ∀ (k : ℝ → ℕ) (Y : ∀ N, Ω N → ℕ → Fin (k N) → ℝ) (e : Exp),
      (∀ N (ω : Ω N) l, Y N ω l = fun _ => 0) → Upper A r (avgT E Lb Y) e := fun k Y e h =>
    ⟨0, fun N _ => by rw [avgT_zero E Lb Y (fun N ω l _ => h N ω l) N, zero_mul]⟩
  have ubc : ∀ c : ℝ, 0 ≤ c → UB (fun _ => c) (2 * val A r one) := fun c _ => by rw [v0]; exact UB.const c (by norm_num)
  have hown : UB sA (2 * val A r own) := huS ▸ G.uA.2.1
  have hcA : UB (fun N => 3 * gA N * (4 / M.eps)) 0 :=
    (UB.const_mul (3 * (4 / M.eps)) (by positivity) G.uA.1).of_le fun N _ => le_of_eq (by ring)
  have hcAt : UB (fun N => 3 * tA N * (4 / M.eps)) uS :=
    (UB.const_mul (3 * (4 / M.eps)) (by positivity) G.uA.2.2).of_le fun N _ => le_of_eq (by ring)
  have ncA : ∀ N, 0 ≤ 3 * gA N * (4 / M.eps) := fun N => by have := (G.nA N).1; positivity
  have ncAt : ∀ N, 0 ≤ 3 * tA N * (4 / M.eps) := fun N => by have := (G.nA N).2.2; positivity
  intro sp i hi
  have hlen : (valsOf own sp).length = 10 := rfl
  rw [hlen] at hi
  match i, hi with
  | 0, _ =>
    show ChangeR A r (M.q E Lb 0) (one, none, none, none, none)
    refine ⟨upper_of_bound (ubc Cx hCxn) fun N _ => EQT_le E M.X0 N Cx hCxn fun ω _ => hCx N ω,
      fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl⟩
  | 1, _ =>
    show ChangeR A r (M.q E Lb 1) (one, some one, none, none, none)
    refine ⟨?_, ?_, fun N _ => EQT_zero E (fun N ω => M.demb N ω 1) (fun N ω => M.demb_one N ω) N,
      fun N _ => EQT_zero E (fun N ω => M.demb N ω 2) (fun N ω => M.demb_two N ω) N,
      fun N _ => EQT_zero E (fun N ω => M.demb N ω 3) (fun N ω => M.demb_three N ω) N⟩
    · refine upper_of_bound (B := fun N => gE N * Cx) ?_ fun N _ => EQT_le E M.emb N _
        (mul_nonneg (G.nE N).1 hCxn) fun ω hω => ((G.ge N ω hω).g0 _).trans
          (mul_le_mul_of_nonneg_left (hCx N ω) (G.nE N).1)
      rw [v0]; exact ub_prod G.uE.1 (UB.const Cx le_rfl) (fun N => (G.nE N).1) (fun _ _ => hCxn) (by norm_num)
    · refine upper_of_bound (B := fun N => 3 * (sE N * Cx)) ?_ fun N _ => EQT_le E (fun N ω => M.demb N ω 0) N (3 * (sE N * Cx))
        (mul_nonneg (by norm_num) (mul_nonneg (G.nE N).2.1 hCxn)) fun ω hω => ?_
      · rw [v0]
        exact UB.const_mul 3 (by norm_num) (ub_prod G.uE.2.1 (UB.const Cx le_rfl) (fun N => (G.nE N).2.1)
          (fun _ _ => hCxn) (by norm_num))
      · have g := G.ge N ω hω
        have h := (ms_linChg_le _ _ _ _ (M.X0 N ω) (fun _ _ => 0) _ _ _ g.g0 g.gs g.gt).1
        simp only [ms_zero', mul_zero, add_zero] at h
        exact h.trans (by have := mul_le_mul_of_nonneg_left (hCx N ω) g.ns; linarith)
  | 2, _ =>
    show ChangeR A r (M.q E Lb 2) (one, none, none, some sp, some one)
    refine ⟨upper_of_bound (B := Xs) (ub_one hX) fun N hN =>
        avgT_le_of E Lb M.xs N _ (Lpos N) fun l hl => hXc N hN l hl.le,
      fun _ _ => rfl, fun _ _ => rfl, ⟨0, fun N _ => by show (0 : ℝ) ≤ 0 * _; simp⟩, ?_⟩
    exact ctrl n M.ss (fun _ => 1) (UB.const 1 le_rfl) (fun _ => zero_le_one) fun N _ l _ ω _ => by rw [one_mul]
  | 3, _ =>
    show ChangeR A r (M.q E Lb 3) (one, none, none, some sp, some one)
    refine ⟨upper_of_bound (ubc 1 zero_le_one) fun N _ => avgT_le E Lb M.u N 1 zero_le_one (Lpos N) fun l hl ω hω =>
        (blk N ω hω l hl).1,
      fun N _ => avgT_zero E Lb (fun N ω l => M.du N ω l 0) (fun N ω l _ => M.du_zero N ω l) N,
      fun N _ => avgT_zero E Lb (fun N ω l => M.du N ω l 1) (fun N ω l _ => M.du_one N ω l) N,
      zeroAvg n (fun N ω l => M.du N ω l 2) sp M.du_two, ?_⟩
    exact ctrl n (fun N ω l => M.du N ω l 3) (fun _ => 4 / M.eps) (UB.const _ le_rfl) (fun _ => c4)
      fun N _ l hl ω hω => (blk N ω hω l hl).2.2.2.2.2.2.1
  | 4, _ =>
    show ChangeR A r (M.q E Lb 4) (one, some own, none, some one, some own)
    refine ⟨upper_of_bound (B := gA) (ub_one G.uA.1) fun N _ =>
        avgT_le E Lb M.a N _ (G.nA N).1 (Lpos N) fun l hl ω hω => (blk N ω hω l hl).2.1, ?_,
      fun N _ => avgT_zero E Lb (fun N ω l => M.da N ω l 1) (fun N ω l _ => M.da_one N ω l) N, ?_, ?_⟩
    · exact upper_of_bound (B := fun N => 3 * sA N) (UB.const_mul 3 (by norm_num) hown) fun N _ =>
        avgT_le E Lb (fun N ω l => M.da N ω l 0) N (3 * sA N) (by have := (G.nA N).2.1; positivity) (Lpos N) fun l hl ω hω =>
          (blk N ω hω l hl).2.2.2.2.2.2.2.1
    · exact ctrl m (fun N ω l => M.da N ω l 2) (fun N => 3 * gA N * (4 / M.eps)) hcA ncA
        fun N _ l hl ω hω => (blk N ω hω l hl).2.2.2.2.2.2.2.2.2.1.1
    · exact ctrlOwn m (fun N ω l => M.da N ω l 3) (fun N => 3 * tA N * (4 / M.eps)) hcAt ncAt
        fun N _ l hl ω hω => (blk N ω hω l hl).2.2.2.2.2.2.2.2.2.1.2
  | 5, _ =>
    show ChangeR A r (M.q E Lb 5) (one, some own, none, some one, some own)
    refine ⟨upper_of_bound (B := gA) (ub_one G.uA.1) fun N _ =>
        avgT_le E Lb M.h N _ (G.nA N).1 (Lpos N) fun l hl ω hω => (blk N ω hω l hl).2.2.1, ?_,
      fun N _ => avgT_zero E Lb (fun N ω l => M.dh N ω l 1) (fun N ω l _ => M.dh_one N ω l) N, ?_, ?_⟩
    · exact upper_of_bound (B := fun N => 3 * sA N) (UB.const_mul 3 (by norm_num) hown) fun N _ =>
        avgT_le E Lb (fun N ω l => M.dh N ω l 0) N (3 * sA N) (by have := (G.nA N).2.1; positivity) (Lpos N) fun l hl ω hω =>
          (blk N ω hω l hl).2.2.2.2.2.2.2.2.2.2.1
    · exact ctrl m (fun N ω l => M.dh N ω l 2) (fun N => 3 * gA N * (4 / M.eps)) hcA ncA
        fun N _ l hl ω hω => (blk N ω hω l hl).2.2.2.2.2.2.2.2.2.2.2.2.1.1
    · exact ctrlOwn m (fun N ω l => M.dh N ω l 3) (fun N => 3 * tA N * (4 / M.eps)) hcAt ncAt
        fun N _ l hl ω hω => (blk N ω hω l hl).2.2.2.2.2.2.2.2.2.2.2.2.1.2
  | 6, _ =>
    show ChangeR A r (M.q E Lb 6) (one, some own, some own, some one, some own)
    have hU0 : UB (fun N => blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)) (2 * val A r own) := by
      rw [← huS]
      have a := ub_prod (w := uS) G.uB.2.1 G.uA.1 (fun N => (G.nB N).2.1) (fun N _ => (G.nA N).1) (by linarith)
      have b := ub_prod (w := uS) (UB.add G.uB.2.1 G.uB.2.2) G.uA.2.1 (fun N => add_nonneg (G.nB N).2.1 (G.nB N).2.2)
        (fun N _ => (G.nA N).2.1) (by linarith)
      refine (UB.add (UB.const_mul 3 (by norm_num) a) (UB.const_mul 9 (by norm_num) b)).of_le fun N _ => ?_
      unfold blkU0; exact le_of_eq (by ring)
    have hU1 : UB (fun N => blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)) (2 * val A r own) := by
      rw [← huS]
      have a := ub_prod (w := uS) G.uB.1 G.uA.2.1 (fun N => (G.nB N).1) (fun N _ => (G.nA N).2.1) (by linarith)
      refine (UB.const_mul 9 (by norm_num) a).of_le fun N _ => ?_
      unfold blkU1; exact le_of_eq (by ring)
    have nU0 : ∀ N, 0 ≤ blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) := fun N => by
      unfold blkU0; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
    have nU1 : ∀ N, 0 ≤ blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) := fun N => by
      unfold blkU1; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
    have hAt : UB (fun N => gA N + tA N) 0 := UB.add G.uA.1 (G.uA.2.2.mono huS0)
    have nAt : ∀ N : ℝ, 1 ≤ N → 0 ≤ gA N + tA N := fun N _ => add_nonneg (G.nA N).1 (G.nA N).2.2
    have c0 : (0 : ℝ) ≤ 3 * 3 * (4 / M.eps) := by positivity
    refine ⟨upper_of_bound (B := fun N => gB N * gA N) (by
          rw [v0]; exact ub_prod G.uB.1 G.uA.1 (fun N => (G.nB N).1) (fun N _ => (G.nA N).1) (by norm_num))
        fun N _ => avgT_le E Lb M.b N _ (mul_nonneg (G.nB N).1 (G.nA N).1) (Lpos N) fun l hl ω hω =>
          (blk N ω hω l hl).2.2.2.1,
      upper_of_bound hU0 fun N _ => avgT_le E Lb (fun N ω l => M.db N ω l 0) N _ (nU0 N) (Lpos N) fun l hl ω hω =>
          (M.db_bounds heps (G.gb N ω hω l hl)).1,
      upper_of_bound hU1 fun N _ => avgT_le E Lb (fun N ω l => M.db N ω l 1) N _ (nU1 N) (Lpos N) fun l hl ω hω =>
          (M.db_bounds heps (G.gb N ω hω l hl)).2.1, ?_, ?_⟩
    · have hcGP : UB (fun N => blkGP M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)) 0 := by
        have a := ub_prod (w := 0) G.uB.1 hAt (fun N => (G.nB N).1) nAt (by norm_num)
        refine (UB.const_mul (3 * 3 * (4 / M.eps)) c0 a).of_le fun N _ => ?_
        unfold blkGP; exact le_of_eq (by ring)
      have nGP : ∀ N, 0 ≤ blkGP M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) := fun N => by
        unfold blkGP; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
      exact ctrl n (fun N ω l => M.db N ω l 2) (fun N => blkGP M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N))
        hcGP nGP fun N _ l hl ω hω => (blk N ω hω l hl).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    · have hcGG : UB (fun N => blkGG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)) uS := by
        have a := ub_prod (w := uS) G.uB.2.2 hAt (fun N => (G.nB N).2.2) nAt (by linarith)
        refine (UB.const_mul (3 * 3 * (4 / M.eps)) c0 a).of_le fun N _ => ?_
        unfold blkGG; exact le_of_eq (by ring)
      have nGG : ∀ N, 0 ≤ blkGG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) := fun N => by
        unfold blkGG; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
      exact ctrlOwn n (fun N ω l => M.db N ω l 3) (fun N => blkGG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N))
        hcGG nGG fun N _ l hl ω hω => (blk N ω hω l hl).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  | 7, _ =>
    show ChangeR A r (M.q E Lb 7) (one, none, none, some sp, some one)
    refine ⟨upper_of_bound (B := Xs) (ub_one hX) fun N hN => hXc N hN (Lb N) le_rfl,
      fun _ _ => rfl, fun _ _ => rfl, ⟨0, fun N _ => by show (0 : ℝ) ≤ 0 * _; simp⟩, ?_⟩
    refine upper_of_bound (B := S) (ub_one hS) fun N hN => ?_
    have := hSc N hN (Lb N) le_rfl (n N) (fun ω => M.ss N ω (Lb N)) 1 zero_le_one (fun ω _ => by rw [one_mul])
    rw [one_mul] at this; exact this
  | 8, _ =>
    show ChangeR A r (M.q E Lb 8) (one, none, none, some sp, some one)
    refine ⟨upper_of_bound (ubc 1 zero_le_one) fun N _ => EQT_le E (fun N ω => M.f (Lb N) N ω) N 1 zero_le_one fun ω _ =>
        ms_rmsnorm_le _ _ heps.le _,
      fun N _ => EQT_zero E (fun N ω => M.df (Lb N) N ω 0) (fun N ω => M.df_zero (Lb N) N ω) N,
      fun N _ => EQT_zero E (fun N ω => M.df (Lb N) N ω 1) (fun N ω => M.df_one (Lb N) N ω) N,
      ⟨0, fun N _ => by
        show EQT E (fun N ω => M.df (Lb N) N ω 2) N ≤ _
        rw [EQT_zero E (fun N ω => M.df (Lb N) N ω 2) (fun N ω => M.df_two (Lb N) N ω) N, zero_mul]⟩,
      ?_⟩
    refine upper_of_bound (B := fun N => 4 / M.eps * S N) (ub_one (UB.const_mul _ c4 hS)) fun N hN => ?_
    refine hSc N hN (Lb N) le_rfl (n N) (fun ω => M.df (Lb N) N ω 3) _ c4 fun ω _ => ?_
    have e : M.df (Lb N) N ω 3 = fun i => Ops.rmsnorm M.eps (fun j => M.xs N ω (Lb N) j + M.ss N ω (Lb N) j) i
        - Ops.rmsnorm M.eps (M.xs N ω (Lb N)) i := by
      funext i; simp [PNNet.df, normChg, inGrown]
    rw [e]; exact ms_rmsnorm_change _ _ heps _ _
  | 9, _ =>
    show ChangeR A r (M.q E Lb 9) (PreNorm.width (-1/2), some one, none, some one, some one)
    have hdf3 : ∀ N ω, ms (n N) (M.df (Lb N) N ω 3) ≤ 4 / M.eps * ms (n N) (M.ss N ω (Lb N)) := fun N ω => by
      have e : M.df (Lb N) N ω 3 = fun i => Ops.rmsnorm M.eps (fun j => M.xs N ω (Lb N) j + M.ss N ω (Lb N) j) i
          - Ops.rmsnorm M.eps (M.xs N ω (Lb N)) i := by
        funext i; simp [PNNet.df, normChg, inGrown]
      rw [e]; exact ms_rmsnorm_change _ _ heps _ _
    have hf1 : ∀ N ω, ms (n N) (M.f (Lb N) N ω) ≤ 1 := fun N ω => ms_rmsnorm_le _ _ heps.le _
    refine ⟨?_, ?_, fun N _ => EQT_zero E (fun N ω => M.dy (Lb N) N ω 1) (fun N ω => M.dy_one (Lb N) N ω) N, ?_, ?_⟩
    · -- the readout's forward at the base point: independence of its rows from the final norm's output
      have vw0 : 0 ≤ val A r (PreNorm.width 1) := val_nonneg_single hr "width"
      have hv : 2 * val A r (PreNorm.width (-1/2)) = -1 * val A r (PreNorm.width 1) := by
        rw [val_width]; push_cast; ring
      have hk := ub_of_upper H.kO
      have hs := ub_of_upper H.sO
      rw [v0] at hk
      rw [val_width] at hs
      have hB : UB (fun N => M.Wo.kf N ^ 2 * M.Wo.sd N ^ 2 * (n N : ℝ)) (2 * val A r (PreNorm.width (-1/2))) := by
        rw [hv]
        have := UB.mul (UB.mul hk hs (fun N _ => sq_nonneg _) (fun N _ => sq_nonneg _)) (ub_size H.hn)
          (fun N _ => by positivity) (size_nonneg n)
        exact this.mono (by push_cast; linarith)
      refine upper_of_bound hB fun N hN => ?_
      have hmpos : (0 : ℝ) < d3 N := by exact_mod_cast (H.pos N).2.2.2.1
      have hnpos : (0 : ℝ) < n N := by exact_mod_cast (H.pos N).2.1
      have hfL2 : ∀ j, MemLp (fun ω => M.f (Lb N) N ω j) 2 := fun j => by
        refine MemLp.of_bound (H.hfm N j) (Real.sqrt (n N)) (ae_of_all _ fun ω => ?_)
        rw [Real.norm_eq_abs, ← Real.sqrt_sq_eq_abs]
        refine Real.sqrt_le_sqrt ?_
        have h1 := hf1 N ω
        simp only [ms, Ops.meanSquare_eq] at h1
        rw [div_le_one hnpos] at h1
        exact (Finset.single_le_sum (f := fun j => (M.f (Lb N) N ω j) ^ 2) (fun j _ => sq_nonneg _)
          (Finset.mem_univ j)).trans h1
      have hid := EQ_linear_init d3 n M.Wo.kf M.Wo.sd M.Wo.W0 (fun N ω => M.f (Lb N) N ω) N hmpos hnpos
        (H.hWo2 N) hfL2 (H.horthO N) (H.hsdO N) (H.hindO N)
      have hY2 : ∀ i, MemLp (fun ω => M.y (Lb N) N ω i) 2 := fun i => by
        have hsum : MemLp (fun ω => ∑ j, M.Wo.W0 N i j ω * M.f (Lb N) N ω j) 2 :=
          memLp_finset_sum Finset.univ fun j _ => memLp_two_mul_of_indep (H.hWo2 N i j) (hfL2 j)
            ((H.hindO N i).comp (φ := fun y : Fin (n N) → ℝ => y j) (ψ := fun y : Fin (n N) → ℝ => y j)
              (by fun_prop) (by fun_prop))
        have e : (fun ω => M.y (Lb N) N ω i) = fun ω => (∑ j, M.Wo.W0 N i j ω * M.f (Lb N) N ω j) * M.Wo.kf N := by
          funext ω; simp [PNNet.y, PNNet.linAt, Ops.linear_apply, LinLayer.W0']
        rw [e]; exact hsum.mul_const _
      have hint : Integrable (fun ω => ms (d3 N) (M.y (Lb N) N ω)) := by
        simp only [ms, Ops.meanSquare_eq]
        exact (integrable_finset_sum _ fun i _ => (hY2 i).integrable_sq).div_const _
      have hEf : EQ Ω n (fun N ω => M.f (Lb N) N ω) N ≤ 1 := by
        have := integral_indicator_le Set.univ (fun ω => ms (n N) (M.f (Lb N) N ω)) 1 zero_le_one
          (fun ω => ms_nonneg _ _) (fun ω _ => hf1 N ω)
        simpa [EQ] using this
      calc EQT E (fun N ω => M.y (Lb N) N ω) N ≤ ∫ ω, ms (d3 N) (M.y (Lb N) N ω) := by
            refine integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun ω _ => ms_nonneg _ _) ω)
              hint (ae_of_all _ fun ω => ?_)
            by_cases hω : ω ∈ E N
            · rw [Set.indicator_of_mem hω]
            · rw [Set.indicator_of_notMem hω]; exact ms_nonneg _ _
        _ = M.Wo.kf N ^ 2 * M.Wo.sd N ^ 2 * ((n N : ℝ) * EQ Ω n (fun N ω => M.f (Lb N) N ω) N) := hid
        _ ≤ M.Wo.kf N ^ 2 * M.Wo.sd N ^ 2 * ((n N : ℝ) * 1) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hEf hnpos.le) (by positivity)
        _ = _ := by ring
    · refine upper_of_bound (B := fun N => 3 * sO N) (ub_one (UB.const_mul 3 (by norm_num) G.uO.2.1)) fun N _ =>
        EQT_le E (fun N ω => M.dy (Lb N) N ω 0) N _ (by have := (G.nO N).2.1; positivity) fun ω hω => ?_
      have g := G.go N ω hω
      have h := (ms_linChg_le _ _ _ _ (M.f (Lb N) N ω) (M.df (Lb N) N ω) _ _ _ g.g0 g.gs g.gt).1
      rw [M.df_zero (Lb N) N ω, ms_zero'] at h
      have := mul_le_mul_of_nonneg_left (hf1 N ω) g.ns
      show ms (d3 N) (M.dy (Lb N) N ω 0) ≤ 3 * sO N
      exact h.trans (by linarith)
    · -- the init part on the final norm's change
      have hcO : UB (fun N => 3 * gO N * (4 / M.eps)) 0 :=
        (UB.const_mul (3 * (4 / M.eps)) (by positivity) G.uO.1).of_le fun N _ => le_of_eq (by ring)
      have ncO : ∀ N, 0 ≤ 3 * gO N * (4 / M.eps) := fun N => by have := (G.nO N).1; positivity
      refine upper_of_bound (B := fun N => 3 * gO N * (4 / M.eps) * S N)
        (ub_one (ub_prod (w := 0) hcO hS ncO hS0 (by norm_num))) fun N hN => ?_
      refine hSc N hN (Lb N) le_rfl (d3 N) (fun ω => M.dy (Lb N) N ω 2) _ (ncO N) fun ω hω => ?_
      have g := G.go N ω hω
      have h := (ms_linChg_le _ _ _ _ (M.f (Lb N) N ω) (M.df (Lb N) N ω) _ _ _ g.g0 g.gs g.gt).2.2.1
      simp only [M.df_two (Lb N) N ω, ms_zero', mul_zero, zero_add] at h
      have e1 := mul_le_mul_of_nonneg_left (hdf3 N ω) g.n0
      show ms (d3 N) (M.dy (Lb N) N ω 2) ≤ _
      calc _ ≤ _ := h
        _ ≤ 3 * (gO N * (4 / M.eps * ms (n N) (M.ss N ω (Lb N)))) := by linarith
        _ = _ := by ring
    · -- the grown part on the final norm's change
      have hcO : UB (fun N => 3 * tO N * (4 / M.eps)) 0 :=
        (UB.const_mul (3 * (4 / M.eps)) (by positivity) G.uO.2.2).of_le fun N _ => le_of_eq (by ring)
      have ncO : ∀ N, 0 ≤ 3 * tO N * (4 / M.eps) := fun N => by have := (G.nO N).2.2; positivity
      refine upper_of_bound (B := fun N => 3 * tO N * (4 / M.eps) * S N)
        (ub_one (ub_prod (w := 0) hcO hS ncO hS0 (by norm_num))) fun N hN => ?_
      refine hSc N hN (Lb N) le_rfl (d3 N) (fun ω => M.dy (Lb N) N ω 3) _ (ncO N) fun ω hω => ?_
      have g := G.go N ω hω
      have h := (ms_linChg_le _ _ _ _ (M.f (Lb N) N ω) (M.df (Lb N) N ω) _ _ _ g.g0 g.gs g.gt).2.2.2
      simp only [M.df_two (Lb N) N ω, ms_zero', mul_zero, zero_add] at h
      have e1 := mul_le_mul_of_nonneg_left (hdf3 N ω) g.nt
      show ms (d3 N) (M.dy (Lb N) N ω 3) ≤ _
      calc _ ≤ _ := h
        _ ≤ 3 * (tO N * (4 / M.eps * ms (n N) (M.ss N ω (Lb N)))) := by linarith
        _ = _ := by ring
  | n + 10, h => exact absurd h (by omega)

theorem stream_one_c {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {kexp : Exp} {uS : ℝ}
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (hr : ∀ a, 0 ≤ r a) (H : PNCore M Lb E A r kexp)
    (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) (huS0 : uS ≤ 0)
    (hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ) ^ 2) 0) :
    ∃ S Xs : ℝ → ℝ, UB S 0 ∧ UB Xs 0 ∧ StreamCtrl M E Lb S ∧
      ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N, EQT E (fun N ω => M.xs N ω l) N ≤ Xs N := by
  obtain ⟨Cx0, hCx0⟩ := H.hX
  set Cx := max Cx0 0
  have hCx : ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx := fun N ω => (hCx0 N ω).trans (le_max_left _ _)
  have hCxn : 0 ≤ Cx := le_max_right _ _
  have heps := H.heps
  set U0 := fun N => blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set U1 := fun N => blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set GG := fun N => blkG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  have nU0 : ∀ N, 0 ≤ U0 N := fun N => by
    simp only [U0]; unfold blkU0; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nU1 : ∀ N, 0 ≤ U1 N := fun N => by
    simp only [U1]; unfold blkU1; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nG : ∀ N, 0 ≤ GG N := fun N => by
    simp only [GG]; unfold blkG; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  set kL := fun N => M.kres N ^ 2 * (Lb N : ℝ) ^ 2
  have nkL : ∀ N, 0 ≤ kL N := fun N => by simp only [kL]; positivity
  have nA0 : ∀ N, 0 ≤ 4 * (9 * (sE N * Cx)) + 4 * (kL N * (U0 N + U1 N)) := fun N =>
    add_nonneg (mul_nonneg (by norm_num) (mul_nonneg (by norm_num) (mul_nonneg (G.nE N).2.1 hCxn)))
      (mul_nonneg (by norm_num) (mul_nonneg (nkL N) (add_nonneg (nU0 N) (nU1 N))))
  refine ⟨fun N => (4 * (9 * (sE N * Cx)) + 4 * (kL N * (U0 N + U1 N))) * Real.exp (4 * (kL N * GG N)),
    fun N => 2 * (gE N * Cx) + 2 * (kL N * (gB N * gA N)), ?_, ?_, ?_, ?_⟩
  · -- the stream bound is O(1)
    have hU : UB (fun N => U0 N + U1 N) 0 := by
      have a := ub_prod (w := 0) G.uB.2.1 G.uA.1 (fun N => (G.nB N).2.1) (fun N _ => (G.nA N).1) (by linarith)
      have b := ub_prod (w := 0) (UB.add G.uB.2.1 G.uB.2.2) G.uA.2.1
        (fun N => add_nonneg (G.nB N).2.1 (G.nB N).2.2) (fun N _ => (G.nA N).2.1) (by linarith)
      have c := ub_prod (w := 0) G.uB.1 G.uA.2.1 (fun N => (G.nB N).1) (fun N _ => (G.nA N).2.1) (by linarith)
      refine (UB.add (UB.add (UB.const_mul 3 (by norm_num) a) (UB.const_mul 9 (by norm_num) b))
        (UB.const_mul 9 (by norm_num) c)).of_le fun N _ => ?_
      simp only [U0, U1]; unfold blkU0 blkU1; exact le_of_eq (by ring)
    have hGG : UB GG 0 := by
      have a := ub_prod (w := 0) (UB.add G.uB.1 (G.uB.2.2.mono huS0)) (UB.add G.uA.1 (G.uA.2.2.mono huS0))
        (fun N => add_nonneg (G.nB N).1 (G.nB N).2.2) (fun N _ => add_nonneg (G.nA N).1 (G.nA N).2.2)
        (by norm_num)
      have c0 : (0 : ℝ) ≤ 2 * 3 * 3 * (4 / M.eps) := by positivity
      refine (UB.const_mul (2 * 3 * 3 * (4 / M.eps)) c0 a).of_le fun N _ => ?_
      simp only [GG]; unfold blkG; exact le_of_eq (by ring)
    have hA0 : UB (fun N => 4 * (9 * (sE N * Cx)) + 4 * (kL N * (U0 N + U1 N))) 0 := by
      refine UB.add (UB.const_mul 4 (by norm_num) (UB.const_mul 9 (by norm_num) ?_))
        (UB.const_mul 4 (by norm_num) (ub_prod (w := 0) hk hU nkL (fun N _ => add_nonneg (nU0 N) (nU1 N))
          (by norm_num)))
      exact ub_prod (w := 0) G.uE.2.1 (UB.const Cx le_rfl) (fun N => (G.nE N).2.1) (fun _ _ => hCxn) (by norm_num)
    have hex : UB (fun N => Real.exp (4 * (kL N * GG N))) 0 :=
      UB.exp_of (UB.const_mul 4 (by norm_num) (ub_prod (w := 0) hk hGG nkL (fun N _ => nG N) (by norm_num)))
    exact ub_prod (w := 0) hA0 hex nA0 (fun N _ => (Real.exp_pos _).le) (by norm_num)
  · exact UB.add (UB.const_mul 2 (by norm_num) (ub_prod (w := 0) G.uE.1 (UB.const Cx le_rfl)
        (fun N => (G.nE N).1) (fun _ _ => hCxn) (by norm_num)))
      (UB.const_mul 2 (by norm_num) (ub_prod (w := 0) hk (ub_prod (w := 0) G.uB.1 G.uA.1 (fun N => (G.nB N).1)
        (fun N _ => (G.nA N).1) (by norm_num)) nkL (fun N _ => mul_nonneg (G.nB N).1 (G.nA N).1) (by norm_num)))
  · -- the control: pointwise on E
    intro N hN l hl k Y c hc hY
    have hLpos : (0 : ℝ) < Lb N := by exact_mod_cast (H.pos N).2.2.2.2
    have hpt : ∀ ω ∈ E N, ms (n N) (M.ss N ω l)
        ≤ (4 * (9 * (sE N * Cx)) + 4 * (kL N * (U0 N + U1 N))) * Real.exp (4 * (kL N * GG N)) := by
      intro ω hω
      have hg := fun l hl => G.gb N ω hω l hl
      have h := M.ss_bound heps hg (nU0 N) (nU1 N) (nG N) hl
      have h0 := M.ss0_bound (G.ge N ω hω) (hCx N ω)
      have hpow : (1 + 4 * M.kres N ^ 2 * (Lb N : ℝ) * GG N) ^ l ≤ Real.exp (4 * (kL N * GG N)) := by
        have e : 4 * M.kres N ^ 2 * (Lb N : ℝ) * GG N = 4 * (kL N * GG N) / Lb N := by
          simp only [kL]; field_simp
        rw [e]
        exact one_add_pow_le_exp (by have := nkL N; have := nG N; positivity) hLpos (by exact_mod_cast hl)
      have hA : 4 * ms (n N) (M.ss N ω 0) + 4 * (M.kres N ^ 2 * ((Lb N : ℝ) ^ 2 * (U0 N + U1 N)))
          ≤ 4 * (9 * (sE N * Cx)) + 4 * (kL N * (U0 N + U1 N)) := by
        simp only [kL]; nlinarith
      have hA0 : 0 ≤ 4 * ms (n N) (M.ss N ω 0) + 4 * (M.kres N ^ 2 * ((Lb N : ℝ) ^ 2 * (U0 N + U1 N))) := by
        have := ms_nonneg (n N) (M.ss N ω 0); have := nU0 N; have := nU1 N; positivity
      calc ms (n N) (M.ss N ω l) ≤ _ := h
        _ ≤ (4 * (9 * (sE N * Cx)) + 4 * (kL N * (U0 N + U1 N))) * Real.exp (4 * (kL N * GG N)) :=
            mul_le_mul hA hpow (pow_nonneg (by have := nG N; positivity) _) (nA0 N)
    have hS0 : 0 ≤ (4 * (9 * (sE N * Cx)) + 4 * (kL N * (U0 N + U1 N))) * Real.exp (4 * (kL N * GG N)) :=
      mul_nonneg (nA0 N) (Real.exp_pos _).le
    refine integral_indicator_le (E N) _ _ (mul_nonneg hc hS0) (fun ω => ms_nonneg _ _) fun ω hω => ?_
    exact (hY ω hω).trans (mul_le_mul_of_nonneg_left (hpt ω hω) hc)
  · intro N hN l hl
    refine EQT_le E (fun N ω => M.xs N ω l) N (2 * (gE N * Cx) + 2 * (kL N * (gB N * gA N)))
      (add_nonneg (mul_nonneg (by norm_num) (mul_nonneg (G.nE N).1 hCxn))
        (mul_nonneg (by norm_num) (mul_nonneg (nkL N) (mul_nonneg (G.nB N).1 (G.nA N).1)))) fun ω hω => ?_
    have h := M.xs_bound heps (fun l hl => G.gb N ω hω l hl) (G.nA N).1 (G.nB N).1 hl
    have h0 : ms (n N) (M.xs N ω 0) ≤ gE N * Cx :=
      ((G.ge N ω hω).g0 _).trans (mul_le_mul_of_nonneg_left (hCx N ω) (G.nE N).1)
    show ms (n N) (M.xs N ω l) ≤ 2 * (gE N * Cx) + 2 * (kL N * (gB N * gA N))
    simp only [kL]; nlinarith

theorem stream_half_sym_c (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {kexp : Exp}
    {uS : ℝ} {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (H : PNCore M Lb E A r kexp)
    (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) (huS0 : uS ≤ 0) (Hs : PNHalfS M Lb E)
    (hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0)
    (hLU : UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0) :
    ∃ S Xs : ℝ → ℝ, UB S 0 ∧ UB Xs 0 ∧ StreamCtrl M E Lb S ∧
      ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N, EQT E (fun N ω => M.xs N ω l) N ≤ Xs N := by
  obtain ⟨Cx0, hCx0⟩ := H.hX
  set Cx := max Cx0 0
  have hCx : ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx := fun N ω => (hCx0 N ω).trans (le_max_left _ _)
  have hCxn : 0 ≤ Cx := le_max_right _ _
  have heps := H.heps
  set U0 := fun N => blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set U1 := fun N => blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set GG := fun N => blkG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  have nU0 : ∀ N, 0 ≤ U0 N := fun N => by
    simp only [U0]; unfold blkU0; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nU1 : ∀ N, 0 ≤ U1 N := fun N => by
    simp only [U1]; unfold blkU1; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nG : ∀ N, 0 ≤ GG N := fun N => by
    simp only [GG]; unfold blkG; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  set GP : ℝ → ℝ := fun N => 2 * (gB N + (Lb N : ℝ) * tB N) * (2 * (3 * (gA N + tA N) * (4 / M.eps))) with hGPdef
  have nGP : ∀ N, 0 ≤ GP N := fun N => by
    simp only [GP]
    obtain ⟨_, _, _⟩ := G.nA N
    obtain ⟨_, _, _⟩ := G.nB N
    have : (0 : ℝ) < 4 / M.eps := by positivity
    positivity
  set kk := fun N => M.kres N ^ 2
  have nkk : ∀ N, 0 ≤ kk N := fun N => sq_nonneg _
  set A0 := fun N => 4 * (9 * (sE N * Cx)) + 4 * (kk N * ((Lb N : ℝ) ^ 2 * (U0 N + U1 N)))
  have nA0 : ∀ N, 0 ≤ A0 N := fun N =>
    add_nonneg (mul_nonneg (by norm_num) (mul_nonneg (by norm_num) (mul_nonneg (G.nE N).2.1 hCxn)))
      (mul_nonneg (by norm_num) (mul_nonneg (nkk N) (mul_nonneg (by positivity) (add_nonneg (nU0 N) (nU1 N)))))
  set S := fun N => A0 N * Real.exp (4 * (kk N * (Lb N : ℝ) * GP N))
  -- the expected change recursion at one width
  have key : ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N, Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω j)) ∧
      ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω ≤ S N := by
    intro N hN
    have hLpos : (0 : ℝ) < Lb N := by exact_mod_cast (H.pos N).2.2.2.2
    set L := Lb N
    have hg := fun ω (hω : ω ∈ E N) l (hl : l < L) => G.gb N ω hω l hl
    -- pointwise bounds on E
    set Bpt := A0 N * (1 + 4 * M.kres N ^ 2 * (L : ℝ) * GG N) ^ L
    have nBpt : 0 ≤ Bpt := mul_nonneg (nA0 N) (pow_nonneg (by have := nG N; positivity) _)
    have p1 : ∀ ω ∈ E N, ∀ j ≤ L, ms (n N) (M.ss N ω j) ≤ Bpt := by
      intro ω hω j hj
      have h := M.ss_bound heps (hg ω hω) (nU0 N) (nU1 N) (nG N) hj
      have h0 := M.ss0_bound (G.ge N ω hω) (hCx N ω)
      have hbase : (1 : ℝ) ≤ 1 + 4 * M.kres N ^ 2 * (L : ℝ) * GG N := by
        have := nG N
        have : 0 ≤ 4 * M.kres N ^ 2 * (L : ℝ) * GG N := by positivity
        linarith
      have hpow := pow_le_pow_right₀ hbase hj
      have hA : 4 * ms (n N) (M.ss N ω 0) + 4 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (U0 N + U1 N))) ≤ A0 N := by
        simp only [A0, kk]; nlinarith
      calc _ ≤ _ := h
        _ ≤ A0 N * (1 + 4 * M.kres N ^ 2 * (L : ℝ) * GG N) ^ L :=
            mul_le_mul hA hpow (pow_nonneg (by linarith) _) (nA0 N)
    have p2 : ∀ ω ∈ E N, ∀ j ≤ L, ms (n N) (fun i => ∑ l ∈ range j, propSum (M.db N ω l) i) ≤ L * (L * (GG N * Bpt)) := by
      intro ω hω j hj
      have h1 := ms_sum_range_le (n N) j (fun l => propSum (M.db N ω l))
      have h2 : ∑ l ∈ range j, ms (n N) (propSum (M.db N ω l)) ≤ L * (GG N * Bpt) := by
        calc _ ≤ ∑ _l ∈ range j, GG N * Bpt := Finset.sum_le_sum fun l hl => by
              have hl' : l < L := by have := Finset.mem_range.1 hl; omega
              exact (M.db_bounds heps (hg ω hω l hl')).2.2.trans
                (mul_le_mul_of_nonneg_left (p1 ω hω l hl'.le) (nG N))
          _ = j * (GG N * Bpt) := by simp
          _ ≤ L * (GG N * Bpt) := mul_le_mul_of_nonneg_right (by exact_mod_cast hj) (mul_nonneg (nG N) nBpt)
      have hj' : (j : ℝ) ≤ L := by exact_mod_cast hj
      have h20 : 0 ≤ ∑ l ∈ range j, ms (n N) (propSum (M.db N ω l)) := Finset.sum_nonneg fun _ _ => ms_nonneg _ _
      calc _ ≤ (j : ℝ) * ∑ l ∈ range j, ms (n N) (propSum (M.db N ω l)) := h1
        _ ≤ (L : ℝ) * ∑ l ∈ range j, ms (n N) (propSum (M.db N ω l)) := mul_le_mul_of_nonneg_right hj' h20
        _ ≤ _ := mul_le_mul_of_nonneg_left h2 hLpos.le
    have p3 : ∀ ω ∈ E N, ∀ j ≤ L, ms (n N) (M.ss N ω j)
        ≤ A0 N + 4 * kk N * ms (n N) (fun i => ∑ l ∈ range j, propSum (M.db N ω l) i) := by
      intro ω hω j hj
      have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
      have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
      have hjj : (j : ℝ) * j ≤ (L : ℝ) ^ 2 := by nlinarith
      have hb : ∀ l ∈ range j, l < L := fun l hl => by have := Finset.mem_range.1 hl; omega
      have hS : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 0 i) ≤ (L : ℝ) ^ 2 * U0 N := by
        have h1 := ms_sum_range_le (n N) j (fun l => M.db N ω l 0)
        have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 0) ≤ j * U0 N := by
          calc _ ≤ ∑ _l ∈ range j, U0 N :=
                Finset.sum_le_sum fun l hl => (M.db_bounds heps (hg ω hω l (hb l hl))).1
            _ = _ := by simp
        have := nU0 N
        calc _ ≤ (j : ℝ) * (j * U0 N) := h1.trans (mul_le_mul_of_nonneg_left h2 hj0)
          _ ≤ (L : ℝ) ^ 2 * U0 N := by nlinarith
      have hLc : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 1 i) ≤ (L : ℝ) ^ 2 * U1 N := by
        have h1 := ms_sum_range_le (n N) j (fun l => M.db N ω l 1)
        have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 1) ≤ j * U1 N := by
          calc _ ≤ ∑ _l ∈ range j, U1 N :=
                Finset.sum_le_sum fun l hl => (M.db_bounds heps (hg ω hω l (hb l hl))).2.1
            _ = _ := by simp
        have := nU1 N
        calc _ ≤ (j : ℝ) * (j * U1 N) := h1.trans (mul_le_mul_of_nonneg_left h2 hj0)
          _ ≤ (L : ℝ) ^ 2 * U1 N := by nlinarith
      have hsplit := M.ss_split N ω j
      have h0 := M.ss0_bound (G.ge N ω hω) (hCx N ω)
      have hk := nkk N
      have e1 := mul_le_mul_of_nonneg_left hS hk
      have e2 := mul_le_mul_of_nonneg_left hLc hk
      simp only [A0, kk] at *
      nlinarith
    -- integrability
    have iss : ∀ j ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω j)) := fun j hj =>
      integrable_ind (Hs.hEm N) (aesm_ms (M.aesm_ss Hs.meas heps N j)) Bpt nBpt fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]; exact p1 ω hω j hj
    have isum : ∀ j ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (fun i => ∑ l ∈ range j, propSum (M.db N ω l) i)) :=
      fun j hj => by
        have hm : AEStronglyMeasurable (fun ω => fun i => ∑ l ∈ range j, propSum (M.db N ω l) i) volume := by
          have := Finset.aestronglyMeasurable_sum (range j) (f := fun l ω => propSum (M.db N ω l))
            (fun l _ => cont_propSum.comp_aestronglyMeasurable (M.aesm_db Hs.meas heps N l))
          refine this.congr (ae_of_all _ fun ω => ?_)
          funext i; simp [Finset.sum_apply]
        exact integrable_ind (Hs.hEm N) (aesm_ms hm) ((L : ℝ) * (L * (GG N * Bpt)))
          (mul_nonneg hLpos.le (mul_nonneg hLpos.le (mul_nonneg (nG N) nBpt))) fun ω hω => by
          rw [abs_of_nonneg (ms_nonneg _ _)]; exact p2 ω hω j hj
    -- the recursion
    have hrec : ∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω
        ≤ A0 N + 4 * kk N * GP N * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
      intro j hj
      have step1 : ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω
          ≤ ∫ ω, (A0 N + 4 * kk N * (E N).indicator
              (fun ω => ms (n N) (fun i => ∑ l ∈ range j, propSum (M.db N ω l) i)) ω) := by
        refine integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
          ((integrable_const _).add ((isum j hj).const_mul _)) (ae_of_all _ fun ω => ?_)
        by_cases hω : ω ∈ E N
        · simp only [Set.indicator_of_mem hω]; exact p3 ω hω j hj
        · simp only [Set.indicator_of_notMem hω]
          have := nA0 N; have := nkk N; nlinarith
      rw [integral_add (integrable_const _) ((isum j hj).const_mul _), integral_const_mul, integral_const,
        probReal_univ, one_smul] at step1
      have step2 : ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, propSum (M.db N ω l) i)) ω
          ≤ GP N * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω :=
        agg_bound_at Hs.meas Hs.hEm heps N (fun l hl => Hs.sym N l hl) (fun ω hω l hl => G.gb N ω hω l hl)
          (G.nA N).1 (G.nA N).2.2 (G.nB N).1 (G.nB N).2.2 nBpt (fun ω hω l hl => p1 ω hω l hl)
          (fun l hl => iss l hl) j hj
      have hk4 : 0 ≤ 4 * kk N := by have := nkk N; positivity
      calc _ ≤ A0 N + 4 * kk N * ∫ ω, (E N).indicator
              (fun ω => ms (n N) (fun i => ∑ l ∈ range j, propSum (M.db N ω l) i)) ω := step1
        _ ≤ A0 N + 4 * kk N * (GP N * ∑ l ∈ range j,
              ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω) := by
            nlinarith [mul_le_mul_of_nonneg_left step2 hk4]
        _ = _ := by ring
    have gw := gronwall_sum (a := fun j => ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω)
      (by have := nkk N; have := nGP N; positivity) L hrec
    intro j hj
    refine ⟨iss j hj, ?_⟩
    calc _ ≤ A0 N * (1 + 4 * kk N * GP N) ^ j := gw j hj
      _ ≤ A0 N * Real.exp (4 * (kk N * (L : ℝ) * GP N)) := by
          refine mul_le_mul_of_nonneg_left ?_ (nA0 N)
          have e : 4 * kk N * GP N = 4 * (kk N * (L : ℝ) * GP N) / L := by field_simp
          rw [e]
          exact one_add_pow_le_exp (by have := nkk N; have := nGP N; positivity) hLpos (by exact_mod_cast hj)
  set Xs := fun N => gE N * Cx + kk N * ((Lb N : ℝ) * (gB N * gA N))
  refine ⟨S, Xs, ?_, ?_, ?_, ?_⟩
  · -- S is O(1): k² L = O(1), L (U0 + U1) = O(1), G = O(1)
    have hK : UB (fun N => 3 * gA N + 9 * (sB N + tB N) + 9 * gB N) 0 :=
      UB.add (UB.add (UB.const_mul 3 (by norm_num) G.uA.1)
        (UB.const_mul 9 (by norm_num) (UB.add (G.uB.2.1.mono huS0) (G.uB.2.2.mono huS0))))
        (UB.const_mul 9 (by norm_num) G.uB.1)
    have hLU' : UB (fun N => (Lb N : ℝ) * (U0 N + U1 N)) 0 := by
      have h := ub_prod (w := 0) hK hLU
        (fun N => by obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity)
        (fun N _ => by obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity) (by norm_num)
      refine h.of_le fun N _ => ?_
      obtain ⟨a1, a2, a3⟩ := G.nA N
      obtain ⟨b1, b2, b3⟩ := G.nB N
      have hL0 : (0 : ℝ) ≤ Lb N := Nat.cast_nonneg _
      simp only [U0, U1]; unfold blkU0 blkU1
      have : 3 * (sB N * gA N) + 9 * ((sB N + tB N) * sA N) + 9 * (gB N * sA N)
          ≤ (3 * gA N + 9 * (sB N + tB N) + 9 * gB N) * (sA N + tA N + sB N + tB N) := by
        nlinarith [mul_nonneg a1 a2, mul_nonneg a1 a3, mul_nonneg a1 b2, mul_nonneg a1 b3, mul_nonneg b2 a2,
          mul_nonneg b2 a3, mul_nonneg b2 b2, mul_nonneg b2 b3, mul_nonneg b3 a2, mul_nonneg b3 a3, mul_nonneg b3 b2,
          mul_nonneg b3 b3, mul_nonneg b1 a2, mul_nonneg b1 a3, mul_nonneg b1 b2, mul_nonneg b1 b3]
      calc (Lb N : ℝ) * (3 * (sB N * gA N) + 9 * ((sB N + tB N) * sA N) + 9 * (gB N * sA N))
          ≤ (Lb N : ℝ) * ((3 * gA N + 9 * (sB N + tB N) + 9 * gB N) * (sA N + tA N + sB N + tB N)) :=
            mul_le_mul_of_nonneg_left this hL0
        _ = _ := by ring
    have hGG : UB GG 0 := by
      have a := ub_prod (w := 0) (UB.add G.uB.1 (G.uB.2.2.mono huS0)) (UB.add G.uA.1 (G.uA.2.2.mono huS0))
        (fun N => add_nonneg (G.nB N).1 (G.nB N).2.2) (fun N _ => add_nonneg (G.nA N).1 (G.nA N).2.2)
        (by norm_num)
      have c0 : (0 : ℝ) ≤ 2 * 3 * 3 * (4 / M.eps) := by positivity
      refine (UB.const_mul (2 * 3 * 3 * (4 / M.eps)) c0 a).of_le fun N _ => ?_
      simp only [GG]; unfold blkG; exact le_of_eq (by ring)
    have hA0 : UB A0 0 := by
      refine UB.add (UB.const_mul 4 (by norm_num) (UB.const_mul 9 (by norm_num)
        (ub_prod (w := 0) G.uE.2.1 (UB.const Cx le_rfl) (fun N => (G.nE N).2.1) (fun _ _ => hCxn) (by norm_num))))
        (UB.const_mul 4 (by norm_num) ?_)
      refine (ub_prod (w := 0) hk hLU' (fun N => by positivity)
        (fun N _ => mul_nonneg (Nat.cast_nonneg _) (add_nonneg (nU0 N) (nU1 N))) (by norm_num)).of_le fun N _ => ?_
      simp only [kk]; exact le_of_eq (by ring)
    have hc3 : UB (fun N => 3 * (gA N + tA N) * (4 / M.eps)) 0 := by
      have h := UB.const_mul (3 * (4 / M.eps)) (by positivity) (UB.add G.uA.1 (G.uA.2.2.mono huS0))
      exact h.of_le fun N _ => le_of_eq (by ring)
    have hLtB : UB (fun N => (Lb N : ℝ) * tB N) 0 := hLU.of_le fun N _ => by
      obtain ⟨a1, a2, a3⟩ := G.nA N
      obtain ⟨b1, b2, b3⟩ := G.nB N
      have h0 : (0 : ℝ) ≤ Lb N := Nat.cast_nonneg _
      nlinarith [mul_nonneg h0 a2, mul_nonneg h0 a3, mul_nonneg h0 b2]
    have hGP1 : UB (fun N => kk N * (Lb N : ℝ) * gB N) 0 :=
      ub_prod (w := 0) hk G.uB.1 (fun N => by positivity) (fun N _ => (G.nB N).1) (by norm_num)
    have hGP2 : UB (fun N => kk N * (Lb N : ℝ) * ((Lb N : ℝ) * tB N)) 0 :=
      ub_prod (w := 0) hk hLtB (fun N => by positivity)
        (fun N _ => mul_nonneg (Nat.cast_nonneg _) (G.nB N).2.2) (by norm_num)
    have hGPub : UB (fun N => kk N * (Lb N : ℝ) * GP N) 0 := by
      have h := ub_prod (w := 0) (UB.const_mul 4 (by norm_num) (UB.add hGP1 hGP2)) hc3
        (fun N => by
          have := (G.nB N).1; have := (G.nB N).2.2
          have h0 : (0 : ℝ) ≤ kk N * (Lb N : ℝ) := mul_nonneg (nkk N) (Nat.cast_nonneg _)
          have h1 : 0 ≤ (Lb N : ℝ) * tB N := mul_nonneg (Nat.cast_nonneg _) (G.nB N).2.2
          positivity)
        (fun N _ => by
          have := (G.nA N).1; have := (G.nA N).2.2
          have : (0 : ℝ) < 4 / M.eps := by positivity
          positivity) (by norm_num)
      refine h.of_le fun N _ => le_of_eq ?_
      simp only [GP]
      ring
    have hex : UB (fun N => Real.exp (4 * (kk N * (Lb N : ℝ) * GP N))) 0 :=
      UB.exp_of (UB.const_mul 4 (by norm_num) hGPub)
    exact ub_prod (w := 0) hA0 hex nA0 (fun N _ => (Real.exp_pos _).le) (by norm_num)
  · exact UB.add (ub_prod (w := 0) G.uE.1 (UB.const Cx le_rfl) (fun N => (G.nE N).1) (fun _ _ => hCxn) (by norm_num))
      ((ub_prod (w := 0) hk (ub_prod (w := 0) G.uB.1 G.uA.1 (fun N => (G.nB N).1) (fun N _ => (G.nA N).1)
        (by norm_num)) (fun N => by positivity) (fun N _ => mul_nonneg (G.nB N).1 (G.nA N).1) (by norm_num)).of_le
        fun N _ => le_of_eq (by simp only [kk]; ring))
  · intro N hN l hl k Y c hc hY
    obtain ⟨hint, hle⟩ := key N hN l hl
    calc ∫ ω, (E N).indicator (fun ω => ms k (Y ω)) ω
        ≤ ∫ ω, c * (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
          refine integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
            (hint.const_mul c) (ae_of_all _ fun ω => ?_)
          by_cases hω : ω ∈ E N
          · simp only [Set.indicator_of_mem hω]; exact hY ω hω
          · simp only [Set.indicator_of_notMem hω, mul_zero]; exact le_rfl
      _ = c * ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := integral_const_mul _ _
      _ ≤ c * S N := mul_le_mul_of_nonneg_left hle hc
  · intro N hN
    set L := Lb N
    have hg := fun ω (hω : ω ∈ E N) l (hl : l < L) => G.gb N ω hω l hl
    have hb : ∀ ω ∈ E N, ∀ l < L, ms (n N) (M.b N ω l) ≤ gB N * gA N := fun ω hω l hl =>
      (M.blk_at heps (hg ω hω l hl)).2.2.2.1
    set Bx := 2 * (gE N * Cx) + 2 * (M.kres N ^ 2 * ((L : ℝ) ^ 2 * (gB N * gA N)))
    have nBx : 0 ≤ Bx := add_nonneg (mul_nonneg (by norm_num) (mul_nonneg (G.nE N).1 hCxn))
      (mul_nonneg (by norm_num) (mul_nonneg (sq_nonneg _) (mul_nonneg (by positivity)
        (mul_nonneg (G.nB N).1 (G.nA N).1))))
    have hx : ∀ ω ∈ E N, ∀ l ≤ L, ms (n N) (M.xs N ω l) ≤ Bx := fun ω hω l hl => by
      have h := M.xs_bound heps (hg ω hω) (G.nA N).1 (G.nB N).1 hl
      have h0 : ms (n N) (M.xs N ω 0) ≤ gE N * Cx :=
        ((G.ge N ω hω).g0 _).trans (mul_le_mul_of_nonneg_left (hCx N ω) (G.nE N).1)
      linarith
    have hgb : 0 ≤ gB N * gA N := mul_nonneg (G.nB N).1 (G.nA N).1
    have ixs : ∀ l ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (M.xs N ω l)) := fun l hl =>
      integrable_ind (Hs.hEm N) (aesm_ms (M.aesm_xs Hs.meas heps N l)) Bx nBx fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]; exact hx ω hω l hl
    have ibs : ∀ l < L, Integrable ((E N).indicator fun ω => ms (n N) (M.b N ω l)) := fun l hl =>
      integrable_ind (Hs.hEm N) (aesm_ms (M.aesm_b Hs.meas heps N l)) _ hgb fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]; exact hb ω hω l hl
    have hcont : Continuous fun p : (Fin (n N) → ℝ) × (Fin (n N) → ℝ) => crossN p.1 p.2 := by
      unfold crossN; fun_prop
    have ics : ∀ l < L, Integrable ((E N).indicator fun ω => crossN (M.xs N ω l) (M.b N ω l)) := fun l hl =>
      integrable_ind (Hs.hEm N) (hcont.comp_aestronglyMeasurable
        ((M.aesm_xs Hs.meas heps N l).prodMk (M.aesm_b Hs.meas heps N l))) (Bx + gB N * gA N)
        (add_nonneg nBx hgb) fun ω hω =>
          (abs_crossN_le _ _).trans (add_le_add (hx ω hω l hl.le) (hb ω hω l hl))
    have ind : ∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
        ≤ gE N * Cx + kk N * (j * (gB N * gA N)) := by
      intro j
      induction j with
      | zero =>
        intro _
        simp only [Nat.cast_zero, zero_mul, mul_zero, add_zero]
        refine EQT_le E (fun N ω => M.xs N ω 0) N _ (mul_nonneg (G.nE N).1 hCxn) fun ω hω => ?_
        exact ((G.ge N ω hω).g0 _).trans (mul_le_mul_of_nonneg_left (hCx N ω) (G.nE N).1)
      | succ j ih =>
        intro hj
        have hjL : j < L := by omega
        have e : (E N).indicator (fun ω => ms (n N) (M.xs N ω (j + 1))) = fun ω =>
            (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
              + kk N * (E N).indicator (fun ω => ms (n N) (M.b N ω j)) ω
              + 2 * M.kres N * (E N).indicator (fun ω => crossN (M.xs N ω j) (M.b N ω j)) ω := by
          funext ω
          by_cases hω : ω ∈ E N
          · simp only [Set.indicator_of_mem hω, M.xs_succ N ω j, kk]; exact ms_add_smul _ _ _ _
          · simp only [Set.indicator_of_notMem hω]; ring
        have i1 : Integrable (fun ω => (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω) := ixs j hjL.le
        have i2 : Integrable (fun ω => kk N * (E N).indicator (fun ω => ms (n N) (M.b N ω j)) ω) :=
          (ibs j hjL).const_mul _
        have i3 : Integrable (fun ω => 2 * M.kres N * (E N).indicator
            (fun ω => crossN (M.xs N ω j) (M.b N ω j)) ω) := (ics j hjL).const_mul _
        have i12 : Integrable (fun ω => (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω
            + kk N * (E N).indicator (fun ω => ms (n N) (M.b N ω j)) ω) := i1.add i2
        have hint : ∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω (j + 1))) ω
            = (∫ ω, (E N).indicator (fun ω => ms (n N) (M.xs N ω j)) ω)
              + kk N * (∫ ω, (E N).indicator (fun ω => ms (n N) (M.b N ω j)) ω)
              + 2 * M.kres N * (∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω j) (M.b N ω j)) ω) := by
          rw [e]
          beta_reduce
          rw [integral_add i12 i3, integral_add i1 i2, integral_const_mul, integral_const_mul]
        rw [hint, horth_gen Hs N hjL]
        have h1 := ih hjL.le
        have h2 := EQT_le E (fun N ω => M.b N ω j) N _ hgb fun ω hω => hb ω hω j hjL
        have h3 := mul_le_mul_of_nonneg_left h2 (nkk N)
        simp only [EQT] at h3
        push_cast
        nlinarith
    intro l hl
    have h := ind l hl
    have hl' : (l : ℝ) ≤ L := by exact_mod_cast hl
    show EQT E (fun N ω => M.xs N ω l) N ≤ gE N * Cx + kk N * ((L : ℝ) * (gB N * gA N))
    have h4 := mul_le_mul_of_nonneg_right hl' hgb
    have h5 := mul_le_mul_of_nonneg_left h4 (nkk N)
    unfold EQT; linarith

end CoreC

/-! ### alpha = 1 under Muon -/

/-- **alpha = 1, trained by Muon: the engine's exponents bound the trained pre-norm stack, no orthogonality hypothesis.**
    For every network of the shape whose base hypotheses `PNCore` hold with the engine's alpha = 1 scales (branch
    multiplier depth^-1) and whose layers are trained by Muon for any history (`PNMuon`: executed Newton-Schulz directions
    of ARBITRARY matrices, flat gains of the engine's scales): every tensor's and channel change's truncated expected mean
    square is at most a constant times N^(2 e) for the exponent e of `PreNorm.vals` (equal to Adam's: the engine's Muon
    rule makes every layer's update maximal). -/
theorem prenorm_trained_one_muon (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNCore M Lb E A r (PreNorm.depth (-1))) (hM : PNMuon M A r 0) :
    ∀ i (hi : i < PreNorm.vals.length), ChangeR A r (M.q E Lb i) PreNorm.vals[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_muon hr H hM
  have hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ) ^ 2) 0 := by
    have a := ub_of_upper H.kres
    have b := (ub_size H.hL).pow_two (size_nonneg Lb)
    rw [val_depth] at a
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => by positivity)).mono (by push_cast; linarith)
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_one_c hr H G le_rfl hk
  rw [vals_eq]
  exact core_bounds_c hr H G (by rw [val_one]; ring) le_rfl hS hX hSc hXc _

/-- **alpha = 1/2, trained by Muon, sign-symmetric history.** -/
theorem prenorm_trained_half_muon_sym (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNCore M Lb E A r (PreNorm.depth (-1/2))) (hM : PNMuon M A r (2 * val A r (PreNorm.depth (-1/2))))
    (Hs : PNHalfS M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_muon hr H hM
  have hnd : 0 ≤ val A r (PreNorm.depth 1) := val_nonneg_single hr "depth"
  have hvd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
    rw [val_depth]; push_cast; ring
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
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_half_sym_c hr H G huS0 Hs hk hLU
  rw [valsHalf_eq]
  exact core_bounds_c hr H G rfl huS0 hS hX hSc hXc _

/-- The same in the Gaussian natural form (alpha = 1, Muon): no hypothesis on the history. -/
theorem prenorm_trained_one_muon_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNCore0 M Lb A r (PreNorm.depth (-1))) (hM : PNMuon M A r 0)
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_one_muon hr ⟨H0, pnHop_of_gauss hg⟩ hM,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- The same in the Gaussian natural form (alpha = 1/2, Muon, sign-symmetric history). -/
theorem prenorm_trained_half_muon_sym_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNCore0 M Lb A r (PreNorm.depth (-1/2))) (hM : PNMuon M A r (2 * val A r (PreNorm.depth (-1/2))))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (hmeas : PNMeas M) (hsym : ∀ N, ∀ l < Lb N, BSym M (PNEvent Lb Ze Za Zb Zo) N l) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half_muon_sym hr ⟨H0, pnHop_of_gauss hg⟩ hM
      ⟨hmeas, measurableSet_pnEvent hme hma hmb hmo, hsym⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

end TensorEngine.Rules.TrainedDeep
