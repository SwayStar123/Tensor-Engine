/- The stack theorems of `TrainedDeep` (the core bounds `core_bounds`, the alpha = 1 coherent Gronwall control
   `stream_one`) restated for `PNCore` (the base hypotheses without the Adam field), so that they apply to ANY optimizer
   that supplies the layers' gains (`Gs`): here Muon (`gs_of_muon`). The proofs are those of `TrainedDeep/Core.lean` and
   `ThmOne.lean` verbatim except for the type of `H` (they read the optimizer only through `Gs`); alpha = 1/2 uses
   `stream_half`, stated for `PNCore`, with `pnHalf_of_sym`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.ThmHalfSym
import TensorEngine.Proofs.TrainedStack.Muon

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

set_option linter.unusedVariables false in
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
    rw [e]
    exact (ms_rmsnorm_change _ _ heps _ _).trans
      (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (by norm_num) heps.le) (ms_nonneg _ _))
  | 9, _ =>
    show ChangeR A r (M.q E Lb 9) (PreNorm.width (-1/2), some one, none, some one, some one)
    have hdf3 : ∀ N ω, ms (n N) (M.df (Lb N) N ω 3) ≤ 4 / M.eps * ms (n N) (M.ss N ω (Lb N)) := fun N ω => by
      have e : M.df (Lb N) N ω 3 = fun i => Ops.rmsnorm M.eps (fun j => M.xs N ω (Lb N) j + M.ss N ω (Lb N) j) i
          - Ops.rmsnorm M.eps (M.xs N ω (Lb N)) i := by
        funext i; simp [PNNet.df, normChg, inGrown]
      rw [e]
      exact (ms_rmsnorm_change _ _ heps _ _).trans
        (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (by norm_num) heps.le) (ms_nonneg _ _))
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

set_option linter.unusedVariables false in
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
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_half hr H G huS0 (pnHalf_of_sym Hs H.hX H.heps G) hk hLU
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
