/- The engine's values bound every tensor and channel change of the trained pre-norm stack, given the gains (`Gs`), a
   bound S of the stream's change that controls everything read from it (`StreamCtrl`) and a bound of the base-point
   stream. Both alphas share this: alpha = 1 supplies S from the pointwise coherent Gronwall bound, alpha = 1/2 from the
   expected one under the depth-sum hypothesis. `valsOf own sp` is the evaluator's output with the blocks' own (shared,
   local, grown-map) change scale `own` and the stream's init-map change scale `sp` (`PreNorm.vals = valsOf one
   (depth (-1/2))`, `PreNorm.valsHalf = valsOf (depth (-1/2)) one`); the stream's whole change is read through the
   grown maps, so its prop quantity is zero and every `sp` is met. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.Link4Claims
import TensorEngine.Proofs.TrainedDeep.GainsRay
import TensorEngine.Proofs.TrainedDeep.ModelBasic
import TensorEngine.Proofs.TrainedDeep.Stream

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

/-- The evaluator's output for the stack, with the blocks' own change scale `own` and the stream's prop scale `sp`. -/
def valsOf (own sp : Exp) : List ChangeVal :=
  [(one, none, none, none, none), (one, some one, none, none, none), (one, none, none, some sp, some one),
   (one, none, none, some sp, some one), (one, some own, none, some one, some own),
   (one, some own, none, some one, some own), (one, some own, some own, some one, some own),
   (one, none, none, some sp, some one), (one, none, none, some sp, some one),
   (PreNorm.width (-1/2), some one, none, some one, some one)]

theorem vals_eq : PreNorm.vals = valsOf one (PreNorm.depth (-1/2)) := rfl
theorem valsHalf_eq : PreNorm.valsHalf = valsOf (PreNorm.depth (-1/2)) one := rfl

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

/-- S controls the stream's change: any quantity bounded on E by c ms(s_l) (l ≤ L) has truncated expectation at
    most c S. -/
def StreamCtrl (M : PNNet Ω d0 n m d3) (E : ∀ N, Set (Ω N)) (Lb : ℝ → ℕ) (S : ℝ → ℝ) : Prop :=
  ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N, ∀ (k : ℕ) (Y : Ω N → Fin k → ℝ) (c : ℝ), 0 ≤ c →
    (∀ ω ∈ E N, ms k (Y ω) ≤ c * ms (n N) (M.ss N ω l)) → ∫ ω, (E N).indicator (fun ω => ms k (Y ω)) ω ≤ c * S N

/-! ### exact zeros -/

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

theorem demb_one (N : ℝ) (ω : Ω N) : M.demb N ω 1 = fun _ => 0 := by
  funext i; simp [demb, chgAt, linChg, linear_zero_vec]

theorem demb_two (N : ℝ) (ω : Ω N) : M.demb N ω 2 = fun _ => 0 := by
  funext i; simp [demb, chgAt, linChg, linear_zero_vec]

theorem demb_three (N : ℝ) (ω : Ω N) : M.demb N ω 3 = fun _ => 0 := by
  funext i; simp [demb, chgAt, linChg, linear_zero_vec]

theorem du_zero (N : ℝ) (ω : Ω N) (l : ℕ) : M.du N ω l 0 = fun _ => 0 := normChg_ne _ _ _ (by decide)
theorem du_one (N : ℝ) (ω : Ω N) (l : ℕ) : M.du N ω l 1 = fun _ => 0 := normChg_ne _ _ _ (by decide)
theorem du_two (N : ℝ) (ω : Ω N) (l : ℕ) : M.du N ω l 2 = fun _ => 0 := normChg_ne _ _ _ (by decide)

theorem da_one (N : ℝ) (ω : Ω N) (l : ℕ) : M.da N ω l 1 = fun _ => 0 := by
  funext i
  simp only [da, bda, chgAt, linChg]
  rw [show M.bdu N (M.xs N ω l) (M.ss N ω l) 1 = fun _ => 0 from M.du_one N ω l,
    show M.bdu N (M.xs N ω l) (M.ss N ω l) 0 = fun _ => 0 from M.du_zero N ω l]
  simp [linear_zero_vec]

theorem dh_one (N : ℝ) (ω : Ω N) (l : ℕ) : M.dh N ω l 1 = fun _ => 0 :=
  reluChg_zero _ _ 1 (M.da_one N ω l)

theorem df_zero (L : ℕ) (N : ℝ) (ω : Ω N) : M.df L N ω 0 = fun _ => 0 := normChg_ne _ _ _ (by decide)
theorem df_one (L : ℕ) (N : ℝ) (ω : Ω N) : M.df L N ω 1 = fun _ => 0 := normChg_ne _ _ _ (by decide)
theorem df_two (L : ℕ) (N : ℝ) (ω : Ω N) : M.df L N ω 2 = fun _ => 0 := normChg_ne _ _ _ (by decide)

theorem dy_one (L : ℕ) (N : ℝ) (ω : Ω N) : M.dy L N ω 1 = fun _ => 0 := by
  funext i
  simp only [dy, chgAt, linChg]
  rw [M.df_one L N ω, M.df_zero L N ω]
  simp [linear_zero_vec]

end PNNet

/-! ### helpers -/

variable {A : Finset String} {r : String → ℝ}

theorem upper_of_bound {q B : ℝ → ℝ} {e : Exp} (hB : UB B (2 * val A r e)) (h : ∀ N : ℝ, 1 ≤ N → q N ≤ B N) :
    Upper A r q e :=
  upper_of_ub (hB.of_le h) rfl

theorem ub_one {B : ℝ → ℝ} (h : UB B 0) : UB B (2 * val A r one) := by rw [val_one, mul_zero]; exact h

theorem avgT_le_of {n' : ℝ → ℕ} (E : ∀ N, Set (Ω N)) (Lb : ℝ → ℕ) (X : ∀ N, Ω N → ℕ → Fin (n' N) → ℝ) (N B : ℝ)
    (hL : 0 < Lb N) (h : ∀ l < Lb N, ∫ ω, (E N).indicator (fun ω => ms (n' N) (X N ω l)) ω ≤ B) :
    avgT E Lb X N ≤ B := by
  unfold avgT
  have hLr : (0 : ℝ) < Lb N := by exact_mod_cast hL
  rw [div_le_iff₀ hLr]
  calc ∑ l ∈ range (Lb N), ∫ ω, (E N).indicator (fun ω => ms (n' N) (X N ω l)) ω
      ≤ ∑ _l ∈ range (Lb N), B := Finset.sum_le_sum fun l hl => h l (Finset.mem_range.1 hl)
    _ = B * Lb N := by simp [mul_comm]

/-! ### the core theorem -/

section Core

variable {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {mu kexp own : Exp} {uS : ℝ}
  {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} {S Xs : ℝ → ℝ}

theorem S_nonneg (H : PNBase M Lb E A r mu kexp) (hSc : StreamCtrl M E Lb S) {N : ℝ} (hN : 1 ≤ N) : 0 ≤ S N := by
  have h := hSc N hN 0 (Nat.zero_le _) (n N) (fun ω => M.ss N ω 0) 1 zero_le_one (fun ω _ => by rw [one_mul])
  rw [one_mul] at h
  exact le_trans (integral_nonneg fun ω => Set.indicator_nonneg (fun ω _ => ms_nonneg _ _) ω) h

/-- A product UB from two UBs of nonneg functions, then exponent monotonicity. -/
theorem ub_prod {q1 q2 : ℝ → ℝ} {v1 v2 w : ℝ} (h1 : UB q1 v1) (h2 : UB q2 v2) (n1 : ∀ N, 0 ≤ q1 N)
    (n2 : ∀ N : ℝ, 1 ≤ N → 0 ≤ q2 N) (hw : v1 + v2 ≤ w) : UB (fun N => q1 N * q2 N) w :=
  (UB.mul h1 h2 (fun N _ => n1 N) n2).mono hw

theorem core_bounds (hr : ∀ a, 0 ≤ r a) (H : PNBase M Lb E A r mu kexp)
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
  have hS0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ S N := fun N hN => S_nonneg H hSc hN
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
end Core

end TensorEngine.Rules.TrainedDeep
