/- alpha = 1: the engine's exponents bound the trained pre-norm stack with NO orthogonality hypothesis. The stream's
   change is bounded pointwise on the operator-norm event by the coherent Gronwall bound
   (4 ms s_0 + 4 k² L² (U0 + U1)) exp(4 k² L² G), uniform in L because k² L² = O(1) (the branch multiplier depth^-1),
   and the base-point stream by the coherent depth sum. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Core

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

theorem UB.exp_of {c : ℝ → ℝ} (h : UB c 0) : UB (fun N => Real.exp (c N)) 0 := by
  obtain ⟨C, hC, h⟩ := h
  refine ⟨Real.exp C, (Real.exp_pos _).le, fun N hN => ?_⟩
  rw [Real.rpow_zero, mul_one]
  exact Real.exp_le_exp.2 (by simpa using h N hN)

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

omit [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] in
/-- The stream's change at its start: ms s_0 ≤ 9 sE Cx (the embedding's step on the input). -/
theorem ss0_bound {N : ℝ} {ω : Ω N} {gE sE tE Cx : ℝ}
    (g : Gains (M.We.kf N) (M.We.W0' N ω) (M.We.G N ω) (M.We.ΔW N ω) gE sE tE) (hx : ms (d0 N) (M.X0 N ω) ≤ Cx) :
    ms (n N) (M.ss N ω 0) ≤ 9 * (sE * Cx) := by
  have h := (ms_linChg_le _ _ _ _ (M.X0 N ω) (fun _ _ => 0) _ _ _ g.g0 g.gs g.gt).1
  simp only [ms_zero', mul_zero, add_zero] at h
  have hp : propSum (M.demb N ω) = fun _ => 0 := by funext i; simp [propSum, M.demb_two, M.demb_three]
  have h3 := ms_add3 (n N) (M.demb N ω 0) (M.demb N ω 1) (propSum (M.demb N ω))
  rw [M.demb_one, hp, ms_zero'] at h3
  have e : M.ss N ω 0 = fun i => M.demb N ω 0 i + M.demb N ω 1 i + propSum (M.demb N ω) i := rfl
  rw [M.demb_one, hp] at e
  rw [e]
  have := mul_le_mul_of_nonneg_left hx g.ns
  have h' : ms (n N) (M.demb N ω 0) ≤ 3 * (sE * Cx) := h.trans (by linarith)
  linarith

end PNNet

/-- **alpha = 1, the stream controls.** -/
theorem stream_one {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {mu kexp : Exp} {uS : ℝ}
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (hr : ∀ a, 0 ≤ r a) (H : PNBase M Lb E A r mu kexp)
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

/-- **alpha = 1: the engine's exponents bound the trained pre-norm stack, no orthogonality.** For every network of
    the shape whose hypotheses `PNBase` hold with the engine's alpha = 1 scales (blocks' learning rate width^-1,
    branch multiplier depth^-1): every tensor's and channel change's truncated expected mean square (the
    representative block: averaged over the L blocks) is at most a constant times N^(2 e) for the exponent e the
    kernel computes (`PreNorm.vals`). -/
theorem prenorm_trained_one (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r (PreNorm.width (-1)) (PreNorm.depth (-1))) :
    ∀ i (hi : i < PreNorm.vals.length), ChangeR A r (M.q E Lb i) PreNorm.vals[i] := by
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
  rw [vals_eq]
  exact core_bounds hr H G (by rw [val_one]; ring) le_rfl hS hX hSc hXc _

end TensorEngine.Rules.TrainedDeep
