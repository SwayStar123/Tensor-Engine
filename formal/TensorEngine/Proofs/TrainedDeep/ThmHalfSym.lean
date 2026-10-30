/- alpha = 1/2 with the SIGN SYMMETRY of the blocks' second init matrices in place of HORTH and HDEPTH: the stream controls
   (`stream_half_sym`), the engine's exponents (`prenorm_trained_half_sym`), its Gaussian natural form and the uniform
   stream bound. The recursion of `stream_half` closes through `agg_bound_at` (Sym.lean): the depth sum of the propagated
   changes is at most GP = 2 (gB + L tB) 3 (gA + tA) (4/eps) times the sum of the stream-change mean squares it reads, so the
   expected change obeys a_j <= A0 + 4 k² GP Σ_(l<j) a_l, which closes with k² L GP = O(1). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Gauss
import TensorEngine.Proofs.TrainedDeep.Sym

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

/-- The alpha = 1/2 hypotheses with the sign symmetry: the matrices' measurability, the event's, and for every block
    the sign symmetry of its second init matrix (`BSym`). HORTH and HDEPTH are consequences. -/
structure PNHalfS (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop where
  meas : PNMeas M
  hEm : ∀ N, MeasurableSet (E N)
  sym : ∀ N, ∀ l < Lb N, BSym M E N l

/-- HORTH, derived. -/
theorem horth_gen {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} (Hs : PNHalfS M Lb E) (N : ℝ) {l : ℕ}
    (hl : l < Lb N) : ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0 := by
  obtain ⟨τ, hτ⟩ := Hs.sym N l hl
  exact horth_of_sym hτ

/-- **alpha = 1/2, the stream controls**, from the sign symmetry. -/
theorem stream_half_sym (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {mu kexp : Exp}
    {uS : ℝ} {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (H : PNBase M Lb E A r mu kexp)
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


/-- **alpha = 1/2: the engine's exponents bound the trained pre-norm stack under the sign symmetry** (no HDEPTH, no
    HORTH): for every network of the shape whose base hypotheses `PNBase` hold with the engine's alpha = 1/2 scales and
    whose histories are invariant under the sign flip of each block's second init matrix (`PNHalfS`), every tensor's and
    channel change's truncated expected mean square is at most a constant times N^(2 e) for the exponent e the kernel
    computes (`PreNorm.valsHalf`). -/
theorem prenorm_trained_half_sym (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (Hs : PNHalfS M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] := by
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
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_half_sym hr H G huS0 Hs hk hLU
  rw [valsHalf_eq]
  exact core_bounds hr H G rfl huS0 hS hX hSc hXc _

/-- **alpha = 1/2, Gaussian init, sign-symmetric history** (natural form). -/
theorem prenorm_trained_half_sym_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r muHalf (PreNorm.depth (-1/2)))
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
  ⟨prenorm_trained_half_sym hr ⟨H0, pnHop_of_gauss hg⟩ ⟨hmeas, measurableSet_pnEvent hme hma hmb hmo, hsym⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

end TensorEngine.Rules.TrainedDeep
