/- alpha = 1/2: the engine's exponents bound the trained pre-norm stack under ONE extra hypothesis on the trained network,
   the depth sums of the blocks' changes through their INIT maps (channel prop, which the engine reads independently
   over depth), times k², are at most κ times the sum of their mean squares times k² plus an O(1) slack R (ratio form
   R = 0: aggregate cross terms ≤ (κ - 1) × diagonal; additive form κ = 0), plus the base point's forward orthogonality of each block's
   branch to the stream it is added to (true at initialisation: the sign symmetry of the block's last init matrix). The
   changes through the GROWN maps (channel prop_grown, read coherently) are summed coherently. The expected change
   recursion a_j ≤ A0 + 8 R + 8 k² (κ G_P + L G_G) Σ_{l<j} a_l closes with k² = O(1/L) and L G_G = O(1). Without the depth-sum
   hypothesis only the coherent bound holds, whose Gronwall factor exp(O(k² L² G_P)) = exp(O(L)) is not uniform in
   depth (`prenorm_prop_alpha`: the engine's coherent prop reading has no stable alpha = 1/2 parameterization). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.NormLip
import TensorEngine.Proofs.TrainedDeep.HypCore
import TensorEngine.Proofs.TrainedDeep.Meas
import TensorEngine.Proofs.TrainedDeep.ThmOne

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

theorem abs_crossN_le {n : ℕ} (u w : Fin n → ℝ) : |crossN u w| ≤ ms n u + ms n w := by
  have h := dot_div_sq_le n u w
  have hu := ms_nonneg n u
  have hw := ms_nonneg n w
  have : crossN u w ^ 2 ≤ (ms n u + ms n w) ^ 2 := by
    unfold crossN; simp only [ms] at *; nlinarith
  exact abs_le_of_sq_le_sq' this (by positivity) |> fun h => abs_le.2 h

/-- An indicator of an a.e.-strongly measurable function bounded on the (measurable) event is integrable. -/
theorem integrable_ind {α : Type} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)] {E : Set α}
    (hE : MeasurableSet E) {f : α → ℝ} (hf : AEStronglyMeasurable f volume) (B : ℝ) (hB : 0 ≤ B)
    (h : ∀ ω ∈ E, |f ω| ≤ B) : Integrable (E.indicator f) :=
  (integrable_const B).mono' (hf.indicator hE) (ae_of_all _ fun ω => by
    by_cases hω : ω ∈ E
    · rw [Set.indicator_of_mem hω, Real.norm_eq_abs]; exact h ω hω
    · rw [Set.indicator_of_notMem hω, norm_zero]; exact hB)

theorem aesm_ms {α : Type} [MeasureSpace α] {k : ℕ} {Y : α → Fin k → ℝ} (h : AEStronglyMeasurable Y volume) :
    AEStronglyMeasurable (fun ω => ms k (Y ω)) volume :=
  cont_ms.comp_aestronglyMeasurable h

/-- HDEPTH, the depth-sum hypothesis on the trained network: the depth sums of the blocks' changes through their init
    maps (the prop channel, which the engine reads independently over depth), scaled by the branch multiplier k², are at
    most κ times the sum of their scaled mean squares plus an O(1) slack R (ratio form: R = 0, `PNHDepth.of_ratio`;
    additive form: κ = 0). -/
def PNHDepth (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop :=
  ∃ κ : ℝ, 0 ≤ κ ∧ ∃ R : ℝ → ℝ, (∀ N, 0 ≤ R N) ∧ UB R 0 ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
    M.kres N ^ 2 * ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω
      ≤ κ * (M.kres N ^ 2 * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω) + R N

/-- The ratio form (aggregate cross terms at most (κ - 1) times the diagonal) gives HDEPTH with R = 0. -/
theorem PNHDepth.of_ratio {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} (h : ∃ κ : ℝ, 0 ≤ κ ∧
    ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω
        ≤ κ * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω) : PNHDepth M Lb E := by
  obtain ⟨κ, hκ, h⟩ := h
  refine ⟨κ, hκ, fun _ => 0, fun _ => le_rfl, UB.const 0 le_rfl, fun N hN j hj => ?_⟩
  have := mul_le_mul_of_nonneg_left (h N hN j hj) (sq_nonneg (M.kres N))
  linarith

/-- HDEPTH's additive form (κ = 0): the scaled depth prefix sums of the blocks' prop changes are O(1). -/
def PNHDepthAdd (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop :=
  ∃ R : ℝ → ℝ, (∀ N, 0 ≤ R N) ∧ UB R 0 ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
    M.kres N ^ 2 * ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω ≤ R N

theorem PNHDepthAdd.toHDepth {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} (h : PNHDepthAdd M Lb E) :
    PNHDepth M Lb E := by
  obtain ⟨R, hR, hU, h⟩ := h
  exact ⟨0, le_rfl, R, hR, hU, fun N hN j hj => by simpa only [zero_mul, zero_add] using h N hN j hj⟩

/-- The alpha = 1/2 hypotheses on top of `PNBase`, without the measurability of the event: the measurability of the
    network's matrices and input, the base point's forward orthogonality, and the depth-sum hypothesis. -/
structure PNHalf0 (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop where
  meas : PNMeas M
  /-- Base point (initialisation): each block's branch is orthogonal on E to the stream it is added to. -/
  horth : ∀ N, ∀ l < Lb N, ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0
  /-- Trained network: HDEPTH. -/
  hdepth : PNHDepth M Lb E

/-- The alpha = 1/2 hypotheses on top of `PNBase`. -/
structure PNHalf (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop extends PNHalf0 M Lb E where
  hEm : ∀ N, MeasurableSet (E N)

/-- **alpha = 1/2, the stream controls**, under the depth-sum hypothesis. -/
theorem stream_half (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {kexp : Exp}
    {uS : ℝ} {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (H : PNCore M Lb E A r kexp)
    (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) (huS0 : uS ≤ 0) (Hh : PNHalf M Lb E)
    (hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0)
    (hLU : UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0) :
    ∃ S Xs : ℝ → ℝ, UB S 0 ∧ UB Xs 0 ∧ StreamCtrl M E Lb S ∧
      ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N, EQT E (fun N ω => M.xs N ω l) N ≤ Xs N := by
  obtain ⟨Cx0, hCx0⟩ := H.hX
  set Cx := max Cx0 0
  have hCx : ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx := fun N ω => (hCx0 N ω).trans (le_max_left _ _)
  have hCxn : 0 ≤ Cx := le_max_right _ _
  have heps := H.heps
  obtain ⟨κ, hκ, R, hR0, hRub, hdep⟩ := Hh.hdepth
  set U0 := fun N => blkU0 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set U1 := fun N => blkU1 (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set GG := fun N => blkG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set GP := fun N => blkGP M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  set GR := fun N => blkGG M.eps (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  have nU0 : ∀ N, 0 ≤ U0 N := fun N => by
    simp only [U0]; unfold blkU0; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nU1 : ∀ N, 0 ≤ U1 N := fun N => by
    simp only [U1]; unfold blkU1; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nG : ∀ N, 0 ≤ GG N := fun N => by
    simp only [GG]; unfold blkG; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nGP : ∀ N, 0 ≤ GP N := fun N => by
    simp only [GP]; unfold blkGP; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  have nGR : ∀ N, 0 ≤ GR N := fun N => by
    simp only [GR]; unfold blkGG; obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity
  set kk := fun N => M.kres N ^ 2
  have nkk : ∀ N, 0 ≤ kk N := fun N => sq_nonneg _
  set A0 := fun N => 4 * (9 * (sE N * Cx)) + 4 * (kk N * ((Lb N : ℝ) ^ 2 * (U0 N + U1 N)))
  have nA0 : ∀ N, 0 ≤ A0 N := fun N =>
    add_nonneg (mul_nonneg (by norm_num) (mul_nonneg (by norm_num) (mul_nonneg (G.nE N).2.1 hCxn)))
      (mul_nonneg (by norm_num) (mul_nonneg (nkk N) (mul_nonneg (by positivity) (add_nonneg (nU0 N) (nU1 N)))))
  -- the recursion's rate: the init maps' parts read with HDEPTH, the grown parts coherently
  set cR := fun N => 8 * kk N * (κ * GP N + (Lb N : ℝ) * GR N)
  have ncR : ∀ N, 0 ≤ cR N := fun N => by
    have := nkk N; have := nGP N; have := nGR N; have : (0 : ℝ) ≤ Lb N := Nat.cast_nonneg _; simp only [cR]; positivity
  -- HDEPTH's slack enters the recursion's constant term
  set A1 := fun N => A0 N + 8 * R N
  have nA1 : ∀ N, 0 ≤ A1 N := fun N => add_nonneg (nA0 N) (mul_nonneg (by norm_num) (hR0 N))
  set S := fun N => A1 N * Real.exp ((Lb N : ℝ) * cR N)
  -- the expected change recursion at one width
  have key : ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N, Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω j)) ∧
      ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω ≤ S N := by
    intro N hN
    have hLpos : (0 : ℝ) < Lb N := by exact_mod_cast (H.pos N).2.2.2.2
    set L := Lb N
    have hg := fun ω (hω : ω ∈ E N) l (hl : l < L) => G.gb N ω hω l hl
    have hdb : ∀ ω ∈ E N, ∀ l < L, ms (n N) (M.db N ω l 2) ≤ GP N * ms (n N) (M.ss N ω l) ∧
        ms (n N) (M.db N ω l 3) ≤ GR N * ms (n N) (M.ss N ω l) := fun ω hω l hl => by
      obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, h2, h3⟩ := M.blk_at heps (hg ω hω l hl)
      exact ⟨h2, h3⟩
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
    -- the depth sum of a channel's block changes, coherently: ms Σ_(l<j) y_l ≤ L Σ_(l<j) ms y_l
    have coh : ∀ (y : ℕ → Fin (n N) → ℝ) (j : ℕ), j ≤ L →
        ms (n N) (fun i => ∑ l ∈ range j, y l i) ≤ L * ∑ l ∈ range j, ms (n N) (y l) := fun y j hj => by
      have h1 := ms_sum_range_le (n N) j y
      have h0 : 0 ≤ ∑ l ∈ range j, ms (n N) (y l) := Finset.sum_nonneg fun _ _ => ms_nonneg _ _
      exact h1.trans (mul_le_mul_of_nonneg_right (by exact_mod_cast hj) h0)
    have p2 : ∀ ω ∈ E N, ∀ j ≤ L, ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i) ≤ L * (L * (GP N * Bpt)) := by
      intro ω hω j hj
      refine (coh (fun l => M.db N ω l 2) j hj).trans (mul_le_mul_of_nonneg_left ?_ hLpos.le)
      calc _ ≤ ∑ _l ∈ range j, GP N * Bpt := Finset.sum_le_sum fun l hl => by
            have hl' : l < L := by have := Finset.mem_range.1 hl; omega
            exact (hdb ω hω l hl').1.trans (mul_le_mul_of_nonneg_left (p1 ω hω l hl'.le) (nGP N))
        _ = j * (GP N * Bpt) := by simp
        _ ≤ L * (GP N * Bpt) := mul_le_mul_of_nonneg_right (by exact_mod_cast hj) (mul_nonneg (nGP N) nBpt)
    have p3 : ∀ ω ∈ E N, ∀ j ≤ L, ms (n N) (M.ss N ω j)
        ≤ A0 N + 8 * kk N * ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)
          + 8 * kk N * (L * GR N) * ∑ l ∈ range j, ms (n N) (M.ss N ω l) := by
      intro ω hω j hj
      have hjL : (j : ℝ) ≤ L := by exact_mod_cast hj
      have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg _
      have hb : ∀ l ∈ range j, l < L := fun l hl => by have := Finset.mem_range.1 hl; omega
      have hS : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 0 i) ≤ (L : ℝ) ^ 2 * U0 N := by
        have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 0) ≤ j * U0 N := by
          calc _ ≤ ∑ _l ∈ range j, U0 N :=
                Finset.sum_le_sum fun l hl => (M.db_bounds heps (hg ω hω l (hb l hl))).1
            _ = _ := by simp
        have := nU0 N
        calc _ ≤ (L : ℝ) * (j * U0 N) := (coh _ j hj).trans (mul_le_mul_of_nonneg_left h2 hLpos.le)
          _ ≤ (L : ℝ) * (L * U0 N) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hjL (nU0 N)) hLpos.le
          _ = (L : ℝ) ^ 2 * U0 N := by ring
      have hLc : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 1 i) ≤ (L : ℝ) ^ 2 * U1 N := by
        have h2 : ∑ l ∈ range j, ms (n N) (M.db N ω l 1) ≤ j * U1 N := by
          calc _ ≤ ∑ _l ∈ range j, U1 N :=
                Finset.sum_le_sum fun l hl => (M.db_bounds heps (hg ω hω l (hb l hl))).2.1
            _ = _ := by simp
        have := nU1 N
        calc _ ≤ (L : ℝ) * (j * U1 N) := (coh _ j hj).trans (mul_le_mul_of_nonneg_left h2 hLpos.le)
          _ ≤ (L : ℝ) * (L * U1 N) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hjL (nU1 N)) hLpos.le
          _ = (L : ℝ) ^ 2 * U1 N := by ring
      -- the propagated sum splits into the init maps' and the grown parts' sums
      have hP : ms (n N) (fun i => ∑ l ∈ range j, propSum (M.db N ω l) i)
          ≤ 2 * ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)
            + 2 * (L * (GR N * ∑ l ∈ range j, ms (n N) (M.ss N ω l))) := by
        have e : (fun i => ∑ l ∈ range j, propSum (M.db N ω l) i)
            = fun i => (∑ l ∈ range j, M.db N ω l 2 i) + ∑ l ∈ range j, M.db N ω l 3 i := by
          funext i; simp only [propSum, Finset.sum_add_distrib]
        rw [e]
        have h3 : ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 3 i)
            ≤ L * (GR N * ∑ l ∈ range j, ms (n N) (M.ss N ω l)) := by
          refine (coh (fun l => M.db N ω l 3) j hj).trans (mul_le_mul_of_nonneg_left ?_ hLpos.le)
          rw [Finset.mul_sum]
          exact Finset.sum_le_sum fun l hl => (hdb ω hω l (hb l hl)).2
        have := ms_add2 (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i) (fun i => ∑ l ∈ range j, M.db N ω l 3 i)
        linarith
      have hsplit := M.ss_split N ω j
      have h0 := M.ss0_bound (G.ge N ω hω) (hCx N ω)
      have hk := nkk N
      have e1 := mul_le_mul_of_nonneg_left hS hk
      have e2 := mul_le_mul_of_nonneg_left hLc hk
      have e3 := mul_le_mul_of_nonneg_left hP hk
      simp only [A0, kk] at *
      nlinarith
    -- integrability
    have iss : ∀ j ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (M.ss N ω j)) := fun j hj =>
      integrable_ind (Hh.hEm N) (aesm_ms (M.aesm_ss Hh.meas heps N j)) Bpt nBpt fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]; exact p1 ω hω j hj
    have isum : ∀ j ≤ L, Integrable ((E N).indicator fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) :=
      fun j hj => by
        have hm : AEStronglyMeasurable (fun ω => fun i => ∑ l ∈ range j, M.db N ω l 2 i) volume := by
          have := Finset.aestronglyMeasurable_sum (range j) (f := fun l ω => M.db N ω l 2)
            (fun l _ => (continuous_apply (2 : Fin 4)).comp_aestronglyMeasurable (M.aesm_db Hh.meas heps N l))
          refine this.congr (ae_of_all _ fun ω => ?_)
          funext i; simp [Finset.sum_apply]
        exact integrable_ind (Hh.hEm N) (aesm_ms hm) ((L : ℝ) * (L * (GP N * Bpt)))
          (mul_nonneg hLpos.le (mul_nonneg hLpos.le (mul_nonneg (nGP N) nBpt))) fun ω hω => by
          rw [abs_of_nonneg (ms_nonneg _ _)]; exact p2 ω hω j hj
    -- the recursion
    have hrec : ∀ j ≤ L, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω
        ≤ A1 N + cR N * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
      intro j hj
      have isS : Integrable (fun ω => ∑ l ∈ range j, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω) :=
        integrable_finset_sum _ fun l hl => iss l (by have := Finset.mem_range.1 hl; omega)
      have step1 : ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω
          ≤ ∫ ω, (A0 N + 8 * kk N * (E N).indicator
              (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω
            + 8 * kk N * (L * GR N) * ∑ l ∈ range j, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω) := by
        refine integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
          (((integrable_const _).add ((isum j hj).const_mul _)).add (isS.const_mul _)) (ae_of_all _ fun ω => ?_)
        by_cases hω : ω ∈ E N
        · simp only [Set.indicator_of_mem hω]; exact p3 ω hω j hj
        · simp only [Set.indicator_of_notMem hω]
          have := nA0 N; have := nkk N; have := nGR N
          have : 0 ≤ ∑ l ∈ range j, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω :=
            Finset.sum_nonneg fun l _ => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω
          have : (0 : ℝ) ≤ L := hLpos.le
          positivity
      have i1 : Integrable (fun ω => A0 N + 8 * kk N * (E N).indicator
          (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.db N ω l 2 i)) ω) :=
        (integrable_const _).add ((isum j hj).const_mul _)
      have i2 : Integrable (fun ω => 8 * kk N * (L * GR N) *
          ∑ l ∈ range j, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω) := isS.const_mul _
      rw [integral_add i1 i2,
        integral_add (integrable_const _) ((isum j hj).const_mul _), integral_const_mul, integral_const_mul,
        integral_const, probReal_univ, one_smul,
        integral_finset_sum _ fun l hl => iss l (by have := Finset.mem_range.1 hl; omega)] at step1
      have step2 := hdep N hN j hj
      have step3 : ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.db N ω l 2)) ω
          ≤ GP N * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun l hl => ?_
        have hl' : l < L := by have := Finset.mem_range.1 hl; omega
        rw [← integral_const_mul]
        refine integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
          ((iss l hl'.le).const_mul _) (ae_of_all _ fun ω => ?_)
        by_cases hω : ω ∈ E N
        · simp only [Set.indicator_of_mem hω]; exact (hdb ω hω l hl').1
        · simp only [Set.indicator_of_notMem hω, mul_zero]; exact le_rfl
      have hdb2 := step2.trans (add_le_add (mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left step3 (nkk N)) hκ) (le_refl (R N)))
      calc _ ≤ _ := step1
        _ ≤ A1 N + 8 * kk N * (κ * (GP N * ∑ l ∈ range j,
              ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω))
            + 8 * kk N * (L * GR N) * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω l)) ω := by
            simp only [A1]
            nlinarith [hdb2]
        _ = _ := by simp only [cR]; ring
    have gw := gronwall_sum (a := fun j => ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ss N ω j)) ω)
      (ncR N) L hrec
    intro j hj
    refine ⟨iss j hj, ?_⟩
    calc _ ≤ A1 N * (1 + cR N) ^ j := gw j hj
      _ ≤ A1 N * Real.exp ((L : ℝ) * cR N) := by
          refine mul_le_mul_of_nonneg_left ?_ (nA1 N)
          have h := one_add_pow_le_exp (mul_nonneg hLpos.le (ncR N)) hLpos (j := j) (by exact_mod_cast hj)
          rwa [mul_div_cancel_left₀ _ hLpos.ne'] at h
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
    have hAt : UB (fun N => gA N + tA N) 0 := UB.add G.uA.1 (G.uA.2.2.mono huS0)
    have nAt : ∀ N : ℝ, 1 ≤ N → 0 ≤ gA N + tA N := fun N _ => add_nonneg (G.nA N).1 (G.nA N).2.2
    have c0 : (0 : ℝ) ≤ 3 * 3 * (4 / M.eps) := by positivity
    have hGP : UB GP 0 := by
      have a := ub_prod (w := 0) G.uB.1 hAt (fun N => (G.nB N).1) nAt (by norm_num)
      refine (UB.const_mul (3 * 3 * (4 / M.eps)) c0 a).of_le fun N _ => ?_
      simp only [GP]; unfold blkGP; exact le_of_eq (by ring)
    have hLtB : UB (fun N => (Lb N : ℝ) * tB N) 0 := hLU.of_le fun N _ => by
      obtain ⟨a1, a2, a3⟩ := G.nA N
      obtain ⟨b1, b2, b3⟩ := G.nB N
      have h0 : (0 : ℝ) ≤ Lb N := Nat.cast_nonneg _
      nlinarith [mul_nonneg h0 a2, mul_nonneg h0 a3, mul_nonneg h0 b2]
    have hLGR : UB (fun N => (Lb N : ℝ) * GR N) 0 := by
      have a := ub_prod (w := 0) hLtB hAt (fun N => mul_nonneg (Nat.cast_nonneg _) (G.nB N).2.2) nAt (by norm_num)
      refine (UB.const_mul (3 * 3 * (4 / M.eps)) c0 a).of_le fun N _ => ?_
      simp only [GR]; unfold blkGG; exact le_of_eq (by ring)
    have hA0 : UB A0 0 := by
      refine UB.add (UB.const_mul 4 (by norm_num) (UB.const_mul 9 (by norm_num)
        (ub_prod (w := 0) G.uE.2.1 (UB.const Cx le_rfl) (fun N => (G.nE N).2.1) (fun _ _ => hCxn) (by norm_num))))
        (UB.const_mul 4 (by norm_num) ?_)
      refine (ub_prod (w := 0) hk hLU' (fun N => by positivity)
        (fun N _ => mul_nonneg (Nat.cast_nonneg _) (add_nonneg (nU0 N) (nU1 N))) (by norm_num)).of_le fun N _ => ?_
      simp only [kk]; exact le_of_eq (by ring)
    have hex : UB (fun N => Real.exp ((Lb N : ℝ) * cR N)) 0 := by
      have a := ub_prod (w := 0) hk (UB.add (UB.const_mul κ hκ hGP) hLGR) (fun N => by positivity)
        (fun N _ => add_nonneg (mul_nonneg hκ (nGP N)) (mul_nonneg (Nat.cast_nonneg _) (nGR N))) (by norm_num)
      refine UB.exp_of ((UB.const_mul 8 (by norm_num) a).of_le fun N _ => ?_)
      simp only [cR, kk]; exact le_of_eq (by ring)
    exact ub_prod (w := 0) (hA0.add (UB.const_mul 8 (by norm_num) hRub)) hex nA1 (fun N _ => (Real.exp_pos _).le)
      (by norm_num)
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
      integrable_ind (Hh.hEm N) (aesm_ms (M.aesm_xs Hh.meas heps N l)) Bx nBx fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]; exact hx ω hω l hl
    have ibs : ∀ l < L, Integrable ((E N).indicator fun ω => ms (n N) (M.b N ω l)) := fun l hl =>
      integrable_ind (Hh.hEm N) (aesm_ms (M.aesm_b Hh.meas heps N l)) _ hgb fun ω hω => by
        rw [abs_of_nonneg (ms_nonneg _ _)]; exact hb ω hω l hl
    have hcont : Continuous fun p : (Fin (n N) → ℝ) × (Fin (n N) → ℝ) => crossN p.1 p.2 := by
      unfold crossN; fun_prop
    have ics : ∀ l < L, Integrable ((E N).indicator fun ω => crossN (M.xs N ω l) (M.b N ω l)) := fun l hl =>
      integrable_ind (Hh.hEm N) (hcont.comp_aestronglyMeasurable
        ((M.aesm_xs Hh.meas heps N l).prodMk (M.aesm_b Hh.meas heps N l))) (Bx + gB N * gA N)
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
        rw [hint, Hh.horth N j hjL]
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

/-- The blocks' learning-rate scale at alpha = 1/2 (`PreNorm.opsHalf`): depth^-1/2 width^-1. -/
def muHalf : Exp := [("depth", -1/2), ("width", -1)]

/-- The layers' gains on the event at the alpha = 1/2 scales (`gs_of_base`), with the stream exponent ≤ 0,
    k² L = O(1) and L (sA + tA + sB + tB) = O(1). -/
theorem half_gains (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) :
    ∃ gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ,
      Gs M Lb E (2 * val A r (PreNorm.depth (-1/2))) gE sE tE gA sA tA gB sB tB gO sO tO ∧
      2 * val A r (PreNorm.depth (-1/2)) ≤ 0 ∧ UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0 ∧
      UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0 := by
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
  exact ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G, huS0, hk, hLU⟩

/-- `prenorm_trained_half` with `PNHalf` produced from the layers' gains on the event and their alpha = 1/2 scales. -/
theorem prenorm_trained_half_of (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2)))
    (Hh : ∀ (uS : ℝ) (gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ),
      Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO → uS ≤ 0 → UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0 →
      UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0 → PNHalf M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G, huS0, hk, hLU⟩ := half_gains hr H
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_half hr H.toCore G huS0 (Hh _ _ _ _ _ _ _ _ _ _ _ _ _ G huS0 hk hLU) hk hLU
  rw [valsHalf_eq]
  exact core_bounds hr H G rfl huS0 hS hX hSc hXc _

/-- **alpha = 1/2: the engine's exponents bound the trained pre-norm stack under the depth-sum hypothesis.** For every
    network of the shape whose base hypotheses `PNBase` hold with the engine's alpha = 1/2 scales (blocks' learning
    rate depth^-1/2 width^-1, branch multiplier depth^-1/2) and whose blocks' propagated changes satisfy the
    depth-sum hypothesis `PNHalf`, every tensor's and channel change's truncated expected mean square is at most a
    constant times N^(2 e) for the exponent e the kernel computes (`PreNorm.valsHalf`). -/
theorem prenorm_trained_half (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (Hh : PNHalf M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] :=
  prenorm_trained_half_of hr H fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ => Hh

end TensorEngine.Rules.TrainedDeep
