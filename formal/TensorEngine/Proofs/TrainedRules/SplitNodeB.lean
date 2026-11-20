/- Non-vacuity of the node theorem `nodeHyp_linear_split` at a share BELOW 0 with a NONZERO built part: the weak-consumer
   case, the layer of `SplitNode.lean` whose input change now has a part built through W0^T.

   The layer is the one of `SplitNode.lean` (fan-in ⌈N⌉ + 1, fan-out 1, init a row Z of independent standard Gaussians times
   N^-1/2). Its input change is the truncation to the operator-norm event E of B + Ee, where
     B_j = N^-1/2 Z_j      the part built through W0^T (the backward pass of a unit output gradient through this very row:
                           B = W0^T 1 up to the multiplier), so it depends on W0 as a function of W0, not independently;
     Ee_j                  further independent standard Gaussians (independent of W0).
   B is nonzero and its relative size is N^-1, the share n^-1/2 of the engine's `Propagation` for a weak consumer (two
   readouts of one tensor, the second much weaker): `hshare` is E ms(1_E B) <= 2 N^-1 E ms(dx), with E ms(dx) >= 1/2 because
   Ee is independent of the row and mean zero (the cross term E[1_E B_j Ee_j] vanishes) and E has probability >= 1/2. Every
   hypothesis of `nodeHyp_linear_split` is discharged, the built part included, so the share's role in the theorem is exercised
   with B != 0; the model's gain for the share is `propagationGain` = n^1/2.
   Not covered: a nontrivial training history for the layer's own update (its G and ΔW are zero, as in the other witnesses),
   and a built part whose share is exactly the model's (the instance has the share the model reads; the theorem needs only
   the upper bound). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.SplitNode

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.SplitNodeB

open Exp Claims TensorEngine.Rules TensorEngine.Rules.Trained.Witness TensorEngine.Rules.Trained.SplitNode

/-- The built part: the row of W0 times the multiplier. -/
noncomputable def Bb : Fin 4 → ∀ N, Om N → Fin (nn N) → ℝ := fun _ N ω j => kf N * Zc N 0 j ω

/-- The input change: the truncation to E of B + Ee. -/
noncomputable def DXb : Fin 4 → ∀ N, Om N → Fin (nn N) → ℝ :=
  fun c N ω j => (Ev N).indicator (fun ω => Bb c N ω j + Ee c N ω j) ω

theorem memLp_Bb (c : Fin 4) (N : ℝ) (j) : MemLp (fun ω : Om N => Bb c N ω j) 2 :=
  (memLp_Zc N 0 j).const_mul (kf N)

theorem memLp_DXb (c : Fin 4) (N : ℝ) (j) : MemLp (fun ω : Om N => DXb c N ω j) 2 :=
  ((memLp_Bb c N j).add (memLp_Ec N j)).indicator (measurableSet_Ev N)

theorem memLp_ind_Bb (c : Fin 4) (N : ℝ) (j) :
    MemLp (fun ω : Om N => (Ev N).indicator (fun ω => Bb c N ω j) ω) 2 :=
  (memLp_Bb c N j).indicator (measurableSet_Ev N)

/-- E depends on the row of W0 only. -/
theorem Ev_iff (N : ℝ) (a a' : Om N) (h : ∀ k, a (Sum.inl k) = a' (Sum.inl k)) : a ∈ Ev N ↔ a' ∈ Ev N := by
  constructor
  · intro hm u
    have := hm u
    simpa [Zc, h] using this
  · intro hm u
    have := hm u
    simpa [Zc, h] using this

/-- A measurable function of the row of W0 is independent of every coordinate of Ee. -/
theorem indep_row_fn (N : ℝ) (j : Fin (nn N)) (F : Om N → ℝ) (hF : Measurable F)
    (hdep : ∀ a a' : Om N, (∀ k, a (Sum.inl k) = a' (Sum.inl k)) → F a = F a') :
    IndepFun F (fun ω => Ec N ω j) := by
  classical
  refine indep_of_depends_on (ι := Idx N) ((Finset.univ : Finset (Fin (nn N))).image Sum.inl)
    ((Finset.univ : Finset (Fin (nn N))).image (fun j => Sum.inr (Sum.inr j))) ?_ _ _ hF
    (by simpa [Ec] using measurable_pi_apply (Sum.inr (Sum.inr j) : Idx N)) ?_ ?_
  · rw [Finset.disjoint_left]
    intro x hx hx'
    simp only [Finset.mem_image] at hx hx'
    obtain ⟨j, _, rfl⟩ := hx
    obtain ⟨j', _, h⟩ := hx'
    cases h
  · intro a a' h
    exact hdep a a' fun k => h _ (by simp)
  · intro a a' h
    exact h (Sum.inr (Sum.inr j)) (by simp)

theorem measurable_ind_Bb (c : Fin 4) (N : ℝ) (j) :
    Measurable (fun ω : Om N => (Ev N).indicator (fun ω => Bb c N ω j) ω) := by
  refine Measurable.indicator ?_ (measurableSet_Ev N)
  simp only [Bb, Zc]
  fun_prop

theorem dep_ind_Bb (c : Fin 4) (N : ℝ) (j) (a a' : Om N) (h : ∀ k, a (Sum.inl k) = a' (Sum.inl k)) :
    (Ev N).indicator (fun ω => Bb c N ω j) a = (Ev N).indicator (fun ω => Bb c N ω j) a' := by
  by_cases hm : a ∈ Ev N
  · rw [Set.indicator_of_mem hm, Set.indicator_of_mem ((Ev_iff N a a' h).1 hm)]
    simp [Bb, Zc, h]
  · rw [Set.indicator_of_notMem hm, Set.indicator_of_notMem (fun h2 => hm ((Ev_iff N a a' h).2 h2))]

theorem dep_ind_one (N : ℝ) (a a' : Om N) (h : ∀ k, a (Sum.inl k) = a' (Sum.inl k)) :
    (Ev N).indicator (fun _ => (1 : ℝ)) a = (Ev N).indicator (fun _ => (1 : ℝ)) a' := by
  by_cases hm : a ∈ Ev N
  · rw [Set.indicator_of_mem hm, Set.indicator_of_mem ((Ev_iff N a a' h).1 hm)]
  · rw [Set.indicator_of_notMem hm, Set.indicator_of_notMem (fun h2 => hm ((Ev_iff N a a' h).2 h2))]

/-- The cross term vanishes: E[1_E B_j Ee_j] = 0 (Ee_j is independent of the row and has mean zero). -/
theorem integral_cross (c : Fin 4) (N : ℝ) (j) :
    ∫ ω : Om N, (Ev N).indicator (fun ω => Bb c N ω j) ω * Ec N ω j = 0 := by
  have hind := indep_row_fn N j _ (measurable_ind_Bb c N j) (dep_ind_Bb c N j)
  have h := hind.integral_mul_eq_mul_integral (memLp_ind_Bb c N j).aestronglyMeasurable
    (memLp_Ec N j).aestronglyMeasurable
  simp only [Pi.mul_def] at h
  rw [h]
  have : ∫ ω : Om N, Ec N ω j = 0 := integral_coord (ι := Idx N) (Sum.inr (Sum.inr j))
  rw [this, mul_zero]

/-- E[1_E Ee_j²] = P(E). -/
theorem integral_ind_sq (N : ℝ) (j) :
    ∫ ω : Om N, (Ev N).indicator (fun _ => (1 : ℝ)) ω * (Ec N ω j) ^ 2 = (volume (Ev N)).toReal := by
  have hind := indep_row_fn N j _ ((measurable_const.indicator (measurableSet_Ev N))) (dep_ind_one N)
  have hind2 := hind.comp (measurable_id) (measurable_id.pow_const 2)
  have h := hind2.integral_mul_eq_mul_integral
    ((measurable_const.indicator (measurableSet_Ev N)).aestronglyMeasurable)
    ((memLp_Ec N j).integrable_sq.aestronglyMeasurable)
  simp only [Function.comp, id, Pi.mul_def] at h
  rw [h]
  have h2 : ∫ ω : Om N, (Ec N ω j) ^ 2 = 1 := integral_coord_sq (ι := Idx N) _
  rw [h2, mul_one, integral_indicator (measurableSet_Ev N)]
  simp [Measure.real]

theorem sq_DXb (c : Fin 4) (N : ℝ) (ω : Om N) (j) :
    (DXb c N ω j) ^ 2 = ((Ev N).indicator (fun ω => Bb c N ω j) ω) ^ 2
      + 2 * ((Ev N).indicator (fun ω => Bb c N ω j) ω * Ec N ω j)
      + (Ev N).indicator (fun _ => (1 : ℝ)) ω * (Ec N ω j) ^ 2 := by
  by_cases h : ω ∈ Ev N
  · simp only [DXb, Ee, Set.indicator_of_mem h]
    ring
  · simp [DXb, Set.indicator_of_notMem h]

/-- Each coordinate of the truncated change carries at least P(E) of energy. -/
theorem integral_DXb_sq (c : Fin 4) (N : ℝ) (j) : (volume (Ev N)).toReal ≤ ∫ ω : Om N, (DXb c N ω j) ^ 2 := by
  have i1 : Integrable (fun ω : Om N => ((Ev N).indicator (fun ω => Bb c N ω j) ω) ^ 2) :=
    (memLp_ind_Bb c N j).integrable_sq
  have i2 : Integrable (fun ω : Om N => (Ev N).indicator (fun ω => Bb c N ω j) ω * Ec N ω j) :=
    (memLp_ind_Bb c N j).integrable_mul (memLp_Ec N j)
  have i3 : Integrable (fun ω : Om N => (Ev N).indicator (fun _ => (1 : ℝ)) ω * (Ec N ω j) ^ 2) :=
    ((memLp_Ec N j).integrable_sq).bdd_mul (c := 1) ((measurable_const.indicator (measurableSet_Ev N)).aestronglyMeasurable)
      (ae_of_all _ fun ω => by
        by_cases h : ω ∈ Ev N <;> simp [h])
  have i12 : Integrable (fun ω : Om N => ((Ev N).indicator (fun ω => Bb c N ω j) ω) ^ 2
      + 2 * ((Ev N).indicator (fun ω => Bb c N ω j) ω * Ec N ω j)) := i1.add (i2.const_mul 2)
  have : (fun ω : Om N => (DXb c N ω j) ^ 2) = fun ω =>
      ((Ev N).indicator (fun ω => Bb c N ω j) ω) ^ 2
      + 2 * ((Ev N).indicator (fun ω => Bb c N ω j) ω * Ec N ω j)
      + (Ev N).indicator (fun _ => (1 : ℝ)) ω * (Ec N ω j) ^ 2 := funext fun ω => sq_DXb c N ω j
  rw [this, integral_add i12 i3, integral_add i1 (i2.const_mul 2), integral_const_mul,
    integral_cross, integral_ind_sq]
  have : 0 ≤ ∫ ω : Om N, ((Ev N).indicator (fun ω => Bb c N ω j) ω) ^ 2 := integral_nonneg fun ω => sq_nonneg _
  linarith

theorem EQ_DXb_ge (c : Fin 4) (N : ℝ) : (1 : ℝ) / 2 ≤ EQ Om nn (DXb c) N := by
  rw [EQ_eq_sum nn (DXb c) N (memLp_DXb c N)]
  have hn : (0 : ℝ) < nn N := by simp [nn]; positivity
  rw [le_div_iff₀ hn]
  have hs : ∑ j : Fin (nn N), (1 : ℝ) / 2 ≤ ∑ j, ∫ ω : Om N, (DXb c N ω j) ^ 2 :=
    Finset.sum_le_sum fun j _ => (prob_Ev N).trans (integral_DXb_sq c N j)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hs
  linarith

theorem msInt_DXb (c : Fin 4) : MsInt Om nn (DXb c) := msInt_of_memLp nn (DXb c) (memLp_DXb c)

theorem msInt_init_DXb (c : Fin 4) : MsInt Om mm (linRV mm nn lay.kf lay.W0' (DXb c)) := by
  intro N
  have hmeas : Measurable fun ω : Om N => Ops.meanSquare (mm N)
      (Ops.linear (kf N) (fun i j => Zc N i j ω) (DXb c N ω)) := by
    simp only [Ops.meanSquare_eq, Ops.linear_apply, DXb, Bb, Ee, Ec, Zc]
    refine Measurable.div_const (Finset.measurable_sum _ fun i _ => ?_) _
    refine Measurable.pow_const (Measurable.mul_const (Finset.measurable_sum _ fun j _ => ?_) _) _
    refine (measurable_pi_apply _).mul (Measurable.indicator ?_ (measurableSet_Ev N))
    fun_prop
  refine ((msInt_DXb c N).const_mul (kf N ^ 2 * (64 * 1 ^ 2) * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / mm N))).mono'
    hmeas.aestronglyMeasurable (ae_of_all _ fun ω => ?_)
  rw [Real.norm_of_nonneg (Ops.meanSquare_nonneg _ _)]
  by_cases h : ω ∈ Ev N
  · have := ms_linear_le_of_opBound (by simp) (by simp [nn]) (kf N) (64 * lay.sd N ^ 2) (lay.W0' N ω)
      (hop_lay N ω h) (DXb c N ω)
    exact this.trans_eq (by simp [lay])
  · have : DXb c N ω = fun _ => 0 := by funext j; simp [DXb, Set.indicator_of_notMem h]
    simp only [linRV, LinLayer.W0', lay, this, linear_zero_vector, ms_zero]
    simp [ms_zero]

theorem actions_layb (μ gr : Exp) (gs : List Exp) : ActionsHyp lay A r Xc DXb μ gr gs := by
  refine ⟨fun _ => 0, fun _ => 0, fun _ => 0, 1, ⟨0, fun N _ => by simp⟩, ⟨0, fun N _ => by simp⟩,
    ⟨0, fun N _ => by simp⟩, le_rfl, ⟨fun _ _ => le_rfl, fun _ _ => le_rfl, fun _ _ => le_rfl⟩,
    (msInt_lay_zero Xc).1, (msInt_lay_zero (DXb 0)).1, fun c => (msInt_lay_zero (DXb c)).2,
    fun c => msInt_init_DXb c, fun N _ => ?_, fun N _ => ?_, fun c N _ => ?_⟩
  · rw [(EQ_lay_zero Xc N).1]; simp
  · rw [(EQ_lay_zero (DXb 0) N).1]; simp
  · rw [(EQ_lay_zero (DXb c) N).2]; simp

/-- The built part is at most a share 2 N^-1 (= the model's width^(-1/2) squared, twice) of the change. -/
theorem hshare_layb (c : Fin 4) : ∃ qs : ℝ → ℝ, Upper A r qs (wd (-1 / 2)) ∧ Nonneg qs ∧ ∀ N : ℝ, 1 ≤ N →
    EQ Om nn (fun N ω j => (Ev N).indicator (fun ω => Bb c N ω j) ω) N ≤ qs N * EQ Om nn (DXb c) N := by
  refine ⟨fun N => 2 * kf N ^ 2, ⟨2, fun N hN => ?_⟩, fun N _ => by positivity, fun N hN => ?_⟩
  · have h0 : (0 : ℝ) < N := by linarith
    have : kf N ^ 2 = N ^ (2 * val A r (wd (-1 / 2))) := by
      rw [val_wd]
      simp only [kf]
      rw [← Real.rpow_natCast, ← Real.rpow_mul h0.le]
      norm_num
    show 2 * kf N ^ 2 ≤ 2 * N ^ (2 * val A r (wd (-1 / 2)))
    rw [this]
  · have h0 : (0 : ℝ) < N := by linarith
    -- E ms(1_E B) <= E ms(B) = kf^2 and E ms(dx) >= 1/2
    have hint : Integrable (fun ω : Om N => Ops.meanSquare (nn N)
        (fun j => (Ev N).indicator (fun ω => Bb c N ω j) ω)) := by
      simp only [Ops.meanSquare_eq]
      exact (integrable_finset_sum _ fun j _ => (memLp_ind_Bb c N j).integrable_sq).div_const _
    have hintB : Integrable (fun ω : Om N => Ops.meanSquare (nn N) (fun j => Bb c N ω j)) := by
      simp only [Ops.meanSquare_eq]
      exact (integrable_finset_sum _ fun j _ => (memLp_Bb c N j).integrable_sq).div_const _
    have hle : EQ Om nn (fun N ω j => (Ev N).indicator (fun ω => Bb c N ω j) ω) N
        ≤ ∫ ω : Om N, Ops.meanSquare (nn N) (fun j => Bb c N ω j) := by
      unfold EQ
      refine integral_mono hint hintB fun ω => ?_
      simp only [Ops.meanSquare_eq]
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun j _ => ?_) (Nat.cast_nonneg _)
      by_cases h : ω ∈ Ev N
      · simp [Set.indicator_of_mem h]
      · simp [Set.indicator_of_notMem h, sq_nonneg]
    have hB : ∫ ω : Om N, Ops.meanSquare (nn N) (fun j => Bb c N ω j) = kf N ^ 2 := by
      simp only [Ops.meanSquare_eq, Bb]
      have hz : ∀ j : Fin (nn N), Integrable (fun ω : Om N => (kf N * Zc N 0 j ω) ^ 2) :=
        fun j => (memLp_Bb c N j).integrable_sq
      rw [integral_div, integral_finset_sum _ fun j _ => hz j]
      have h : ∀ j : Fin (nn N), ∫ ω : Om N, (kf N * Zc N 0 j ω) ^ 2 = kf N ^ 2 := fun j => by
        simp only [mul_pow]
        rw [integral_const_mul]
        have : ∫ ω : Om N, (Zc N 0 j ω) ^ 2 = 1 := integral_coord_sq (ι := Idx N) _
        rw [this, mul_one]
      simp only [h, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have : (0 : ℝ) < nn N := by simp [nn]; positivity
      field_simp
    have hq := EQ_DXb_ge c N
    have : 0 ≤ kf N ^ 2 := sq_nonneg _
    nlinarith

theorem hrest_layb (c : Fin 4) : ∃ Ke : ℝ, 0 ≤ Ke ∧ ∀ N : ℝ, 1 ≤ N → EQ Om nn (Ee c) N ≤ Ke * EQ Om nn (DXb c) N := by
  refine ⟨2, by norm_num, fun N _ => ?_⟩
  have h1 : EQ Om nn (Ee c) N = 1 := integral_ms_Ec N
  rw [h1]
  linarith [EQ_DXb_ge c N]

theorem tclaims_layb : TClaims lay A r Ev Xc DXb Exp.one (wd (-1)) (wd (-1)) (wd (-1 / 2)) (fans op).1 (fans op).2
    [wd 1] := by
  have hfans : fans op = (wd 1, Exp.one) := rfl
  rw [hfans]
  refine ⟨fun N => one_pos, fun N => by simp [nn], theta_nn, theta_mm, fun N i j => memLp_Zc N i j,
    fun N j => memLp_Xc N j, fun N i j j' hne => ?_, fun N i j => ?_, fun N i => indep_row_X N i, ?_, ?_,
    fun c => msInt_DXb c, actions_layb _ _ _⟩
  · exact integral_coord_mul (ι := Idx N) (by simpa using hne)
  · show ∫ ω : Om N, (ω (Sum.inl j)) ^ 2 = (1 : ℝ) ^ 2
    rw [one_pow]
    exact integral_coord_sq (ι := Idx N) (Sum.inl j)
  · exact ⟨1, fun N _ => by simp [lay, val]⟩
  · refine ⟨1, fun N hN => ?_⟩
    have h0 : (0 : ℝ) < N := by linarith
    simp only [lay, kf, val_wd]
    rw [← Real.rpow_natCast, ← Real.rpow_mul h0.le]
    norm_num

/-- **`nodeHyp_linear_split` has instances at a share below 0 with a built part B != 0**: for the layer of
    `SplitNode.lean` whose input change is the truncation to the operator-norm event of B + Ee (B = N^-1/2 times the row
    of W0, built through W0^T; Ee independent of W0), the node's hypotheses at the model's share width^(-1/2) hold and the
    theorem's conclusion is the layer's `NodeHyp`. -/
theorem node_split_has_instances_built :
    NodeHyp A r ⟨op, [0], some ⟨some Exp.one, some (wd (-1)), some (wd (-1))⟩, ctx, none⟩ [CQ Om nn Xc DXb]
      (CQ Om mm (lay.out Xc) (lay.chg Xc DXb)) :=
  nodeHyp_linear_split (A := A) (r := r) (op := op) (i := 0) (σ := Exp.one) (μ := wd (-1)) (gr := wd (-1))
    (k := wd (-1 / 2)) (pg := wd (1 / 2)) (s := wd (-1 / 2)) (ctx := ctx) (st := "sign") (rk := none)
    (gs := [wd 1]) (E := Ev) rfl rfl rfl rfl rfl
    (by
      rewrite [linearUpdateGains_of_ne_flat (by decide : "sign" ≠ "flat")]
      exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
    (fun d => by
      rw [share_lt_zero d]
      exact eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))
    share_lt_zero share_nonpos r_nonneg lay Xc DXb
    Bb Ee hop_lay measurableSet_Ev (fun c N ω j => rfl) memLp_Bb (fun c N j => memLp_Ec N j)
    (fun c N i => indep_row_E N i) hshare_layb hrest_layb tclaims_layb rfl

end TensorEngine.Rules.Trained.SplitNodeB
