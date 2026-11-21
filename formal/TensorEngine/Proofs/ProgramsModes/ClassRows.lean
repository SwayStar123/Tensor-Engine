import TensorEngine.Proofs.ProgramsModes.RowLimits
import TensorEngine.Proofs.VardimPL.PlusMaster

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (T : ℕ) (c : C)

/-- A class row carries the shared moment reads along with its class-masked vector history. -/
def classRows (N : C → ℕ) (W : WIdx S N → ℝ) (i : Fin (N c)) : Fin (T + T) → ℝ :=
  Fin.append (fun b : Fin T => outMoment S N W b) (history S c (execute S N W T) i)

/-- The hats of the frozen real-ratio recursion supply one limit seed per sampled row. -/
def classRowModel (ρ : C → ℝ) (n : ℕ → C → ℕ) :
    RowModel (fun m => WIdx S (n m) → ℝ) (EuclideanSpace ℝ (Fin T)) (fun m => n m c) (T + T) where
  law m := law S (n m)
  row m := classRows S T c (n m)
  noise := multivariateGaussian 0 (((S.freeze (S.alpha ρ)).stage ρ T).hatCov T)
  limitRow h := Fin.append (fun b : Fin T => S.alpha ρ b) ((S.freeze (S.alpha ρ)).realRow ρ T c h)
  law_prob _ := inferInstance
  noise_prob := inferInstance

variable {S T} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p)
  {ρ : C → ℝ} {n : ℕ → C → ℕ}

include P

/-- Class permutations leave every moment fixed, including moments read by later instructions. -/
theorem classRows_symmetric : (classRowModel S T c ρ n).SymmetricRows := by
  have hrow (m : ℕ) : Measurable (classRows S T c (n m)) := by
    apply Continuous.measurable
    refine continuous_pi fun i => ?_
    -- Both the broadcast moments and the unmasked history entries depend continuously on the seed.
    have hm : Continuous (fun W : WIdx S (n m) → ℝ => fun b : Fin T => outMoment S (n m) W b) :=
      continuous_pi fun b => continuous_outMoment_of (n m) (fun _ h => P.continuous_input h)
        (fun _ h => P.continuous_moment h) b.isLt
    have hh : Continuous (fun W => history S c (execute S (n m) W T) i) := continuous_pi fun t => by
      unfold history
      split_ifs
      · exact continuous_execute_feedback S (n m) (fun _ h => P.continuous_input h)
          (fun _ h => P.continuous_moment h) T le_rfl t i
      · exact continuous_const
    exact (Fin.continuous_append T T).comp (hm.prodMk hh)
  -- Use a common prefix-PL bound for all coordinates of the frozen class history.
  let A := S.freeze (S.alpha ρ)
  let X (t : Fin T) (h : ℕ → ℝ) := if A.outputClass t = c then A.row (A.stage ρ T).coef h T t else 0
  obtain ⟨B, hB, hb⟩ := exists_bias_bound A T
  obtain ⟨M, hM, ha⟩ := exists_coef_bound (A.stage ρ T).coef T
  let H := rowK (freezeConst L p T (S.alpha ρ)) B M p T
  have hH : 0 ≤ H := rowK_nonneg (P.freeze_pl (S.alpha ρ)).L_nonneg hB hM p T
  have hX (t : Fin T) : PrefixPL T H (rowE p T) (X t) := by
    by_cases ht : A.outputClass t = c
    · simpa only [X, if_pos ht] using
        (A.prefixPL_row (P.freeze_pl (S.alpha ρ)) hB hb hM le_rfl ha).1 t
    · simp only [X, if_neg ht, PrefixPL, sub_self, abs_zero]
      constructor
      · intro h h'
        positivity
      · intro h
        positivity
  let μ : Fin T → ℝ := fun b => S.alpha ρ b
  refine ⟨hrow, ?_, ?_, ?_⟩
  · have hz : Continuous (A.realRow ρ T c) := continuous_pi fun t => (hX t).continuous T
    exact ((Fin.continuous_append T T).comp ((continuous_const (y := μ)).prodMk hz)).measurable
  · intro f Lf pf hf
    -- Fix the scalar block of the test before composing with the Gaussian hats.
    let g (v u : Fin T → ℝ) := f (Fin.append v u)
    have hg := pseudoLipschitz_freeze (f := g) (L := |Lf|) (p := pf)
      (by simpa only [g, Fin.append_castAdd_natAdd] using hf.abs_const) (abs_nonneg Lf) μ
    have hc := PrefixPL.comp hX hH hg.abs_const (abs_nonneg _) (le_refl _)
    exact (hc.memLp_gaussian (multivariateGaussian 0 ((A.stage ρ T).hatCov T))).integrable (by norm_num)
  · intro m τ
    -- Extend the selected class permutation by the identity on all other classes.
    let π : CoordinatePerm (n m) := Function.update (fun _ => 1) c τ
    have hπ : π c = τ := Function.update_self c τ _
    let perm := fun (x : Fin (n m c) → Fin (T + T) → ℝ) i => x (τ i)
    have hp : Measurable perm := measurable_pi_iff.2 fun i => measurable_pi_apply (τ i)
    have he : perm ∘ classRows S T c (n m) = classRows S T c (n m) ∘ permuteWeights S π := by
      funext W i
      symm
      -- Relabelling a prefix leaves its moment fixed, even when it reads earlier moments.
      have hm (b : Fin T) : outMoment S (n m) (permuteWeights S π W) b = outMoment S (n m) W b := by
        unfold outMoment
        rw [execute_permute, moments_permute]
      change classRows S T c (n m) (permuteWeights S π W) i = classRows S T c (n m) W (τ i)
      unfold classRows
      rw [funext hm, execute_permute]
      apply congrArg (Fin.append (fun b : Fin T => outMoment S (n m) W b))
      funext t
      by_cases ht : S.outputClass t = c
      · simp [history, permuteHistory, ht, coordinateMap, i.isLt, hπ]
      · simp [history, ht]
    -- Push the equivariance identity through the invariant weight law.
    have hW := permuteWeights_measurePreserving S π
    change ((law S (n m)).map (classRows S T c (n m))).map perm = _
    rw [Measure.map_map hp (hrow m), he, ← Measure.map_map (hrow m) hW.measurable, hW.map_eq]

/-- At fixed dimensions PL execution has polynomial growth in the finite Gaussian seed. -/
theorem classRows_test_growth (N : C → ℕ) (i : Fin (N c)) : RowModel.ForPL fun f =>
    ∃ (H : ℝ) (q : ℕ), ∀ W : WIdx S N → ℝ, |f (classRows S T c N W i)| ≤
      H * (1 + ‖WithLp.toLp 2 W‖) ^ q := by
  sorry

/-- Gaussian moments integrate the fixed-width envelope even when another class is empty. -/
theorem classRows_integrable : (classRowModel S T c ρ n).IntegrableRows := by
  intro f Lf pf hf m i
  obtain ⟨H, q, hg⟩ := classRows_test_growth c P (n m) i f Lf pf hf
  let e := MeasurableEquiv.toLp 2 (WIdx S (n m) → ℝ)
  have henv := Identify.integrable_one_add_norm_pow (stdGaussian (EuclideanSpace ℝ (WIdx S (n m)))) q
  rw [← map_law_toLp S (N := n m)] at henv
  have hi := (integrable_map_equiv e (fun x => (1 + ‖x‖) ^ q)).mp henv
  have hs := classRows_symmetric (ρ := ρ) (n := n) c P
  exact (hi.const_mul H).mono' (hf.continuous.measurable.comp
    ((measurable_pi_apply i).comp (hs.measurable_row m))).aestronglyMeasurable
    (ae_of_all _ fun W => (Real.norm_eq_abs _).trans_le (hg W))

variable [Fintype C] (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))

include hρ hn

/-- Freezing just the terminal scalar arguments costs a vanishing class average (P71 Lemma 11). -/
theorem classAverage_freeze_reads : RowModel.ForPL fun f =>
    let D := classRowModel S T c ρ n
    let g := fun u : Fin T → ℝ => f (Fin.append (fun b : Fin T => S.alpha ρ b) u)
    CvP D.law (fun m W => D.average f m W - empiricalAverage S (n m) (execute S (n m) W T) c g) 0 := by
  sorry

/-- P71 Theorem 1 for a terminal PL test that also reads the executed moments. -/
theorem classAverage_cvp : RowModel.ForPL fun f =>
    let D := classRowModel S T c ρ n
    CvP D.law (D.average f) (D.expectation f) := by
  intro f Lf pf hf
  let h := fun (v u : Fin T → ℝ) => f (Fin.append v u)
  have hh : Limits.PseudoLipschitz (fun w : Fin (T + T) → ℝ =>
      h (fun b => w (Fin.castAdd T b)) (fun j => w (Fin.natAdd T j))) |Lf| pf := by
    simpa only [h, Fin.append_castAdd_natAdd] using hf.abs_const
  let α := fun b : Fin T => S.alpha ρ b
  have hc := (netsor_plus_master_vardim_real_feedback_pl S P ρ hρ c (h α)
    (pseudoLipschitz_freeze (f := h) hh (abs_nonneg _) α) n hn).1
  have hg := classAverage_freeze_reads c P hρ hn f Lf pf hf
  exact ((hg.add hc).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)

/-- P71 Proposition 9 bounds the joint test using moments of both its scalar and vector arguments. -/
theorem classAverage_moments : RowModel.ForPL fun f =>
    let D := classRowModel S T c ρ n
    ∀ q : ℕ, ∃ H : ℝ, ∀ᶠ m in atTop,
      Integrable (fun W => |D.average f m W - D.expectation f| ^ q) (D.law m) ∧
        ∫ W, |D.average f m W - D.expectation f| ^ q ∂D.law m ≤ H := by
  sorry

/-- P71 Theorem 1 in every integer mean for a jointly PL terminal read (TP3 [X:148-161]). -/
theorem classAverage_powerMeans : (classRowModel S T c ρ n).PowerMeans := by
  let D := classRowModel S T c ρ n
  haveI : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  intro f Lf pf hf r hr
  obtain ⟨H, hH⟩ := classAverage_moments c P hρ hn f Lf pf hf (2 * r)
  have h := classRows_symmetric (ρ := ρ) (n := n) c P
  have hm (m : ℕ) := D.measurable_average hf.continuous.measurable m (h.measurable_row m)
  exact tendsto_integral_pow_of_cvp (classAverage_cvp c P hρ hn f Lf pf hf) hm hr hH

end TensorEngine.ProgramsModes
