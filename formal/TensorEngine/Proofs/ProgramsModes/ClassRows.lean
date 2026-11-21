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
  sorry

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
  intro f Lf pf hf
  let α := fun b : Fin T => S.alpha ρ b
  let h := fun (v u : Fin T → ℝ) => f (Fin.append v u)
  have hh : Limits.PseudoLipschitz (fun w : Fin (T + T) → ℝ =>
      h (fun b => w (Fin.castAdd T b)) (fun j => w (Fin.natAdd T j))) |Lf| pf := by
    simpa only [h, Fin.append_castAdd_natAdd] using hf.abs_const
  obtain ⟨hgap, hmom⟩ := executed_frozen_gap_tendsto P ρ hρ hn
  -- The first absolute row-gap moment dominates the signed difference of averages.
  have transfer (F : (Fin T → ℝ) → (Fin T → ℝ) → ℝ) {K : ℝ}
      (hF : Limits.PseudoLipschitz (fun w : Fin (T + T) → ℝ =>
        F (fun b => w (Fin.castAdd T b)) (fun j => w (Fin.natAdd T j))) K pf) :
      CvP (fun m => law S (n m)) (fun m W =>
        empiricalAverage S (n m) (execute S (n m) W T) c (F fun b => outMoment S (n m) W b) -
        empiricalAverage S (n m) (execute (S.freeze (S.alpha ρ)) (n m) W T) c (F α)) 0 := by
    have hz := rowGap_cvp P ρ hρ hn le_rfl hgap hmom (f := F) hF c (q := 1) le_rfl
    refine cvp_zero_of_le_on (G := fun _ => Set.univ) hz (by simp)
      (Eventually.of_forall fun m W _ => (abs_avg_sub_avg_le _ _).trans_eq ?_)
    simp only [rowGap, pow_one] <;> rfl
  have hα := pseudoLipschitz_freeze (f := h) hh (abs_nonneg _) α
  have hjoint := transfer h hh
  have hfixed := transfer (fun _ u => h α u)
    (pseudoLipschitz_comp_natAdd hα.abs_const (abs_nonneg _))
  -- Both comparisons have exactly the same fully frozen average.
  apply ((hjoint.sub hfixed).congr_lim (sub_self (0 : ℝ))).congr
  intro m W
  exact sub_sub_sub_cancel_right _ _ _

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
