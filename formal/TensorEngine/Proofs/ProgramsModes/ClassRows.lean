import TensorEngine.Proofs.ProgramsModes.Models
import TensorEngine.Proofs.ProgramsModes.RowLimits
import TensorEngine.Proofs.StableDegree.Upgrade
import TensorEngine.Proofs.VardimPL.PlusMaster

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (T : ℕ) (c : C)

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
  · rintro f ⟨Lf, pf, hf⟩
    -- Fix the scalar block of the test before composing with the Gaussian hats.
    let g (v u : Fin T → ℝ) := f (Fin.append v u)
    have hg := pseudoLipschitz_freeze (f := g) (L := |Lf|) (p := pf)
      (by simpa only [g, Fin.append_castAdd_natAdd] using hf.abs_const) (abs_nonneg Lf) μ
    have hc := PrefixPL.comp hX hH hg.abs_const (abs_nonneg _) (le_refl _)
    exact (hc.memLp_gaussian (multivariateGaussian 0 ((A.stage ρ T).hatCov T))).integrable (by norm_num)
  · intro m τ
    -- Extend the selected class permutation by the identity on all other classes.
    let π : CoordinatePerm (n m) :=
      Function.update (β := fun a => Equiv.Perm (Fin (n m a))) (fun _ => 1) c τ
    have hπ : π c = τ := by simp only [π, Function.update_self]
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
      · simp only [history, ite_eq_left ht, permuteHistory]
        -- Rewrite the class before unfolding its dependent finite coordinate.
        have hcoord : coordinateMap π (S.outputClass t) (i : ℕ) = (τ i : ℕ) := by
          rw [ht, coordinateMap, dite_eq_left i.isLt, hπ]
        exact congrArg (execute S (n m) W T t) hcoord
      · simp [history, ht]
    -- Push the equivariance identity through the invariant weight law.
    have hW := permuteWeights_measurePreserving S π
    -- Expose the model's law and row projections on both sides.
    change ((law S (n m)).map (classRows S T c (n m))).map perm =
      (law S (n m)).map (classRows S T c (n m))
    rw [Measure.map_map hp (hrow m), he, ← Measure.map_map (hrow m) hW.measurable, hW.map_eq]

omit P [DecidableEq C] in
/-- At fixed widths, each in-range output is a dot product scaled by the fan-in factor. -/
private theorem applyOp_pl {d : ℕ} {N : C → ℕ} (w : (Fin d → ℝ) → WIdx S N → ℝ)
    (hw : ∀ j, Blocks.PLx fun v => w v j) (k r : ℕ) (x : (Fin d → ℝ) → ℕ → ℝ)
    (hx : ∀ j, Blocks.PLx fun v => x v j) :
    Blocks.PLx fun v => applyOp S N (w v) k (x v) r := by
  by_cases ht : S.tr k = true
  · by_cases hr : r < N (S.source (S.mat k))
    · simp only [applyOp, if_pos ht, Programs.eg, dif_pos hr, Ops.linearT_apply, matrix]
      apply Blocks.PLx.mul_const
      apply Blocks.PLx.sum
      exact fun j _ => (hx j).mul (hw ⟨S.mat k, j, ⟨r, hr⟩⟩)
    · simpa only [applyOp, if_pos ht, Programs.eg, dif_neg hr] using Blocks.PLx.const (n := d) 0
  · by_cases hr : r < N (S.target (S.mat k))
    · simp only [applyOp, if_neg ht, Programs.eg, dif_pos hr, Ops.linear_apply, matrix]
      apply Blocks.PLx.mul_const
      apply Blocks.PLx.sum
      exact fun j _ => (hw ⟨S.mat k, ⟨r, hr⟩, j⟩).mul (hx j)
    · simpa only [applyOp, if_neg ht, Programs.eg, dif_neg hr] using Blocks.PLx.const (n := d) 0

/-- At fixed dimensions PL execution has polynomial growth in the finite Gaussian seed. -/
theorem classRows_test_growth (N : C → ℕ) (i : Fin (N c)) : RowModel.ForPL fun f =>
    ∃ (H : ℝ) (q : ℕ), ∀ W : WIdx S N → ℝ, |f (classRows S T c N W i)| ≤
      H * (1 + ‖WithLp.toLp 2 W‖) ^ q := by
  classical
  intro f Lf pf hf
  -- Enumerate the raw entries so the finite-dimensional PL composition lemma applies.
  let d := Fintype.card (WIdx S N)
  let e : WIdx S N ≃ Fin d := Fintype.equivFin _
  let w (v : Fin d → ℝ) (j : WIdx S N) := v (e j)
  let row (k : ℕ) (a : C) (r : ℕ) (v : Fin d → ℝ) :=
    Fin.append (fun b : Fin k => outMoment S N (w v) b) (history S a (execute S N (w v) k) r)
  have coords (k : ℕ) (hm : ∀ b : Fin k, Blocks.PLx fun v => outMoment S N (w v) b)
      (hg : ∀ t : Fin k, ∀ r : ℕ, Blocks.PLx fun v => VardimReal.next S N (w v) (execute S N (w v) t) r)
      (a : C) (r : ℕ) (j : Fin (k + k)) : Blocks.PLx fun v => row k a r v j := by
    induction j using Fin.addCases with
    | left b => simpa only [row, Fin.append_left] using hm b
    | right t =>
      by_cases ht : S.outputClass t = a
      · simpa only [row, Fin.append_right, history, if_pos ht, execute_at] using hg t r
      · simpa only [row, Fin.append_right, history, if_neg ht] using Blocks.PLx.const (n := d) 0
  have reads (k : ℕ) : k < T → (Blocks.PLx fun v => outMoment S N (w v) k) ∧
      ∀ r : ℕ, Blocks.PLx fun v => VardimReal.next S N (w v) (execute S N (w v) k) r := by
    induction k using Nat.strong_induction_on with
    | _ k ih =>
      intro hk
      have hj := coords k (fun b => (ih b b.isLt (b.isLt.trans hk)).1)
        (fun t => (ih t t.isLt (t.isLt.trans hk)).2)
      -- Both nonlinear maps read the same two blocks, at their respective classes.
      have hψ (r : ℕ) : Blocks.PLx fun v => S.ψ k (fun b => outMoment S N (w v) b)
          (history S (S.momentClass k) (execute S N (w v) k) r) := by
        obtain ⟨K, q, h⟩ := StableDeg.pl_comp_Z (Z := row k (S.momentClass k) r)
          (hj _ r) (P.moment_pl k hk)
        -- Use the composition witnesses and project the moment-class row onto its two blocks.
        refine ⟨K, q, ?_⟩
        simpa only [row, Fin.append_left, Fin.append_right] using h
      have hx (r : ℕ) : Blocks.PLx fun v => input S N (execute S N (w v) k) r := by
        obtain ⟨K, q, h⟩ := StableDeg.pl_comp_Z (Z := row k (S.inputClass k) r)
          (hj _ r) (P.input_pl k hk)
        -- The executed input reads the two blocks of the input-class row.
        refine ⟨K, q, ?_⟩
        simpa only [input_execute, row, Fin.append_left, Fin.append_right] using h
      constructor
      · -- The reciprocal width is a constant even when the averaging class is empty.
        simp only [fun W => outMoment_eq S N W k, div_eq_mul_inv]
        apply Blocks.PLx.mul_const
        exact Blocks.PLx.sum Finset.univ (fun r _ => hψ r)
      · intro r
        exact applyOp_pl (S := S) (N := N) w (fun j => Blocks.PLx.coord (e j)) k r
          (fun v => input S N (execute S N (w v) k)) hx
  have hj := coords T (fun b => (reads b b.isLt).1) (fun t => (reads t t.isLt).2) c i
  obtain ⟨A, b, h⟩ := StableDeg.pl_comp_Z (Z := row T c i) hj hf
  refine ⟨|f (row T c i 0)| + |A|, b + 1, fun W => ?_⟩
  -- The sup norm in the PL growth estimate is bounded by the original Euclidean seed norm.
  let v : Fin d → ℝ := fun j => W (e.symm j)
  have hw : w v = W := funext fun j => congrArg W (e.symm_apply_apply j)
  have hn : ‖v‖ ≤ ‖WithLp.toLp 2 W‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
    fun j => PiLp.norm_apply_le (WithLp.toLp 2 W) (e.symm j)
  calc
    |f (classRows S T c N W i)| = |f (row T c i v)| := by
      change |f (classRows S T c N W i)| = |f (classRows S T c N (w v) i)|
      rw [hw]
    _ ≤ (|f (row T c i 0)| + |A|) * (1 + ‖v‖) ^ (b + 1) := h.growth v
    _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hn) _)
      (add_nonneg (abs_nonneg _) (abs_nonneg _))

/-- Gaussian moments integrate the fixed-width envelope even when another class is empty. -/
theorem classRows_integrable : (classRowModel S T c ρ n).IntegrableRows := by
  rintro f ⟨Lf, pf, hf⟩ m i
  obtain ⟨H, q, hg⟩ := classRows_test_growth c P (n m) i f Lf pf hf
  let e := MeasurableEquiv.toLp 2 (WIdx S (n m) → ℝ)
  have henv := Identify.integrable_one_add_norm_pow (stdGaussian (EuclideanSpace ℝ (WIdx S (n m)))) q
  rw [← map_law_toLp S (N := n m)] at henv
  have hi := (integrable_map_equiv e (fun x => (1 + ‖x‖) ^ q)).mp henv
  have hs := classRows_symmetric (ρ := ρ) (n := n) c P
  exact (hi.const_mul H).mono' (hf.continuous.measurable.comp
    ((measurable_pi_apply i).comp (hs.measurable_row m))).aestronglyMeasurable
    (ae_of_all _ fun W => (Real.norm_eq_abs _).trans_le (hg W))

omit P in
/-- Dropping unused moment maps preserves every finite-width vector read. -/
theorem historyRows_integrable (Q : PLProgram S T L p) (c : C) :
    (historyRowModel S T c ρ n).IntegrableRows := by
  rintro f ⟨Lf, pf, hf⟩ m i
  let g : (Fin (T + T) → ℝ) → ℝ := fun v => f (fun t => v (Fin.natAdd T t))
  have hg : Limits.PseudoLipschitz g |Lf| pf :=
    pseudoLipschitz_comp_natAdd hf.abs_const (abs_nonneg Lf)
  -- Dropping the moment maps leaves the seed indices and Gaussian law definitionally equal.
  have h : Integrable (fun W : WIdx S (n m) → ℝ => g (classRows S.dropMoments T c (n m) W i))
      (law S (n m)) :=
    classRows_integrable (ρ := ρ) (n := n) c Q.dropMoments g ⟨|Lf|, pf, hg⟩ m i
  have htest : (fun W : WIdx S (n m) → ℝ => g (classRows S.dropMoments T c (n m) W i)) =
      (fun W : WIdx S (n m) → ℝ => f (history S c (execute S (n m) W T) i)) := by
    funext W
    calc
      g (classRows S.dropMoments T c (n m) W i) =
          f (history S.dropMoments c (execute S.dropMoments (n m) W T) i) := by
        -- The right half of the class row is its vector history.
        simp only [g, classRows, Fin.append_right]
      _ = f (history S c (execute S (n m) W T) i) :=
        -- Both histories use the same class mask, so transport only the execution.
        congrArg (fun G : Fin T → ℕ → ℝ => f (history S c G i))
          (execute_dropMoments S Q.momentFree (n m) W (k := T) le_rfl)
  rw [htest] at h
  exact h

variable [Fintype C] (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))

include hρ hn

/-- Freezing just the terminal scalar arguments costs a vanishing class average. -/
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
      (Eventually.of_forall fun m W _ => (abs_avg_sub_le (fun _ => le_rfl)).trans_eq ?_)
    simp only [rowGap, pow_one] <;> rfl
  have hα := pseudoLipschitz_freeze (f := h) hh (abs_nonneg _) α
  have hjoint := transfer h hh
  have hfixed := transfer (fun _ u => h α u)
    (pseudoLipschitz_comp_natAdd hα.abs_const (abs_nonneg _))
  -- Both comparisons have exactly the same fully frozen average.
  apply ((hjoint.sub hfixed).congr_lim (sub_self (0 : ℝ))).congr
  intro m W
  exact sub_sub_sub_cancel_right _ _ _

/-- `netsor_plus_master_vardim_real_feedback_pl` for a terminal PL test that also reads the executed moments. -/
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

omit P hρ hn [Fintype C] in
open Finset in
/-- Jensen and PL growth bound the centered average by the moments of its joint reads. -/
private theorem classRows_centered_pow_le {N : C → ℕ} (hnc : 0 < N c)
    {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ} (hf : Limits.PseudoLipschitz f Lf pf)
    (a : ℝ) (q : ℕ) (W : WIdx S N → ℝ) :
    |(∑ i : Fin (N c), f (classRows S T c N W i)) / N c - a| ^ (q + 1) ≤
      (|f 0 - a| + |Lf|) ^ (q + 1) * defectBudget S N W T c ((pf + 1) * (q + 1)) := by
  have hn' : (0 : ℝ) < N c := Nat.cast_pos.mpr hnc
  let y := fun i : Fin (N c) => f (classRows S T c N W i) - a
  let B := |f 0 - a| + |Lf|
  let w := fun i : Fin (N c) => 1 + ((∑ b : Fin T, |outMoment S N W b|) +
    ∑ l, |history S c (execute S N W T) i l|)
  have hg : Limits.PseudoLipschitz (fun x => f x - a) Lf pf := fun u v => by simpa using hf u v
  -- The sum of absolute scalar and history entries dominates the joint sup norm.
  have hrow (i : Fin (N c)) : |y i| ^ (q + 1) ≤ B ^ (q + 1) * w i ^ ((pf + 1) * (q + 1)) := by
    have hnorm : ‖classRows S T c N W i‖ ≤ (∑ b : Fin T, |outMoment S N W b|) +
        ∑ l, |history S c (execute S N W T) i l| :=
      (Limits.pi_norm_le_sum_abs _).trans_eq (sum_abs_append _ _)
    have hbase : 1 + ‖classRows S T c N W i‖ ≤ w i := add_le_add le_rfl hnorm
    have hy : |y i| ≤ B * w i ^ (pf + 1) :=
      (hg.growth (classRows S T c N W i)).trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) hbase _) (add_nonneg (abs_nonneg _) (abs_nonneg _)))
    rw [pow_mul, ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) hy _
  -- Positive width lets us center each summand before applying finite Jensen.
  have hcenter : (∑ i, f (classRows S T c N W i)) / N c - a = (∑ i, y i) / N c := by
    simp only [y, sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
      sub_div, mul_div_cancel_left₀ _ hn'.ne']
  have hJ := pow_sum_div_card_le_sum_pow (s := univ) (f := fun i => |y i|) (fun i _ => abs_nonneg _) q
  rw [card_univ, Fintype.card_fin] at hJ
  rw [hcenter, abs_div, abs_of_pos hn']
  calc
    _ ≤ ((∑ i, |y i|) / N c) ^ (q + 1) := pow_le_pow_left₀ (by positivity)
      (div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) hn'.le) _
    _ = (∑ i, |y i|) ^ (q + 1) / (N c : ℝ) ^ q / N c := by rw [div_pow, div_div, ← pow_succ]
    _ ≤ (∑ i, |y i| ^ (q + 1)) / N c := div_le_div_of_nonneg_right hJ hn'.le
    _ ≤ (∑ i, B ^ (q + 1) * w i ^ ((pf + 1) * (q + 1))) / N c :=
      div_le_div_of_nonneg_right (sum_le_sum fun i _ => hrow i) hn'.le
    _ = B ^ (q + 1) * ((∑ i, w i ^ ((pf + 1) * (q + 1))) / N c) := by rw [← mul_sum, mul_div_assoc]
    _ ≤ _ := mul_le_mul_of_nonneg_left
      (avg_one_add_pow_le (S := S) N W (j := T) hnc (Nat.mul_pos (Nat.succ_pos pf) (Nat.succ_pos q)))
      (pow_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) _)

omit P hρ hn [Fintype C] in
/-- With jointly continuous maps, both blocks of every class row are continuous in the seed, and so are the averages
    of a continuous test. -/
theorem continuous_classAverage
    (hφ : ∀ k < T, Continuous fun x : (Fin k → ℝ) × (Fin k → ℝ) => S.σ k * S.φ k x.1 x.2)
    (hψ : ∀ b < T, Continuous fun x : (Fin b → ℝ) × (Fin b → ℝ) => S.ψ b x.1 x.2) (N : C → ℕ)
    {f : (Fin (T + T) → ℝ) → ℝ} (hf : Continuous f) : Continuous (classAverage S T c N f) := by
  have hμ : Continuous fun W : WIdx S N → ℝ => fun b : Fin T => outMoment S N W b :=
    continuous_pi fun b => continuous_outMoment_of N hφ hψ b.isLt
  have hu (i : Fin (N c)) : Continuous fun W : WIdx S N → ℝ => history S c (execute S N W T) i :=
    continuous_pi fun l => by
      unfold history
      split_ifs
      · exact continuous_execute_feedback S N hφ hψ T le_rfl l i
      · exact continuous_const
  exact (continuous_finsetSum _ fun (i : Fin (N c)) _ => hf.comp
    ((Fin.continuous_append T T).comp (hμ.prodMk (hu i)))).div_const _

omit hρ hn [Fintype C] in
/-- The clipped moment tables bound every centered power of a class average, uniformly on a balanced box. -/
theorem classAverage_moment_bound (R : ℝ) {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}
    (hf : Limits.PseudoLipschitz f Lf pf) (a : ℝ) (q : ℕ) :
    ∃ V : ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν →
      Integrable (fun W => |classAverage S T c N f W - a| ^ (q + 1)) (law S N) ∧
        ∫ W, |classAverage S T c N f W - a| ^ (q + 1) ∂law S N ≤ V := by
  obtain ⟨Mv, hMv⟩ := uniform_moments_feedback (R := R) S P
  obtain ⟨Ms, hMs⟩ := uniform_scalar_moments_feedback (R := R) S P
  let e := (pf + 1) * (q + 1)
  let K := (|f 0 - a| + |Lf|) ^ (q + 1)
  have hK : 0 ≤ K := pow_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) _
  refine ⟨K * budgetBound Mv Ms T e, fun N ν hbal => ?_⟩
  -- Integrate the pathwise bound using the scalar and empirical moment tables.
  refine integrable_integral_le
    (((continuous_classAverage c (fun _ h => P.continuous_input h) (fun _ h => P.continuous_moment h) N
      hf.continuous).sub continuous_const).abs.pow (q + 1)).measurable
    (fun W => pow_nonneg (abs_nonneg _) _) (mul_nonneg hK (by
      unfold budgetBound
      positivity)) ?_
  refine (lintegral_mono fun W => ENNReal.ofReal_le_ofReal
    (classRows_centered_pow_le (S := S) (T := T) c (N := N) (hbal.pos c) hf a q W)).trans
      (lintegral_ofReal_mul_le hK ?_)
  refine P.lintegral_defectBudget_le N le_rfl (Mo := Mv) (Ms := Ms) ?_ ?_ c e
  · intro k hk r
    obtain ⟨hi, hle⟩ := hMv N ν hbal k hk r
    rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun W => empMoment_nonneg N W k r)]
    exact ENNReal.ofReal_le_ofReal hle
  · intro b hb r
    obtain ⟨hi, hle⟩ := hMs N ν hbal b hb r
    rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun W => pow_nonneg (abs_nonneg _) r)]
    exact ENNReal.ofReal_le_ofReal hle

/-- The clipped moment tables bound the joint test using moments of both its scalar and vector arguments. -/
theorem classAverage_moments : RowModel.ForPL fun f =>
    let D := classRowModel S T c ρ n
    ∀ q : ℕ, ∃ H : ℝ, ∀ᶠ m in atTop,
      Integrable (fun W => |D.average f m W - D.expectation f| ^ q) (D.law m) ∧
        ∫ W, |D.average f m W - D.expectation f| ^ q ∂D.law m ≤ H := by
  intro f Lf pf hf D q
  have : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  rcases q with _ | q
  · refine ⟨1, Eventually.of_forall fun m => ?_⟩
    simp only [pow_zero]
    exact ⟨integrable_const 1, by simp⟩
  -- A single pair of moment tables works at every eventually balanced width.
  obtain ⟨R, hR⟩ := eventually_balanced hρ hn
  obtain ⟨V, hV⟩ := classAverage_moment_bound c P R hf (D.expectation f) q
  exact ⟨V, hR.mono fun m ⟨ν, hbal⟩ => hV (n m) ν hbal⟩

/-- `netsor_plus_master_vardim_real_feedback_pl` in every integer mean for a jointly PL terminal read (TP3 [X:148-161]).
-/
theorem classAverage_powerMeans : (classRowModel S T c ρ n).PowerMeans := by
  let D := classRowModel S T c ρ n
  haveI : ∀ m, IsProbabilityMeasure (D.law m) := D.law_prob
  rintro f ⟨Lf, pf, hf⟩ r hr
  obtain ⟨H, hH⟩ := classAverage_moments c P hρ hn f Lf pf hf (2 * r)
  have h := classRows_symmetric (ρ := ρ) (n := n) c P
  have hm (m : ℕ) := D.measurable_average hf.continuous.measurable m (h.measurable_row m)
  exact tendsto_integral_pow_of_cvp (classAverage_cvp c P hρ hn f Lf pf hf) hm hr hH

end TensorEngine.ProgramsModes
