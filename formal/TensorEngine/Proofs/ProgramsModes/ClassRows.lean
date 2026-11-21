import TensorEngine.Proofs.ProgramsModes.RowLimits
import TensorEngine.Proofs.StableDegree.Upgrade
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
        simpa only [row, Fin.append_left, Fin.append_right] using
          (StableDeg.pl_comp_Z (Z := row k (S.momentClass k) r) (hj _ r) (P.moment_pl k hk))
      have hx (r : ℕ) : Blocks.PLx fun v => input S N (execute S N (w v) k) r := by
        simpa only [input_execute, row, Fin.append_left, Fin.append_right] using
          (StableDeg.pl_comp_Z (Z := row k (S.inputClass k) r) (hj _ r) (P.input_pl k hk))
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
