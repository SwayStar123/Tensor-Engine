import Mathlib.Combinatorics.Enumerative.Catalan.Basic
import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.Blocks.PLx
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.Univ.Apriori.Program
import TensorEngine.Proofs.ProgramsModes.Mean
import TensorEngine.Proofs.TPCor.RMT.Moments

open Filter MeasureTheory ProbabilityTheory
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

def semicircleLaw : Measure ℝ :=
  volume.withDensity fun x : ℝ => ENNReal.ofReal (Real.sqrt (4 - x ^ 2) / (2 * Real.pi))

def semicircleMoment (k : ℕ) : ℝ := if k % 2 = 0 then (catalan (k / 2) : ℝ) else 0

def goe {n : ℕ} (G : Square n) : Square n :=
  let W := (Real.sqrt 2)⁻¹ • G
  W + W.conjTranspose

theorem goe_hermitian {n : ℕ} (G : Square n) : (goe G).IsHermitian :=
  Matrix.isHermitian_add_transpose_self _

def powerRead {k : ℕ} (t : ℕ) (u : Fin k → ℝ) : ℝ :=
  if t = 0 then Programs.eg u 0 else Programs.eg u (2 * t - 1) + Programs.eg u (2 * t)

/-- Register zero is a fresh probe and each subsequent pair uses opposite orientations [S:59–64]. -/
def goeProgram (t : ℕ) :=
  ProgramsModes.momentFreeRowModel
    (fun k => if k = 0 then (0 : Fin 2) else 1)
    (fun k => decide (0 < k ∧ k % 2 = 0))
    (fun k => if k = 0 then 1 else (Real.sqrt 2)⁻¹)
    (fun k u => if k = 0 then 1 else powerRead ((k - 1) / 2) u) (2 * t + 1)

def goeLimit (t : ℕ) : ℝ :=
  (goeProgram t).expectation (fun u => Programs.eg u 0 * powerRead t u)

/-- Executing more instructions preserves a register already written. -/
private theorem goe_read_prefix {M n k l s : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool}
    {σ : ℕ → ℝ} {φ : (j : ℕ) → (Fin j → ℝ) → ℝ} (h : k ≤ l) (hs : s < k)
    (G : Programs.Idx M n → ℝ) (i : Fin n) :
    Programs.eg (Programs.gvarsT mat tr σ φ n l G i) s =
      Programs.eg (Programs.gvarsT mat tr σ φ n k G i) s := by
  simp only [Programs.eg, dif_pos hs, dif_pos (hs.trans_le h)]
  exact Programs.Univ.gvarsT_castLE h G i ⟨s, hs⟩

/-- Register zero is the normalized row sum of the first matrix. -/
private theorem goe_probe_read (t n : ℕ) (G : Programs.Idx 2 n → ℝ) (i : Fin n) :
    Programs.eg ((goeProgram t).row n G i) 0 =
      (1 / Real.sqrt n) * ∑ j : Fin n, G (0, i, j) := by
  simp only [goeProgram, ProgramsModes.momentFreeRowModel, Programs.eg,
    dif_pos (show 0 < 2 * t + 1 by omega), Programs.Univ.gvarsT_coord, Fin.val_mk]
  simp [Programs.Univ.entryT]

/-- The next pair applies the symmetrized matrix to the previous readout. -/
private theorem goe_power_step (t n : ℕ) (G : Programs.Idx 2 n → ℝ) (i : Fin n) :
    powerRead (t + 1) ((goeProgram (t + 1)).row n G i) =
      (goe (gaussianFamily G 1)).mulVec (fun j => powerRead t ((goeProgram t).row n G j)) i := by
  let R := Programs.gvarsT
    (fun k => if k = 0 then (0 : Fin 2) else 1)
    (fun k => decide (0 < k ∧ k % 2 = 0))
    (fun k => if k = 0 then 1 else (Real.sqrt 2)⁻¹)
    (fun k u => if k = 0 then 1 else powerRead ((k - 1) / 2) u) n
  let v : Fin n → ℝ := fun j => powerRead t (R (2 * t + 1) G j)
  have hkeep (j : Fin n) : powerRead t (R (2 * t + 2) G j) = v j := by
    change powerRead t (R (2 * t + 2) G j) = powerRead t (R (2 * t + 1) G j)
    by_cases ht : t = 0
    · simp only [powerRead, if_pos ht]
      exact goe_read_prefix (by omega) (by omega) G j
    · simp only [powerRead, if_neg ht]
      exact congrArg₂ (· + ·) (goe_read_prefix (by omega) (by omega) G j)
        (goe_read_prefix (by omega) (by omega) G j)
  have hodd : 2 * (t + 1) - 1 = 2 * t + 1 := by omega
  have heven : 2 * (t + 1) = 2 * t + 2 := by omega
  have hfirst : ¬ (0 < 2 * t + 1 ∧ (2 * t + 1) % 2 = 0) := by omega
  have hsecond : 0 < 2 * t + 2 ∧ (2 * t + 2) % 2 = 0 := by omega
  change powerRead (t + 1) (R (2 * (t + 1) + 1) G i) =
    (goe (gaussianFamily G 1)).mulVec v i
  rw [powerRead, if_neg (Nat.succ_ne_zero t)]
  simp only [Programs.eg, dif_pos (show 2 * (t + 1) - 1 < 2 * (t + 1) + 1 by omega),
    dif_pos (show 2 * (t + 1) < 2 * (t + 1) + 1 by omega), R,
    Programs.Univ.gvarsT_coord, Fin.val_mk]
  simp only [hodd]
  simp only [heven, Programs.Univ.entryT,
    if_neg (show 2 * t + 1 ≠ 0 by omega), if_neg (show 2 * t + 2 ≠ 0 by omega),
    decide_eq_false hfirst, decide_eq_true_eq.mpr hsecond, Bool.false_eq_true, eq_self,
    if_false, if_true,
    show (2 * t + 1 - 1) / 2 = t by omega, show (2 * t + 2 - 1) / 2 = t by omega]
  change ((Real.sqrt 2)⁻¹ / Real.sqrt n) * (∑ j, G (1, i, j) * v j) +
    ((Real.sqrt 2)⁻¹ / Real.sqrt n) * (∑ j, G (1, j, i) * powerRead t (R (2 * t + 2) G j)) =
      (goe (gaussianFamily G 1)).mulVec v i
  simp only [hkeep, div_eq_mul_inv, Finset.mul_sum, ← Finset.sum_add_distrib, goe, gaussianFamily,
    Matrix.mulVec, dotProduct, Matrix.add_apply, Matrix.conjTranspose_apply, star_trivial,
    Matrix.smul_apply, Matrix.of_apply, smul_eq_mul, Programs.blk]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- The two-register implementation executes the power probe exactly [S:51–64]. -/
theorem goe_program_power (t n : ℕ) (G : Programs.Idx 2 n → ℝ) (i : Fin n) :
    let D := goeProgram t
    let A := goe (gaussianFamily G 1)
    let z := (goeProgram 0).row n G
    powerRead t (D.row n G i) = ((A ^ t).mulVec (fun j => Programs.eg (z j) 0)) i := by
  change powerRead t ((goeProgram t).row n G i) =
    ((goe (gaussianFamily G 1) ^ t).mulVec (fun j => Programs.eg ((goeProgram 0).row n G j) 0)) i
  induction t generalizing i with
  | zero => simp only [powerRead, if_pos rfl, pow_zero, Matrix.one_mulVec]
  | succ t ih =>
    rw [goe_power_step, show (fun j => powerRead t ((goeProgram t).row n G j)) = _ from funext ih,
      pow_succ', Matrix.mulVec_mulVec]

/-- A register read is Lipschitz, including a read outside the history. -/
private theorem goe_read_pl {k : ℕ} (s : ℕ) :
    Blocks.PLx (fun u : Fin k → ℝ => Programs.eg u s) := by
  refine ⟨1, 0, fun u v => ?_⟩
  simpa only [pow_zero, mul_one] using Programs.eg_lip s u v

/-- The pair is read by adding two coordinates. -/
private theorem goe_power_read_pl {k : ℕ} (t : ℕ) :
    Blocks.PLx (fun u : Fin k → ℝ => powerRead t u) := by
  by_cases ht : t = 0
  · simpa only [powerRead, if_pos ht] using goe_read_pl (k := k) 0
  · simpa only [powerRead, if_neg ht] using
      (goe_read_pl (k := k) (2 * t - 1)).add (goe_read_pl (k := k) (2 * t))

/-- Currying groups independent Gaussian entries by their first index. -/
private theorem goe_curry (I J : Type) [Fintype I] [Fintype J] :
    MeasurePreserving (MeasurableEquiv.curry I J ℝ)
      (Measure.pi fun _ : I × J => gaussianReal 0 1)
      (Measure.pi fun _ : I => Measure.pi fun _ : J => gaussianReal 0 1) := by
  refine ⟨(MeasurableEquiv.curry I J ℝ).measurable, ?_⟩
  simpa only [Measure.infinitePi_eq_pi] using
    Measure.infinitePi_map_curry (fun (_ : I) (_ : J) => gaussianReal 0 1)

/-- The two blocks retain the joint matrix law when assembled from a product draw. -/
private theorem goe_join_law (n : ℕ) :
    MeasurePreserving
      (fun p : (Fin n × Fin n → ℝ) × (Programs.Idx 1 n → ℝ) => fun q : Programs.Idx 2 n =>
        (MeasurableEquiv.finTwoArrow.symm (p.1, fun ij => p.2 (0, ij.1, ij.2))) q.1 q.2)
      ((Measure.pi fun _ : Fin n × Fin n => gaussianReal 0 1).prod (Programs.matsLaw 1 n))
      (Programs.matsLaw 2 n) := by
  let γ : Measure (Fin n × Fin n → ℝ) := Measure.pi fun _ => gaussianReal 0 1
  have hblock : MeasurePreserving (fun w : Programs.Idx 1 n → ℝ => fun ij : Fin n × Fin n =>
      w (0, ij.1, ij.2)) (Programs.matsLaw 1 n) γ :=
    (measurePreserving_eval (fun _ : Fin 1 => γ) 0).comp (goe_curry (Fin 1) (Fin n × Fin n))
  exact (goe_curry (Fin 2) (Fin n × Fin n)).symm.comp
    ((measurePreserving_finTwoArrow γ).symm.comp ((MeasurePreserving.id γ).prod hblock))

/-- At positive width the normalized row sums are independent standard Gaussians. -/
private theorem goe_probe_law {n : ℕ} (hn : 0 < n) :
    MeasurePreserving (fun B : Fin n × Fin n → ℝ => fun i : Fin n =>
      (1 / Real.sqrt n) * ∑ j : Fin n, B (i, j))
      (Measure.pi fun _ => gaussianReal 0 1) (Programs.stdPi n) := by
  have hc : MeasurePreserving (MeasurableEquiv.curry (Fin n) (Fin n) ℝ)
      (Measure.pi fun _ : Fin n × Fin n => gaussianReal 0 1) (Limits.weightLaw n n) :=
    goe_curry (Fin n) (Fin n)
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hv : (1 / Real.sqrt n) ^ 2 * (∑ _ : Fin n, (1 : ℝ) ^ 2) = 1 := by
    rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
    simp only [one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    exact div_mul_cancel₀ 1 hn'
  have hlin : MeasurePreserving (fun W : Fin n → Fin n → ℝ =>
      Ops.linear (1 / Real.sqrt n) W (fun _ : Fin n => 1)) (Limits.weightLaw n n) (Programs.stdPi n) := by
    refine ⟨?_, ?_⟩
    · refine measurable_pi_iff.2 fun i => ?_
      simp only [Ops.linear_apply]
      fun_prop
    · rw [Limits.map_linear_gaussian, hv] <;> simp [Programs.stdPi]
  convert hlin.comp hc using 1
  funext B i
  simp only [Function.comp_apply, Ops.linear_apply, mul_one]
  exact mul_comm _ _

universe u

variable {Ω : Type u} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- On a product space, conditioning on the first coordinate integrates the second. -/
private theorem goe_condExp_fst {B : Type*} [MeasurableSpace B] {ν : Measure B}
    [IsProbabilityMeasure ν] {F : Ω × B → ℝ} (hm : Measurable F) (hi : Integrable F (P.prod ν)) :
    condExp (MeasurableSpace.comap (Prod.fst : Ω × B → Ω) inferInstance) (P.prod ν) F
      =ᵐ[P.prod ν] fun q => ∫ b, F (q.1, b) ∂ν := by
  let m := MeasurableSpace.comap (Prod.fst : Ω × B → Ω) inferInstance
  let g : Ω → ℝ := fun x => ∫ b, F (x, b) ∂ν
  have hfst : @Measurable (Ω × B) Ω m _ Prod.fst := by
    intro s hs
    exact ⟨s, hs, rfl⟩
  have hg : Integrable (g ∘ Prod.fst) (P.prod ν) :=
    hi.integral_prod_left.comp_measurePreserving measurePreserving_fst
  refine (ae_eq_condExp_of_forall_setIntegral_eq measurable_fst.comap_le hi
    (fun _ _ _ => hg.integrableOn) ?_
    ((hm.stronglyMeasurable.integral_prod_right').comp_measurable hfst).aestronglyMeasurable).symm
  rintro _ ⟨s, _, rfl⟩ _
  have hs : (Prod.fst : Ω × B → Ω) ⁻¹' s = s ×ˢ (Set.univ : Set B) := by
    ext q
    simp
  have hi' : Integrable F ((P.restrict s).prod ν) := by
    rw [Measure.restrict_prod_eq_prod_univ]
    exact hi.integrableOn
  have hg' : Integrable (g ∘ Prod.fst) ((P.restrict s).prod ν) := by
    rw [Measure.restrict_prod_eq_prod_univ]
    exact hg.integrableOn
  rw [hs, ← Measure.restrict_prod_eq_prod_univ, integral_prod _ hg', integral_prod _ hi']
  simp only [Function.comp_apply, integral_const, probReal_univ, one_smul, g]

/-- Conditional mean convergence in the probe variable gives the trace limit [S:150–161]. -/
theorem goe_trace_to_program (X : SquareDraw P 1) (t : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (goe (X.weight n ω 0) ^ t)) (goeLimit t) := by
  let D := goeProgram t
  let f : (Fin (2 * t + 1) → ℝ) → ℝ := fun u => Programs.eg u 0 * powerRead t u
  obtain ⟨L, p, hf⟩ : Blocks.PLx f := (goe_read_pl 0).mul (goe_power_read_pl t)
  have hφ (k : ℕ) : Blocks.PLx (fun u : Fin k → ℝ =>
      if k = 0 then 1 else powerRead ((k - 1) / 2) u) := by
    by_cases hk : k = 0
    · simpa only [if_pos hk] using Blocks.PLx.const (n := k) 1
    · simpa only [if_neg hk] using goe_power_read_pl (k := k) ((k - 1) / 2)
  have modes : ProgramsModes.RowModel.Modes.{u} D :=
    ProgramsModes.netsor_general_modes _ _ _ _ hφ _
  let B := ∀ n : ℕ, Fin n × Fin n → ℝ
  let γ (n : ℕ) : Measure (Fin n × Fin n → ℝ) := Measure.pi fun _ => gaussianReal 0 1
  let ν : Measure B := Measure.infinitePi γ
  let m := MeasurableSpace.comap (Prod.fst : Ω × B → Ω) inferInstance
  let W : (n : ℕ) → Ω × B → Programs.Idx 2 n → ℝ
    | 0 => fun _ => 0
    | n + 1 => fun q k => (MeasurableEquiv.finTwoArrow.symm
        (q.2 (n + 1), fun ij => X.raw n q.1 (0, ij.1, ij.2))) k.1 k.2
  have hW (n : ℕ) : MeasurePreserving (W n) (P.prod ν) (D.law n) := by
    change MeasurePreserving (W n) (P.prod ν) (Programs.matsLaw 2 n)
    cases n with
    | zero =>
      have hw : Measurable (W 0) := measurable_const
      refine ⟨hw, Measure.ext fun s _ => ?_⟩
      have hzero (w : Programs.Idx 2 0 → ℝ) : w = 0 := funext fun j => Fin.elim0 j.2.1
      by_cases hz : (0 : Programs.Idx 2 0 → ℝ) ∈ s
      · have he : s = Set.univ := by
          ext w
          simp [hzero w, hz]
        rw [he, Measure.map_apply hw MeasurableSet.univ]
        simp
      · have he : s = ∅ := by
          ext w
          simp [hzero w, hz]
        simp [he]
    | succ n =>
      exact (goe_join_law (n + 1)).comp
        (((measurePreserving_eval_infinitePi γ (n + 1)).prod (X.law n)).comp Measure.measurePreserving_swap)
  have hlim := modes.conditionalAS f L p hf (P.prod ν) W hW (fun _ => m)
    (fun _ => measurable_fst.comap_le)
  let z {n : ℕ} (b : Fin n × Fin n → ℝ) (i : Fin n) := (1 / Real.sqrt n) * ∑ j : Fin n, b (i, j)
  have htrace (n : ℕ) : condExp m (P.prod ν) (D.average f (n + 1) ∘ W (n + 1))
      =ᵐ[P.prod ν] fun q => normalizedTrace (goe (X.weight n q.1 0) ^ t) := by
    have hmeas : Measurable (D.average f (n + 1) ∘ W (n + 1)) := by
      apply Measurable.comp _ (hW _).measurable
      unfold ProgramsModes.RowModel.average
      exact (Finset.measurable_sum _ fun i _ =>
        hf.continuous.measurable.comp ((measurable_pi_apply i).comp (modes.measurable_row _))).div_const _
    have hint : Integrable (D.average f (n + 1) ∘ W (n + 1)) (P.prod ν) := by
      apply Integrable.comp_measurePreserving _ (hW _)
      unfold ProgramsModes.RowModel.average
      exact (integrable_finsetSum _ fun i _ => ((modes.mean f L p hf).1 (n + 1) i).1).div_const _
    refine (goe_condExp_fst hmeas hint).trans (Filter.Eventually.of_forall fun q => ?_)
    let A := goe (X.weight n q.1 0) ^ t
    let Q : (Fin (n + 1) → ℝ) → ℝ := fun u => (∑ i, u i * A.mulVec u i) / ((n + 1 : ℕ) : ℝ)
    have hread (b : B) : D.average f (n + 1) (W (n + 1) (q.1, b)) = Q (z (b (n + 1))) := by
      let G := W (n + 1) (q.1, b)
      have hz (k : ℕ) (i : Fin (n + 1)) :
          Programs.eg ((goeProgram k).row (n + 1) G i) 0 = z (b (n + 1)) i :=
        goe_probe_read k (n + 1) G i
      have hA : goe (gaussianFamily G 1) ^ t = A := rfl
      change (∑ i, Programs.eg ((goeProgram t).row (n + 1) G i) 0 *
        powerRead t ((goeProgram t).row (n + 1) G i)) / ((n + 1 : ℕ) : ℝ) = Q (z (b (n + 1)))
      unfold Q
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      have hp := goe_program_power t (n + 1) G i
      dsimp only at hp
      rw [hz t, hp, hA, show (fun j => Programs.eg ((goeProgram 0).row (n + 1) G j) 0) =
        z (b (n + 1)) from funext (hz 0)]
    have hprobe : MeasurePreserving (fun b : B => z (b (n + 1))) ν (Programs.stdPi (n + 1)) :=
      (goe_probe_law (Nat.succ_pos n)).comp (measurePreserving_eval_infinitePi γ (n + 1))
    have hQ : Continuous Q := by
      unfold Q
      simp only [Matrix.mulVec, dotProduct]
      fun_prop
    change (∫ b, D.average f (n + 1) (W (n + 1) (q.1, b)) ∂ν) = normalizedTrace A
    simp_rw [hread]
    calc
      (∫ b, Q (z (b (n + 1))) ∂ν) = ∫ u, Q u ∂(Programs.stdPi (n + 1)) := by
        rw [← hprobe.map_eq]
        exact (integral_map hprobe.measurable.aemeasurable hQ.aestronglyMeasurable).symm
      _ = normalizedTrace A := gaussian_probe_trace A
  have htrace' : ∀ᵐ q ∂(P.prod ν), ∀ n,
      condExp m (P.prod ν) (D.average f (n + 1) ∘ W (n + 1)) q =
        normalizedTrace (goe (X.weight n q.1 0) ^ t) := ae_all_iff.2 htrace
  have hfinal : ∀ᵐ q ∂(P.prod ν),
      Tendsto (fun n => normalizedTrace (goe (X.weight n q.1 0) ^ t)) atTop (𝓝 (goeLimit t)) := by
    filter_upwards [hlim, htrace'] with q hq hq'
    exact (hq.comp (tendsto_add_atTop_nat 1)).congr hq'
  filter_upwards [Measure.ae_ae_of_ae_prod hfinal] with ω hω
  obtain ⟨_, h⟩ := hω.exists
  exact h

def GoeRecurrence (b : ℕ → ℕ → ℝ) : Prop :=
  (∀ t, b t t = 1) ∧ ∀ t r, r ≤ t →
    b (t + 1) r = ∑ s : Fin t, if r ≤ (s : ℕ) then b s r * b t ((s : ℕ) + 1) else 0

/-- The hat and dot expansion identifies the probe coefficient [S:166–201, eqn:Zzt]. -/
theorem goe_limit_coefficients :
    ∃ b, GoeRecurrence b ∧ ∀ t, goeLimit t = b t 0 := by
  sorry

/-- Catalan convolution solves the triangular coefficient system [S:198–208, eqn:Catalan]. -/
theorem goe_coefficients_catalan {b} (hb : GoeRecurrence b) (t r : ℕ) (hr : r ≤ t) :
    b t r = semicircleMoment (t - r) := by
  sorry

/-- GOE power traces converge almost surely to the parity-indexed Catalan sequence [S:28–40, S:208]. -/
theorem semicircle_trace_moments (X : SquareDraw P 1) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (goe (X.weight n ω 0) ^ k)) (semicircleMoment k) := by
  obtain ⟨b, hb, he⟩ := goe_limit_coefficients
  simpa only [he k, goe_coefficients_catalan hb k 0 (Nat.zero_le _), Nat.sub_zero] using
    goe_trace_to_program X k

/-- The normalized semicircle density realizes the Catalan moments [S:11–13, S:28–40]. -/
theorem semicircle_density_moments :
    CompactLaw semicircleLaw ∧ ∀ k, moment semicircleLaw k = semicircleMoment k := by
  sorry

/-- TP3's GOE semicircle law [S:14–22, thm:semicircleLawGOE]. -/
theorem semicircle_esd (X : SquareDraw P 1) :
    WeakAS P (fun n ω => esd (goe_hermitian (X.weight n ω 0))) semicircleLaw := by
  apply weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n)
    (fun n ω => goe (X.weight n ω 0)) (fun n ω => goe_hermitian (X.weight n ω 0))
    semicircle_density_moments.1
  intro k
  rw [semicircle_density_moments.2 k]
  exact semicircle_trace_moments X k

end TensorEngine.TPCor.RMT
