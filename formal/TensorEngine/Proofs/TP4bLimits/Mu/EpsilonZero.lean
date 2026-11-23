import TensorEngine.Proofs.TP4bLimits.Mu.MLP
import TensorEngine.Proofs.TP4bLimits.Mu.Adam
import TensorEngine.Proofs.Programs.Adam.AdamMap
import TensorEngine.Proofs.LearningRateTransfer.SPTanh.Events
import TensorEngine.Proofs.Programs.Adam.Eps0SignDefs
import TensorEngine.Proofs.Programs.Adam.Eps0Limit
import TensorEngine.Proofs.Programs.NonSmooth.PB
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import TensorEngine.Proofs.VardimPL.Master
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.Mul
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.MeasureTheory.Measure.Portmanteau
import Mathlib.MeasureTheory.Measure.Sub
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.ProgramsAS.Coupling
import Mathlib.MeasureTheory.Measure.RegularityCompacts
import Mathlib.Topology.GDelta.MetrizableSpace
import Mathlib.MeasureTheory.Integral.Pi

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS
open Limits (PseudoLipschitz)

variable {V B D T : ℕ}

abbrev Seed (V : ℕ) := Fin V → ℝ

/-- With no matrix primitives the ket is iterated integration over fresh inner seeds [defn:ket]. -/
def population (μ : Measure (Seed V)) : Row 0 V 0 → Seed V → ℝ
  | .vector v => fun x => x v
  | .scalar s => Fin.elim0 s
  | .mul m _ _ => Fin.elim0 m
  | .outer (r := r) f es => fun x =>
    ∫ y : Fin r → Seed V, f (fun a j => population μ (es j) (Fin.cases x y a))
      ∂(Measure.pi fun _ : Fin r => μ)

/-- Apply the repo's Borel polynomial-growth condition to the joint tuple of outer slots. -/
def SlotsPB {a k : ℕ} (f : (Fin a → Fin k → ℝ) → ℝ) : Prop :=
  GenX.NonSmooth.PB (fun z : Fin (a*k) → ℝ => f (fun i j => z (finProdFinEquiv (i, j))))

/-- Discontinuities are tested on the joint arguments, including all independent inner slots. -/
def GoodAt (μ : Measure (Seed V)) : Row 0 V 0 → Prop
  | .vector _ => True
  | .scalar s => Fin.elim0 s
  | .mul m _ _ => Fin.elim0 m
  | .outer (r := r) f es =>
    (∀ j, GoodAt μ (es j)) ∧ SlotsPB f ∧
    ∀ᵐ x ∂(Measure.pi fun _ : Fin (r+1) => μ),
      ContinuousAt f (fun a j => population μ (es j) (x a))

private theorem GoodAt.borel {μ : Measure (Seed V)} :
    (e : Row 0 V 0) → GoodAt μ e → e.kernels (fun f => Measurable f)
  | .vector _, _ => trivial
  | .scalar s, _ => Fin.elim0 s
  | .mul m _ _, _ => Fin.elim0 m
  | .outer (r := r) (k := k) f es, h => by
    refine ⟨?_, fun j => GoodAt.borel (es j) (h.1 j)⟩
    let pack (z : Fin (r+1) → Fin k → ℝ) (b : Fin ((r+1)*k)) :=
      z (finProdFinEquiv.symm b).1 (finProdFinEquiv.symm b).2
    have hm : Measurable pack := measurable_pi_iff.2 fun b =>
      (measurable_pi_apply (finProdFinEquiv.symm b).2).comp
        (measurable_pi_apply (finProdFinEquiv.symm b).1)
    simpa only [Function.comp_def, pack, Equiv.symm_apply_apply] using h.2.1.1.comp hm

/-- The exceptional set belongs to the joint gradient *history* at one trainable entry. -/
def HistoryContinuity (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (T : ℕ) : Prop :=
  ∀ t, t < T → ∀ v, GenX.NonSmooth.PB (u.vectorQ v t) ∧
    ∀ᵐ x ∂stdPi V, ContinuousAt (u.vectorQ v t)
      (fun j => population (stdPi V) (((assignments u o (t+1)).2 j).vector v) x)

def seedMeasure {n : ℕ} (x : Fin n → Seed V) : Measure (Seed V) :=
  (n : ℝ≥0∞)⁻¹ • ∑ i, Measure.dirac (x i)

/-- Pushing forward a finite counting measure keeps the multiplicity of repeated values. -/
private theorem map_smul_count {I A : Type*} [Fintype I] [MeasurableSpace I]
    [MeasurableSpace A] {g : I → A} (hg : Measurable g) (c : ℝ≥0∞) :
    (c • (Measure.count : Measure I)).map g = c • ∑ i, Measure.dirac (g i) := by
  rw [Measure.map_smul _ hg.aemeasurable, Measure.count, Measure.sum_fintype,
    Measure.map_finset_sum' hg.aemeasurable]
  simp only [Measure.map_dirac' hg]

/-- A finite collection of atoms integrates by summing their values. -/
private theorem integral_smul_atoms {I A : Type*} [Fintype I] [MeasurableSpace A]
    [MeasurableSingletonClass A] (g : I → A) (c : ℝ≥0∞) (f : A → ℝ) :
    (∫ z, f z ∂(c • ∑ i, Measure.dirac (g i))) = c.toReal * ∑ i, f (g i) := by
  have hi (i : I) : Integrable f (Measure.dirac (g i)) := integrable_dirac (by simp)
  rw [integral_smul_measure, integral_finsetSum_measure (fun i _ => hi i)]
  simp only [integral_dirac, smul_eq_mul]

/-- The product of empirical seed laws integrates over every index tuple. -/
private theorem integral_seed_product {n r : ℕ} (hn : 0 < n) (x : Fin n → Seed V)
    (f : (Fin r → Seed V) → ℝ) :
    (∫ y, f y ∂(Measure.pi fun _ : Fin r => seedMeasure x)) =
      (∑ b : Fin r → Fin n, f (fun a => x (b a))) / (n : ℝ)^r := by
  let u : Measure (Fin n) := (n : ℝ≥0∞)⁻¹ • Measure.count
  have hn₀ : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn.ne'
  letI : IsFiniteMeasure u :=
    Measure.smul_finite (Measure.count : Measure (Fin n)) (c := (n : ℝ≥0∞)⁻¹) (by simp [hn₀])
  letI : IsFiniteMeasure (u.map x) := u.isFiniteMeasure_map x
  have hx : Measurable x := measurable_of_countable x
  have hpush : u.map x = seedMeasure x := map_smul_count hx _
  let Y (b : Fin r → Fin n) (a : Fin r) := x (b a)
  have hY : Measurable Y := measurable_pi_iff.2 fun a => hx.comp (measurable_pi_apply a)
  have hmap : (Measure.pi fun _ : Fin r => u).map Y =
      Measure.pi fun _ : Fin r => seedMeasure x := by
    rw [Measure.pi_map_pi (f := fun _ : Fin r => x) (fun _ => hx.aemeasurable)]
    simp only [hpush]
  have hu (i : Fin n) : u {i} = (n : ℝ≥0∞)⁻¹ := by
    simp only [u, Measure.smul_apply, Measure.count_singleton, smul_eq_mul, mul_one]
  have hpi : (Measure.pi fun _ : Fin r => u) =
      ((n : ℝ≥0∞)⁻¹)^r • (Measure.count : Measure (Fin r → Fin n)) := by
    apply Measure.ext_of_singleton
    intro b
    simp only [Measure.pi_singleton, hu, Finset.prod_const, Finset.card_univ, Fintype.card_fin,
      Measure.smul_apply, Measure.count_singleton, smul_eq_mul, mul_one]
  rw [← hmap, hpi, map_smul_count hY, integral_smul_atoms]
  simp only [ENNReal.toReal_pow, ENNReal.toReal_inv, ENNReal.toReal_natCast, inv_pow, div_eq_mul_inv]
  exact mul_comm _ _

theorem empirical_population {n : ℕ} (x : PrimitiveDraw 0 V n) (e : Row 0 V 0)
    (he : e.kernels (fun f => Measurable f)) (i : Fin n) :
    e.eval (initial Fin.elim0 x) i = population (seedMeasure x.1) e (x.1 i) := by
  induction e generalizing i with
  | vector v => rfl
  | scalar s => exact Fin.elim0 s
  | mul m _ _ _ => exact Fin.elim0 m
  | @outer r k f es ih =>
      have hchild (j : Fin k) (l : Fin n) :
          (es j).eval (initial Fin.elim0 x) l = population (seedMeasure x.1) (es j) (x.1 l) := by
        apply ih j
        exact he.2 j
      rw [Row.eval, population]
      beta_reduce
      rw [integral_seed_product (Nat.zero_lt_of_lt i.isLt)]
      congr 1
      apply Finset.sum_congr rfl
      intro b _
      apply congrArg f
      funext a j
      rw [hchild]
      refine Fin.cases ?_ (fun a => ?_) a <;> simp only [Fin.cases_zero, Fin.cases_succ]

/-- One given-space event of Gaussian input quadrature, before introducing any discontinuous Q. -/
theorem seed_quadrature {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω}
    (X : ∀ n, Ω → PrimitiveDraw 0 V n) (hX : ∀ n, MeasurePreserving (X n) ν (primitiveLaw 0 V n)) :
    ∀ᵐ ω ∂ν, ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f ((X n ω).1 i)) / n) atTop (𝓝 (∫ x, f x ∂stdPi V)) := by
  have hid : Outer.CoordPL (id : Seed V → Seed V) := fun j => ⟨1, 0, pseudoLipschitz_coord j⟩
  apply ae_all_pl_tests (fun n ω => (X n ω).1) hid
  intro f L p hf
  have hrows (n : ℕ) : MeasurePreserving (fun ω => (X n ω).1) ν (Limits.weightLaw n V) := by
    rw [weightLaw_eq_pi]
    exact measurePreserving_fst.comp (hX n)
  exact ProgramsAS.ae_tendsto_of_summable (μ := fun n => Limits.weightLaw n V)
    (X := fun n E => (∑ i, f (E i)) / n) (c := ∫ x, f x ∂stdPi V)
    (Rate.lln_rows_I Rate.rateIdeal_summableRate hf)
    ν (fun n ω => (X n ω).1) (fun n => (hrows n).measurable) (fun n => (hrows n).map_eq)

abbrev SeedPair (V : ℕ) := Seed V × Seed V

def Marginals {n : ℕ} (x : Fin n → Seed V) (γ : Measure (SeedPair V)) : Prop :=
  MeasurePreserving Prod.fst γ (seedMeasure x) ∧ MeasurePreserving Prod.snd γ (stdPi V)

/-- A normalized product couples two finite measures of the same total mass. -/
private theorem couple_equal_seed_mass (μ ν : Measure (Seed V)) [IsFiniteMeasure μ]
    [IsFiniteMeasure ν] (hm : μ Set.univ = ν Set.univ) :
    ∃ γ : Measure (SeedPair V), γ.map Prod.fst = μ ∧ γ.map Prod.snd = ν := by
  by_cases hzero : μ Set.univ = 0
  · have hμ : μ = 0 := Measure.measure_univ_eq_zero.mp hzero
    have hν : ν = 0 := Measure.measure_univ_eq_zero.mp (hm.symm.trans hzero)
    exact ⟨0, by simp [hμ], by simp [hν]⟩
  have hc : (μ Set.univ)⁻¹ * μ Set.univ = 1 :=
    ENNReal.inv_mul_cancel hzero (measure_ne_top μ _)
  refine ⟨(μ Set.univ)⁻¹ • μ.prod ν, ?_, ?_⟩
  · rw [Measure.map_smul _ measurable_fst.aemeasurable, Measure.map_fst_prod, ← hm,
      smul_smul, hc, one_smul]
  · rw [Measure.map_smul _ measurable_snd.aemeasurable, Measure.map_snd_prod,
      smul_smul, hc, one_smul]

/-- Rescale a cell restriction down to a prescribed common mass. -/
private theorem trim_seed_cell (μ : Measure (Seed V)) [IsFiniteMeasure μ] (A : Set (Seed V))
    {c : ℝ≥0∞} (hc : c ≤ μ A) : ∃ τ : Measure (Seed V), τ ≤ μ.restrict A ∧ τ Set.univ = c := by
  by_cases hzero : μ A = 0
  · have hc₀ : c = 0 := le_antisymm (hc.trans_eq hzero) zero_le
    exact ⟨0, Measure.zero_le _, by simp [hc₀]⟩
  have hscale : c / μ A ≤ 1 := by
    rw [div_eq_mul_inv, ← ENNReal.mul_inv_cancel hzero (measure_ne_top μ A)]
    gcongr
  refine ⟨(c / μ A) • μ.restrict A, ?_, ?_⟩
  · intro s
    rw [Measure.smul_apply, smul_eq_mul]
    exact mul_le_of_le_one_left zero_le hscale
  · rw [Measure.smul_apply, smul_eq_mul, Measure.restrict_apply MeasurableSet.univ,
      Set.univ_inter, ENNReal.div_mul_cancel hzero (measure_ne_top μ A)]

/-- Cellwise common mass is transported within the cell, and only the remainder can travel farther. -/
private theorem couple_seed_cells (μ ν : Measure (Seed V)) [IsProbabilityMeasure μ]
    [IsProbabilityMeasure ν] (s : Finset ℕ) (A : ℕ → Set (Seed V)) (hA : ∀ i, MeasurableSet (A i))
    (hdis : Pairwise (fun i j => Disjoint (A i) (A j))) {ε : ℝ}
    (hdiam : ∀ i, ∀ a ∈ A i, ∀ b ∈ A i, ‖a - b‖ < ε) :
    ∃ γ : Measure (SeedPair V), γ.map Prod.fst = μ ∧ γ.map Prod.snd = ν ∧
      γ {z | ε ≤ ‖z.1 - z.2‖} ≤ 1 - ∑ i ∈ s, min (μ (A i)) (ν (A i)) := by
  let c (i : ℕ) := min (μ (A i)) (ν (A i))
  choose u hu hum using fun i => trim_seed_cell μ (A i) (c := c i) (min_le_left _ _)
  choose v hv hvm using fun i => trim_seed_cell ν (A i) (c := c i) (min_le_right _ _)
  letI : ∀ i : ℕ, IsFiniteMeasure (u i) := fun i => isFiniteMeasure_of_le _ (hu i)
  letI : ∀ i : ℕ, IsFiniteMeasure (v i) := fun i => isFiniteMeasure_of_le _ (hv i)
  choose g hgf hgs using fun i => couple_equal_seed_mass (u i) (v i) ((hum i).trans (hvm i).symm)
  let U := ∑ i ∈ s, u i
  let W := ∑ i ∈ s, v i
  have hU : U ≤ μ := calc
    U ≤ ∑ i ∈ s, μ.restrict (A i) := Finset.sum_le_sum fun i _ => hu i
    _ = μ.restrict (⋃ i ∈ s, A i) :=
      by rw [Measure.restrict_biUnion_finset (hdis.set_pairwise _) hA, Measure.sum_fintype,
        Finset.sum_coe_sort _ fun i => μ.restrict (A i)]
    _ ≤ μ := Measure.restrict_le_self
  have hW : W ≤ ν := calc
    W ≤ ∑ i ∈ s, ν.restrict (A i) := Finset.sum_le_sum fun i _ => hv i
    _ = ν.restrict (⋃ i ∈ s, A i) :=
      by rw [Measure.restrict_biUnion_finset (hdis.set_pairwise _) hA, Measure.sum_fintype,
        Finset.sum_coe_sort _ fun i => ν.restrict (A i)]
    _ ≤ ν := Measure.restrict_le_self
  haveI : IsFiniteMeasure U := isFiniteMeasure_of_le μ hU
  haveI : IsFiniteMeasure W := isFiniteMeasure_of_le ν hW
  haveI : IsFiniteMeasure (μ - U) := isFiniteMeasure_of_le μ Measure.sub_le
  haveI : IsFiniteMeasure (ν - W) := isFiniteMeasure_of_le ν Measure.sub_le
  have hleft : (μ - U) Set.univ = 1 - ∑ i ∈ s, c i := by
    rw [Measure.sub_apply MeasurableSet.univ hU, measure_univ]
    simp only [U, Measure.finsetSum_apply, hum]
  have hright : (ν - W) Set.univ = 1 - ∑ i ∈ s, c i := by
    rw [Measure.sub_apply MeasurableSet.univ hW, measure_univ]
    simp only [W, Measure.finsetSum_apply, hvm]
  obtain ⟨rest, hrf, hrs⟩ := couple_equal_seed_mass (μ - U) (ν - W) (hleft.trans hright.symm)
  refine ⟨rest + ∑ i ∈ s, g i, ?_, ?_, ?_⟩
  · rw [Measure.map_add _ _ measurable_fst, hrf, Measure.map_finset_sum measurable_fst.aemeasurable]
    simp only [hgf]
    exact Measure.sub_add_cancel_of_le hU
  · rw [Measure.map_add _ _ measurable_snd, hrs, Measure.map_finset_sum measurable_snd.aemeasurable]
    simp only [hgs]
    exact Measure.sub_add_cancel_of_le hW
  have hwithin (i : ℕ) : g i {z | ε ≤ ‖z.1 - z.2‖} = 0 := by
    have mf : MeasurePreserving Prod.fst (g i) (u i) := ⟨measurable_fst, hgf i⟩
    have ms : MeasurePreserving Prod.snd (g i) (v i) := ⟨measurable_snd, hgs i⟩
    have hf : ∀ᵐ z ∂g i, z.1 ∈ A i :=
      mf.quasiMeasurePreserving.ae (ae_mono (hu i) (ae_restrict_mem (hA i)))
    have hs : ∀ᵐ z ∂g i, z.2 ∈ A i :=
      ms.quasiMeasurePreserving.ae (ae_mono (hv i) (ae_restrict_mem (hA i)))
    have ht : ∀ᵐ z ∂g i, ‖z.1 - z.2‖ < ε := by
      filter_upwards [hf, hs] with z hz₁ hz₂
      exact hdiam i z.1 hz₁ z.2 hz₂
    simpa only [not_lt] using ae_iff.1 ht
  have huniv : rest Set.univ = (μ - U) Set.univ := by
    rw [← hrf, Measure.map_apply measurable_fst MeasurableSet.univ, Set.preimage_univ]
  rw [Measure.add_apply, Measure.finsetSum_apply]
  simp only [hwithin, Finset.sum_const_zero, add_zero]
  exact (measure_mono (Set.subset_univ _)).trans_eq (huniv.trans hleft)

/-- Every positive-width empirical seed law has total mass one. -/
private theorem seedMeasure_probability {n : ℕ} (hn : 0 < n) (x : Fin n → Seed V) :
    IsProbabilityMeasure (seedMeasure x) := by
  have hn₀ : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn.ne'
  refine ⟨?_⟩
  rw [seedMeasure, Measure.smul_apply, Measure.finsetSum_apply]
  simp only [measure_univ, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one, smul_eq_mul]
  exact ENNReal.inv_mul_cancel hn₀ (ENNReal.natCast_ne_top n)

/-- Disjoint small cells with null frontiers capture any prescribed mass below one. -/
private theorem small_seed_cells {ε : ℝ} (hε : 0 < ε) {η : ℝ≥0∞} (hη : η < 1) :
    ∃ (s : Finset ℕ) (A : ℕ → Set (Seed V)),
      (∀ i, MeasurableSet (A i)) ∧ Pairwise (fun i j => Disjoint (A i) (A j)) ∧
      (∀ i, stdPi V (frontier (A i)) = 0) ∧
      (∀ i, ∀ a ∈ A i, ∀ b ∈ A i, ‖a - b‖ < ε) ∧ η < ∑ i ∈ s, stdPi V (A i) := by
  classical
  obtain ⟨z, hz⟩ := TopologicalSpace.exists_dense_seq (Seed V)
  have hinterval : ¬ (Set.Ioo (ε / 8) (ε / 4)).Countable := by
    intro hc
    have hm := hc.measure_zero (volume : Measure ℝ)
    rw [Real.volume_Ioo] at hm
    exact (ENNReal.ofReal_pos.2 (show 0 < ε / 4 - ε / 8 by linarith only [hε])).ne' hm
  have hex (i : ℕ) : ∃ r ∈ Set.Ioo (ε / 8) (ε / 4), stdPi V (Metric.sphere (z i) r) = 0 := by
    have hc : {t | 0 < stdPi V (Metric.sphere (z i) t)}.Countable :=
      Measure.countable_meas_level_set_pos (μ := stdPi V)
      (g := fun y : Seed V => dist y (z i)) (continuous_id.dist continuous_const).measurable
    have hs : ¬ Set.Ioo (ε / 8) (ε / 4) ⊆ {t | 0 < stdPi V (Metric.sphere (z i) t)} :=
      fun hsub => hinterval (hc.mono hsub)
    obtain ⟨t, ht, hnpos⟩ := Set.not_subset_iff_exists_mem_notMem.mp hs
    exact ⟨t, ht, le_antisymm (le_of_not_gt hnpos) zero_le⟩
  choose r hr hnull using hex
  let U (i : ℕ) := Metric.ball (z i) (r i)
  have hU (i : ℕ) : stdPi V (frontier (U i)) = 0 :=
    measure_mono_null Metric.frontier_ball_subset_sphere (hnull i)
  have hprefix (i : ℕ) : IsOpen (partialSups U i) ∧ stdPi V (frontier (partialSups U i)) = 0 := by
    induction i with
    | zero =>
        rw [partialSups_zero]
        exact ⟨Metric.isOpen_ball, hU 0⟩
    | succ i ih =>
        rw [show partialSups U (i + 1) = partialSups U i ∪ U (i + 1) from
          partialSups_succ U i]
        exact ⟨ih.1.union Metric.isOpen_ball,
          measure_mono_null (frontier_union_subset _ _) (measure_union_null (measure_mono_null Set.inter_subset_left ih.2)
            (measure_mono_null Set.inter_subset_right (hU (i + 1))))⟩
  let A := disjointed U
  have hA (i : ℕ) : MeasurableSet (A i) ∧ stdPi V (frontier (A i)) = 0 := by
    dsimp only [A]
    cases i with
    | zero =>
        rw [disjointed_zero]
        exact ⟨Metric.isOpen_ball.measurableSet, hU 0⟩
    | succ i =>
        rw [show disjointed U (i + 1) = U (i + 1) \ partialSups U i from
          disjointed_succ U (not_isMax i)]
        refine ⟨Metric.isOpen_ball.measurableSet.diff (hprefix i).1.measurableSet, ?_⟩
        change stdPi V (frontier (U (i + 1) ∩ (partialSups U i)ᶜ)) = 0
        apply measure_mono_null (frontier_inter_subset _ _)
        rw [frontier_compl]
        exact measure_union_null (measure_mono_null Set.inter_subset_left (hU (i + 1)))
          (measure_mono_null Set.inter_subset_right (hprefix i).2)
  have hdis : Pairwise (fun i j => Disjoint (A i) (A j)) := disjoint_disjointed U
  have hdiam (i : ℕ) (a : Seed V) (ha : a ∈ A i) (b : Seed V) (hb : b ∈ A i) : ‖a - b‖ < ε := by
    have ha' := Metric.mem_ball.1 (disjointed_subset U i ha)
    have hb' := Metric.mem_ball.1 (disjointed_subset U i hb)
    calc
      ‖a - b‖ = dist a b := (dist_eq_norm a b).symm
      _ ≤ dist a (z i) + dist b (z i) := dist_triangle_right _ _ _
      _ < ε := by linarith only [ha', hb', (hr i).2, hε]
  have hpcover : (⋃ i, partialSups U i) = Set.univ := by
    apply Set.eq_univ_of_forall
    intro y
    obtain ⟨i, hi⟩ := hz.exists_dist_lt y (show 0 < ε / 8 by positivity)
    exact Set.mem_iUnion.2 ⟨i, le_partialSups U i (Metric.mem_ball.2 (hi.trans (hr i).1))⟩
  have ht : Tendsto (fun i => stdPi V (partialSups U i)) atTop (𝓝 1) := by
    simpa only [Function.comp_def, hpcover, measure_univ] using
      (tendsto_measure_iUnion_atTop (μ := stdPi V) (partialSups_monotone U))
  obtain ⟨N, hN⟩ := (ht.eventually (lt_mem_nhds hη)).exists
  refine ⟨Finset.range (N + 1), A, fun i => (hA i).1, hdis, fun i => (hA i).2, hdiam, ?_⟩
  rw [← measure_biUnion_finset (hdis.set_pairwise _) (fun i _ => (hA i).1)]
  change η < stdPi V (⋃ i ∈ Finset.range (N + 1), disjointed U i)
  rw [biUnion_range_succ_disjointed]
  exact hN

/-- Match the common mass in each Gaussian continuity box, coupling the remainders arbitrarily. -/
theorem seed_grid_coupling (x : (n : ℕ) → Fin n → Seed V)
    (h : ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (x n i)) / n) atTop (𝓝 (∫ z, f z ∂stdPi V)))
    (ε : ℝ) (hε : 0 < ε) :
    ∀ᶠ n in atTop, ∃ γ : Measure (SeedPair V), Marginals (x n) γ ∧
      γ {z | ε ≤ ‖z.1 - z.2‖} ≤ ENNReal.ofReal ε := by
  classical
  let ν : ProbabilityMeasure (Seed V) := ⟨stdPi V, inferInstance⟩
  let μ (n : ℕ) : ProbabilityMeasure (Seed V) :=
    if hn : 0 < n then ⟨seedMeasure (x n), seedMeasure_probability hn (x n)⟩ else ν
  have hμ (n : ℕ) (hn : 0 < n) : (μ n : Measure (Seed V)) = seedMeasure (x n) := by
    simp [μ, hn]
  have hweak : Tendsto μ atTop (𝓝 ν) := by
    apply tendsto_iff_forall_lipschitz_integral_tendsto.2
    intro f _ hLip
    obtain ⟨L, hL⟩ := hLip
    have hp : PseudoLipschitz f (L : ℝ) 0 := by
      intro a b
      simpa only [pow_zero, mul_one, ← Real.dist_eq, ← dist_eq_norm] using hL.dist_le_mul a b
    refine (h f L 0 hp).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    change (∑ i, f (x n i)) / (n : ℝ) = ∫ z, f z ∂(μ n : Measure (Seed V))
    rw [hμ n hn, seedMeasure, integral_smul_atoms]
    simp only [ENNReal.toReal_inv, ENNReal.toReal_natCast, div_eq_mul_inv]
    exact mul_comm _ _
  have hη : 1 - ENNReal.ofReal ε < 1 :=
    ENNReal.sub_lt_self ENNReal.one_ne_top one_ne_zero (ENNReal.ofReal_pos.2 hε).ne'
  obtain ⟨s, A, hA, hdis, hfront, hdiam, hmass⟩ := small_seed_cells (V := V) hε hη
  have hcell (i : ℕ) : Tendsto (fun n => min ((μ n : Measure (Seed V)) (A i)) (stdPi V (A i)))
      atTop (𝓝 (stdPi V (A i))) := by
    have hi : Tendsto (fun n => (μ n : Measure (Seed V)) (A i)) atTop (𝓝 (stdPi V (A i))) :=
      ProbabilityMeasure.tendsto_measure_of_null_frontier_of_tendsto' hweak (hfront i)
    have hc : Tendsto (fun _ : ℕ => stdPi V (A i)) atTop (𝓝 (stdPi V (A i))) := tendsto_const_nhds
    simpa only [min_self] using hi.min hc
  have hsum : Tendsto (fun n => ∑ i ∈ s, min ((μ n : Measure (Seed V)) (A i)) (stdPi V (A i)))
      atTop (𝓝 (∑ i ∈ s, stdPi V (A i))) := tendsto_finsetSum _ fun i _ => hcell i
  filter_upwards [hsum.eventually (lt_mem_nhds hmass), eventually_gt_atTop 0] with n hm hn
  change 1 - ENNReal.ofReal ε < ∑ i ∈ s, min ((μ n : Measure (Seed V)) (A i)) (stdPi V (A i)) at hm
  rw [hμ n hn] at hm
  letI : IsProbabilityMeasure (seedMeasure (x n)) := seedMeasure_probability hn (x n)
  obtain ⟨γ, hf, hs, hγ⟩ := couple_seed_cells (seedMeasure (x n)) (stdPi V) s A hA hdis hdiam
  exact ⟨γ, ⟨⟨measurable_fst, hf⟩, ⟨measurable_snd, hs⟩⟩,
    hγ.trans (tsub_le_iff_tsub_le.2 hm.le)⟩

/-- A diagonal choice of finite box couplings has vanishing displacement in probability. -/
theorem seed_coupling (x : (n : ℕ) → Fin n → Seed V)
    (h : ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (x n i)) / n) atTop (𝓝 (∫ z, f z ∂stdPi V))) :
    ∃ γ : ℕ → Measure (SeedPair V), (∀ n, 0 < n → Marginals (x n) (γ n)) ∧
      CvP γ (fun _ z => ‖z.1 - z.2‖) 0 := by
  classical
  let radius (m : ℕ) : ℝ := 1 / ((m : ℝ) + 1)
  have hr (m : ℕ) : 0 < radius m := by
    dsimp [radius]
    positivity
  have hrmono : Antitone radius := by
    intro i j hij
    dsimp [radius]
    exact div_le_div_of_nonneg_left zero_le_one (by positivity)
      (add_le_add (by exact_mod_cast hij) le_rfl)
  let P (n m : ℕ) := ∃ γ : Measure (SeedPair V), Marginals (x n) γ ∧
    γ {z | radius m ≤ ‖z.1 - z.2‖} ≤ ENNReal.ofReal (radius m)
  let level (n : ℕ) := Nat.findGreatest (P n) n
  have hgrid (m : ℕ) : ∀ᶠ n in atTop, P n m := seed_grid_coupling x h _ (hr m)
  have hex (n : ℕ) : ∃ γ : Measure (SeedPair V),
      (0 < n → Marginals (x n) γ) ∧
      (P n (level n) → γ {z | radius (level n) ≤ ‖z.1 - z.2‖} ≤
        ENNReal.ofReal (radius (level n))) := by
    by_cases hP : P n (level n)
    · obtain ⟨γ, hγ, hbound⟩ := hP
      exact ⟨γ, fun _ => hγ, fun _ => hbound⟩
    · refine ⟨(seedMeasure (x n)).prod (stdPi V), ?_, fun hp => (hP hp).elim⟩
      intro hn
      letI := seedMeasure_probability hn (x n)
      exact ⟨measurePreserving_fst, measurePreserving_snd⟩
  choose γ hγ using hex
  refine ⟨γ, fun n => (hγ n).1, ?_⟩
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨ρ, -, hρ, hρδ⟩ := ENNReal.lt_iff_exists_real_btwn.1 hδ
  have hmin : 0 < min ε ρ := lt_min hε (ENNReal.ofReal_pos.1 hρ)
  obtain ⟨m, hm⟩ := exists_nat_gt (1 / min ε ρ)
  have hrm : radius m < min ε ρ := by
    dsimp [radius]
    apply (div_lt_iff₀ (by positivity)).2
    have hm' := (div_lt_iff₀ hmin).1 hm
    nlinarith
  filter_upwards [hgrid m, eventually_ge_atTop m] with n hn hmn
  have hlevel : m ≤ level n := Nat.le_findGreatest hmn hn
  have hP : P n (level n) := Nat.findGreatest_spec hmn hn
  have hrad := hrmono hlevel
  refine (measure_mono ?_).trans (((hγ n).2 hP).trans
    ((ENNReal.ofReal_le_ofReal (hrad.trans (hrm.le.trans (min_le_right _ _)))).trans hρδ.le))
  intro z hz
  change ε ≤ |‖z.1 - z.2‖ - 0| at hz
  change radius (level n) ≤ ‖z.1 - z.2‖
  rw [sub_zero, abs_of_nonneg (norm_nonneg _)] at hz
  exact hrad.trans (hrm.le.trans ((min_le_left _ _).trans hz))

/-- Flattening the slots preserves their polynomial envelope. -/
private theorem slotsPB_bound {a k : ℕ} {f : (Fin a → Fin k → ℝ) → ℝ}
    (hf : SlotsPB f) :
    Measurable f ∧ ∃ C : ℝ, ∃ d : ℕ, 0 ≤ C ∧ ∀ z, |f z| ≤ C * (1 + ‖z‖)^d := by
  obtain ⟨hm, C, d, hC, hb⟩ := hf
  let pack (z : Fin a → Fin k → ℝ) (b : Fin (a*k)) :=
    z (finProdFinEquiv.symm b).1 (finProdFinEquiv.symm b).2
  have hpack : Measurable pack := measurable_pi_iff.2 fun b =>
    (measurable_pi_apply (finProdFinEquiv.symm b).2).comp
      (measurable_pi_apply (finProdFinEquiv.symm b).1)
  refine ⟨?_, C, d, hC, fun z => ?_⟩
  · simpa only [Function.comp_def, pack, Equiv.symm_apply_apply] using hm.comp hpack
  have hn : ‖pack z‖ ≤ ‖z‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun b =>
    (norm_le_pi_norm (z (finProdFinEquiv.symm b).1) (finProdFinEquiv.symm b).2).trans
      (norm_le_pi_norm z (finProdFinEquiv.symm b).1)
  have h := hb (pack z)
  simp only [pack, Equiv.symm_apply_apply] at h
  exact h.trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hn) d) hC)

/-- A compact set of continuity points admits a common displacement tolerance. -/
private theorem compact_displacement {E : Type*} [NormedAddCommGroup E]
    (f : E → ℝ) {K : Set E} (hK : IsCompact K) (hc : ∀ z ∈ K, ContinuousAt f z)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ d > 0, ∀ z ∈ K, ∀ y, ‖y - z‖ < d → |f y - f z| < ε := by
  classical
  have hlocal (z : K) : ∃ r > 0, ∀ y : E, dist y (z : E) < r → dist (f y) (f z) < ε / 2 := by
    obtain ⟨r, hr, h⟩ := Metric.continuousAt_iff.1 (hc z z.property) _ (half_pos hε)
    exact ⟨r, hr, fun _ hy => h hy⟩
  choose r hr hlocal using hlocal
  obtain ⟨s, hs⟩ := hK.elim_finite_subcover (fun z : K => Metric.ball (z : E) (r z / 2))
    (fun _ => Metric.isOpen_ball) (fun z hz =>
      Set.mem_iUnion.2 ⟨⟨z, hz⟩, Metric.mem_ball_self (half_pos (hr ⟨z, hz⟩))⟩)
  have hsmall (s : Finset K) : ∃ d > 0, ∀ z ∈ s, d ≤ r z / 2 := by
    induction s using Finset.induction_on with
    | empty => exact ⟨1, one_pos, by simp⟩
    | insert z s hz ih =>
      obtain ⟨d, hd, hle⟩ := ih
      refine ⟨min d (r z / 2), lt_min hd (half_pos (hr z)), fun v hv => ?_⟩
      rcases Finset.mem_insert.1 hv with rfl | hv
      · exact min_le_right _ _
      · exact (min_le_left _ _).trans (hle v hv)
  obtain ⟨d, hd, hds⟩ := hsmall s
  refine ⟨d, hd, fun z hz y hy => ?_⟩
  obtain ⟨v, hv⟩ := Set.mem_iUnion.1 (hs hz)
  obtain ⟨hvs, hvz⟩ := Set.mem_iUnion.1 hv
  have hzv : dist z v < r v / 2 := hvz
  have hyv : dist y v < r v := by
    have hyz : dist y z < d := by rwa [dist_eq_norm]
    linarith [dist_triangle y z (v : E), hds v hvs]
  have h1 := hlocal v y hyv
  have h2 := hlocal v z (by linarith [hr v])
  rw [dist_comm (f z) (f v)] at h2
  rw [← Real.dist_eq]
  linarith [dist_triangle (f y) (f v) (f z)]

/-- Positive-width probability suffices for the uniform-integrability limit. -/
private theorem integral_pow_of_cvp_pos {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} {A : ∀ n, Ω n → ℝ}
    (hμ : ∀ n, 0 < n → IsProbabilityMeasure (μ n))
    (hA : CvP μ A 0) (hAm : ∀ n, 0 < n → Measurable (A n)) {p : ℕ} (hp : 0 < p)
    {M : ℝ} (hM : ∀ n, 0 < n → Integrable (fun w => |A n w|^(2*p)) (μ n) ∧
      (∫ w, |A n w|^(2*p) ∂μ n) ≤ M) :
    Tendsto (fun n => ∫ w, |A n w|^p ∂μ n) atTop (𝓝 0) := by
  letI (n : ℕ) : IsProbabilityMeasure (μ (n+1)) := hμ (n+1) (Nat.succ_pos n)
  have hshift : CvP (fun n => μ (n+1)) (fun n => A (n+1)) 0 := fun ε hε =>
    (tendsto_add_atTop_iff_nat 1).2 (hA ε hε)
  have hLp := (VardimReal.tendsto_integral_pow_of_cvp hshift
    (fun n => hAm (n+1) (Nat.succ_pos n)) hp
    (Eventually.of_forall fun n => by simpa only [sub_zero] using hM (n+1) (Nat.succ_pos n))).2
  exact (tendsto_add_atTop_iff_nat 1).1 (by simpa only [sub_zero] using hLp)

/-- Pulling back a probability law along a measure-preserving map preserves unit mass. -/
private theorem probability_of_preserving {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ : Measure α} {ν : Measure β} [IsProbabilityMeasure ν] {g : α → β}
    (hg : MeasurePreserving g μ ν) : IsProbabilityMeasure μ := by
  constructor
  calc
    μ Set.univ = (μ.map g) Set.univ := by rw [Measure.map_apply hg.measurable MeasurableSet.univ, Set.preimage_univ]
    _ = 1 := by rw [hg.map_eq, measure_univ]

/-- Evaluating a good row on paired seeds preserves convergence in every finite mean. -/
theorem tame_pair_transfer {a k : ℕ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    (μ : ∀ n, Measure (Ω n)) (ν : Measure (Fin a → Fin k → ℝ)) [IsProbabilityMeasure ν]
    (U Z : ∀ n, Ω n → Fin a → Fin k → ℝ) (hU : ∀ n, Measurable (U n))
    (hZ : ∀ n, 0 < n → MeasurePreserving (Z n) (μ n) ν)
    (hd : CvP μ (fun n w => ‖U n w - Z n w‖) 0)
    (hm : ∀ b : ℕ, ∃ C : ℝ, ∀ n, 0 < n →
      Integrable (fun w => (1 + ‖U n w‖ + ‖Z n w‖)^b) (μ n) ∧
      (∫ w, (1 + ‖U n w‖ + ‖Z n w‖)^b ∂μ n) ≤ C)
    (f : (Fin a → Fin k → ℝ) → ℝ) (hf : SlotsPB f) (hc : ∀ᵐ z ∂ν, ContinuousAt f z)
    (p : ℕ) (hp : 0 < p) :
    Tendsto (fun n => ∫ w, |f (U n w) - f (Z n w)|^p ∂μ n) atTop (𝓝 0) := by
  obtain ⟨hfmeas, C, d, hC, hfbound⟩ := slotsPB_bound hf
  let A (n : ℕ) (w : Ω n) := f (U n w) - f (Z n w)
  have hAm (n : ℕ) (hn : 0 < n) : Measurable (A n) :=
    (hfmeas.comp (hU n)).sub (hfmeas.comp (hZ n hn).measurable)
  have hA : CvP μ A 0 := by
    intro ε hε
    rw [ENNReal.tendsto_nhds_zero]
    intro τ hτ
    obtain ⟨ρ, -, hρ, hρτ⟩ := ENNReal.lt_iff_exists_real_btwn.1 hτ
    have hρpos : 0 < ρ := ENNReal.ofReal_pos.1 hρ
    let S := {z | ContinuousAt f z}
    have hSm : MeasurableSet S := (IsGδ.setOfPred_continuousAt f).measurableSet
    obtain ⟨K, hKS, hK, hSK⟩ := hSm.exists_isCompact_sdiff_lt (measure_ne_top ν S)
      (ENNReal.ofReal_pos.2 (half_pos hρpos)).ne'
    have hKmass : ν Kᶜ < ENNReal.ofReal (ρ / 2) := by
      have heq : ν Kᶜ = ν (S \ K) := by
        apply measure_congr
        apply Filter.eventuallyEqSet_iff.2
        filter_upwards [hc] with z hz
        change (z ∉ K) ↔ (z ∈ S ∧ z ∉ K)
        simp only [show z ∈ S from hz, true_and]
      rwa [heq]
    obtain ⟨s, hs, hlocal⟩ := compact_displacement f hK (fun z hz => hKS hz) hε
    filter_upwards [eventually_gt_atTop 0,
      ENNReal.tendsto_nhds_zero.1 (hd s hs) _ (ENNReal.ofReal_pos.2 (half_pos hρpos))]
      with n hn hdist
    have hpre : μ n (Z n ⁻¹' Kᶜ) = ν Kᶜ := by
      rw [← (hZ n hn).map_eq, Measure.map_apply (hZ n hn).measurable hK.isClosed.measurableSet.compl]
    calc
      μ n {w | ε ≤ |A n w - 0|} ≤
          μ n ((Z n ⁻¹' Kᶜ) ∪ {w | s ≤ |‖U n w - Z n w‖ - 0|}) := by
        apply measure_mono
        intro w hw
        by_cases hz : Z n w ∈ K
        · right
          change s ≤ |‖U n w - Z n w‖ - 0|
          rw [sub_zero, abs_of_nonneg (norm_nonneg _)]
          apply le_of_not_gt
          intro hw'
          exact (not_lt_of_ge (show ε ≤ |A n w - 0| from hw))
            (by simpa only [A, sub_zero] using hlocal _ hz _ hw')
        · exact Or.inl hz
      _ ≤ μ n (Z n ⁻¹' Kᶜ) + μ n {w | s ≤ |‖U n w - Z n w‖ - 0|} := measure_union_le _ _
      _ ≤ ENNReal.ofReal (ρ / 2) + ENNReal.ofReal (ρ / 2) :=
        add_le_add (hpre.trans_le hKmass.le) hdist
      _ ≤ τ := by
        rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_halves]
        exact hρτ.le
  obtain ⟨M, hM⟩ := hm (d * (2 * p))
  have hhigh (n : ℕ) (hn : 0 < n) :
      Integrable (fun w => |A n w - 0|^(2*p)) (μ n) ∧
      (∫ w, |A n w - 0|^(2*p) ∂μ n) ≤ (2*C)^(2*p) * M := by
    let G (w : Ω n) := (1 + ‖U n w‖ + ‖Z n w‖)^(d * (2 * p))
    have hG : Integrable G (μ n) := (hM n hn).1
    have hdom (w : Ω n) : |A n w - 0|^(2*p) ≤ (2*C)^(2*p) * G w := by
      let R := 1 + ‖U n w‖ + ‖Z n w‖
      have hU' : |f (U n w)| ≤ C * R^d := (hfbound _).trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (le_add_of_nonneg_right (norm_nonneg _)) d) hC)
      have hZR : 1 + ‖Z n w‖ ≤ R := by
        dsimp [R]
        linarith [norm_nonneg (U n w)]
      have hZ' : |f (Z n w)| ≤ C * R^d := (hfbound _).trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) hZR d) hC)
      have hdiff : |A n w - 0| ≤ (2*C) * R^d := by
        rw [sub_zero]
        have ht := norm_sub_le (f (U n w)) (f (Z n w))
        simp only [Real.norm_eq_abs] at ht
        change |f (U n w) - f (Z n w)| ≤ _
        linarith
      calc
        _ ≤ ((2*C) * R^d)^(2*p) := pow_le_pow_left₀ (abs_nonneg _) hdiff _
        _ = _ := by rw [mul_pow, ← pow_mul]
    have hG' := hG.const_mul ((2*C)^(2*p))
    have hae (w : Ω n) : ‖|A n w - 0|^(2*p)‖ ≤ (2*C)^(2*p) * G w := by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact hdom w
    have hmeas : Measurable (fun w => |A n w - 0|^(2*p)) :=
      ((hAm n hn).sub measurable_const).abs.pow_const _
    have hI : Integrable (fun w => |A n w - 0|^(2*p)) (μ n) :=
      hG'.mono' hmeas.aestronglyMeasurable (ae_of_all _ hae)
    refine ⟨hI, (integral_mono hI hG' hdom).trans ?_⟩
    rw [integral_const_mul]
    exact mul_le_mul_of_nonneg_left (hM n hn).2 (by positivity)
  exact integral_pow_of_cvp_pos (fun n hn => probability_of_preserving (hZ n hn))
    hA hAm hp (fun n hn => by simpa only [sub_zero] using hhigh n hn)

/-- Polynomial moments bounded uniformly over the positive widths. -/
private def BoundedMoments {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {E : Type*} [Norm E]
    (μ : ∀ n, Measure (Ω n)) (F : ∀ n, Ω n → E) : Prop :=
  ∀ p : ℕ, ∃ C : ℝ, ∀ n, 0 < n →
    Integrable (fun w => ‖F n w‖^p) (μ n) ∧ (∫ w, ‖F n w‖^p ∂μ n) ≤ C

/-- A moment estimate transports unchanged along its marginal map. -/
private theorem BoundedMoments.comp {Ω Ξ : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    [∀ n, MeasurableSpace (Ξ n)] {E : Type*} [Norm E]
    {μ : ∀ n, Measure (Ω n)} {ν : ∀ n, Measure (Ξ n)} {F : ∀ n, Ξ n → E}
    (hF : BoundedMoments ν F) {g : ∀ n, Ω n → Ξ n}
    (hg : ∀ n, 0 < n → MeasurePreserving (g n) (μ n) (ν n)) :
    BoundedMoments μ (fun n w => F n (g n w)) := by
  intro p
  obtain ⟨C, hC⟩ := hF p
  refine ⟨C, fun n hn => ?_⟩
  obtain ⟨hi, hb⟩ := hC n hn
  refine ⟨(hg n hn).integrable_comp_of_integrable hi, ?_⟩
  rw [← (hg n hn).map_eq] at hb hi
  rwa [integral_map (hg n hn).measurable.aemeasurable hi.aestronglyMeasurable] at hb

/-- Each power of the sup norm is bounded by the sum of the coordinate powers and one. -/
private theorem pi_norm_pow_bound {ι E : Type*} [Fintype ι] [NormedAddCommGroup E]
    (v : ι → E) (p : ℕ) : ‖v‖^p ≤ 1 + ∑ i, ‖v i‖^p := by
  classical
  by_cases hι : Nonempty ι
  · letI := hι
    obtain ⟨i, hi, hmax⟩ := Finset.exists_max_image Finset.univ (fun j => ‖v j‖)
      Finset.univ_nonempty
    have hnorm : ‖v‖ ≤ ‖v i‖ := (pi_norm_le_iff_of_nonneg (norm_nonneg (v i))).2
      (fun j => hmax j (Finset.mem_univ j))
    exact (pow_le_pow_left₀ (norm_nonneg v) hnorm p).trans
      ((Finset.single_le_sum (fun j _ => pow_nonneg (norm_nonneg (v j)) p) hi).trans
        (le_add_of_nonneg_left zero_le_one))
  · have hnorm : ‖v‖ ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).2 fun i => (hι ⟨i⟩).elim
    exact (pow_le_one₀ (norm_nonneg _) hnorm).trans
      (le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => by positivity))

/-- A finite tuple inherits uniform moments from its coordinates. -/
private theorem boundedMoments_pi {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {ι E : Type*}
    [Fintype ι] [NormedAddCommGroup E] [MeasurableSpace E] [BorelSpace E]
    {μ : ∀ n, Measure (Ω n)} (hμ : ∀ n, 0 < n → IsProbabilityMeasure (μ n))
    {F : ι → ∀ n, Ω n → E} (hF : ∀ i n, Measurable (F i n))
    (hb : ∀ i, BoundedMoments μ (F i)) :
    BoundedMoments μ (fun n w i => F i n w) := by
  classical
  intro p
  choose C hC using fun i => hb i p
  refine ⟨1 + ∑ i, C i, fun n hn => ?_⟩
  letI := hμ n hn
  have hcoord (i : ι) := (hC i n hn).1
  have hs : Integrable (fun w => ∑ i, ‖F i n w‖^p) (μ n) :=
    integrable_finsetSum _ fun i _ => hcoord i
  have hd : Integrable (fun w => 1 + ∑ i, ‖F i n w‖^p) (μ n) := (integrable_const 1).add hs
  have hsup : Measurable (Finset.univ.sup fun i w => ‖F i n w‖₊) :=
    Finset.sup_induction (p := Measurable) measurable_const (fun _ h₁ _ h₂ => h₁.sup h₂)
      fun i _ => (hF i n).nnnorm
  have hnorm : Measurable (fun w => ‖fun i => F i n w‖) := by
    have h : (fun w => ‖fun i => F i n w‖) = fun w =>
        ((Finset.univ.sup (fun i w => ‖F i n w‖₊)) w : ℝ) := by
      funext w
      simp [Pi.norm_def, Finset.sup_apply]
    rw [h]
    exact measurable_coe_nnreal_real.comp hsup
  have hi : Integrable (fun w => ‖fun i => F i n w‖^p) (μ n) :=
    hd.mono' (hnorm.pow_const p).aestronglyMeasurable (ae_of_all _ fun w => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact pi_norm_pow_bound (fun i => F i n w) p)
  refine ⟨hi, (integral_mono hi hd fun w => pi_norm_pow_bound (fun i => F i n w) p).trans ?_⟩
  rw [integral_add (integrable_const 1) hs, integral_finsetSum _ (fun i _ => hcoord i)]
  simpa only [integral_const, probReal_univ, one_smul] using
    add_le_add le_rfl (Finset.sum_le_sum fun i _ => (hC i n hn).2)

/-- A polynomial envelope transfers all uniform moments to the dominated observable. -/
private theorem boundedMoments_poly {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {E : Type*}
    [NormedAddCommGroup E] {μ : ∀ n, Measure (Ω n)}
    (hμ : ∀ n, 0 < n → IsProbabilityMeasure (μ n)) {F : ∀ n, Ω n → E}
    (hF : BoundedMoments μ F) {G : ∀ n, Ω n → ℝ} (hG : ∀ n, Measurable (G n))
    {C : ℝ} (hC : 0 ≤ C) {d : ℕ} (hdom : ∀ n w, |G n w| ≤ C * (1 + ‖F n w‖)^d) :
    BoundedMoments μ G := by
  intro p
  obtain ⟨M, hM⟩ := hF (d*p)
  let K : ℝ := C^p * 2^(d*p-1)
  refine ⟨K * (1 + M), fun n hn => ?_⟩
  letI := hμ n hn
  have hK : 0 ≤ K := by
    dsimp [K]
    positivity
  have hb (w : Ω n) : ‖G n w‖^p ≤ K * (1 + ‖F n w‖^(d*p)) := by
    calc
      ‖G n w‖^p ≤ (C * (1 + ‖F n w‖)^d)^p := by
        rw [Real.norm_eq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (hdom n w) p
      _ = C^p * (1 + ‖F n w‖)^(d*p) := by rw [mul_pow, ← pow_mul]
      _ ≤ K * (1 + ‖F n w‖^(d*p)) := by
        have h := add_pow_le (zero_le_one : (0 : ℝ) ≤ 1) (norm_nonneg (F n w)) (d*p)
        rw [one_pow] at h
        simpa only [K, mul_assoc] using mul_le_mul_of_nonneg_left h (pow_nonneg hC p)
  have hd := ((integrable_const (1 : ℝ)).add (hM n hn).1).const_mul K
  have hi : Integrable (fun w => ‖G n w‖^p) (μ n) :=
    hd.mono' ((hG n).norm.pow_const p).aestronglyMeasurable (ae_of_all _ fun w => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact hb w)
  refine ⟨hi, (integral_mono hi hd hb).trans ?_⟩
  rw [integral_const_mul, Pi.add_def, integral_add (integrable_const 1) (hM n hn).1, integral_const,
    probReal_univ, one_smul]
  exact mul_le_mul_of_nonneg_left (add_le_add le_rfl (hM n hn).2) hK

/-- Assemble the anchor and the inner coordinates as a measurable tuple. -/
private theorem measurable_cases {α β : Type*} [MeasurableSpace α] [MeasurableSpace β] {r : ℕ}
    {z : α → β} {y : α → Fin r → β} (hz : Measurable z) (hy : Measurable y) :
    Measurable (fun w (i : Fin (r+1)) => Fin.cases (motive := fun _ => β) (z w) (y w) i) := by
  apply measurable_pi_iff.2
  intro i
  refine Fin.cases (motive := fun i => Measurable (fun w => Fin.cases (motive := fun _ => β) (z w) (y w) i)) ?_ ?_ i
  · simpa only [Fin.cases_zero] using hz
  · intro j
    simpa only [Fin.cases_succ, Function.comp_def] using (measurable_pi_apply j).comp hy

/-- Isolate the anchor in a product of independent slots. -/
private theorem cases_preserving {α : Type*} [MeasurableSpace α] (μ : Measure α)
    [IsFiniteMeasure μ] (r : ℕ) :
    MeasurePreserving (fun w : α × (Fin r → α) => fun i => Fin.cases w.1 w.2 i)
      (μ.prod (Measure.pi fun _ : Fin r => μ)) (Measure.pi fun _ : Fin (r+1) => μ) := by
  have h := (measurePreserving_piFinSuccAbove (α := fun _ : Fin (r+1) => α)
    (fun _ => μ) 0).symm
  have hcases (w : α × (Fin r → α)) :
      (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (r+1) => α) 0).symm w =
        (fun i => Fin.cases w.1 w.2 i) := by
    simp only [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Equiv.coe_fn_mk,
      Fin.insertNth_zero']
    rfl
  exact (funext hcases) ▸ h

/-- Mapping each inner coordinate commutes with integration against its marginal. -/
private theorem integral_cases_map {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ : Measure α} {ν : Measure β} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {g : α → β} (hg : MeasurePreserving g μ ν) {r : ℕ}
    {F : (Fin (r+1) → β) → ℝ} (hF : Measurable F) (z : α) :
    (∫ y : Fin r → α, F (fun i => g (Fin.cases z y i)) ∂(Measure.pi fun _ => μ)) =
      ∫ y : Fin r → β, F (fun i => Fin.cases (g z) y i) ∂(Measure.pi fun _ => ν) := by
  have hmap := measurePreserving_pi (fun _ : Fin r => μ) (fun _ : Fin r => ν) (fun _ => hg)
  have hF' : Measurable (fun y : Fin r → β => F (fun i => Fin.cases (g z) y i)) :=
    hF.comp (measurable_cases measurable_const measurable_id)
  rw [← hmap.map_eq, integral_map hmap.measurable.aemeasurable hF'.aestronglyMeasurable]
  apply integral_congr_ae
  refine ae_of_all _ fun y => congrArg F (funext fun i => ?_)
  refine Fin.cases (motive := fun i => g (Fin.cases z y i) = Fin.cases (g z) (fun j => g (y j)) i)
    ?_ (fun _ => ?_) i <;> rfl

/-- Conditional integration contracts the absolute power by Jensen's inequality. -/
private theorem inner_moment {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {μ : Measure α} {ν : Measure β} [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    {F : α × β → ℝ} (hF : Integrable F (μ.prod ν)) {g : α → ℝ} (hg : Measurable g)
    (heq : ∀ᵐ z ∂μ, g z = ∫ y, F (z,y) ∂ν) (p : ℕ)
    (hp : Integrable (fun w => |F w|^p) (μ.prod ν)) :
    Integrable (fun z => |g z|^p) μ ∧ (∫ z, |g z|^p ∂μ) ≤ ∫ w, |F w|^p ∂(μ.prod ν) := by
  have hle : ∀ᵐ z ∂μ, |g z|^p ≤ ∫ y, |F (z,y)|^p ∂ν := by
    filter_upwards [heq, hF.prod_right_ae, hp.prod_right_ae] with z hz h₁ h₂
    have hnorm : |g z| ≤ ∫ y, |F (z,y)| ∂ν := by
      rw [hz]
      simpa only [Real.norm_eq_abs] using
        (norm_integral_le_integral_norm (μ := ν) (f := fun y => F (z,y)))
    refine (pow_le_pow_left₀ (abs_nonneg _) hnorm p).trans ?_
    exact (convexOn_pow p).map_integral_le (continuous_id.pow p).continuousOn isClosed_Ici
      (ae_of_all _ fun y => abs_nonneg (F (z,y))) h₁.abs h₂
  have hi : Integrable (fun z => |g z|^p) μ :=
    hp.integral_prod_left.mono' (hg.abs.pow_const p).aestronglyMeasurable (hle.mono fun z hz => by
      rwa [Real.norm_eq_abs, abs_of_nonneg (by positivity)])
  refine ⟨hi, (integral_mono_ae hi hp.integral_prod_left hle).trans_eq ?_⟩
  exact (integral_prod _ hp).symm

/-- The first slot of a product law can retain an averaged row with no growth in its moments. -/
private theorem slot_moment {α : Type*} [MeasurableSpace α] {μ : Measure α} [IsProbabilityMeasure μ]
    {r : ℕ} {F : (Fin (r+1) → α) → ℝ}
    (hF : Integrable F (Measure.pi fun _ : Fin (r+1) => μ)) {g : α → ℝ} (hg : Measurable g)
    (heq : ∀ᵐ z ∂μ, g z = ∫ y : Fin r → α, F (fun i => Fin.cases z y i) ∂(Measure.pi fun _ => μ))
    (p : ℕ) (hp : Integrable (fun w => |F w|^p) (Measure.pi fun _ : Fin (r+1) => μ)) :
    Integrable (fun z => |g z|^p) μ ∧
      (∫ z, |g z|^p ∂μ) ≤ ∫ w, |F w|^p ∂(Measure.pi fun _ : Fin (r+1) => μ) := by
  have hsplit := cases_preserving μ r
  have hs := inner_moment (F := fun w => F (fun i => Fin.cases w.1 w.2 i))
    (hsplit.integrable_comp_of_integrable hF) hg heq p
    (hsplit.integrable_comp_of_integrable hp)
  have hmap : (∫ w, |F (fun i => Fin.cases w.1 w.2 i)|^p
          ∂(μ.prod (Measure.pi fun _ : Fin r => μ))) =
        ∫ w, |F w|^p ∂(Measure.pi fun _ : Fin (r+1) => μ) := by
    rw [← hsplit.map_eq] at hp ⊢
    exact (integral_map hsplit.measurable.aemeasurable hp.aestronglyMeasurable).symm
  exact ⟨hs.1, hs.2.trans_eq hmap⟩

/-- The sum of the two norms has bounded moments under a common law. -/
private theorem paired_moments {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {E : Type*}
    [NormedAddCommGroup E] [MeasurableSpace E] [BorelSpace E]
    {μ : ∀ n, Measure (Ω n)} (hμ : ∀ n, 0 < n → IsProbabilityMeasure (μ n))
    {U Z : ∀ n, Ω n → E} (hU : ∀ n, Measurable (U n)) (hZ : ∀ n, Measurable (Z n))
    (hu : BoundedMoments μ U) (hz : BoundedMoments μ Z) :
    BoundedMoments μ (fun n w => 1 + ‖U n w‖ + ‖Z n w‖) := by
  let F : Fin 2 → ∀ n, Ω n → E := ![U,Z]
  have hF : BoundedMoments μ (fun n w i => F i n w) :=
    boundedMoments_pi hμ (fun i n => by fin_cases i <;> first | exact hU n | exact hZ n)
      (fun i => by fin_cases i <;> first | exact hu | exact hz)
  refine boundedMoments_poly hμ hF
    (fun n => (measurable_const.add (hU n).norm).add (hZ n).norm)
    (C := 2) (d := 1) (by norm_num) (fun n w => ?_)
  have h₁ : ‖U n w‖ ≤ ‖fun i => F i n w‖ := norm_le_pi_norm (fun i => F i n w) 0
  have h₂ : ‖Z n w‖ ≤ ‖fun i => F i n w‖ := norm_le_pi_norm (fun i => F i n w) 1
  rw [abs_of_nonneg (by positivity), pow_one]
  linarith

/-- Taking a difference preserves the uniform moments of two paired real observables. -/
private theorem boundedMoments_sub {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {μ : ∀ n, Measure (Ω n)} (hμ : ∀ n, 0 < n → IsProbabilityMeasure (μ n))
    {U Z : ∀ n, Ω n → ℝ} (hU : ∀ n, Measurable (U n)) (hZ : ∀ n, Measurable (Z n))
    (hu : BoundedMoments μ U) (hz : BoundedMoments μ Z) :
    BoundedMoments μ (fun n w => U n w - Z n w) := by
  refine boundedMoments_poly hμ (paired_moments hμ hU hZ hu hz)
    (fun n => (hU n).sub (hZ n)) (C := 1) (d := 1) zero_le_one (fun n w => ?_)
  have h := norm_sub_le (U n w) (Z n w)
  rw [Real.norm_eq_abs (U n w - Z n w)] at h
  have hn : 0 ≤ 1 + ‖U n w‖ + ‖Z n w‖ := by positivity
  rw [Real.norm_eq_abs (1 + ‖U n w‖ + ‖Z n w‖), abs_of_nonneg hn, one_mul, pow_one]
  linarith

/-- Population rows are Borel functions of the anchor seed. -/
private theorem population_measurable (μ : Measure (Seed V)) [IsFiniteMeasure μ] :
    (e : Row 0 V 0) → GoodAt (stdPi V) e → Measurable (population μ e)
  | .vector v, _ => measurable_pi_apply v
  | .scalar s, _ => Fin.elim0 s
  | .mul m _ _, _ => Fin.elim0 m
  | .outer (r := r) f es, he => by
    have hm := (slotsPB_bound he.2.1).1
    have hcases := measurable_cases (r := r)
      (measurable_fst : Measurable (Prod.fst : Seed V × (Fin r → Seed V) → Seed V)) measurable_snd
    have hF : Measurable (fun w : Seed V × (Fin r → Seed V) =>
        f (fun a j => population μ (es j) (Fin.cases w.1 w.2 a))) :=
      hm.comp (measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun j =>
        (population_measurable μ (es j) (he.1 j)).comp ((measurable_pi_apply a).comp hcases))
    exact (hF.stronglyMeasurable.integral_prod_right' (ν := Measure.pi fun _ : Fin r => μ)).measurable

/-- Particle powers integrate to the exact empirical mean, with repetitions included. -/
private theorem empirical_seed_moments (x : (n : ℕ) → Fin n → Seed V)
    (hm : ∀ p : ℕ, ∃ C : ℝ, ∀ n, (∑ i, ‖x n i‖^p) / n ≤ C) :
    BoundedMoments (fun n => seedMeasure (x n)) (fun _ (z : Seed V) => z) := by
  intro p
  obtain ⟨C, hC⟩ := hm p
  refine ⟨C, fun n hn => ?_⟩
  have hdir (i : Fin n) : Integrable (fun z : Seed V => ‖z‖^p) (Measure.dirac (x n i)) :=
    integrable_dirac (by simp)
  have hsum : Integrable (fun z : Seed V => ‖z‖^p) (∑ i, Measure.dirac (x n i)) :=
    integrable_finsetSum_measure.2 fun i _ => hdir i
  have hn₀ : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn.ne'
  refine ⟨hsum.smul_measure (ENNReal.inv_ne_top.2 hn₀), ?_⟩
  calc
    (∫ z : Seed V, ‖z‖^p ∂seedMeasure (x n)) = (∑ i, ‖x n i‖^p) / (n : ℝ) := by
      rw [seedMeasure, integral_smul_measure, integral_finsetSum_measure (fun i _ => hdir i),
        ENNReal.toReal_inv, ENNReal.toReal_natCast, smul_eq_mul, div_eq_mul_inv, mul_comm]
      simp only [integral_dirac]
    _ ≤ C := hC n

/-- The same first-moment estimate controls each coordinate event in the product coupling. -/
private theorem cvp_eval_of_l1 {α : Type*} [MeasurableSpace α] {γ : ℕ → Measure α}
    (hγ : ∀ n, 0 < n → IsProbabilityMeasure (γ n)) {r : ℕ} (i : Fin r)
    {D : ℕ → α → ℝ} (hm : ∀ n, Measurable (D n))
    (hI : ∀ n, 0 < n → Integrable (fun z => |D n z|) (γ n))
    (hlim : Tendsto (fun n => ∫ z, |D n z| ∂γ n) atTop (𝓝 0)) :
    CvP (fun n => Measure.pi fun _ : Fin r => γ n) (fun n w => |D n (w i)|) 0 := by
  apply CvP.of_le (fun ε n => ENNReal.ofReal ((∫ z, |D n z| ∂γ n) / ε))
  · intro ε _
    simpa only [zero_div, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal (hlim.div_const ε)
  · intro ε hε
    filter_upwards [eventually_gt_atTop 0] with n hn
    letI := hγ n hn
    have hmap := measurePreserving_eval (fun _ : Fin r => γ n) i
    have hS : MeasurableSet {z | ε ≤ |D n z|} := measurableSet_le measurable_const (hm n).abs
    simp only [sub_zero, abs_abs]
    change (Measure.pi fun _ : Fin r => γ n) ((fun w => w i) ⁻¹' {z | ε ≤ |D n z|}) ≤ _
    rw [← Measure.map_apply hmap.measurable hS, hmap.map_eq]
    exact Univ.meas_ge_le_ofReal_integral (hI n hn) (fun _ => abs_nonneg _) hε
/-- Integrating inner slots contracts their paired Lᵖ error before the next instruction. -/
theorem population_coupling (x : (n : ℕ) → Fin n → Seed V) (γ : ℕ → Measure (SeedPair V))
    (hmarg : ∀ n, 0 < n → Marginals (x n) (γ n)) (hz : CvP γ (fun _ z => ‖z.1-z.2‖) 0)
    (hm : ∀ p : ℕ, ∃ C : ℝ, ∀ n, (∑ i, ‖x n i‖^p) / n ≤ C)
    (e : Row 0 V 0) (he : GoodAt (stdPi V) e) (p : ℕ) (hp : 0 < p) :
    Tendsto (fun n => ∫ z, |population (seedMeasure (x n)) e z.1 -
      population (stdPi V) e z.2|^p ∂γ n) atTop (𝓝 0) := by
  classical
  let L (e : Row 0 V 0) (n : ℕ) (z : SeedPair V) := population (seedMeasure (x n)) e z.1
  let R (e : Row 0 V 0) (_ : ℕ) (z : SeedPair V) := population (stdPi V) e z.2
  have hγ (n : ℕ) (hn : 0 < n) : IsProbabilityMeasure (γ n) :=
    probability_of_preserving (hmarg n hn).2
  have hL (e : Row 0 V 0) (he : GoodAt (stdPi V) e) (n : ℕ) : Measurable (L e n) := by
    haveI : IsFiniteMeasure (seedMeasure (x n)) := by
      rcases eq_or_ne n 0 with rfl | hn
      · have hzero : seedMeasure (x 0) = 0 := by simp [seedMeasure]
        rw [hzero]
        infer_instance
      · letI := seedMeasure_probability (hn := Nat.pos_of_ne_zero hn) (x := x n)
        infer_instance
    exact (population_measurable _ e he).comp measurable_fst
  have hR (e : Row 0 V 0) (he : GoodAt (stdPi V) e) (n : ℕ) : Measurable (R e n) :=
    (population_measurable _ e he).comp measurable_snd
  have hleft : BoundedMoments γ (fun _ (z : SeedPair V) => z.1) :=
    (empirical_seed_moments x hm).comp (fun n hn => (hmarg n hn).1)
  have hright : BoundedMoments γ (fun _ (z : SeedPair V) => z.2) := by
    have hstd : BoundedMoments (fun _ => stdPi V) (fun _ (z : Seed V) => z) := by
      intro b
      have hi : Integrable (fun z : Seed V => ‖z‖^b) (stdPi V) := by
        refine GenX.NonSmooth.integrable_of_bound (C := 1) (p := b)
          (continuous_norm.pow b).measurable (fun z => ?_)
        rw [one_mul, abs_of_nonneg (pow_nonneg (norm_nonneg z) _)]
        exact pow_le_pow_left₀ (norm_nonneg z) (le_add_of_nonneg_left zero_le_one) b
      exact ⟨∫ z : Seed V, ‖z‖^b ∂stdPi V, fun _ _ => ⟨hi, le_rfl⟩⟩
    exact hstd.comp (fun n hn => (hmarg n hn).2)
  suffices h : ∀ e : Row 0 V 0, GoodAt (stdPi V) e →
      BoundedMoments γ (L e) ∧ BoundedMoments γ (R e) ∧
        ∀ p : ℕ, 0 < p → Tendsto (fun n => ∫ z, |L e n z - R e n z|^p ∂γ n) atTop (𝓝 0) by
    exact (h e he).2.2 p hp
  intro e'
  induction e' with
  | vector v =>
    intro _
    have hv (s : Seed V) : |s v| ≤ 1 + ‖s‖ := by
      have h := norm_le_pi_norm s v
      rw [Real.norm_eq_abs] at h
      linarith
    have hvL : BoundedMoments γ (L (.vector v)) := boundedMoments_poly hγ hleft
      (hL (.vector v) trivial) (C := 1) (d := 1) zero_le_one (fun _ z => by simpa only [L, population, one_mul, pow_one] using hv z.1)
    have hvR : BoundedMoments γ (R (.vector v)) := boundedMoments_poly hγ hright
      (hR (.vector v) trivial) (C := 1) (d := 1) zero_le_one (fun _ z => by simpa only [R, population, one_mul, pow_one] using hv z.2)
    refine ⟨hvL, hvR, fun q hq => ?_⟩
    have hvD : CvP γ (fun n z => L (.vector v) n z - R (.vector v) n z) 0 := by
      apply CvP.of_le (fun ε n => γ n {z | ε ≤ |‖z.1 - z.2‖ - 0|}) hz
      intro ε _
      exact Eventually.of_forall fun n => measure_mono fun z hz' => by
        have hcoord := norm_le_pi_norm (z.1 - z.2) v
        rw [Real.norm_eq_abs, Pi.sub_apply] at hcoord
        change ε ≤ |z.1 v - z.2 v - 0| at hz'
        change ε ≤ |‖z.1 - z.2‖ - 0|
        rw [sub_zero] at hz' ⊢
        rw [abs_of_nonneg (norm_nonneg _)]
        exact hz'.trans hcoord
    obtain ⟨C, hC⟩ := boundedMoments_sub hγ (hL (.vector v) trivial) (hR (.vector v) trivial) hvL hvR (2*q)
    exact integral_pow_of_cvp_pos hγ hvD (fun n _ => (hL (.vector v) trivial n).sub (hR (.vector v) trivial n)) hq
      (fun n hn => by simpa only [Real.norm_eq_abs] using hC n hn)
  | scalar s => exact Fin.elim0 s
  | mul m _ _ _ => exact Fin.elim0 m
  | @outer r k f es ih =>
    intro he'
    obtain ⟨hf, C, d, hC, hb⟩ := slotsPB_bound he'.2.1
    have hchild (j : Fin k) := ih j (he'.1 j)
    let P (n : ℕ) := Measure.pi fun _ : Fin (r+1) => γ n
    have hP (n : ℕ) (hn : 0 < n) : IsProbabilityMeasure (P n) := by
      letI := hγ n hn
      dsimp [P]
      infer_instance
    let U (n : ℕ) (w : Fin (r+1) → SeedPair V) (a : Fin (r+1)) (j : Fin k) := L (es j) n (w a)
    let Z (n : ℕ) (w : Fin (r+1) → SeedPair V) (a : Fin (r+1)) (j : Fin k) := R (es j) n (w a)
    have hUm (n : ℕ) : Measurable (U n) := measurable_pi_iff.2 fun a =>
      measurable_pi_iff.2 fun j => (hL _ (he'.1 j) n).comp (measurable_pi_apply a)
    have hZm (n : ℕ) : Measurable (Z n) := measurable_pi_iff.2 fun a =>
      measurable_pi_iff.2 fun j => (hR _ (he'.1 j) n).comp (measurable_pi_apply a)
    have hEval (a : Fin (r+1)) (n : ℕ) (hn : 0 < n) :
        MeasurePreserving (fun w : Fin (r+1) → SeedPair V => w a) (P n) (γ n) := by
      letI := hγ n hn
      exact measurePreserving_eval (fun _ : Fin (r+1) => γ n) a
    have hU : BoundedMoments P U := boundedMoments_pi hP
      (fun a n => (measurable_pi_apply a).comp (hUm n)) (fun a => boundedMoments_pi hP
        (fun j n => (hL _ (he'.1 j) n).comp (measurable_pi_apply a))
        (fun j => (hchild j).1.comp (hEval a)))
    have hZ : BoundedMoments P Z := boundedMoments_pi hP
      (fun a n => (measurable_pi_apply a).comp (hZm n)) (fun a => boundedMoments_pi hP
        (fun j n => (hR _ (he'.1 j) n).comp (measurable_pi_apply a))
        (fun j => (hchild j).2.1.comp (hEval a)))
    let Z₀ (s : Fin (r+1) → Seed V) (a : Fin (r+1)) (j : Fin k) := population (stdPi V) (es j) (s a)
    let P₀ := Measure.pi fun _ : Fin (r+1) => stdPi V
    let ν := P₀.map Z₀
    have hZ₀ : Measurable Z₀ := measurable_pi_iff.2 fun a =>
      measurable_pi_iff.2 fun j => (population_measurable _ _ (he'.1 j)).comp (measurable_pi_apply a)
    letI : IsProbabilityMeasure ν := ⟨by
      rw [show ν = P₀.map Z₀ from rfl, Measure.map_apply hZ₀ MeasurableSet.univ, Set.preimage_univ]
      exact measure_univ⟩
    have hZlaw (n : ℕ) (hn : 0 < n) : MeasurePreserving (Z n) (P n) ν := by
      letI := hγ n hn
      have hmp := measurePreserving_pi (fun _ : Fin (r+1) => γ n)
        (fun _ : Fin (r+1) => stdPi V) (fun _ => (hmarg n hn).2)
      exact (show MeasurePreserving Z₀ P₀ ν from ⟨hZ₀, rfl⟩).comp hmp
    have hcont : ∀ᵐ z ∂ν, ContinuousAt f z :=
      (ae_map_iff hZ₀.aemeasurable (IsGδ.setOfPred_continuousAt f).measurableSet).2 he'.2.2
    have hcoord (a : Fin (r+1)) (j : Fin k) :
        CvP P (fun n w => |U n w a j - Z n w a j|) 0 := by
      have hdiff := boundedMoments_sub hγ (hL _ (he'.1 j)) (hR _ (he'.1 j))
        (hchild j).1 (hchild j).2.1
      obtain ⟨_, hI⟩ := hdiff 1
      exact cvp_eval_of_l1 (D := fun n z => L (es j) n z - R (es j) n z) hγ a
        (fun n => (hL _ (he'.1 j) n).sub (hR _ (he'.1 j) n))
        (fun n hn => by simpa only [Real.norm_eq_abs, pow_one] using (hI n hn).1)
        (by simpa only [pow_one] using (hchild j).2.2 1 Nat.one_pos)
    have hsum₁ (a : Fin (r+1)) : CvP P (fun n w => ∑ j, |U n w a j - Z n w a j|) 0 := by
      simpa only [Finset.sum_const_zero] using
        (CvP.finset_sum Finset.univ (fun j _ => hcoord a j))
    have hsum : CvP P (fun n w => ∑ a, ∑ j, |U n w a j - Z n w a j|) 0 := by
      simpa only [Finset.sum_const_zero] using
        (CvP.finset_sum Finset.univ (fun a _ => hsum₁ a))
    have hdist : CvP P (fun n w => ‖U n w - Z n w‖) 0 := by
      refine cvp_zero_of_le_on (G := fun _ => Set.univ) hsum ?_ ?_
      · simpa only [Set.compl_univ, measure_empty] using
          (tendsto_const_nhds : Tendsto (fun _ : ℕ => (0 : ℝ≥0∞)) atTop (𝓝 0))
      refine Eventually.of_forall fun n w _ => ?_
      rw [abs_of_nonneg (norm_nonneg _)]
      refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun a => ?_
      have hinner : ‖(U n w - Z n w) a‖ ≤ ∑ j, |U n w a j - Z n w a j| := by
        refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
        simp only [Pi.sub_apply, Real.norm_eq_abs]
        exact Finset.single_le_sum (fun j _ => abs_nonneg (U n w a j - Z n w a j)) (Finset.mem_univ j)
      exact hinner.trans (Finset.single_le_sum (fun a _ => Finset.sum_nonneg fun j _ =>
        abs_nonneg (U n w a j - Z n w a j)) (Finset.mem_univ a))
    have hmom (b : ℕ) : ∃ C : ℝ, ∀ n, 0 < n →
        Integrable (fun w => (1 + ‖U n w‖ + ‖Z n w‖)^b) (P n) ∧
        (∫ w, (1 + ‖U n w‖ + ‖Z n w‖)^b ∂P n) ≤ C := by
      have hnorm (n : ℕ) (w : Fin (r+1) → SeedPair V) :
          ‖(1 + ‖U n w‖ + ‖Z n w‖)‖ = 1 + ‖U n w‖ + ‖Z n w‖ :=
        Real.norm_of_nonneg (by positivity)
      simpa only [hnorm] using paired_moments hP hUm hZm hU hZ b
    let F (n : ℕ) (w : Fin (r+1) → SeedPair V) := f (U n w)
    let G (n : ℕ) (w : Fin (r+1) → SeedPair V) := f (Z n w)
    have hF (n : ℕ) : Measurable (F n) := hf.comp (hUm n)
    have hG (n : ℕ) : Measurable (G n) := hf.comp (hZm n)
    have hFm : BoundedMoments P F := boundedMoments_poly hP hU hF hC (fun n w => hb (U n w))
    have hGm : BoundedMoments P G := boundedMoments_poly hP hZ hG hC (fun n w => hb (Z n w))
    have hLi (n : ℕ) (hn : 0 < n) (z : SeedPair V) :
        L (.outer f es) n z = ∫ y : Fin r → SeedPair V, F n (fun i => Fin.cases z y i)
          ∂(Measure.pi fun _ => γ n) := by
      letI := hγ n hn
      letI := seedMeasure_probability (hn := hn) (x := x n)
      exact (integral_cases_map (hmarg n hn).1
        (hf.comp (measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun j =>
          (population_measurable _ _ (he'.1 j)).comp (measurable_pi_apply a))) z).symm
    have hRi (n : ℕ) (hn : 0 < n) (z : SeedPair V) :
        R (.outer f es) n z = ∫ y : Fin r → SeedPair V, G n (fun i => Fin.cases z y i)
          ∂(Measure.pi fun _ => γ n) := by
      letI := hγ n hn
      exact (integral_cases_map (hmarg n hn).2 (hf.comp hZ₀) z).symm
    have havg {H : ℕ → (Fin (r+1) → SeedPair V) → ℝ} {a : ℕ → SeedPair V → ℝ}
        (hHm : ∀ n, Measurable (H n)) (hH : BoundedMoments P H) (ha : ∀ n, Measurable (a n))
        (heq : ∀ n, 0 < n → ∀ z, a n z = ∫ y : Fin r → SeedPair V,
          H n (fun i => Fin.cases z y i) ∂(Measure.pi fun _ => γ n)) :
        BoundedMoments γ a := by
      intro b
      obtain ⟨M, hM⟩ := hH b
      obtain ⟨_, h₁⟩ := hH 1
      refine ⟨M, fun n hn => ?_⟩
      letI := hγ n hn
      have hI : Integrable (H n) (P n) := (integrable_norm_iff (hHm n).aestronglyMeasurable).1
        (by simpa only [pow_one] using (h₁ n hn).1)
      have hJ := slot_moment hI (ha n) (ae_of_all _ (heq n hn)) b
        (by simpa only [Real.norm_eq_abs] using (hM n hn).1)
      exact ⟨by simpa only [Real.norm_eq_abs] using hJ.1,
        (by simpa only [Real.norm_eq_abs] using hJ.2.trans (hM n hn).2)⟩
    refine ⟨havg hF hFm (hL _ he') hLi, havg hG hGm (hR _ he') hRi, fun q hq => ?_⟩
    have hlim := tame_pair_transfer P ν U Z hUm hZlaw hdist hmom f he'.2.1 hcont q hq
    obtain ⟨_, hF₁⟩ := hFm 1
    obtain ⟨_, hG₁⟩ := hGm 1
    obtain ⟨_, hDq⟩ := boundedMoments_sub hP hF hG hFm hGm q
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
      (Eventually.of_forall fun n => integral_nonneg fun z => pow_nonneg (abs_nonneg _) q) ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    letI := hγ n hn
    have hIF : Integrable (F n) (P n) := (integrable_norm_iff (hF n).aestronglyMeasurable).1
      (by simpa only [pow_one] using (hF₁ n hn).1)
    have hIG : Integrable (G n) (P n) := (integrable_norm_iff (hG n).aestronglyMeasurable).1
      (by simpa only [pow_one] using (hG₁ n hn).1)
    have hsplit := cases_preserving (γ n) r
    have hE : ∀ᵐ z ∂γ n, L (.outer f es) n z - R (.outer f es) n z =
        ∫ y : Fin r → SeedPair V, (F n (fun i => Fin.cases z y i) - G n (fun i => Fin.cases z y i))
          ∂(Measure.pi fun _ => γ n) := by
      filter_upwards [(hsplit.integrable_comp_of_integrable hIF).prod_right_ae,
        (hsplit.integrable_comp_of_integrable hIG).prod_right_ae] with z hzF hzG
      have hzF' : Integrable (fun y : Fin r → SeedPair V => F n (fun i => Fin.cases z y i))
          (Measure.pi fun _ => γ n) := hzF
      have hzG' : Integrable (fun y : Fin r → SeedPair V => G n (fun i => Fin.cases z y i))
          (Measure.pi fun _ => γ n) := hzG
      rw [hLi n hn z, hRi n hn z, integral_sub hzF' hzG']
    exact (slot_moment (hIF.sub hIG) ((hL _ he' n).sub (hR _ he' n)) hE q
      (by simpa only [Real.norm_eq_abs, Pi.sub_apply] using (hDq n hn).1)).2

/-- Integrating the inner Gaussian slots preserves polynomial growth in the anchor. -/
private theorem population_pb : (e : Row 0 V 0) → GoodAt (stdPi V) e →
    GenX.NonSmooth.PB (population (stdPi V) e)
  | .vector v, _ => GenX.NonSmooth.PB.coord v
  | .scalar s, _ => Fin.elim0 s
  | .mul m _ _, _ => Fin.elim0 m
  | .outer (r := r) (k := k) f es, he => by
    classical
    choose hm C q hC hb using fun j => population_pb (es j) (he.1 j)
    obtain ⟨_, A, s, hA, hf⟩ := he.2.1
    let C₀ := ∑ j, C j
    let Q := ∑ j, q j
    have hC₀ : 0 ≤ C₀ := Finset.sum_nonneg fun j _ => hC j
    let K (w : Seed V × (Fin r → Seed V)) :=
      f (fun a j => population (stdPi V) (es j) (Fin.cases w.1 w.2 a))
    have hcm (a : Fin (r + 1)) :
        Measurable (fun w : Seed V × (Fin r → Seed V) => (Fin.cases w.1 w.2 a : Seed V)) := by
      rcases Fin.eq_zero_or_eq_succ a with rfl | ⟨b, rfl⟩
      · exact measurable_fst
      · exact (measurable_pi_apply b).comp measurable_snd
    have hK : Measurable K := (GoodAt.borel (.outer f es) he).1.comp
      (measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun j => (hm j).comp (hcm a))
    let P := A * (1 + C₀) ^ s
    let d := Q * s
    have hP : 0 ≤ P := by
      dsimp only [P]
      positivity
    have hKg (w : Seed V × (Fin r → Seed V)) : |K w| ≤ P * (1 + ‖w‖) ^ d := by
      let z (b : Fin ((r + 1) * k)) :=
        population (stdPi V) (es (finProdFinEquiv.symm b).2)
          (Fin.cases w.1 w.2 (finProdFinEquiv.symm b).1)
      have hslot (a : Fin (r + 1)) : ‖(Fin.cases w.1 w.2 a : Seed V)‖ ≤ ‖w‖ := by
        rw [Prod.norm_def]
        rcases Fin.eq_zero_or_eq_succ a with rfl | ⟨b, rfl⟩
        · exact le_max_left _ _
        · exact (norm_le_pi_norm w.2 b).trans (le_max_right _ _)
      have hz : ‖z‖ ≤ C₀ * (1 + ‖w‖) ^ Q := by
        refine (pi_norm_le_iff_of_nonneg (mul_nonneg hC₀ (by positivity))).2 fun b => ?_
        let j := (finProdFinEquiv.symm b).2
        let a := (finProdFinEquiv.symm b).1
        have hjC : C j ≤ C₀ := Finset.single_le_sum (f := C) (fun l _ => hC l) (Finset.mem_univ j)
        have hjq : q j ≤ Q := Finset.single_le_sum (f := q) (fun l _ => Nat.zero_le (q l)) (Finset.mem_univ j)
        rw [Real.norm_eq_abs]
        calc |z b| ≤ C j * (1 + ‖(Fin.cases w.1 w.2 a : Seed V)‖) ^ q j := hb j _
          _ ≤ C j * (1 + ‖w‖) ^ q j := mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (hslot a)) _) (hC j)
          _ ≤ C₀ * (1 + ‖w‖) ^ Q := mul_le_mul hjC
            (pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg w)) hjq)
            (by positivity) hC₀
      have hw : 1 ≤ (1 + ‖w‖) ^ Q := one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg w))
      have hsum : 1 + ‖z‖ ≤ (1 + C₀) * (1 + ‖w‖) ^ Q := by
        calc 1 + ‖z‖ ≤ (1 + ‖w‖) ^ Q + C₀ * (1 + ‖w‖) ^ Q := add_le_add hw hz
          _ = (1 + C₀) * (1 + ‖w‖) ^ Q := by ring
      calc |K w| ≤ A * (1 + ‖z‖) ^ s := by
            simpa only [K, z, Equiv.symm_apply_apply] using hf z
        _ ≤ A * ((1 + C₀) * (1 + ‖w‖) ^ Q) ^ s :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsum s) hA
        _ = P * (1 + ‖w‖) ^ d := by simp only [P, d, mul_pow, pow_mul, mul_assoc]
    let ν := Measure.pi fun _ : Fin r => stdPi V
    let W (y : Fin r → Seed V) := ∏ a, (1 + ‖y a‖) ^ d
    have hW : Integrable W ν := Integrable.fintype_prod
      (f := fun (_ : Fin r) (y : Seed V) => (1 + ‖y‖) ^ d)
      (fun _ => integrable_one_add_norm_pow_stdPi V d)
    have hW₀ : 0 ≤ ∫ y, W y ∂ν := integral_nonneg fun y =>
      Finset.prod_nonneg fun _ _ => pow_nonneg (by positivity) d
    refine ⟨(hK.stronglyMeasurable.integral_prod_right' (ν := ν)).measurable,
      P * (∫ y, W y ∂ν), d, mul_nonneg hP hW₀, fun x => ?_⟩
    have hdom (y : Fin r → Seed V) : |K (x, y)| ≤ (P * (1 + ‖x‖) ^ d) * W y := by
      have hsplit := (Outer.one_add_norm_prod_le x y).trans
        (mul_le_mul_of_nonneg_left (Outer.one_add_norm_pi_le y) (by positivity))
      calc |K (x, y)| ≤ P * (1 + ‖(x, y)‖) ^ d := hKg _
        _ ≤ P * ((1 + ‖x‖) * ∏ a, (1 + ‖y a‖)) ^ d :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsplit d) hP
        _ = (P * (1 + ‖x‖) ^ d) * W y := by
          simp only [W, Finset.prod_pow, mul_pow, mul_assoc]
    have hi := hW.const_mul (P * (1 + ‖x‖) ^ d)
    change |∫ y, K (x, y) ∂ν| ≤ (P * (∫ y, W y ∂ν)) * (1 + ‖x‖) ^ d
    calc |∫ y, K (x, y) ∂ν| ≤ ∫ y, |K (x, y)| ∂ν := abs_integral_le_integral_abs
      _ ≤ ∫ y, (P * (1 + ‖x‖) ^ d) * W y ∂ν :=
        integral_mono_of_nonneg (Eventually.of_forall fun _ => abs_nonneg _) hi
          (Eventually.of_forall hdom)
      _ = (P * (∫ y, W y ∂ν)) * (1 + ‖x‖) ^ d := by
        rw [integral_const_mul]
        ring

/-- Integration over the empirical seed law is a finite average. -/
private theorem integrate_seedMeasure {n : ℕ} (hn : 0 < n) (x : Fin n → Seed V) (g : Seed V → ℝ) :
    Integrable g (seedMeasure x) ∧ (∫ z, g z ∂seedMeasure x) = (∑ i, g (x i)) / n := by
  have hi : ∀ i ∈ (Finset.univ : Finset (Fin n)), Integrable g (Measure.dirac (x i)) :=
    fun i _ => integrable_dirac (by simp)
  have hn' : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn.ne'
  refine ⟨(integrable_finsetSum_measure.2 hi).smul_measure (ENNReal.inv_ne_top.2 hn'), ?_⟩
  rw [seedMeasure, integral_smul_measure, integral_finsetSum_measure hi]
  simp only [integral_dirac, ENNReal.toReal_inv, ENNReal.toReal_natCast, smul_eq_mul, div_eq_mul_inv, mul_comm]

/-- A finite joint selection on empirical Gaussian seeds inherits a.e.-continuous quadrature. -/
theorem good_quadrature (x : (n : ℕ) → Fin n → Seed V)
    (hx : ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (x n i)) / n) atTop (𝓝 (∫ z, f z ∂stdPi V)))
    (es : Fin D → Row 0 V 0) (he : ∀ j, GoodAt (stdPi V) (es j))
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    Tendsto (fun n => (∑ i, f (fun j => (es j).eval
      (initial Fin.elim0 (x n, fun e => Fin.elim0 e.1)) i)) / n) atTop
      (𝓝 (∫ z, f (fun j => population (stdPi V) (es j) z) ∂stdPi V)) := by
  obtain ⟨γ, hγ, hz⟩ := seed_coupling x hx
  have hm (b : ℕ) : ∃ C : ℝ, ∀ n, (∑ i, ‖x n i‖ ^ b) / n ≤ C := by
    let M (n : ℕ) := (∑ i, (1 + ‖x n i‖) ^ (b + 1)) / (n : ℝ)
    have hM : Tendsto M atTop (𝓝 (∫ z : Seed V, (1 + ‖z‖) ^ (b + 1) ∂stdPi V)) :=
      hx _ _ _ (Limits.pseudoLipschitz_one_add_norm_pow b)
    obtain ⟨C, hC⟩ := isBounded_iff_forall_norm_le.1 (Metric.isBounded_range_of_tendsto M hM)
    refine ⟨C, fun n => ?_⟩
    calc (∑ i, ‖x n i‖ ^ b) / (n : ℝ) ≤ M n := by
          apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
          refine Finset.sum_le_sum fun i _ => ?_
          exact (pow_le_pow_left₀ (norm_nonneg _) (le_add_of_nonneg_left zero_le_one) b).trans
            (pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg _)) (Nat.le_succ b))
      _ ≤ C := (le_abs_self _).trans (hC _ ⟨n, rfl⟩)
  let e := Row.point f es
  have he' : GoodAt (stdPi V) e := by
    refine ⟨he, ?_, Eventually.of_forall fun _ => ?_⟩
    · exact GenX.NonSmooth.PB.comp_pl hf (fun j => GenX.NonSmooth.PB.coord (finProdFinEquiv (0, j)))
    · exact (hf.continuous.comp (continuous_apply (0 : Fin 1))).continuousAt
  let U (n : ℕ) := population (seedMeasure (x n)) e
  let Z := population (stdPi V) e
  have hZ : Integrable Z (stdPi V) := by
    obtain ⟨hZm, C, q, _, hbound⟩ := population_pb e he'
    exact integrable_stdPi_of_growth hZm.aestronglyMeasurable hbound
  have hpop (z : Seed V) : Z z = f (fun j => population (stdPi V) (es j) z) := by
    simp [Z, e, Row.point, population, integral_const]
  have hdiff := population_coupling x γ hγ hz hm e he' 1 Nat.one_pos
  let A (n : ℕ) := (∑ i, f (fun j => (es j).eval
    (initial Fin.elim0 (x n, fun b => Fin.elim0 b.1)) i)) / (n : ℝ)
  have hmean (n : ℕ) (hn : 0 < n) : (∫ z, U n z ∂seedMeasure (x n)) = A n := by
    rw [(integrate_seedMeasure hn (x n) (U n)).2]
    unfold A
    apply congrArg (fun s : ℝ => s / (n : ℝ))
    refine Finset.sum_congr rfl fun i _ => ?_
    let draw : PrimitiveDraw 0 V n := (x n, fun b => Fin.elim0 b.1)
    change population (seedMeasure draw.1) e (draw.1 i) = _
    rw [← empirical_population draw e (GoodAt.borel e he') i]
    simp [e, Row.point, Row.eval]
    rfl
  have hbound (n : ℕ) (hn : 0 < n) :
      |A n - (∫ z, Z z ∂stdPi V)| ≤ ∫ z, |U n z.1 - Z z.2| ^ (1 : ℕ) ∂γ n := by
    have hU := (integrate_seedMeasure hn (x n) (U n)).1
    have hi : Integrable (fun z : SeedPair V => U n z.1) (γ n) :=
      (hγ n hn).1.integrable_comp_of_integrable hU
    have hj : Integrable (fun z : SeedPair V => Z z.2) (γ n) :=
      (hγ n hn).2.integrable_comp_of_integrable hZ
    have hleft : (∫ z, U n z.1 ∂γ n) = ∫ z, U n z ∂seedMeasure (x n) :=
      (hγ n hn).1.hasLaw.integral_comp hU.aestronglyMeasurable
    have hright : (∫ z, Z z.2 ∂γ n) = ∫ z, Z z ∂stdPi V :=
      (hγ n hn).2.hasLaw.integral_comp hZ.aestronglyMeasurable
    rw [← hmean n hn, ← hleft, ← hright, ← integral_sub hi hj]
    simp only [pow_one]
    exact abs_integral_le_integral_abs
  change Tendsto A atTop (𝓝 (∫ z, f (fun j => population (stdPi V) (es j) z) ∂stdPi V))
  simp_rw [← hpop]
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 hdiff ε hε
  refine ⟨max N 1, fun n hn => ?_⟩
  rw [Real.dist_eq]
  refine (hbound n (lt_of_lt_of_le Nat.zero_lt_one ((le_max_right N 1).trans hn))).trans_lt ?_
  have hsmall := hN n ((le_max_left N 1).trans hn)
  rw [Real.dist_eq, sub_zero] at hsmall
  exact (le_abs_self _).trans_lt hsmall

/-- Finite Gaussian quadrature on independent widths gives summable failures at each fixed tolerance. -/
theorem seed_transfer_complete (F : (n : ℕ) → (Fin n → Seed V) → ℝ) (a : ℝ)
    (hm : ∀ n, Measurable (F n))
    (h : ∀ x : (n : ℕ) → Fin n → Seed V,
      (∀ (g : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz g L p →
        Tendsto (fun n => (∑ i, g (x n i)) / n) atTop (𝓝 (∫ z, g z ∂stdPi V))) →
      Tendsto (fun n => F n (x n)) atTop (𝓝 a)) :
    Rate.CvI Rate.SummableRate (fun n => Limits.weightLaw n V) F a := by
  let μ := fun n => primitiveLaw 0 V n
  have hX (n : ℕ) : MeasurePreserving (fun ω : ∀ m, PrimitiveDraw 0 V m => ω n)
      (Measure.infinitePi μ) (μ n) := measurePreserving_eval_infinitePi μ n
  have hpath : ∀ᵐ ω ∂(Measure.infinitePi μ),
      Tendsto (fun n => F n (ω n).1) atTop (𝓝 a) := by
    filter_upwards [seed_quadrature _ hX] with ω hω
    exact h (fun n => (ω n).1) hω
  have hcomplete := (ProgramsAS.ae_tendsto_product_iff (μ := μ)
    (X := fun n x => F n x.1) (fun n => (hm n).comp measurable_fst)).1 hpath
  intro ε hε
  have hprob (n : ℕ) : μ n {x | ε ≤ |F n x.1 - a|} =
      Limits.weightLaw n V {x | ε ≤ |F n x - a|} := by
    have hfst : MeasurePreserving Prod.fst (μ n) (Limits.weightLaw n V) := measurePreserving_fst
    exact hfst.measure_preimage
      (measurableSet_le measurable_const ((hm n).sub_const a).abs).nullMeasurableSet
  simpa only [Rate.SummableRate, ← hprob] using hcomplete ε hε

/-- Each finite row is Borel in the seed array. -/
private theorem measurable_seed_row (n : ℕ) : (e : Row 0 V 0) →
    e.kernels (fun f => Measurable f) → (i : Fin n) →
    Measurable (fun x : Fin n → Seed V => e.eval
      (initial Fin.elim0 (x, fun b => Fin.elim0 b.1)) i)
  | .vector v, _, i => (measurable_pi_apply v).comp (measurable_pi_apply i)
  | .scalar s, _, _ => Fin.elim0 s
  | .mul m _ _, _, _ => Fin.elim0 m
  | .outer (r := r) f es, he, i => by
    simp only [Row.eval]
    refine (Finset.measurable_sum _ fun b _ => he.1.comp ?_).div_const ((n : ℝ) ^ r)
    exact measurable_pi_iff.2 fun a => measurable_pi_iff.2 fun j =>
      measurable_seed_row n (es j) (he.2 j) (Fin.cases i b a)

/-- Finite empirical evaluation needs only Borel instruction kernels and a Borel test. -/
theorem measurable_readout (es : Fin D → Row 0 V 0) (he : ∀ j, (es j).kernels (fun f => Measurable f))
    {f : (Fin D → ℝ) → ℝ} (hf : Measurable f) (n : ℕ) :
    Measurable (fun x : Fin n → Seed V => (∑ i, f (fun j => (es j).eval
      (initial Fin.elim0 (x, fun e => Fin.elim0 e.1)) i)) / n) := by
  refine (Finset.measurable_sum _ fun i _ => hf.comp ?_).div_const (n : ℝ)
  exact measurable_pi_iff.2 fun j => measurable_seed_row n (es j) (he j) i

open GenX.NonSmooth

/-- Flattening the slots preserves the kernel's polynomial bound. -/
private theorem slotsPB_of_pl {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    (hf : KernelPL f) : SlotsPB f := by
  obtain ⟨L, p, h⟩ := hf
  let expand (z : Fin ((r+1)*k) → ℝ) (a : Fin (r+1)) (j : Fin k) :=
    z (finProdFinEquiv (a, j))
  have hcont : Continuous expand :=
    continuous_pi fun a => continuous_pi fun j => continuous_apply (finProdFinEquiv (a, j))
  refine ⟨h.continuous.measurable.comp hcont.measurable, |f 0| + |L|, p+1,
    add_nonneg (abs_nonneg _) (abs_nonneg _), fun z => ?_⟩
  have hnorm : ‖expand z‖ ≤ ‖z‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun a =>
      (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun j => norm_le_pi_norm z (finProdFinEquiv (a, j))
  exact (h.growth (expand z)).trans (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hnorm) (p+1))
    (add_nonneg (abs_nonneg _) (abs_nonneg _)))

/-- An everywhere continuous outer kernel needs no check on the law of its slots. -/
private theorem goodAt_outer {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    {es : Fin k → Row 0 V 0} (hf : SlotsPB f) (hc : Continuous f)
    (hes : ∀ j, GoodAt (stdPi V) (es j)) : GoodAt (stdPi V) (.outer f es) :=
  ⟨hes, hf, Filter.Eventually.of_forall fun _ => hc.continuousAt⟩

/-- An order-zero kernel reads the history at the anchor alone. -/
private theorem goodAt_point {k : ℕ} {f : (Fin k → ℝ) → ℝ} {es : Fin k → Row 0 V 0}
    (hf : PB f) (hc : ∀ᵐ x ∂stdPi V, ContinuousAt f (fun j => population (stdPi V) (es j) x))
    (hes : ∀ j, GoodAt (stdPi V) (es j)) : GoodAt (stdPi V) (Row.point f es) := by
  have hp : SlotsPB (fun z : Fin 1 → Fin k → ℝ => f (z 0)) :=
    hf.comp_lip (r := fun (z : Fin (1*k) → ℝ) j => z (finProdFinEquiv ((0 : Fin 1), j)))
      (measurable_pi_iff.2 fun j => measurable_pi_apply (finProdFinEquiv (0, j)))
      (fun z => (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun j =>
        norm_le_pi_norm z (finProdFinEquiv (0, j)))
  refine ⟨hes, hp, ?_⟩
  have hmap := measurePreserving_eval (fun _ : Fin 1 => stdPi V) (0 : Fin 1)
  have hc' : ∀ᵐ y ∂((Measure.pi fun _ : Fin 1 => stdPi V).map (Function.eval (0 : Fin 1))),
      ContinuousAt f (fun j => population (stdPi V) (es j) y) := by
    simpa only [hmap.map_eq] using hc
  filter_upwards [ae_of_ae_map hmap.aemeasurable hc'] with x hx
  exact hx.comp' (continuous_apply (0 : Fin 1)).continuousAt

/-- Continuous point operations specialize the anchor-only rule. -/
private theorem goodAt_point_cont {k : ℕ} {f : (Fin k → ℝ) → ℝ} {es : Fin k → Row 0 V 0}
    (hf : PB f) (hc : Continuous f) (hes : ∀ j, GoodAt (stdPi V) (es j)) :
    GoodAt (stdPi V) (Row.point f es) :=
  goodAt_point hf (Filter.Eventually.of_forall fun _ => hc.continuousAt) hes

/-- Finite sums retain regularity when combining contributions to a shared parameter. -/
private theorem goodAt_sum {k : ℕ} {es : Fin k → Row 0 V 0}
    (hes : ∀ j, GoodAt (stdPi V) (es j)) : GoodAt (stdPi V) (Row.sum es) :=
  goodAt_point_cont (f := fun z : Fin k → ℝ => ∑ j, z j)
    (PB.finset_sum Finset.univ fun j _ => PB.coord j)
    (continuous_finsetSum _ fun j _ => continuous_apply j) hes

/-- Substitution only changes the children of a source kernel. -/
private theorem subst_good (A : Fields 0 V 0) (hA : ∀ v, GoodAt (stdPi V) (A.vector v)) :
    (e : Row 0 V 0) → e.kernels KernelPL → GoodAt (stdPi V) (A.subst e)
  | .vector v, _ => hA v
  | .scalar s, _ => Fin.elim0 s
  | .mul m _ _, _ => Fin.elim0 m
  | .outer f es, h => by
    obtain ⟨L, p, hf⟩ := h.1
    exact goodAt_outer (slotsPB_of_pl ⟨L, p, hf⟩) hf.continuous
      (fun j => subst_good A hA (es j) (h.2 j))

/-- Slot permutations preserve growth of the partials multiplied by the incoming cotangent. -/
private theorem outerAdjoint_good {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    {es : Fin k → Row 0 V 0} {bar : Row 0 V 0} (hf : SmoothKernel f)
    (hes : ∀ j, GoodAt (stdPi V) (es j)) (hbar : GoodAt (stdPi V) bar) (j : Fin k) :
    GoodAt (stdPi V) (outerAdjoint f es bar j) := by
  let perm (a : Fin (r+1)) := Equiv.swap (0 : Fin (r+1)) a
  let gather (a : Fin (r+1)) (z : Fin (r+1) → Fin (k+1) → ℝ) (b : Fin (r+1)) (l : Fin k) :=
    z (perm a b) l.castSucc
  change GoodAt (stdPi V) (Row.outer
    (fun z => ∑ a, z (perm a 0) (Fin.last k) * slotPartial f a j (gather a z))
    (Fin.snoc (α := fun _ => Row 0 V 0) es bar))
  apply goodAt_outer
  · unfold SlotsPB
    apply PB.finset_sum Finset.univ
    intro a _
    refine (PB.coord (finProdFinEquiv (perm a 0, Fin.last k))).mul ?_
    let pick (i : Fin ((r+1)*k)) : Fin ((r+1)*(k+1)) :=
      finProdFinEquiv (perm a (finProdFinEquiv.symm i).1, (finProdFinEquiv.symm i).2.castSucc)
    have hp := PB.comp_lip (f := fun z : Fin ((r+1)*k) → ℝ =>
      slotPartial f a j (fun b l => z (finProdFinEquiv (b, l))))
      (slotsPB_of_pl (hf.2 a j)) (r := fun z i => z (pick i))
      (measurable_pi_iff.2 fun i => measurable_pi_apply (pick i))
      (fun z => (pi_norm_le_iff_of_nonneg (norm_nonneg z)).2 fun i => norm_le_pi_norm z (pick i))
    simpa only [pick, gather, Equiv.symm_apply_apply] using hp
  · apply continuous_finsetSum
    intro a _
    obtain ⟨L, p, h⟩ := hf.2 a j
    have hg : Continuous (gather a) := continuous_pi fun b => continuous_pi fun l =>
      (continuous_apply l.castSucc).comp (continuous_apply (perm a b))
    have h1 : Continuous fun z : Fin (r+1) → Fin (k+1) → ℝ => z (perm a 0) (Fin.last k) :=
      (continuous_apply (Fin.last k)).comp (continuous_apply (perm a 0))
    have h2 : Continuous fun z : Fin (r+1) → Fin (k+1) → ℝ => slotPartial f a j (gather a z) :=
      h.continuous.comp hg
    exact h1.mul h2
  · intro l
    refine Fin.lastCases ?_ (fun i => ?_) l
    · simpa only [Fin.snoc_last] using hbar
    · simpa only [Fin.snoc_castSucc] using hes i

/-- Smooth source rows have PL kernels before any assignment is substituted. -/
private theorem smooth_row_kernels_pl : (e : Row 0 V 0) → e.kernels SmoothKernel → e.kernels KernelPL
  | .vector _, _ => trivial
  | .scalar s, _ => Fin.elim0 s
  | .mul m _ _, _ => Fin.elim0 m
  | .outer _ es, h => ⟨smooth_kernel_pl h.1, fun i => smooth_row_kernels_pl (es i) (h.2 i)⟩

/-- The vector VJP uses smooth source partials with the supplied cotangent. -/
private theorem pull_good (A : Fields 0 V 0) (hA : ∀ v, GoodAt (stdPi V) (A.vector v)) :
    (e bar : Row 0 V 0) → e.kernels SmoothKernel → GoodAt (stdPi V) bar →
      ∀ v, GoodAt (stdPi V) ((pull A e bar).vector v)
  | .vector j, bar, _, hb, v => by
    change GoodAt (stdPi V) (if v = j then bar else Row.const 0)
    split
    · exact hb
    · exact goodAt_point_cont (PB.const (m := 0) 0) continuous_const fun i => Fin.elim0 i
  | .scalar s, _, _, _, _ => Fin.elim0 s
  | .mul m _ _, _, _, _, _ => Fin.elim0 m
  | .outer f es, bar, h, hb, v =>
    goodAt_sum fun j => pull_good A hA (es j) _ (h.2 j)
      (outerAdjoint_good h.1 (fun i => subst_good A hA (es i) (smooth_row_kernels_pl (es i) (h.2 i))) hb j) v

/-- Average is the outer kernel that projects the first inner slot. -/
private theorem avg_good {e : Row 0 V 0} (he : GoodAt (stdPi V) e) : GoodAt (stdPi V) e.avg := by
  unfold Row.avg
  exact goodAt_outer (PB.coord (finProdFinEquiv ((1 : Fin 2), (0 : Fin 1))))
    ((continuous_apply (0 : Fin 1)).comp (continuous_apply (1 : Fin 2))) (fun _ => he)

/-- Summing over examples preserves regularity of the chronological gradient inputs. -/
private theorem reverseBatch_good (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (t : ℕ) (A : Fields 0 V 0) (hA : ∀ v, GoodAt (stdPi V) (A.vector v)) (v : Fin V) :
    GoodAt (stdPi V) ((reverseBatch u o t A).vector v) := by
  change GoodAt (stdPi V) (Row.sum (fun b : Fin B =>
    (pull A (o b) (Row.point (fun z => u.error t z b) (fun i => (A.subst (o i)).avg))).vector v))
  refine goodAt_sum fun b => ?_
  obtain ⟨L, p, h⟩ := hε t b
  apply pull_good A hA (o b) _ (ho b) _ v
  exact goodAt_point_cont (PB.of_pl h) h.continuous fun i =>
    avg_good (subst_good A hA (o i) (smooth_row_kernels_pl (o i) (ho i)))

/-- The unrolling appends one gradient and updates with the extended history. -/
private theorem assignments_succ_eq (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (t : ℕ) :
    assignments u o (t+1) =
      let A := (assignments u o t).1
      let gs := Fin.snoc (α := fun _ => Fields 0 V 0) (assignments u o t).2 (reverseBatch u o t A)
      (update u t A gs, gs) := by
  cases h : assignments u o t with
  | mk A past => simp only [assignments, h]

theorem selected_good (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL) :
    ∀ j, GoodAt (stdPi V) (selected u o q j) := by
  have hassign : ∀ t, t ≤ T →
      (∀ v, GoodAt (stdPi V) ((assignments u o t).1.vector v)) ∧
      ∀ j v, GoodAt (stdPi V) (((assignments u o t).2 j).vector v) := by
    intro t
    induction t with
    | zero => exact fun _ => ⟨fun _ => trivial, fun j => Fin.elim0 j⟩
    | succ t ih =>
      intro ht
      have hpast := ih (by omega)
      let A := (assignments u o t).1
      let gs := Fin.snoc (α := fun _ => Fields 0 V 0) (assignments u o t).2 (reverseBatch u o t A)
      have hgs (j : Fin (t+1)) (v : Fin V) : GoodAt (stdPi V) ((gs j).vector v) := by
        refine Fin.lastCases ?_ (fun i => ?_) j
        · simpa only [gs, Fin.snoc_last] using reverseBatch_good u o ho hε t A hpast.1 v
        · simpa only [gs, Fin.snoc_castSucc] using hpast.2 i v
      rw [assignments_succ_eq u o t]
      change (∀ v, GoodAt (stdPi V) ((update u t A gs).vector v)) ∧
        ∀ j v, GoodAt (stdPi V) ((gs j).vector v)
      refine ⟨fun v => ?_, hgs⟩
      obtain ⟨hPB, hcont⟩ := hc t (by omega) v
      have hQ : GoodAt (stdPi V) (Row.point (u.vectorQ v t) (fun j => (gs j).vector v)) :=
        goodAt_point hPB (by simpa only [assignments_succ_eq u o t] using hcont) (fun j => hgs j v)
      change GoodAt (stdPi V) (Row.point (fun z : Fin 2 → ℝ => z 0 + (-u.eta) * z 1)
        ![A.vector v, Row.point (u.vectorQ v t) (fun j => (gs j).vector v)])
      apply goodAt_point_cont
      · exact (PB.coord (0 : Fin 2)).add ((PB.const (-u.eta)).mul (PB.coord (1 : Fin 2)))
      · exact (continuous_apply (0 : Fin 2)).add (continuous_const.mul (continuous_apply (1 : Fin 2)))
      · intro j
        fin_cases j
        · exact hpast.1 v
        · exact hQ
  intro j
  exact subst_good _ (hassign (q j).1.val (Nat.le_of_lt_succ (q j).1.isLt)).1 (q j).2 (hq j)

def particleLimit (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (q : Selection 0 V 0 T D)
    (f : (Fin D → ℝ) → ℝ) : ℝ :=
  ∫ x, f (fun j => population (stdPi V) (selected u o q j) x) ∂stdPi V

/-- A.e.-continuous history updates at every finite horizon for the matrix-free μ-limit [TP4b:981-1000,1419-1425]. -/
theorem history_mu_limit (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL)
    {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw 0 V n)
    (hX : ∀ n, MeasurePreserving (X n) ν (primitiveLaw 0 V n)) :
    ∀ᵐ ω ∂ν, ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => empirical u o q f Fin.elim0 (X n ω)) atTop (𝓝 (particleLimit u o q f)) := by
  filter_upwards [seed_quadrature X hX] with ω hω
  intro f L p hf
  have h := good_quadrature (fun n => (X n ω).1) hω (selected u o q)
    (selected_good u o ho hε hc q hq) f L p hf
  have hx (n : ℕ) : (Prod.mk (X n ω).1 (fun e : Idx 0 n => Fin.elim0 e.1)) = X n ω := by
    refine Prod.ext rfl ?_
    funext e
    exact Fin.elim0 e.1
  simpa only [empirical_selected u o ho, particleLimit, hx] using h

/-- Complete and hence in-probability matrix-free μ-limit for a fixed PL readout [TP4b:981-1000,1419-1425]. -/
theorem history_mu_limit_complete (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL)
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    Rate.CvI Rate.SummableRate (fun n => Limits.weightLaw n V)
      (fun _ x => empirical u o q f Fin.elim0 (x, fun e => Fin.elim0 e.1)) (particleLimit u o q f) := by
  have hg := selected_good u o ho hε hc q hq
  simp only [empirical_selected u o ho]
  apply seed_transfer_complete
  · exact measurable_readout _ (fun j => GoodAt.borel _ (hg j)) hf.continuous.measurable
  · intro x hx
    exact good_quadrature x hx _ hg f L p hf

/-- At zero damping the weighted numerator bound survives totalized division. -/
private theorem adam_eps_zero_regular (c : AdamMlp.Cfg) (he : c.ε = 0)
    (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) (k : ℕ) :
    PB (AdamMlp.adS c : (Fin k → ℝ) → ℝ) ∧
    ∀ g : Fin k → ℝ, (∃ j, g j ≠ 0) → ContinuousAt (AdamMlp.adS c) g := by
  let correction : ℝ := 1 / (1 - c.β₁ ^ k)
  let numerator (g : Fin k → ℝ) := ∑ j, AdamMlp.wa c k j * g j
  let denominator (g : Fin k → ℝ) := Real.sqrt (∑ j, AdamMlp.wd c k j * g j ^ 2)
  let bound : ℝ := ∑ j, |AdamMlp.wa c k j| / Real.sqrt (AdamMlp.wd c k j)
  have hd (j : Fin k) : 0 < AdamMlp.wd c k j := AdamMlp.wd_pos h₂ h₂' j
  have hb : 0 ≤ bound := Finset.sum_nonneg fun j _ => div_nonneg (abs_nonneg _) (Real.sqrt_nonneg _)
  have hm : Continuous numerator := continuous_finsetSum _ fun j _ =>
    continuous_const.mul (continuous_apply j)
  have hn : Continuous denominator := Real.continuous_sqrt.comp
    (continuous_finsetSum _ fun j _ => continuous_const.mul ((continuous_apply j).pow 2))
  have hrepr : (AdamMlp.adS c : (Fin k → ℝ) → ℝ) = fun g => correction * (numerator g / denominator g) := by
    funext g
    rw [AdamMlp.adS_eq_ratio, he]
    simp only [AdamMlp.ratio, add_zero, correction, numerator, denominator]
  rw [hrepr]
  refine ⟨⟨measurable_const.mul (hm.measurable.div hn.measurable), |correction| * bound, 0,
    mul_nonneg (abs_nonneg _) hb, ?_⟩, ?_⟩
  · intro g
    rw [pow_zero, mul_one, abs_mul]
    apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
    by_cases hz : denominator g = 0
    · rw [hz, div_zero, abs_zero]
      exact hb
    have hpos : 0 < denominator g := lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm hz)
    rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
    exact AdamMlp.ratio_num_le (a := AdamMlp.wa c k) hd g
  · rintro g ⟨j, hj⟩
    have hpos : 0 < denominator g := Real.sqrt_pos.2 <| calc
      0 < AdamMlp.wd c k j * g j ^ 2 := mul_pos (hd j) (sq_pos_of_ne_zero hj)
      _ ≤ ∑ i, AdamMlp.wd c k i * g i ^ 2 :=
        Finset.single_le_sum (f := fun i => AdamMlp.wd c k i * g i ^ 2)
          (fun i _ => mul_nonneg (hd i).le (sq_nonneg _)) (Finset.mem_univ j)
    exact continuousAt_const.mul (hm.continuousAt.div hn.continuousAt hpos.ne')

/-- With positive second-moment weights the only possible discontinuity of ε-free Adam is zero history. -/
theorem adam_history_continuity (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (hQ : ∀ v t g, u.vectorQ v t g = AdamMlp.adS c g)
    (hn : ∀ t, t < T → ∀ v, ∀ᵐ x ∂stdPi V, ∃ j : Fin (t+1),
      population (stdPi V) (((assignments u o (t+1)).2 j).vector v) x ≠ 0) :
    HistoryContinuity u o T := by
  intro t ht v
  have hEq : u.vectorQ v t = (AdamMlp.adS c : (Fin (t+1) → ℝ) → ℝ) := funext (hQ v t)
  rw [hEq]
  obtain ⟨hPB, hcont⟩ := adam_eps_zero_regular c he h₂ h₂' (t+1)
  refine ⟨hPB, ?_⟩
  filter_upwards [hn t ht v] with x hx
  exact hcont _ hx

/-- The first gradient remains in every Adam history when 0 < β₂ < 1 [eqn:Adam]. -/
theorem adam_initial_nonzero (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (hQ : ∀ v t g, u.vectorQ v t g = AdamMlp.adS c g)
    (h₀ : ∀ v, ∀ᵐ x ∂stdPi V, population (stdPi V) ((reverseBatch u o 0 .init).vector v) x ≠ 0) :
    HistoryContinuity u o T := by
  have hfirst (t : ℕ) : (assignments u o (t+1)).2 0 = reverseBatch u o 0 .init := by
    induction t with
    | zero => simp only [assignments_succ_eq u o 0, assignments, Fin.snoc_zero]
    | succ t ih => simpa only [assignments_succ_eq u o (t+1), Fin.snoc_apply_zero] using ih
  apply adam_history_continuity c he h₂ h₂' u o hQ
  intro t _ v
  filter_upwards [h₀ v] with x hx
  exact ⟨0, by simpa only [hfirst t] using hx⟩

/-- A kernel with only the anchor slot needs no averaging. -/
private theorem population_outer_zero (μ : Measure (Seed V)) [IsProbabilityMeasure μ]
    (f : (Fin 1 → Fin D → ℝ) → ℝ) (es : Fin D → Row 0 V 0) (x : Seed V) :
    population μ (.outer (r := 0) f es) x = f (fun _ j => population μ (es j) x) := by
  have h (y : Fin 0 → Seed V) (a : Fin 1) : Fin.cases x y a = x := by
    rw [Subsingleton.elim a (0 : Fin 1)] <;> rfl
  simp only [population, h, integral_const, probReal_univ, one_smul]

/-- Without inner slots, reverse mode multiplies the cotangent by the coordinate partial. -/
private theorem population_point_adjoint (μ : Measure (Seed V)) [IsProbabilityMeasure μ]
    (f : (Fin 1 → Fin D → ℝ) → ℝ) (es : Fin D → Row 0 V 0) (bar : Row 0 V 0)
    (j : Fin D) (x : Seed V) :
    population μ (outerAdjoint f es bar j) x =
      population μ bar x * slotPartial f 0 j (fun _ l => population μ (es l) x) := by
  simp only [outerAdjoint, population_outer_zero, Fin.sum_univ_one, Equiv.swap_self,
    Equiv.refl_apply, Fin.snoc_last, Fin.snoc_castSucc]
  exact Finset.sum_eq_single_of_mem (0 : Fin 1) (Finset.mem_univ _)
    (fun b _ hb => absurd (Subsingleton.elim b 0) hb)

/-- Reading an anchor coordinate composes the slot and coordinate projections. -/
private theorem hasFDerivAt_point_coord (i : Fin D) (z : Fin 1 → Fin D → ℝ) :
    HasFDerivAt (𝕜 := ℝ) (fun w : Fin 1 → Fin D → ℝ => w 0 i)
      ((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin D => ℝ) i).comp
        (ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 1 => Fin D → ℝ) (0 : Fin 1))) z :=
  by
  have h1 := hasFDerivAt_apply (𝕜 := ℝ) (0 : Fin 1) z
  have h2 := hasFDerivAt_apply (𝕜 := ℝ) i (z 0)
  exact h2.comp z h1

/-- The projection kernel passes the cotangent to the selected coordinate. -/
private theorem slotPartial_point_coord (i j : Fin D) (z : Fin 1 → Fin D → ℝ) :
    slotPartial (fun w => w 0 i) 0 j z = if i = j then 1 else 0 := by
  rw [slotPartial, (hasFDerivAt_point_coord i z).fderiv]
  simp

/-- Each factor of the readout product supplies the derivative in the other factor. -/
private theorem slotPartial_point_mul (j : Fin 2) (z : Fin 1 → Fin 2 → ℝ) :
    slotPartial (fun w => w 0 0 * w 0 1) 0 j z =
      z 0 0 * (if 1 = j then 1 else 0) + z 0 1 * (if 0 = j then 1 else 0) := by
  have h : fderiv ℝ (fun w : Fin 1 → Fin 2 → ℝ => w 0 0 * w 0 1) z = _ :=
    ((hasFDerivAt_point_coord 0 z).mul (hasFDerivAt_point_coord 1 z)).fderiv
  rw [slotPartial, h]
  simp [smul_eq_mul]

/-- Unit input and error give the opposite weight as each gradient [eqn:1LP_u_update, eqn:1LP_v_update]. -/
private theorem linear_adam_gradient (η : ℝ) (q : HistoryMap) (t : ℕ) (A : Fields 0 2 0)
    (v : Fin 2) (x : Seed 2) :
    let g := reverseBatch (sharedRoutine (B := 1) η (fun _ _ _ => 1) q)
      (fun _ => mlpOutput 0 id (![1] : Fin 1 → ℝ)) t A
    population (stdPi 2) (g.vector v) x = population (stdPi 2) (A.vector v.rev) x := by
  fin_cases v <;>
    simp [reverseBatch, sharedRoutine, mlpOutput, preactivation, Row.times, Row.point, Row.const,
      Fields.combine, Fields.subst, pull, population_outer_zero, population_point_adjoint,
      Fin.sum_univ_one, Fin.sum_univ_two, slotPartial_point_coord, slotPartial_point_mul,
      show (0 : Fin 2).rev = 1 from rfl, show (1 : Fin 2).rev = 0 from rfl,
      show Fin.last 1 = (1 : Fin 2) from rfl,
      show (0 : Fin 1).castSucc = (0 : Fin 2) from rfl]

/-- Both gradient histories change after the first positive-rate Adam step of the linear neuron. -/
theorem linear_adam_history (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) (T : ℕ) :
    let u : Routine 0 2 0 1 := sharedRoutine c.η (fun _ _ _ => 1) (fun _ g => AdamMlp.adS c g)
    let o : Outputs 0 2 0 1 := fun _ => mlpOutput 0 id (![1] : Fin 1 → ℝ)
    let hist := (assignments u o 2).2
    HistoryContinuity u o T ∧ (0 < c.η → c.β₁ ≠ 1 → ∀ v : Fin 2, ∀ᵐ x ∂stdPi 2,
      population (stdPi 2) ((hist 1).vector v) x ≠ population (stdPi 2) ((hist 0).vector v) x) := by
  intro u o hist
  have hgrad (t : ℕ) (A : Fields 0 2 0) (v : Fin 2) (x : Seed 2) :
      population (stdPi 2) ((reverseBatch u o t A).vector v) x =
        population (stdPi 2) (A.vector v.rev) x :=
    linear_adam_gradient c.η (fun _ g => AdamMlp.adS c g) t A v x
  have hne (i : Fin 2) : ∀ᵐ x ∂stdPi 2, x i ≠ 0 := by
    rw [ae_iff]
    simpa only [stdPi, ne_eq, not_not] using
      TensorEngine.LearningRateTransfer.SPTanh.pi_coord_eq_zero (V := 1) one_ne_zero i
  let g₀ := reverseBatch u o 0 Fields.init
  have h₀ (v : Fin 2) : ∀ᵐ x ∂stdPi 2, population (stdPi 2) (g₀.vector v) x ≠ 0 := by
    filter_upwards [hne v.rev] with x hx
    change population (stdPi 2) ((reverseBatch u o 0 Fields.init).vector v) x ≠ 0
    rw [hgrad 0 Fields.init v x]
    exact hx
  refine ⟨adam_initial_nonzero c he h₂ h₂' u o (fun _ _ _ => rfl) h₀, ?_⟩
  intro hη hβ
  let A := (assignments u o 1).1
  have hsingle (j : Fin 1) : (assignments u o 1).2 j = g₀ := by
    change Fin.snoc (α := fun _ => Fields 0 2 0) Fin.elim0 g₀ j = g₀
    rw [Fin.snoc_zero]
  have hhist₀ : hist 0 = reverseBatch u o 0 Fields.init := by
    change Fin.snoc (α := fun _ => Fields 0 2 0) (assignments u o 1).2
      (reverseBatch u o 1 A) (0 : Fin 1).castSucc = g₀
    rw [Fin.snoc_castSucc, hsingle]
  have hhist₁ : hist 1 = reverseBatch u o 1 A := by
    change Fin.snoc (α := fun _ => Fields 0 2 0) (assignments u o 1).2
      (reverseBatch u o 1 A) (Fin.last 1) = reverseBatch u o 1 A
    rw [Fin.snoc_last]
  have hweight (v : Fin 2) (x : Seed 2) :
      population (stdPi 2) (A.vector v) x =
        x v + (-c.η) * Real.sign (population (stdPi 2) (g₀.vector v) x) := by
    change population (stdPi 2) (Row.plusScaled (.vector v) (-c.η)
      (Row.point (fun g : Fin 1 → ℝ => AdamMlp.adS c g)
        (fun j => ((assignments u o 1).2 j).vector v))) x = _
    simp only [Row.plusScaled, Row.point, population_outer_zero, Matrix.cons_val_zero,
      Matrix.cons_val_one, AdamMlp.adS_one_eps0 he hβ h₂'.ne, hsingle] <;> rfl
  have hmove (v : Fin 2) : ∀ᵐ x ∂stdPi 2, population (stdPi 2) (A.vector v) x ≠ x v := by
    filter_upwards [h₀ v] with x hx
    rw [hweight]
    intro h
    have hs : Real.sign (population (stdPi 2) (g₀.vector v) x) ≠ 0 :=
      fun hz => hx (Real.sign_eq_zero_iff.mp hz)
    exact mul_ne_zero (neg_ne_zero.mpr (ne_of_gt hη)) hs
      (add_left_cancel (h.trans (add_zero (x v)).symm))
  intro v
  filter_upwards [hmove v.rev] with x hx
  rw [hhist₁, hhist₀, hgrad 1 A v x, hgrad 0 Fields.init v x]
  exact hx

/- [TP4b:1422], “the pseudo-Lipschitz conditions can likely be relaxed to allow $\phi=\relu$ and $Q^l_t=\sgn$”.
   The conjecture concerns §2.8. This boundary for the analogous PL-readout extension uses smooth tanh,
   squared loss at zero target, iid Gaussian μP weights, unit learning rate and a single sign step. -/
/-- The executed one-step PL test has no deterministic limit under the iid network law [TP4b:1419-1425]. -/
theorem sign_degenerate_readout (a : ℝ) :
    ¬ CvP (fun n => GenX.netLawD 2 n) (fun _ x => AdamMlp.eps0Avg (AdamMlp.eps0Cfg 1 0 0 0) x) a :=
  AdamMlp.eps0_no_limit_netLaw (by norm_num) (by norm_num) (by norm_num) a

end TensorEngine.Programs.Mu
