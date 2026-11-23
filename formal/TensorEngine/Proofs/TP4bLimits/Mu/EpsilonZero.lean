import TensorEngine.Proofs.TP4bLimits.Mu.MLP
import TensorEngine.Proofs.TP4bLimits.Mu.Adam
import TensorEngine.Proofs.Programs.Adam.Eps0Limit
import TensorEngine.Proofs.Programs.NonSmooth.PB
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.MeasureTheory.Measure.Portmanteau
import Mathlib.MeasureTheory.Measure.Sub
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.ProgramsAS.Coupling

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
      rw [Row.eval, population, integral_seed_product (Nat.zero_lt_of_lt i.isLt)]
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
  · have hc₀ : c = 0 := le_antisymm (hc.trans_eq hzero) (zero_le _)
    exact ⟨0, zero_le _, by simp [hc₀]⟩
  have hscale : c / μ A ≤ 1 := by
    rw [div_eq_mul_inv, ← ENNReal.mul_inv_cancel hzero (measure_ne_top μ A)]
    exact mul_le_mul_right' hc _
  refine ⟨(c / μ A) • μ.restrict A, ?_, ?_⟩
  · intro s
    rw [Measure.smul_apply, smul_eq_mul]
    exact mul_le_of_le_one_left (zero_le _) hscale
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
      (Measure.restrict_biUnion_finset (hdis.set_pairwise _) (fun i _ => hA i)).symm
    _ ≤ μ := Measure.restrict_le_self
  have hW : W ≤ ν := calc
    W ≤ ∑ i ∈ s, ν.restrict (A i) := Finset.sum_le_sum fun i _ => hv i
    _ = ν.restrict (⋃ i ∈ s, A i) :=
      (Measure.restrict_biUnion_finset (hdis.set_pairwise _) (fun i _ => hA i)).symm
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
    exact ⟨t, ht, le_antisymm (le_of_not_gt hnpos) (zero_le _)⟩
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
          measure_mono_null (frontier_union_subset _ _) (measure_union_null ih.2 (hU (i + 1)))⟩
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
        exact measure_union_null (hU (i + 1)) (hprefix i).2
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
  obtain ⟨N, hN⟩ := (ht.eventually (gt_mem_nhds hη)).exists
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
    simp only [μ, dif_pos hn]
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
  filter_upwards [hsum.eventually (gt_mem_nhds hmass), eventually_gt_atTop 0] with n hm hn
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
  sorry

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
  sorry

/-- Integrating inner slots contracts their paired Lᵖ error before the next instruction. -/
theorem population_coupling (x : (n : ℕ) → Fin n → Seed V) (γ : ℕ → Measure (SeedPair V))
    (hmarg : ∀ n, 0 < n → Marginals (x n) (γ n)) (hz : CvP γ (fun _ z => ‖z.1-z.2‖) 0)
    (hm : ∀ p : ℕ, ∃ C : ℝ, ∀ n, (∑ i, ‖x n i‖^p) / n ≤ C)
    (e : Row 0 V 0) (he : GoodAt (stdPi V) e) (p : ℕ) (hp : 0 < p) :
    Tendsto (fun n => ∫ z, |population (seedMeasure (x n)) e z.1 -
      population (stdPi V) e z.2|^p ∂γ n) atTop (𝓝 0) := by
  sorry

/-- A finite joint selection on empirical Gaussian seeds inherits a.e.-continuous quadrature. -/
theorem good_quadrature (x : (n : ℕ) → Fin n → Seed V)
    (hx : ∀ (f : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => (∑ i, f (x n i)) / n) atTop (𝓝 (∫ z, f z ∂stdPi V)))
    (es : Fin D → Row 0 V 0) (he : ∀ j, GoodAt (stdPi V) (es j))
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    Tendsto (fun n => (∑ i, f (fun j => (es j).eval
      (initial Fin.elim0 (x n, fun e => Fin.elim0 e.1)) i)) / n) atTop
      (𝓝 (∫ z, f (fun j => population (stdPi V) (es j) z) ∂stdPi V)) := by
  sorry

/-- Finite Gaussian quadrature on independent widths gives summable failures at each fixed tolerance. -/
theorem seed_transfer_complete (F : (n : ℕ) → (Fin n → Seed V) → ℝ) (a : ℝ)
    (hm : ∀ n, Measurable (F n))
    (h : ∀ x : (n : ℕ) → Fin n → Seed V,
      (∀ (g : Seed V → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz g L p →
        Tendsto (fun n => (∑ i, g (x n i)) / n) atTop (𝓝 (∫ z, g z ∂stdPi V))) →
      Tendsto (fun n => F n (x n)) atTop (𝓝 a)) :
    Rate.CvI Rate.SummableRate (fun n => Limits.weightLaw n V) F a := by
  sorry

/-- Finite empirical evaluation needs only Borel instruction kernels and a Borel test. -/
theorem measurable_readout (es : Fin D → Row 0 V 0) (he : ∀ j, (es j).kernels (fun f => Measurable f))
    {f : (Fin D → ℝ) → ℝ} (hf : Measurable f) (n : ℕ) :
    Measurable (fun x : Fin n → Seed V => (∑ i, f (fun j => (es j).eval
      (initial Fin.elim0 (x, fun e => Fin.elim0 e.1)) i)) / n) := by
  sorry

theorem selected_good (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (ho : ∀ b, (o b).kernels SmoothKernel)
    (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
    (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL) :
    ∀ j, GoodAt (stdPi V) (selected u o q j) := by
  sorry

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

/-- With positive second-moment weights the only possible discontinuity of ε-free Adam is zero history. -/
theorem adam_history_continuity (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
    (hQ : ∀ v t g, u.vectorQ v t g = AdamMlp.adS c g)
    (hn : ∀ t, t < T → ∀ v, ∀ᵐ x ∂stdPi V, ∃ j : Fin (t+1),
      population (stdPi V) (((assignments u o (t+1)).2 j).vector v) x ≠ 0) :
    HistoryContinuity u o T := by
  sorry

/-- The first gradient remains in every Adam history when 0 < β₂ < 1 [eqn:Adam]. -/
theorem adam_initial_nonzero (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
    (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B) (hQ : ∀ v t g, u.vectorQ v t g = AdamMlp.adS c g)
    (h₀ : ∀ v, ∀ᵐ x ∂stdPi V, population (stdPi V) ((reverseBatch u o 0 .init).vector v) x ≠ 0) :
    HistoryContinuity u o T := by
  sorry

/-- Both gradient histories change after the first positive-rate Adam step of the linear neuron. -/
theorem linear_adam_history (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1) (T : ℕ) :
    let u : Routine 0 2 0 1 := sharedRoutine c.η (fun _ _ _ => 1) (fun _ g => AdamMlp.adS c g)
    let o : Outputs 0 2 0 1 := fun _ => mlpOutput 0 id (![1] : Fin 1 → ℝ)
    let hist := (assignments u o 2).2
    HistoryContinuity u o T ∧ (0 < c.η → c.β₁ ≠ 1 → ∀ v : Fin 2, ∀ᵐ x ∂stdPi 2,
      population (stdPi 2) ((hist 1).vector v) x ≠ population (stdPi 2) ((hist 0).vector v) x) := by
  sorry

/- [TP4b:1422], “the pseudo-Lipschitz conditions can likely be relaxed to allow $\phi=\relu$ and $Q^l_t=\sgn$”.
   The conjecture concerns §2.8. This boundary for the analogous PL-readout extension uses smooth tanh,
   squared loss at zero target, iid Gaussian μP weights, unit learning rate and a single sign step. -/
/-- The executed one-step PL test has no deterministic limit under the iid network law [TP4b:1419-1425]. -/
theorem sign_degenerate_readout (a : ℝ) :
    ¬ CvP (fun n => GenX.netLawD 2 n) (fun _ x => AdamMlp.eps0Avg (AdamMlp.eps0Cfg 1 0 0 0) x) a :=
  AdamMlp.eps0_no_limit_netLaw (by norm_num) (by norm_num) (by norm_num) a

end TensorEngine.Programs.Mu
