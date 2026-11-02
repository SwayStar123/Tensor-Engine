/- Measure-theoretic plumbing for the Programs area (none of it is in Mathlib in this form):
   * `map_prod_congr`: two push-forwards of product measures agree if they agree fibre by fibre;
   * `measurePreserving_snocCol`, `weightLaw_map_init`: an n × (k+1) iid N(0, 1) array is an n × k array and
     an independent fresh column;
   * `lln_pi_gen`: the weak law of large numbers with Chebyshev's rate for iid samples in any space;
   * `CvP`: convergence in probability to a constant (over a sequence of probability spaces), with the
     continuous-mapping lemmas (`CvP.comp`, `CvP.comp₂`), sums, and transport along measure-preserving maps. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.Gauss

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs

/-! ### Fibrewise equality of push-forwards of product measures -/

lemma map_prod_congr {α β β' γ : Type*} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace β']
    [MeasurableSpace γ] (μ : Measure α) [SFinite μ] (ν : Measure β) (ν' : Measure β') [SFinite ν]
    [SFinite ν'] {F : α × β → γ} {F' : α × β' → γ} (hF : Measurable F) (hF' : Measurable F')
    (h : ∀ a, ν.map (fun b => F (a, b)) = ν'.map (fun b => F' (a, b))) :
    (μ.prod ν).map F = (μ.prod ν').map F' := by
  ext S hS
  rw [Measure.map_apply hF hS, Measure.map_apply hF' hS, Measure.prod_apply (hF hS),
    Measure.prod_apply (hF' hS)]
  refine lintegral_congr fun a => ?_
  have h1 : (ν.map (fun b => F (a, b))) S = (ν'.map (fun b => F' (a, b))) S := by rw [h a]
  rw [Measure.map_apply (f := fun b => F (a, b)) (by exact hF.comp measurable_prodMk_left) hS,
    Measure.map_apply (f := fun b => F' (a, b)) (by exact hF'.comp measurable_prodMk_left) hS] at h1
  exact h1

/-! ### Columns of an iid Gaussian array -/

/-- Append a column e to an n × k array E. -/
def snocCol {n k : ℕ} (p : (Fin n → Fin k → ℝ) × (Fin n → ℝ)) : Fin n → Fin (k + 1) → ℝ :=
  fun i => Fin.snoc (α := fun _ => ℝ) (p.1 i) (p.2 i)

/-- Drop the last column. -/
def initCol {n k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) : Fin n → Fin k → ℝ := fun i => Fin.init (E i)

/-- The last column. -/
def lastCol {n k : ℕ} (E : Fin n → Fin (k + 1) → ℝ) : Fin n → ℝ := fun i => E i (Fin.last k)

lemma measurable_snocCol (n k : ℕ) : Measurable (snocCol (n := n) (k := k)) := by
  unfold snocCol
  rw [measurable_pi_iff]
  intro i
  exact (Continuous.finSnoc (A := fun _ => ℝ) ((continuous_apply i).comp continuous_fst)
    ((continuous_apply i).comp continuous_snd)).measurable

lemma measurable_initCol (n k : ℕ) : Measurable (initCol (n := n) (k := k)) := by
  unfold initCol
  rw [measurable_pi_iff]
  intro i
  rw [measurable_pi_iff]
  intro j
  exact (measurable_pi_apply _).comp (measurable_pi_apply i)

@[simp] lemma initCol_snocCol {n k : ℕ} (E : Fin n → Fin k → ℝ) (e : Fin n → ℝ) :
    initCol (snocCol (E, e)) = E := by
  funext i j
  simp [initCol, snocCol, Fin.init_snoc]

lemma measurePreserving_snocRow (k : ℕ) :
    MeasurePreserving (fun q : (Fin k → ℝ) × ℝ => (Fin.snoc (α := fun _ => ℝ) q.1 q.2 : Fin (k + 1) → ℝ))
      ((stdPi k).prod (gaussianReal 0 1)) (stdPi (k + 1)) := by
  have hmp := (measurePreserving_piFinSuccAbove (α := fun _ => ℝ) (fun _ => gaussianReal 0 1)
    (Fin.last k)).symm
  have hsymm : ∀ z : ℝ × (Fin k → ℝ),
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last k)).symm z
        = Fin.snoc (α := fun _ => ℝ) z.2 z.1 := by
    intro z
    simp [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv, Fin.insertNth_last']
  have h2 := hmp.comp (Measure.measurePreserving_swap (μ := stdPi k) (ν := gaussianReal 0 1))
  have hf : ((MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last k)).symm ∘ Prod.swap)
      = fun q : (Fin k → ℝ) × ℝ => (Fin.snoc (α := fun _ => ℝ) q.1 q.2 : Fin (k + 1) → ℝ) := by
    funext q
    rw [Function.comp_apply, hsymm]
    rfl
  rw [hf] at h2
  exact h2

/-- An n × k iid N(0, 1) array and an independent N(0, I_n) column form an n × (k+1) iid N(0, 1) array. -/
lemma measurePreserving_snocCol (n k : ℕ) :
    MeasurePreserving (snocCol (n := n) (k := k)) ((Limits.weightLaw n k).prod (stdPi n))
      (Limits.weightLaw n (k + 1)) := by
  have h1 := (measurePreserving_arrowProdEquivProdArrow (Fin k → ℝ) ℝ (Fin n) (fun _ => stdPi k)
    (fun _ => gaussianReal 0 1)).symm
  have h2 := measurePreserving_pi (fun _ : Fin n => (stdPi k).prod (gaussianReal 0 1))
    (fun _ : Fin n => stdPi (k + 1)) (fun _ => measurePreserving_snocRow k)
  have h3 := h2.comp h1
  exact h3

lemma weightLaw_eq_snocCol (n k : ℕ) :
    Limits.weightLaw n (k + 1) = ((Limits.weightLaw n k).prod (stdPi n)).map snocCol :=
  (measurePreserving_snocCol n k).map_eq.symm

/-- The first k columns of an n × (k+1) iid N(0, 1) array are an n × k iid N(0, 1) array. -/
lemma weightLaw_map_initCol (n k : ℕ) :
    (Limits.weightLaw n (k + 1)).map initCol = Limits.weightLaw n k := by
  rw [weightLaw_eq_snocCol, Measure.map_map (measurable_initCol n k) (measurable_snocCol n k)]
  have : initCol ∘ snocCol = (Prod.fst : (Fin n → Fin k → ℝ) × (Fin n → ℝ) → _) := by
    funext p
    exact initCol_snocCol p.1 p.2
  rw [this, Measure.map_fst_prod, measure_univ, one_smul]

/-! ### The weak law of large numbers for iid samples in any space -/

/-- (1/m) Σ_i ψ(y_i) under the product of m copies of ν: square integrable, mean E_ν ψ, variance Var_ν ψ / m. -/
lemma pi_avg_gen {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν] {ψ : X → ℝ}
    (hψ : MemLp ψ 2 ν) {m : ℕ} (hm : 0 < m) :
    MemLp (fun y : Fin m → X => (∑ i, ψ (y i)) / m) 2 (Measure.pi fun _ : Fin m => ν) ∧
    (Measure.pi fun _ : Fin m => ν)[fun y : Fin m → X => (∑ i, ψ (y i)) / m] = ∫ x, ψ x ∂ν ∧
    Var[fun y : Fin m → X => (∑ i, ψ (y i)) / m; Measure.pi fun _ : Fin m => ν] = Var[ψ; ν] / m := by
  set P := Measure.pi fun _ : Fin m => ν
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  set g : Fin m → X → ℝ := fun _ x => (m : ℝ)⁻¹ * ψ x with hg
  set Y : (Fin m → X) → ℝ := ∑ i, fun y => g i (y i) with hYdef
  have hY : (fun y : Fin m → X => (∑ i, ψ (y i)) / m) = Y := by
    funext y
    simp [Y, g, Finset.sum_apply, Finset.mul_sum, div_eq_inv_mul]
  rw [hY]
  have hmem : ∀ i, MemLp (g i) 2 ν := fun i => hψ.const_mul _
  have hcomp : ∀ i, MemLp (fun y : Fin m → X => g i (y i)) 2 P :=
    fun i => (hmem i).comp_measurePreserving (measurePreserving_eval _ i)
  refine ⟨?_, ?_, ?_⟩
  · rw [hYdef]
    exact memLp_finsetSum' _ fun i _ => hcomp i
  · have hint : ∀ i, ∫ y, g i (y i) ∂P = (m : ℝ)⁻¹ * ∫ x, ψ x ∂ν := by
      intro i
      have h := integral_map (μ := P) (φ := fun y : Fin m → X => y i) (f := g i)
        (measurable_pi_apply i).aemeasurable
        (by rw [(measurePreserving_eval _ i).map_eq]; exact (hmem i).aestronglyMeasurable)
      rw [(measurePreserving_eval _ i).map_eq] at h
      rw [← h, integral_const_mul]
    have hYa : ∀ y, Y y = ∑ i, g i (y i) := fun y => by simp [Y]
    show ∫ y, Y y ∂P = _
    simp_rw [hYa]
    rw [integral_finsetSum _ fun i _ => (hcomp i).integrable one_le_two]
    simp only [hint, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  · rw [hYdef, variance_sum_pi hmem]
    simp only [g, variance_const_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp

/-- Weak law of large numbers with Chebyshev's rate, for iid samples in any measurable space. -/
lemma lln_pi_gen {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν] {ψ : X → ℝ}
    (hψ : MemLp ψ 2 ν) {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi fun _ : Fin m => ν) {y | ε ≤ |(∑ i, ψ (y i)) / m - ∫ x, ψ x ∂ν|}
      ≤ ENNReal.ofReal (Var[ψ; ν] / (m * ε ^ 2)) := by
  obtain ⟨hL2, hmean, hvar⟩ := pi_avg_gen ν hψ hm
  have hcheb := meas_ge_le_variance_div_sq hL2 hε
  rw [hmean, hvar] at hcheb
  refine hcheb.trans_eq ?_
  congr 1
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  field_simp

/-! ### Convergence in probability to a constant -/

/-- X n → c in probability under μ n (a sequence of probability spaces, e.g. width n). -/
def CvP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ)
    (c : ℝ) : Prop :=
  ∀ ε > 0, Tendsto (fun n => μ n {ω | ε ≤ |X n ω - c|}) atTop (𝓝 0)

section CvP

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

lemma CvP.of_le {X : ∀ n, Ω n → ℝ} {c : ℝ} (b : ℝ → ℕ → ENNReal) (hb : ∀ ε > 0, Tendsto (b ε) atTop (𝓝 0))
    (h : ∀ ε > 0, ∀ᶠ n in atTop, μ n {ω | ε ≤ |X n ω - c|} ≤ b ε n) : CvP μ X c := by
  intro ε hε
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (hb ε hε)
    (Eventually.of_forall fun n => zero_le) (h ε hε)

lemma CvP.const (c : ℝ) : CvP μ (fun _ _ => c) c := by
  intro ε hε
  have : ∀ n, {ω : Ω n | ε ≤ |c - c|} = ∅ := fun n => by
    ext ω
    simp [not_le.mpr hε]
  simp_rw [this, measure_empty]
  exact tendsto_const_nhds

/-- LLN for iid samples: (1/n) Σ_i ψ(y i) → E ψ in probability under the product law (Chebyshev, ψ ∈ L²). -/
lemma CvP.pi_mean {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν] {ψ : X → ℝ}
    (hψ : MemLp ψ 2 ν) :
    CvP (fun n => Measure.pi fun _ : Fin n => ν) (fun n y => (∑ i, ψ (y i)) / n) (∫ x, ψ x ∂ν) := by
  refine CvP.of_le (fun ε n => ENNReal.ofReal (Var[ψ; ν] / (n * ε ^ 2))) (fun ε hε => ?_) (fun ε hε => ?_)
  · rw [← ENNReal.ofReal_zero]
    refine ENNReal.tendsto_ofReal ?_
    have : Tendsto (fun n : ℕ => Var[ψ; ν] / ε ^ 2 / (n : ℝ)) atTop (𝓝 0) :=
      tendsto_const_div_atTop_nhds_zero_nat _
    refine this.congr fun n => ?_
    rw [div_div, mul_comm (ε ^ 2)]
  · filter_upwards [eventually_gt_atTop 0] with n hn
    exact lln_pi_gen ν hψ hn hε

lemma CvP.congr {X Y : ∀ n, Ω n → ℝ} {c : ℝ} (hXY : ∀ n ω, X n ω = Y n ω) (h : CvP μ X c) :
    CvP μ Y c := by
  intro ε hε
  simpa [hXY] using h ε hε

/-- Observables that agree almost surely (eventually in n) have the same limit in probability. -/
lemma CvP.congr_ae {X Y : ∀ n, Ω n → ℝ} {c : ℝ} (h : ∀ᶠ n in atTop, ∀ᵐ ω ∂(μ n), X n ω = Y n ω)
    (hX : CvP μ X c) : CvP μ Y c := fun ε hε =>
  (hX ε hε).congr' (h.mono fun n hn => measure_congr (Filter.eventuallyEq_set.2
    (hn.mono fun ω hω => by simp only [Set.mem_ofPred_eq, hω])))

/-- A variable dominated on events of probability → 1 by one vanishing in probability vanishes in probability. -/
lemma cvp_zero_of_le_on {Y Z : ∀ n, Ω n → ℝ} {G : ∀ n, Set (Ω n)} (hZ : CvP μ Z 0)
    (hG : Tendsto (fun n => μ n (G n)ᶜ) atTop (𝓝 0)) (h : ∀ᶠ n in atTop, ∀ ω ∈ G n, |Y n ω| ≤ Z n ω) :
    CvP μ Y 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (by simpa using hG.add (hZ ε hε))
    (Eventually.of_forall fun _ => zero_le)
    (h.mono fun n hn => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
  by_cases hg : ω ∈ G n
  · right
    simp only [Set.mem_ofPred_eq, sub_zero] at hω ⊢
    exact hω.trans ((hn ω hg).trans (le_abs_self _))
  · exact Or.inl hg

lemma CvP.congr_lim {X : ∀ n, Ω n → ℝ} {c d : ℝ} (hcd : c = d) (h : CvP μ X c) : CvP μ X d :=
  hcd ▸ h

/-- Continuous mapping in two variables. -/
lemma CvP.comp₂ {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvP μ X a) (hY : CvP μ Y b) (F : ℝ → ℝ → ℝ)
    (hF : ContinuousAt (fun p : ℝ × ℝ => F p.1 p.2) (a, b)) :
    CvP μ (fun n ω => F (X n ω) (Y n ω)) (F a b) := by
  intro ε hε
  obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.mp hF ε hε
  have hsub : ∀ n, {ω : Ω n | ε ≤ |F (X n ω) (Y n ω) - F a b|}
      ⊆ {ω | δ ≤ |X n ω - a|} ∪ {ω | δ ≤ |Y n ω - b|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hc
    have hd : dist (X n ω, Y n ω) (a, b) < δ := by
      rw [Prod.dist_eq, Real.dist_eq, Real.dist_eq]
      exact max_lt hc.1 hc.2
    have := hball hd
    rw [Real.dist_eq] at this
    exact absurd hω (not_le.mpr this)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using (hX δ hδ).add (hY δ hδ)) (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => (measure_mono (hsub n)).trans (measure_union_le _ _))

/-- Continuous mapping in one variable. -/
lemma CvP.comp {X : ∀ n, Ω n → ℝ} {a : ℝ} (hX : CvP μ X a) (F : ℝ → ℝ) (hF : ContinuousAt F a) :
    CvP μ (fun n ω => F (X n ω)) (F a) := by
  have h := CvP.comp₂ hX hX (fun x _ => F x) (hF.comp continuousAt_fst)
  exact h

lemma CvP.add {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvP μ X a) (hY : CvP μ Y b) :
    CvP μ (fun n ω => X n ω + Y n ω) (a + b) :=
  hX.comp₂ hY (· + ·) (continuous_add.continuousAt)

lemma CvP.sub {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvP μ X a) (hY : CvP μ Y b) :
    CvP μ (fun n ω => X n ω - Y n ω) (a - b) :=
  hX.comp₂ hY (· - ·) (continuous_sub.continuousAt)

lemma CvP.mul {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvP μ X a) (hY : CvP μ Y b) :
    CvP μ (fun n ω => X n ω * Y n ω) (a * b) :=
  hX.comp₂ hY (· * ·) (continuous_mul.continuousAt)

lemma CvP.div {X Y : ∀ n, Ω n → ℝ} {a b : ℝ} (hX : CvP μ X a) (hY : CvP μ Y b) (hb : b ≠ 0) :
    CvP μ (fun n ω => X n ω / Y n ω) (a / b) :=
  hX.comp₂ hY (· / ·) (continuousAt_fst.div continuousAt_snd hb)

lemma CvP.sqrt {X : ∀ n, Ω n → ℝ} {a : ℝ} (hX : CvP μ X a) :
    CvP μ (fun n ω => Real.sqrt (X n ω)) (Real.sqrt a) :=
  hX.comp Real.sqrt Real.continuous_sqrt.continuousAt

lemma CvP.finset_sum {ι : Type*} (s : Finset ι) {X : ι → ∀ n, Ω n → ℝ} {a : ι → ℝ}
    (h : ∀ i ∈ s, CvP μ (X i) (a i)) :
    CvP μ (fun n ω => ∑ i ∈ s, X i n ω) (∑ i ∈ s, a i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using CvP.const (μ := μ) 0
  | insert j s hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (h j (Finset.mem_insert_self j s)).add (ih fun i hi => h i (Finset.mem_insert_of_mem hi))

/-- Transport along measure-preserving maps: if μ' n maps to μ n under f n, a limit under μ n holds for the
    composed variables under μ' n. -/
lemma CvP.transport {Ω' : ℕ → Type*} [∀ n, MeasurableSpace (Ω' n)] {μ' : ∀ n, Measure (Ω' n)}
    {f : ∀ n, Ω' n → Ω n} (hf : ∀ n, Measurable (f n)) (hmap : ∀ n, (μ' n).map (f n) = μ n)
    {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP μ X c) : CvP μ' (fun n ω => X n (f n ω)) c := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (h ε hε)
    (Eventually.of_forall fun n => zero_le) (Eventually.of_forall fun n => ?_)
  have := Measure.le_map_apply (μ := μ' n) (hf n).aemeasurable {ω | ε ≤ |X n ω - c|}
  rw [hmap n] at this
  exact this

/-- Two families of events that cover everything and whose probabilities tend to 0 are impossible. -/
lemma CvP.false_of_cover [∀ n, IsProbabilityMeasure (μ n)] {A B : ∀ n, Set (Ω n)}
    (hA : Tendsto (fun n => μ n (A n)) atTop (𝓝 0)) (hB : Tendsto (fun n => μ n (B n)) atTop (𝓝 0))
    (hcov : ∀ n ω, ω ∈ A n ∨ ω ∈ B n) : False := by
  have hone : ∀ n, 1 ≤ μ n (A n) + μ n (B n) := fun n =>
    calc (1 : ENNReal) = μ n Set.univ := measure_univ.symm
      _ ≤ μ n (A n ∪ B n) := measure_mono fun ω _ => hcov n ω
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto (hA.add hB) (Eventually.of_forall hone)
  simp at this

/-- A limit in probability of nonnegative variables is nonnegative. -/
lemma CvP.nonneg [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → ℝ} {a : ℝ} (h : CvP μ X a)
    (hX : ∀ n ω, 0 ≤ X n ω) : 0 ≤ a := by
  by_contra ha
  rw [not_le] at ha
  refine CvP.false_of_cover (A := fun n => {ω | -a / 2 ≤ |X n ω - a|}) (B := fun _ => ∅)
    (h _ (by linarith)) (by simp) fun n ω => Or.inl ?_
  show -a / 2 ≤ |X n ω - a|
  rw [abs_of_nonneg (by linarith [hX n ω])]
  linarith [hX n ω]

end CvP

end TensorEngine.Programs
