/- The mixed moment behind a product VJP after a Gaussian transpose. Unlike the independent-entry
   identity this allows the upstream gradient, the gate and a learned offset to depend on observations
   of the matrix. The observation model and the required spread bounds are not checked by the core. -/
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.Gaussian.Basic
import TensorEngine.Proofs.Gaussian.AdaptiveQueries.Matrix

open MeasureTheory ProbabilityTheory Matrix
open scoped Matrix ProbabilityTheory

noncomputable section

namespace TensorEngine.Core.MulBackward

open GaussianCond

variable {m n : ℕ}

private lemma form_second (A : Fin m → Fin n → ℝ) (u : ℝ) :
    Integrable (fun W => (u + form A W) ^ 2) (law m n 1) ∧
    (∫ W, (u + form A W) ^ 2 ∂law m n 1) = u ^ 2 + ∑ i, ∑ j, A i j ^ 2 := by
  have he (i : Fin m) (j : Fin n) : (∫ W, W i j ∂law m n 1) = 0 := by
    have h := integral_id_gaussianReal (μ := 0) (v := 1)
    rw [← map_entry 1 i j, integral_map (f := fun z : ℝ => z)
      (memLp_entry 1 i j).aestronglyMeasurable.aemeasurable (by fun_prop)] at h
    exact h
  have hf : MemLp (form A) 2 (law m n 1) :=
    memLp_finsetSum _ fun i _ => memLp_finsetSum _ fun j _ => (memLp_entry 1 i j).const_mul _
  have hz : (∫ W, form A W ∂law m n 1) = 0 := by
    simp only [form_eq_sum_prod]
    rw [integral_finsetSum _ (fun p _ => ((memLp_entry 1 p.1 p.2).const_mul (A p.1 p.2)).integrable (by norm_num))]
    simp_rw [integral_const_mul, he, mul_zero, Finset.sum_const_zero]
  have hs := covariance_form 1 A A
  rw [covariance_eq_sub hf hf, hz, zero_mul, sub_zero, NNReal.coe_one, one_mul] at hs
  simp only [Pi.mul_apply, ← sq] at hs
  refine ⟨((memLp_const u).add hf).integrable_sq, ?_⟩
  simp_rw [add_sq]
  have h1 := (hf.integrable (by norm_num)).const_mul (2 * u)
  have h2 : Integrable (fun W => u ^ 2 + 2 * u * form A W) (law m n 1) :=
    (integrable_const (u ^ 2)).add h1
  rw [integral_add h2 hf.integrable_sq, integral_add (integrable_const _) h1,
    integral_const_mul, hz, hs]
  simp

/-- Transpose of the random component plus the already determined contribution, e.g. a learned update. -/
def signal (k : ℝ) (W : Matrix (Fin m) (Fin n) ℝ) (g : Fin m → ℝ) (d : Fin n → ℝ) (j : Fin n) :=
  Ops.linearT k (fun i l => W i l) g j + d j

private lemma signal_split (K Z : Matrix (Fin m) (Fin n) ℝ)
    (L : Matrix (Fin m) (Fin m) ℝ) (R : Matrix (Fin n) (Fin n) ℝ)
    (k : ℝ) (g : Fin m → ℝ) (d : Fin n → ℝ) (j : Fin n) :
    signal k (K + L * Z * R) g d j = signal k K g d j +
      form (fun i l => k * (g ᵥ* L) i * R l j) (fun i l => Z i l) := by
  have expand (A : Matrix (Fin m) (Fin n) ℝ) : signal k A g d j = (g ᵥ* A) j * k + d j := by
    rw [signal, Ops.linearT_apply]
    rfl
  rw [expand, expand, vecMul_add, ← vecMul_vecMul, ← vecMul_vecMul, Pi.add_apply, add_mul, add_right_comm]
  congr 1
  change (∑ l, (∑ i, (g ᵥ* L) i * Z i l) * R l j) * k = _
  simp only [Finset.sum_mul, form]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun l _ => by ring

open Gaussian.AdaptiveQueries

variable {X : Type} [MeasurableSpace X]

abbrev History (X : Type) (m n t : ℕ) := X × (Fin (t * matrixWidth (Fin m) (Fin n)) → ℝ)

def history (q : MatrixQueries (Fin m) (Fin n) X) (t : ℕ)
    (z : X × Matrix (Fin m) (Fin n) ℝ) : History X m n t :=
  (z.1, q.transcript z.1 t z.2)

/-- Predicted second moment before multiplying by the gate. Both g and d may depend on the
    gate through the history. The fresh variance is the product of the unobserved signal energy
    and the residual coordinate leverage. -/
def predicted (q : MatrixQueries (Fin m) (Fin n) X) (t : ℕ) (k : ℝ) (j : Fin n)
    (g : History X m n t → Fin m → ℝ) (d : History X m n t → Fin n → ℝ) (h : History X m n t) :=
  let K := q.knownPart h.1 h.2
  let L := 1 - q.outputProjection h.1 h.2
  let R := 1 - q.inputProjection h.1 h.2
  signal k K (g h) (d h) j ^ 2 + (k ^ 2 * ∑ i, (g h ᵥ* L) i ^ 2) * R j j

/-- After adaptive forward and transpose queries, the conditional second moment of the executed
    product VJP entry. The gain k includes the draw std. B is any observed gate, g any observed
    signal, d any observed additive contribution (e.g. from trained weights). -/
theorem posterior_entry (q : MatrixQueries (Fin m) (Fin n) X) (t : ℕ) (k : ℝ) (j : Fin n)
    (g : History X m n t → Fin m → ℝ) (d : History X m n t → Fin n → ℝ)
    (B : History X m n t → ℝ) (h : History X m n t) :
    let μ := markedMatrixPosteriorKernel q 0 1 t h
    let loss := fun W => Ops.mulElem (signal k W (g h) (d h) j) (B h) ^ 2
    Integrable loss μ ∧ (∫ W, loss W ∂μ) = predicted q t k j g d h * B h ^ 2 := by
  let K := q.knownPart h.1 h.2
  let L := 1 - q.outputProjection h.1 h.2
  let R := 1 - q.inputProjection h.1 h.2
  have hp := q.inputProjection_spec h.1 h.2
  have hs : Rᵀ = R := by simp [R, hp.1]
  have hi : R * R = R := (show IsIdempotentElem (q.inputProjection h.1 h.2) from hp.2.1).one_sub.eq
  have hr : (∑ l, R l j ^ 2) = R j j := by
    calc
      _ = (Rᵀ * R) j j := by simp [Matrix.mul_apply, sq]
      _ = R j j := by rw [hs, hi]
  have hm : Measurable (fun Z : Matrix (Fin m) (Fin n) ℝ => K + L * Z * R) :=
    (continuous_const.add ((continuous_const.matrix_mul continuous_id).matrix_mul continuous_const)).measurable
  intro μ loss
  have hd : μ = (law m n 1).map (fun Z => K + L * Matrix.of Z * R) := by
    unfold μ
    rw [markedMatrixPosteriorKernel_apply, matrixLaw_fin]
    simp only [one_smul]
    rw [Measure.map_map hm (Matrix.measurable_of _ _ _)]
    rfl
  have he : Measurable loss := by
    simp only [loss, signal, Ops.mulElem, Ops.linearT_apply]
    fun_prop
  have hm' : Measurable (fun Z : Fin m → Fin n → ℝ => K + L * Matrix.of Z * R) := hm.comp (Matrix.measurable_of _ _ _)
  rw [hd, integrable_map_measure he.aestronglyMeasurable hm'.aemeasurable,
    integral_map hm'.aemeasurable he.aestronglyMeasurable]
  simp only [Function.comp_def, loss, Ops.mulElem, signal_split, mul_pow, Matrix.of_apply]
  refine ⟨(form_second _ _).1.mul_const _, ?_⟩
  rw [integral_mul_const, (form_second _ _).2]
  simp only [mul_pow, ← Finset.mul_sum, hr, ← Finset.sum_mul]
  rfl

/-- Integrating the posterior over both the independent mark and the observed answers gives
    the actual mixed moment. No independence of the backward signal and the gate is used. -/
theorem adaptive_energy (ν : Measure X) [IsProbabilityMeasure ν]
    (q : MatrixQueries (Fin m) (Fin n) X) (t : ℕ) (k : ℝ) (j : Fin n)
    {g : History X m n t → Fin m → ℝ} {d : History X m n t → Fin n → ℝ}
    {B : History X m n t → ℝ} (hg : Measurable g) (hd : Measurable d) (hb : Measurable B) :
    let μ := ν.prod (matrixLaw (Fin m) (Fin n))
    let ρ := μ.map (history q t)
    let A := predicted q t k j g d
    let DY := fun z => signal k z.2 (g (history q t z)) (d (history q t z)) j
    let V := fun z => Ops.mulElem (DY z) (B (history q t z)) ^ 2
    Integrable (fun h => A h * B h ^ 2) ρ →
      Integrable V μ ∧ (∫ z, V z ∂μ) = ∫ h, A h * B h ^ 2 ∂ρ := by
  intro μ ρ A DY V hI
  let κ := markedMatrixPosteriorKernel q 0 1 t
  let pair := fun z => (history q t z, z.2)
  let F : History X m n t × Matrix (Fin m) (Fin n) ℝ → ℝ :=
    fun p => Ops.mulElem (signal k p.2 (g p.1) (d p.1) j) (B p.1) ^ 2
  have hm : Measurable pair := (measurable_fst.prodMk (q.measurable_transcript_joint t)).prodMk measurable_snd
  have hf : Measurable F := by
    simp only [F, signal, Ops.mulElem, Ops.linearT_apply]
    fun_prop
  have hj : μ.map pair = ρ ⊗ₘ κ := by
    have h := (hasCondDistrib_adaptive_matrix_marked ν q 0 zero_lt_one t).map_eq
    simp only [one_pow, Real.toNNReal_one] at h
    exact h
  have hi : Integrable F (ρ ⊗ₘ κ) := by
    refine (Measure.integrable_compProd_iff hf.aestronglyMeasurable).mpr
      ⟨ae_of_all _ fun h => (posterior_entry q t k j g d B h).1, ?_⟩
    refine hI.congr (ae_of_all _ fun h => ?_)
    simp only [F, Real.norm_eq_abs, abs_pow, sq_abs]
    exact (posterior_entry q t k j g d B h).2.symm
  change Integrable (F ∘ pair) μ ∧ (∫ z, F (pair z) ∂μ) = _
  rw [← integrable_map_measure hf.aestronglyMeasurable hm.aemeasurable,
    ← integral_map hm.aemeasurable hf.aestronglyMeasurable, hj, Measure.integral_compProd hi]
  exact ⟨hi, integral_congr_ae (ae_of_all _ fun h => (posterior_entry q t k j g d B h).2)⟩

/-- A bound on RMS divided by mean for a nonnegative energy. A width family needs a common C.
    On a squared gate this is a normalized fourth-moment bound. -/
def Spread (μ : Measure X) (A : X → ℝ) (C : ℝ) : Prop :=
  MemLp A 2 μ ∧ Real.sqrt (∫ x, A x ^ 2 ∂μ) ≤ C * ∫ x, A x ∂μ

private lemma cs {μ : Measure X} {A Z : X → ℝ} (ha : ∀ x, 0 ≤ A x) (hz : ∀ x, 0 ≤ Z x)
    (hA : MemLp A 2 μ) (hZ : MemLp Z 2 μ) :
    (∫ x, A x * Z x ∂μ) ≤ Real.sqrt (∫ x, A x ^ 2 ∂μ) * Real.sqrt (∫ x, Z x ^ 2 ∂μ) := by
  have h := integral_mul_le_Lp_mul_Lq_of_nonneg Real.HolderConjugate.two_two (ae_of_all _ ha)
    (ae_of_all _ hz) (by simpa using hA) (by simpa using hZ)
  simpa [Real.sqrt_eq_rpow, Real.rpow_two] using h

/-- Two-sided comparison from separate marginal bounds, not a factorisation. The probability
    bound costs at most half the signal energy on the low-gate event. -/
theorem marginal_comparison {μ : Measure X} [IsProbabilityMeasure μ] {A Z : X → ℝ} {C D τ : ℝ}
    (ha : ∀ x, 0 ≤ A x) (hz : ∀ x, 0 ≤ Z x) (hm : Measurable Z)
    (hA : Spread μ A C) (hZ : Spread μ Z D) (ht : 0 ≤ τ)
    (hb : 4 * C ^ 2 * μ.real {x | Z x < τ * ∫ y, Z y ∂μ} ≤ 1) :
    let S := (∫ x, A x ∂μ) * ∫ x, Z x ∂μ
    τ / 2 * S ≤ ∫ x, A x * Z x ∂μ ∧ (∫ x, A x * Z x ∂μ) ≤ C * D * S := by
  let T := {x | Z x < τ * ∫ y, Z y ∂μ}
  have hmT : MeasurableSet T := measurableSet_lt hm measurable_const
  have h0 := integral_nonneg (μ := μ) (f := A) ha
  have hz0 := integral_nonneg (μ := μ) (f := Z) hz
  constructor
  · have hi : MemLp (T.indicator (1 : X → ℝ)) 2 μ := (memLp_const (1 : ℝ)).indicator hmT
    have hc := cs (Z := T.indicator 1) ha (fun _ => Set.indicator_nonneg (fun _ _ => zero_le_one) _) hA.1 hi
    have hid (x : X) : T.indicator (1 : X → ℝ) x ^ 2 = T.indicator 1 x := by
      by_cases h : x ∈ T <;> simp [h]
    simp_rw [hid, integral_indicator_one hmT] at hc
    have hbad : (∫ x, A x * T.indicator 1 x ∂μ) ≤ (∫ x, A x ∂μ) / 2 := by
      have h : C * Real.sqrt (μ.real T) ≤ 1 / 2 := by
        apply le_of_sq_le_sq _ (by norm_num)
        rw [mul_pow, Real.sq_sqrt measureReal_nonneg]
        change 4 * C ^ 2 * μ.real T ≤ 1 at hb
        linarith
      refine hc.trans ((mul_le_mul_of_nonneg_right hA.2 (Real.sqrt_nonneg _)).trans ?_)
      linarith [mul_le_mul_of_nonneg_left h h0]
    calc
      _ = ((∫ x, A x ∂μ) / 2) * (τ * ∫ y, Z y ∂μ) := by ring
      _ ≤ ((∫ x, A x ∂μ) - ∫ x, A x * T.indicator 1 x ∂μ) * (τ * ∫ y, Z y ∂μ) :=
        mul_le_mul_of_nonneg_right (by linarith) (mul_nonneg ht hz0)
      _ ≤ _ := by
        have hI : Integrable (fun x => A x * T.indicator 1 x) μ := hA.1.integrable_mul hi
        rw [← integral_sub (hA.1.integrable (by norm_num)) hI, ← integral_mul_const]
        apply integral_mono (((hA.1.integrable (by norm_num)).sub hI).mul_const _)
          (hA.1.integrable_mul hZ.1)
        intro x
        by_cases hx : x ∈ T
        · simpa [hx] using mul_nonneg (ha x) (hz x)
        · have hr : τ * (∫ y, Z y ∂μ) ≤ Z x := le_of_not_gt hx
          simpa [hx] using mul_le_mul_of_nonneg_left hr (ha x)
  · refine (cs ha hz hA.1 hZ.1).trans ?_
    exact (mul_le_mul hA.2 hZ.2 (Real.sqrt_nonneg _) ((Real.sqrt_nonneg _).trans hA.2)).trans_eq (by ring)

/-- For an iid standard Gaussian matrix with independent auxiliary randomness, the two sides
    of the backward product's exponent reading follow from spread of the predicted entry energy
    and of the squared gate, plus a small-ball estimate on the gate alone. Set τ = 0 for just
    the upper bound. These are bounds across histories, not just within a single vector. -/
theorem adaptive_mixed (ν : Measure X) [IsProbabilityMeasure ν]
    (q : MatrixQueries (Fin m) (Fin n) X) (t : ℕ) (k : ℝ) (j : Fin n)
    {g : History X m n t → Fin m → ℝ} {d : History X m n t → Fin n → ℝ}
    {B : History X m n t → ℝ} (hg : Measurable g) (hd : Measurable d) (hb : Measurable B)
    {C D τ : ℝ} (ht : 0 ≤ τ) :
    let μ := ν.prod (matrixLaw (Fin m) (Fin n))
    let ρ := μ.map (history q t)
    let DY := fun z => signal k z.2 (g (history q t z)) (d (history q t z)) j
    let V := fun z => Ops.mulElem (DY z) (B (history q t z)) ^ 2
    let S := (∫ z, DY z ^ 2 ∂μ) * ∫ z, B (history q t z) ^ 2 ∂μ
    Spread ρ (predicted q t k j g d) C → Spread ρ (fun h => B h ^ 2) D →
      4 * C ^ 2 * ρ.real {h | B h ^ 2 < τ * ∫ a, B a ^ 2 ∂ρ} ≤ 1 →
      Integrable V μ ∧ τ / 2 * S ≤ ∫ z, V z ∂μ ∧ (∫ z, V z ∂μ) ≤ C * D * S := by
  intro μ ρ DY V S hA hB hsmall
  have hm : Measurable (history q t) := measurable_fst.prodMk (q.measurable_transcript_joint t)
  have : IsProbabilityMeasure ρ := (Measure.isProbabilityMeasure_map_iff hm.aemeasurable).2 inferInstance
  have ha (h : History X m n t) : 0 ≤ predicted q t k j g d h := by
    have hh := (posterior_entry q t k j g d (fun _ => 1) h).2
    simp only [one_pow, mul_one] at hh
    rw [← hh]
    exact integral_nonneg fun _ => sq_nonneg _
  have hx := marginal_comparison ha (fun _ => sq_nonneg _) (hb.pow_const 2) hA hB ht hsmall
  obtain ⟨hi, he⟩ := adaptive_energy ν q t k j hg hd hb (hA.1.integrable_mul hB.1)
  have h1 := (adaptive_energy ν q t k j hg hd (measurable_const (a := (1 : ℝ)))
    (by simpa using hA.1.integrable (by norm_num))).2
  simp only [Ops.mulElem, one_pow, mul_one] at h1
  refine ⟨hi, ?_⟩
  dsimp only [S, V, DY, μ]
  rw [he, h1, ← integral_map hm.aemeasurable (hb.pow_const 2).aestronglyMeasurable]
  exact hx

/-- A nonempty history: a single observation of the first column. -/
def oneQuery : MatrixQueries (Fin 2) (Fin 4) Bool where
  forward _ _ := True
  measurable_forward _ := by simp
  rightInput _ _ := Pi.single 0 1
  leftInput _ _ := 0
  measurable_rightInput _ := measurable_const
  measurable_leftInput _ := measurable_const

/-- A dependent example with both predictable and fresh energy. A fair mark chooses the gate
    and the predictable part to be 1 or 2. The mixed moment is 27/2, not (9/2)(5/2). -/
theorem adaptive_mixed_witness :
    ∃ (ν : Measure Bool) (_ : IsProbabilityMeasure ν) (d : History Bool 2 4 1 → Fin 4 → ℝ),
      let μ := ν.prod (matrixLaw (Fin 2) (Fin 4))
      let ρ := μ.map (history oneQuery 1)
      let A := predicted oneQuery 1 1 1 (fun _ => 1) d
      let B : History Bool 2 4 1 → ℝ := fun h => if h.1 then 1 else 2
      let DY := fun z => signal 1 z.2 1 (d (history oneQuery 1 z)) 1
      let gate := fun z => B (history oneQuery 1 z)
      let V := fun z => Ops.mulElem (DY z) (gate z) ^ 2
      Measurable d ∧ Spread ρ A 2 ∧ Spread ρ (fun h => B h ^ 2) 2 ∧
        ρ.real {h | B h ^ 2 < 1 / 4 * ∫ a, B a ^ 2 ∂ρ} = 0 ∧
        (∫ z, DY z ^ 2 ∂μ) = 9/2 ∧ (∫ z, gate z ^ 2 ∂μ) = 5/2 ∧ (∫ z, V z ∂μ) = 27/2 ∧
        (∫ z, V z ∂μ) ≠ (∫ z, DY z ^ 2 ∂μ) * ∫ z, gate z ^ 2 ∂μ := by
  let ν : Measure Bool := (2 : ENNReal)⁻¹ • Measure.dirac true + (2 : ENNReal)⁻¹ • Measure.dirac false
  have hn : IsProbabilityMeasure ν := ⟨by simp [ν, ENNReal.inv_two_add_inv_two]⟩
  let b : Bool → ℝ := fun x => if x then 1 else 2
  let K := fun h : History Bool 2 4 1 => oneQuery.knownPart h.1 h.2
  let d := fun h : History Bool 2 4 1 => fun j => b h.1 - Ops.linearT 1 (fun i l => K h i l) 1 j
  have hK : Measurable K := oneQuery.measurable_affineKnownPart_joint 0 1 1
  have hb : Measurable b := measurable_of_finite _
  have hd : Measurable d := by
    simp only [d, Ops.linearT_apply]
    fun_prop
  refine ⟨ν, hn, d, ?_⟩
  intro μ ρ A B DY gate V
  have hA (h : History Bool 2 4 1) : A h = b h.1 ^ 2 + 2 := by
    have ho : oneQuery.outputProjection h.1 h.2 = 0 := by
      refine Matrix.ext_of_mulVec_single fun j => ?_
      rw [Matrix.zero_mulVec, (oneQuery.outputProjection_spec h.1 h.2).2.2]
      simp [MatrixQueries.v, oneQuery]
    have hr : oneQuery.inputProjection h.1 h.2 1 1 = 0 := by
      have hh : (oneQuery.inputProjection h.1 h.2).mulVec (Pi.single 1 1) = 0 := by
        rw [(oneQuery.inputProjection_spec h.1 h.2).2.2]
        norm_num [oneQuery, MatrixQueries.u]
      simpa [Matrix.mulVec_single_one] using congrFun hh 1
    norm_num [A, predicted, signal, d, K, ho, hr, Matrix.sub_apply, Fin.sum_univ_succ]
  have hm : Measurable (history oneQuery 1) := measurable_fst.prodMk (oneQuery.measurable_transcript_joint 1)
  have hmap : ρ.map Prod.fst = ν := by
    unfold ρ
    rw [Measure.map_map measurable_fst hm]
    change μ.map Prod.fst = ν
    simp [μ, Measure.map_fst_prod]
  have avg (f : Bool → ℝ) : (∫ h, f h.1 ∂ρ) = (f true + f false) / 2 := by
    rw [← integral_map measurable_fst.aemeasurable (measurable_of_finite f).aestronglyMeasurable, hmap,
      integral_fintype Integrable.of_finite]
    norm_num [ν, measureReal_def, Measure.dirac_apply]
    ring
  have hB : Measurable B := hb.comp measurable_fst
  have : IsProbabilityMeasure ρ := (Measure.isProbabilityMeasure_map_iff hm.aemeasurable).2 inferInstance
  have eA : (∫ h, A h ∂ρ) = 9/2 := by
    simp_rw [hA]
    rw [avg (fun x => b x ^ 2 + 2)]
    norm_num [b]
  have eB : (∫ h, B h ^ 2 ∂ρ) = 5/2 := by
    convert avg (fun x => b x ^ 2) using 1
    norm_num [b]
  have ma : MemLp A 2 ρ := by
    have he : A = fun h => B h ^ 2 + 2 := funext hA
    rw [he]
    refine MemLp.of_bound (by fun_prop) 6 (ae_of_all _ fun h => ?_)
    cases hc : h.1 <;> norm_num [B, hc]
  have mb : MemLp (fun h => B h ^ 2) 2 ρ := by
    refine MemLp.of_bound (by fun_prop) 4 (ae_of_all _ fun h => ?_)
    cases hc : h.1 <;> norm_num [B, hc]
  refine ⟨hd, ⟨ma, ?_⟩, ⟨mb, ?_⟩, ?_, ?_⟩
  · rw [eA, Real.sqrt_le_iff]
    simp_rw [hA]
    rw [avg (fun x => (b x ^ 2 + 2) ^ 2)]
    norm_num [b]
  · rw [eB, Real.sqrt_le_iff]
    change _ ∧ (∫ h, (b h.1 ^ 2) ^ 2 ∂ρ) ≤ _
    rw [avg (fun x => (b x ^ 2) ^ 2)]
    norm_num [b]
  · rw [eB]
    have he : {h | B h ^ 2 < 1 / 4 * (5 / 2 : ℝ)} = ∅ := by
      ext h
      cases hc : h.1 <;> norm_num [B, hc]
    rw [he]
    simp
  have ey : (∫ z, DY z ^ 2 ∂μ) = 9/2 := by
    have h := (adaptive_energy ν oneQuery 1 1 1 (measurable_const (a := 1)) hd
      (measurable_const (a := (1 : ℝ))) (by simpa using ma.integrable (by norm_num))).2
    simp only [Ops.mulElem, one_pow, mul_one] at h
    exact h.trans eA
  have eg : (∫ z, gate z ^ 2 ∂μ) = 5/2 := by
    unfold gate
    rw [← integral_map hm.aemeasurable (hB.pow_const 2).aestronglyMeasurable]
    exact eB
  have ev : (∫ z, V z ∂μ) = 27/2 := by
    refine (adaptive_energy ν oneQuery 1 1 1 (measurable_const (a := 1)) hd hB
      (ma.integrable_mul mb)).2.trans ?_
    change (∫ h, A h * b h.1 ^ 2 ∂ρ) = _
    simp_rw [hA]
    rw [avg (fun x => (b x ^ 2 + 2) * b x ^ 2)]
    norm_num [b]
  exact ⟨ey, eg, ev, by norm_num [ey, eg, ev]⟩

end TensorEngine.Core.MulBackward
