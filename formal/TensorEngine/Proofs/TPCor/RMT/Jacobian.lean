import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Matrix.PosDef
import Mathlib.MeasureTheory.Integral.RieszMarkovKakutani.Real
import Mathlib.MeasureTheory.Measure.LevyProkhorovMetric
import Mathlib.MeasureTheory.Measure.Prokhorov
import Mathlib.Topology.Order.ProjIcc
import TensorEngine.Proofs.BlockDepthTwo.HalfIntervals
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.OuterAS.Concentration
import TensorEngine.Proofs.TPCor.RMT.FreeProductMoments

open MeasureTheory ProbabilityTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

variable {d n : ℕ}

/-- The square weights start after the fixed-fan-in input layer of Limits.pre [J:27–39]. -/
def bodyRaw (d n : ℕ) : (s : ℕ) → Limits.Space d n (s + 1) → Fin s → Square n
  | 0, _ => Fin.elim0
  | s + 1, p => Fin.snoc (α := fun _ => Square n) (bodyRaw d n s p.1) (Matrix.of p.2)

def gates (φ g : ℝ → ℝ) (x : Fin d → ℝ) :
    (s : ℕ) → Limits.Space d n (s + 1) → Fin s → Fin n → ℝ
  | 0, _ => Fin.elim0
  | s + 1, p => Fin.snoc (α := fun _ => Fin n → ℝ) (gates φ g x s p.1)
      (fun i => g (Limits.pre d n 1 φ x s p.1 i))

theorem gates_apply (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1))
    (j : Fin s) (i : Fin n) : gates φ g x s p j i = g (gates φ id x s p j i) := by
  sorry

/-- The ordered body product uses the supplied gate at each executed preactivation. -/
def bodyGateProduct (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) :
    Square n :=
  ((List.ofFn fun j : Fin s => ((Real.sqrt n)⁻¹ • bodyRaw d n s p j) *
    Matrix.diagonal (gates φ g x s p j)).reverse).prod

def bodyGram (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) : Square n :=
  let J := bodyGateProduct φ g x s p
  J.conjTranspose * J

theorem bodyGram_hermitian (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) :
    (bodyGram φ g x s p).IsHermitian := Matrix.isHermitian_conjTranspose_mul_self _

def bodyMap (φ : ℝ → ℝ) : (s : ℕ) → Limits.Space d n (s + 1) → (Fin n → ℝ) → Fin n → ℝ
  | 0, _ => id
  | s + 1, p => fun h => Ops.linear ((Real.sqrt n)⁻¹) p.2 (fun i => φ (bodyMap φ s p.1 h i))

def firstPre (φ : ℝ → ℝ) (x : Fin d → ℝ) : (s : ℕ) → Limits.Space d n (s + 1) → Fin n → ℝ
  | 0, p => Limits.pre d n 1 φ x 0 p
  | s + 1, p => firstPre φ x s p.1

def derivativeMatrix (φ : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1)) : Square n :=
  Matrix.of fun i j => (fderiv ℝ (bodyMap φ s p) (firstPre φ x s p)) (Pi.single j 1) i

/-- At differentiable executed preactivations the matrix product is the derivative of the body [J:27–36]. -/
theorem bodyGateProduct_derivative (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s : ℕ) (p : Limits.Space d n (s + 1))
    (hg : ∀ j i, HasDerivAt φ (g (gates φ id x s p j i)) (gates φ id x s p j i)) :
    ∃ L : (Fin n → ℝ) →L[ℝ] (Fin n → ℝ), HasFDerivAt (bodyMap φ s p) L (firstPre φ x s p) ∧
      ∀ v, L v = (bodyGateProduct φ g x s p).mulVec v := by
  sorry

def gateMoment (φ g : ℝ → ℝ) (x : Fin d → ℝ) (j k : ℕ) : ℝ :=
  let q := Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j
  Limits.gaussAvg (fun z => g z ^ (2 * k)) q.toNNReal

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [probP : IsProbabilityMeasure P]

structure MLPDraw (P : Measure Ω) (d s : ℕ) where
  raw : (n : ℕ) → Ω → Limits.Space d (n + 1) (s + 1)
  law : ∀ n, MeasurePreserving (raw n) P (Limits.law d (n + 1) (s + 1))

/-- A marginal of the executed product law supplies exactly the independent body matrices [J:39]. -/
theorem body_weight_law {s : ℕ} (X : MLPDraw P d s) (n : ℕ) :
    MeasurePreserving (fun ω (a : Programs.Idx s (n + 1)) =>
      bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2) P (Programs.matsLaw s (n + 1)) := by
  sorry

/-- The gate may be a bounded Borel version of a weak derivative, including a specified value at an atom. -/
structure GateData (φ g : ℝ → ℝ) : Prop where
  activation_measurable : Measurable φ
  activation_growth : ∃ C : ℝ, ∃ p : ℕ, ∀ x, |φ x| ≤ C * (1 + |x|) ^ p
  gate_measurable : Measurable g
  gate_bound : ∃ R : ℝ, ∀ x, |g x| ≤ R

/-- Gaussian layers avoid derivative exceptions except at zero-variance inputs [N:60–71, J:73–76]. -/
theorem bodyGateProduct_eq_derivative_as {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (hder : ∀ᵐ z ∂volume, HasDerivAt φ (g z) z)
    (hzero : ∀ j : Fin s, 0 < Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j ∨ HasDerivAt φ (g 0) 0) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop,
      let p := X.raw n ω
      DifferentiableAt ℝ (bodyMap φ s p) (firstPre φ x s p) ∧
        derivativeMatrix φ x s p = bodyGateProduct φ g x s p := by
  sorry

/-- The Borel forward master theorem gives each squared-gate marginal, including zero variances [N:60–71, J:58]. -/
theorem mlp_gate_moments {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (j : Fin s) (k : ℕ) :
    ASLimit P (fun n ω => (∑ i, gates φ g x s (X.raw n ω) j i ^ (2 * k)) / (n + 1 : ℕ))
      (gateMoment φ g x j k) := by
  sorry

/-- The normalized body Gram power is the matrix word to which the joint planar law applies [J:32–36]. -/
theorem bodyGram_word (φ g : ℝ → ℝ) (x : Fin d → ℝ) (s k : ℕ) (p : Limits.Space d n (s + 1)) :
    normalizedTrace (bodyGram φ g x s p ^ k) =
      wordTrace (gramWord s k) (fun j => (Real.sqrt n)⁻¹ • bodyRaw d n s p j)
        (fun j => Matrix.diagonal (gates φ g x s p j)) := by
  sorry

/-- The finite Gram moment polynomial preserves almost-sure convergence of the separate gate moments [J:46–57]. -/
theorem gram_word_limit {s : ℕ} {W : (n : ℕ) → Ω → Fin s → Square (n + 1)}
    {b : (n : ℕ) → Ω → Fin s → Fin (n + 1) → ℝ} {a : Fin s → ℕ → ℝ}
    (h : PlanarAS P W (fun n ω j => Matrix.diagonal (b n ω j)))
    (hm : ∀ j k, ASLimit P (fun n ω => (∑ i, b n ω j i ^ (2 * k)) / (n + 1 : ℕ)) (a j k))
    (k : ℕ) : ASLimit P (fun n ω => wordTrace (gramWord s k) (W n ω)
      (fun j => Matrix.diagonal (b n ω j))) (productMoments a k) := by
  sorry

/-- The squared singular moments of the body follow from its gate marginals and circular weights [J:46–57]. -/
theorem bodyGram_trace_moments {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (k : ℕ) :
    ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x s (X.raw n ω) ^ k))
      (productMoments (fun j : Fin s => gateMoment φ g x j) k) := by
  let Y : SquareDraw P s :=
    ⟨fun n ω a => bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2, body_weight_law X⟩
  let b := fun n ω => gates φ g x s (X.raw n ω)
  obtain ⟨R, hR⟩ := hg.gate_bound
  have hb (n ω j i) : |b n ω j i| ≤ R := by
    change |gates φ g x s (X.raw n ω) j i| ≤ R
    rw [gates_apply φ g x s (X.raw n ω) j i]
    exact hR _
  have h := gram_word_limit (diagonal_planarAS Y b R hb) (mlp_gate_moments X hd hg x) k
  simp only [bodyGram_word]
  exact h

open scoped Matrix.Norms.L2Operator in
/-- Pull the summable Gaussian operator tail back along the executed body weights. -/
private theorem body_weights_eventually_bounded {s : ℕ} (X : MLPDraw P d s) :
    ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ j : Fin s,
      ‖(Real.sqrt (n + 1 : ℕ))⁻¹ • bodyRaw d (n + 1) s (X.raw n ω) j‖ ≤ 8 := by
  let raw (n : ℕ) (ω : Ω) (a : Programs.Idx s (n + 1)) :=
    bodyRaw d (n + 1) s (X.raw n ω) a.1 a.2.1 a.2.2
  let bad (n : ℕ) := Programs.NoRank.opBad s n
  have hsum : Rate.SummableRate (fun n => Programs.matsLaw s n (bad n)) :=
    Rate.invSq_summable (fun _ => prob_le_one) (Programs.OuterAS.opBad_invSq s)
  have htail : Rate.SummableRate (fun n => Programs.matsLaw s (n + 1) (bad (n + 1))) :=
    ne_top_of_le_ne_top hsum (ENNReal.tsum_comp_le_tsum_of_injective Nat.succ_injective
      (fun n => Programs.matsLaw s n (bad n)))
  have hraw : Rate.SummableRate (fun n => P (raw n ⁻¹' bad (n + 1))) :=
    Rate.rateIdeal_summableRate.mono (fun n => (body_weight_law X n).measure_preimage_le _) htail
  filter_upwards [ae_eventually_notMem (s := fun n => raw n ⁻¹' bad (n + 1)) hraw] with ω hω
  filter_upwards [hω] with n hn
  intro j
  let W := bodyRaw d (n + 1) s (X.raw n ω) j
  have hj := Programs.NoRank.opOk (W := raw n ω) hn j
  change Programs.Stab.OpNormLe (fun i k => W i k / Real.sqrt (n + 1 : ℕ)) 8 at hj
  rw [Matrix.cstar_norm_def]
  apply BlockDepthTwo.matOp_norm_le (A := (Real.sqrt (n + 1 : ℕ))⁻¹ • W) (by norm_num)
  change Programs.Stab.OpNormLe (fun i k => (Real.sqrt (n + 1 : ℕ))⁻¹ * W i k) 8
  simpa only [div_eq_mul_inv, mul_comm] using hj

open scoped Matrix.Norms.L2Operator in
/-- Submultiplicativity bounds an ordered product, including the empty product. -/
private theorem norm_prod_le_pow_length (l : List (Square (n + 1))) {C : ℝ} (hC : 0 ≤ C)
    (hl : ∀ A ∈ l, ‖A‖ ≤ C) : ‖l.prod‖ ≤ C ^ l.length := by
  induction l with
  | nil => simp
  | cons A l ih =>
    rw [List.prod_cons, List.length_cons, pow_succ']
    exact (norm_mul_le A l.prod).trans (mul_le_mul (hl A (by simp))
      (ih (fun B hB => hl B (List.mem_cons_of_mem _ hB))) (norm_nonneg _) hC)

open scoped Matrix.Norms.L2Operator in
/-- Uniformly bounded gates and the Gaussian operator tail bound the eventual Gram spectra [X:73–77]. -/
theorem bodyGram_spectral_bound {s : ℕ} (X : MLPDraw P d s) {φ g : ℝ → ℝ}
    (hg : ∃ R : ℝ, ∀ z, |g z| ≤ R)
    (x : Fin d → ℝ) : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i,
      (bodyGram_hermitian φ g x s (X.raw n ω)).eigenvalues i ∈ Set.Icc 0 R := by
  obtain ⟨R, hR⟩ := hg
  have hR₀ : 0 ≤ R := (abs_nonneg (g 0)).trans (hR 0)
  refine ⟨((8 * R) ^ s) ^ 2, ?_⟩
  filter_upwards [body_weights_eventually_bounded X] with ω hω
  filter_upwards [hω] with n hn
  let p := X.raw n ω
  let W (j : Fin s) := (Real.sqrt (n + 1 : ℕ))⁻¹ • bodyRaw d (n + 1) s p j
  let F (j : Fin s) := W j * Matrix.diagonal (gates φ g x s p j)
  have hF (j : Fin s) : ‖F j‖ ≤ 8 * R := by
    apply (norm_mul_le (W j) _).trans
    apply mul_le_mul (hn j) _ (norm_nonneg _) (by norm_num)
    rw [Matrix.l2_opNorm_diagonal, pi_norm_le_iff_of_nonneg hR₀]
    intro i
    rw [Real.norm_eq_abs, gates_apply φ g x s p j i]
    exact hR _
  have hJ : ‖bodyGateProduct φ g x s p‖ ≤ (8 * R) ^ s := by
    have hl : ∀ A ∈ (List.ofFn F).reverse, ‖A‖ ≤ 8 * R := by
      intro A hA
      have hmem : A ∈ List.ofFn F := by simpa using hA
      obtain ⟨j, rfl⟩ := (List.mem_ofFn' F A).mp hmem
      exact hF j
    simpa only [List.length_reverse, List.length_ofFn] using
      norm_prod_le_pow_length (List.ofFn F).reverse (mul_nonneg (by norm_num) hR₀) hl
  intro i
  refine ⟨Matrix.eigenvalues_conjTranspose_mul_self_nonneg _ i, ?_⟩
  calc
    _ ≤ ‖bodyGram φ g x s p‖ := (Real.le_norm_self _).trans
      (spectrum.norm_le_norm_of_mem ((bodyGram_hermitian φ g x s p).eigenvalues_mem_spectrum_real i))
    _ = ‖bodyGateProduct φ g x s p‖ ^ 2 := by
      rw [bodyGram, Matrix.l2_opNorm_conjTranspose_mul_self, pow_two]
    _ ≤ ((8 * R) ^ s) ^ 2 := (sq_le_sq₀ (norm_nonneg _) (by positivity)).2 hJ

/-- At width n + 1 the normalization exactly cancels the number of eigenvalues. -/
private theorem esd_isProbability {A : Square (n + 1)} (hA : A.IsHermitian) :
    IsProbabilityMeasure (esd hA) := by
  constructor
  rw [esd, Measure.smul_apply, Measure.finsetSum_apply, smul_eq_mul]
  simp only [measure_univ, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one]
  exact ENNReal.inv_mul_cancel (by positivity) (by finiteness)

include probP in
/-- Compact Gram spectra and convergent moments give a unique compactly supported positive law [R:21–37]. -/
theorem existsUnique_gram_law {A : (n : ℕ) → Ω → Square (n + 1)}
    (hA : ∀ n ω, (A n ω).IsHermitian) {a : ℕ → ℝ}
    (hb : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i, (hA n ω).eigenvalues i ∈ Set.Icc 0 R)
    (hm : ∀ k, ASLimit P (fun n ω => normalizedTrace (A n ω ^ k)) (a k)) :
    ∃! ν : Measure ℝ, CompactLaw ν ∧ (∀ᵐ x ∂ν, 0 ≤ x) ∧ ∀ k, moment ν k = a k := by
  obtain ⟨R, hR⟩ := hb
  have hall : ∀ᵐ ω ∂P, ∀ k, Tendsto (fun n => normalizedTrace (A n ω ^ k)) atTop (𝓝 (a k)) :=
    ae_all_iff.2 hm
  obtain ⟨ω, hbound, hlim⟩ := (hR.and hall).exists
  let B := max R 0
  let I := Set.Icc (0 : ℝ) B
  let clip : ℝ → I := Set.projIcc 0 B (le_max_right R 0)
  have hclip : Continuous clip := continuous_projIcc
  let μ (n : ℕ) : ProbabilityMeasure ℝ := ⟨esd (hA n ω), esd_isProbability (hA n ω)⟩
  let ρ (n : ℕ) : ProbabilityMeasure I := (μ n).map clip
  obtain ⟨L, σ, hσ, hL⟩ := CompactSpace.tendsto_subseq ρ
  let ν : Measure ℝ := (L : Measure I).map Subtype.val
  have hI : ∀ᵐ z ∂ν, z ∈ I :=
    (ae_map_iff (μ := (L : Measure I)) (p := fun z => z ∈ I)
      measurable_subtype_coe.aemeasurable isClosed_Icc.measurableSet).2
      (ae_of_all _ fun z : I => z.property)
  have hν : CompactLaw ν := ⟨inferInstance, B, hI.mono fun z hz => by
    rw [abs_of_nonneg hz.1]
    exact hz.2⟩
  have hmoment (k : ℕ) : moment ν k = a k := by
    let f : BoundedContinuousFunction I ℝ := BoundedContinuousFunction.mkOfCompact
      ⟨fun z => (z : ℝ) ^ k, continuous_subtype_val.pow k⟩
    have hfull : Tendsto (fun n => ∫ z, f z ∂(ρ n : Measure I)) atTop (𝓝 (a k)) := by
      apply (hlim k).congr'
      filter_upwards [hbound] with n hn
      rw [← moment_esd (hA n ω) k]
      change (∫ z : ℝ, z ^ k ∂esd (hA n ω)) = ∫ z, f z ∂(esd (hA n ω)).map clip
      rw [integral_map hclip.measurable.aemeasurable f.continuous.aestronglyMeasurable]
      apply integral_congr_ae
      filter_upwards [ae_esd_of_eigenvalues (hA n ω) hn] with z hz
      change z ^ k = (max 0 (min B z)) ^ k
      rw [min_eq_right (hz.2.trans (le_max_left R 0)), max_eq_right hz.1]
    change (∫ z : ℝ, z ^ k ∂(L : Measure I).map Subtype.val) = a k
    rw [integral_map measurable_subtype_coe.aemeasurable (continuous_id.pow k).aestronglyMeasurable]
    exact tendsto_nhds_unique (ProbabilityMeasure.tendsto_iff_forall_integral_tendsto.1 hL f)
      (hfull.comp hσ.tendsto_atTop)
  refine ⟨ν, ⟨hν, hI.mono (fun _ hz => hz.1), hmoment⟩, ?_⟩
  intro η hη
  have weak (ξ : Measure ℝ) (hc : CompactLaw ξ) (ha : ∀ k, moment ξ k = a k) :
      WeakAS P (fun n w => esd (hA n w)) ξ :=
    weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n) A hA hc
      (fun k => by
        rw [ha k]
        exact hm k)
  letI : IsProbabilityMeasure η := hη.1.1
  apply Measure.ext_of_integral_eq_on_compactlySupported
  intro f
  have hηf := weak η hη.1 hη.2.2 f f.continuous f.hasCompactSupport
  have hνf := weak ν hν hmoment f f.continuous f.hasCompactSupport
  obtain ⟨w, hwη, hwν⟩ := (Filter.Eventually.and hηf hνf).exists
  exact tendsto_nhds_unique hwη hwν

/-- Positive Gram ESD convergence pushes forward to the singular values by square root [J:32–36]. -/
theorem weakAS_sqrt {μ : ℕ → Ω → Measure ℝ} {ν : Measure ℝ}
    (h : WeakAS P μ ν) (hp : ∀ n ω, ∀ᵐ x ∂(μ n ω), 0 ≤ x) (hν : ∀ᵐ x ∂ν, 0 ≤ x) :
    WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  intro f hf hc
  let F (x : ℝ) := f (Real.sqrt ‖x‖)
  have hF : Continuous F := hf.comp (Real.continuous_sqrt.comp continuous_norm)
  have hcF : HasCompactSupport F := by
    rw [hasCompactSupport_iff_eventuallyEq, coclosedCompact_eq_cocompact] at hc ⊢
    have hproper : Tendsto (fun x : ℝ => Real.sqrt ‖x‖) (cocompact ℝ) (cocompact ℝ) :=
      (Real.tendsto_sqrt_atTop.comp tendsto_norm_cocompact_atTop).mono_right atTop_le_cocompact
    exact hc.comp_tendsto hproper
  have heq (ξ : Measure ℝ) (hξ : ∀ᵐ x ∂ξ, 0 ≤ x) :
      (∫ x, F x ∂ξ) = ∫ y, f y ∂ξ.map Real.sqrt := by
    rw [integral_map Real.continuous_sqrt.measurable.aemeasurable hf.aestronglyMeasurable]
    exact integral_congr_ae (hξ.mono fun x hx => by simp only [F, Real.norm_eq_abs, abs_of_nonneg hx])
  change ∀ᵐ ω ∂P, Tendsto (fun n => ∫ y, f y ∂(μ n ω).map Real.sqrt) atTop
    (𝓝 (∫ y, f y ∂ν.map Real.sqrt))
  rw [← heq ν hν]
  filter_upwards [h F hF hcF] with ω hω
  exact hω.congr (fun n => heq (μ n ω) (hp n ω))

/-- The body Gram ESD and singular-value ESD converge to the squared-gate free product and its square root [J:73–83, thm:JacSVMLP corrected]. -/
theorem mlp_body_gate_spectra {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) :
    let μ := fun n ω => esd (bodyGram_hermitian φ g x s (X.raw n ω))
    ∃! ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
      ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
      WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  let hA := fun n ω => bodyGram_hermitian φ g x s (X.raw n ω)
  have hm := bodyGram_trace_moments X hd hg x
  obtain ⟨ν, hν, hu⟩ := existsUnique_gram_law hA (bodyGram_spectral_bound X (φ := φ) hg.gate_bound x) hm
  have hw := weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n)
    (fun n ω => bodyGram φ g x s (X.raw n ω)) hA hν.1
    (fun k => by
      rw [hν.2.2 k]
      exact hm k)
  refine ⟨ν, ⟨hν, hw, weakAS_sqrt hw ?_ hν.2.1⟩, fun y hy => hu y hy.1⟩
  intro n ω
  exact ae_esd_of_eigenvalues (hA n ω)
    (Matrix.eigenvalues_conjTranspose_mul_self_nonneg (bodyGateProduct φ g x s (X.raw n ω)))

/-- The classical derivative has the Gram and singular-value limits of [J:73–83] with squared gates. -/
theorem mlp_body_derivative_esd {s : ℕ} (X : MLPDraw P d s) (hd : 0 < d) {φ g : ℝ → ℝ}
    (hg : GateData φ g) (x : Fin d → ℝ) (hder : ∀ᵐ z ∂volume, HasDerivAt φ (g z) z)
    (hzero : ∀ j : Fin s, 0 < Limits.kernel 1 φ ((∑ i, x i ^ 2) / d) j ∨ HasDerivAt φ (g 0) 0) :
    let μ := fun n ω => esd (Matrix.isHermitian_conjTranspose_mul_self
      (derivativeMatrix φ x s (X.raw n ω)))
    ∃ ν : Measure ℝ, (CompactLaw ν ∧ (∀ᵐ y ∂ν, 0 ≤ y) ∧
      ∀ k, moment ν k = productMoments (fun j : Fin s => gateMoment φ g x j) k) ∧
      WeakAS P μ ν ∧ WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  obtain ⟨ν, ⟨hν, hw, hs⟩, _⟩ := mlp_body_gate_spectra X hd hg x
  have he : ∀ᵐ ω ∂P, ∀ᶠ n in atTop, esd (bodyGram_hermitian φ g x s (X.raw n ω)) =
      esd (Matrix.isHermitian_conjTranspose_mul_self (derivativeMatrix φ x s (X.raw n ω))) := by
    filter_upwards [bodyGateProduct_eq_derivative_as X hd hg x hder hzero] with ω hω
    exact hω.mono fun n hn => congrArg
      (fun J : Square (n + 1) => esd (Matrix.isHermitian_conjTranspose_mul_self J)) hn.2.symm
  refine ⟨ν, hν, hw.congr he, hs.congr ?_⟩
  filter_upwards [he] with ω hω
  exact hω.mono fun n hn => congrArg (fun ξ : Measure ℝ => ξ.map Real.sqrt) hn

/- [J:79] \Spec{J^{\trsp}J}\asto\mu_{\phi'(Z^{h^{1}})}\boxtimes\cdots\boxtimes\mu_{\phi'(Z^{h^{L-1}})}\boxtimes\mump^{\boxtimes(L-1)}
   [J:81] “$\mu_{\phi'(Z^{h^{l}})}$ is the distribution of the random variable $\phi'(Z^{h^{l}})$”.
   L = 2, φ(z) = 2z, g = 2 everywhere: a smooth activation with bounded derivative,
   independent weights [J:39]. J is twice the second-layer matrix. The printed law is MP(1) scaled by 2. -/
theorem linear_gate_square_counterexample (X : MLPDraw P 1 1) :
    let φ := fun z : ℝ => 2 * z
    let g := fun _ : ℝ => (2 : ℝ)
    let x := fun _ : Fin 1 => (1 : ℝ)
    let μ := fun n ω => esd (bodyGram_hermitian φ g x 1 (X.raw n ω))
    ASLimit P (fun n ω => normalizedTrace (bodyGram φ g x 1 (X.raw n ω))) 4 ∧
      WeakAS P μ ((marchenkoPastur 1).map (fun z => 4 * z)) ∧
      ¬ WeakAS P μ ((marchenkoPastur 1).map (fun z => 2 * z)) := by
  sorry

/- [J:85] “When $\phi$ is identity, \cref{thm:JacSVMLP} just recovers the Marchenko-Pastur Law.”
   L = 3, φ = id, g = 1, independent [J:39] weights. Matching moment two forces ρ = 2,
   where the third MP moment is 11 and the executed limit is 12. -/
theorem identity_two_weights_counterexample (X : MLPDraw P 1 2) :
    let g := fun _ : ℝ => (1 : ℝ)
    let x := fun _ : Fin 1 => (1 : ℝ)
    let T := fun k : ℕ => fun n ω => normalizedTrace (bodyGram id g x 2 (X.raw n ω) ^ k)
    ASLimit P (T 2) 3 ∧ ASLimit P (T 3) 12 ∧
      ∀ ρ : ℝ, 0 < ρ → ¬ WeakAS P
        (fun n ω => esd (bodyGram_hermitian id g x 2 (X.raw n ω))) (marchenkoPastur ρ) := by
  sorry

/- [J:77] “Then its Jacobian $J=\partial h^L/\partial {h^1} \in \R^{n\times n}$ on a fixed input $\xi \in \R^d$ has the $n\to\infty$ limit”.
   ReLU is the explicit example in [J:75]. With ξ=0 and L=2 the first preactivation is exactly zero. -/
theorem relu_zero_input_body_nondifferentiable (X : MLPDraw P 1 1) (n : ℕ) :
    ∀ᵐ ω ∂P, ¬ DifferentiableAt ℝ (bodyMap (fun z => max z 0) 1 (X.raw n ω))
      (firstPre (fun z => max z 0) (fun _ : Fin 1 => 0) 1 (X.raw n ω)) := by
  sorry

end TensorEngine.TPCor.RMT
