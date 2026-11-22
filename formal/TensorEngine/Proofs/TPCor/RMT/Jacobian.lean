import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.TangentCone.Real
import Mathlib.Analysis.Matrix.PosDef
import TensorEngine.OpsReal
import TensorEngine.Proofs.Limits.Defs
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

/-- Uniformly bounded gates and the Gaussian operator tail bound the eventual Gram spectra [X:73–77]. -/
theorem bodyGram_spectral_bound {s : ℕ} (X : MLPDraw P d s) {φ g : ℝ → ℝ}
    (hg : ∃ R : ℝ, ∀ z, |g z| ≤ R)
    (x : Fin d → ℝ) : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i,
      (bodyGram_hermitian φ g x s (X.raw n ω)).eigenvalues i ∈ Set.Icc 0 R := by
  sorry

include probP in
/-- Compact Gram spectra and convergent moments give a unique compactly supported positive law [R:21–37]. -/
theorem existsUnique_gram_law {A : (n : ℕ) → Ω → Square (n + 1)}
    (hA : ∀ n ω, (A n ω).IsHermitian) {a : ℕ → ℝ}
    (hb : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i, (hA n ω).eigenvalues i ∈ Set.Icc 0 R)
    (hm : ∀ k, ASLimit P (fun n ω => normalizedTrace (A n ω ^ k)) (a k)) :
    ∃! ν : Measure ℝ, CompactLaw ν ∧ (∀ᵐ x ∂ν, 0 ≤ x) ∧ ∀ k, moment ν k = a k := by
  sorry

/-- Positive Gram ESD convergence pushes forward to the singular values by square root [J:32–36]. -/
theorem weakAS_sqrt {μ : ℕ → Ω → Measure ℝ} {ν : Measure ℝ}
    (h : WeakAS P μ ν) (hp : ∀ n ω, ∀ᵐ x ∂(μ n ω), 0 ≤ x) (hν : ∀ᵐ x ∂ν, 0 ≤ x) :
    WeakAS P (fun n ω => (μ n ω).map Real.sqrt) (ν.map Real.sqrt) := by
  sorry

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

/-- A compactly supported cutoff lets weak ESD convergence test a power on bounded spectra. -/
private theorem weakAS_moment_eq {A : (n : ℕ) → Ω → Square (n + 1)}
    (hA : ∀ n ω, (A n ω).IsHermitian) {ν : Measure ℝ} (hν : CompactLaw ν)
    (hb : ∃ R : ℝ, ∀ᵐ ω ∂P, ∀ᶠ n in atTop, ∀ i, (hA n ω).eigenvalues i ∈ Set.Icc 0 R)
    {k : ℕ} {a : ℝ} (ht : ASLimit P (fun n ω => normalizedTrace (A n ω ^ k)) a)
    (hw : WeakAS P (fun n ω => esd (hA n ω)) ν) : a = moment ν k := by
  obtain ⟨R, hR⟩ := hb
  obtain ⟨T, hT⟩ := hν.2
  let S := max R T
  let χ : ℝ → ℝ := fun y => min 1 (max 0 (S + 1 - |y|))
  have hχ : Continuous χ := continuous_const.min
    (continuous_const.max (continuous_const.sub continuous_abs))
  have hχc : HasCompactSupport χ := by
    apply HasCompactSupport.intro (isCompact_Icc : IsCompact (Set.Icc (-(S + 1)) (S + 1)))
    intro y hy
    have hy' : S + 1 < |y| := lt_of_not_ge fun h => hy (abs_le.mp h)
    simp [χ, max_eq_left (by linarith : S + 1 - |y| ≤ 0)]
  let f : ℝ → ℝ := χ * (fun y => y ^ k)
  have hf (y : ℝ) (hy : |y| ≤ S) : f y = y ^ k := by
    change min 1 (max 0 (S + 1 - |y|)) * y ^ k = y ^ k
    have hle : 1 ≤ S + 1 - |y| := by linarith
    rw [min_eq_left (hle.trans (le_max_right _ _)), one_mul]
  have hνf : (∫ y, f y ∂ν) = moment ν k :=
    integral_congr_ae (hT.mono fun y hy => hf y (hy.trans (le_max_right R T)))
  have hboth : ∀ᵐ ω ∂P,
      Tendsto (fun n => normalizedTrace (A n ω ^ k)) atTop (𝓝 a) ∧
      Tendsto (fun n => ∫ y, f y ∂(esd (hA n ω))) atTop (𝓝 (moment ν k)) ∧
      (∀ᶠ n in atTop, ∀ i, (hA n ω).eigenvalues i ∈ Set.Icc 0 R) := by
    rw [← hνf]
    exact Filter.Eventually.and ht
      (Filter.Eventually.and (hw f (hχ.mul (continuous_id.pow k)) hχc.mul_right) hR)
  obtain ⟨ω, htrace, hweak, hbound⟩ := hboth.exists
  have he : (fun n => ∫ y, f y ∂(esd (hA n ω))) =ᶠ[atTop]
      (fun n => normalizedTrace (A n ω ^ k)) := by
    filter_upwards [hbound] with n hn
    calc
      (∫ y, f y ∂(esd (hA n ω))) = moment (esd (hA n ω)) k :=
        integral_congr_ae (ae_esd_of_eigenvalues (hA n ω) fun i => by
          apply hf
          rw [abs_of_nonneg (hn i).1]
          exact (hn i).2.trans (le_max_left R T))
      _ = normalizedTrace (A n ω ^ k) := moment_esd (hA n ω) k
  exact tendsto_nhds_unique htrace (hweak.congr' he)

/-- Linear activations support constant gates in the gate-product model. -/
private theorem linear_gateData (a c : ℝ) : GateData (fun z => a * z) (fun _ => c) := by
  refine ⟨measurable_const.mul measurable_id, ⟨|a|, 1, ?_⟩, measurable_const, ⟨|c|, ?_⟩⟩
  · intro z
    rw [abs_mul, pow_one]
    exact mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg a)
  · intro z
    exact le_rfl

/-- For a constant gate the preactivation variance does not enter the marginal moments. -/
private theorem gateMoment_const (φ : ℝ → ℝ) (x : Fin d → ℝ) (j k : ℕ) (c : ℝ) :
    gateMoment φ (fun _ => c) x j k = c ^ (2 * k) := by
  simp [gateMoment, Limits.gaussAvg]

/-- A dilation of a compact law is compact and scales each moment by the corresponding power. -/
private theorem compactLaw_dilate {ν : Measure ℝ} (hν : CompactLaw ν) (c : ℝ) :
    CompactLaw (ν.map (fun z => c * z)) ∧
      ∀ k, moment (ν.map (fun z => c * z)) k = c ^ k * moment ν k := by
  letI : IsProbabilityMeasure ν := hν.1
  have hc : Measurable (fun z : ℝ => c * z) := measurable_const.mul measurable_id
  obtain ⟨R, hR⟩ := hν.2
  refine ⟨⟨?_, |c| * R, ?_⟩, ?_⟩
  · infer_instance
  · apply (ae_map_iff hc.aemeasurable
      (measurableSet_le continuous_abs.measurable measurable_const)).2
    filter_upwards [hR] with z hz
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hz (abs_nonneg c)
  · intro k
    change (∫ z, z ^ k ∂(ν.map (fun z => c * z))) = c ^ k * (∫ z, z ^ k ∂ν)
    rw [integral_map hc.aemeasurable (continuous_id.pow k).aestronglyMeasurable]
    simp only [mul_pow, integral_const_mul]

/-- The gate exponents of every term in the free Wishart sum add up to its degree. -/
private theorem freeWishart_dilate_unit (c : ℝ) (k : ℕ) :
    freeWishart (fun r => c ^ r) (fun _ => 1) k =
      c ^ k * freeWishart (fun _ => 1) (fun _ => 1) k := by
  have hprod (m : Multiset ℕ) : (m.map (fun r => c ^ r)).prod = c ^ m.sum := by
    induction m using Multiset.induction_on with
    | empty => simp
    | cons r m ih => rw [Multiset.map_cons, Multiset.prod_cons, ih, Multiset.sum_cons, pow_add]
  by_cases hk : k = 0
  · subst k
    simp [freeWishart]
  · simp only [freeWishart, if_neg hk]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun π _ => ?_
    split_ifs
    · rw [hprod, (π⁻¹ * finRotate k).partition.parts_sum]
      simp [Multiset.prod_map_one]
    · rw [mul_zero]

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
  intro φ g x μ
  let A := fun n ω => bodyGram φ g x 1 (X.raw n ω)
  let hA := fun n ω => bodyGram_hermitian φ g x 1 (X.raw n ω)
  have hg : GateData φ g := linear_gateData 2 2
  have hm (k : ℕ) : ASLimit P (fun n ω => normalizedTrace (A n ω ^ k))
      (4 ^ k * moment (marchenkoPastur 1) k) := by
    have hgate : (fun j : Fin 1 => gateMoment φ g x j) = fun _ r => (4 : ℝ) ^ r := by
      funext j r
      change gateMoment φ (fun _ => (2 : ℝ)) x j r = (4 : ℝ) ^ r
      rw [gateMoment_const, pow_mul]
      norm_num
    have hp : productMoments (fun j : Fin 1 => gateMoment φ g x j) k =
        4 ^ k * moment (marchenkoPastur 1) k := by
      rw [hgate]
      change freeWishart (fun r => (4 : ℝ) ^ r) (fun _ => 1) k = _
      rw [freeWishart_dilate_unit, freeWishart_unit_mp]
    rw [← hp]
    exact bodyGram_trace_moments X (by omega) hg x k
  obtain ⟨hc, hmp⟩ := marchenkoPastur_density_moments (by norm_num : (0 : ℝ) < 1)
  obtain ⟨hc₄, hd₄⟩ := compactLaw_dilate hc 4
  obtain ⟨hc₂, hd₂⟩ := compactLaw_dilate hc 2
  have h₁ : moment (marchenkoPastur 1) 1 = 1 := by
    rw [hmp]
    norm_num [narayanaMoment, Fin.sum_univ_succ, Nat.choose]
  have ht : ASLimit P (fun n ω => normalizedTrace (A n ω ^ 1)) 4 := by
    simpa only [pow_one, h₁, mul_one] using hm 1
  refine ⟨?_, ?_, ?_⟩
  · simpa only [pow_one] using ht
  · apply weakAS_of_trace_moments (fun n => Nat.zero_lt_succ n) A hA hc₄
    intro k
    rw [hd₄]
    exact hm k
  · intro hw
    have he := weakAS_moment_eq hA hc₂ (bodyGram_spectral_bound X (φ := φ) hg.gate_bound x) ht hw
    rw [hd₂, h₁, pow_one, mul_one] at he
    norm_num at he

/-- With identity external letters, a planar trace at width one counts the admissible pairings. -/
private def unitPairings {M D : ℕ} : ℕ → List (Letter M D) → ℕ
  | 0, [] => 1
  | 0, _ :: _ => 0
  | _ + 1, [] => 1
  | t + 1, .external _ :: v => unitPairings t v
  | t + 1, .weight w tr :: v =>
    ∑ j : Fin v.length,
      if (match v.get j with
          | .weight w' tr' => decide (w = w' ∧ tr ≠ tr')
          | .external _ => false) then
        unitPairings t (v.take j.val) * unitPairings t (v.drop (j.val + 1))
      else 0

/-- Expose the Boolean matching test to evaluate the count in the natural numbers. -/
private theorem planar_weight_step {M D n : ℕ} (B : Fin D → Square n)
    (t : ℕ) (A : Square n) (w : Fin M) (tr : Bool) (v : List (Letter M D)) :
    planar B (t + 1) A (.weight w tr :: v) =
      ∑ j : Fin v.length,
        if (match v.get j with
            | .weight w' tr' => decide (w = w' ∧ tr ≠ tr')
            | .external _ => false) then
          planar B t 1 (v.take j.val) * planar B t A (v.drop (j.val + 1))
        else 0 := rfl

/-- The pairing count evaluates the same recurrence as the width-one planar trace. -/
private theorem planar_unitPairings {M D : ℕ} (t : ℕ) (v : List (Letter M D)) :
    planar (fun _ => (1 : Square 1)) t 1 v = (unitPairings t v : ℝ) := by
  induction t generalizing v with
  | zero =>
    cases v <;> simp [unitPairings, planar, normalizedTrace, Matrix.trace_one]
  | succ t ih =>
    cases v with
    | nil => simp [unitPairings, planar, normalizedTrace, Matrix.trace_one]
    | cons l v =>
      cases l with
      | external j => simpa only [planar, mul_one, unitPairings] using ih v
      | weight w tr =>
        rw [planar_weight_step, unitPairings, Nat.cast_sum]
        apply Finset.sum_congr rfl
        intro j _
        split_ifs <;> simp [ih]

/-- The two identity-gated transitions have second and third moments 3 and 12. -/
private theorem identity_two_gate_moments :
    productMoments (fun (_ : Fin 2) (_ : ℕ) => 1) 2 = 3 ∧
      productMoments (fun (_ : Fin 2) (_ : ℕ) => 1) 3 = 12 := by
  have h (k : ℕ) : productMoments (fun (_ : Fin 2) (_ : ℕ) => 1) k =
      (unitPairings (gramWord 2 k).length (gramWord 2 k) : ℝ) := by
    have hg := planar_gram_moments 2 1 k (by omega) (fun _ _ => (1 : ℝ))
    have hB : (fun _ : Fin 2 => Matrix.diagonal (fun _ : Fin 1 => (1 : ℝ))) =
        (fun _ => (1 : Square 1)) := by
      funext j
      ext i l
      by_cases hil : i = l <;> simp [Matrix.diagonal_apply, Matrix.one_apply, hil]
    have hm : (fun (_ : Fin 2) (r : ℕ) => (∑ _ : Fin 1, (1 : ℝ) ^ (2 * r)) / ((1 : ℕ) : ℝ)) =
        fun _ _ => 1 := by
      funext j r
      simp
    rw [hB, hm] at hg
    rw [← hg, planarTrace, planar_unitPairings]
  have h₂ : unitPairings (gramWord 2 2).length (gramWord 2 2) = 3 := by decide
  have h₃ : unitPairings (gramWord 2 3).length (gramWord 2 3) = 12 := by decide
  constructor
  · rw [h, h₂] <;> norm_num
  · rw [h, h₃] <;> norm_num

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
  intro g x T
  have hg : GateData id g := by
    simpa [g, id] using linear_gateData 1 1
  have hgate : (fun j : Fin 2 => gateMoment id g x j) = fun _ _ => 1 := by
    funext j k
    simpa only [one_pow] using (gateMoment_const id x j k 1)
  have hm (k : ℕ) : ASLimit P (T k) (productMoments (fun (_ : Fin 2) (_ : ℕ) => 1) k) := by
    simpa only [T, hgate] using bodyGram_trace_moments X (by omega) hg x k
  have h₂ : ASLimit P (T 2) 3 := identity_two_gate_moments.1 ▸ hm 2
  have h₃ : ASLimit P (T 3) 12 := identity_two_gate_moments.2 ▸ hm 3
  refine ⟨h₂, h₃, ?_⟩
  intro ρ hρ hw
  let hA := fun n ω => bodyGram_hermitian id g x 2 (X.raw n ω)
  have hb := bodyGram_spectral_bound X (φ := id) hg.gate_bound x
  obtain ⟨hc, hmp⟩ := marchenkoPastur_density_moments hρ
  have hm₂ : narayanaMoment ρ 2 = 1 + ρ := by
    norm_num [narayanaMoment, Fin.sum_univ_succ, Nat.choose]
  have hm₃ : narayanaMoment ρ 3 = 1 + 3 * ρ + ρ ^ 2 := by
    norm_num [narayanaMoment, Fin.sum_univ_succ, Nat.choose] <;> ring
  have he₂ := weakAS_moment_eq hA hc hb h₂ hw
  have he₃ := weakAS_moment_eq hA hc hb h₃ hw
  rw [hmp, hm₂] at he₂
  rw [hmp, hm₃] at he₃
  have hρ₂ : ρ = 2 := by linarith
  rw [hρ₂] at he₃
  norm_num at he₃

/-- A nonzero multiple of ReLU has different derivatives on the two closed half-lines. -/
private theorem not_differentiableAt_mul_relu {c : ℝ} (hc : c ≠ 0) :
    ¬ DifferentiableAt ℝ (fun t : ℝ => c * max t 0) 0 := by
  let f := fun t : ℝ => c * max t 0
  intro hd
  have hlin : HasDerivAt (fun t : ℝ => c * t) c 0 := by
    simpa only [mul_one] using (hasDerivAt_id' (x := (0 : ℝ))).const_mul c
  have hright : HasDerivWithinAt f c (Set.Ici 0) 0 :=
    hlin.hasDerivWithinAt.congr_of_mem
      (fun t ht => by simp only [f, max_eq_left (show 0 ≤ t from ht)]) (le_refl 0)
  have hconst : HasDerivWithinAt (fun _ : ℝ => (0 : ℝ)) 0 (Set.Iic 0) 0 :=
    hasDerivWithinAt_const (x := 0) (s := Set.Iic 0) (c := 0)
  have hleft : HasDerivWithinAt f 0 (Set.Iic 0) 0 :=
    hconst.congr_of_mem
      (fun t ht => by simp only [f, max_eq_right (show t ≤ 0 from ht), mul_zero]) (le_refl 0)
  have hdr : HasDerivWithinAt f (deriv f 0) (Set.Ici 0) 0 := hd.hasDerivAt.hasDerivWithinAt
  have hdl : HasDerivWithinAt f (deriv f 0) (Set.Iic 0) 0 := hd.hasDerivAt.hasDerivWithinAt
  apply hc
  calc
    c = derivWithin f (Set.Ici 0) 0 := (hright.derivWithin (uniqueDiffWithinAt_Ici 0)).symm
    _ = deriv f 0 := hdr.derivWithin (uniqueDiffWithinAt_Ici 0)
    _ = derivWithin f (Set.Iic 0) 0 := (hdl.derivWithin (uniqueDiffWithinAt_Iic 0)).symm
    _ = 0 := hleft.derivWithin (uniqueDiffWithinAt_Iic 0)

/- [J:77] “Then its Jacobian $J=\partial h^L/\partial {h^1} \in \R^{n\times n}$ on a fixed input $\xi \in \R^d$ has the $n\to\infty$ limit”.
   ReLU is the explicit example in [J:75]. With ξ=0 and L=2 the first preactivation is exactly zero. -/
theorem relu_zero_input_body_nondifferentiable (X : MLPDraw P 1 1) (n : ℕ) :
    ∀ᵐ ω ∂P, ¬ DifferentiableAt ℝ (bodyMap (fun z => max z 0) 1 (X.raw n ω))
      (firstPre (fun z => max z 0) (fun _ : Fin 1 => 0) 1 (X.raw n ω)) := by
  let i : Fin (n + 1) := 0
  let a : Programs.Idx 1 (n + 1) := (0, i, i)
  have hp : MeasurePreserving (fun ω => bodyRaw 1 (n + 1) 1 (X.raw n ω) 0 i i)
      P (gaussianReal 0 1) :=
    (measurePreserving_eval (fun _ : Programs.Idx 1 (n + 1) => gaussianReal 0 1) a).comp
      (body_weight_law X n)
  have hgauss : ∀ᵐ z ∂(gaussianReal 0 1), z ≠ 0 := by
    have hset : {z : ℝ | ¬ z ≠ 0} = {0} := by
      ext z
      simp
    rw [ae_iff, hset]
    exact gaussianReal_absolutelyContinuous 0 one_ne_zero Real.volume_singleton
  filter_upwards [hp.quasiMeasurePreserving.ae hgauss] with ω hω
  let p := X.raw n ω
  let φ := fun z : ℝ => max z 0
  have hw : p.2 i i ≠ 0 := by
    simpa only [p, show (0 : Fin 1) = Fin.last 0 from rfl, bodyRaw, Fin.snoc_last, Matrix.of_apply]
      using hω
  have hzero : firstPre φ (fun _ : Fin 1 => 0) 1 p = 0 := by
    ext j
    change Ops.linear (1 / Real.sqrt 1) p.1.2 (fun _ : Fin 1 => (0 : ℝ)) j = 0
    simp [Ops.linear, Ops.dot, OpsReal.sumFin_eq_sum]
  let c : ℝ := p.2 i i * (Real.sqrt (n + 1 : ℕ))⁻¹
  have hc : c ≠ 0 :=
    mul_ne_zero hw (inv_ne_zero (ne_of_gt (Real.sqrt_pos.2 (by positivity))))
  let e : ℝ →L[ℝ] (Fin (n + 1) → ℝ) :=
    (ContinuousLinearMap.id ℝ ℝ).smulRight (Pi.single i 1)
  have he (t : ℝ) (j : Fin (n + 1)) : e t j = if j = i then t else 0 := by
    by_cases hj : j = i
    · subst j
      simp [e]
    · simp [e, Pi.single_apply, hj, Ne.symm hj]
  have hline : (fun t : ℝ => bodyMap φ 1 p (e t) i) = fun t => c * max t 0 := by
    funext t
    change Ops.linear (Real.sqrt (n + 1 : ℕ))⁻¹ p.2 (fun j => max (e t j) 0) i =
      c * max t 0
    simp only [Ops.linear, Ops.dot, OpsReal.sumFin_eq_sum, he]
    have hsum : (∑ j, p.2 i j * max (if j = i then t else 0) 0) = p.2 i i * max t 0 := by
      calc
        _ = ∑ j : Fin (n + 1), if j = i then p.2 i i * max t 0 else 0 := by
          apply Finset.sum_congr rfl
          intro j _
          by_cases hj : j = i
          · subst j
            simp
          · simp [hj]
        _ = _ := by simp
    rw [hsum]
    dsimp only [c]
    ring
  intro hd
  have hd' : DifferentiableAt ℝ (bodyMap φ 1 p) (e 0) := by
    rw [e.map_zero, ← hzero]
    exact hd
  let L : (Fin (n + 1) → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj i
  have hslice : DifferentiableAt ℝ (fun t : ℝ => bodyMap φ 1 p (e t) i) 0 :=
    L.differentiableAt.comp 0 (hd'.comp 0 e.differentiableAt)
  rw [hline] at hslice
  exact not_differentiableAt_mul_relu hc hslice

end TensorEngine.TPCor.RMT
