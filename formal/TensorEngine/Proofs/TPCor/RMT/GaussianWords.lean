import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Probability.Distributions.Gaussian.Fernique
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Probability.Moments.SubGaussian
import TensorEngine.Proofs.Poincare.Mollify
import TensorEngine.Proofs.Poincare.StdGaussian
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Stability.Defs
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Programs.Univ.Cavity.Defs
import TensorEngine.Proofs.ProgramsAS.DistMoment
import TensorEngine.Proofs.ReadoutL2.SharedMatrix
import TensorEngine.Proofs.TPCor.RMT.Moments

open MeasureTheory Filter
open scoped Topology

noncomputable section

namespace TensorEngine.TPCor.RMT

/-- A real Gaussian generator in either orientation, or a member of one external algebra. -/
inductive Letter (M D : ℕ) where
  | weight (w : Fin M) (transpose : Bool)
  | external (d : Fin D)
  deriving DecidableEq

def Letter.eval {M D n : ℕ} (W : Fin M → Square n) (B : Fin D → Square n) :
    Letter M D → Square n
  | .weight w tr => if tr then (W w).conjTranspose else W w
  | .external d => B d

def wordTrace {M D n : ℕ} (v : List (Letter M D)) (W : Fin M → Square n)
    (B : Fin D → Square n) : ℝ := normalizedTrace ((v.map (Letter.eval W B)).prod)

private def opposite {M D : ℕ} (w : Fin M) (tr : Bool) : Letter M D → Bool
  | .weight w' tr' => decide (w = w' ∧ tr ≠ tr')
  | .external _ => false

/-- A matched circular pair splits a trace in two. External letters retain their order on each face. -/
def planar {M D n : ℕ} (B : Fin D → Square n) :
    ℕ → Square n → List (Letter M D) → ℝ
  | 0, A, [] => normalizedTrace A
  | 0, _, _ :: _ => 0
  | t + 1, A, [] => normalizedTrace A
  | t + 1, A, .external d :: v => planar B t (A * B d) v
  | t + 1, A, .weight w tr :: v =>
    ∑ j : Fin v.length, if opposite w tr (v.get j) then
      planar B t 1 (v.take j.val) * planar B t A (v.drop (j.val + 1)) else 0

def planarTrace {M D n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) : ℝ :=
  planar B v.length 1 v

variable {M D : ℕ}

def wordMean {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) : ℝ :=
  ∫ G, wordTrace v (gaussianFamily G) B ∂(Programs.matsLaw M n)

/-- The two-boundary error in a Gaussian trace contraction is uniformly O(n⁻²). -/
theorem word_covariance_bound (u v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      |∫ G, (wordTrace u (gaussianFamily G) B - wordMean u B) *
        (wordTrace v (gaussianFamily G) B - wordMean v B) ∂(Programs.matsLaw M (n + 1))| ≤
        C / (n + 1 : ℝ) ^ 2 := by
  sorry

/-- One Gaussian integration by parts splits the head from an oppositely oriented occurrence. -/
theorem word_mean_cut (u : List (Fin D)) (w : Fin M) (t : Bool) (v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      let prefixLetters := u.map (Letter.external (M := M))
      |wordMean (prefixLetters ++ (.weight w t :: v)) B -
        ∑ j : Fin v.length, if opposite w t (v.get j) then
          wordMean (v.take j.val) B * wordMean (prefixLetters ++ v.drop (j.val + 1)) B
        else 0| ≤ C / (n + 1 : ℝ) := by
  sorry

/-- Gaussian integration by parts leaves the opposite-orientation planar cuts at leading order. -/
theorem word_mean_planar (v : List (Letter M D)) (R : ℝ) :
    ∃ C : ℝ, ∀ (n : ℕ) (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      |wordMean v B - planarTrace v B| ≤ C / (n + 1 : ℝ) := by
  sorry

open ProbabilityTheory

/-- Jensen for the exponential also allows an infinite exponential moment. -/
private lemma exp_integral_le_lintegral {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    [IsProbabilityMeasure μ] {f : Ω → ℝ} (hf : Integrable f μ) :
    ENNReal.ofReal (Real.exp (∫ x, f x ∂μ)) ≤ ∫⁻ x, ENNReal.ofReal (Real.exp (f x)) ∂μ := by
  by_cases hi : Integrable (fun x => Real.exp (f x)) μ
  · rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun x => (Real.exp_pos _).le)]
    exact ENNReal.ofReal_le_ofReal (convexOn_exp.map_integral_le Real.continuous_exp.continuousOn
      isClosed_univ (ae_of_all _ fun _ => Set.mem_univ _) hf hi)
  · have hm := Real.continuous_exp.comp_aestronglyMeasurable hf.aestronglyMeasurable
    have ht : (∫⁻ x, ENNReal.ofReal (Real.exp (f x)) ∂μ) = ⊤ := by
      by_contra h
      exact hi ((lintegral_ofReal_ne_top_iff_integrable hm (ae_of_all μ fun x => (Real.exp_pos _).le)).mp h)
    rw [ht]
    exact le_top

/-- Rotation makes the directional derivative conditionally a one-dimensional Gaussian. -/
private lemma smooth_gaussian_pair {q : ℕ} {F : EuclideanSpace ℝ (Fin q) → ℝ} {K : NNReal}
    (hF : LipschitzWith K F) (hs : ContDiff ℝ 1 F) (s : ℝ) :
    let γ := stdGaussian (EuclideanSpace ℝ (Fin q))
    (∫⁻ z, ENNReal.ofReal (Real.exp (s * (F z.2 - F z.1))) ∂γ.prod γ) ≤
      ENNReal.ofReal (Real.exp ((s * (Real.pi / 2)) ^ 2 * (K : ℝ) ^ 2 / 2)) := by
  let E := EuclideanSpace ℝ (Fin q)
  let γ := stdGaussian E
  let a := Real.pi / 2
  let Z (u : ℝ) (z : E × E) := Real.cos (a * u) • z.1 + Real.sin (a * u) • z.2
  let V (u : ℝ) (z : E × E) := -Real.sin (a * u) • z.1 + Real.cos (a * u) • z.2
  let L := fderiv ℝ F
  let J (u : ℝ) (z : E × E) := (s * a) * L (Z u z) (V u z)
  have hL : Continuous (fun z : E × E => L z.1 z.2) := hs.continuous_fderiv_apply one_ne_zero
  have hJ : Continuous (fun p : ℝ × (E × E) => J p.1 p.2) := by
    have hp : Continuous (fun p : ℝ × (E × E) => (Z p.1 p.2, V p.1 p.2)) := by
      dsimp [Z, V]
      fun_prop
    exact continuous_const.mul (hL.comp hp)
  let ν : Measure ℝ := volume.restrict (Set.Ioc 0 1)
  letI : IsProbabilityMeasure ν := ⟨by simp [ν, Real.volume_Ioc]⟩
  have hpath (z : E × E) : s * (F z.2 - F z.1) = ∫ u, J u z ∂ν := by
    have hu (u : ℝ) : HasDerivAt (fun t => Z t z) (a • V u z) u := by
      have hd : HasDerivAt (fun t : ℝ => a * t) a u := by
        simpa using (hasDerivAt_id u).const_mul a
      convert (hd.cos.smul_const z.1).add (hd.sin.smul_const z.2) using 1 <;>
        simp [Z, V, smul_add, smul_smul, mul_comm]
    have hd (u : ℝ) : HasDerivAt (fun t => s * F (Z t z)) (J u z) u := by
      have h := hs.differentiable_one.differentiableAt.hasFDerivAt.comp_hasDerivAt u (hu u)
      simpa [J, L, Function.comp_def, smul_eq_mul, mul_assoc] using h.const_mul s
    have hc : Continuous (fun u => J u z) := hJ.comp (continuous_id.prodMk continuous_const)
    have hft := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := 1)
      (fun u _ => hd u) (hc.intervalIntegrable 0 1)
    rw [intervalIntegral.integral_of_le zero_le_one] at hft
    simpa [ν, Z, a, mul_sub] using hft.symm
  let H (z : E × E) := ENNReal.ofReal (Real.exp ((s * a) * L z.1 z.2))
  have hH : Measurable H :=
    ENNReal.measurable_ofReal.comp (Real.continuous_exp.comp (continuous_const.mul hL)).measurable
  have hfixed (u : ℝ) : (∫⁻ z, ENNReal.ofReal (Real.exp (J u z)) ∂γ.prod γ) =
      ∫⁻ z, H z ∂γ.prod γ := by
    have hrot : (γ.prod γ).map (fun z => (Z u z, V u z)) = γ.prod γ :=
      IsGaussian.map_rotation_eq_self (μ := γ) (by simp [γ, id_def]) (a * u)
    calc
      _ = ∫⁻ z, H z ∂(γ.prod γ).map (fun z => (Z u z, V u z)) :=
        (lintegral_map hH (by
          dsimp [Z, V]
          fun_prop)).symm
      _ = _ := by rw [hrot]
  have hslice (x : E) :
      (∫⁻ y, H (x, y) ∂γ) ≤ ENNReal.ofReal (Real.exp ((s * a) ^ 2 * (K : ℝ) ^ 2 / 2)) := by
    let v := (‖L x‖ ^ 2).toNNReal
    have hlaw : HasLaw (L x) (gaussianReal 0 v) γ := ⟨(L x).continuous.aemeasurable, by
      simp [γ, v, IsGaussian.map_eq_gaussianReal, variance_dual_stdGaussian]⟩
    have hi : Integrable (fun y => Real.exp ((s * a) * L x y)) γ :=
      hlaw.integrable_comp (integrable_exp_mul_gaussianReal (s * a))
    rw [show (fun y => H (x, y)) = (fun y => ENNReal.ofReal (Real.exp ((s * a) * L x y))) from rfl,
      ← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun _ => (Real.exp_pos _).le)]
    apply ENNReal.ofReal_le_ofReal
    change mgf (L x) γ (s * a) ≤ _
    rw [mgf_gaussianReal hlaw]
    apply Real.exp_le_exp.mpr
    rw [zero_mul, zero_add, show (v : ℝ) = ‖L x‖ ^ 2 from Real.toNNReal_of_nonneg (sq_nonneg _)]
    have hn : ‖L x‖ ≤ K := norm_fderiv_le_of_lipschitz ℝ hF
    nlinarith [mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg (L x)) hn 2)
      (sq_nonneg (s * a))]
  calc
    _ ≤ ∫⁻ z, ∫⁻ u, ENNReal.ofReal (Real.exp (J u z)) ∂ν ∂γ.prod γ := by
      refine lintegral_mono fun z => ?_
      rw [hpath]
      exact exp_integral_le_lintegral
        ((hJ.comp (continuous_id.prodMk continuous_const)).integrableOn_Icc.mono_set Set.Ioc_subset_Icc_self)
    _ = ∫⁻ u, ∫⁻ z, ENNReal.ofReal (Real.exp (J u z)) ∂γ.prod γ ∂ν := by
      apply lintegral_lintegral_swap
      exact (ENNReal.continuous_ofReal.comp (Real.continuous_exp.comp (hJ.comp continuous_swap))).aemeasurable
    _ = ∫⁻ z, H z ∂γ.prod γ := by simp only [hfixed, lintegral_const, measure_univ, mul_one]
    _ ≤ _ := by
      rw [lintegral_prod _ hH.aemeasurable]
      simpa using lintegral_mono (μ := γ) hslice

/-- The Gaussian rotation bound has a dimension-independent exponent for Euclidean Lipschitz tests. -/
theorem gaussian_lipschitz_tail {q : ℕ} (F : EuclideanSpace ℝ (Fin q) → ℝ) (K : NNReal)
    (hK : 0 < K) (hF : LipschitzWith K F) (t : ℝ) (ht : 0 < t) :
    let γ := ProbabilityTheory.stdGaussian (EuclideanSpace ℝ (Fin q))
    γ {x | t ≤ |F x - ∫ y, F y ∂γ|} ≤
      ENNReal.ofReal (2 * Real.exp (-(2 * t ^ 2) / (Real.pi ^ 2 * (K : ℝ) ^ 2))) := by
  classical
  let E := EuclideanSpace ℝ (Fin q)
  let γ := stdGaussian E
  let X (x : E) := F x - ∫ y, F y ∂γ
  let a := Real.pi / 2
  let c : NNReal := ⟨(a * (K : ℝ)) ^ 2, sq_nonneg _⟩
  have hiF : Integrable F γ := by
    apply (integrable_norm_iff hF.continuous.aestronglyMeasurable).mp
    simpa [γ, Real.norm_eq_abs] using Poincare.integrable_abs_pow hF 0 1
  have hpair (s : ℝ) :
      (∫⁻ z, ENNReal.ofReal (Real.exp (s * (F z.2 - F z.1))) ∂γ.prod γ) ≤
        ENNReal.ofReal (Real.exp ((s * a) ^ 2 * (K : ℝ) ^ 2 / 2)) := by
    let e := PiLp.continuousLinearEquiv 2 ℝ (fun _ : Fin q => ℝ)
    have hcoord : Poincare.EuclLip (K : ℝ) (F ∘ e.symm) := by
      intro x y
      simpa [e, EuclideanSpace.dist_eq, Real.dist_eq, sq_abs] using hF.dist_le_mul (e.symm x) (e.symm y)
    let b := (s * a) ^ 2 * (K : ℝ) ^ 2 / 2
    have hlim : Tendsto (fun δ : ℝ => ENNReal.ofReal (Real.exp (2 * |s| * δ + b)))
        (𝓝[>] 0) (𝓝 (ENNReal.ofReal (Real.exp b))) := by
      have hc : Continuous (fun δ : ℝ => ENNReal.ofReal (Real.exp (2 * |s| * δ + b))) := by fun_prop
      simpa using (hc.continuousAt (x := 0)).tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    apply le_of_tendsto_of_tendsto tendsto_const_nhds hlim
    filter_upwards [self_mem_nhdsWithin] with δ hδ
    obtain ⟨g, hgs, hgl, hgδ⟩ := Poincare.exists_smooth_euclLip hcoord (show 0 < δ from hδ)
    let G := g ∘ e
    have hG : LipschitzWith K G := LipschitzWith.of_dist_le_mul fun x y => by
      simpa [G, e, EuclideanSpace.dist_eq, Real.dist_eq, sq_abs] using hgl (e x) (e y)
    have hsG : ContDiff ℝ 1 G := (hgs.of_le (by exact_mod_cast le_top) : ContDiff ℝ 1 g).comp e.contDiff
    have hclose (x : E) : |g (e x) - F x| ≤ δ := by simpa using hgδ (e x)
    calc
      _ ≤ ∫⁻ z : E × E, ENNReal.ofReal (Real.exp (2 * |s| * δ)) *
          ENNReal.ofReal (Real.exp (s * (G z.2 - G z.1))) ∂γ.prod γ := by
        refine lintegral_mono fun z => ?_
        rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
        apply ENNReal.ofReal_le_ofReal
        apply Real.exp_le_exp.mpr
        have hx : |s * (g (e z.1) - F z.1)| ≤ |s| * δ := by
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (hclose _) (abs_nonneg _)
        have hy : |s * (g (e z.2) - F z.2)| ≤ |s| * δ := by
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (hclose _) (abs_nonneg _)
        dsimp only [G, Function.comp_apply]
        nlinarith only [(abs_le.mp hx).2, (abs_le.mp hy).1]
      _ ≤ ENNReal.ofReal (Real.exp (2 * |s| * δ)) * ENNReal.ofReal (Real.exp b) := by
        rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
        exact mul_le_mul_left' (smooth_gaussian_pair hG hsG s) _
      _ = _ := by rw [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add]
  have hFc := hF.continuous
  have hbound (s : ℝ) : (∫⁻ x, ENNReal.ofReal (Real.exp (s * X x)) ∂γ) ≤
      ENNReal.ofReal (Real.exp ((c : ℝ) * s ^ 2 / 2)) := by
    calc
      _ ≤ ∫⁻ y, ∫⁻ x, ENNReal.ofReal (Real.exp (s * (F y - F x))) ∂γ ∂γ := by
        refine lintegral_mono fun y => ?_
        have he : (∫ x, s * (F y - F x) ∂γ) = s * X y := by
          rw [integral_const_mul, integral_sub (integrable_const _) hiF]
          simp [X]
        rw [← he]
        exact exp_integral_le_lintegral (((integrable_const (F y)).sub hiF).const_mul s)
      _ = ∫⁻ z, ENNReal.ofReal (Real.exp (s * (F z.2 - F z.1))) ∂γ.prod γ :=
        (lintegral_prod_symm _ (by fun_prop (disch := assumption))).symm
      _ ≤ _ := by
        have heq : (s * a) ^ 2 * (K : ℝ) ^ 2 / 2 = (c : ℝ) * s ^ 2 / 2 := by
          dsimp only [c]
          ring
        exact heq ▸ hpair s
  have hm (s : ℝ) : AEStronglyMeasurable (fun x => Real.exp (s * X x)) γ := by
    exact (Real.continuous_exp.comp (continuous_const.mul (hFc.sub continuous_const))).aestronglyMeasurable
  have hi (s : ℝ) : Integrable (fun x => Real.exp (s * X x)) γ :=
    (lintegral_ofReal_ne_top_iff_integrable (hm s) (ae_of_all _ fun _ => (Real.exp_pos _).le)).mp
      (ne_top_of_le_ne_top ENNReal.ofReal_ne_top (hbound s))
  have hsub : HasSubgaussianMGF X c γ := ⟨hi, fun s => by
    have h := hbound s
    rw [← ofReal_integral_eq_lintegral_ofReal (hi s) (ae_of_all _ fun _ => (Real.exp_pos _).le)] at h
    exact (ENNReal.ofReal_le_ofReal_iff (Real.exp_pos _).le).mp h⟩
  have hc : -(t ^ 2) / (2 * (c : ℝ)) = -(2 * t ^ 2) / (Real.pi ^ 2 * (K : ℝ) ^ 2) := by
    dsimp [c, a]
    field_simp [Real.pi_ne_zero, show (K : ℝ) ≠ 0 by exact_mod_cast hK.ne'] <;> ring
  let b := Real.exp (-(2 * t ^ 2) / (Real.pi ^ 2 * (K : ℝ) ^ 2))
  have htail {Y : E → ℝ} (hY : HasSubgaussianMGF Y c γ) :
      γ {x | t ≤ Y x} ≤ ENNReal.ofReal b := by
    rw [← ENNReal.ofReal_toReal (measure_ne_top γ _)]
    exact ENNReal.ofReal_le_ofReal (hc ▸ hY.measure_ge_le ht.le)
  calc
    _ ≤ γ ({x | t ≤ X x} ∪ {x | t ≤ (-X) x}) := measure_mono fun x hx => by
      change t ≤ |X x| at hx
      by_cases h : 0 ≤ X x
      · exact Or.inl (by simpa [abs_of_nonneg h] using hx)
      · exact Or.inr (by simpa [abs_of_neg (lt_of_not_ge h)] using hx)
    _ ≤ _ := measure_union_le _ _
    _ ≤ ENNReal.ofReal b + ENNReal.ofReal b := add_le_add (htail hsub) (htail hsub.neg)
    _ = _ := by rw [← ENNReal.ofReal_add (Real.exp_pos _).le (Real.exp_pos _).le, ← two_mul]

/-- Compose two Euclidean operator bounds in the coordinates used by the engine. -/
private lemma word_op_mul {n : ℕ} {A B : Square n} {a b : ℝ}
    (hA : Programs.Stab.OpNormLe A a) (hB : Programs.Stab.OpNormLe B b) :
    Programs.Stab.OpNormLe (A * B) (a * b) := by
  intro x
  change ∑ i, ((A * B).mulVec x i) ^ 2 ≤ _
  rw [← Matrix.mulVec_mulVec]
  calc
    _ ≤ a ^ 2 * ∑ j, (B.mulVec x j) ^ 2 := hA (B.mulVec x)
    _ ≤ a ^ 2 * (b ^ 2 * ∑ j, x j ^ 2) := mul_le_mul_of_nonneg_left (hB x) (sq_nonneg _)
    _ = _ := by ring

/-- A single raw-entry perturbation costs one factor of the Euclidean distance in the unscaled trace. -/
private lemma word_letter_perturb {n : ℕ} (hn : 0 < n) (l : Letter M D)
    (x y : EuclideanSpace ℝ (Programs.Idx M n)) (B : Fin D → Square n)
    (Q : Square n) {b : ℝ} (hb : 0 ≤ b) (hQ : Programs.Stab.OpNormLe Q b) :
    |((l.eval (gaussianFamily x.ofLp) B) * Q).trace -
      ((l.eval (gaussianFamily y.ofLp) B) * Q).trace| ≤ b * dist x y := by
  classical
  cases l with
  | external d => simpa [Letter.eval] using mul_nonneg hb (dist_nonneg : 0 ≤ dist x y)
  | weight w tr =>
    let U (i j : Fin n) := x (w, i, j) - y (w, i, j)
    let A (i j : Fin n) := if tr then U j i else U i j
    let z (ij : Fin n × Fin n) := A ij.1 ij.2
    let q (ij : Fin n × Fin n) := Q ij.2 ij.1
    have hu : (∑ i, ∑ j, U i j ^ 2) ≤ dist x y ^ 2 := by
      rw [EuclideanSpace.dist_eq, Real.sq_sqrt (by positivity)]
      simp only [Real.dist_eq, sq_abs, Fintype.sum_prod_type]
      exact Finset.single_le_sum (f := fun m : Fin M => ∑ i : Fin n, ∑ j : Fin n,
        (x (m, i, j) - y (m, i, j)) ^ 2) (fun _ _ => by positivity) (Finset.mem_univ w)
    have hz : ∑ ij, z ij ^ 2 ≤ dist x y ^ 2 := by
      rw [Fintype.sum_prod_type]
      cases tr with
      | false => exact hu
      | true =>
        change (∑ i, ∑ j, U j i ^ 2) ≤ _
        rw [Finset.sum_comm]
        exact hu
    have hq : ∑ ij, q ij ^ 2 ≤ n * b ^ 2 := by
      rw [Fintype.sum_prod_type]
      calc
        _ ≤ ∑ _ : Fin n, b ^ 2 := Finset.sum_le_sum fun i _ => Programs.Univ.sum_sq_col_le hQ i
        _ = _ := by simp
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ z q
    have hscaled : |∑ ij, z ij * q ij| ≤ Real.sqrt n * (b * dist x y) := by
      refine abs_le_of_sq_le_sq ?_ (by positivity)
      rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
      have hprod := mul_le_mul hz hq (by positivity) (sq_nonneg _)
      nlinarith only [hcs.trans hprod]
    have htrace : ((Letter.weight w tr).eval (gaussianFamily x.ofLp) B * Q).trace -
          ((Letter.weight w tr).eval (gaussianFamily y.ofLp) B * Q).trace =
          (∑ ij, z ij * q ij) / Real.sqrt n := by
      cases tr <;>
        simp [Letter.eval, gaussianFamily, Programs.blk, Matrix.trace, Matrix.mul_apply,
          Fintype.sum_prod_type, z, q, A, U, ← Finset.sum_sub_distrib, div_eq_inv_mul,
          Finset.mul_sum, sub_mul, mul_sub, mul_assoc]
    rw [htrace, abs_div, abs_of_nonneg (Real.sqrt_nonneg _)]
    exact (div_le_iff₀ (Real.sqrt_pos.2 (Nat.cast_pos.2 hn))).2 (by simpa only [mul_comm (Real.sqrt n)] using hscaled)

/-- Telescoping with a cyclic prefix gives the raw-entry Lipschitz constant on the common ball. -/
private lemma word_ball_dist {n : ℕ} (hn : 0 < n) (v : List (Letter M D))
    (R : ℝ) (B : Fin D → Square n) (hB : ∀ d, Programs.Stab.OpNormLe (B d) R)
    (x y : EuclideanSpace ℝ (Programs.Idx M n))
    (hx : ∀ w, Programs.Stab.OpNormLe (gaussianFamily x.ofLp w) 8)
    (hy : ∀ w, Programs.Stab.OpNormLe (gaussianFamily y.ofLp w) 8) :
    |wordTrace v (gaussianFamily x.ofLp) B - wordTrace v (gaussianFamily y.ofLp) B| ≤
      ((|R| + 8) + 1) ^ v.length * dist x y / n := by
  let C := |R| + 8
  have hC : 0 ≤ C := by
    dsimp [C]
    positivity
  let E (z : EuclideanSpace ℝ (Programs.Idx M n)) := Letter.eval (gaussianFamily z.ofLp) B
  let P (z : EuclideanSpace ℝ (Programs.Idx M n)) (u : List (Letter M D)) := (u.map (E z)).prod
  have he (z : EuclideanSpace ℝ (Programs.Idx M n))
      (hz : ∀ w, Programs.Stab.OpNormLe (gaussianFamily z.ofLp w) 8) (l : Letter M D) :
      Programs.Stab.OpNormLe (E z l) C := by
    have mono {T : Square n} {k : ℝ} (hT : Programs.Stab.OpNormLe T k) (hk : k ^ 2 ≤ C ^ 2) :
        Programs.Stab.OpNormLe T C := fun u => (hT u).trans (mul_le_mul_of_nonneg_right hk (by positivity))
    cases l with
    | external d =>
      apply mono (hB d)
      dsimp [C]
      exact sq_le_sq' (by linarith [neg_abs_le R]) (by linarith [le_abs_self R])
    | weight w tr =>
      have hk : (8 : ℝ) ^ 2 ≤ C ^ 2 :=
        pow_le_pow_left₀ (by norm_num) (le_add_of_nonneg_left (abs_nonneg R)) 2
      cases tr with
      | false => exact mono (hz w) hk
      | true => simpa [E, Letter.eval, Matrix.conjTranspose_apply] using
                  (Programs.Stab.opNormLe_transpose (mono (hz w) hk))
  have hI : Programs.Stab.OpNormLe (1 : Square n) 1 := by
    intro u
    change ∑ i, ((1 : Square n).mulVec u i) ^ 2 ≤ _
    simp
  have hp (u : List (Letter M D)) : Programs.Stab.OpNormLe (P y u) (C ^ u.length) := by
    induction u with
    | nil => simpa [P] using hI
    | cons l u ih => simpa [P, pow_succ, mul_comm (C ^ u.length) C] using word_op_mul (he y hy l) ih
  have htel (u : List (Letter M D)) (S : Square n) (b : ℝ) (hb : 0 ≤ b)
      (hS : Programs.Stab.OpNormLe S b) :
      |(S * P x u).trace - (S * P y u).trace| ≤ (C + 1) ^ u.length * b * dist x y := by
    induction u generalizing S b with
    | nil => simpa [P] using mul_nonneg hb (dist_nonneg : 0 ≤ dist x y)
    | cons l u ih =>
      have h₁ := ih (S * E x l) (b * C) (mul_nonneg hb hC) (word_op_mul hS (he x hx l))
      have h₂ := word_letter_perturb hn l x y B (P y u * S) (mul_nonneg (pow_nonneg hC _) hb)
        (word_op_mul (hp u) hS)
      have hcyc (A T : Square n) : (S * A * T).trace = (A * (T * S)).trace := by
        rw [mul_assoc, Matrix.trace_mul_comm S, mul_assoc]
      change |(S * (E x l * P x u)).trace - (S * (E y l * P y u)).trace| ≤ _
      have hdiff : (S * (E x l * P x u)).trace - (S * (E y l * P y u)).trace =
          ((S * E x l * P x u).trace - (S * E x l * P y u).trace) +
          ((E x l * (P y u * S)).trace - (E y l * (P y u * S)).trace) := by
        rw [← hcyc (E x l) (P y u), ← hcyc (E y l) (P y u)]
        simp only [mul_assoc]
        ring
      have hpow := pow_le_pow_left₀ hC (show C ≤ C + 1 by linarith) u.length
      rw [hdiff]
      refine (abs_add_le _ _).trans ((add_le_add h₁ h₂).trans ?_)
      simp only [List.length_cons, pow_succ]
      nlinarith only [mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hpow hb)
        (show 0 ≤ dist x y from dist_nonneg)]
  have h := htel v 1 1 zero_le_one hI
  simpa [wordTrace, normalizedTrace, P, E, ← sub_div, abs_div, abs_of_nonneg (Nat.cast_nonneg n),
    C] using (div_le_div_of_nonneg_right (by simpa only [one_mul, mul_one] using h :
      |(P x v).trace - (P y v).trace| ≤ (C + 1) ^ v.length * dist x y) (Nat.cast_nonneg n))

/-- Gaussian coordinate moments control the entries of each partial product and its trace. -/
private lemma word_trace_allLp {n : ℕ} (v : List (Letter M D)) (B : Fin D → Square n) :
    ReadoutL2.AllLp (Programs.matsLaw M n) (fun G => wordTrace v (gaussianFamily G) B) := by
  let μ := Programs.matsLaw M n
  have hcoord (e : Programs.Idx M n) : ReadoutL2.AllLp μ (fun G => G e) :=
    ReadoutL2.allLp_gaussian.comp (measurePreserving_eval (fun _ => gaussianReal 0 1) e)
  have hl (l : Letter M D) (i j : Fin n) :
      ReadoutL2.AllLp μ (fun G => l.eval (gaussianFamily G) B i j) := by
    cases l with
    | external d => exact ReadoutL2.AllLp.const _
    | weight w tr =>
      cases tr with
      | false => exact (hcoord (w, i, j)).const_mul _
      | true => exact (hcoord (w, j, i)).const_mul _
  have hp (u : List (Letter M D)) (i j : Fin n) :
      ReadoutL2.AllLp μ (fun G => (u.map (Letter.eval (gaussianFamily G) B)).prod i j) := by
    induction u generalizing i j with
    | nil => exact ReadoutL2.AllLp.const _
    | cons l u ih =>
      exact ReadoutL2.AllLp.sum Finset.univ fun k _ => (hl l i k).mul (ih k j)
  simpa only [wordTrace, normalizedTrace, Matrix.trace, Matrix.diag_apply, div_eq_inv_mul] using
    (ReadoutL2.AllLp.sum Finset.univ fun i _ => hp v i i).const_mul (n : ℝ)⁻¹

/-- On a common Gaussian operator ball the fixed-test fluctuation tail has speed n². -/
theorem word_localized_tail (v : List (Letter M D)) (R ε : ℝ) (hε : 0 < ε) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ n : ℕ in atTop, ∀ (B : Fin D → Square (n + 1)),
      (∀ d, Programs.Stab.OpNormLe (B d) R) →
      (Programs.matsLaw M (n + 1))
        {G | (∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8) ∧
          ε ≤ |wordTrace v (gaussianFamily G) B - wordMean v B|} ≤
        ENNReal.ofReal (Real.exp (-c * (n + 1 : ℝ) ^ 2)) := by
  classical
  let L := ((|R| + 8) + 1) ^ v.length
  let d := ε / (4 * L)
  let c := d ^ 2 / Real.pi ^ 2
  have hL : 0 < L := by
    dsimp [L]
    positivity
  have hd : 0 < d := div_pos hε (by positivity)
  have hc : 0 < c := div_pos (sq_pos_of_pos hd) (sq_pos_of_pos Real.pi_pos)
  have hdL : d * (4 * L) = ε := div_mul_cancel₀ _ (by positivity)
  obtain ⟨C, hcov⟩ := word_covariance_bound v v R
  let bad (k : ℕ) := {G : Programs.Idx M k → ℝ | ¬ ∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8}
  have hob : ∀ᶠ n : ℕ in atTop, (Programs.matsLaw M (n + 1)).real (bad (n + 1)) ≤ 1 / 4 := by
    let U (k : ℕ) (w : Fin M) := {G : Programs.Idx M k → ℝ |
      ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk G w i j / Real.sqrt k) 8}
    have ht : Tendsto (fun k => ∑ w, Programs.matsLaw M k (U k w)) atTop (𝓝 0) := by
      simpa [U] using tendsto_finsetSum (Finset.univ : Finset (Fin M))
        (fun w _ => Programs.Stab.opNormBoundC_eight M w)
    have hsmall := (ht.comp (tendsto_add_atTop_nat 1)).eventually
      (gt_mem_nhds (show 0 < ENNReal.ofReal (1 / 4 : ℝ) by positivity))
    filter_upwards [hsmall] with n hn
    let k := n + 1
    have heq : bad k = ⋃ w, U k w := by
      ext G
      simp [bad, U, gaussianFamily, Programs.Stab.OpNormLe, div_eq_inv_mul]
    have hle : Programs.matsLaw M k (bad k) ≤ ENNReal.ofReal (1 / 4 : ℝ) := by
      rw [heq]
      exact (measure_iUnion_fintype_le _ _).trans (le_of_lt hn)
    simpa only [measureReal_def, ENNReal.toReal_ofReal (by norm_num : (0 : ℝ) ≤ 1 / 4)]
      using ENNReal.toReal_mono ENNReal.ofReal_ne_top hle
  have hlarge (b : ℝ) : ∀ᶠ n : ℕ in atTop, b ≤ (n : ℝ) := tendsto_natCast_atTop_atTop.eventually_ge_atTop b
  refine ⟨c, hc, ?_⟩
  filter_upwards [hob, hlarge (4 * |C| / (ε / 2) ^ 2), hlarge (Real.sqrt 2 / d), hlarge (1 / c)]
    with n hop hnC hnd hnc
  intro B hB
  let k := n + 1
  let N : ℝ := k
  have hN : (n : ℝ) ≤ N := by
    dsimp [N, k]
    push_cast
    linarith
  have hN0 : 0 < N := Nat.cast_pos.mpr (Nat.succ_pos n)
  have hN₂ : (n : ℝ) ≤ N ^ 2 := by
    dsimp [N, k]
    push_cast
    nlinarith [sq_nonneg (n : ℝ)]
  have hmean := (div_le_iff₀ hd).mp (hnd.trans hN)
  have hcoef := (div_le_iff₀ hc).mp (hnc.trans hN₂)
  let μ := Programs.matsLaw M k
  change μ.real (bad k) ≤ 1 / 4 at hop
  let T (G : Programs.Idx M k → ℝ) := wordTrace v (gaussianFamily G) B
  let m := wordMean v B
  let W := {G | ε / 2 ≤ |T G - m|}
  have hw : μ.real W ≤ 1 / 4 := by
    have hi : Integrable (fun G => (T G - m) ^ 2) μ :=
      ((word_trace_allLp v B).memLp_two.sub (memLp_const m)).integrable_sq
    have hM := mul_meas_ge_le_integral_of_nonneg (ae_of_all μ fun G => sq_nonneg (T G - m)) hi ((ε / 2) ^ 2)
    have hsub : W ⊆ {G | (ε / 2) ^ 2 ≤ (T G - m) ^ 2} := fun G hG => by
      simpa only [sq_abs] using pow_le_pow_left₀ (by positivity : 0 ≤ ε / 2) hG 2
    have hvar : (∫ G, (T G - m) ^ 2 ∂μ) ≤ C / N ^ 2 := by
      have h := (le_abs_self _).trans (hcov n B hB)
      simpa only [T, m, μ, N, k, Nat.cast_succ, sq] using h
    have hp := ((mul_le_mul_of_nonneg_left (measureReal_mono (μ := μ) hsub)
      (sq_nonneg (ε / 2))).trans hM).trans hvar
    have hC := (div_le_iff₀ (sq_pos_of_pos (half_pos hε))).mp (hnC.trans hN₂)
    have hfrac : C / N ^ 2 ≤ (ε / 2) ^ 2 * (1 / 4) := by
      apply (div_le_iff₀ (sq_pos_of_pos hN0)).2
      nlinarith only [hC, le_abs_self C]
    exact le_of_mul_le_mul_left (hp.trans hfrac) (sq_pos_of_pos (half_pos hε))
  let E := EuclideanSpace ℝ (Programs.Idx M k)
  let q := Module.finrank ℝ E
  let F := EuclideanSpace ℝ (Fin q)
  let e := (stdOrthonormalBasis ℝ E).repr
  let f (G : Programs.Idx M k → ℝ) : F := e (WithLp.toLp 2 G)
  let g (x : F) := (e.symm x).ofLp
  let γ := stdGaussian F
  have hf : Measurable f := e.continuous.measurable.comp (PiLp.continuous_toLp 2 _).measurable
  have hmap : μ.map f = γ := by
    change μ.map (e ∘ WithLp.toLp 2) = γ
    rw [← Measure.map_map e.continuous.measurable (PiLp.continuous_toLp 2 _).measurable,
      show μ.map (WithLp.toLp 2) = stdGaussian E from map_pi_eq_stdGaussian, stdGaussian_map]
  have hgf (G : Programs.Idx M k → ℝ) : g (f G) = G := by simp [g, f]
  -- Distance to this set localizes concentration around the original Gaussian mean.
  let A := {x : F | g x ∉ bad k ∧ |T (g x) - m| < ε / 2}
  have hA : 1 / 2 ≤ γ.real A := by
    have hu : (Set.univ : Set (Programs.Idx M k → ℝ)) ⊆
        (f ⁻¹' A) ∪ (bad k ∪ W) := by
      intro G _
      by_cases h : G ∈ bad k
      · exact Or.inr (Or.inl h)
      by_cases h' : G ∈ W
      · exact Or.inr (Or.inr h')
      · have hdev : |T G - m| < ε / 2 := lt_of_not_ge h'
        exact Or.inl (by simpa [A, hgf] using And.intro h hdev)
    have hmass := (measureReal_mono (μ := μ) hu).trans (measureReal_union_le _ _)
    rw [probReal_univ] at hmass
    have hraw : 1 / 2 ≤ μ.real (f ⁻¹' A) := by linarith [measureReal_union_le (μ := μ) (bad k) W]
    refine hraw.trans (ENNReal.toReal_mono (measure_ne_top _ _) ?_)
    rw [← hmap]
    exact Measure.le_map_apply hf.aemeasurable A
  have hne : A.Nonempty := Set.nonempty_iff_ne_empty.mpr fun h => by
    rw [h, measureReal_empty] at hA
    norm_num at hA
  let D₀ (x : F) := Metric.infDist x A
  let a := ∫ x, D₀ x ∂γ
  have ha : a ≤ Real.sqrt 2 := ProgramsAS.integral_infDist_le_sqrt_two hA
  let S := {x : F | d * N ≤ |D₀ x - a|}
  have hS : MeasurableSet S :=
    measurableSet_le measurable_const (((Metric.continuous_infDist_pt A).sub continuous_const).abs.measurable)
  have hdist (G : Programs.Idx M k → ℝ) (hG : ∀ w, Programs.Stab.OpNormLe (gaussianFamily G w) 8)
      (hdev : ε ≤ |T G - m|) : 2 * d * N ≤ D₀ (f G) := by
    apply (Metric.le_infDist hne).2
    intro y hy
    have hy' : g y ∉ bad k ∧ |T (g y) - m| < ε / 2 := hy
    have hyball : ∀ w, Programs.Stab.OpNormLe (gaussianFamily (g y) w) 8 := not_not.mp hy'.1
    have hwrd := word_ball_dist (Nat.succ_pos n) v R B hB (WithLp.toLp 2 G) (e.symm y) hG hyball
    have he : dist (WithLp.toLp 2 G : E) (e.symm y) = dist (f G) y := by
      simpa [f] using (e.isometry.dist_eq (WithLp.toLp 2 G) (e.symm y)).symm
    change |T G - T (g y)| ≤ L * dist (WithLp.toLp 2 G : E) (e.symm y) / N at hwrd
    rw [he] at hwrd
    have hsep : ε / 2 ≤ |T G - T (g y)| := by
      linarith [abs_sub_le (T G) (T (g y)) m, hy'.2]
    have hgap := (le_div_iff₀ hN0).mp (hsep.trans hwrd)
    apply (mul_le_mul_iff_right₀ hL).mp
    have hscale : (d * (4 * L)) * N = ε * N := congrArg (fun z : ℝ => z * N) hdL
    nlinarith only [hgap, hscale]
  calc
    _ ≤ μ (f ⁻¹' S) := measure_mono fun G hG => by
      change d * N ≤ |D₀ (f G) - a|
      have h := hdist G hG.1 hG.2
      exact (show d * N ≤ D₀ (f G) - a by nlinarith only [h, ha, hmean]).trans (le_abs_self _)
    _ = γ S := by rw [← hmap, Measure.map_apply hf hS]
    _ ≤ ENNReal.ofReal (2 * Real.exp (-(2 * (d * N) ^ 2) / (Real.pi ^ 2 * (1 : ℝ) ^ 2))) :=
      gaussian_lipschitz_tail D₀ 1 zero_lt_one (Metric.lipschitz_infDist_pt A) (d * N) (mul_pos hd hN0)
    _ ≤ _ := by
      apply ENNReal.ofReal_le_ofReal
      have h2 : 2 ≤ Real.exp (c * N ^ 2) := by
        nlinarith only [hcoef, Real.add_one_le_exp (c * N ^ 2)]
      have heq : -(2 * (d * N) ^ 2) / (Real.pi ^ 2 * (1 : ℝ) ^ 2) = -(2 * c * N ^ 2) := by
        dsimp [c]
        ring
      rw [heq]
      calc
        _ ≤ Real.exp (c * N ^ 2) * Real.exp (-(2 * c * N ^ 2)) :=
          mul_le_mul_of_nonneg_right h2 (Real.exp_pos _).le
        _ = _ := by
          rw [← Real.exp_add]
          congr 1
          dsimp [N, k]
          push_cast
          ring

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

def PlanarAS (P : Measure Ω) (W : (n : ℕ) → Ω → Fin M → Square (n + 1))
    (B : (n : ℕ) → Ω → Fin D → Square (n + 1)) : Prop :=
  ∀ v, ASLimit P (fun n ω => wordTrace v (W n ω) (B n ω) - planarTrace v (B n ω)) 0

/-- The external algebra can contain arbitrary uniformly operator-bounded deterministic matrices. -/
theorem deterministic_planarAS (X : SquareDraw P M) (B : (n : ℕ) → Fin D → Square (n + 1))
    (R : ℝ) (hB : ∀ n d, Programs.Stab.OpNormLe (B n d) R) :
    PlanarAS P X.weight (fun n _ => B n) := by
  sorry

/-- For each word one Gaussian event works for all sequences in the bounded diagonal cube. -/
theorem diagonal_planar_uniform (X : SquareDraw P M) (v : List (Letter M D)) (R : ℝ) :
    ∀ᵐ ω ∂P, ∀ b : (n : ℕ) → Fin D → Fin (n + 1) → ℝ, (∀ n d i, |b n d i| ≤ R) →
      Tendsto (fun n =>
        let B := fun d => Matrix.diagonal (b n d)
        wordTrace v (X.weight n ω) B - planarTrace v B) atTop (𝓝 0) := by
  sorry

/-- Specialize the common event to diagonals read from the same draw as the weights. -/
theorem diagonal_planarAS (X : SquareDraw P M) (b : (n : ℕ) → Ω → Fin D → Fin (n + 1) → ℝ)
    (R : ℝ) (hb : ∀ n ω d i, |b n ω d i| ≤ R) :
    PlanarAS P X.weight (fun n ω d => Matrix.diagonal (b n ω d)) := by
  intro v
  exact (diagonal_planar_uniform X v R).mono fun ω hω =>
    hω (fun n => b n ω) (fun n d i => hb n ω d i)

end TensorEngine.TPCor.RMT
