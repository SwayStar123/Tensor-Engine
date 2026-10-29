/- Init-suffix item 2 ("Doob over intervals") of `docs/research/hdepth_one_step.md` for products of independent
   integrable random elements of a second-countable Banach algebra with its Borel σ-algebra (e.g. finite-dimensional
   operators, or matrices with an operator norm and `borel`), with scalar mean `λ 1`, `λ ≠ 0`: the Jensen and
   independence steps that feed `lintegral_sup_interval_rpow_le`. -/
import TensorEngine.Proofs.StreamTransport.Doob
import TensorEngine.Proofs.StreamTransport.Insertion
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.ConditionalExpectation
import Mathlib.MeasureTheory.Function.ConditionalExpectation.CondJensen
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.Analysis.Normed.Operator.Mul

open MeasureTheory ProbabilityTheory
open scoped ENNReal

namespace TensorEngine.StreamTransport

variable {Ω R : Type*} {m0 : MeasurableSpace Ω} {μ : Measure Ω}

/-- Multiplication as a continuous bilinear map (pull-out and independence lemmas take bilinear maps). -/
local notation "mulCLM " R:max => ContinuousLinearMap.mul ℝ R

/-- The product `A_(l+k-1)(ω) ... A_l(ω)` of `k` random factors from `l`. -/
def wprod [Monoid R] (A : ℕ → Ω → R) (l k : ℕ) (ω : Ω) : R := seg (fun j => A j ω) l k

lemma wprod_split [Monoid R] (A : ℕ → Ω → R) {l m L : ℕ} (hlm : l ≤ m) (hmL : m ≤ L) (ω : Ω) :
    wprod A l (L - l) ω = wprod A m (L - m) ω * wprod A l (m - l) ω := by
  have h := seg_add (fun j => A j ω) l (m - l) (L - m)
  rwa [show m - l + (L - m) = L - l by omega, show l + (m - l) = m by omega] at h

/-- `σ(A_j : a <= j < b)`. -/
abbrev window [MeasurableSpace R] (A : ℕ → Ω → R) (a b : ℕ) : MeasurableSpace Ω :=
  ⨆ j ∈ Set.Ico a b, MeasurableSpace.comap (A j) inferInstance

section Window

variable [MeasurableSpace R] {A : ℕ → Ω → R}

lemma window_le (hA : ∀ j, Measurable (A j)) (a b : ℕ) : window A a b ≤ m0 :=
  iSup₂_le fun j _ => (hA j).comap_le

lemma window_mono {a b a' b' : ℕ} (ha : a' ≤ a) (hb : b ≤ b') : window A a b ≤ window A a' b' :=
  iSup₂_le fun j hj => le_iSup₂ (f := fun j (_ : j ∈ Set.Ico a' b') => MeasurableSpace.comap (A j) inferInstance) j
    ⟨ha.trans hj.1, hj.2.trans_le hb⟩

lemma measurable_window {j a b : ℕ} (hj : a ≤ j) (hjb : j < b) : Measurable[window A a b] (A j) :=
  Measurable.of_comap_le (le_iSup₂ (f := fun j (_ : j ∈ Set.Ico a b) =>
    MeasurableSpace.comap (A j) inferInstance) j ⟨hj, hjb⟩)

/-- A product of factors inside a window is measurable for it. -/
lemma measurable_wprod_window [Monoid R] [MeasurableMul₂ R] {a b l : ℕ} (k : ℕ) (hal : a ≤ l)
    (hb : l + k ≤ b) : Measurable[window A a b] (wprod A l k) := by
  induction k with
  | zero => exact measurable_const
  | succ k ih => exact (measurable_window (hal.trans (Nat.le_add_right l k)) (by omega)).mul (ih (by omega))

/-- Windows that do not overlap (`b <= c`) are independent. -/
lemma indep_window_of_le (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ) {a b c d : ℕ} (hbc : b ≤ c) :
    Indep (window A a b) (window A c d) μ :=
  indep_iSup_of_disjoint (fun j => (hA j).comap_le) ((iIndepFun_iff_iIndep _ _ _).1 hind)
    (Set.disjoint_left.2 fun _ h1 h2 => absurd (h1.2.trans_le (hbc.trans h2.1)) (lt_irrefl _))

end Window

variable [NormedRing R] [NormedAlgebra ℝ R] [CompleteSpace R] [MeasurableSpace R] [BorelSpace R]
  [SecondCountableTopology R] [IsProbabilityMeasure μ] {A : ℕ → Ω → R} {lam : ℝ}

/-- Independence and the scalar mean: every window product is integrable with mean `λ^k 1`. -/
lemma wprod_integrable_mean (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ)
    (hint : ∀ j, Integrable (A j) μ) (hmean : ∀ j, μ[A j] = lam • (1 : R)) (l k : ℕ) :
    Integrable (wprod A l k) μ ∧ μ[wprod A l k] = lam ^ k • (1 : R) := by
  induction k with
  | zero =>
    rw [show wprod A l 0 = fun _ => (1 : R) from rfl]
    simp
  | succ k ih =>
    have hindep : IndepFun (A (l + k)) (wprod A l k) μ :=
      indep_of_indep_of_le_right (indep_of_indep_of_le_left (indep_window_of_le hA hind le_rfl).symm
        (measurable_window le_rfl (Nat.lt_succ_self _)).comap_le)
        (measurable_wprod_window (a := l) (b := l + k) k le_rfl le_rfl).comap_le
    have hB : wprod A l (k + 1) = fun ω => (mulCLM R) (A (l + k) ω) (wprod A l k ω) := rfl
    rw [hB, hindep.integral_bilin (hint _) ih.1, hmean, ih.2]
    refine ⟨hindep.integrable_bilin (hint _) ih.1 _, ?_⟩
    simp [pow_succ', mul_smul]
    exact smul_comm _ _ _

/-- The normalised interval norm `g(l,m) = |λ|^-(m-l) ||A_(m-1)...A_l||`. -/
noncomputable def gnorm (A : ℕ → Ω → R) (lam : ℝ) (l m : ℕ) (ω : Ω) : ℝ :=
  (|lam| ^ (m - l))⁻¹ * ‖wprod A l (m - l) ω‖

lemma gnorm_integrable (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ) (hint : ∀ j, Integrable (A j) μ)
    (hmean : ∀ j, μ[A j] = lam • (1 : R)) (l m : ℕ) : Integrable (gnorm A lam l m) μ :=
  ((wprod_integrable_mean hA hind hint hmean l (m - l)).1.norm.const_mul _)

omit [MeasurableSpace R] [BorelSpace R] [SecondCountableTopology R] in
/-- **The Jensen step.** For `U` independent of `𝓗` with mean `c 1`, `V` measurable for `𝓗` and `B` bilinear,
`κ |c| ||B 1 V|| <= E[κ ||B U V|| | 𝓗]` (`κ >= 0`): pull-out, independence, then
conditional Jensen for the norm. -/
lemma scaled_norm_le_condExp {𝓗 𝓘 : MeasurableSpace Ω} (h𝓗 : 𝓗 ≤ m0) (h𝓘 : 𝓘 ≤ m0) (hind : Indep 𝓘 𝓗 μ)
    (B : R →L[ℝ] R →L[ℝ] R) {U V : Ω → R} {c κ : ℝ} (hκ : 0 ≤ κ)
    (hU : StronglyMeasurable[𝓘] U) (hUi : Integrable U μ) (hUmean : μ[U] = c • (1 : R))
    (hV : StronglyMeasurable[𝓗] V) (hUV : Integrable (fun ω => B (U ω) (V ω)) μ) :
    (fun ω => κ * (|c| * ‖B 1 (V ω)‖)) ≤ᵐ[μ] μ[fun ω => κ * ‖B (U ω) (V ω)‖ | 𝓗] := by
  have hpull := condExp_bilin_of_stronglyMeasurable_right B hV hUV hUi
  have hindep := condExp_indep_eq h𝓘 h𝓗 hU hind
  have hjensen := norm_condExp_le (μ := μ) (m := 𝓗) fun ω => B (U ω) (V ω)
  have hsmul := condExp_smul (μ := μ) κ (fun ω => ‖B (U ω) (V ω)‖) 𝓗
  filter_upwards [hpull, hindep, hjensen, hsmul] with ω h1 h2 h3 h4
  rw [show (fun ω => κ * ‖B (U ω) (V ω)‖) = κ • fun ω => ‖B (U ω) (V ω)‖ from rfl, h4, Pi.smul_apply,
    smul_eq_mul]
  rw [h1, h2, hUmean, map_smul, ContinuousLinearMap.smul_apply, norm_smul, Real.norm_eq_abs] at h3
  exact mul_le_mul_of_nonneg_left h3 hκ

/-- **Forward Jensen step.** `g(l,m) <= E[g(l,L) | σ(A_(<m))]` for `l <= m <= L`. -/
lemma gnorm_le_condExp_forward (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ)
    (hint : ∀ j, Integrable (A j) μ) (hlam : lam ≠ 0) (hmean : ∀ j, μ[A j] = lam • (1 : R))
    {l m L : ℕ} (hlm : l ≤ m) (hmL : m ≤ L) :
    gnorm A lam l m ≤ᵐ[μ] μ[gnorm A lam l L | window A 0 m] := by
  have hS := wprod_integrable_mean hA hind hint hmean m (L - m)
  have h := scaled_norm_le_condExp (window_le hA 0 m) (window_le hA m L) (indep_window_of_le hA hind le_rfl).symm
    (mulCLM R) (κ := (|lam| ^ (L - l))⁻¹) (by positivity)
    (measurable_wprod_window (L - m) le_rfl (by omega)).stronglyMeasurable hS.1 hS.2
    (measurable_wprod_window (m - l) (Nat.zero_le l) (by omega)).stronglyMeasurable
    (by simpa [ContinuousLinearMap.mul_apply', ← wprod_split A hlm hmL] using
      (wprod_integrable_mean hA hind hint hmean l (L - l)).1)
  have hpos : 0 < |lam| := abs_pos.2 hlam
  convert h using 1
  · funext ω
    rw [gnorm, ContinuousLinearMap.mul_apply', one_mul, abs_pow, show L - l = (L - m) + (m - l) by omega, pow_add]
    field_simp
  · congr 1
    funext ω
    rw [gnorm, ContinuousLinearMap.mul_apply', ← wprod_split A hlm hmL]

/-- **Backward Jensen step.** `g(l,L) <= E[g(0,L) | σ(A_(>=l))]` for `l <= L`. -/
lemma gnorm_le_condExp_backward (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ)
    (hint : ∀ j, Integrable (A j) μ) (hlam : lam ≠ 0) (hmean : ∀ j, μ[A j] = lam • (1 : R))
    {l L : ℕ} (hlL : l ≤ L) :
    gnorm A lam l L ≤ᵐ[μ] μ[gnorm A lam 0 L | window A l L] := by
  have hP := wprod_integrable_mean hA hind hint hmean 0 l
  have hsplit : ∀ ω, wprod A 0 L ω = wprod A l (L - l) ω * wprod A 0 l ω := fun ω => by
    simpa using wprod_split A (Nat.zero_le l) hlL ω
  have h := scaled_norm_le_condExp (window_le hA l L) (window_le hA 0 l) (indep_window_of_le hA hind le_rfl)
    (mulCLM R).flip (κ := (|lam| ^ L)⁻¹) (by positivity)
    (measurable_wprod_window l le_rfl (by omega)).stronglyMeasurable hP.1 hP.2
    (measurable_wprod_window (L - l) le_rfl (by omega)).stronglyMeasurable
    (by simpa [ContinuousLinearMap.mul_apply', ← hsplit] using (wprod_integrable_mean hA hind hint hmean 0 L).1)
  have hpos : 0 < |lam| := abs_pos.2 hlam
  convert h using 1
  · funext ω
    rw [gnorm, ContinuousLinearMap.flip_apply, ContinuousLinearMap.mul_apply', mul_one, abs_pow,
      show L = (L - l) + l by omega, pow_add, show L - l + l - l = L - l by omega]
    field_simp
  · congr 1
    funext ω
    rw [gnorm, ContinuousLinearMap.flip_apply, ContinuousLinearMap.mul_apply', Nat.sub_zero, hsplit]

/-- `σ(A_(<m))`, the forward filtration. -/
def prefixFiltration (hA : ∀ j, Measurable (A j)) : Filtration ℕ m0 where
  seq m := window A 0 m
  mono' _ _ h := window_mono le_rfl h
  le' m := window_le hA 0 m

/-- `σ(A_j : L - k <= j < L)`, the backward filtration of the suffixes. -/
def suffixFiltration (hA : ∀ j, Measurable (A j)) (L : ℕ) : Filtration ℕ m0 where
  seq k := window A (L - k) L
  mono' _ _ h := window_mono (by omega) le_rfl
  le' k := window_le hA _ L

omit [NormedAlgebra ℝ R] [CompleteSpace R] [IsProbabilityMeasure μ] in
lemma measurable_gnorm {l m a : ℕ} (hal : a ≤ l) (hlm : l ≤ m) :
    Measurable[window A a m] (gnorm A lam l m) := by
  let := window A a m
  exact ((measurable_wprod_window (A := A) (m - l) hal (by omega)).norm).const_mul _

/-- **Doob over intervals for independent products.** Let `A_j` be independent, integrable random elements of a
second-countable Banach algebra with its Borel σ-algebra (e.g. finite-dimensional operators, or matrices with an
operator norm and `borel`), with `E A_j = λ 1`, `λ ≠ 0`, and `g(l,m) = |λ|^-(m-l) ||A_(m-1)...A_l||`. Then, for every
`p > 1`, `E sup_(l <= m <= L) g(l,m)^p <= (p/(p-1))^(2p) E g(0,L)^p` (both sides may be infinite). Only `j < L` enter;
a family of `L` factors is padded with the constants `λ 1` for `j >= L`. Init-suffix item 2 of
`docs/research/hdepth_one_step.md`, with `A_j` the moving-frame block maps `Ã_j` (`NORMALIZED_STREAM_TRANSPORT`, the
supremum over intervals); the independence of the `Ã_j` (item 1) is the hypothesis `iIndepFun`. -/
theorem lintegral_sup_interval_rpow_le_of_iIndep (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ)
    (hint : ∀ j, Integrable (A j) μ) (hlam : lam ≠ 0) (hmean : ∀ j, μ[A j] = lam • (1 : R)) {p : ℝ} (hp : 1 < p)
    (L : ℕ) :
    ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (gnorm A lam l m ω ^ p) ∂μ ≤
      ENNReal.ofReal ((p / (p - 1)) ^ (2 * p)) * ∫⁻ ω, ENNReal.ofReal (gnorm A lam 0 L ω ^ p) ∂μ := by
  have hg0 : ∀ l m ω, 0 ≤ gnorm A lam l m ω := fun l m ω => by unfold gnorm; positivity
  have hp0 : 0 < p := one_pos.trans hp
  by_cases hfin : ∫⁻ ω, ENNReal.ofReal (gnorm A lam 0 L ω ^ p) ∂μ = ⊤
  · rw [hfin, ENNReal.mul_top (by simp; positivity)]
    exact le_top
  have hgi := gnorm_integrable (μ := μ) hA hind hint hmean
  have hY : Integrable (runMax (fun l => gnorm A lam l L) L) μ :=
    memLp_one_iff_integrable.1 (memLp_runMax
      (fun l hl => (measurable_gnorm (Nat.zero_le l) hl).mono (window_le hA 0 L) le_rfl)
      (hg0 · L) fun l _ => memLp_one_iff_integrable.2 (hgi l L))
  have habs : ∀ ω, |gnorm A lam 0 L ω| = gnorm A lam 0 L ω := fun ω => abs_of_nonneg (hg0 0 L ω)
  rw [show ∫⁻ ω, ENNReal.ofReal (gnorm A lam 0 L ω ^ p) ∂μ = ∫⁻ ω, ENNReal.ofReal (|gnorm A lam 0 L ω| ^ p) ∂μ by
    simp_rw [habs]]
  refine lintegral_sup_interval_rpow_le (𝓕 := prefixFiltration hA) (𝓖 := suffixFiltration hA L) hp hg0
    (fun l hl => (measurable_gnorm (Nat.zero_le l) hl).stronglyMeasurable) ?_ ?_
    (fun l m hlm hmL => (gnorm_le_condExp_forward hA hind hint hlam hmean hlm hmL).trans
      (condExp_mono (hgi l L) hY (ae_of_all _ (le_runMax (fun l => gnorm A lam l L) (hlm.trans hmL)))))
    (fun l hl => by
      show _ ≤ᵐ[μ] μ[_ | window A (L - (L - l)) L]
      rw [Nat.sub_sub_self hl]
      exact gnorm_le_condExp_backward hA hind hint hlam hmean hl)
  · show StronglyMeasurable[window A (L - L) L] _
    rw [Nat.sub_self]
    exact (measurable_gnorm le_rfl (Nat.zero_le L)).stronglyMeasurable
  · have hm := (measurable_gnorm (A := A) (lam := lam) le_rfl (Nat.zero_le L)).mono (window_le hA 0 L) le_rfl
    rw [← integrable_norm_rpow_iff hm.aestronglyMeasurable (ENNReal.ofReal_pos.2 hp0).ne' ENNReal.ofReal_ne_top,
      ENNReal.toReal_ofReal hp0.le]
    refine ⟨(hm.norm.pow_const p).aestronglyMeasurable, ?_⟩
    simp_rw [Real.norm_eq_abs, habs]
    exact (hasFiniteIntegral_iff_ofReal (ae_of_all _ fun ω => Real.rpow_nonneg (hg0 0 L ω) p)).2
      (lt_top_iff_ne_top.2 hfin)

end TensorEngine.StreamTransport
