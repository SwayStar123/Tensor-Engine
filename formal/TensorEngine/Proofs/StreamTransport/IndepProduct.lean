/- Init-suffix item 2 ("Doob over intervals") of `docs/research/hdepth_one_step.md` for products of independent
   integrable random elements of a Banach algebra (matrices with an operator norm, bounded operators) with scalar mean
   `λ 1`, `λ ≠ 0`: the Jensen and independence steps that feed `lintegral_sup_interval_sq_le`. -/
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

lemma measurable_wprod [Monoid R] [MeasurableMul₂ R] (l k : ℕ) : Measurable[window A l (l + k)] (wprod A l k) := by
  induction k with
  | zero => exact measurable_const
  | succ k ih =>
    exact (measurable_window (Nat.le_add_right l k) (by omega)).mul
      (ih.mono (window_mono le_rfl (by omega)) le_rfl)

lemma indep_window (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ) {a b c d : ℕ}
    (h : Disjoint (Set.Ico a b) (Set.Ico c d)) : Indep (window A a b) (window A c d) μ :=
  indep_iSup_of_disjoint (fun j => (hA j).comap_le) ((iIndepFun_iff_iIndep _ _ _).1 hind) h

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
      indep_of_indep_of_le_right (indep_of_indep_of_le_left
        (indep_window hA hind (a := l + k) (b := l + k + 1) (c := l) (d := l + k)
          (Set.disjoint_left.2 fun x h1 h2 => by simp only [Set.mem_Ico] at h1 h2; omega))
        (measurable_window le_rfl (by omega)).comap_le) (measurable_wprod l k).comap_le
    have hB : ∀ ω, wprod A l (k + 1) ω = (mulCLM R) (A (l + k) ω) (wprod A l k ω) := fun _ => rfl
    refine ⟨?_, ?_⟩
    · exact (show wprod A l (k + 1) = fun ω => (mulCLM R) (A (l + k) ω) (wprod A l k ω) from
        funext hB) ▸ hindep.integrable_bilin (hint _) ih.1 _
    · rw [show μ[wprod A l (k + 1)] = ∫ ω, (mulCLM R) (A (l + k) ω) (wprod A l k ω) ∂μ from
        integral_congr_ae (Filter.Eventually.of_forall hB), hindep.integral_bilin (hint _) ih.1, hmean, ih.2]
      simp [pow_succ', mul_smul]
      exact smul_comm _ _ _

/-- The normalised interval norm `g(l,m) = |λ|^-(m-l) ||A_(m-1)...A_l||`. -/
noncomputable def gnorm (A : ℕ → Ω → R) (lam : ℝ) (l m : ℕ) (ω : Ω) : ℝ :=
  (|lam| ^ (m - l))⁻¹ * ‖wprod A l (m - l) ω‖

lemma gnorm_integrable (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ) (hint : ∀ j, Integrable (A j) μ)
    (hmean : ∀ j, μ[A j] = lam • (1 : R)) (l m : ℕ) : Integrable (gnorm A lam l m) μ :=
  ((wprod_integrable_mean hA hind hint hmean l (m - l)).1.norm.const_mul _)

/-- **Forward Jensen step.** `g(l,m) <= E[g(l,L) | σ(A_(<m))]` for `l <= m <= L`. -/
lemma gnorm_le_condExp_forward (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ)
    (hint : ∀ j, Integrable (A j) μ) (hlam : lam ≠ 0) (hmean : ∀ j, μ[A j] = lam • (1 : R))
    {l m L : ℕ} (hlm : l ≤ m) (hmL : m ≤ L) :
    gnorm A lam l m ≤ᵐ[μ] μ[gnorm A lam l L | window A 0 m] := by
  have hS := wprod_integrable_mean hA hind hint hmean m (L - m)
  have hSP : Integrable (fun ω => (mulCLM R) (wprod A m (L - m) ω) (wprod A l (m - l) ω)) μ := by
    simpa [ContinuousLinearMap.mul_apply', ← wprod_split A hlm hmL] using
      (wprod_integrable_mean hA hind hint hmean l (L - l)).1
  have hPm : StronglyMeasurable[window A 0 m] (wprod A l (m - l)) :=
    ((measurable_wprod l (m - l)).mono (window_mono (Nat.zero_le l) (by omega)) le_rfl).stronglyMeasurable
  have hSm : StronglyMeasurable[window A m L] (wprod A m (L - m)) := by
    have := measurable_wprod (A := A) m (L - m)
    rw [show m + (L - m) = L by omega] at this
    exact this.stronglyMeasurable
  have hindep : Indep (window A m L) (window A 0 m) μ := indep_window hA hind
    (Set.disjoint_left.2 fun x h1 h2 => by simp only [Set.mem_Ico] at h1 h2; omega)
  have hpull := condExp_bilin_of_stronglyMeasurable_right ((mulCLM R)) hPm hSP hS.1
  have hind_eq := condExp_indep_eq (window_le hA m L) (window_le hA 0 m) hSm hindep
  have hjensen := norm_condExp_le (μ := μ) (m := window A 0 m)
    fun ω => (mulCLM R) (wprod A m (L - m) ω) (wprod A l (m - l) ω)
  have hsmul := condExp_smul (μ := μ) (|lam| ^ (L - l))⁻¹
    (fun ω => ‖(mulCLM R) (wprod A m (L - m) ω) (wprod A l (m - l) ω)‖)
    (window A 0 m)
  have hpos : 0 < |lam| := abs_pos.2 hlam
  filter_upwards [hpull, hind_eq, hjensen, hsmul] with ω h1 h2 h3 h4
  have hg : gnorm A lam l L =
      (|lam| ^ (L - l))⁻¹ • fun ω => ‖(mulCLM R) (wprod A m (L - m) ω) (wprod A l (m - l) ω)‖ := by
    funext ω
    rw [Pi.smul_apply, smul_eq_mul, gnorm, ContinuousLinearMap.mul_apply', ← wprod_split A hlm hmL]
  rw [hg, h4]
  simp only [Pi.smul_apply, smul_eq_mul]
  rw [h1, h2, hS.2, ContinuousLinearMap.mul_apply', smul_mul_assoc, one_mul, norm_smul, norm_pow,
    Real.norm_eq_abs] at h3
  calc gnorm A lam l m ω = (|lam| ^ (L - l))⁻¹ * (|lam| ^ (L - m) * ‖wprod A l (m - l) ω‖) := by
        rw [gnorm, show L - l = (L - m) + (m - l) by omega, pow_add]
        field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h3 (by positivity)

/-- **Backward Jensen step.** `g(l,L) <= E[g(0,L) | σ(A_(>=l))]` for `l <= L`. -/
lemma gnorm_le_condExp_backward (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ)
    (hint : ∀ j, Integrable (A j) μ) (hlam : lam ≠ 0) (hmean : ∀ j, μ[A j] = lam • (1 : R))
    {l L : ℕ} (hlL : l ≤ L) :
    gnorm A lam l L ≤ᵐ[μ] μ[gnorm A lam 0 L | window A l L] := by
  have hP := wprod_integrable_mean hA hind hint hmean 0 l
  have hsplit : ∀ ω, wprod A 0 L ω = wprod A l (L - l) ω * wprod A 0 l ω := fun ω => by
    simpa using wprod_split A (Nat.zero_le l) hlL ω
  have hQP : Integrable (fun ω => (mulCLM R) (wprod A l (L - l) ω) (wprod A 0 l ω)) μ := by
    simpa [ContinuousLinearMap.mul_apply', ← hsplit] using
      (wprod_integrable_mean hA hind hint hmean 0 L).1
  have hQm : StronglyMeasurable[window A l L] (wprod A l (L - l)) := by
    have := measurable_wprod (A := A) l (L - l)
    rw [show l + (L - l) = L by omega] at this
    exact this.stronglyMeasurable
  have hPm : StronglyMeasurable[window A 0 l] (wprod A 0 l) := (measurable_wprod (A := A) 0 l).stronglyMeasurable.mono
    (by rw [zero_add])
  have hindep : Indep (window A 0 l) (window A l L) μ := indep_window hA hind
    (Set.disjoint_left.2 fun x h1 h2 => by simp only [Set.mem_Ico] at h1 h2; omega)
  have hpull := condExp_bilin_of_stronglyMeasurable_left ((mulCLM R)) hQm hQP hP.1
  have hind_eq := condExp_indep_eq (window_le hA 0 l) (window_le hA l L) hPm hindep
  have hjensen := norm_condExp_le (μ := μ) (m := window A l L) fun ω => (mulCLM R) (wprod A l (L - l) ω) (wprod A 0 l ω)
  have hsmul := condExp_smul (μ := μ) (|lam| ^ L)⁻¹ (fun ω => ‖(mulCLM R) (wprod A l (L - l) ω) (wprod A 0 l ω)‖)
    (window A l L)
  have hpos : 0 < |lam| := abs_pos.2 hlam
  filter_upwards [hpull, hind_eq, hjensen, hsmul] with ω h1 h2 h3 h4
  have hg : gnorm A lam 0 L = (|lam| ^ L)⁻¹ • fun ω => ‖(mulCLM R) (wprod A l (L - l) ω) (wprod A 0 l ω)‖ := by
    funext ω
    rw [Pi.smul_apply, smul_eq_mul, gnorm, ContinuousLinearMap.mul_apply', Nat.sub_zero, hsplit]
  rw [hg, h4]
  simp only [Pi.smul_apply, smul_eq_mul]
  rw [h1, h2, hP.2, ContinuousLinearMap.mul_apply', mul_smul_comm, mul_one, norm_smul, norm_pow,
    Real.norm_eq_abs] at h3
  calc gnorm A lam l L ω = (|lam| ^ L)⁻¹ * (|lam| ^ l * ‖wprod A l (L - l) ω‖) := by
        rw [gnorm, show L = (L - l) + l by omega, pow_add, show L - l + l - l = L - l by omega]
        field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left h3 (by positivity)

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
  have h := measurable_wprod (A := A) l (m - l)
  rw [show l + (m - l) = m by omega] at h
  let := window A a m
  exact ((h.mono (window_mono hal le_rfl) le_rfl).norm).const_mul _

/-- **Doob over intervals for independent products.** Let `A_j` be independent, integrable random elements of a
Banach algebra with `E A_j = λ 1`, `λ ≠ 0`, and `g(l,m) = |λ|^-(m-l) ||A_(m-1)...A_l||`. Then
`E sup_(l <= m <= L) g(l,m)² <= 16 E g(0,L)²`. Init-suffix item 2 of `docs/research/hdepth_one_step.md` at `p = 2`,
with `A_j` the moving-frame block maps `Ã_j` (`NORMALIZED_STREAM_TRANSPORT`, the supremum over intervals);
the independence of the `Ã_j` (item 1) is the hypothesis `iIndepFun`. -/
theorem lintegral_sup_interval_sq_le_of_iIndep (hA : ∀ j, Measurable (A j)) (hind : iIndepFun A μ)
    (hint : ∀ j, Integrable (A j) μ) (hlam : lam ≠ 0) (hmean : ∀ j, μ[A j] = lam • (1 : R)) (L : ℕ) :
    ∫⁻ ω, ⨆ l, ⨆ m, ⨆ (_ : l ≤ m ∧ m ≤ L), ENNReal.ofReal (gnorm A lam l m ω ^ 2) ∂μ ≤
      16 * ∫⁻ ω, ENNReal.ofReal (gnorm A lam 0 L ω ^ 2) ∂μ := by
  by_cases hfin : ∫⁻ ω, ENNReal.ofReal (gnorm A lam 0 L ω ^ 2) ∂μ = ⊤
  · rw [hfin, ENNReal.mul_top (by norm_num)]
    exact le_top
  have hgi := gnorm_integrable (μ := μ) hA hind hint hmean
  have hY : Integrable (runMax (fun l => gnorm A lam l L) L) μ := by
    refine (integrable_finsetSum (Finset.range (L + 1)) fun l _ => hgi l L).mono'
      ((Finset.measurable_range_sup'' fun l hl =>
        (measurable_gnorm (Nat.zero_le l) hl).mono (window_le hA 0 L) le_rfl).aestronglyMeasurable)
      (ae_of_all _ fun ω => ?_)
    obtain ⟨k, hk, hMk⟩ := Finset.exists_mem_eq_sup' Finset.nonempty_range_add_one fun l => gnorm A lam l L ω
    have hg0 : ∀ l, 0 ≤ gnorm A lam l L ω := fun l => by unfold gnorm; positivity
    rw [Real.norm_of_nonneg ((hg0 0).trans (le_runMax (fun l => gnorm A lam l L) (Nat.zero_le L) ω)),
      show runMax (fun l => gnorm A lam l L) L ω = gnorm A lam k L ω from hMk]
    exact Finset.single_le_sum (f := fun l => gnorm A lam l L ω) (fun l _ => hg0 l) hk
  refine lintegral_sup_interval_sq_le (𝓕 := prefixFiltration hA) (𝓖 := suffixFiltration hA L)
    (fun l m ω => by unfold gnorm; positivity)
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
  · have hm := ((measurable_gnorm (A := A) (lam := lam) le_rfl (Nat.zero_le L)).mono (window_le hA 0 L)
      le_rfl).aestronglyMeasurable (μ := μ)
    refine (memLp_two_iff_integrable_sq hm).2 ⟨(hm.pow 2), ?_⟩
    exact (hasFiniteIntegral_iff_ofReal (ae_of_all _ fun ω => sq_nonneg _)).2 (lt_top_iff_ne_top.2 hfin)

end TensorEngine.StreamTransport
