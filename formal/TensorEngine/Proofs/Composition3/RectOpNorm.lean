/- Round 3, area Steps: the operator norm of a RECTANGULAR p × m Gaussian matrix, and the rule's spectral gain as an
   upper bound for every input change with high probability.

   Generalises the square argument of `Programs/Stability/{Net,Reduce,Tail,OpNorm}.lean` (imported, not edited):
   (1/4)-nets of the unit balls of ℝ^p and ℝ^m (≤ 9^p and 9^m points, `Stab.exists_net`); if uᵀ W v ≤ t on the
   net pairs then ‖W‖ ≤ t / (1 − 2/4) (`rect_opNorm_of_net`, deterministic); each uᵀ W v is N(0, |u|²|v|²)
   (`Stab.map_sum_gaussian`) with tail e^{−t²/2} (`Stab.gaussian_tail`); t = 4 √(m + p) and a union bound give
   P(‖W‖² > 64 (m + p)) ≤ (9 e^{−8})^{m+p}. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Push
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Stability.Net
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine
namespace Comp3

open Programs

variable {m p : ℕ}

/-- A p × m matrix as a continuous linear map ℝ^m → ℝ^p. -/
def rectCLM (A : Fin p → Fin m → ℝ) : EuclideanSpace ℝ (Fin m) →L[ℝ] EuclideanSpace ℝ (Fin p) :=
  LinearMap.toContinuousLinearMap
    { toFun := fun v => WithLp.toLp 2 (fun i => ∑ j, A i j * v j)
      map_add' := fun v w => by
        ext i
        simp [mul_add, sum_add_distrib]
      map_smul' := fun c v => by
        ext i
        simp [mul_sum, mul_left_comm] }

lemma rectCLM_apply (A : Fin p → Fin m → ℝ) (v : EuclideanSpace ℝ (Fin m)) (i : Fin p) :
    rectCLM A v i = ∑ j, A i j * v j := rfl

lemma inner_rectCLM (A : Fin p → Fin m → ℝ) (u : EuclideanSpace ℝ (Fin p)) (v : EuclideanSpace ℝ (Fin m)) :
    inner ℝ u (rectCLM A v) = ∑ i, ∑ j, u i * A i j * v j := by
  rw [PiLp.inner_apply]
  refine sum_congr rfl fun i _ => ?_
  rw [rectCLM_apply, real_inner_eq_re_inner, RCLike.inner_apply, conj_trivial, RCLike.re_to_real, sum_mul]
  refine sum_congr rfl fun j _ => ?_
  ring

/-- Operator norm of a rectangular matrix from its bilinear form on two ε-nets: |A v|² ≤ (t / (1 − 2ε))² |v|². -/
lemma rect_opNorm_of_net (A : Fin p → Fin m → ℝ) {ε t : ℝ} (hε0 : 0 ≤ ε) (hε : 2 * ε < 1) (ht : 0 ≤ t)
    (Np : Finset (EuclideanSpace ℝ (Fin p))) (hNp1 : ∀ x ∈ Np, ‖x‖ ≤ 1)
    (hcovp : ∀ x : EuclideanSpace ℝ (Fin p), ‖x‖ ≤ 1 → ∃ y ∈ Np, ‖x - y‖ ≤ ε)
    (Nm : Finset (EuclideanSpace ℝ (Fin m)))
    (hcovm : ∀ x : EuclideanSpace ℝ (Fin m), ‖x‖ ≤ 1 → ∃ y ∈ Nm, ‖x - y‖ ≤ ε)
    (hA : ∀ u ∈ Np, ∀ v ∈ Nm, ∑ i, ∑ j, u i * A i j * v j ≤ t) :
    ∀ v : Fin m → ℝ, ∑ i, (∑ j, A i j * v j) ^ 2 ≤ (t / (1 - 2 * ε)) ^ 2 * ∑ j, v j ^ 2 := by
  set T := rectCLM A
  have hunit : ∀ v : EuclideanSpace ℝ (Fin m), ‖v‖ = 1 → ‖T v‖ ≤ t + 2 * ε * ‖T‖ := by
    intro v hv
    by_cases hw : T v = 0
    · rw [hw, norm_zero]
      have := norm_nonneg T
      positivity
    set u : EuclideanSpace ℝ (Fin p) := ‖T v‖⁻¹ • T v with hu_def
    have hTv : 0 < ‖T v‖ := norm_pos_iff.2 hw
    have hu : ‖u‖ = 1 := by
      rw [hu_def, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hTv.ne']
    have huT : inner ℝ u (T v) = ‖T v‖ := by
      rw [hu_def, real_inner_smul_left, real_inner_self_eq_norm_sq]
      field_simp
    obtain ⟨u0, hu0, hu0d⟩ := hcovp u hu.le
    obtain ⟨v0, hv0, hv0d⟩ := hcovm v hv.le
    have hsplit : inner ℝ u (T v)
        = inner ℝ u0 (T v0) + inner ℝ (u - u0) (T v) + inner ℝ u0 (T (v - v0)) := by
      rw [map_sub, inner_sub_left, inner_sub_right]
      ring
    have h1 : inner ℝ u0 (T v0) ≤ t := by
      rw [inner_rectCLM]
      exact hA u0 hu0 v0 hv0
    have h2 : inner ℝ (u - u0) (T v) ≤ ε * ‖T‖ := by
      refine (real_inner_le_norm _ _).trans ?_
      calc ‖u - u0‖ * ‖T v‖ ≤ ε * (‖T‖ * ‖v‖) :=
            mul_le_mul hu0d (T.le_opNorm v) (norm_nonneg _) hε0
        _ = ε * ‖T‖ := by rw [hv, mul_one]
    have h3 : inner ℝ u0 (T (v - v0)) ≤ ε * ‖T‖ := by
      refine (real_inner_le_norm _ _).trans ?_
      calc ‖u0‖ * ‖T (v - v0)‖ ≤ 1 * (‖T‖ * ε) :=
            mul_le_mul (hNp1 u0 hu0) ((T.le_opNorm _).trans (mul_le_mul_of_nonneg_left hv0d (norm_nonneg _)))
              (norm_nonneg _) zero_le_one
        _ = ε * ‖T‖ := by ring
    linarith
  have hT : ‖T‖ ≤ t + 2 * ε * ‖T‖ :=
    T.opNorm_le_of_unit_norm (by have := norm_nonneg T; positivity) hunit
  have hTC : ‖T‖ ≤ t / (1 - 2 * ε) := by
    rw [le_div_iff₀ (by linarith)]
    linarith
  intro v
  set x : EuclideanSpace ℝ (Fin m) := WithLp.toLp 2 v
  have h := T.le_opNorm x
  have hTx : ‖T x‖ ^ 2 = ∑ i, (∑ j, A i j * v j) ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq]
    rfl
  have hx : ‖x‖ ^ 2 = ∑ j, v j ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq]
  rw [← hTx, ← hx, ← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (h.trans (mul_le_mul_of_nonneg_right hTC (norm_nonneg _))) 2

lemma nine_exp_lt_one : 9 * Real.exp (-8) < 1 := by
  have h : (9 : ℝ) < Real.exp 8 := by
    have := Real.add_one_lt_exp (x := 8) (by norm_num)
    linarith
  rw [Real.exp_neg, ← div_eq_mul_inv, div_lt_one (Real.exp_pos 8)]
  exact h

variable {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]

/-- Tail of uᵀ W v for a matrix of independent N(0, 1) entries: P(uᵀ W v ≥ s) ≤ e^{−s²/2} when |u|²|v|² ≤ 1. -/
lemma rect_bilinear_tail (W : Fin p → Fin m → Ω → ℝ) (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2))
    (hlaw : ∀ i j, HasLaw (W i j) (gaussianReal 0 1)) (u : Fin p → ℝ) (v : Fin m → ℝ)
    (huv : (∑ i, u i ^ 2) * (∑ j, v j ^ 2) ≤ 1) {s : ℝ} (hs : 0 ≤ s) :
    volume {ω | s ≤ ∑ i, ∑ j, u i * W i j ω * v j} ≤ ENNReal.ofReal (Real.exp (-(s ^ 2) / 2)) := by
  set c : Fin p × Fin m → ℝ := fun q => u q.1 * v q.2 with hc_def
  set A : Ω → Fin p × Fin m → ℝ := fun ω q => W q.1 q.2 ω with hA
  have hAm : ∀ q : Fin p × Fin m, AEMeasurable (fun ω => A ω q) := fun q => (hlaw q.1 q.2).aemeasurable
  have hlawA : (volume : Measure Ω).map A = Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1 := by
    refine ((iIndepFun_iff_map_fun_eq_pi_map (f := fun (q : Fin p × Fin m) (ω : Ω) => W q.1 q.2 ω) hAm).mp
      hind).trans ?_
    congr 1; funext q; exact (hlaw q.1 q.2).map_eq
  have hY : ∀ ω, ∑ i, ∑ j, u i * W i j ω * v j = ∑ q, A ω q * c q := by
    intro ω
    rw [Fintype.sum_prod_type]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by simp only [hA, hc_def]; ring
  have hc : ∑ q, c q ^ 2 = (∑ i, u i ^ 2) * (∑ j, v j ^ 2) := by
    rw [Fintype.sum_prod_type, Finset.sum_mul_sum]
    exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by simp only [hc_def]; ring
  have hmeas : Measurable (fun a : Fin p × Fin m → ℝ => ∑ q, a q * c q) := by fun_prop
  have hAae : AEMeasurable A := AEMeasurable.of_eval fun q => hAm q
  calc volume {ω | s ≤ ∑ i, ∑ j, u i * W i j ω * v j}
      = volume (A ⁻¹' ((fun a : Fin p × Fin m → ℝ => ∑ q, a q * c q) ⁻¹' Set.Ici s)) := by
        congr 1; ext ω; simp [hY]
    _ = ((volume : Measure Ω).map A) ((fun a : Fin p × Fin m → ℝ => ∑ q, a q * c q) ⁻¹' Set.Ici s) :=
        (Measure.map_apply_of_aemeasurable hAae (hmeas measurableSet_Ici)).symm
    _ = ((Measure.pi fun _ : Fin p × Fin m => gaussianReal 0 1).map
          (fun a : Fin p × Fin m → ℝ => ∑ q, a q * c q)) (Set.Ici s) := by
        rw [hlawA, Measure.map_apply hmeas measurableSet_Ici]
    _ = gaussianReal 0 (∑ q, c q ^ 2).toNNReal {x | s ≤ x} := by
        rw [Stab.map_sum_gaussian]
        rfl
    _ ≤ _ := Stab.gaussian_tail (by rw [Real.coe_toNNReal _ (by positivity), hc]; exact huv) hs

/-- The operator norm of a p × m matrix of independent N(0, 1) entries: |W u|² ≤ 64 (m + p) |u|² for every u,
    except on an event of probability at most (9 e^{−8})^{m+p}. -/
theorem gaussian_rect_opNorm (W : Fin p → Fin m → Ω → ℝ) (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2))
    (hlaw : ∀ i j, HasLaw (W i j) (gaussianReal 0 1)) :
    volume {ω | ¬ ∀ u : Fin m → ℝ, ∑ i, (∑ j, W i j ω * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2}
      ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (m + p)) := by
  obtain ⟨Np, hNp1, hcovp, hcardp⟩ := Stab.exists_net (n := p) (by norm_num : (0 : ℝ) < 1 / 4)
  obtain ⟨Nm, hNm1, hcovm, hcardm⟩ := Stab.exists_net (n := m) (by norm_num : (0 : ℝ) < 1 / 4)
  set t : ℝ := 4 * Real.sqrt ((m : ℝ) + p) with ht
  have ht0 : 0 ≤ t := by positivity
  have hsub : {ω | ¬ ∀ u : Fin m → ℝ, ∑ i, (∑ j, W i j ω * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2}
      ⊆ ⋃ q ∈ Np ×ˢ Nm, {ω | t ≤ ∑ i, ∑ j, q.1 i * W i j ω * q.2 j} := by
    intro ω hω
    by_contra hcon
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_le] at hcon
    apply hω
    have h := rect_opNorm_of_net (fun i j => W i j ω) (ε := 1 / 4) (t := t) (by norm_num) (by norm_num) ht0
      Np hNp1 hcovp Nm hcovm (fun u hu v hv => (hcon (u, v) (mem_product.2 ⟨hu, hv⟩)).le)
    have h8 : (t / (1 - 2 * (1 / 4))) ^ 2 = 64 * ((m : ℝ) + p) := by
      rw [ht, show (1 : ℝ) - 2 * (1 / 4) = 1 / 2 by norm_num, div_pow, mul_pow,
        Real.sq_sqrt (by positivity)]
      ring
    rwa [h8] at h
  have hnorm : ∀ {k : ℕ} (x : EuclideanSpace ℝ (Fin k)), ‖x‖ ≤ 1 → ∑ i, x i ^ 2 ≤ 1 := by
    intro k x hx
    rw [← EuclideanSpace.real_norm_sq_eq]
    have h0 := norm_nonneg x
    nlinarith
  have h9 : (1 + 2 / (1 / 4 : ℝ)) = 9 := by norm_num
  rw [h9] at hcardp hcardm
  have hexp : Real.exp (-(t ^ 2) / 2) = Real.exp (-8) ^ (m + p) := by
    rw [← Real.exp_nat_mul, ht, mul_pow, Real.sq_sqrt (by positivity)]
    congr 1
    push_cast
    ring
  calc volume {ω | ¬ ∀ u : Fin m → ℝ, ∑ i, (∑ j, W i j ω * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2}
      ≤ volume (⋃ q ∈ Np ×ˢ Nm, {ω | t ≤ ∑ i, ∑ j, q.1 i * W i j ω * q.2 j}) := measure_mono hsub
    _ ≤ ∑ q ∈ Np ×ˢ Nm, volume {ω | t ≤ ∑ i, ∑ j, q.1 i * W i j ω * q.2 j} := measure_biUnion_finset_le _ _
    _ ≤ ∑ q ∈ Np ×ˢ Nm, ENNReal.ofReal (Real.exp (-8) ^ (m + p)) := by
        refine sum_le_sum fun q hq => ?_
        obtain ⟨hq1, hq2⟩ := mem_product.1 hq
        rw [← hexp]
        exact rect_bilinear_tail W hind hlaw (fun i => q.1 i) (fun j => q.2 j)
          (by
            have := mul_le_mul (hnorm _ (hNp1 _ hq1)) (hnorm _ (hNm1 _ hq2)) (sum_nonneg fun _ _ => sq_nonneg _)
              zero_le_one
            linarith) ht0
    _ = ENNReal.ofReal ((Np.card : ℝ) * Nm.card * Real.exp (-8) ^ (m + p)) := by
        rw [sum_const, card_product, nsmul_eq_mul, ENNReal.ofReal_mul (by positivity),
          ENNReal.ofReal_mul (by positivity)]
        simp only [ENNReal.ofReal_natCast, Nat.cast_mul]
    _ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (m + p)) := by
        refine ENNReal.ofReal_le_ofReal ?_
        rw [mul_pow, pow_add (9 : ℝ)]
        have := mul_le_mul hcardp hcardm (Nat.cast_nonneg _) (by positivity)
        rw [mul_comm ((9 : ℝ) ^ p)] at this
        exact mul_le_mul_of_nonneg_right this (by positivity)

/-- The rule's spectral gain as an upper bound for EVERY input change (any dependence on W): the executed
    z = linear k W dx has |z|² ≤ 64 k² (m + p) |dx|², except with probability at most (9 e^{−8})^{m+p}. -/
theorem spectral_gain_whp (k : ℝ) (W : Fin p → Fin m → Ω → ℝ)
    (hind : iIndepFun (fun q : Fin p × Fin m => W q.1 q.2)) (hlaw : ∀ i j, HasLaw (W i j) (gaussianReal 0 1))
    (dx : Fin m → Ω → ℝ) :
    volume {ω | 64 * k ^ 2 * ((m : ℝ) + p) * ∑ j, (dx j ω) ^ 2
        < ∑ i, (Ops.linear k (fun i' j => W i' j ω) (fun j => dx j ω) i) ^ 2}
      ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (m + p)) := by
  refine (measure_mono fun ω hω => ?_).trans (gaussian_rect_opNorm W hind hlaw)
  simp only [Set.mem_setOf_eq] at hω ⊢
  intro hgood
  have h := hgood (fun j => dx j ω)
  have he : ∑ i, (Ops.linear k (fun i' j => W i' j ω) (fun j => dx j ω) i) ^ 2
      = k ^ 2 * ∑ i, (∑ j, W i j ω * dx j ω) ^ 2 := by
    simp only [Ops.linear_apply, mul_pow, ← Finset.sum_mul]
    ring
  rw [he] at hω
  have := mul_le_mul_of_nonneg_left h (sq_nonneg k)
  linarith

end Comp3
end TensorEngine
