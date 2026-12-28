/- Keep all opposite uses in the Yang normal equations. Projecting onto a retained basis too
   early can introduce reads that the refocusing trees do not have. -/
import TensorEngine.Proofs.DyckTracking.Hat
import TensorEngine.Proofs.DyckTracking.ShiftBox

open MeasureTheory ProbabilityTheory Finset Real
open scoped Matrix

noncomputable section

namespace TensorEngine.DyckTracking.AllRoots

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} (U : Usage C M 0) (n : PosProfile C)

/-- The normal equations on all earlier opposite uses, with the edge ratio included. -/
def Normal (K k : ℕ) (b : ℕ → ℝ) : Prop :=
  ∀ t ∈ U.partners k,
    ∑ r ∈ U.partners k, b r * ∫ ξ, xAt U n K t ξ * xAt U n K r ξ ∂stdPi K =
      U.edgeRatio k n * ∫ ξ, hatAt U n K t ξ * xAt U n K k ξ ∂stdPi K

/-- Weight from the hat at t to the input of k. -/
def incoming (k t : ℕ) : ℝ := ∑ j ∈ U.reads k, U.pathWeight n t j

/-- The responses at an output and at an input, respectively, to a simultaneous shift. -/
def outCost (j : ℕ) (v : Row K) : ℝ :=
  ∑ t : Fin K, U.pathWeight n t j * |hatAt U n K t v|

def inCost (k : ℕ) (v : Row K) : ℝ := ∑ t : Fin K, incoming U n k t * |hatAt U n K t v|

variable {U n}

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma weight_nonneg (j t : ℕ) : 0 ≤ U.pathWeight n t j := by
  rw [← pathW_transfer]
  exact pathW_nonneg fun _ _ _ => transfer_nonneg _ _ _ _

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma incoming_nonneg (k t : ℕ) : 0 ≤ incoming U n k t :=
  sum_nonneg fun _ _ => weight_nonneg _ _

omit [Fintype C] [Nonempty C] in
lemma outCost_nonneg (k : ℕ) (v : Row K) : 0 ≤ outCost U n k v :=
  sum_nonneg fun _ _ => mul_nonneg (weight_nonneg _ _) (abs_nonneg _)

omit [Fintype C] [Nonempty C] in
lemma inCost_nonneg (k : ℕ) (v : Row K) : 0 ≤ inCost U n k v :=
  sum_nonneg fun _ _ => mul_nonneg (incoming_nonneg _ _) (abs_nonneg _)

omit [Fintype C] [Nonempty C] in
lemma inCost_eq (k : ℕ) (v : Row K) : inCost U n k v = ∑ j ∈ U.reads k, outCost U n j v := by
  simp only [inCost, incoming, sum_mul, outCost]
  rw [sum_comm]

omit [Fintype C] [Nonempty C] in
lemma outCost_eq (hk : k < K) (v : Row K) :
    outCost U n k v = |hatAt U n K k v| +
      ∑ r ∈ U.partners k, U.refocusSum n k r * inCost U n r v := by
  have he (t : Fin K) : (if k = t.val then (1 : ℝ) else 0) =
      if t = ⟨k, hk⟩ then 1 else 0 := by simp [Fin.ext_iff, eq_comm]
  unfold outCost
  simp_rw [U.pathWeight_rec n _ k, he, add_mul, sum_add_distrib, ite_mul, one_mul, zero_mul,
    sum_ite_eq', mem_univ, ite_true, sum_mul]
  congr 1
  rw [sum_comm]
  refine sum_congr rfl fun r _ => ?_
  rw [inCost, mul_sum]
  exact sum_congr rfl fun t _ => mul_assoc _ _ _

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma close {r : ℕ} (hr : r ∈ U.partners k) :
    U.edgeRatio k n * incoming U n k r = U.refocusSum n k r := by
  rw [incoming, ← sum_derivation]
  exact (sum_refocusing U (U.mem_partners.mp hr) n).symm

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma incoming_zero {r : ℕ} (hr : k ≤ r) : incoming U n k r = 0 := by
  rw [incoming, ← sum_derivation]
  exact sum_eq_zero fun D _ => absurd D.lt (not_lt.mpr hr)

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma sum_partners (f : ℕ → ℝ) :
    ∑ t : oppIdx U.skeleton.mat U.skeleton.tr k, f t.1 = ∑ t ∈ U.partners k, f t := by
  refine sum_bij (fun t _ => t.1.val) (fun t _ => U.mem_partners.mpr ⟨t.1.isLt, t.2⟩)
    (fun _ _ _ _ e => Subtype.ext (Fin.ext e)) ?_ (fun _ _ => rfl)
  intro r hr
  obtain ⟨hlt, he⟩ := U.mem_partners.mp hr
  exact ⟨⟨⟨r, hlt⟩, he⟩, mem_univ _, rfl⟩

section Step

variable (h : FreeReusable U K)
include h

/-- Any solution gives the moving-centre row; no inverse of a singular covariance is used. -/
lemma Normal.row_ae (hk : k < K) {b : ℕ → ℝ} (hb : Normal U n K k b) :
    ∀ᵐ ξ ∂stdPi K, rowAt U n K ξ ⟨k, hk⟩ = hatAt U n K k ξ + ∑ r ∈ U.partners k, b r * xAt U n K r ξ := by
  have hm := measurable_clippedFrozen (p := moving U n) h.borel
  have ht := polyClass (mat := U.skeleton.mat) (tr := U.skeleton.tr) (σ := (moving U n).σ)
    (θ := (moving U n).γ) hm (polynomial_clippedFrozen (h.growth n))
  have hs := (dot_normal hm ht (fun _ _ => gamma_cls (n := n)) (⟨k, hk⟩ : Fin K)).1
    (fun t => b t.1) (by
      funext t
      simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, Pi.smul_apply, smul_eq_mul, Fin.val_mk]
      rw [zHat_clip le_rfl (t.1.isLt.trans hk), xRow_clip le_rfl hk]
      refine Eq.trans ?_ (hb t.1 (U.mem_partners.mpr ⟨t.1.isLt, t.2⟩))
      rw [← sum_partners]
      exact sum_congr rfl fun r _ => by
        rw [mul_comm, xRow_clip le_rfl (t.1.isLt.trans hk), xRow_clip le_rfl (r.1.isLt.trans hk)])
  filter_upwards [hs] with ξ hξ
  simp only [zRow_clip (K := K) le_rfl, zHat_clip (K := K) le_rfl hk] at hξ
  rw [← sum_partners, add_comm, ← sub_eq_iff_eq_add]
  exact hξ.trans (sum_congr rfl fun r _ => by rw [xRow_clip le_rfl (r.1.isLt.trans hk)])

lemma Normal.row (hk : k < K) {b : ℕ → ℝ} (hb : Normal U n K k b)
    (hx : ∀ j < k, Continuous (xAt U n K j)) (ξ : Row K) :
    rowAt U n K ξ ⟨k, hk⟩ = hatAt U n K k ξ + ∑ r ∈ U.partners k, b r * xAt U n K r ξ := by
  have : (gaussianReal 0 1).IsOpenPosMeasure :=
    ⟨fun S ho hn hz => ho.measure_ne_zero volume hn (gaussianReal_absolutelyContinuous' 0 one_ne_zero hz)⟩
  have : (stdPi K).IsOpenPosMeasure := by
    unfold stdPi
    infer_instance
  have hh : Continuous (hatAt U n K k) :=
    continuous_finsetSum _ fun i _ => continuous_const.mul (continuous_apply i)
  obtain ⟨a, ha, -⟩ := row_normal h (n := n) le_rfl hk
  have hc : Continuous (fun x => rowAt U n K x ⟨k, hk⟩) := by
    simp_rw [ha]
    exact hh.add (continuous_finsetSum _ fun t _ => continuous_const.mul (hx _ t.1.isLt))
  have he : (fun x => rowAt U n K x ⟨k, hk⟩) =ᵐ[stdPi K]
      fun x => hatAt U n K k x + ∑ r ∈ U.partners k, b r * xAt U n K r x := hb.row_ae h hk
  exact congrFun (Measure.eq_of_ae_eq he hc (hh.add
    (continuous_finsetSum _ fun r hr => continuous_const.mul (hx _ (U.mem_partners.mp hr).1)))) ξ

/-- Multiply a representation on the innovation space by each opposite Cholesky row. -/
lemma normal_of_shift (hk : k < K) (a : Fin K → ℝ)
    (ha : ∀ j : Fin K, k ≤ j.val → a j = 0)
    (he : ∀ d : Row K, (∫ x, xAt U n K k x * (d ⬝ᵥ x) ∂stdPi K) =
      ∑ j : Fin K, a j * (hatMat U n K j ⬝ᵥ d)) :
    Normal U n K k (fun j => U.edgeRatio k n * eg a j) := by
  intro t ht
  have htk := U.mem_partners.mp ht
  let i : Fin K := ⟨t, htk.1.trans hk⟩
  let S := hatMat U n K * (hatMat U n K)ᵀ
  have hv : (∫ ξ, hatAt U n K t ξ * xAt U n K k ξ ∂stdPi K) =
      ∑ j : Fin K, a j * S j i := by
    refine Eq.trans ?_ (he (hatMat U n K i))
    exact integral_congr_ae (ae_of_all _ fun x => mul_comm _ _)
  rw [hv]
  simp only [mul_assoc, ← mul_sum]
  congr 1
  have he' : ∑ j : Fin K, a j * S j i = ∑ j ∈ range K, eg a j * eg (fun l => S l i) j := by
    rw [← Fin.sum_univ_eq_sum_range (fun j => eg a j * eg (fun l => S l i) j)]
    exact sum_congr rfl fun j _ => by rw [GenX.eg_fin _ j.isLt, GenX.eg_fin _ j.isLt]
  rw [he', ← sum_subset (s₁ := U.partners k) (s₂ := range K)
    (fun _ hr => mem_range.mpr ((U.mem_partners.mp hr).1.trans hk)) (f := fun j => eg a j * eg (fun l => S l i) j)
    (fun j hj hnj => by
      have hjK := mem_range.mp hj
      rw [GenX.eg_fin _ hjK, GenX.eg_fin _ hjK]
      by_cases hjk : j < k
      · have hn : cls U.skeleton.mat U.skeleton.tr j ≠ cls U.skeleton.mat U.skeleton.tr i :=
          fun e => hnj (U.mem_partners.mpr ⟨hjk, e.trans htk.2⟩)
        rw [show S ⟨j, hjK⟩ i = 0 from hatCov_eq_zero hn, mul_zero]
      · rw [ha _ (not_lt.mp hjk), zero_mul])]
  refine sum_congr rfl fun r hr => ?_
  have hro := U.mem_partners.mp hr
  have hrK := hro.1.trans hk
  rw [GenX.eg_fin (fun l => S l i) hrK]
  have hcov : S ⟨r, hrK⟩ i = ∫ ξ, xAt U n K r ξ * xAt U n K t ξ ∂stdPi K :=
    hatCov_eq h le_rfl (hro.2.trans htk.2.symm)
  rw [hcov]
  exact congrArg _ (integral_congr_ae (ae_of_all _ fun _ => mul_comm _ _))

/-- The path estimate gives a single solution bounded coordinatewise on the *original* usage. -/
lemma solve (hk : k < K) (hm : Measurable (xAt U n K k)) (hg : PolyBounded (xAt U n K k))
    {A : ℝ} (hA : 0 ≤ A) (p : ℕ) (hd : ∀ x y, |xAt U n K k x - xAt U n K k y| ≤
      A * (1 + ‖x‖ + ‖y‖) ^ p * inCost U n k (x - y)) :
    ∃ b, Normal U n K k b ∧ ∀ r ∈ U.partners k, |b r| ≤ A * ShiftBox.cost K p * U.refocusSum n k r := by
  obtain ⟨a, ha, he⟩ := ShiftBox.gaussian hm hg hA p (hatMat U n K)
    (fun t => incoming U n k t) (fun _ => incoming_nonneg _ _) hd
  refine ⟨_, normal_of_shift h hk a (fun j hj => ?_) he, fun r hr => ?_⟩
  · have := ha j
    rw [incoming_zero hj, mul_zero] at this
    exact abs_nonpos_iff.mp this
  · rw [GenX.eg_fin _ ((U.mem_partners.mp hr).1.trans hk), abs_mul, abs_of_pos (U.edgeRatio_pos k n), ← close hr]
    rw [mul_left_comm (A * ShiftBox.cost K p)]
    exact mul_le_mul_of_nonneg_left (ha _) (U.edgeRatio_pos k n).le

end Step

end TensorEngine.DyckTracking.AllRoots
