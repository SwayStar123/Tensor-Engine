/- Yang's Ẑ / Ż split of the Borel limit row (TP3 ZHat [N:119], ZDot [N:125-131]; gap G5a).

   On ξ ~ N(0, I_K): Ẑ_j = Σ_s L_js ξ_s (`zHat`) is a centred Gaussian vector (`isGaussian_zHat`, `integral_zHat`) with
   Cov(Ẑ_i, Ẑ_j) = [same class] E x_i x_j (`integral_zHat_mul`, the population Cholesky identity), independent across
   classes (`indepFun_zHat`). The regression step reads Ẑ_j = Σ_(t ∈ S) c*_t Ẑ_t + L_jj ξ_j (`zHat_rec`) and
   Z_j = Σ_(t ∈ S) c*_t Z_t + Σ_(t ∈ O) d*_t x_t + L_jj ξ_j (`zRow_rec`), so Ż_j = Z_j − Ẑ_j satisfies
   Ż_j = Σ_(t ∈ S) c*_t Ż_t + Σ_(t ∈ O) d*_t x_t (`dotL_rec`) and lies in the span of the earlier inputs of the
   opposite class (`dotL_mem_oppSpan`). Functions of ξ in L² carry B(f, g) = E[f g] (`l2Fun`, `l2B`). -/
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow
import TensorEngine.Proofs.Programs.Measurable.IdentifyChol
import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.Gaussian.Basic

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs
open TensorEngine.Programs.GenX (restrRow oppClass_eq_of_cls)

/-! ### L² functions of a standard Gaussian row -/

/-- The square-integrable functions of ξ ~ N(0, I_K). -/
def l2Fun (K : ℕ) : Submodule ℝ ((Fin K → ℝ) → ℝ) where
  carrier := {f | MemLp f 2 (stdPi K)}
  add_mem' := MemLp.add
  zero_mem' := MemLp.zero
  smul_mem' := fun c _ hf => hf.const_smul c

lemma memLp_l2Fun {K : ℕ} (f : l2Fun K) : MemLp (f : (Fin K → ℝ) → ℝ) 2 (stdPi K) := f.2

/-- B(f, g) = E[f(ξ) g(ξ)]. -/
def l2B (K : ℕ) : l2Fun K →ₗ[ℝ] l2Fun K →ₗ[ℝ] ℝ :=
  LinearMap.mk₂ ℝ (fun f g => ∫ ξ, (f : (Fin K → ℝ) → ℝ) ξ * (g : (Fin K → ℝ) → ℝ) ξ ∂(stdPi K))
    (fun f₁ f₂ g => by
      simp only [Submodule.coe_add, Pi.add_apply, add_mul]
      exact integral_add ((memLp_l2Fun f₁).integrable_mul (memLp_l2Fun g))
        ((memLp_l2Fun f₂).integrable_mul (memLp_l2Fun g)))
    (fun c f g => by
      simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, mul_assoc]
      exact integral_const_mul c _)
    (fun f g₁ g₂ => by
      simp only [Submodule.coe_add, Pi.add_apply, mul_add]
      exact integral_add ((memLp_l2Fun f).integrable_mul (memLp_l2Fun g₁))
        ((memLp_l2Fun f).integrable_mul (memLp_l2Fun g₂)))
    (fun c f g => by
      simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul]
      rw [← integral_const_mul]
      exact integral_congr_ae (ae_of_all _ fun ξ => by ring))

lemma l2B_apply {K : ℕ} (f g : l2Fun K) :
    l2B K f g = ∫ ξ, (f : (Fin K → ℝ) → ℝ) ξ * (g : (Fin K → ℝ) → ℝ) ξ ∂(stdPi K) := rfl

lemma l2B_symm {K : ℕ} (f g : l2Fun K) : l2B K f g = l2B K g f := by
  simp only [l2B_apply, mul_comm]

/-- Every member of the span of generators B-orthogonal to g is B-orthogonal to g. -/
lemma l2B_eq_zero_of_mem_span {K : ℕ} {s : Set (l2Fun K)} {f g : l2Fun K} (hf : f ∈ Submodule.span ℝ s)
    (h : ∀ x ∈ s, l2B K x g = 0) : l2B K f g = 0 :=
  (Submodule.span_le (p := LinearMap.ker ((l2B K).flip g)).2 fun x hx => h x hx) hf

/-- The coordinate ξ_s in L². -/
def coordL {K : ℕ} (s : Fin K) : l2Fun K := ⟨fun ξ => ξ s, memLp_coord s⟩

/-! ### Ẑ: a centred Gaussian vector with Yang's covariance, independent across classes -/

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

lemma zHat_eq_mv (K : ℕ) (ξ : Fin K → ℝ) (j : Fin K) :
    zHat mat tr σ φ K j ξ = mv (fun a s : Fin K => cholStar mat tr σ φ K a s) ξ j := rfl

variable (mat tr σ φ) in
/-- Ẑ_j as an element of L². -/
def hatL (K j : ℕ) : l2Fun K :=
  ⟨zHat mat tr σ φ K j, memLp_finsetSum _ fun s _ => (memLp_coord s).const_mul _⟩

lemma hatL_eq_sum (K j : ℕ) : hatL mat tr σ φ K j = ∑ s : Fin K, cholStar mat tr σ φ K j s • coordL s := by
  apply Subtype.ext
  funext ξ
  simp [hatL, zHat, coordL]

/-- Ẑ is centred. -/
lemma integral_zHat (K j : ℕ) : ∫ ξ, zHat mat tr σ φ K j ξ ∂(stdPi K) = 0 := by
  unfold zHat
  rw [integral_finsetSum (μ := stdPi K) _ fun s _ => ((memLp_coord s).integrable one_le_two).const_mul _]
  exact sum_eq_zero fun s _ => by rw [integral_const_mul, integral_coord, mul_zero]

/-- The law of Ẑ is Gaussian. -/
theorem isGaussian_zHat (K : ℕ) : IsGaussian ((stdPi K).map fun ξ (j : Fin K) => zHat mat tr σ φ K j ξ) := by
  have : IsGaussian (stdPi K) := GaussianCond.isGaussian_pi _
  have e : (fun ξ (j : Fin K) => zHat mat tr σ φ K j ξ) = LinearMap.toContinuousLinearMap
      (Matrix.mulVecLin (Matrix.of fun j s : Fin K => cholStar mat tr σ φ K j s)) := by
    funext ξ j
    simp [zHat, Matrix.mulVec, dotProduct]
  rw [e]
  infer_instance

variable (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))
include hφm hφ

/-- **Yang's covariance of Ẑ** (TP3 ZHat [N:119]): Cov(Ẑ_i, Ẑ_j) = [same class] E x_i x_j. -/
theorem integral_zHat_mul {K : ℕ} (i j : Fin K) :
    ∫ ξ, zHat mat tr σ φ K i ξ * zHat mat tr σ φ K j ξ ∂(stdPi K)
      = if cls mat tr i = cls mat tr j then ∫ ξ, xRow mat tr σ φ K i ξ * xRow mat tr σ φ K j ξ ∂(stdPi K) else 0 := by
  simp_rw [zHat_eq_mv]
  rw [integral_mv_mul]
  split_ifs with hc
  · rw [sum_cholRec_popGram (fun a => (polyClass hφm hφ).memLp_inp hφm a) j.isLt hc,
      popGram_eq_integral hφm le_rfl i.isLt.le j.isLt.le]
  · exact cholRec_inner_ne (cls mat tr) _ hc

omit hφm hφ in
/-- **Ẑ is independent across classes**: the class-w coordinates read only the ξ_s of class w. -/
theorem indepFun_zHat (K : ℕ) (w : Fin (2 * M)) :
    IndepFun (fun ξ (j : Fin K) => if cls mat tr j = w then zHat mat tr σ φ K j ξ else 0)
      (fun ξ (j : Fin K) => if cls mat tr j = w then 0 else zHat mat tr σ φ K j ξ) (stdPi K) := by
  classical
  set S : Finset (Fin K) := univ.filter fun s => cls mat tr s = w
  set T : Finset (Fin K) := univ.filter fun s => cls mat tr s ≠ w
  have hST : Disjoint S T := disjoint_filter.2 fun s _ h1 h2 => h2 h1
  have hI : iIndepFun (fun i (ξ : Fin K → ℝ) => ξ i) (stdPi K) := iIndepFun_pi (X := fun _ x => x) fun _ =>
    aemeasurable_id
  have hsub (P : Fin K → Prop) [DecidablePred P] (j : Fin K) (ξ : Fin K → ℝ)
      (hP : ∀ s : Fin K, cls mat tr s = cls mat tr j → P s) :
      zHat mat tr σ φ K j ξ = ∑ s : (univ.filter P : Finset (Fin K)), cholStar mat tr σ φ K j s * ξ s := by
    rw [zHat, sum_coe_sort (univ.filter P) (fun s => cholStar mat tr σ φ K j s * ξ s), sum_filter]
    refine sum_congr rfl fun s _ => ?_
    by_cases hs : P s
    · rw [ite_eq_left hs]
    · rw [ite_eq_right hs, cholStar_of_ne (fun h => hs (hP s h)), zero_mul]
  have e1 : (fun ξ (j : Fin K) => if cls mat tr j = w then zHat mat tr σ φ K j ξ else 0)
      = (fun y (j : Fin K) => if cls mat tr j = w then ∑ s : S, cholStar mat tr σ φ K j s * y s else 0) ∘ fun ξ (i : S) => ξ i := by
    funext ξ j
    simp only [Function.comp_apply]
    split_ifs with hj
    · exact hsub _ j ξ fun s hs => hs.trans hj
    · rfl
  have e2 : (fun ξ (j : Fin K) => if cls mat tr j = w then 0 else zHat mat tr σ φ K j ξ)
      = (fun y (j : Fin K) => if cls mat tr j = w then 0 else ∑ s : T, cholStar mat tr σ φ K j s * y s) ∘ fun ξ (i : T) => ξ i := by
    funext ξ j
    simp only [Function.comp_apply]
    split_ifs with hj
    · rfl
    · exact hsub _ j ξ fun s hs => hs.trans_ne hj
  rw [e1, e2]
  exact (hI.indepFun_finset S T hST fun i => measurable_pi_apply i).comp
    (measurable_pi_iff.2 fun j => Measurable.ite (MeasurableSet.const _) (by fun_prop) measurable_const)
    (measurable_pi_iff.2 fun j => Measurable.ite (MeasurableSet.const _) measurable_const (by fun_prop))

/-! ### The regression step on the limit row -/

/-- A Borel polynomially bounded function of the limit row is in L²(N(0, I_K)). -/
lemma memLp_comp_zRow {K : ℕ} {f : (Fin K → ℝ) → ℝ} (hf : Measurable f) (hfb : PolyBounded f) :
    MemLp (fun ξ => f (zRow mat tr σ φ K ξ)) 2 (stdPi K) := by
  have h : MemLp f 2 (limLaw mat tr σ φ K) := (memLp_two_iff_integrable_sq hf.aestronglyMeasurable).2
    ((polyClass hφm hφ).integrable (hf.pow_const 2) (by simpa only [sq] using hfb.mul hfb))
  rw [limLaw_eq_map_zRow hφm K] at h
  exact (memLp_map_measure_iff h.aestronglyMeasurable (measurable_zRow hφm K).aemeasurable).1 h

variable (mat tr σ) in
/-- The input x_a in L². -/
def xL (K a : ℕ) : l2Fun K :=
  ⟨xRow mat tr σ φ K a, memLp_comp_zRow hφm hφ (measurable_inp hφm K a) (polyBounded_inp hφ a)⟩

lemma coe_xL (K a : ℕ) : (xL mat tr σ hφm hφ K a : (Fin K → ℝ) → ℝ) = xRow mat tr σ φ K a := rfl

lemma l2B_xL (K a b : ℕ) : l2B K (xL mat tr σ hφm hφ K a) (xL mat tr σ hφm hφ K b)
    = ∫ ξ, xRow mat tr σ φ K a ξ * xRow mat tr σ φ K b ξ ∂(stdPi K) := rfl

variable (mat tr σ) in
/-- The G-var Z_j in L². -/
def zL (K j : ℕ) : l2Fun K :=
  ⟨fun ξ => eg (zRow mat tr σ φ K ξ) j, memLp_comp_zRow hφm hφ (measurable_eg K j) (polyBounded_eg j)⟩

variable (mat tr σ) in
/-- Ż_j = Z_j − Ẑ_j in L². -/
abbrev dotL (K j : ℕ) : l2Fun K := zL mat tr σ hφm hφ K j - hatL mat tr σ φ K j

variable (mat tr σ) in
/-- The span of the inputs of the earlier uses of the class opposite to k. -/
def oppSpan (K k : ℕ) : Submodule ℝ (l2Fun K) :=
  Submodule.span ℝ (Set.range fun t : oppIdx mat tr k => xL mat tr σ hφm hφ K t)

lemma memLp_inp_limLaw (k a : ℕ) : MemLp (inp σ φ k a) 2 (limLaw mat tr σ φ k) :=
  (polyClass hφm hφ).memLp_inp hφm a

omit hφm hφ in
lemma eg_restrRow {k K t : ℕ} (h : k ≤ K) (ht : t < k) (v : Fin K → ℝ) : eg (restrRow h v) t = eg v t := by
  simp only [eg, dite_eq_left ht, dite_eq_left (ht.trans_le h)]
  rfl

/-- Ẑ_j = Σ_(t ∈ S) c*_t Ẑ_t + L_jj ξ_j. -/
lemma zHat_rec {K j : ℕ} (hj : j < K) (ξ : Fin K → ℝ) :
    zHat mat tr σ φ K j ξ = ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ j) (cls mat tr j),
      cStar mat tr σ φ (limLaw mat tr σ φ j) t * zHat mat tr σ φ K t ξ + cholStar mat tr σ φ K j j * eg ξ j := by
  set S := retained mat tr σ φ (limLaw mat tr σ φ j) (cls mat tr j)
  set C := cStar mat tr σ φ (limLaw mat tr σ φ j)
  have hS (t : ℕ) (ht : t ∈ S) : t < j := (mem_retained_iff.1 ht).1
  have hcol (s : Fin K) : cholStar mat tr σ φ K j s
      = ∑ t ∈ S, C t * cholStar mat tr σ φ K t s + if (s : ℕ) = j then cholStar mat tr σ φ K j j else 0 := by
    rcases lt_trichotomy (s : ℕ) j with hs | hs | hs
    · rw [ite_eq_right hs.ne, add_zero, ← cholRec_stage hφm hj.le le_rfl,
        cholRec_eq_sum_cStar (memLp_inp_limLaw hφm hφ j) hs]
      exact sum_congr rfl fun t ht => by rw [cholRec_stage hφm hj.le (hS t ht).le]
    · rw [ite_eq_left hs, sum_eq_zero fun t ht => by rw [cholStar_gt (hs ▸ hS t ht), mul_zero], zero_add, hs]
    · rw [ite_eq_right hs.ne', add_zero, cholStar_gt hs]
      exact (sum_eq_zero fun t ht => by rw [cholStar_gt ((hS t ht).trans hs), mul_zero]).symm
  have hξ : ∑ s : Fin K, (if (s : ℕ) = j then cholStar mat tr σ φ K j j else 0) * ξ s
      = cholStar mat tr σ φ K j j * eg ξ j := by
    rw [sum_eq_single ⟨j, hj⟩ (fun s _ hs => by rw [ite_eq_right (fun h => hs (Fin.ext h)), zero_mul])
      (by simp), ite_eq_left rfl, eg, dite_eq_left hj]
  unfold zHat
  simp_rw [hcol, add_mul, sum_add_distrib, hξ, sum_mul, mul_assoc]
  rw [sum_comm]
  simp_rw [← mul_sum]

/-- Z_j = Σ_(t ∈ S) c*_t Z_t + Σ_(t ∈ O) d*_t x_t + L_jj ξ_j. -/
lemma zRow_rec {K j : ℕ} (hj : j < K) (ξ : Fin K → ℝ) :
    eg (zRow mat tr σ φ K ξ) j = ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ j) (cls mat tr j),
        cStar mat tr σ φ (limLaw mat tr σ φ j) t * eg (zRow mat tr σ φ K ξ) t
      + ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ j) (oppClass mat tr j),
        dStar mat tr σ φ (limLaw mat tr σ φ j) t * xRow mat tr σ φ K t ξ
      + cholStar mat tr σ φ K j j * eg ξ j := by
  have hq : √(qStar mat tr σ φ (limLaw mat tr σ φ j)) = cholStar mat tr σ φ K j j := by
    rw [qStar_eq_cholRec_sq (memLp_inp_limLaw hφm hφ j), Real.sqrt_sq (by rw [cholRec_diag]; positivity),
      cholRec_stage hφm hj.le le_rfl]
  rw [eg, dite_eq_left hj, zRow_apply]
  dsimp only
  rw [meanStar, hq, eg, dite_eq_left hj]
  congr 2
  · exact sum_congr rfl fun t ht => by rw [eg_restrRow _ (mem_retained_iff.1 ht).1]
  · exact sum_congr rfl fun t ht => by rw [← inp_restrRow _ (mem_retained_iff.1 ht).1.le]

/-- Ż_j = Σ_(t ∈ S) c*_t Ż_t + Σ_(t ∈ O) d*_t x_t. -/
lemma dotL_rec {K j : ℕ} (hj : j < K) :
    dotL mat tr σ hφm hφ K j = ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ j) (cls mat tr j),
        cStar mat tr σ φ (limLaw mat tr σ φ j) t • dotL mat tr σ hφm hφ K t
      + ∑ t ∈ retained mat tr σ φ (limLaw mat tr σ φ j) (oppClass mat tr j),
        dStar mat tr σ φ (limLaw mat tr σ φ j) t • xL mat tr σ hφm hφ K t := by
  apply Subtype.ext
  funext ξ
  simp only [dotL, zL, hatL, xL, Submodule.coe_add, Submodule.coe_sub, Submodule.coe_sum, Submodule.coe_smul,
    Pi.add_apply, Pi.sub_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, mul_sub, sum_sub_distrib]
  rw [zRow_rec hφm hφ hj, zHat_rec hφm hφ hj]
  ring

lemma oppSpan_mono {K t j : ℕ} (htj : t ≤ j) (hc : cls mat tr t = cls mat tr j) :
    oppSpan mat tr σ hφm hφ K t ≤ oppSpan mat tr σ hφm hφ K j := by
  refine Submodule.span_le.2 ?_
  rintro _ ⟨i, rfl⟩
  exact Submodule.subset_span ⟨⟨⟨i.1, i.1.isLt.trans_le htj⟩, i.2.trans (oppClass_eq_of_cls mat tr hc)⟩, rfl⟩

/-- **Ż_j is a combination of the earlier inputs of the opposite class** (TP3 ZDot [N:125-131]). -/
theorem dotL_mem_oppSpan {K : ℕ} : ∀ j < K, dotL mat tr σ hφm hφ K j ∈ oppSpan mat tr σ hφm hφ K j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  rw [dotL_rec hφm hφ hj]
  refine Submodule.add_mem _ (Submodule.sum_mem _ fun t ht => ?_) (Submodule.sum_mem _ fun t ht => ?_)
  · obtain ⟨htj, htc, -⟩ := mem_retained_iff.1 ht
    exact Submodule.smul_mem _ _ (oppSpan_mono hφm hφ htj.le htc (ih t htj (htj.trans hj)))
  · obtain ⟨htj, htc, -⟩ := mem_retained_iff.1 ht
    exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨⟨⟨t, htj⟩, htc⟩, rfl⟩)

end TensorEngine.Programs.Measurable
