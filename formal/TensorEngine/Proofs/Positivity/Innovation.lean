/- A fresh Gaussian innovation is never cancelled (`fresh_gaussian_innovation` in `Proofs/Positivity.lean`): a weight
   W ~ weightLaw m n read once as u = W X (X: Q inputs in ℝⁿ), whose input-gradient sum is S = C(u) + k Wᵀ g(u), has
   E|S|² ≥ (n - Q) E[k² |g|²]. Rotating to an orthonormal basis whose first n - rank X vectors are orthogonal to X
   (`stdGaussian_eq_map_pi_orthonormalBasis`) splits W into independent blocks: u reads only the second, and the
   first contributes its full Gaussian second moment along the n - rank X ≥ n - Q unseen directions. The same split with
   a Chernoff bound per unseen column (Jensen over the queries) gives the small ball `fresh_innovation_smallBall`:
   P(|S|² < ε (n - Q) k² |g|²) ≤ (ε e^{1-ε})^{(n-Q)/2} for 0 < ε ≤ 1. -/
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Probability.ProductMeasure
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import TensorEngine.Proofs.Positivity.Conditioning

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Positivity

/-- Coordinates in an orthonormal basis of ℝⁿ: iid N(0, 1) coefficients give iid N(0, 1) coordinates. -/
lemma pi_gaussian_basis {ι : Type*} [Fintype ι] {n : ℕ} (b : OrthonormalBasis ι ℝ (EuclideanSpace ℝ (Fin n))) :
    MeasurePreserving (fun y : ι → ℝ => (WithLp.ofLp (∑ i, y i • b i) : Fin n → ℝ))
      (Measure.pi fun _ => gaussianReal 0 1) (Measure.pi fun _ => gaussianReal 0 1) := by
  refine ⟨by fun_prop, ?_⟩
  calc (Measure.pi fun _ : ι => gaussianReal 0 1).map (fun y => WithLp.ofLp (∑ i, y i • b i))
      = ((Measure.pi fun _ : ι => gaussianReal 0 1).map (fun y => ∑ i, y i • b i)).map WithLp.ofLp := by
        rw [Measure.map_map (by fun_prop) (by fun_prop)]
        rfl
    _ = ((Measure.pi fun _ : Fin n => gaussianReal 0 1).map (WithLp.toLp 2)).map WithLp.ofLp := by
        rw [← stdGaussian_eq_map_pi_orthonormalBasis b, map_pi_eq_stdGaussian]
    _ = Measure.pi fun _ => gaussianReal 0 1 := by
        rw [Measure.map_map (by fun_prop) (by fun_prop)]
        exact Measure.map_id

/-- The weight law in an orthonormal basis split as α ⊕ β: W_a = Σ_i (Z_a ⊕ R_a)_i b_i, with Z and R independent
iid N(0, 1) blocks. -/
noncomputable def basisWeight {α β : Type*} [Fintype α] [Fintype β] {m n : ℕ}
    (b : OrthonormalBasis (α ⊕ β) ℝ (EuclideanSpace ℝ (Fin n)))
    (p : (Fin m → α → ℝ) × (Fin m → β → ℝ)) : Fin m → Fin n → ℝ :=
  fun a => WithLp.ofLp (∑ i, Sum.elim (p.1 a) (p.2 a) i • b i)

lemma basisWeight_measurePreserving {α β : Type*} [Fintype α] [Fintype β] {m n : ℕ}
    (b : OrthonormalBasis (α ⊕ β) ℝ (EuclideanSpace ℝ (Fin n))) :
    MeasurePreserving (basisWeight (m := m) b)
      ((Measure.pi fun _ : Fin m => Measure.pi fun _ : α => gaussianReal 0 1).prod
        (Measure.pi fun _ : Fin m => Measure.pi fun _ : β => gaussianReal 0 1))
      (Limits.weightLaw m n) := by
  have row := (pi_gaussian_basis b).comp
    (measurePreserving_sumPiEquivProdPi_symm (fun _ : α ⊕ β => gaussianReal 0 1))
  have rows := measurePreserving_pi _ _ fun _ : Fin m => row
  exact rows.comp (measurePreserving_arrowProdEquivProdArrow _ _ (Fin m) _ _).symm

/-- E (α + Σ_a h_a Z_al)² = α² + Σ_a h_a² for Z ~ weightLaw m d (and the square is integrable). -/
lemma weightLaw_shift_sq {m d : ℕ} (α : ℝ) (h : Fin m → ℝ) (l : Fin d) :
    Integrable (fun Z : Fin m → Fin d → ℝ => (α + ∑ a, h a * Z a l) ^ 2) (Limits.weightLaw m d) ∧
      ∫ Z, (α + ∑ a, h a * Z a l) ^ 2 ∂Limits.weightLaw m d = α ^ 2 + ∑ a, h a ^ 2 := by
  have hc : ∀ a, Integrable (fun Z : Fin m → Fin d → ℝ => Z a l) (Limits.weightLaw m d) := fun a =>
    (weightLaw_coord_memLp m d a l).integrable one_le_two
  have hcc : ∀ a b, Integrable (fun Z : Fin m → Fin d → ℝ => Z a l * Z b l) (Limits.weightLaw m d) := fun a b =>
    (weightLaw_coord_memLp m d a l).integrable_mul (weightLaw_coord_memLp m d b l)
  have hmean : ∀ a, ∫ Z, Z a l ∂Limits.weightLaw m d = 0 := fun a => by
    have hi := measurePreserving_eval (fun _ : Fin m => Measure.pi fun _ : Fin d => gaussianReal 0 (1 : NNReal)) a
    have hj := measurePreserving_eval (fun _ : Fin d => gaussianReal 0 (1 : NNReal)) l
    have hmp : MeasurePreserving (Function.eval l ∘ Function.eval a) (Limits.weightLaw m d) (gaussianReal 0 1) :=
      hj.comp hi
    have hmap := integral_map (μ := Limits.weightLaw m d) hmp.measurable.aemeasurable (f := fun x : ℝ => x)
      (by fun_prop)
    rw [hmp.map_eq, integral_id_gaussianReal] at hmap
    simpa [Function.comp_def] using hmap.symm
  have hexp : ∀ Z : Fin m → Fin d → ℝ, (α + ∑ a, h a * Z a l) ^ 2
      = α ^ 2 + (2 * α * ∑ a, h a * Z a l + ∑ a, ∑ b, h a * h b * (Z a l * Z b l)) := by
    intro Z
    rw [add_sq, sq (∑ a, h a * Z a l), Finset.sum_mul_sum]
    have : ∑ a, ∑ b, h a * Z a l * (h b * Z b l) = ∑ a, ∑ b, h a * h b * (Z a l * Z b l) :=
      Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring
    rw [this]
    ring
  have hL : Integrable (fun Z : Fin m → Fin d → ℝ => ∑ a, h a * Z a l) (Limits.weightLaw m d) :=
    integrable_finsetSum _ fun a _ => (hc a).const_mul _
  have hQ : Integrable (fun Z : Fin m → Fin d → ℝ => ∑ a, ∑ b, h a * h b * (Z a l * Z b l))
      (Limits.weightLaw m d) :=
    integrable_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => (hcc a b).const_mul _
  have hrest : Integrable (fun Z : Fin m → Fin d → ℝ =>
      2 * α * ∑ a, h a * Z a l + ∑ a, ∑ b, h a * h b * (Z a l * Z b l)) (Limits.weightLaw m d) :=
    (hL.const_mul (2 * α)).add hQ
  simp_rw [hexp]
  refine ⟨(integrable_const _).add hrest, ?_⟩
  rw [integral_add (integrable_const _) hrest, integral_add (hL.const_mul _) hQ, integral_const_mul,
    integral_finsetSum _ fun a _ => (hc a).const_mul _, integral_finsetSum _ fun a _ =>
      integrable_finsetSum _ fun b _ => (hcc a b).const_mul _]
  simp_rw [integral_finsetSum _ fun b _ => (hcc _ b).const_mul _, integral_const_mul, hmean]
  have hcross : ∀ a b, ∫ Z, Z a l * Z b l ∂Limits.weightLaw m d = if a = b then 1 else 0 := fun a b => by
    have := weightLaw_cross m d (a, l) (b, l)
    simp only [Prod.mk.injEq, and_true] at this
    exact this
  simp_rw [hcross, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  simp [sq]

/-- E_Z Σ_{q,l} (α_ql + Σ_a h_qa Z_al)² ≥ d Σ_{q,a} h_qa² for Z ~ weightLaw m d. -/
lemma weightLaw_shift_sum {m d Q : ℕ} (α : Fin Q → Fin d → ℝ) (h : Fin Q → Fin m → ℝ) :
    ENNReal.ofReal (d * ∑ q, ∑ a, h q a ^ 2) ≤
      ∫⁻ Z, ENNReal.ofReal (∑ q, ∑ l, (α q l + ∑ a, h q a * Z a l) ^ 2) ∂Limits.weightLaw m d := by
  have hi : ∀ q l, Integrable (fun Z : Fin m → Fin d → ℝ => (α q l + ∑ a, h q a * Z a l) ^ 2)
      (Limits.weightLaw m d) := fun q l => (weightLaw_shift_sq (α q l) (h q) l).1
  rw [← ofReal_integral_eq_lintegral_ofReal
    (integrable_finsetSum _ fun q _ => integrable_finsetSum _ fun l _ => hi q l)
    (Filter.Eventually.of_forall fun Z => by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have hval : ∀ q, ∫ Z, ∑ l, (α q l + ∑ a, h q a * Z a l) ^ 2 ∂Limits.weightLaw m d
      = ∑ l, (α q l ^ 2 + ∑ a, h q a ^ 2) := fun q => by
    rw [integral_finsetSum _ fun l _ => hi q l]
    exact Finset.sum_congr rfl fun l _ => (weightLaw_shift_sq _ _ l).2
  rw [integral_finsetSum _ fun q _ => integrable_finsetSum _ fun l _ => hi q l,
    Finset.sum_congr rfl fun q _ => hval q, Finset.mul_sum]
  refine Finset.sum_le_sum fun q _ => ?_
  calc (d : ℝ) * ∑ a, h q a ^ 2 = ∑ _l : Fin d, ∑ a, h q a ^ 2 := by simp
    _ ≤ _ := Finset.sum_le_sum fun l _ => le_add_of_nonneg_left (sq_nonneg _)

/-- Σ_j v_j y_j is the Euclidean inner product. -/
lemma sum_ofLp_mul {n : ℕ} (v : EuclideanSpace ℝ (Fin n)) (y : Fin n → ℝ) :
    ∑ j, WithLp.ofLp v j * y j = inner ℝ (WithLp.toLp 2 y) v := by
  simp [PiLp.inner_apply, mul_comm]

/-- The split behind both innovation bounds, for fixed inputs x: W ~ weightLaw m n is the image under a
measure-preserving T of independent blocks (Z, R), Z ~ weightLaw m d along d ≥ n - Q directions orthogonal to every
x_q; u = k W x reads only R, and S = c(u) + k Wᵀ g(u) has |S|² ≥ Σ_{q,l} (α(R)_ql + Σ_a k g(u)_qa Z_al)². -/
lemma innovation_split {m n Q : ℕ} (k : ℝ) (x : Fin Q → Fin n → ℝ)
    (g : (Fin Q → Fin m → ℝ) → Fin Q → Fin m → ℝ) (c : (Fin Q → Fin m → ℝ) → Fin Q → Fin n → ℝ) :
    ∃ (d : ℕ) (T : (Fin m → Fin d → ℝ) × (Fin m → Fin (n - d) → ℝ) → Fin m → Fin n → ℝ)
      (u0 : (Fin m → Fin (n - d) → ℝ) → Fin Q → Fin m → ℝ)
      (α : (Fin m → Fin (n - d) → ℝ) → Fin Q → Fin d → ℝ),
      n - Q ≤ d ∧
      MeasurePreserving T ((Limits.weightLaw m d).prod (Limits.weightLaw m (n - d))) (Limits.weightLaw m n) ∧
      ∀ Z R, (fun q => Ops.linear k (T (Z, R)) (x q)) = u0 R ∧
        ∑ q, ∑ l, (α R q l + ∑ a, k * g (u0 R) q a * Z a l) ^ 2 ≤
          ∑ q, ∑ j, (c (u0 R) q j + Ops.linearT k (T (Z, R)) (g (u0 R) q) j) ^ 2 := by
  classical
  set V : Submodule ℝ (EuclideanSpace ℝ (Fin n)) := Submodule.span ℝ (Set.range fun q => WithLp.toLp 2 (x q))
  set d := Module.finrank ℝ Vᗮ
  have hVQ : Module.finrank ℝ V ≤ Q := (finrank_range_le_card _).trans (by simp)
  have hVn : Module.finrank ℝ V + d = n := by
    rw [Submodule.finrank_add_finrank_orthogonal, finrank_euclideanSpace_fin]
  set bP := stdOrthonormalBasis ℝ Vᗮ
  obtain ⟨b, hb⟩ : ∃ b : OrthonormalBasis (Fin d ⊕ Fin (n - d)) ℝ (EuclideanSpace ℝ (Fin n)),
      ∀ j, b (Sum.inl j) = (bP j : EuclideanSpace ℝ (Fin n)) := by
    have hcard : Module.finrank ℝ (EuclideanSpace ℝ (Fin n)) = Fintype.card (Fin d ⊕ Fin (n - d)) := by
      simp only [finrank_euclideanSpace_fin, Fintype.card_sum, Fintype.card_fin]
      omega
    let v : Fin d ⊕ Fin (n - d) → EuclideanSpace ℝ (Fin n) := Sum.elim (fun j => (bP j : _)) 0
    have hv : Orthonormal ℝ (({i | i.isLeft} : Set (Fin d ⊕ Fin (n - d))).domRestrict v) := by
      rw [orthonormal_iff_ite]
      rintro ⟨i | i, hi⟩ ⟨j | j, hj⟩
      · simp only [Set.domRestrict, v, Sum.elim_inl, Subtype.mk.injEq, Sum.inl.injEq]
        rw [← Submodule.coe_inner]
        exact orthonormal_iff_ite.mp bP.orthonormal i j
      all_goals simp at hi hj
    obtain ⟨b, hb⟩ := Orthonormal.exists_orthonormalBasis_extension_of_card_eq hcard hv
    exact ⟨b, fun j => hb (Sum.inl j) rfl⟩
  have hperp : ∀ j q, inner ℝ (WithLp.toLp 2 (x q)) (b (Sum.inl j)) = 0 := fun j q => by
    rw [hb]
    exact Submodule.inner_right_of_mem_orthogonal
      (Submodule.subset_span (Set.mem_range_self (f := fun q => WithLp.toLp 2 (x q)) q)) (bP j).2
  set u : (Fin m → Fin n → ℝ) → Fin Q → Fin m → ℝ := fun W q => Ops.linear k W (x q) with hu_def
  have hform : ∀ (Z : Fin m → Fin d → ℝ) (R : Fin m → Fin (n - d) → ℝ) q i,
      u (basisWeight b (Z, R)) q i = (∑ l, R i l * inner ℝ (WithLp.toLp 2 (x q)) (b (Sum.inr l))) * k := by
    intro Z R q i
    simp only [u, Ops.linear_apply, basisWeight, sum_ofLp_mul, Fintype.sum_sum_type, inner_add_right, inner_sum,
      inner_smul_right, Sum.elim_inl, Sum.elim_inr, hperp, mul_zero, Finset.sum_const_zero, zero_add]
  have hS : ∀ (Z : Fin m → Fin d → ℝ) R (y : Fin n → ℝ) (h : Fin m → ℝ) (l : Fin d),
      inner ℝ (b (Sum.inl l)) (WithLp.toLp 2 (fun j => y j + Ops.linearT k (basisWeight b (Z, R)) h j))
        = inner ℝ (b (Sum.inl l)) (WithLp.toLp 2 y) + ∑ a, k * h a * Z a l := by
    intro Z R y h l
    have hvec : WithLp.toLp 2 (fun j => y j + Ops.linearT k (basisWeight b (Z, R)) h j)
        = WithLp.toLp 2 y + ∑ a, (k * h a) • ∑ i, Sum.elim (Z a) (R a) i • b i := by
      ext j
      simp only [basisWeight, Ops.linearT_apply, PiLp.add_apply, WithLp.ofLp_sum, WithLp.ofLp_smul,
        Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
      congr 1
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => by ring
    have hob : ∀ i, inner ℝ (b (Sum.inl l)) (b i) = if Sum.inl l = i then 1 else 0 := fun i =>
      orthonormal_iff_ite.mp b.orthonormal _ i
    rw [hvec, inner_add_right, inner_sum]
    congr 1
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [inner_smul_right, inner_sum]
    simp_rw [inner_smul_right, hob, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
      Sum.elim_inl]
  have hbessel : ∀ y : Fin n → ℝ, ∑ l : Fin d, inner ℝ (b (Sum.inl l)) (WithLp.toLp 2 y) ^ 2 ≤ ∑ j, y j ^ 2 := by
    intro y
    have h1 := b.sum_sq_inner_right (WithLp.toLp 2 y)
    rw [EuclideanSpace.real_norm_sq_eq, Fintype.sum_sum_type] at h1
    rw [← h1]
    exact le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  refine ⟨d, basisWeight b, fun R => u (basisWeight b (0, R)),
    fun R q l => inner ℝ (b (Sum.inl l)) (WithLp.toLp 2 (c (u (basisWeight b (0, R))) q)),
    by omega, basisWeight_measurePreserving b, fun Z R => ⟨funext fun q => funext fun i =>
      (hform Z R q i).trans (hform 0 R q i).symm, Finset.sum_le_sum fun q _ => ?_⟩⟩
  have := hbessel (fun j => c (u (basisWeight b (0, R))) q j
    + Ops.linearT k (basisWeight b (Z, R)) (g (u (basisWeight b (0, R))) q) j)
  simp only [hS] at this
  exact this

/-- One draw with fixed inputs x: (n - Q) E[k² |g(u)|²] ≤ E|c(u) + k Wᵀ g(u)|² for u = k W x, W ~ weightLaw m n. -/
lemma innovation_fixed {m n Q : ℕ} (k : ℝ) (x : Fin Q → Fin n → ℝ)
    (g : (Fin Q → Fin m → ℝ) → Fin Q → Fin m → ℝ) (c : (Fin Q → Fin m → ℝ) → Fin Q → Fin n → ℝ)
    (hg : Measurable g) (hc : Measurable c) :
    ENNReal.ofReal ((n : ℝ) - Q) * ∫⁻ W, ENNReal.ofReal (k ^ 2 * ∑ q, ∑ a,
        g (fun q => Ops.linear k W (x q)) q a ^ 2) ∂Limits.weightLaw m n
      ≤ ∫⁻ W, ENNReal.ofReal (∑ q, ∑ j, (c (fun q => Ops.linear k W (x q)) q j
        + Ops.linearT k W (g (fun q => Ops.linear k W (x q)) q) j) ^ 2) ∂Limits.weightLaw m n := by
  obtain ⟨d, T, u0, α, hd, hT, hsplit⟩ := innovation_split k x g c
  set u : (Fin m → Fin n → ℝ) → Fin Q → Fin m → ℝ := fun W q => Ops.linear k W (x q) with hu_def
  have hu : Measurable u := by
    have : u = fun W q i => (∑ j, W i j * x q j) * k := by
      funext W q i
      simp [u]
    rw [this]
    fun_prop
  have hFL : Measurable fun W => ENNReal.ofReal (k ^ 2 * ∑ q, ∑ a, g (u W) q a ^ 2) := by fun_prop
  have hFR : Measurable fun W =>
      ENNReal.ofReal (∑ q, ∑ j, (c (u W) q j + Ops.linearT k W (g (u W) q) j) ^ 2) := by
    simp only [Ops.linearT_apply]
    fun_prop
  have hL : AEMeasurable (fun p => ENNReal.ofReal (k ^ 2 * ∑ q, ∑ a, g (u (T p)) q a ^ 2))
      ((Limits.weightLaw m d).prod (Limits.weightLaw m (n - d))) := (hFL.comp hT.measurable).aemeasurable
  have hR : AEMeasurable (fun p => ENNReal.ofReal (∑ q, ∑ j, (c (u (T p)) q j
      + Ops.linearT k (T p) (g (u (T p)) q) j) ^ 2))
      ((Limits.weightLaw m d).prod (Limits.weightLaw m (n - d))) := (hFR.comp hT.measurable).aemeasurable
  rw [← hT.lintegral_comp hFL, ← hT.lintegral_comp hFR, lintegral_prod_symm _ hL, lintegral_prod_symm _ hR,
    ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun R => ?_
  have hu0 : ∀ Z, u (T (Z, R)) = u0 R := fun Z => (hsplit Z R).1
  simp only [hu0]
  rw [lintegral_const, measure_univ, mul_one]
  calc ENNReal.ofReal ((n : ℝ) - Q) * ENNReal.ofReal (k ^ 2 * ∑ q, ∑ a, g (u0 R) q a ^ 2)
      ≤ ENNReal.ofReal (d * ∑ q, ∑ a, (k * g (u0 R) q a) ^ 2) := by
        by_cases hnQ : (n : ℝ) - Q ≤ 0
        · rw [ENNReal.ofReal_of_nonpos hnQ, zero_mul]
          exact zero_le
        rw [← ENNReal.ofReal_mul (by linarith)]
        refine ENNReal.ofReal_le_ofReal ?_
        have hd' : (n : ℝ) - Q ≤ d := sub_le_iff_le_add.mpr (by exact_mod_cast (by omega : n ≤ d + Q))
        have hsum : ∑ q, ∑ a, (k * g (u0 R) q a) ^ 2 = k ^ 2 * ∑ q, ∑ a, g (u0 R) q a ^ 2 := by
          simp [mul_pow, Finset.mul_sum]
        rw [hsum]
        exact mul_le_mul_of_nonneg_right hd' (by positivity)
    _ ≤ ∫⁻ Z, ENNReal.ofReal (∑ q, ∑ l, (α R q l + ∑ a, k * g (u0 R) q a * Z a l) ^ 2)
          ∂Limits.weightLaw m d := weightLaw_shift_sum _ _
    _ ≤ _ := lintegral_mono fun Z => ENNReal.ofReal_le_ofReal (hsplit Z R).2

/-- The innovation bound on (Ω, μ) ⊗ weightLaw m n: k, X, g and C depend on ω arbitrarily (measurably) and the draw W
is read only through u = k W X, so g and C may depend on W through u. -/
theorem fresh_innovation {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] {m n Q : ℕ}
    (k : Ω → ℝ) (X : Ω → Fin Q → Fin n → ℝ)
    (g : Ω → (Fin Q → Fin m → ℝ) → Fin Q → Fin m → ℝ) (C : Ω → (Fin Q → Fin m → ℝ) → Fin Q → Fin n → ℝ)
    (hk : Measurable k) (hX : Measurable X)
    (hg : Measurable fun p : Ω × (Fin Q → Fin m → ℝ) => g p.1 p.2)
    (hC : Measurable fun p : Ω × (Fin Q → Fin m → ℝ) => C p.1 p.2)
    (hS : Integrable (fun z : Ω × (Fin m → Fin n → ℝ) => ∑ q, ∑ j,
      (C z.1 (fun q => Ops.linear (k z.1) z.2 (X z.1 q)) q j
        + Ops.linearT (k z.1) z.2 (g z.1 (fun q => Ops.linear (k z.1) z.2 (X z.1 q)) q) j) ^ 2)
      (μ.prod (Limits.weightLaw m n))) :
    ((n : ℝ) - Q) * ∫ z, k z.1 ^ 2 * ∑ q, ∑ a, g z.1 (fun q => Ops.linear (k z.1) z.2 (X z.1 q)) q a ^ 2
        ∂(μ.prod (Limits.weightLaw m n))
      ≤ ∫ z, ∑ q, ∑ j, (C z.1 (fun q => Ops.linear (k z.1) z.2 (X z.1 q)) q j
        + Ops.linearT (k z.1) z.2 (g z.1 (fun q => Ops.linear (k z.1) z.2 (X z.1 q)) q) j) ^ 2
        ∂(μ.prod (Limits.weightLaw m n)) := by
  set u : Ω × (Fin m → Fin n → ℝ) → Fin Q → Fin m → ℝ := fun z q => Ops.linear (k z.1) z.2 (X z.1 q) with hu_def
  have hu : Measurable u := by
    have : u = fun z q i => (∑ j, z.2 i j * X z.1 q j) * k z.1 := by
      funext z q i
      simp [u]
    rw [this]
    fun_prop
  have hgz : Measurable fun z : Ω × (Fin m → Fin n → ℝ) => g z.1 (u z) := hg.comp (measurable_fst.prodMk hu)
  have hCz : Measurable fun z : Ω × (Fin m → Fin n → ℝ) => C z.1 (u z) := hC.comp (measurable_fst.prodMk hu)
  set G := fun z : Ω × (Fin m → Fin n → ℝ) => k z.1 ^ 2 * ∑ q, ∑ a, g z.1 (u z) q a ^ 2 with hG_def
  set F := fun z : Ω × (Fin m → Fin n → ℝ) =>
    ∑ q, ∑ j, (C z.1 (u z) q j + Ops.linearT (k z.1) z.2 (g z.1 (u z) q) j) ^ 2 with hF_def
  have hGm : Measurable G := by fun_prop
  have hFm : Measurable F := by
    simp only [F, Ops.linearT_apply]
    fun_prop
  have hlin : ENNReal.ofReal ((n : ℝ) - Q) * ∫⁻ z, ENNReal.ofReal (G z) ∂(μ.prod (Limits.weightLaw m n))
      ≤ ∫⁻ z, ENNReal.ofReal (F z) ∂(μ.prod (Limits.weightLaw m n)) := by
    rw [lintegral_prod _ hGm.ennreal_ofReal.aemeasurable, lintegral_prod _ hFm.ennreal_ofReal.aemeasurable,
      ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    exact lintegral_mono fun ω => innovation_fixed (k ω) (X ω) (g ω) (C ω)
      (hg.comp measurable_prodMk_left) (hC.comp measurable_prodMk_left)
  have hG0 : ∀ z, 0 ≤ G z := fun z => by positivity
  have hF0 : ∀ z, 0 ≤ F z := fun z => by positivity
  by_cases hnQ : (n : ℝ) - Q ≤ 0
  · have h1 : 0 ≤ ∫ z, G z ∂(μ.prod (Limits.weightLaw m n)) := integral_nonneg fun z => hG0 z
    have h2 : 0 ≤ ∫ z, F z ∂(μ.prod (Limits.weightLaw m n)) := integral_nonneg fun z => hF0 z
    nlinarith
  rw [not_le] at hnQ
  rw [integral_eq_lintegral_of_nonneg_ae (ae_of_all _ hG0) hGm.aestronglyMeasurable,
    integral_eq_lintegral_of_nonneg_ae (ae_of_all _ hF0) hFm.aestronglyMeasurable,
    ← ENNReal.toReal_ofReal hnQ.le, ← ENNReal.toReal_mul]
  exact ENNReal.toReal_mono hS.lintegral_lt_top.ne hlin

section SmallBall

open Real

/-- E exp(-t (c + σ z)²) ≤ (1 + 2 t σ²)^(-1/2) for z ~ N(0, 1), t ≥ 0. -/
lemma gaussian_shift_mgf_le (c σ t : ℝ) (ht : 0 ≤ t) :
    ∫ x, exp (-t * (c + σ * x) ^ 2) ∂gaussianReal 0 1 ≤ (√(1 + 2 * t * σ ^ 2))⁻¹ := by
  set a := t * σ ^ 2 + 1 / 2 with ha_def
  have ha : 0 < a := by positivity
  set m := t * c * σ / a
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  have hbound : ∀ x : ℝ, gaussianPDFReal 0 1 x • exp (-t * (c + σ * x) ^ 2)
      ≤ (√(2 * π))⁻¹ * exp (-a * (x + m) ^ 2) := by
    intro x
    simp only [gaussianPDFReal_def, smul_eq_mul, NNReal.coe_one, mul_one, sub_zero, mul_assoc]
    gcongr
    rw [← exp_add]
    apply exp_le_exp.mpr
    have hq : (t * c * σ) ^ 2 / a ≤ t * c ^ 2 := by
      rw [div_le_iff₀ ha, ha_def]
      nlinarith [mul_nonneg ht (sq_nonneg c)]
    have key : a * (x + m) ^ 2 = a * x ^ 2 + 2 * t * c * σ * x + (t * c * σ) ^ 2 / a := by
      simp only [m]
      field_simp
      ring
    have hl : -x ^ 2 / 2 + -t * (c + σ * x) ^ 2 = -(a * x ^ 2 + 2 * t * c * σ * x + t * c ^ 2) := by
      rw [ha_def]
      ring
    rw [hl, neg_mul, key]
    linarith
  have hint : Integrable (fun x : ℝ => (√(2 * π))⁻¹ * exp (-a * (x + m) ^ 2)) :=
    ((integrable_exp_neg_mul_sq ha).comp_add_right m).const_mul _
  calc ∫ x, gaussianPDFReal 0 1 x • exp (-t * (c + σ * x) ^ 2)
      ≤ ∫ x, (√(2 * π))⁻¹ * exp (-a * (x + m) ^ 2) :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun x => by
          simp only [smul_eq_mul]
          exact mul_nonneg (gaussianPDFReal_nonneg _ _ _) (exp_pos _).le) hint
          (Filter.Eventually.of_forall hbound)
    _ = (√(2 * π))⁻¹ * √(π / a) := by
        rw [integral_const_mul, integral_add_right_eq_self (fun x => exp (-a * x ^ 2)) m, integral_gaussian]
    _ = (√(1 + 2 * t * σ ^ 2))⁻¹ := by
        have h2a : 1 + 2 * t * σ ^ 2 = 2 * a := by
          rw [ha_def]
          ring
        rw [h2a, ← sqrt_inv, ← sqrt_inv, ← sqrt_mul (by positivity)]
        congr 1
        field_simp

/-- The same for a Gaussian row: E exp(-t (c + Σ_a h_a z_a)²) ≤ (1 + 2 t |h|²)^(-1/2), z iid N(0, 1). -/
lemma row_shift_mgf_le {m : ℕ} (c : ℝ) (h : Fin m → ℝ) (t : ℝ) (ht : 0 ≤ t) :
    ∫ z, exp (-t * (c + ∑ a, h a * z a) ^ 2) ∂(Measure.pi fun _ : Fin m => gaussianReal 0 1)
      ≤ (√(1 + 2 * t * ∑ a, h a ^ 2))⁻¹ := by
  set v := ∑ a, h a ^ 2
  have hv : 0 ≤ v := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hrow : (Measure.pi fun _ : Fin m => gaussianReal 0 1).map (fun z => (∑ a, z a * h a) * 1)
      = (gaussianReal 0 1).map (fun x => √v * x) := by
    rw [Limits.map_row_gaussian, gaussianReal_map_const_mul]
    congr 1
    · simp
    · ext
      simp [Real.sq_sqrt hv, hv, v]
  have hF : Measurable fun y : ℝ => exp (-t * (c + y) ^ 2) := by fun_prop
  calc ∫ z, exp (-t * (c + ∑ a, h a * z a) ^ 2) ∂(Measure.pi fun _ : Fin m => gaussianReal 0 1)
      = ∫ y, exp (-t * (c + y) ^ 2) ∂((Measure.pi fun _ : Fin m => gaussianReal 0 1).map
          (fun z => (∑ a, z a * h a) * 1)) := by
        rw [integral_map (by fun_prop : Measurable fun z : Fin m → ℝ => (∑ a, z a * h a) * 1).aemeasurable
          hF.aestronglyMeasurable]
        simp_rw [mul_one, mul_comm (h _)]
    _ = ∫ x, exp (-t * (c + √v * x) ^ 2) ∂gaussianReal 0 1 := by
        rw [hrow, integral_map (by fun_prop) hF.aestronglyMeasurable]
    _ ≤ (√(1 + 2 * t * √v ^ 2))⁻¹ := gaussian_shift_mgf_le c (√v) t ht
    _ = _ := by rw [Real.sq_sqrt hv]

/-- One column: with H = Σ_{q,a} h_qa² > 0, E exp(-(r/H) Σ_q (c_q + Σ_a h_qa z_a)²) ≤ (1 + 2r)^(-1/2). Jensen with
weights |h_q|²/H reduces it to one row each; no independence between the rows q is used. -/
lemma column_shift_mgf_le {m Q : ℕ} (c : Fin Q → ℝ) (h : Fin Q → Fin m → ℝ) (r : ℝ) (hr : 0 ≤ r)
    (hH : 0 < ∑ q, ∑ a, h q a ^ 2) :
    ∫ z, exp (-(r / ∑ q, ∑ a, h q a ^ 2) * ∑ q, (c q + ∑ a, h q a * z a) ^ 2)
      ∂(Measure.pi fun _ : Fin m => gaussianReal 0 1) ≤ (√(1 + 2 * r))⁻¹ := by
  set P := Measure.pi fun _ : Fin m => gaussianReal 0 1
  set v := fun q => ∑ a, h q a ^ 2
  set H := ∑ q, v q
  have hv (q) : 0 ≤ v q := Finset.sum_nonneg fun _ _ => sq_nonneg _
  set w := fun q => v q / H
  have hw (q) : 0 ≤ w q := div_nonneg (hv q) hH.le
  have hw1 : ∑ q, w q = 1 := by
    simp only [w, ← Finset.sum_div]
    exact div_self hH.ne'
  set A := fun q (z : Fin m → ℝ) => (c q + ∑ a, h q a * z a) ^ 2
  set B := fun q z => -(r / v q) * A q z
  have hi (q) : Integrable (fun z => exp (B q z)) P := by
    refine Integrable.of_bound (C := 1) (by fun_prop) (Filter.Eventually.of_forall fun z => ?_)
    rw [norm_of_nonneg (exp_pos _).le, exp_le_one_iff]
    exact mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (div_nonneg hr (hv q))) (sq_nonneg _)
  have hj (z : Fin m → ℝ) : exp (-(r / H) * ∑ q, A q z) ≤ ∑ q, w q * exp (B q z) := by
    have j := convexOn_exp.map_sum_le (fun q _ => hw q) hw1 (fun q _ => Set.mem_univ (B q z))
    simp only [smul_eq_mul] at j
    refine le_trans (exp_le_exp.mpr ?_) j
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun q _ => ?_
    rcases (hv q).eq_or_lt with hz | hp
    · simp only [w, B, ← hz, zero_div, zero_mul]
      exact mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (div_nonneg hr hH.le)) (sq_nonneg _)
    · simp only [w, B]
      apply le_of_eq
      field_simp
  have hb (q) : w q * ∫ z, exp (B q z) ∂P ≤ w q * (√(1 + 2 * r))⁻¹ := by
    rcases (hv q).eq_or_lt with hz | hp
    · simp [w, ← hz]
    refine mul_le_mul_of_nonneg_left ?_ (hw q)
    have he : 2 * (r / v q) * v q = 2 * r := by
      rw [mul_assoc, div_mul_cancel₀ _ hp.ne']
    calc ∫ z, exp (B q z) ∂P ≤ (√(1 + 2 * (r / v q) * v q))⁻¹ := by
          simpa only [B, A, neg_mul] using row_shift_mgf_le (c q) (h q) (r / v q) (div_nonneg hr hp.le)
      _ = _ := by rw [he]
  calc ∫ z, exp (-(r / H) * ∑ q, A q z) ∂P ≤ ∫ z, ∑ q, w q * exp (B q z) ∂P :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => (exp_pos _).le)
          (integrable_finsetSum _ fun q _ => (hi q).const_mul (w q)) (Filter.Eventually.of_forall hj)
    _ = ∑ q, w q * ∫ z, exp (B q z) ∂P := by
        rw [integral_finsetSum _ fun q _ => (hi q).const_mul (w q)]
        simp_rw [integral_const_mul]
    _ ≤ ∑ q, w q * (√(1 + 2 * r))⁻¹ := Finset.sum_le_sum fun q _ => hb q
    _ = _ := by rw [← Finset.sum_mul, hw1, one_mul]

/-- The transpose of an iid N(0, 1) matrix is iid N(0, 1). -/
lemma weightLaw_transpose (m d : ℕ) :
    MeasurePreserving (fun (Y : Fin d → Fin m → ℝ) a l => Y l a) (Limits.weightLaw d m) (Limits.weightLaw m d) := by
  have hcurry (i j : ℕ) : MeasurePreserving (MeasurableEquiv.curry (Fin i) (Fin j) ℝ)
      (Measure.pi fun _ => gaussianReal 0 1) (Limits.weightLaw i j) := by
    refine ⟨(MeasurableEquiv.curry _ _ _).measurable, ?_⟩
    rw [Limits.weightLaw, ← Measure.infinitePi_eq_pi (μ := fun _ : Fin i × Fin j => gaussianReal 0 1),
      Measure.infinitePi_map_curry (μ := fun _ _ => gaussianReal 0 1)]
    simp_rw [Measure.infinitePi_eq_pi]
  have hswap := measurePreserving_piCongrLeft (fun _ : Fin m × Fin d => gaussianReal 0 1)
    (Equiv.prodComm (Fin d) (Fin m))
  convert (hcurry m d).comp (hswap.comp (hcurry d m).symm) using 1
  funext Y a l
  change Y l a = MeasurableEquiv.piCongrLeft (fun _ => ℝ) (Equiv.prodComm (Fin d) (Fin m))
    (Function.uncurry Y) (Equiv.prodComm (Fin d) (Fin m) (l, a))
  rw [MeasurableEquiv.piCongrLeft, MeasurableEquiv.coe_mk, Equiv.piCongrLeft_apply_apply]
  rfl

/-- Small ball for d independent Gaussian columns with fixed shifts: for H = Σ_{q,a} h_qa², D ≤ d and 0 < ε ≤ 1,
P(Σ_{q,l} (α_ql + Σ_a h_qa Z_al)² < ε D H) ≤ (ε e^{1-ε})^{D/2} (Chernoff at r = (1 - ε)/(2ε)). -/
lemma weightLaw_shift_smallBall {m d Q : ℕ} (D : ℕ) (hD : D ≤ d) (α : Fin Q → Fin d → ℝ)
    (h : Fin Q → Fin m → ℝ) {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    Limits.weightLaw m d {Z | ∑ q, ∑ l, (α q l + ∑ a, h q a * Z a l) ^ 2 < ε * D * ∑ q, ∑ a, h q a ^ 2}
      ≤ ENNReal.ofReal (√(ε * exp (1 - ε)) ^ D) := by
  set H := ∑ q, ∑ a, h q a ^ 2
  set A := fun l (y : Fin m → ℝ) => ∑ q, (α q l + ∑ a, h q a * y a) ^ 2
  set F := fun Y : Fin d → Fin m → ℝ => ∑ l, A l (Y l)
  have hF0 (Y) : 0 ≤ F Y := by positivity
  have hFm : Measurable F := by fun_prop
  have hpre : (fun (Y : Fin d → Fin m → ℝ) a l => Y l a) ⁻¹'
      {Z | ∑ q, ∑ l, (α q l + ∑ a, h q a * Z a l) ^ 2 < ε * D * H} = {Y | F Y < ε * D * H} := by
    ext Y
    simp only [Set.mem_preimage, Set.mem_ofPred_eq, F, A]
    rw [Finset.sum_comm]
  rw [← (weightLaw_transpose m d).measure_preimage (measurableSet_lt (by fun_prop) measurable_const).nullMeasurableSet,
    hpre]
  rcases (show 0 ≤ H by positivity).eq_or_lt with hz | hH
  · have he : {Y | F Y < ε * D * H} = ∅ := by
      ext Y
      simp [← hz, (hF0 Y).not_gt]
    rw [he, measure_empty]
    exact zero_le
  set r := (1 - ε) / (2 * ε)
  have hr : 0 ≤ r := div_nonneg (sub_nonneg.mpr hε1) (by positivity)
  have ht : 0 ≤ r / H := div_nonneg hr hH.le
  have hmgf : ∫ Y, exp (-(r / H) * F Y) ∂Limits.weightLaw d m ≤ √ε ^ D := by
    have hb : (√(1 + 2 * r))⁻¹ = √ε := by
      have he : 1 + 2 * r = ε⁻¹ := by
        simp only [r]
        field_simp
        ring
      rw [he, Real.sqrt_inv, inv_inv]
    have hprod (Y : Fin d → Fin m → ℝ) : exp (-(r / H) * F Y) = ∏ l, exp (-(r / H) * A l (Y l)) := by
      simp only [F, Finset.mul_sum, exp_sum]
    simp_rw [hprod]
    rw [Limits.weightLaw, integral_fintype_prod_eq_prod (fun l y => exp (-(r / H) * A l y))]
    calc ∏ l, ∫ y, exp (-(r / H) * A l y) ∂(Measure.pi fun _ : Fin m => gaussianReal 0 1)
        ≤ ∏ _l : Fin d, (√(1 + 2 * r))⁻¹ :=
          Finset.prod_le_prod₀ (fun l _ => integral_nonneg fun _ => (exp_pos _).le)
            fun l _ => column_shift_mgf_le (fun q => α q l) h r hr hH
      _ = √ε ^ d := by rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, hb]
      _ ≤ √ε ^ D := pow_le_pow_of_le_one (Real.sqrt_nonneg _) (Real.sqrt_le_one.mpr hε1) hD
  have hi : Integrable (fun Y => exp (-(r / H) * F Y)) (Limits.weightLaw d m) := by
    refine Integrable.of_bound (C := 1) (by fun_prop) (Filter.Eventually.of_forall fun Y => ?_)
    rw [norm_of_nonneg (exp_pos _).le, exp_le_one_iff]
    exact mul_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr ht) (hF0 Y)
  set b := (D : ℝ) * ((1 - ε) / 2)
  have hsub : {Y | F Y < ε * D * H} ⊆ {Y | exp (-b) ≤ exp (-(r / H) * F Y)} := by
    intro Y hY
    simp only [Set.mem_ofPred_eq] at hY ⊢
    apply exp_le_exp.mpr
    have he : r / H * (ε * D * H) = b := by
      simp only [r, b]
      field_simp
    rw [← he, neg_mul]
    exact neg_le_neg (mul_le_mul_of_nonneg_left hY.le ht)
  have hmarkov := mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun Y => (exp_pos _).le) hi
    (exp (-b))
  have hp : exp (-b) * (Limits.weightLaw d m).real {Y | F Y < ε * D * H} ≤ √ε ^ D :=
    (mul_le_mul_of_nonneg_left (measureReal_mono hsub) (exp_pos _).le).trans (hmarkov.trans hmgf)
  rw [← ENNReal.ofReal_toReal (measure_ne_top _ _)]
  refine ENNReal.ofReal_le_ofReal ?_
  calc (Limits.weightLaw d m).real {Y | F Y < ε * D * H}
      = exp b * (exp (-b) * (Limits.weightLaw d m).real {Y | F Y < ε * D * H}) := by
        rw [← mul_assoc, ← exp_add, add_neg_cancel, exp_zero, one_mul]
    _ ≤ exp b * √ε ^ D := mul_le_mul_of_nonneg_left hp (exp_pos _).le
    _ = √(ε * exp (1 - ε)) ^ D := by
        rw [show exp b = exp (D * ((1 - ε) / 2)) from rfl, Real.exp_nat_mul, Real.exp_half, Real.sqrt_mul hε.le,
          mul_pow, mul_comm]

/-- One draw with fixed inputs x: P(|c(u) + k Wᵀ g(u)|² < ε (n - Q) k² |g(u)|²) ≤ (ε e^{1-ε})^{(n-Q)/2},
u = k W x, W ~ weightLaw m n, 0 < ε ≤ 1. -/
lemma innovation_fixed_smallBall {m n Q : ℕ} (k : ℝ) (x : Fin Q → Fin n → ℝ)
    (g : (Fin Q → Fin m → ℝ) → Fin Q → Fin m → ℝ) (c : (Fin Q → Fin m → ℝ) → Fin Q → Fin n → ℝ)
    (hg : Measurable g) (hc : Measurable c) {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    Limits.weightLaw m n {W | ∑ q, ∑ j, (c (fun q => Ops.linear k W (x q)) q j
        + Ops.linearT k W (g (fun q => Ops.linear k W (x q)) q) j) ^ 2
      < ε * (n - Q : ℕ) * (k ^ 2 * ∑ q, ∑ a, g (fun q => Ops.linear k W (x q)) q a ^ 2)}
      ≤ ENNReal.ofReal (√(ε * exp (1 - ε)) ^ (n - Q)) := by
  obtain ⟨d, T, u0, α, hd, hT, hsplit⟩ := innovation_split k x g c
  set u : (Fin m → Fin n → ℝ) → Fin Q → Fin m → ℝ := fun W q => Ops.linear k W (x q) with hu_def
  have hu : Measurable u := by
    have : u = fun W q i => (∑ j, W i j * x q j) * k := by
      funext W q i
      simp [u]
    rw [this]
    fun_prop
  set E := {W | ∑ q, ∑ j, (c (u W) q j + Ops.linearT k W (g (u W) q) j) ^ 2
    < ε * (n - Q : ℕ) * (k ^ 2 * ∑ q, ∑ a, g (u W) q a ^ 2)}
  have hE : MeasurableSet E := by
    refine measurableSet_lt ?_ (by fun_prop)
    simp only [Ops.linearT_apply]
    fun_prop
  rw [← hT.measure_preimage hE.nullMeasurableSet, Measure.prod_apply_symm (hE.preimage hT.measurable)]
  refine (lintegral_mono fun R => ?_).trans_eq (by rw [lintegral_const, measure_univ, mul_one])
  refine (measure_mono fun Z hZ => ?_).trans
    (weightLaw_shift_smallBall (n - Q) hd (α R) (fun q a => k * g (u0 R) q a) hε hε1)
  simp only [Set.mem_preimage, Set.mem_ofPred_eq, E] at hZ ⊢
  rw [show u (T (Z, R)) = u0 R from (hsplit Z R).1] at hZ
  have hH : ∑ q, ∑ a, (k * g (u0 R) q a) ^ 2 = k ^ 2 * ∑ q, ∑ a, g (u0 R) q a ^ 2 := by
    simp [mul_pow, Finset.mul_sum]
  rw [hH]
  exact ((hsplit Z R).2).trans_lt hZ

/-- The small ball on (Ω, μ) ⊗ weightLaw m n, with the reads of `fresh_innovation` and no moment hypothesis:
P(|S|² < ε (n - Q) k² |g|²) ≤ (ε e^{1-ε})^{(n-Q)/2} for 0 < ε ≤ 1 (n - Q truncated at 0). -/
theorem fresh_innovation_smallBall {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {m n Q : ℕ} (k : Ω → ℝ) (X : Ω → Fin Q → Fin n → ℝ)
    (g : Ω → (Fin Q → Fin m → ℝ) → Fin Q → Fin m → ℝ) (C : Ω → (Fin Q → Fin m → ℝ) → Fin Q → Fin n → ℝ)
    (hk : Measurable k) (hX : Measurable X)
    (hg : Measurable fun p : Ω × (Fin Q → Fin m → ℝ) => g p.1 p.2)
    (hC : Measurable fun p : Ω × (Fin Q → Fin m → ℝ) => C p.1 p.2) {ε : ℝ} (hε : 0 < ε) (hε1 : ε ≤ 1) :
    (μ.prod (Limits.weightLaw m n)).real {z | ∑ q, ∑ j, (C z.1 (fun q => Ops.linear (k z.1) z.2 (X z.1 q)) q j
        + Ops.linearT (k z.1) z.2 (g z.1 (fun q => Ops.linear (k z.1) z.2 (X z.1 q)) q) j) ^ 2
      < ε * (n - Q : ℕ) * (k z.1 ^ 2 * ∑ q, ∑ a, g z.1 (fun q => Ops.linear (k z.1) z.2 (X z.1 q)) q a ^ 2)}
      ≤ √(ε * exp (1 - ε)) ^ (n - Q) := by
  set u : Ω × (Fin m → Fin n → ℝ) → Fin Q → Fin m → ℝ := fun z q => Ops.linear (k z.1) z.2 (X z.1 q) with hu_def
  have hu : Measurable u := by
    have : u = fun z q i => (∑ j, z.2 i j * X z.1 q j) * k z.1 := by
      funext z q i
      simp [u]
    rw [this]
    fun_prop
  have hgz : Measurable fun z : Ω × (Fin m → Fin n → ℝ) => g z.1 (u z) := hg.comp (measurable_fst.prodMk hu)
  have hCz : Measurable fun z : Ω × (Fin m → Fin n → ℝ) => C z.1 (u z) := hC.comp (measurable_fst.prodMk hu)
  set E := {z : Ω × (Fin m → Fin n → ℝ) | ∑ q, ∑ j, (C z.1 (u z) q j + Ops.linearT (k z.1) z.2 (g z.1 (u z) q) j) ^ 2
    < ε * (n - Q : ℕ) * (k z.1 ^ 2 * ∑ q, ∑ a, g z.1 (u z) q a ^ 2)}
  have hE : MeasurableSet E := by
    refine measurableSet_lt ?_ (by fun_prop)
    simp only [Ops.linearT_apply]
    fun_prop
  have hbound : μ.prod (Limits.weightLaw m n) E ≤ ENNReal.ofReal (√(ε * exp (1 - ε)) ^ (n - Q)) := by
    rw [Measure.prod_apply hE]
    refine (lintegral_mono fun ω => ?_).trans_eq (by rw [lintegral_const, measure_univ, mul_one])
    exact innovation_fixed_smallBall (k ω) (X ω) (g ω) (C ω)
      (hg.comp measurable_prodMk_left) (hC.comp measurable_prodMk_left) hε hε1
  exact ENNReal.toReal_le_of_le_ofReal (by positivity) hbound

end SmallBall

end TensorEngine.Positivity
