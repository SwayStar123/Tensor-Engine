/- A fresh Gaussian innovation is never cancelled (`fresh_gaussian_innovation` in `Proofs/Positivity.lean`): a weight
   W ~ weightLaw m n read once as u = W X (X: Q inputs in ℝⁿ), whose input-gradient sum is S = C(u) + k Wᵀ g(u), has
   E|S|² ≥ (n - Q) E[k² |g|²]. Rotating to an orthonormal basis whose first n - rank X vectors are orthogonal to X
   (`stdGaussian_eq_map_pi_orthonormalBasis`) splits W into independent blocks: u reads only the second, and the
   first contributes its full Gaussian second moment along the n - rank X ≥ n - Q unseen directions. -/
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

/-- One draw with fixed inputs x: (n - Q) E[k² |g(u)|²] ≤ E|c(u) + k Wᵀ g(u)|² for u = k W x, W ~ weightLaw m n. -/
lemma innovation_fixed {m n Q : ℕ} (k : ℝ) (x : Fin Q → Fin n → ℝ)
    (g : (Fin Q → Fin m → ℝ) → Fin Q → Fin m → ℝ) (c : (Fin Q → Fin m → ℝ) → Fin Q → Fin n → ℝ)
    (hg : Measurable g) (hc : Measurable c) :
    ENNReal.ofReal ((n : ℝ) - Q) * ∫⁻ W, ENNReal.ofReal (k ^ 2 * ∑ q, ∑ a,
        g (fun q => Ops.linear k W (x q)) q a ^ 2) ∂Limits.weightLaw m n
      ≤ ∫⁻ W, ENNReal.ofReal (∑ q, ∑ j, (c (fun q => Ops.linear k W (x q)) q j
        + Ops.linearT k W (g (fun q => Ops.linear k W (x q)) q) j) ^ 2) ∂Limits.weightLaw m n := by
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
  have hu : Measurable u := by
    have : u = fun W q i => (∑ j, W i j * x q j) * k := by
      funext W q i
      simp [u]
    rw [this]
    fun_prop
  have hform : ∀ (Z : Fin m → Fin d → ℝ) (R : Fin m → Fin (n - d) → ℝ) q i,
      u (basisWeight b (Z, R)) q i = (∑ l, R i l * inner ℝ (WithLp.toLp 2 (x q)) (b (Sum.inr l))) * k := by
    intro Z R q i
    simp only [u, Ops.linear_apply, basisWeight, sum_ofLp_mul, Fintype.sum_sum_type, inner_add_right, inner_sum,
      inner_smul_right, Sum.elim_inl, Sum.elim_inr, hperp, mul_zero, Finset.sum_const_zero, zero_add]
  obtain ⟨u0, hu0⟩ : ∃ u0 : (Fin m → Fin (n - d) → ℝ) → Fin Q → Fin m → ℝ,
      ∀ Z R, u (basisWeight b (Z, R)) = u0 R :=
    ⟨fun R => u (basisWeight b (0, R)), fun Z R => funext fun q => funext fun i =>
      (hform Z R q i).trans (hform 0 R q i).symm⟩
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
  have hmp := basisWeight_measurePreserving (m := m) b
  have hFL : Measurable fun W => ENNReal.ofReal (k ^ 2 * ∑ q, ∑ a, g (u W) q a ^ 2) := by fun_prop
  have hFR : Measurable fun W =>
      ENNReal.ofReal (∑ q, ∑ j, (c (u W) q j + Ops.linearT k W (g (u W) q) j) ^ 2) := by
    simp only [Ops.linearT_apply]
    fun_prop
  have hL : AEMeasurable (fun p => ENNReal.ofReal (k ^ 2 * ∑ q, ∑ a, g (u (basisWeight b p)) q a ^ 2))
      (((Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin d => gaussianReal 0 1)).prod
        (Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin (n - d) => gaussianReal 0 1)) :=
    (hFL.comp hmp.measurable).aemeasurable
  have hR : AEMeasurable (fun p => ENNReal.ofReal (∑ q, ∑ j, (c (u (basisWeight b p)) q j
      + Ops.linearT k (basisWeight b p) (g (u (basisWeight b p)) q) j) ^ 2))
      (((Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin d => gaussianReal 0 1)).prod
        (Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin (n - d) => gaussianReal 0 1)) :=
    (hFR.comp hmp.measurable).aemeasurable
  rw [← hmp.lintegral_comp hFL, ← hmp.lintegral_comp hFR, lintegral_prod_symm _ hL, lintegral_prod_symm _ hR,
    ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun R => ?_
  simp only [hu0]
  rw [lintegral_const, measure_univ, mul_one]
  calc ENNReal.ofReal ((n : ℝ) - Q) * ENNReal.ofReal (k ^ 2 * ∑ q, ∑ a, g (u0 R) q a ^ 2)
      ≤ ENNReal.ofReal (d * ∑ q, ∑ a, (k * g (u0 R) q a) ^ 2) := by
        by_cases hnQ : (n : ℝ) - Q ≤ 0
        · rw [ENNReal.ofReal_of_nonpos hnQ, zero_mul]
          exact zero_le
        rw [← ENNReal.ofReal_mul (by linarith)]
        refine ENNReal.ofReal_le_ofReal ?_
        have hd : (n : ℝ) - Q ≤ d := sub_le_iff_le_add.mpr (by exact_mod_cast (by omega : n ≤ d + Q))
        have hsum : ∑ q, ∑ a, (k * g (u0 R) q a) ^ 2 = k ^ 2 * ∑ q, ∑ a, g (u0 R) q a ^ 2 := by
          simp [mul_pow, Finset.mul_sum]
        rw [hsum]
        exact mul_le_mul_of_nonneg_right hd (by positivity)
    _ ≤ ∫⁻ Z, ENNReal.ofReal (∑ q, ∑ l, (inner ℝ (b (Sum.inl l)) (WithLp.toLp 2 (c (u0 R) q))
          + ∑ a, k * g (u0 R) q a * Z a l) ^ 2) ∂Limits.weightLaw m d := weightLaw_shift_sum _ _
    _ ≤ _ := lintegral_mono fun Z => ENNReal.ofReal_le_ofReal (Finset.sum_le_sum fun q _ => by
          have := hbessel (fun j => c (u0 R) q j + Ops.linearT k (basisWeight b (Z, R)) (g (u0 R) q) j)
          simp only [hS] at this
          exact this)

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

end TensorEngine.Positivity
