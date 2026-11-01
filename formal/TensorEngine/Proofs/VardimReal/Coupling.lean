import Mathlib.Analysis.InnerProductSpace.Adjoint
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import TensorEngine.Proofs.VardimReal.Profile
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} (S : Spec C) {n N : C → ℕ}

def inclusion (h : ∀ c, n c ≤ N c) : WIdx S n → WIdx S N :=
  fun x => ⟨x.1, Fin.castLE (h _) x.2.1, Fin.castLE (h _) x.2.2⟩

def crop (h : ∀ c, n c ≤ N c) (W : WIdx S N → ℝ) : WIdx S n → ℝ :=
  fun x => W (inclusion S h x)

private theorem inclusion_injective (h : ∀ c, n c ≤ N c) :
    Function.Injective (inclusion S h) := by
  rintro ⟨w, i, j⟩ ⟨v, p, q⟩ he
  have hw : w = v := congrArg Sigma.fst he
  subst v
  have hp : i = p ∧ j = q := by simpa [inclusion] using he
  obtain ⟨hi, hj⟩ := hp
  subst p q
  rfl

/-- Top-left restriction preserves the iid standard Gaussian seed law. -/
theorem crop_measurePreserving (h : ∀ c, n c ≤ N c) :
    MeasurePreserving (crop S h) (law S N) (law S n) := by
  classical
  refine ⟨measurable_pi_iff.2 (fun _ => measurable_pi_apply _), ?_⟩
  symm
  apply Measure.pi_eq
  intro s hs
  rw [Measure.map_apply (f := crop S h) (measurable_pi_iff.2 (fun _ => measurable_pi_apply _))
    (MeasurableSet.univ_pi hs)]
  let κ := inclusion S h
  have hκ := inclusion_injective S h
  let s' : WIdx S N → Set ℝ := fun j => if he : ∃ i, κ i = j then s he.choose else Set.univ
  have hret : ∀ i, s' (κ i) = s i := by
    intro i
    have he : ∃ j, κ j = κ i := ⟨i, rfl⟩
    simp only [s', dite_eq_left he]
    rw [hκ he.choose_spec]
  have hpre : crop S h ⁻¹' Set.univ.pi s = Set.univ.pi s' := by
    ext W
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies]
    constructor
    · intro hW j
      by_cases he : ∃ i, κ i = j
      · obtain ⟨i, rfl⟩ := he
        rw [hret]
        exact hW i
      · simp only [s', dite_eq_right he]
        simp
    · intro hW i
      have := hW (κ i)
      rwa [hret] at this
  rw [hpre, law, Measure.pi_pi]
  rw [← Finset.prod_subset (Finset.subset_univ (Finset.univ.image κ))]
  · rw [Finset.prod_image (fun _ _ _ _ he => hκ he)]
    exact Finset.prod_congr rfl fun i _ => by rw [hret]
  · intro j _ hj
    have he : ¬ ∃ i, κ i = j := fun ⟨i, hi⟩ =>
      hj (Finset.mem_image.2 ⟨i, Finset.mem_univ _, hi⟩)
    simp only [s', dite_eq_right he]
    simp

/-- The ratio of fused factors depends on the original matrix's source class. -/
def scale (small large : ℕ) : ℝ := Real.sqrt ((large : ℝ) / small)

theorem factor_ratio {small large : ℕ} (hl : 0 < large) :
    1 / Real.sqrt (small : ℝ) = scale small large * (1 / Real.sqrt (large : ℝ)) := by
  rw [scale, Real.sqrt_div (Nat.cast_nonneg _)]
  have hL : Real.sqrt (large : ℝ) ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hl)).ne'
  field_simp

/-- The normalization changes by at most the relative dimension loss. -/
theorem scale_bounds {small large : ℕ} (hs : 0 < small) (h : small ≤ large)
    {δ : ℝ} (hδ : 1 - (small : ℝ) / large ≤ δ) (hhalf : δ ≤ 1 / 2) :
    scale small large ≤ Real.sqrt 2 ∧ |scale small large - 1| ≤ δ := by
  have hs' : (0 : ℝ) < small := by exact_mod_cast hs
  have hl' : (0 : ℝ) < large := lt_of_lt_of_le hs' (by exact_mod_cast h)
  have hn : (small : ℝ) ≤ large := by exact_mod_cast h
  have hd0 : 0 ≤ δ := le_trans (sub_nonneg.2 ((div_le_one hl').2 hn)) hδ
  have hratio : (large : ℝ) / small ≤ 2 := by
    have := (le_div_iff₀ hl').1 (by linarith : (1 : ℝ) / 2 ≤ (small : ℝ) / large)
    apply (div_le_iff₀ hs').2
    linarith
  have hlow : 1 ≤ scale small large := by
    rw [scale, Real.le_sqrt (by norm_num) (div_nonneg hl'.le hs'.le)]
    simpa using (one_le_div hs').2 hn
  have hsq : scale small large ^ 2 = (large : ℝ) / small :=
    Real.sq_sqrt (div_nonneg hl'.le hs'.le)
  constructor
  · exact Real.sqrt_le_sqrt hratio
  · rw [abs_of_nonneg (by linarith)]
    have h1 := (le_div_iff₀ hl').1 (by linarith : 1 - δ ≤ (small : ℝ) / large)
    have he : scale small large ^ 2 * small = (large : ℝ) := by
      rw [hsq, div_mul_cancel₀ _ hs'.ne']
    have hd : 0 ≤ δ * (1 - δ - δ ^ 2) := mul_nonneg hd0 (by nlinarith)
    have hh : (large : ℝ) ≤ (1 + δ) ^ 2 * small := by
      have hm := mul_le_mul_of_nonneg_left h1 (sq_nonneg (1 + δ))
      have ht := mul_nonneg hl'.le hd
      nlinarith
    have hu : scale small large ≤ 1 + δ :=
      (sq_le_sq₀ (show 0 ≤ scale small large from Real.sqrt_nonneg _) (by linarith)).1 (by nlinarith)
    linarith

abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)

def pad {a A : ℕ} (x : Vec a) : Vec A :=
  WithLp.toLp 2 fun i => if hi : i.val < a then x ⟨i, hi⟩ else 0

def restrict {a A : ℕ} (h : a ≤ A) (x : Vec A) : Vec a :=
  WithLp.toLp 2 fun i => x (Fin.castLE h i)

def project {a A : ℕ} (h : a ≤ A) (x : Vec A) : Vec A := pad (restrict h x)

private theorem project_apply {a A : ℕ} (h : a ≤ A) (x : Vec A) (i : Fin A) :
    project h x i = if i.val < a then x i else 0 := by
  simp only [project, pad, restrict, PiLp.toLp_apply]
  split_ifs with hi
  · rfl
  · rfl

private theorem project_norm {a A : ℕ} (h : a ≤ A) (x : Vec A) : ‖project h x‖ ≤ ‖x‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).1
  simp only [EuclideanSpace.real_norm_sq_eq]
  apply Finset.sum_le_sum
  intro i _
  rw [project_apply]
  split_ifs
  · exact le_rfl
  · simpa using sq_nonneg (x i)

/-- Zero padding preserves the sum over the retained coordinates. -/
theorem sum_pad {a A : ℕ} (h : a ≤ A) (f : Fin A → ℝ) :
    (∑ i : Fin A, if i.val < a then f i else 0) = ∑ i : Fin a, f (Fin.castLE h i) := by
  rw [← Finset.sum_filter]
  have he : (Finset.univ.filter fun i : Fin A => i.val < a) =
      Finset.univ.map (Fin.castLEEmb h) := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_map, Fin.castLEEmb_apply]
    constructor
    · intro hi
      exact ⟨⟨i, hi⟩, Fin.ext rfl⟩
    · rintro ⟨j, rfl⟩
      exact j.isLt
  rw [he, Finset.sum_map]
  rfl

/-- The executed forward primitive, viewed in Euclidean norm. -/
def linearE {a b : ℕ} (α : ℝ) (W : Fin a → Fin b → ℝ) (x : Vec b) : Vec a :=
  WithLp.toLp 2 (Ops.linear α W x)

theorem linearE_apply {a b : ℕ} (α : ℝ) (W : Fin a → Fin b → ℝ) (x : Vec b) (i : Fin a) :
    linearE α W x i = (∑ j, W i j * x j) * α := by
  simp [linearE, Ops.linear_apply]

private theorem linearE_subtract {a b : ℕ} (α : ℝ) (W : Fin a → Fin b → ℝ) (x z : Vec b) :
    linearE α W (x - z) = linearE α W x - linearE α W z := by
  ext i
  simp [linearE_apply, mul_sub, Finset.sum_sub_distrib, sub_mul]

private theorem pad_linearE {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    (α lam : ℝ) (W : Fin A → Fin B → ℝ) (x : Vec b) :
    pad (linearE (lam * α) (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x) =
      lam • project ha (linearE α W (pad x)) := by
  ext i
  simp only [PiLp.smul_apply, smul_eq_mul]
  rw [project_apply]
  simp only [pad, PiLp.toLp_apply]
  split_ifs with hi
  · simp only [linearE_apply]
    have he : (∑ j : Fin B, W i j * (if hj : j.val < b then x ⟨j, hj⟩ else 0)) =
        ∑ j : Fin b, W i (Fin.castLE hb j) * x j := by
      simp_rw [mul_dite, mul_zero]
      convert sum_pad hb (fun j => W i j * (if hj : j.val < b then x ⟨j, hj⟩ else 0)) using 1
      · apply Finset.sum_congr rfl
        intro j _
        split_ifs <;> simp_all
      · apply Finset.sum_congr rfl
        intro j _
        simp [j.isLt]
    rw [he]
    change (∑ j, W i (Fin.castLE hb j) * x j) * (lam * α) =
      lam * ((∑ j, W i (Fin.castLE hb j) * x j) * α)
    ring
  · simp

/-- Equation (3.8) for a forward dense primitive, with arbitrary dependent inputs. -/
private theorem primitive_identity {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    {s L : ℕ} (hL : 0 < L)
    (W : Fin A → Fin B → ℝ) (x : Vec b) (z : Vec B) :
    pad (linearE (1 / Real.sqrt (s : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x) - linearE (1 / Real.sqrt (L : ℝ)) W z =
      scale s L • project ha (linearE (1 / Real.sqrt (L : ℝ)) W (pad x - z)) +
      (scale s L - 1) • project ha (linearE (1 / Real.sqrt (L : ℝ)) W z) -
      (linearE (1 / Real.sqrt (L : ℝ)) W z - project ha (linearE (1 / Real.sqrt (L : ℝ)) W z)) := by
  rw [factor_ratio hL, pad_linearE, linearE_subtract]
  ext i
  simp only [PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, project_apply]
  split_ifs <;> ring

/-- Equation (3.8), normalized by the actual source dimensions. -/
private theorem forward_identity {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    (hB0 : 0 < B)
    (W : Fin A → Fin B → ℝ) (x : Vec b) (z : Vec B) :
    pad (linearE (1 / Real.sqrt (b : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x) - linearE (1 / Real.sqrt (B : ℝ)) W z =
      scale b B • project ha (linearE (1 / Real.sqrt (B : ℝ)) W (pad x - z)) +
      (scale b B - 1) • project ha (linearE (1 / Real.sqrt (B : ℝ)) W z) -
      (linearE (1 / Real.sqrt (B : ℝ)) W z - project ha (linearE (1 / Real.sqrt (B : ℝ)) W z)) :=
  primitive_identity ha hb hB0 W x z

private theorem transpose_linearE {u v : ℕ} (α : ℝ) (V : Fin u → Fin v → ℝ) (q : Fin u → ℝ) :
    WithLp.toLp 2 (Ops.linearT α V q) = linearE α (fun j i => V i j) (WithLp.toLp 2 q) := by
  ext i
  simp [Ops.linearT_apply, linearE_apply, mul_comm]

/-- Equation (3.8) for the executed transpose, using the original source dimensions b and B. -/
private theorem transpose_identity {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    (hB0 : 0 < B) (W : Fin A → Fin B → ℝ) (x : Vec a) (z : Vec A) :
    pad (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (b : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x)) -
      WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z) =
    scale b B • project hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W (pad (A := A) x - z))) +
    (scale b B - 1) • project hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z)) -
    (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z) -
      project hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z))) := by
  simp_rw [transpose_linearE, WithLp.toLp_sub, WithLp.toLp_ofLp]
  exact primitive_identity hb ha hB0 (fun j i => W i j) x z

/-- The pathwise Euclidean perturbation bound under a large-matrix operator bound. -/
private theorem primitive_norm_bound {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    {s L : ℕ} (hL : 0 < L) (W : Fin A → Fin B → ℝ)
    (x : Vec b) (z : Vec B) (K : ℝ)
    (hK : ∀ v : Vec B, ‖linearE (1 / Real.sqrt (L : ℝ)) W v‖ ≤ K * ‖v‖) :
    ‖pad (linearE (1 / Real.sqrt (s : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x) - linearE (1 / Real.sqrt (L : ℝ)) W z‖ ≤
    scale s L * K * ‖pad x - z‖ + |scale s L - 1| * ‖linearE (1 / Real.sqrt (L : ℝ)) W z‖ +
      ‖linearE (1 / Real.sqrt (L : ℝ)) W z - project ha (linearE (1 / Real.sqrt (L : ℝ)) W z)‖ := by
  rw [primitive_identity ha hb hL]
  have hp : 0 ≤ scale s L := Real.sqrt_nonneg _
  have hfirst : ‖scale s L • project ha (linearE (1 / Real.sqrt (L : ℝ)) W (pad x - z))‖ ≤
      scale s L * K * ‖pad x - z‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hp, mul_assoc]
    exact mul_le_mul_of_nonneg_left ((project_norm ha _).trans (hK _)) hp
  have hsecond : ‖(scale s L - 1) • project ha (linearE (1 / Real.sqrt (L : ℝ)) W z)‖ ≤
      |scale s L - 1| * ‖linearE (1 / Real.sqrt (L : ℝ)) W z‖ := by
    rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (project_norm ha _) (abs_nonneg _)
  exact (norm_sub_le _ _).trans
    ((add_le_add (norm_add_le _ _) le_rfl).trans (add_le_add (add_le_add hfirst hsecond) le_rfl))

/-- The forward error bound uses the actual source dimensions. -/
private theorem forward_norm_bound {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    (hB0 : 0 < B) (W : Fin A → Fin B → ℝ)
    (x : Vec b) (z : Vec B) (K : ℝ)
    (hK : ∀ v : Vec B, ‖linearE (1 / Real.sqrt (B : ℝ)) W v‖ ≤ K * ‖v‖) :
    ‖pad (linearE (1 / Real.sqrt (b : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x) - linearE (1 / Real.sqrt (B : ℝ)) W z‖ ≤
    scale b B * K * ‖pad x - z‖ + |scale b B - 1| * ‖linearE (1 / Real.sqrt (B : ℝ)) W z‖ +
      ‖linearE (1 / Real.sqrt (B : ℝ)) W z - project ha (linearE (1 / Real.sqrt (B : ℝ)) W z)‖ :=
  primitive_norm_bound ha hb hB0 W x z K hK

private theorem linearE_matrix {a b : ℕ} (α : ℝ) (W : Fin a → Fin b → ℝ) (x : Vec b) :
    (Matrix.toEuclideanLin (Matrix.of (fun i j => W i j * α))) x = linearE α W x := by
  ext i
  simp only [Matrix.toEuclideanLin, Matrix.toLpLin_apply, PiLp.toLp_apply, Matrix.mulVec, dotProduct,
    Matrix.of_apply, linearE_apply]
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro j _
  ring

/-- A single forward operator bound controls the transpose through the isometric adjoint. -/
theorem transpose_operator_bound {A B : ℕ} (α : ℝ) (W : Fin A → Fin B → ℝ)
    {K : ℝ} (hK0 : 0 ≤ K)
    (hK : ∀ v : Vec B, ‖linearE α W v‖ ≤ K * ‖v‖) (v : Vec A) :
    ‖WithLp.toLp 2 (Ops.linearT α W v)‖ ≤ K * ‖v‖ := by
  let T := (Matrix.toEuclideanLin (Matrix.of (fun i j => W i j * α))).toContinuousLinearMap
  have hT : ‖T‖ ≤ K := T.opNorm_le_bound hK0 (by simpa [T, linearE_matrix] using hK)
  have he : WithLp.toLp 2 (Ops.linearT α W v) = T.adjoint v := by
    rw [transpose_linearE]
    change _ = (Matrix.toEuclideanLin (Matrix.of (fun i j => W i j * α))).toContinuousLinearMap.adjoint v
    rw [← LinearMap.adjoint_toContinuousLinearMap, ← Matrix.toEuclideanLin_conjTranspose_eq_adjoint]
    have hm : (Matrix.of (fun i j => W i j * α)).conjTranspose =
        Matrix.of (fun j i => W i j * α) := by
      ext i j
      simp
    rw [hm]
    exact (linearE_matrix α (fun j i => W i j) v).symm
  rw [he]
  exact (T.adjoint.le_opNorm v).trans
    (mul_le_mul_of_nonneg_right ((ContinuousLinearMap.adjoint.norm_map T).le.trans hT) (norm_nonneg _))

/-- The same pathwise bound for transpose uses, with their original source normalization. -/
private theorem transpose_norm_bound {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    (hB0 : 0 < B) (W : Fin A → Fin B → ℝ)
    (x : Vec a) (z : Vec A) (K : ℝ) (hK0 : 0 ≤ K)
    (hK : ∀ v : Vec B, ‖linearE (1 / Real.sqrt (B : ℝ)) W v‖ ≤ K * ‖v‖) :
    ‖pad (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (b : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x)) -
      WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z)‖ ≤
    scale b B * K * ‖pad x - z‖ +
      |scale b B - 1| * ‖WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z)‖ +
      ‖WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z) -
        project hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z))‖ := by
  have hT := transpose_operator_bound (1 / Real.sqrt (B : ℝ)) W hK0 hK
  simp_rw [transpose_linearE, WithLp.toLp_ofLp] at hT ⊢
  exact primitive_norm_bound hb ha hB0 (fun j i => W i j) x z K hT

section Instructions

variable [DecidableEq C]

/-- The actual scalar input in its Euclidean coordinate space. -/
def inputE (n : C → ℕ) {k : ℕ} (G : Fin k → ℕ → ℝ) : Vec (n (S.inputClass k)) :=
  WithLp.toLp 2 fun i => input S n G i

/-- The actual executed instruction in its Euclidean coordinate space. -/
def nextE (n : C → ℕ) (W : WIdx S n → ℝ) {k : ℕ} (G : Fin k → ℕ → ℝ) :
    Vec (n (S.outputClass k)) := WithLp.toLp 2 fun i => next S n W G i

private theorem extend_fin {d : ℕ} (x : Fin d → ℝ) (i : Fin d) : extend x i = x i :=
  dite_eq_left i.isLt

omit [DecidableEq C] in
@[simp] theorem matrix_crop (h : ∀ c, n c ≤ N c) (W : WIdx S N → ℝ) (w : Fin S.M) :
    matrix S (crop S h W) w =
      fun i j => matrix S W w (Fin.castLE (h _) i) (Fin.castLE (h _) j) := rfl

/-- Equation (3.8) checked against the forward branch of the executed instruction. -/
theorem next_forward_identity (h : ∀ c, n c ≤ N c) (hN : ∀ c, 0 < N c)
    (W : WIdx S N → ℝ) {k : ℕ} (G H : Fin k → ℕ → ℝ) (htr : S.tr k = false) :
    let w := S.mat k
    let x : Vec (n (S.source w)) := WithLp.toLp 2 fun i =>
      inputE S n G ⟨i, by simpa only [Spec.inputClass, htr, Bool.false_eq_true, ite_false, ite_true] using i.isLt⟩
    let z : Vec (N (S.source w)) := WithLp.toLp 2 fun i =>
      inputE S N H ⟨i, by simpa only [Spec.inputClass, htr, Bool.false_eq_true, ite_false, ite_true] using i.isLt⟩
    let y : Vec (n (S.target w)) := WithLp.toLp 2 fun i =>
      nextE S n (crop S h W) G
        ⟨i, by simpa only [Spec.outputClass, htr, Bool.false_eq_true, ite_false, ite_true] using i.isLt⟩
    let v : Vec (N (S.target w)) := WithLp.toLp 2 fun i =>
      nextE S N W H ⟨i, by simpa only [Spec.outputClass, htr, Bool.false_eq_true, ite_false, ite_true] using i.isLt⟩
    let lam := scale (n (S.source w)) (N (S.source w))
    pad y - v = lam • project (h (S.target w))
      (linearE (factor S N w) (matrix S W w) (pad x - z)) +
      (lam - 1) • project (h (S.target w)) v - (v - project (h (S.target w)) v) := by
  have he := forward_identity (h (S.target (S.mat k))) (h (S.source (S.mat k)))
    (hN _) (matrix S W (S.mat k))
    (WithLp.toLp 2 fun i => input S n G i) (WithLp.toLp 2 fun i => input S N H i)
  simp only [linearE] at he
  unfold Ops.linear Ops.dot at he
  simp only [Ops.sumFin_eq_sum] at he
  simp only [nextE, inputE, next, Spec.outputClass, Spec.inputClass, htr, Bool.false_eq_true, ite_false, extend_fin,
    factor, matrix_crop, linearE, PiLp.toLp_apply]
  unfold Ops.linear Ops.dot
  simpa only [Ops.sumFin_eq_sum, one_div, WithLp.ofLp_sub, Pi.sub_apply, PiLp.toLp_apply] using he

/-- Equation (3.8) checked against the transpose branch with the original fan-in. -/
theorem next_transpose_identity (h : ∀ c, n c ≤ N c) (hN : ∀ c, 0 < N c)
    (W : WIdx S N → ℝ) {k : ℕ} (G H : Fin k → ℕ → ℝ) (htr : S.tr k = true) :
    let w := S.mat k
    let x : Vec (n (S.target w)) := WithLp.toLp 2 fun i =>
      inputE S n G ⟨i, by simpa only [Spec.inputClass, htr, Bool.false_eq_true, ite_false, ite_true] using i.isLt⟩
    let z : Vec (N (S.target w)) := WithLp.toLp 2 fun i =>
      inputE S N H ⟨i, by simpa only [Spec.inputClass, htr, Bool.false_eq_true, ite_false, ite_true] using i.isLt⟩
    let y : Vec (n (S.source w)) := WithLp.toLp 2 fun i =>
      nextE S n (crop S h W) G
        ⟨i, by simpa only [Spec.outputClass, htr, Bool.false_eq_true, ite_false, ite_true] using i.isLt⟩
    let v : Vec (N (S.source w)) := WithLp.toLp 2 fun i =>
      nextE S N W H ⟨i, by simpa only [Spec.outputClass, htr, Bool.false_eq_true, ite_false, ite_true] using i.isLt⟩
    let lam := scale (n (S.source w)) (N (S.source w))
    pad y - v = lam • project (h (S.source w))
      (WithLp.toLp 2 (Ops.linearT (factor S N w) (matrix S W w) (pad (A := N (S.target w)) x - z))) +
      (lam - 1) • project (h (S.source w)) v - (v - project (h (S.source w)) v) := by
  have he := transpose_identity (h (S.target (S.mat k))) (h (S.source (S.mat k)))
    (hN _) (matrix S W (S.mat k))
    (WithLp.toLp 2 fun i => input S n G i) (WithLp.toLp 2 fun i => input S N H i)
  unfold Ops.linearT Ops.dot at he
  simp only [Ops.sumFin_eq_sum] at he
  simp only [nextE, inputE, next, Spec.outputClass, Spec.inputClass, htr, ite_true, extend_fin,
    factor, matrix_crop, PiLp.toLp_apply]
  unfold Ops.linearT Ops.dot
  simpa only [Ops.sumFin_eq_sum, one_div, WithLp.ofLp_sub, Pi.sub_apply, PiLp.toLp_apply] using he

/-- One operator event per original matrix controls either executed orientation. -/
theorem next_norm_bound (h : ∀ c, n c ≤ N c) (hN : ∀ c, 0 < N c)
    (W : WIdx S N → ℝ) {k : ℕ} (G H : Fin k → ℕ → ℝ) (K : ℝ) (hK0 : 0 ≤ K)
    (hK : ∀ v, ‖linearE (factor S N (S.mat k)) (matrix S W (S.mat k)) v‖ ≤ K * ‖v‖) :
    ‖pad (nextE S n (crop S h W) G) - nextE S N W H‖ ≤
      scale (n (S.source (S.mat k))) (N (S.source (S.mat k))) * K *
        ‖pad (inputE S n G) - inputE S N H‖ +
      |scale (n (S.source (S.mat k))) (N (S.source (S.mat k))) - 1| * ‖nextE S N W H‖ +
      ‖nextE S N W H - project (h (S.outputClass k)) (nextE S N W H)‖ := by
  unfold nextE inputE Spec.outputClass Spec.inputClass
  cases htr : S.tr k
  · have he := forward_norm_bound (h (S.target (S.mat k))) (h (S.source (S.mat k)))
      (hN _) (matrix S W (S.mat k))
      (WithLp.toLp 2 fun i => input S n G i) (WithLp.toLp 2 fun i => input S N H i) K hK
    simp only [linearE] at he
    unfold Ops.linear Ops.dot at he
    simp only [Ops.sumFin_eq_sum] at he
    simpa [nextE, inputE, next, Spec.outputClass, Spec.inputClass, htr, extend_fin,
      factor, matrix_crop, linearE, Ops.linear, Ops.dot, Ops.sumFin_eq_sum] using he
  · have he := transpose_norm_bound (h (S.target (S.mat k))) (h (S.source (S.mat k)))
      (hN _) (matrix S W (S.mat k))
      (WithLp.toLp 2 fun i => input S n G i) (WithLp.toLp 2 fun i => input S N H i) K hK0 hK
    unfold Ops.linearT Ops.dot at he
    simp only [Ops.sumFin_eq_sum] at he
    simpa [nextE, inputE, next, Spec.outputClass, Spec.inputClass, htr, extend_fin,
      factor, matrix_crop, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum] using he

end Instructions

/-- A rectangular matrix joining two distinct dimension classes. -/
def witnessSpec : Spec Bool where
  M := 1
  source := fun _ => false
  target := fun _ => true
  mat := fun _ => 0
  tr := fun _ => false
  σ := fun _ => 1
  φ := fun _ _ _ => 1
  ψ := fun _ _ _ => 0
  momentClass := fun _ => false

def witnessSmall (c : Bool) : ℕ := if c then 2 else 1
def witnessLarge (c : Bool) : ℕ := if c then 3 else 2

/-- Strict cropping is nondegenerate in both dimension classes and preserves the law. -/
theorem strict_crop_witness :
    (∀ c, 0 < witnessSmall c ∧ witnessSmall c < witnessLarge c) ∧
    witnessSmall ≠ witnessLarge ∧
    ∃ h : ∀ c, witnessSmall c ≤ witnessLarge c,
      MeasurePreserving (crop witnessSpec h) (law witnessSpec witnessLarge) (law witnessSpec witnessSmall) := by
  have h : ∀ c, witnessSmall c ≤ witnessLarge c := by
    intro c
    cases c <;> norm_num [witnessSmall, witnessLarge]
  refine ⟨?_, ?_, h, crop_measurePreserving witnessSpec h⟩
  · intro c
    cases c <;> norm_num [witnessSmall, witnessLarge]
  · intro he
    have := congrFun he false
    norm_num [witnessSmall, witnessLarge] at this

#print axioms crop_measurePreserving
#print axioms scale_bounds
#print axioms transpose_operator_bound
#print axioms next_forward_identity
#print axioms next_transpose_identity
#print axioms next_norm_bound
#print axioms strict_crop_witness

end TensorEngine.VardimReal
