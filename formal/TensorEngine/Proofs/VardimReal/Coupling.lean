import TensorEngine.Proofs.VardimReal.Profile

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
      · simp only [s', dite_eq_right he]; simp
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
    simp only [s', dite_eq_right he]; simp

variable [DecidableEq C]

/-- The coupled small path is the actual small evaluator on the cropped seeds. -/
def croppedExecution (h : ∀ c, n c ≤ N c) (W : WIdx S N → ℝ) (k : ℕ) :=
  execute S n (crop S h W) k

theorem croppedExecution_eq (h : ∀ c, n c ≤ N c) (W : WIdx S N → ℝ) (k : ℕ) :
    croppedExecution S h W k = execute S n (crop S h W) k := rfl

end TensorEngine.VardimReal

namespace TensorEngine.VardimReal

/-- The ratio of fused factors depends on the original matrix's source class. -/
def scale (small large : ℕ) : ℝ := Real.sqrt ((large : ℝ) / small)

theorem factor_ratio {small large : ℕ} (hs : 0 < small) (hl : 0 < large) :
    1 / Real.sqrt (small : ℝ) = scale small large * (1 / Real.sqrt (large : ℝ)) := by
  rw [scale, Real.sqrt_div (Nat.cast_nonneg _)]
  have hL : Real.sqrt (large : ℝ) ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hl)).ne'
  field_simp

/-- The normalization changes by at most twice the relative dimension loss. -/
theorem scale_bounds {small large : ℕ} (hs : 0 < small) (h : small ≤ large)
    {δ : ℝ} (hδ : 1 - (small : ℝ) / large ≤ δ) (hhalf : δ ≤ 1 / 2) :
    scale small large ≤ Real.sqrt 2 ∧ |scale small large - 1| ≤ 2 * δ := by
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
    have hfrac : (large : ℝ) / small - 1 ≤ 2 * δ := by
      have h1 := (le_div_iff₀ hl').1 (by linarith : 1 - δ ≤ (small : ℝ) / large)
      have h2 := (div_le_iff₀ hs').2 (by nlinarith [mul_nonneg hd0 (show 0 ≤ 2 * (small : ℝ) - large by nlinarith [(div_le_iff₀ hs').1 hratio])] : (large : ℝ) ≤ (1 + 2 * δ) * small)
      linarith
    nlinarith

abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)

def pad {a A : ℕ} (_h : a ≤ A) (x : Vec a) : Vec A :=
  WithLp.toLp 2 fun i => if hi : i.val < a then x ⟨i, hi⟩ else 0

def restrict {a A : ℕ} (h : a ≤ A) (x : Vec A) : Vec a :=
  WithLp.toLp 2 fun i => x (Fin.castLE h i)

def project {a A : ℕ} (h : a ≤ A) (x : Vec A) : Vec A := pad h (restrict h x)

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

private theorem sum_pad {a A : ℕ} (h : a ≤ A) (f : Fin A → ℝ) :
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

private theorem fold_sum (d : ℕ) (f : Fin d → ℝ) : Ops.sumFin d f = ∑ i, f i := by
  have hf : ∀ (l : List (Fin d)) (z : ℝ),
      l.foldl (fun z i => z + f i) z = z + (l.map f).sum := by
    intro l
    induction l with
    | nil => simp
    | cons i l ih => intro z; simp [ih, add_assoc]
  rw [Ops.sumFin, hf, Fin.sum_univ_def, zero_add]

/-- The executed forward primitive, viewed in Euclidean norm. -/
def mul {a b : ℕ} (α : ℝ) (W : Fin a → Fin b → ℝ) (x : Vec b) : Vec a :=
  WithLp.toLp 2 (Ops.linear α W x)

private theorem mul_apply {a b : ℕ} (α : ℝ) (W : Fin a → Fin b → ℝ) (x : Vec b) (i : Fin a) :
    mul α W x i = (∑ j, W i j * x j) * α := by
  simp [mul, Ops.linear, Ops.dot, fold_sum]

private theorem mul_subtract {a b : ℕ} (α : ℝ) (W : Fin a → Fin b → ℝ) (x z : Vec b) :
    mul α W (x - z) = mul α W x - mul α W z := by
  ext i
  simp [mul_apply, mul_sub, Finset.sum_sub_distrib, sub_mul]

private theorem pad_mul {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    (α lam : ℝ) (W : Fin A → Fin B → ℝ) (x : Vec b) :
    pad ha (mul (lam * α) (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x) =
      lam • project ha (mul α W (pad hb x)) := by
  ext i
  simp only [PiLp.smul_apply, smul_eq_mul]
  rw [project_apply]
  simp only [pad, PiLp.toLp_apply]
  split_ifs with hi
  · simp only [mul_apply]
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
theorem forward_identity {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    {s L : ℕ} (hs : 0 < s) (hL : 0 < L)
    (W : Fin A → Fin B → ℝ) (x : Vec b) (z : Vec B) :
    pad ha (mul (1 / Real.sqrt (s : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x) - mul (1 / Real.sqrt (L : ℝ)) W z =
      scale s L • project ha (mul (1 / Real.sqrt (L : ℝ)) W (pad hb x - z)) +
      (scale s L - 1) • project ha (mul (1 / Real.sqrt (L : ℝ)) W z) -
      (mul (1 / Real.sqrt (L : ℝ)) W z - project ha (mul (1 / Real.sqrt (L : ℝ)) W z)) := by
  rw [factor_ratio hs hL, pad_mul, mul_subtract]
  ext i
  simp only [PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul, project_apply]
  split_ifs <;> ring

private theorem transpose_mul {u v : ℕ} (α : ℝ) (V : Fin u → Fin v → ℝ) (q : Fin u → ℝ) :
    WithLp.toLp 2 (Ops.linearT α V q) = mul α (fun j i => V i j) (WithLp.toLp 2 q) := by
  ext i
  simp [Ops.linearT, Ops.dot, fold_sum, mul_apply, mul_comm]

/-- Equation (3.8) for the executed transpose, using the original source dimensions b and B. -/
theorem transpose_identity {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    (hb0 : 0 < b) (hB0 : 0 < B) (W : Fin A → Fin B → ℝ) (x : Vec a) (z : Vec A) :
    pad hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (b : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x)) -
      WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z) =
    scale b B • project hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W (pad ha x - z))) +
    (scale b B - 1) • project hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z)) -
    (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z) -
      project hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z))) := by
  simp_rw [transpose_mul, WithLp.toLp_sub, WithLp.toLp_ofLp]
  exact forward_identity hb ha hb0 hB0 (fun j i => W i j) x z

/-- The pathwise Euclidean perturbation bound under a large-matrix operator bound. -/
theorem forward_norm_bound {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    {s L : ℕ} (hs : 0 < s) (hL : 0 < L) (W : Fin A → Fin B → ℝ)
    (x : Vec b) (z : Vec B) (K : ℝ)
    (hK : ∀ v : Vec B, ‖mul (1 / Real.sqrt (L : ℝ)) W v‖ ≤ K * ‖v‖) :
    ‖pad ha (mul (1 / Real.sqrt (s : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x) - mul (1 / Real.sqrt (L : ℝ)) W z‖ ≤
    scale s L * K * ‖pad hb x - z‖ + |scale s L - 1| * ‖mul (1 / Real.sqrt (L : ℝ)) W z‖ +
      ‖mul (1 / Real.sqrt (L : ℝ)) W z - project ha (mul (1 / Real.sqrt (L : ℝ)) W z)‖ := by
  rw [forward_identity ha hb hs hL]
  have hp : 0 ≤ scale s L := Real.sqrt_nonneg _
  have hfirst : ‖scale s L • project ha (mul (1 / Real.sqrt (L : ℝ)) W (pad hb x - z))‖ ≤
      scale s L * K * ‖pad hb x - z‖ := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hp, mul_assoc]
    exact mul_le_mul_of_nonneg_left ((project_norm ha _).trans (hK _)) hp
  have hsecond : ‖(scale s L - 1) • project ha (mul (1 / Real.sqrt (L : ℝ)) W z)‖ ≤
      |scale s L - 1| * ‖mul (1 / Real.sqrt (L : ℝ)) W z‖ := by
    rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (project_norm ha _) (abs_nonneg _)
  exact (norm_sub_le _ _).trans
    ((add_le_add (norm_add_le _ _) le_rfl).trans (add_le_add (add_le_add hfirst hsecond) le_rfl))

/-- The same pathwise bound for transpose uses, with their original source normalization. -/
theorem transpose_norm_bound {a b A B : ℕ} (ha : a ≤ A) (hb : b ≤ B)
    (hb0 : 0 < b) (hB0 : 0 < B) (W : Fin A → Fin B → ℝ)
    (x : Vec a) (z : Vec A) (K : ℝ)
    (hK : ∀ v : Vec A, ‖WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W v)‖ ≤ K * ‖v‖) :
    ‖pad hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (b : ℝ))
      (fun i j => W (Fin.castLE ha i) (Fin.castLE hb j)) x)) -
      WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z)‖ ≤
    scale b B * K * ‖pad ha x - z‖ +
      |scale b B - 1| * ‖WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z)‖ +
      ‖WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z) -
        project hb (WithLp.toLp 2 (Ops.linearT (1 / Real.sqrt (B : ℝ)) W z))‖ := by
  simp_rw [transpose_mul, WithLp.toLp_ofLp] at hK ⊢
  exact forward_norm_bound hb ha hb0 hB0 (fun j i => W i j) x z K hK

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
#print axioms croppedExecution_eq
#print axioms factor_ratio
#print axioms scale_bounds
#print axioms forward_identity
#print axioms transpose_identity
#print axioms forward_norm_bound
#print axioms transpose_norm_bound
#print axioms strict_crop_witness

end TensorEngine.VardimReal




