/- The tail calculus of `CvR`: closure under the operations the row-average induction uses (sum, product, inverse,
   square root, sup norm, transport), each with the constants `rAdd`, `rSum`, `rMul`, `rInv`, `rSqrt`, `rScale` of
   `Defs.lean`, and nonnegativity / monotonicity of those constants. -/
import TensorEngine.Proofs.RatesGeneral.Defs

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

/-! ### Constants: nonnegativity and monotonicity -/

/-- Nonnegative tail constants. -/
abbrev RC.Nn (x : RC) : Prop := 0 ≤ x.A ∧ 0 ≤ x.B

/-- Componentwise order of tail constants. -/
abbrev RC.Le (x y : RC) : Prop := x.A ≤ y.A ∧ x.B ≤ y.B

lemma RC.Le.refl (x : RC) : x.Le x := ⟨le_rfl, le_rfl⟩

lemma RC.Le.trans {x y z : RC} (h : x.Le y) (h' : y.Le z) : x.Le z := ⟨h.1.trans h'.1, h.2.trans h'.2⟩

lemma rAdd_nonneg {x y : RC} (hx : x.Nn) (hy : y.Nn) : (rAdd x y).Nn :=
  ⟨by unfold rAdd; linarith [hx.1, hy.1], by unfold rAdd; linarith [hx.2, hy.2]⟩

lemma rSum_nonneg (m : ℕ) {x : RC} (hx : x.Nn) : (rSum m x).Nn :=
  ⟨mul_nonneg (by positivity) hx.1, mul_nonneg (Nat.cast_nonneg m) hx.2⟩

lemma rMul_nonneg {x y : RC} (Cb Db : ℝ) (hx : x.Nn) (hy : y.Nn) : (rMul x y Cb Db).Nn :=
  ⟨by unfold rMul; have := hx.1; have := hy.1; positivity, by unfold rMul; linarith [hx.2, hy.2, hy.1]⟩

lemma rInv_nonneg {x : RC} (lam : ℝ) (hx : x.Nn) : (rInv x lam).Nn :=
  ⟨by unfold rInv; have := hx.1; positivity, by unfold rInv; have := hx.1; have := hx.2; positivity⟩

lemma rSqrt_nonneg {x : RC} (lam : ℝ) (hx : x.Nn) : (rSqrt x lam).Nn :=
  ⟨by unfold rSqrt; have := hx.1; positivity, hx.2⟩

lemma rMax_nonneg {x y : RC} (hx : x.Nn) : (rMax x y).Nn :=
  ⟨hx.1.trans (le_max_left _ _), hx.2.trans (le_max_left _ _)⟩

lemma rScale_nonneg (m : ℕ) {x : RC} (hx : x.Nn) : (rScale m x).Nn :=
  ⟨mul_nonneg (Nat.cast_nonneg m) hx.1, mul_nonneg (Nat.cast_nonneg m) hx.2⟩

lemma rAdd_mono {x x' y y' : RC} (hx : x.Le x') (hy : y.Le y') : (rAdd x y).Le (rAdd x' y') :=
  ⟨by unfold rAdd; linarith [hx.1, hy.1], by unfold rAdd; linarith [hx.2, hy.2]⟩

lemma rSum_mono (m : ℕ) {x x' : RC} (h : x.Le x') : (rSum m x).Le (rSum m x') :=
  ⟨mul_le_mul_of_nonneg_left h.1 (by positivity), mul_le_mul_of_nonneg_left h.2 (Nat.cast_nonneg m)⟩

lemma rMul_mono {x x' y y' : RC} (Cb Db : ℝ) (hx : x.Le x') (hy : y.Le y') :
    (rMul x y Cb Db).Le (rMul x' y' Cb Db) := by
  refine ⟨?_, ?_⟩
  · unfold rMul
    have h1 := mul_le_mul_of_nonneg_right hx.1 (sq_nonneg (1 + Db))
    have h2 := mul_le_mul_of_nonneg_right hy.1 (sq_nonneg Cb)
    simp only
    linarith
  · unfold rMul
    linarith [hx.2, hy.2, hy.1]

lemma rInv_mono {x x' : RC} (lam : ℝ) (h : x.Le x') : (rInv x lam).Le (rInv x' lam) := by
  refine ⟨?_, ?_⟩
  · unfold rInv
    exact div_le_div_of_nonneg_right (by linarith [h.1]) (by positivity)
  · unfold rInv
    have := div_le_div_of_nonneg_right (by linarith [h.1] : 4 * x.A ≤ 4 * x'.A) (sq_nonneg lam)
    linarith [h.2]

lemma rSqrt_mono {x x' : RC} (lam : ℝ) (h : x.Le x') : (rSqrt x lam).Le (rSqrt x' lam) :=
  ⟨div_le_div_of_nonneg_right h.1 (sq_nonneg lam), h.2⟩

lemma rMax_mono {x x' y y' : RC} (hx : x.Le x') (hy : y.Le y') : (rMax x y).Le (rMax x' y') :=
  ⟨max_le_max hx.1 hy.1, max_le_max hx.2 hy.2⟩

lemma rMax_left (x y : RC) : x.Le (rMax x y) := ⟨le_max_left _ _, le_max_left _ _⟩

lemma rMax_right (x y : RC) : y.Le (rMax x y) := ⟨le_max_right _ _, le_max_right _ _⟩

lemma rScale_mono (m : ℕ) {x x' : RC} (h : x.Le x') : (rScale m x).Le (rScale m x') :=
  ⟨mul_le_mul_of_nonneg_left h.1 (Nat.cast_nonneg m), mul_le_mul_of_nonneg_left h.2 (Nat.cast_nonneg m)⟩

/-! ### Measure bookkeeping -/

lemma measure_union_ofReal {α : Type*} [MeasurableSpace α] (ν : Measure α) {s E₁ E₂ : Set α} (hs : s ⊆ E₁ ∪ E₂)
    {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (h₁ : ν E₁ ≤ ENNReal.ofReal a) (h₂ : ν E₂ ≤ ENNReal.ofReal b) :
    ν s ≤ ENNReal.ofReal (a + b) := by
  rw [ENNReal.ofReal_add ha hb]
  exact (measure_mono hs).trans ((measure_union_le _ _).trans (add_le_add h₁ h₂))

lemma measure_iUnion_ofReal {α ι : Type*} [MeasurableSpace α] [Fintype ι] (ν : Measure α) (E : ι → Set α) {b : ℝ}
    (h : ∀ i, ν (E i) ≤ ENNReal.ofReal b) : ν (⋃ i, E i) ≤ ENNReal.ofReal (Fintype.card ι * b) := by
  refine (measure_iUnion_fintype_le ν E).trans ?_
  calc ∑ i, ν (E i) ≤ ∑ _i : ι, ENNReal.ofReal b := Finset.sum_le_sum fun i _ => h i
    _ = ENNReal.ofReal (Fintype.card ι * b) := by
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      rcases le_or_gt 0 b with hb | hb
      · rw [ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
      · simp [ENNReal.ofReal_of_nonpos hb.le]

/-! ### Closure of `CvR` -/

section Closure

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
variable {X Y : ∀ n, Ω n → ℝ} {c d : ℝ} {x y : RC}

lemma CvR.mono (h : CvR μ X c x) {x' : RC} (hA : x.A ≤ x'.A) (hB : x.B ≤ x'.B) : CvR μ X c x' := by
  intro n hn t ht
  refine (h n hn t ht).trans (ENNReal.ofReal_le_ofReal ?_)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have : 0 < (n : ℝ) * t ^ 2 := by positivity
  gcongr

lemma CvR.const (c : ℝ) : CvR μ (fun _ _ => c) c ⟨0, 0⟩ := by
  intro n hn t ht
  have : {ω | t ≤ |c - c|} = (∅ : Set (Ω n)) := by
    ext ω
    simp [not_le.mpr ht]
  rw [this, measure_empty]
  exact bot_le

lemma CvR.congr (hXY : ∀ n ω, X n ω = Y n ω) (h : CvR μ X c x) : CvR μ Y c x := by
  intro n hn t ht
  simpa [hXY] using h n hn t ht

/-- A guarded term: the constant 0 when the guard fails. -/
lemma CvR.ite_const {p : Prop} [Decidable p] (h : p → CvR μ X c x) (hx : x.Nn) :
    CvR μ (fun n ω => if p then X n ω else 0) (if p then c else 0) x := by
  by_cases hp : p
  · simpa [hp] using h hp
  · simpa [hp] using (CvR.const (μ := μ) 0).mono hx.1 hx.2

lemma CvR.of_abs_le (h : CvR μ X c x) (hle : ∀ n ω, |Y n ω - d| ≤ |X n ω - c|) : CvR μ Y d x := by
  intro n hn t ht
  refine le_trans (measure_mono fun ω hω => ?_) (h n hn t ht)
  exact (hω : t ≤ _).trans (hle n ω)

/-- Transport along measure-preserving maps. -/
lemma CvR.transport {Ω' : ℕ → Type*} [∀ n, MeasurableSpace (Ω' n)] {μ' : ∀ n, Measure (Ω' n)}
    {f : ∀ n, Ω' n → Ω n} (hf : ∀ n, Measurable (f n)) (hmap : ∀ n, (μ' n).map (f n) = μ n)
    (h : CvR μ X c x) : CvR μ' (fun n ω => X n (f n ω)) c x := by
  intro n hn t ht
  have := Measure.le_map_apply (μ := μ' n) (hf n).aemeasurable {ω | t ≤ |X n ω - c|}
  rw [hmap n] at this
  exact this.trans (h n hn t ht)

/-- Events: Z − e splits into two pieces each of which is at least t / 2 when Z − e is at least t. -/
lemma CvR.of_split {Z : ∀ n, Ω n → ℝ} {e : ℝ} (hX : CvR μ X c x) (hY : CvR μ Y d y) (hx : x.Nn) (hy : y.Nn)
    (hZ : ∀ n ω t, 0 < t → t ≤ |Z n ω - e| → t / 2 ≤ |X n ω - c| ∨ t / 2 ≤ |Y n ω - d|) :
    CvR μ Z e (rAdd x y) := by
  intro n hn t ht
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have h2 : 0 < t / 2 := by positivity
  have hnt : 0 < (n : ℝ) * (t / 2) ^ 2 := by positivity
  refine (measure_union_ofReal (μ n) (E₁ := {ω | t / 2 ≤ |X n ω - c|}) (E₂ := {ω | t / 2 ≤ |Y n ω - d|})
    (fun ω hω => hZ n ω t ht hω) (by have := hx.1; have := hx.2; positivity)
    (by have := hy.1; have := hy.2; positivity) (hX n hn _ h2) (hY n hn _ h2)).trans (le_of_eq ?_)
  congr 1
  unfold rAdd
  field_simp
  ring

lemma CvR.add (hX : CvR μ X c x) (hY : CvR μ Y d y) (hx : x.Nn) (hy : y.Nn) :
    CvR μ (fun n ω => X n ω + Y n ω) (c + d) (rAdd x y) := by
  refine hX.of_split hY hx hy fun n ω t ht h => ?_
  by_contra hcon
  push Not at hcon
  have := abs_add_le (X n ω - c) (Y n ω - d)
  have e : X n ω + Y n ω - (c + d) = (X n ω - c) + (Y n ω - d) := by ring
  rw [e] at h
  linarith [hcon.1, hcon.2]

lemma CvR.sub (hX : CvR μ X c x) (hY : CvR μ Y d y) (hx : x.Nn) (hy : y.Nn) :
    CvR μ (fun n ω => X n ω - Y n ω) (c - d) (rAdd x y) := by
  refine hX.of_split hY hx hy fun n ω t ht h => ?_
  by_contra hcon
  push Not at hcon
  have := abs_sub (X n ω - c) (Y n ω - d)
  have e : X n ω - Y n ω - (c - d) = (X n ω - c) - (Y n ω - d) := by ring
  rw [e] at h
  linarith [hcon.1, hcon.2]

lemma CvR.finset_sum {m : ℕ} {X : Fin m → ∀ n, Ω n → ℝ} {c : Fin m → ℝ}
    (h : ∀ i, CvR μ (X i) (c i) x) (hx : x.Nn) :
    CvR μ (fun n ω => ∑ i, X i n ω) (∑ i, c i) (rSum m x) := by
  intro n hn t ht
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · have : {ω | t ≤ |∑ i : Fin 0, X i n ω - ∑ i : Fin 0, c i|} = (∅ : Set (Ω n)) := by
      ext ω
      simp [not_le.mpr ht]
    rw [this, measure_empty]
    exact bot_le
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have htm : 0 < t / m := by positivity
  have hnt : 0 < (n : ℝ) * (t / m) ^ 2 := by positivity
  have hsub : {ω | t ≤ |∑ i, X i n ω - ∑ i, c i|} ⊆ ⋃ i : Fin m, {ω | t / m ≤ |X i n ω - c i|} := by
    intro ω hω
    by_contra hcon
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_le] at hcon
    have h1 : |∑ i, X i n ω - ∑ i, c i| ≤ ∑ i, |X i n ω - c i| := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.abs_sum_le_sum_abs _ _
    have h2 : ∑ i, |X i n ω - c i| < ∑ _i : Fin m, t / m :=
      Finset.sum_lt_sum_of_nonempty ⟨⟨0, hm⟩, Finset.mem_univ _⟩ fun i _ => hcon i
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_div_cancel₀ _ hm'.ne'] at h2
    exact absurd (hω : t ≤ _) (not_le.mpr (h1.trans_lt h2))
  have hb : 0 ≤ x.A / (n * (t / m) ^ 2) + x.B / n := by have := hx.1; have := hx.2; positivity
  refine (measure_mono hsub).trans ((measure_iUnion_ofReal (μ n) _ fun i => h i n hn _ htm).trans
    (le_of_eq ?_))
  congr 1
  rw [Fintype.card_fin]
  unfold rSum
  field_simp

lemma CvR.mul {Cb Db : ℝ} (hX : CvR μ X c x) (hY : CvR μ Y d y) (hc : |c| ≤ Cb) (hd : |d| ≤ Db) (hx : x.Nn)
    (hy : y.Nn) : CvR μ (fun n ω => X n ω * Y n ω) (c * d) (rMul x y Cb Db) := by
  intro n hn t ht
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hD : 0 < 1 + Db := by linarith [abs_nonneg d]
  have h1 : 0 < t / (2 * (1 + Db)) := by positivity
  have hxA := hx.1
  have hxB := hx.2
  have hyA := hy.1
  have hyB := hy.2
  have hE1 : μ n {ω | t / (2 * (1 + Db)) ≤ |X n ω - c|} ≤
      ENNReal.ofReal (4 * (x.A * (1 + Db) ^ 2) / (n * t ^ 2) + x.B / n) := by
    refine (hX n hn _ h1).trans (le_of_eq ?_)
    congr 1
    field_simp
    ring
  have hE2 : μ n {ω | t / 2 ≤ |c| * |Y n ω - d|} ≤
      ENNReal.ofReal (4 * (y.A * Cb ^ 2) / (n * t ^ 2) + y.B / n) := by
    rcases eq_or_ne c 0 with rfl | hc0
    · have : {ω | t / 2 ≤ |(0 : ℝ)| * |Y n ω - d|} = (∅ : Set (Ω n)) := by
        ext ω
        simp only [abs_zero, zero_mul, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
        positivity
      rw [this, measure_empty]
      exact bot_le
    · have hcp : 0 < |c| := abs_pos.mpr hc0
      have h2 : 0 < t / (2 * |c|) := by positivity
      refine le_trans (measure_mono fun ω hω => ?_) ((hY n hn _ h2).trans (ENNReal.ofReal_le_ofReal ?_))
      · simp only [Set.mem_ofPred_eq] at hω ⊢
        rw [div_le_iff₀ (by positivity)]
        nlinarith
      · have hcb : |c| ^ 2 ≤ Cb ^ 2 := pow_le_pow_left₀ hcp.le hc 2
        have e : y.A / (n * (t / (2 * |c|)) ^ 2) = 4 * (y.A * |c| ^ 2) / (n * t ^ 2) := by
          field_simp
          ring
        rw [e]
        have : 0 < (n : ℝ) * t ^ 2 := by positivity
        have := mul_le_mul_of_nonneg_left hcb hyA
        gcongr
  have hE3 : μ n {ω | 1 ≤ |Y n ω - d|} ≤ ENNReal.ofReal (y.A / n + y.B / n) := by
    refine (hY n hn 1 one_pos).trans (le_of_eq ?_)
    congr 1
    ring
  have hsub : {ω | t ≤ |X n ω * Y n ω - c * d|} ⊆
      ({ω | t / (2 * (1 + Db)) ≤ |X n ω - c|} ∪ {ω | t / 2 ≤ |c| * |Y n ω - d|}) ∪
        {ω | 1 ≤ |Y n ω - d|} := by
    intro ω hω
    simp only [Set.mem_ofPred_eq] at hω
    simp only [Set.mem_union, Set.mem_ofPred_eq]
    by_contra hcon
    push Not at hcon
    obtain ⟨⟨hA, hB⟩, hC⟩ := hcon
    have e : X n ω * Y n ω - c * d = (X n ω - c) * Y n ω + c * (Y n ω - d) := by ring
    rw [e] at hω
    have h3 := abs_add_le ((X n ω - c) * Y n ω) (c * (Y n ω - d))
    rw [abs_mul, abs_mul] at h3
    have hY' : |Y n ω| ≤ 1 + Db := by
      have := abs_sub_abs_le_abs_sub (Y n ω) d
      linarith
    have h4 : |X n ω - c| * |Y n ω| ≤ |X n ω - c| * (1 + Db) :=
      mul_le_mul_of_nonneg_left hY' (abs_nonneg _)
    rw [lt_div_iff₀ (by positivity)] at hA
    linarith
  have hnn : 0 ≤ 4 * (x.A * (1 + Db) ^ 2) / (n * t ^ 2) + x.B / n := by positivity
  have hnn2 : 0 ≤ 4 * (y.A * Cb ^ 2) / (n * t ^ 2) + y.B / n := by positivity
  refine (measure_union_ofReal (μ n) hsub (add_nonneg hnn hnn2) (by positivity)
    (measure_union_ofReal (μ n) subset_rfl hnn hnn2 hE1 hE2) hE3).trans (le_of_eq ?_)
  congr 1
  unfold rMul
  field_simp
  ring

lemma CvR.inv {lam : ℝ} (hX : CvR μ X c x) (hlam : 0 < lam) (hc : lam ≤ |c|) (hx : x.Nn) :
    CvR μ (fun n ω => (X n ω)⁻¹) c⁻¹ (rInv x lam) := by
  intro n hn t ht
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hxA := hx.1
  have hxB := hx.2
  have hc0 : c ≠ 0 := fun h => by simp [h] at hc; linarith
  have hE1 : μ n {ω | lam / 2 ≤ |X n ω - c|} ≤ ENNReal.ofReal (4 * x.A / lam ^ 2 / n + x.B / n) := by
    refine (hX n hn _ (by positivity)).trans (le_of_eq ?_)
    congr 1
    field_simp
    ring
  have h2 : 0 < t * lam ^ 2 / 2 := by positivity
  have hE2 : μ n {ω | t * lam ^ 2 / 2 ≤ |X n ω - c|} ≤
      ENNReal.ofReal (4 * x.A / lam ^ 4 / (n * t ^ 2) + x.B / n) := by
    refine (hX n hn _ h2).trans (le_of_eq ?_)
    congr 1
    field_simp
    ring
  have hsub : {ω | t ≤ |(X n ω)⁻¹ - c⁻¹|} ⊆
      {ω | lam / 2 ≤ |X n ω - c|} ∪ {ω | t * lam ^ 2 / 2 ≤ |X n ω - c|} := by
    intro ω hω
    simp only [Set.mem_ofPred_eq] at hω
    simp only [Set.mem_union, Set.mem_ofPred_eq]
    by_contra hcon
    push Not at hcon
    obtain ⟨hA, hB⟩ := hcon
    have hXc : lam / 2 < |X n ω| := by
      have := abs_sub_abs_le_abs_sub c (X n ω)
      rw [abs_sub_comm] at this
      linarith
    have hX0 : X n ω ≠ 0 := fun h => by simp [h] at hXc; linarith
    have e : ((X n ω)⁻¹ - c⁻¹) * (X n ω * c) = c - X n ω := by field_simp
    have e' : |(X n ω)⁻¹ - c⁻¹| * (|X n ω| * |c|) = |X n ω - c| := by
      rw [← abs_mul, ← abs_mul, e, abs_sub_comm]
    have hprod : lam ^ 2 / 2 ≤ |X n ω| * |c| := by nlinarith
    have : t * (lam ^ 2 / 2) ≤ t * (|X n ω| * |c|) := mul_le_mul_of_nonneg_left hprod ht.le
    have : t * (|X n ω| * |c|) ≤ |(X n ω)⁻¹ - c⁻¹| * (|X n ω| * |c|) :=
      mul_le_mul_of_nonneg_right hω (by positivity)
    linarith
  refine (measure_union_ofReal (μ n) hsub (by positivity) (by positivity) hE1 hE2).trans (le_of_eq ?_)
  rw [add_comm (4 * x.A / lam ^ 2 / n + x.B / n)]
  congr 1
  unfold rInv
  field_simp
  ring

/-- |√a − √c| √c ≤ |a − c| for every real a and c > 0. -/
lemma abs_sqrt_sub_mul_le {a c : ℝ} (hc : 0 < c) : |Real.sqrt a - Real.sqrt c| * Real.sqrt c ≤ |a - c| := by
  have hs : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
  have hsc : Real.sqrt c ^ 2 = c := Real.sq_sqrt hc.le
  rcases le_or_gt 0 a with ha | ha
  · have hsa : Real.sqrt a ^ 2 = a := Real.sq_sqrt ha
    have e : a - c = (Real.sqrt a - Real.sqrt c) * (Real.sqrt a + Real.sqrt c) := by nlinarith
    rw [e, abs_mul, abs_of_nonneg (by positivity : 0 ≤ Real.sqrt a + Real.sqrt c)]
    exact mul_le_mul_of_nonneg_left (by linarith [Real.sqrt_nonneg a]) (abs_nonneg _)
  · rw [Real.sqrt_eq_zero_of_nonpos ha.le, zero_sub, abs_neg, abs_of_pos hs, abs_of_neg (by linarith)]
    nlinarith

lemma CvR.sqrt {lam : ℝ} (hX : CvR μ X c x) (hlam : 0 < lam) (hc : lam ≤ Real.sqrt c) :
    CvR μ (fun n ω => Real.sqrt (X n ω)) (Real.sqrt c) (rSqrt x lam) := by
  intro n hn t ht
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hcpos : 0 < c := Real.sqrt_pos.mp (hlam.trans_le hc)
  have htl : 0 < t * lam := by positivity
  refine le_trans (measure_mono fun ω hω => ?_) ((hX n hn _ htl).trans (le_of_eq ?_))
  · simp only [Set.mem_ofPred_eq] at hω ⊢
    have h1 := abs_sqrt_sub_mul_le (a := X n ω) hcpos
    have h2 : t * lam ≤ t * Real.sqrt c := mul_le_mul_of_nonneg_left hc ht.le
    have h3 : t * Real.sqrt c ≤ |Real.sqrt (X n ω) - Real.sqrt c| * Real.sqrt c :=
      mul_le_mul_of_nonneg_right hω (Real.sqrt_nonneg _)
    linarith
  · congr 1
    unfold rSqrt
    field_simp

lemma CvR.norm_le {k : ℕ} {θ : ∀ n, Ω n → (Fin k → Fin k → Fin 5 → ℝ)} {θ₀ : Fin k → Fin k → Fin 5 → ℝ}
    (h : ∀ s t q, CvR μ (fun n ω => θ n ω s t q) (θ₀ s t q) x) (hx : x.Nn) :
    CvR μ (fun n ω => ‖θ n ω - θ₀‖) 0 (rScale (k * k * 5) x) := by
  intro n hn t ht
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hsub : {ω | t ≤ |‖θ n ω - θ₀‖ - 0|} ⊆
      ⋃ i : Fin k × Fin k × Fin 5, {ω | t ≤ |θ n ω i.1 i.2.1 i.2.2 - θ₀ i.1 i.2.1 i.2.2|} := by
    intro ω hω
    by_contra hcon
    simp only [Set.mem_iUnion, not_exists, Set.mem_ofPred_eq, not_le, Prod.forall] at hcon
    have : ‖θ n ω - θ₀‖ < t := by
      refine (pi_norm_lt_iff ht).2 fun s => (pi_norm_lt_iff ht).2 fun s' => (pi_norm_lt_iff ht).2 fun q => ?_
      simpa [Real.norm_eq_abs] using hcon s s' q
    simp only [sub_zero, abs_norm, Set.mem_ofPred_eq] at hω
    exact absurd hω (not_le.mpr this)
  refine (measure_mono hsub).trans ((measure_iUnion_ofReal (μ n) _ fun i => h _ _ _ n hn t ht).trans
    (le_of_eq ?_))
  congr 1
  simp only [Fintype.card_prod, Fintype.card_fin]
  unfold rScale
  push_cast
  field_simp

end Closure

end TensorEngine.RatesGen
