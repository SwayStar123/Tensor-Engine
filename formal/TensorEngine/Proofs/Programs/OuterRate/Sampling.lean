import Mathlib.Analysis.MeanInequalities
import Mathlib.MeasureTheory.Integral.Pi
import TensorEngine.Proofs.Programs.OuterRate.Complete
import TensorEngine.Proofs.Programs.OuterRate.Program
import TensorEngine.Proofs.Programs.Univ.Apriori.Count
import TensorEngine.Proofs.StableDegree.Moments.Det

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

private lemma card_labels_le_of_repeated {n p : ℕ} (a : Fin (2 * p) → Fin n)
    (ha : ∀ i, ∃ j, i ≠ j ∧ a i = a j) : (Finset.univ.image a).card ≤ p := by
  classical
  let fiber (b : Fin n) := Finset.univ.filter fun i => a i = b
  -- A position carrying b and its distinct partner both belong to the fiber.
  have hfiber (b : Fin n) (hb : b ∈ Finset.univ.image a) : 2 ≤ (fiber b).card := by
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hb
    obtain ⟨j, hij, heq⟩ := ha i
    apply Finset.one_lt_card.mpr
    exact ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩,
      j, Finset.mem_filter.mpr ⟨Finset.mem_univ _, heq.symm⟩, hij⟩
  -- The fibers partition the 2p positions, charging at least two to each label.
  have h : (Finset.univ.image a).card * 2 ≤ 2 * p := calc
    _ = ∑ _b ∈ Finset.univ.image a, 2 := by rw [Finset.sum_const, Nat.nsmul_eq_mul]
    _ ≤ ∑ b ∈ Finset.univ.image a, (fiber b).card := Finset.sum_le_sum hfiber
    _ = 2 * p := by
      simpa only [fiber, Finset.card_univ, Fintype.card_fin] using
        (Finset.card_eq_sum_card_image a Finset.univ).symm
  omega

/-- P74 (1), only index words using each of their labels at least twice can survive centering. -/
theorem card_repeated_words_le (n p : ℕ) (hp : 0 < p) :
    (Finset.univ.filter (fun a : Fin (2 * p) → Fin n =>
      ∀ i, ∃ j, i ≠ j ∧ a i = a j)).card ≤ (2 * p) ^ (2 * p) * n ^ p := by
  classical
  let Code := (Fin (2 * p) → Fin p) × (Fin p → Fin n)
  calc
    _ ≤ (Finset.univ : Finset Code).card := by
      -- Decode a word by looking up the label stored at each position's slot.
      apply Finset.card_le_card_of_surjOn (fun c : Code => c.2 ∘ c.1)
      intro a ha
      let labels := Finset.univ.image a
      have hcard : Fintype.card ↥labels ≤ Fintype.card (Fin p) := by
        simpa only [Fintype.card_coe, Fintype.card_fin] using
          card_labels_le_of_repeated a (Finset.mem_filter.mp ha).2
      obtain ⟨slot⟩ := Function.Embedding.nonempty_of_card_le hcard
      let used (i : Fin (2 * p)) : ↥labels := ⟨a i, Finset.mem_image_of_mem a (Finset.mem_univ i)⟩
      -- Fill unused slots with the first label of this word, even when n < p.
      let pad : Fin p → Fin n := fun _ => a ⟨0, by omega⟩
      let table : Fin p → Fin n := Function.extend slot Subtype.val pad
      refine ⟨(fun i => slot (used i), table), Finset.mem_univ _, ?_⟩
      funext i
      exact slot.injective.extend_apply Subtype.val pad (used i)
    _ = p ^ (2 * p) * n ^ p := by
      simp only [Code, Finset.card_univ, Fintype.card_prod, Fintype.card_fun, Fintype.card_fin]
    _ ≤ (2 * p) ^ (2 * p) * n ^ p :=
      Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (show p ≤ 2 * p by omega) _)

private lemma word_moment {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {d : ℕ} (hd : 0 < d) {Z : Fin d → Ω → ℝ} {M : ℝ}
    (hm : ∀ t, AEStronglyMeasurable (Z t) μ)
    (hi : ∀ t, Integrable (fun x => |Z t x| ^ d) μ)
    (hb : ∀ t, (∫ x, |Z t x| ^ d ∂μ) ≤ M) :
    Integrable (fun x => ∏ t, Z t x) μ ∧ (∫ x, ∏ t, Z t x ∂μ) ≤ M := by
  classical
  have hd' : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hd.ne'
  -- Equal-weight AM–GM bounds a monomial even when some of its factors coincide.
  have hdom (x : Ω) : |∏ t, Z t x| ≤ (d : ℝ)⁻¹ * ∑ t, |Z t x| ^ d := by
    have h := Real.geom_mean_le_arith_mean_weighted Finset.univ
      (fun _ : Fin d => (d : ℝ)⁻¹) (fun t => |Z t x| ^ d)
      (fun _ _ => by positivity) (by simp [nsmul_eq_mul, hd']) (fun _ _ => by positivity)
    have hroot (t : Fin d) : (|Z t x| ^ d) ^ (d : ℝ)⁻¹ = |Z t x| := by
      rw [← Real.rpow_natCast_mul (abs_nonneg _), mul_inv_cancel₀ hd', Real.rpow_one]
    simpa only [Finset.abs_prod, hroot, Finset.mul_sum] using h
  have hI := (integrable_finsetSum Finset.univ (fun t _ => hi t)).const_mul (d : ℝ)⁻¹
  have hZ : Integrable (fun x => ∏ t, Z t x) μ :=
    hI.mono' (Finset.univ.aestronglyMeasurable_fun_prod fun t _ => hm t) (ae_of_all _ fun x => by
      simpa only [Real.norm_eq_abs] using hdom x)
  refine ⟨hZ, (integral_mono hZ hI fun x => (le_abs_self _).trans (hdom x)).trans ?_⟩
  rw [integral_const_mul, integral_finsetSum _ fun t _ => hi t]
  calc
    _ ≤ (d : ℝ)⁻¹ * ∑ _ : Fin d, M :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun t _ => hb t) (by positivity)
    _ = M := by simp [nsmul_eq_mul, ← mul_assoc, hd']

private lemma mean_moment_of_words {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {n p K : ℕ} (hn : 0 < n) (hp : 0 < p) (X : Fin n → Ω → ℝ) {M : ℝ} (hM : 0 ≤ M)
    (hm : ∀ i, AEStronglyMeasurable (X i) μ)
    (hi : ∀ i, Integrable (fun x => |X i x| ^ (2 * p)) μ)
    (hb : ∀ i, (∫ x, |X i x| ^ (2 * p) ∂μ) ≤ M)
    (S : Finset (Fin (2 * p) → Fin n)) (hcard : S.card ≤ K * n ^ p)
    (hzero : ∀ w ∉ S, Integrable (fun x => ∏ t, X (w t) x) μ →
      (∫ x, ∏ t, X (w t) x ∂μ) = 0) :
    Integrable (fun x => |(∑ i, X i x) / n| ^ (2 * p)) μ ∧
      (∫ x, |(∑ i, X i x) / n| ^ (2 * p) ∂μ) ≤ K * M / (n : ℝ) ^ p := by
  classical
  have hw (w : Fin (2 * p) → Fin n) := word_moment (μ := μ) (Z := fun t => X (w t))
    (show 0 < 2 * p by omega) (fun t => hm (w t)) (fun t => hi (w t)) (fun t => hb (w t))
  -- Expand the even power before integrating, so that signed singleton terms cancel.
  have hex (x : Ω) : |(∑ i, X i x) / n| ^ (2 * p) =
      (∑ w : Fin (2 * p) → Fin n, ∏ t, X (w t) x) / (n : ℝ) ^ (2 * p) := by
    rw [(even_two_mul p).pow_abs, div_pow, Univ.sum_pow_eq_sum_prod]
  simp_rw [hex]
  refine ⟨(integrable_finsetSum _ fun w _ => (hw w).1).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ fun w _ => (hw w).1]
  have hrestrict := Finset.sum_subset (s₁ := S) (s₂ := Finset.univ)
    (f := fun w => ∫ x, ∏ t, X (w t) x ∂μ) (Finset.subset_univ _)
    (fun w _ h => hzero w h (hw w).1)
  rw [← hrestrict]
  have hc : (S.card : ℝ) ≤ (K : ℝ) * (n : ℝ) ^ p := by exact_mod_cast hcard
  have hsum : (∑ w ∈ S, ∫ x, ∏ t, X (w t) x ∂μ) ≤ (K : ℝ) * (n : ℝ) ^ p * M := by
    calc
      _ ≤ ∑ _ ∈ S, M := Finset.sum_le_sum fun w _ => (hw w).2
      _ = (S.card : ℝ) * M := by simp [nsmul_eq_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_right hc hM
  refine (div_le_div_of_nonneg_right hsum (by positivity : 0 ≤ (n : ℝ) ^ (2 * p))).trans_eq ?_
  rw [two_mul p, pow_add]
  field_simp [show (n : ℝ) ≠ 0 by exact_mod_cast hn.ne'] <;> ring

private lemma card_words_with_pins {n s p : ℕ} (hn : 0 < n) (a : Fin s → Fin n) :
    (Finset.univ.filter (fun w : Fin (2 * p) → Fin n =>
      ∀ t, (∃ l, a l = w t) ∨ ∃ u, t ≠ u ∧ w t = w u)).card ≤
        (s + p) ^ (2 * p) * n ^ p := by
  classical
  let decode (z : (Fin (2 * p) → Fin s ⊕ Fin p) × (Fin p → Fin n)) (t : Fin (2 * p)) :=
    Sum.elim a z.2 (z.1 t)
  refine (Finset.card_le_card (t := Finset.univ.image decode) ?_).trans
    (Finset.card_image_le.trans_eq (by simp [Fintype.card_fun]))
  intro w hw
  have hrep := (Finset.mem_filter.mp hw).2
  let I := Finset.univ.image w
  let F := I.filter (fun i => ¬ ∃ l, a l = i)
  -- Every unpinned label uses at least two of the available positions.
  have htwo (i : Fin n) (hi : i ∈ F) : 2 ≤ (Finset.univ.filter (w · = i)).card := by
    obtain ⟨hiI, hpin⟩ := Finset.mem_filter.mp hi
    obtain ⟨t, -, rfl⟩ := Finset.mem_image.mp hiI
    obtain ⟨u, htu, he⟩ := (hrep t).resolve_left hpin
    exact Finset.one_lt_card.mpr ⟨t, by simp, u, by simp [he], htu⟩
  have hF : F.card ≤ p := by
    have h : F.card * 2 ≤ 2 * p := calc
      _ = ∑ _ ∈ F, 2 := by simp [nsmul_eq_mul]
      _ ≤ ∑ i ∈ F, (Finset.univ.filter (w · = i)).card := Finset.sum_le_sum htwo
      _ ≤ ∑ i ∈ I, (Finset.univ.filter (w · = i)).card :=
        Finset.sum_le_sum_of_subset (Finset.filter_subset _ _)
      _ = 2 * p := by simpa [I] using (Finset.card_eq_sum_card_image w Finset.univ).symm
    omega
  -- Encode each position by a pin or by an index in the free-label table.
  let tag : ↥F ↪ Fin p := (Fintype.equivFin ↥F).toEmbedding.trans (Fin.castLEEmb (by simpa using hF))
  let labels := Function.extend tag (fun i : F => i.val) (fun _ => (⟨0, hn⟩ : Fin n))
  have htag (i : F) : labels (tag i) = i.val := tag.injective.extend_apply _ _ i
  have hpos (t : Fin (2 * p)) : ∃ v : Fin s ⊕ Fin p, Sum.elim a labels v = w t := by
    by_cases h : ∃ l, a l = w t
    · obtain ⟨l, hl⟩ := h
      exact ⟨Sum.inl l, hl⟩
    · have hi : w t ∈ F := Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem _ (Finset.mem_univ t), h⟩
      exact ⟨Sum.inr (tag ⟨w t, hi⟩), htag ⟨w t, hi⟩⟩
  choose code hc using hpos
  exact Finset.mem_image.mpr ⟨(code, labels), Finset.mem_univ _, funext hc⟩

private lemma singleton_integral {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {n s d : ℕ} (a : Fin s → Fin n) (g : (Fin s → A) → A → ℝ) (w : Fin d → Fin n) (t : Fin d)
    (ha : ∀ l, a l ≠ w t) (hw : ∀ u, u ≠ t → w u ≠ w t) (hg : ∀ u, (∫ z, g u z ∂ν) = 0)
    (hi : Integrable (fun x => ∏ u, g (fun l => x (a l)) (x (w u))) (Measure.pi fun _ => ν)) :
    (∫ x, ∏ u, g (fun l => x (a l)) (x (w u)) ∂(Measure.pi fun _ => ν)) = 0 := by
  classical
  have hn := (w t).isLt
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  obtain ⟨z₀⟩ := nonempty_of_isProbabilityMeasure ν
  let i := w t
  let e := (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (m + 1) => A) i).symm
  let Y (x : Fin (m + 1) → A) := ∏ u, g (fun l => x (a l)) (x (w u))
  have he := (measurePreserving_piFinSuccAbove (fun _ : Fin (m + 1) => ν) i).symm
  have hI : Integrable (fun z => Y (e z)) (ν.prod (Measure.pi fun _ : Fin m => ν)) :=
    (he.integrable_comp_emb e.measurableEmbedding).mpr hi
  -- Integrate the unique free occurrence first, holding all other rows fixed.
  change (∫ x, Y x ∂(Measure.pi fun _ => ν)) = 0
  rw [← he.integral_comp' Y, integral_prod_symm _ hI]
  have hslice (y : Fin m → A) : (∫ z, Y (e (z, y)) ∂ν) = 0 := by
    let base := e (z₀, y)
    have hoff (j : Fin (m + 1)) (hj : j ≠ i) (z : A) : e (z, y) j = base j := by
      obtain ⟨v, rfl⟩ := Fin.exists_succAbove_eq hj
      simp [base, e, MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
    let u₀ := fun l => base (a l)
    have hprod (z : A) : Y (e (z, y)) = g u₀ z * ∏ u ∈ Finset.univ.erase t, g u₀ (base (w u)) := by
      have hu : (fun l => e (z, y) (a l)) = u₀ := funext fun l => hoff _ (ha l) z
      have ht : e (z, y) (w t) = z := by
        change e (z, y) i = z
        simp [e, MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
      unfold Y
      rw [hu, ← Finset.mul_prod_erase _ _ (Finset.mem_univ t), ht]
      exact congrArg (g u₀ z * ·) (Finset.prod_congr rfl fun u h =>
        congrArg (g u₀) (hoff _ (hw u (Finset.mem_erase.mp h).1) z))
    simp_rw [hprod]
    rw [integral_mul_const, hg, zero_mul]
  simp only [hslice, integral_zero]

private lemma mean_moment_of_sections {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {n p s : ℕ} (hn : 0 < n) (hp : 0 < p) (a : Fin s → Fin n) (g : (Fin s → A) → A → ℝ)
    (hg : ∀ u, (∫ z, g u z ∂ν) = 0) {M : ℝ} (hM : 0 ≤ M) :
    let X := fun (i : Fin n) (x : Fin n → A) => g (fun l => x (a l)) (x i)
    let μ := Measure.pi fun _ : Fin n => ν
    (∀ i, AEStronglyMeasurable (X i) μ) → (∀ i, Integrable (fun x => |X i x| ^ (2 * p)) μ) →
    (∀ i, (∫ x, |X i x| ^ (2 * p) ∂μ) ≤ M) →
    Integrable (fun x => |(∑ i, X i x) / n| ^ (2 * p)) μ ∧
      (∫ x, |(∑ i, X i x) / n| ^ (2 * p) ∂μ) ≤ ((s + p) ^ (2 * p) : ℕ) * M / (n : ℝ) ^ p := by
  classical
  dsimp only
  intro hm hi hb
  apply mean_moment_of_words hn hp _ hM hm hi hb _ (card_words_with_pins hn a)
  intro w hw hI
  have hbad : ¬ ∀ t, (∃ l, a l = w t) ∨ ∃ u, t ≠ u ∧ w t = w u :=
    fun h => hw (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩)
  obtain ⟨t, ht⟩ := not_forall.mp hbad
  exact singleton_integral ν a g w t (fun l h => ht (.inl ⟨l, h⟩))
    (fun u h e => ht (.inr ⟨u, h.symm, e.symm⟩)) hg hI

/-- P74 (1), in a form uniform in the test when conditioning on a finite set of rows. -/
theorem iid_mean_even_moment {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {f : A → ℝ} {p n : ℕ} (hp : 0 < p) (hn : 0 < n) (hf : MemLp f (2 * p : ℕ) ν) :
    Integrable (fun x : Fin n → A => |(∑ i, f (x i)) / n - ∫ a, f a ∂ν| ^ (2 * p))
      (Measure.pi fun _ : Fin n => ν) ∧
    (∫ x : Fin n → A, |(∑ i, f (x i)) / n - ∫ a, f a ∂ν| ^ (2 * p)
      ∂(Measure.pi fun _ : Fin n => ν)) ≤
      (2 * p : ℝ) ^ (2 * p) * (∫ a, |f a - ∫ b, f b ∂ν| ^ (2 * p) ∂ν) / (n : ℝ) ^ p := by
  classical
  let m := ∫ z, f z ∂ν
  let φ := fun z => f z - m
  have hφ : MemLp φ (2 * p : ℕ) ν := hf.sub (memLp_const m)
  have hI : Integrable (fun z => |φ z| ^ (2 * p)) ν := by
    simpa only [Real.norm_eq_abs] using hφ.integrable_norm_pow'
  have hc : (∫ z, φ z ∂ν) = 0 := by
    have h1 : (1 : ENNReal) ≤ (↑(2 * p : ℕ) : ENNReal) := by
      exact_mod_cast (show 1 ≤ 2 * p by omega)
    change (∫ z, f z - m ∂ν) = 0
    rw [integral_sub (hf.integrable h1) (integrable_const m)]
    simp [m]
  let M := ∫ z, |φ z| ^ (2 * p) ∂ν
  have hM : 0 ≤ M := integral_nonneg fun _ => pow_nonneg (abs_nonneg _) _
  -- With no pins, each isolated row integrates to the centered first moment.
  obtain ⟨hi, hb⟩ := mean_moment_of_sections ν hn hp (Fin.elim0 : Fin 0 → Fin n)
    (fun _ z => φ z) (fun _ => hc) hM
    (fun i => (hφ.comp_measurePreserving (measurePreserving_eval (fun _ : Fin n => ν) i)).aestronglyMeasurable)
    (fun i => integrable_comp_eval (μ := fun _ : Fin n => ν) (i := i) hI)
    (fun i => (integral_comp_eval (μ := fun _ : Fin n => ν) (i := i) hI.aestronglyMeasurable).le)
  have hav (x : Fin n → A) : (∑ i, f (x i)) / n - m = (∑ i, φ (x i)) / n := by
    simp only [φ, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [show (n : ℝ) ≠ 0 by exact_mod_cast hn.ne'] <;> ring
  change Integrable (fun x : Fin n → A => |(∑ i, f (x i)) / n - m| ^ (2 * p)) _ ∧
    (∫ x : Fin n → A, |(∑ i, f (x i)) / n - m| ^ (2 * p) ∂(Measure.pi fun _ => ν)) ≤
      (2 * p : ℝ) ^ (2 * p) * M / (n : ℝ) ^ p
  simp_rw [hav]
  have hcoef : (((0 + p) ^ (2 * p) : ℕ) : ℝ) ≤ (2 * p : ℝ) ^ (2 * p) := by
    simp only [zero_add, Nat.cast_pow]
    exact pow_le_pow_left₀ (by positivity) (by linarith [show 0 ≤ (p : ℝ) by positivity]) _
  exact ⟨hi, hb.trans (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hcoef hM) (by positivity))⟩

variable {s r j k : ℕ} {Φ : (Fin j → ℝ) → Fin k → ℝ}

/-- The parameters of an empirical kernel may themselves be selected sample rows, with repetitions. -/
def pinnedResidual (Φ : (Fin j → ℝ) → Fin k → ℝ)
    (q : Rows s k × Rows r k → ℝ) {n : ℕ} (a : Fin s → Fin n) (E : Rows n j) : ℝ :=
  let u := fun t => Φ (E (a t))
  Outer.vstat (fun w => q (u, w)) (fun i => Φ (E i)) - Outer.vlim Φ r (fun w => q (u, w))

/-- Uniformity over the selected indices includes all collisions with the summed slots. -/
def PinnedMoment (Φ : (Fin j → ℝ) → Fin k → ℝ) (q : Rows s k × Rows r k → ℝ) (p : ℕ) : Prop :=
  ∃ C : ℝ, ∀ n : ℕ, 0 < n → ∀ a : Fin s → Fin n,
    Integrable (fun E => |pinnedResidual Φ q a E| ^ (2 * p)) (Limits.weightLaw n j) ∧
    (∫ E, |pinnedResidual Φ q a E| ^ (2 * p) ∂(Limits.weightLaw n j)) ≤ C / (n : ℝ) ^ p

private lemma selected_row_moment (hΦ : Outer.CoordPL Φ) {g : Rows s k × Rows 1 k → ℝ}
    (hg : Continuous g) {B : ℝ} (hB : 0 ≤ B) {b : ℕ} (hb : ∀ v, |g v| ≤ B * (1 + ‖v‖) ^ b)
    (d : ℕ) : ∃ M : ℝ, 0 ≤ M ∧ ∀ {n : ℕ} (a : Fin s → Fin n) (i : Fin n),
      let Z := fun E : Rows n j => g (fun t => Φ (E (a t)), fun _ => Φ (E i))
      Integrable (fun E => |Z E| ^ d) (Limits.weightLaw n j) ∧
        (∫ E, |Z E| ^ d ∂(Limits.weightLaw n j)) ≤ M := by
  classical
  let H (z : Fin j → ℝ) := (1 + ‖Φ z‖) ^ (b * d)
  have hH : Integrable H (stdPi j) := hΦ.integrable_pow _
  refine ⟨B ^ d * ((s + 1 : ℕ) * ∫ z, H z ∂(stdPi j)), ?_, ?_⟩
  · have : 0 ≤ ∫ z, H z ∂(stdPi j) := integral_nonneg fun z => by
      dsimp [H]
      positivity
    positivity
  intro n a i
  let Z (E : Rows n j) := g (fun t => Φ (E (a t)), fun _ => Φ (E i))
  let idx : Fin (s + 1) → Fin n := Fin.cons i a
  have hrow (t : Fin (s + 1)) : Integrable (fun E : Rows n j => H (E (idx t))) (Limits.weightLaw n j) :=
    integrable_comp_eval (μ := fun _ : Fin n => stdPi j) (i := idx t) hH
  have hmajor : Integrable (fun E : Rows n j => B ^ d * ∑ t, H (E (idx t))) (Limits.weightLaw n j) :=
    (integrable_finsetSum _ fun t _ => hrow t).const_mul _
  -- Charge the polynomial weight to the largest selected row, including repeated labels.
  have hle (E : Rows n j) : |Z E| ^ d ≤ B ^ d * ∑ t, H (E (idx t)) := by
    obtain ⟨m, -, hm⟩ := Finset.exists_max_image Finset.univ
      (fun t : Fin (s + 1) => ‖Φ (E (idx t))‖) Finset.univ_nonempty
    set R := ‖Φ (E (idx m))‖
    have hR : 0 ≤ R := norm_nonneg _
    have hparams : ‖(fun t => Φ (E (a t)), fun _ : Fin 1 => Φ (E i))‖ ≤ R := by
      rw [Prod.norm_def]
      apply max_le
      · exact (pi_norm_le_iff_of_nonneg hR).mpr fun t => by simpa [idx] using hm t.succ (Finset.mem_univ _)
      · exact (pi_norm_le_iff_of_nonneg hR).mpr fun _ => by simpa [idx] using hm 0 (Finset.mem_univ _)
    calc
      |Z E| ^ d ≤ (B * (1 + R) ^ b) ^ d := by
        apply pow_le_pow_left₀ (abs_nonneg _)
        exact (hb _).trans (mul_le_mul_of_nonneg_left
          (pow_le_pow_left₀ (by positivity) (by linarith only [hparams]) b) hB)
      _ = B ^ d * H (E (idx m)) := by simp only [mul_pow, H, R, pow_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (Finset.single_le_sum (f := fun t => H (E (idx t))) (fun t _ => by
          dsimp [H]
          positivity)
          (Finset.mem_univ m)) (pow_nonneg hB _)
  have hcont : Continuous Z :=
    hg.comp ((continuous_pi fun t => hΦ.continuous.comp (continuous_apply (a t))).prodMk
      (continuous_pi fun _ => hΦ.continuous.comp (continuous_apply i)))
  have hI : Integrable (fun E => |Z E| ^ d) (Limits.weightLaw n j) :=
    hmajor.mono' (hcont.abs.pow d).aestronglyMeasurable (ae_of_all _ fun E => by
      rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg (Z E)) d)]
      exact hle E)
  refine ⟨hI, (integral_mono hI hmajor hle).trans_eq ?_⟩
  rw [integral_const_mul, integral_finsetSum _ fun t _ => hrow t]
  have he (t : Fin (s + 1)) : (∫ E : Rows n j, H (E (idx t)) ∂(Limits.weightLaw n j)) =
      ∫ z, H z ∂(stdPi j) := integral_comp_eval (μ := fun _ : Fin n => stdPi j) (i := idx t) hH.aestronglyMeasurable
  simp only [he, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- P74 (1)–(3), conditioning on the distinct pinned labels leaves an iid one-slot mean. -/
theorem pinned_mean_moment (hΦ : Outer.CoordPL Φ) {q : Rows s k × Rows 1 k → ℝ}
    {L : ℝ} {b p : ℕ} (hq : Limits.PLn q L b) (hp : 0 < p) : PinnedMoment Φ q p := by
  classical
  let F (u : Rows s k) := Outer.vlim Φ 1 (fun w => q (u, w))
  obtain ⟨L', hF⟩ := Outer.vlim_pl hΦ 1 hq
  change Limits.PLn F L' b at hF
  let g (v : Rows s k × Rows 1 k) := q v - F v.1
  have hg : Continuous g := hq.continuous.sub (hF.continuous.comp continuous_fst)
  let B := (|q 0| + |L|) + (|F 0| + |L'|)
  have hB : 0 ≤ B := by
    dsimp [B]
    positivity
  -- The integrated kernel has the same growth degree as the original one.
  have hbound (v : Rows s k × Rows 1 k) : |g v| ≤ B * (1 + ‖v‖) ^ (b + 1) := by
    have hf : ‖v.1‖ ≤ ‖v‖ := by
      rw [Prod.norm_def]
      exact le_max_left _ _
    calc
      |g v| ≤ |q v| + |F v.1| := abs_sub _ _
      _ ≤ (|q 0| + |L|) * (1 + ‖v‖) ^ (b + 1) +
          (|F 0| + |L'|) * (1 + ‖v.1‖) ^ (b + 1) := add_le_add (hq.growth _) (hF.growth _)
      _ ≤ (|q 0| + |L|) * (1 + ‖v‖) ^ (b + 1) +
          (|F 0| + |L'|) * (1 + ‖v‖) ^ (b + 1) := add_le_add le_rfl
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith only [hf]) _) (by positivity))
      _ = B * (1 + ‖v‖) ^ (b + 1) := (add_mul _ _ _).symm
  obtain ⟨M, hM, hmoment⟩ := selected_row_moment hΦ hg hB hbound (2 * p)
  let W := fun (z : Fin j → ℝ) (_ : Fin 1) => Φ z
  have hW : Continuous W := continuous_pi fun _ => hΦ.continuous
  have hwI : Integrable (fun z => (1 + ‖W z‖) ^ (b + 1)) (stdPi j) := by
    simpa only [W, pi_norm_const] using hΦ.integrable_pow (b + 1)
  have hone (v : Fin k → ℝ) : Fin.cons v (Fin.elim0 : Rows 0 k) = fun _ : Fin 1 => v := by
    funext t
    exact Fin.cases rfl (fun l => l.elim0) t
  let G (u : Rows s j) (z : Fin j → ℝ) := g (fun t => Φ (u t), W z)
  have hcenter (u : Rows s j) : (∫ z, G u z ∂(stdPi j)) = 0 := by
    let v := fun t => Φ (u t)
    change (∫ z, q (v, W z) - F v ∂(stdPi j)) = 0
    rw [integral_sub (hq.integrable_kernel hW.aestronglyMeasurable hwI v) (integrable_const _)]
    simp [F, Outer.vlim, hone, W]
  refine ⟨((s + p) ^ (2 * p) : ℕ) * M, ?_⟩
  intro n hn a
  let X (i : Fin n) (E : Rows n j) := G (fun t => E (a t)) (E i)
  have hX (i : Fin n) : Continuous (X i) :=
    hg.comp ((continuous_pi fun t => hΦ.continuous.comp (continuous_apply (a t))).prodMk
      (hW.comp (continuous_apply i)))
  have hr := mean_moment_of_sections (stdPi j) hn hp a G hcenter hM
    (fun i => (hX i).aestronglyMeasurable) (fun i => (hmoment a i).1) (fun i => (hmoment a i).2)
  -- At order one, peeling the V-statistic exposes exactly the centered sum.
  have he (E : Rows n j) : pinnedResidual Φ q a E = (∑ i, X i E) / n := by
    simp only [pinnedResidual, Outer.vstat_succ, Outer.vstat_zero, hone, X, G, g, F, W,
      Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [show (n : ℝ) ≠ 0 by exact_mod_cast hn.ne'] <;> ring
  -- Express the residual under the product row law used by the section estimate.
  simp only [he, X, weightLaw_eq_pi]
  exact hr

private lemma pinnedResidual_continuous (hΦ : Outer.CoordPL Φ) {q : Rows s k × Rows r k → ℝ}
    {L : ℝ} {b n : ℕ} (hq : Limits.PLn q L b) (a : Fin s → Fin n) :
    Continuous (pinnedResidual Φ q a) := by
  let u := fun (E : Rows n j) (t : Fin s) => Φ (E (a t))
  have hu : Continuous u := continuous_pi fun t => hΦ.continuous.comp (continuous_apply (a t))
  have hterm (β : Fin r → Fin n) :
      Continuous (fun E : Rows n j => q (u E, fun t => Φ (E (β t)))) :=
    hq.continuous.comp (hu.prodMk (continuous_pi fun t => hΦ.continuous.comp (continuous_apply (β t))))
  -- Both the empirical sum and the integrated section are continuous in the sampled rows.
  obtain ⟨_, hlim⟩ := Outer.vlim_pl hΦ r hq
  exact ((continuous_finsetSum Finset.univ fun β _ => hterm β).div_const ((n : ℝ) ^ r)).sub
    (hlim.continuous.comp hu)

/-- Peeling a summed row trades it for one additional pinned argument in the inner residual. -/
theorem pinned_vstat_moment_succ (hΦ : Outer.CoordPL Φ) {p : ℕ} (hp : 0 < p)
    (ih : ∀ (t : ℕ) (g : Rows t k × Rows r k → ℝ) (L : ℝ) (b : ℕ),
      Limits.PLn g L b → PinnedMoment Φ g p)
    {q : Rows s k × Rows (r + 1) k → ℝ} {L : ℝ} {b : ℕ} (hq : Limits.PLn q L b) :
    PinnedMoment Φ q p := by
  classical
  -- Expose the first summed row as a parameter alongside the original pins.
  let peel := fun x : (Rows s k × (Fin k → ℝ)) × Rows r k => q (x.1.1, Fin.cons x.1.2 x.2)
  have hpeel : Limits.PLn peel |L| b :=
    hq.comp_hom (Outer.consHom (Rows s k) (Fin k → ℝ) r) Outer.norm_consHom
  let g := fun x : Rows (s + 1) k × Rows r k => peel (((fun t => x.1 t.succ), x.1 0), x.2)
  -- Unpack the enlarged pin tuple by two sup-norm contractions.
  have hg : Limits.PLn g (|(|L|)|) b := by
    let A : (Rows (s + 1) k × Rows r k) →+ ((Rows s k × (Fin k → ℝ)) × Rows r k) :=
      { toFun := fun x => (((fun t => x.1 t.succ), x.1 0), x.2)
        map_zero' := rfl
        map_add' := fun _ _ => rfl }
    apply hpeel.comp_hom A
    intro x
    change max (max ‖(fun t : Fin s => x.1 t.succ)‖ ‖x.1 0‖) ‖x.2‖ ≤ ‖x‖
    refine max_le (max_le ?_ ((norm_le_pi_norm x.1 0).trans (norm_fst_le x))) (norm_snd_le x)
    exact (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun t =>
      (norm_le_pi_norm x.1 t.succ).trans (norm_fst_le x)
  obtain ⟨C, hC⟩ := ih (s + 1) g _ b hg
  -- Integrating the other r slots gives the kernel for the one-slot mean.
  let f := fun x : Rows s k × Rows 1 k => Outer.vlim Φ r (fun w => peel ((x.1, x.2 0), w))
  obtain ⟨Lf, hLf⟩ := Outer.vlim_pl hΦ r hpeel
  have hf : Limits.PLn f |Lf| b := by
    let A : (Rows s k × Rows 1 k) →+ (Rows s k × (Fin k → ℝ)) :=
      { toFun := fun x => (x.1, x.2 0)
        map_zero' := rfl
        map_add' := fun _ _ => rfl }
    apply hLf.comp_hom A
    intro x
    exact max_le (norm_fst_le x) ((norm_le_pi_norm x.2 0).trans (norm_snd_le x))
  obtain ⟨D, hD⟩ := pinned_mean_moment hΦ hf hp
  let K := (2 : ℝ) ^ (2 * p - 1)
  have hK : 0 ≤ K := pow_nonneg (by norm_num) _
  refine ⟨K * (C + D), fun n hn a => ?_⟩
  let μ := Limits.weightLaw n j
  let R := fun i : Fin n => pinnedResidual Φ g (Fin.cons i a)
  let S := pinnedResidual Φ f a
  have hR (i : Fin n) : Integrable (fun E => |R i E| ^ (2 * p)) μ ∧
      (∫ E, |R i E| ^ (2 * p) ∂μ) ≤ C / (n : ℝ) ^ p := hC n hn (Fin.cons i a)
  obtain ⟨hSi, hSb⟩ := hD n hn a
  -- Subtract the integrated section inside each summand and add its empirical mean back.
  have hsplit (E : Rows n j) : pinnedResidual Φ q a E = (∑ i, R i E) / n + S E := by
    dsimp only [pinnedResidual, R, S, g, f, peel]
    rw [Outer.vstat_succ (r := r), Outer.vstat_succ (r := 0)]
    simp only [Outer.vstat_zero, Outer.vlim, Fin.cons_zero, Fin.cons_succ, Finset.sum_sub_distrib, sub_div]
    ring
  let M := fun E : Rows n j => (∑ i, |R i E| ^ (2 * p)) / n
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  -- Jensen applies pointwise; the residuals for different i use the same array.
  have havg (E : Rows n j) : |(∑ i, R i E) / n| ^ (2 * p) ≤ M E := by
    have hj := Real.pow_arith_mean_le_arith_mean_pow Finset.univ (fun _ : Fin n => 1 / (n : ℝ))
      (fun i => |R i E|) (fun _ _ => by positivity) (by simp [hn'.ne'])
      (fun i _ => abs_nonneg _) (2 * p)
    simp only [← Finset.mul_sum] at hj
    calc
      _ ≤ ((∑ i, |R i E|) / n) ^ (2 * p) := by
        apply pow_le_pow_left₀ (abs_nonneg _)
        rw [abs_div, abs_of_pos hn']
        exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) hn'.le
      _ ≤ _ := by simpa only [M, one_div, ← div_eq_inv_mul] using hj
  have hdom (E : Rows n j) :
      |pinnedResidual Φ q a E| ^ (2 * p) ≤ K * (M E + |S E| ^ (2 * p)) := by
    rw [hsplit E]
    -- Apply Jensen to the first summand, carrying the one-slot moment through the bound.
    exact (pow_le_pow_left₀ (abs_nonneg _) (abs_add_le _ _) _).trans
      ((add_pow_le (abs_nonneg _) (abs_nonneg _) (2 * p)).trans
        (mul_le_mul_of_nonneg_left (add_le_add (havg E) le_rfl) hK))
  -- The pointwise majorant is integrable by the two lower-order estimates.
  have hMi : Integrable M μ := (integrable_finsetSum Finset.univ fun i _ => (hR i).1).div_const _
  have hBi : Integrable (fun E => K * (M E + |S E| ^ (2 * p))) μ := (hMi.add hSi).const_mul K
  have hi : Integrable (fun E => |pinnedResidual Φ q a E| ^ (2 * p)) μ := by
    refine hBi.mono' (((pinnedResidual_continuous hΦ hq a).abs.pow _).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun E => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) _)]
    exact hdom E
  -- Each pin choice has the same bound, so averaging its integral keeps the constant C.
  have hMb : (∫ E, M E ∂μ) ≤ C / (n : ℝ) ^ p := by
    dsimp only [M]
    rw [integral_div, integral_finsetSum _ fun i _ => (hR i).1]
    calc
      _ ≤ (∑ _i : Fin n, C / (n : ℝ) ^ p) / n :=
        div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => (hR i).2) hn'.le
      _ = _ := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_div_cancel_left₀ _ hn'.ne']
  refine ⟨hi, (integral_mono hi hBi hdom).trans ?_⟩
  rw [integral_const_mul, integral_add hMi hSi]
  calc
    _ ≤ K * (C / (n : ℝ) ^ p + D / (n : ℝ) ^ p) :=
      mul_le_mul_of_nonneg_left (add_le_add hMb hSb) hK
    _ = _ := by ring

/-- P74 (2), arbitrary finite order and any prescribed pattern among the pinned rows. -/
theorem pinned_vstat_moment (hΦ : Outer.CoordPL Φ) {p : ℕ} (hp : 0 < p) :
    ∀ (r s : ℕ) (q : Rows s k × Rows r k → ℝ) (L : ℝ) (b : ℕ),
      Limits.PLn q L b → PinnedMoment Φ q p := by
  intro r
  induction r with
  | zero =>
    intro s q L b hq
    refine ⟨0, fun n hn a => ?_⟩
    simp [pinnedResidual, Outer.vstat_zero, Outer.vlim, hp.ne']
  | succ r ih =>
    intro s q L b hq
    exact pinned_vstat_moment_succ hΦ hp ih hq

/-- P74 (2), the normalized error of the whole anchored vector, using one shared iid array. -/
theorem iid_anchored_vstat_rate (hΦ : Outer.CoordPL Φ)
    {q : (Fin k → ℝ) × Rows r k → ℝ} {L : ℝ} {b : ℕ} (hq : Limits.PLn q L b) :
    RootRate (fun n => Limits.weightLaw n j) fun _ E => Real.sqrt (Stab.ms fun i =>
      Outer.vstat (fun w => q (Φ (E i), w)) (fun a => Φ (E a)) -
        Outer.vlim Φ r (fun w => q (Φ (E i), w))) := by
  classical
  -- Read the single pinned row as the anchor of the original kernel.
  let anchor : Rows 1 k × Rows r k →+ (Fin k → ℝ) × Rows r k :=
    { toFun := fun x => (x.1 0, x.2)
      map_zero' := rfl
      map_add' := fun _ _ => rfl }
  have hanchor (x : Rows 1 k × Rows r k) : ‖anchor x‖ ≤ ‖x‖ := by
    change max ‖x.1 0‖ ‖x.2‖ ≤ ‖x‖
    exact max_le ((norm_le_pi_norm x.1 0).trans (norm_fst_le x)) (norm_snd_le x)
  have hpin (d : ℕ) (hd : 0 < d) : PinnedMoment Φ (fun x => q (anchor x)) d :=
    pinned_vstat_moment hΦ hd r 1 _ |L| b (hq.comp_hom anchor hanchor)
  let R {n : ℕ} (E : Rows n j) (i : Fin n) : ℝ :=
    pinnedResidual Φ (fun x => q (anchor x)) (fun _ : Fin 1 => i) E
  change RootRate (fun n => Limits.weightLaw n j) fun _ E => Real.sqrt (Stab.ms (R E))
  apply rootRate_of_even_moments
  intro p hp
  obtain ⟨C, hC⟩ := hpin p hp
  refine ⟨C, fun n hn => ?_⟩
  let μ := Limits.weightLaw n j
  -- Finite averages of the pinned moments are integrable at every positive order.
  have havg (d : ℕ) (hd : 0 < d) : Integrable (fun E => StableDeg.mom (2 * d) (R E)) μ := by
    obtain ⟨_, h⟩ := hpin d hd
    exact (integrable_finsetSum Finset.univ (f := fun i E => |R E i| ^ (2 * d))
      fun i _ => (h n hn (fun _ => i)).1).div_const (n : ℝ)
  have hms : Integrable (fun E => Stab.ms (R E)) μ := by
    simpa only [StableDeg.mom, Stab.ms, Nat.mul_one, sq_abs] using havg 1 zero_lt_one
  -- Jensen bounds the power of the mean square on each shared array.
  have hJ (E : Rows n j) : Stab.ms (R E) ^ p ≤ StableDeg.mom (2 * p) (R E) := by
    simpa only [Stab.ms, ip, pow_two] using StableDeg.ip_pow_le_mom (R E) hp
  have hI : Integrable (fun E => Stab.ms (R E) ^ p) μ := by
    refine (havg p hp).mono' (hms.aestronglyMeasurable.pow p) (ae_of_all μ fun E => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (Stab.ms_nonneg _) _)]
    exact hJ E
  have hsqrt (E : Rows n j) : |Real.sqrt (Stab.ms (R E))| ^ (2 * p) = Stab.ms (R E) ^ p := by
    rw [abs_of_nonneg (Real.sqrt_nonneg _), pow_mul, Real.sq_sqrt (Stab.ms_nonneg _)]
  simp only [hsqrt]
  refine ⟨hI, (integral_mono hI (havg p hp) hJ).trans ?_⟩
  -- Each anchor has the same upper bound, so averaging preserves the constant.
  unfold StableDeg.mom
  rw [integral_div, integral_finsetSum Finset.univ (f := fun i E => |R E i| ^ (2 * p))
    (fun i _ => (hC n hn (fun _ => i)).1)]
  calc
    (∑ i : Fin n, ∫ E, |R E i| ^ (2 * p) ∂μ) / n ≤ (∑ _i : Fin n, C / (n : ℝ) ^ p) / n :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => (hC n hn (fun _ => i)).2)
        (Nat.cast_nonneg n)
    _ = C / (n : ℝ) ^ p := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_div_cancel_left₀ _ (Nat.cast_pos.mpr hn : (0 : ℝ) < n).ne']

end TensorEngine.Programs.OuterRate
