import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.MeasureTheory.Constructions.Polish.Basic
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Data.Nat.Pairing

open Finset Filter MeasureTheory
open scoped Classical Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

private abbrev den (t : ℕ) : ℕ := (t + 1).factorial

private lemma den_pos (t : ℕ) : 0 < (den t : ℝ) := by
  exact_mod_cast Nat.factorial_pos (t + 1)

private lemma den_step (t : ℕ) : (den (t+1) : ℝ) = (t + 2 : ℝ) * den t := by
  rw [show den (t+1) = (t+2) * den t from Nat.factorial_succ _]
  push_cast
  ring

private lemma den_add_lower (r t : ℕ) : (den t : ℝ) * 2 ^ r ≤ den (r + t) := by
  induction r with
  | zero => simp
  | succ r ih =>
    rw [pow_succ, ← mul_assoc, show r+1+t = r+t+1 by omega, den_step]
    refine (mul_le_mul_of_nonneg_right ih (by norm_num)).trans ?_
    rw [mul_comm (↑(den (r + t)) : ℝ)]
    apply mul_le_mul_of_nonneg_right _ (den_pos _).le
    exact le_add_of_nonneg_left (Nat.cast_nonneg _)

private lemma pow_le_den (t : ℕ) : (2 : ℝ)^t ≤ den t := by
  simpa only [Nat.add_zero, show den 0 = 1 by decide, Nat.cast_one, one_mul] using den_add_lower t 0

private lemma summable_div_den (d : ℕ → ℝ) {D : ℝ} (hD : 0 ≤ D) (hd : ∀ i, |d i| ≤ D) :
    Summable fun t => d t / (den t : ℝ) := by
  refine Summable.of_norm_bounded ((summable_geometric_of_norm_lt_one (x := (2 : ℝ)⁻¹) (by norm_num)).mul_left D)
    (fun t => ?_)
  rw [Real.norm_eq_abs, abs_div, abs_of_pos (den_pos t), inv_pow, ← div_eq_mul_inv]
  exact div_le_div₀ hD (hd t) (by positivity) (pow_le_den t)

/-- The factorial-base tail after the t-th digit is bounded by twice the next place value. -/
private lemma factorial_tail_bound (d : ℕ → ℝ) {D : ℝ} (hD : 0 ≤ D) (hd : ∀ i, |d i| ≤ D) (t : ℕ) :
    |∑' r : ℕ, (den t : ℝ) * (d (r+t+1) / (den (r+t+1) : ℝ))| ≤
      2 * D / (t + 2) := by
  let f (r : ℕ) := (den t : ℝ) * (d (r+t+1) / (den (r+t+1) : ℝ))
  have hf : Summable f := by
    have hs := ((summable_nat_add_iff (f := fun j => d j / (den j : ℝ)) (t+1)).2
      (summable_div_den d hD hd)).mul_left (den t : ℝ)
    simpa [f, Nat.add_assoc] using hs
  have hbd (r : ℕ) : |f r| ≤ (D / (t+2)) * (2 : ℝ)⁻¹ ^ r := by
    have hden := den_add_lower r (t+1)
    rw [den_step] at hden
    have hpos : 0 < (t + 2 : ℝ) * (den t : ℝ) * 2 ^ r := by positivity
    have hp := div_le_div₀ hD (hd (r+t+1)) hpos
      (show (t + 2 : ℝ) * (den t : ℝ) * 2 ^ r ≤ den (r+t+1) by simpa [Nat.add_assoc] using hden)
    change |(den t : ℝ) * (d (r+t+1) / (den (r+t+1) : ℝ))| ≤ _
    rw [abs_mul, abs_of_pos (den_pos _), abs_div, abs_of_pos (den_pos _)]
    refine (mul_le_mul_of_nonneg_left hp (den_pos _).le).trans_eq ?_
    rw [inv_pow]
    field_simp [(den_pos t).ne']
  change |∑' r, f r| ≤ _
  rw [← Real.norm_eq_abs]
  have hn : Summable (fun r => ‖f r‖) := by
    simpa only [Real.norm_eq_abs] using hf.abs
  refine (norm_tsum_le_tsum_norm hn).trans ?_
  have hs := (summable_geometric_of_norm_lt_one (x := (2 : ℝ)⁻¹) (by norm_num)).mul_left (D / (t+2))
  have ht := hn.tsum_le_tsum (fun r => by simpa only [Real.norm_eq_abs] using hbd r) hs
  calc
    _ ≤ ∑' r : ℕ, (D / (t+2)) * (2 : ℝ)⁻¹ ^ r := ht
    _ = _ := by rw [tsum_mul_left, tsum_geometric_inv_two]; ring

/-- An identically zero series with uniformly bounded integer digits has eventually zero digits. -/
private lemma factorial_digits_eventually_zero (d : ℕ → ℤ) (D : ℕ) (hd : ∀ i, |d i| ≤ D)
    (hs : (∑' i : ℕ, (d i : ℝ) / (den i : ℝ)) = 0) : ∀ᶠ t : ℕ in atTop, d t = 0 := by
  have hd' (t : ℕ) : |(d t : ℝ)| ≤ (D : ℝ) := by exact_mod_cast hd t
  have hsum := summable_div_den (fun i => (d i : ℝ)) (Nat.cast_nonneg D) hd'
  filter_upwards [eventually_ge_atTop (2 * D + 1)] with t ht
  rcases Nat.exists_eq_succ_of_ne_zero (by omega : t ≠ 0) with ⟨u, rfl⟩
  let t := u+1
  have hprefix (i : ℕ) (hi : i ∈ range t) :
      ∃ a : ℕ, den u = den i * a := by
    exact Nat.factorial_dvd_factorial (by simp only [mem_range] at hi; omega)
  let a (i : ℕ) : ℕ := if h : i ∈ range t then (hprefix i h).choose else 0
  have hden (i : ℕ) (hi : i ∈ range t) : den u = den i * a i := by
    change den u = den i * (if h : i ∈ range t then (hprefix i h).choose else 0)
    rw [dif_pos hi]
    exact (hprefix i hi).choose_spec
  let H : ℤ := ∑ i ∈ range t, (a i : ℤ) * d i
  have hH : (∑ i ∈ range t, (den t : ℝ) * ((d i : ℝ) / (den i : ℝ))) =
      (t + 1 : ℝ) * H := by
    push_cast [H]
    rw [Finset.mul_sum]
    refine sum_congr rfl fun i hi => ?_
    rw [show den t = (u+2) * den u from Nat.factorial_succ _, hden i hi]
    push_cast
    rw [show (t : ℝ) = (u : ℝ) + 1 from Nat.cast_succ u]
    field_simp [(den_pos i).ne']
    ring
  let F (i : ℕ) := (den t : ℝ) * ((d i : ℝ) / (den i : ℝ))
  have hF : Summable F := hsum.mul_left _
  have hF0 : (∑' i, F i) = 0 := by
    change (∑' i, (den t : ℝ) * ((d i : ℝ) / (den i : ℝ))) = 0
    rw [tsum_mul_left, hs, mul_zero]
  have hSplit := hF.sum_add_tsum_nat_add (t+1)
  rw [hF0, sum_range_succ, hH] at hSplit
  rw [show F t = (d t : ℝ) by dsimp [F]; field_simp [(den_pos t).ne']] at hSplit
  have hTail := factorial_tail_bound (fun i => (d i : ℝ)) (Nat.cast_nonneg D) hd' t
  change |∑' r, F (r+t+1)| ≤ _ at hTail
  have hh : |(t + 1 : ℝ) * (H : ℝ) + (d t : ℝ)| < 1 := by
    have he : (t + 1 : ℝ) * (H : ℝ) + (d t : ℝ) = -(∑' r, F (r+t+1)) := by
      simp_rw [Nat.add_assoc] at hSplit ⊢
      linarith only [hSplit]
    rw [he, abs_neg]
    refine hTail.trans_lt ((div_lt_iff₀ (by positivity : (0 : ℝ) < (t:ℝ)+2)).2 ?_)
    have ht' : (2*D+1 : ℝ) ≤ (t : ℝ) := by exact_mod_cast ht
    linarith
  have hz : (t + 1 : ℤ) * H + d t = 0 := by
    apply Int.abs_lt_one_iff.mp
    exact_mod_cast hh
  by_cases hH0 : H = 0
  · simpa [hH0] using hz
  have hH1 : |H| ≥ 1 := by
    by_contra! h
    exact hH0 (Int.abs_lt_one_iff.mp h)
  have hB := calc
    (t + 1 : ℤ) ≤ (t + 1 : ℤ) * |H| := by
      simpa using mul_le_mul_of_nonneg_left hH1 (show (0 : ℤ) ≤ t + 1 by positivity)
    _ = |(t + 1 : ℤ) * H| := by rw [abs_mul, abs_of_nonneg (by positivity : (0 : ℤ) ≤ t+1)]
    _ = |d t| := by rw [eq_neg_of_add_eq_zero_left hz, abs_neg]
    _ ≤ (D : ℤ) := hd t
  omega

/-- A bounded measurable real code whose empirical mean retains all repeated rational digits. -/
def factorialCode {Ω : Type*} (A : ℕ → Set Ω) (u : Ω) : ℝ :=
  ∑' t : ℕ, (A t).indicator (fun _ => (1 : ℝ)) u / (den t : ℝ)

lemma factorialCode_measurable {Ω : Type*} [MeasurableSpace Ω] (A : ℕ → Set Ω)
    (hA : ∀ t, MeasurableSet (A t)) : Measurable (factorialCode A) :=
  Measurable.tsum fun t => (measurable_const.indicator (hA t)).div_const _

/-- A repeated countable family of tests, with each test read at arbitrarily late places. -/
def repeatedCode {Ω : Type*} (A : ℕ → Set Ω) : Ω → ℝ :=
  factorialCode (fun t => A (Nat.unpair t).1)

lemma repeatedCode_measurable {Ω : Type*} [MeasurableSpace Ω] (A : ℕ → Set Ω)
    (hA : ∀ t, MeasurableSet (A t)) : Measurable (repeatedCode A) :=
  factorialCode_measurable _ fun t => hA _

lemma repeatedCode_bounds {Ω : Type*} (A : ℕ → Set Ω) (u : Ω) :
    0 ≤ repeatedCode A u ∧ repeatedCode A u ≤ 2 := by
  let d (t : ℕ) := (A (Nat.unpair t).1).indicator (fun _ => (1 : ℝ)) u
  have hd (t : ℕ) : 0 ≤ d t ∧ d t ≤ 1 := by
    by_cases h : u ∈ A (Nat.unpair t).1 <;> simp [d, h]
  change 0 ≤ (∑' t, d t / (den t : ℝ)) ∧ _ ≤ 2
  refine ⟨tsum_nonneg fun t => div_nonneg (hd t).1 (den_pos _).le, ?_⟩
  have hd' t : |d t| ≤ 1 := by rw [abs_of_nonneg (hd t).1]; exact (hd t).2
  refine (summable_div_den d zero_le_one hd').tsum_le_tsum ?_
    (summable_geometric_of_norm_lt_one (x := (2 : ℝ)⁻¹) (by norm_num)) |>.trans_eq tsum_geometric_inv_two
  intro t
  rw [inv_pow, ← one_div]
  exact div_le_div₀ zero_le_one (hd t).2 (by positivity) (pow_le_den t)

/-- Equal average codes force equal relative counts for every set in the encoded family. -/
lemma repeatedCode_count {Ω : Type*} (A : ℕ → Set Ω)
    {m n : ℕ} (hm : 0 < m) (hn : 0 < n) (x : Fin m → Ω) (y : Fin n → Ω)
    (hxy : (∑ i, repeatedCode A (x i)) / (m : ℝ) =
      (∑ i, repeatedCode A (y i)) / (n : ℝ)) (j : ℕ) :
    n * (univ.filter (fun i => x i ∈ A j)).card =
      m * (univ.filter (fun i => y i ∈ A j)).card := by
  classical
  let C {k : ℕ} (z : Fin k → Ω) (t : ℕ) := (univ.filter (fun i => z i ∈ A (Nat.unpair t).1)).card
  let d (t : ℕ) : ℤ := n * (C x t : ℤ) - m * (C y t : ℤ)
  have hc {k : ℕ} (z : Fin k → Ω) (t : ℕ) : C z t ≤ k := by
    exact (card_filter_le _ _).trans_eq (by simp)
  have hd (t : ℕ) : |d t| ≤ (m * n : ℕ) := by
    have hx : (n : ℤ) * (C x t : ℤ) ≤ m * n := by
      rw [mul_comm (m : ℤ)]
      exact mul_le_mul_of_nonneg_left (by exact_mod_cast hc x t) (by positivity)
    have hy : (m : ℤ) * (C y t : ℤ) ≤ m * n :=
      mul_le_mul_of_nonneg_left (by exact_mod_cast hc y t) (by positivity)
    rw [Nat.cast_mul, abs_le]
    dsimp [d]
    exact ⟨by linarith [show (0 : ℤ) ≤ (n : ℤ)*(C x t : ℤ) by positivity],
      by linarith [show (0 : ℤ) ≤ (m : ℤ)*(C y t : ℤ) by positivity]⟩
  have hsum {k : ℕ} (z : Fin k → Ω) :
      (∑ i, repeatedCode A (z i)) = ∑' t, (C z t : ℝ) / (den t : ℝ) := by
    unfold repeatedCode factorialCode
    rw [← Summable.tsum_finsetSum (fun i _ => summable_div_den _ zero_le_one (fun t => by
      by_cases h : z i ∈ A (Nat.unpair t).1 <;> simp [h]))]
    congr 1
    funext t
    simp_rw [div_eq_mul_inv, ← Finset.sum_mul]
    change (∑ i, (A (Nat.unpair t).1).indicator (fun _ => (1 : ℝ)) (z i)) * _ = (C z t : ℝ) * _
    rw [show (C z t : ℝ) = ∑ i, if z i ∈ A (Nat.unpair t).1 then (1 : ℝ) else 0 from natCast_card_filter _ _]
    congr 1
  have hSm (k : ℕ) (z : Fin k → Ω) : Summable (fun t => (C z t : ℝ) / (den t : ℝ)) :=
    summable_div_den _ (Nat.cast_nonneg k) fun t => by rw [abs_of_nonneg (Nat.cast_nonneg _)]; exact_mod_cast hc z t
  have hzero : (∑' t, (d t : ℝ) / (den t : ℝ)) = 0 := by
    simp only [d, Int.cast_sub, Int.cast_mul, Int.cast_natCast, sub_div, mul_div_assoc]
    rw [((hSm m x).mul_left (n : ℝ)).tsum_sub ((hSm n y).mul_left (m : ℝ)), tsum_mul_left, tsum_mul_left,
      ← hsum, ← hsum]
    have he := (div_eq_div_iff (by exact_mod_cast hm.ne' : (m : ℝ) ≠ 0)
      (by exact_mod_cast hn.ne' : (n : ℝ) ≠ 0)).mp hxy
    linarith
  obtain ⟨T, hT⟩ := eventually_atTop.1 (factorial_digits_eventually_zero d (m*n) hd hzero)
  have hz := hT (Nat.pair j T) (Nat.right_le_pair j T)
  simp only [d, C, Nat.unpair_pair, sub_eq_zero] at hz
  exact_mod_cast hz

/-- Repeated basis codes recover the support of every nonempty finite sample. -/
lemma repeatedCode_range_eq {Ω : Type*} [TopologicalSpace Ω] [T1Space Ω] (A : ℕ → Set Ω)
    (hA : TopologicalSpace.IsTopologicalBasis (Set.range A))
    {m n : ℕ} (hm : 0 < m) (hn : 0 < n) (x : Fin m → Ω) (y : Fin n → Ω)
    (hxy : (∑ i, repeatedCode A (x i)) / (m : ℝ) =
      (∑ i, repeatedCode A (y i)) / (n : ℝ)) : Set.range x = Set.range y := by
  have hsub {m n : ℕ} (x : Fin m → Ω) (y : Fin n → Ω) (hm : 0 < m) (hn : 0 < n)
      (h : (∑ i, repeatedCode A (x i)) / (m : ℝ) =
        (∑ i, repeatedCode A (y i)) / (n : ℝ)) : Set.range x ⊆ Set.range y := by
    classical
    rintro z ⟨i, rfl⟩
    by_contra hy
    obtain ⟨_, ⟨j, rfl⟩, hxj, hU⟩ :=
      hA.exists_subset_of_mem_open hy (Set.finite_range y).isClosed.isOpen_compl
    have hleft : 0 < (univ.filter fun a => x a ∈ A j).card :=
      Finset.card_pos.mpr ⟨i, mem_filter.mpr ⟨mem_univ _, hxj⟩⟩
    have hright : (univ.filter fun a => y a ∈ A j).card = 0 := by
      apply card_eq_zero.mpr
      exact eq_empty_iff_forall_notMem.mpr fun a ha => hU (mem_filter.mp ha).2 ⟨a, rfl⟩
    have he := repeatedCode_count A hm hn x y h j
    rw [hright, mul_zero] at he
    exact (Nat.mul_pos hn hleft).ne' he
  exact Set.Subset.antisymm (hsub x y hm hn hxy) (hsub y x hn hm hxy.symm)

/-- A strictly ordered real key identifies the order of recovered sample rows. -/
lemma repeatedCode_ordered_eq {Ω : Type*} [TopologicalSpace Ω] [T1Space Ω]
    (A : ℕ → Set Ω) (hA : TopologicalSpace.IsTopologicalBasis (Set.range A))
    (key : Ω → ℝ) {n : ℕ} (hn : 0 < n) (x y : Fin n → Ω)
    (hx : StrictMono (key ∘ x)) (hy : StrictMono (key ∘ y))
    (hxy : (∑ i, repeatedCode A (x i)) / (n : ℝ) =
      (∑ i, repeatedCode A (y i)) / (n : ℝ)) : x = y := by
  have hr := repeatedCode_range_eq A hA hn hn x y hxy
  have hk : Set.range (key ∘ x) = Set.range (key ∘ y) := by
    simpa only [Set.range_comp] using congrArg (Set.image key) hr
  have hk' := (hx.range_inj_of_wellFoundedLT hy).mp hk
  funext i
  obtain ⟨j, hj⟩ := (show x i ∈ Set.range y from hr ▸ ⟨i, rfl⟩)
  have hij : j = i := hy.injective ((congrArg key hj).trans (congrFun hk' i))
  simpa [hij] using hj.symm

/-- Distinct-row profiles at different widths have disjoint code-average ranges. -/
lemma repeatedCode_width_eq {Ω : Type*} [TopologicalSpace Ω] [T1Space Ω]
    (A : ℕ → Set Ω) (hA : TopologicalSpace.IsTopologicalBasis (Set.range A))
    {m n : ℕ} (hm : 0 < m) (hn : 0 < n) (x : Fin m → Ω) (y : Fin n → Ω)
    (hx : Function.Injective x) (hy : Function.Injective y)
    (hxy : (∑ i, repeatedCode A (x i)) / (m : ℝ) =
      (∑ i, repeatedCode A (y i)) / (n : ℝ)) : m = n := by
  have hr := repeatedCode_range_eq A hA hm hn x y hxy
  simpa [Set.ncard_range_of_injective hx, Set.ncard_range_of_injective hy] using
    congrArg Set.ncard hr

/-- Ordered rows with a nonzero leading scalar have a unique measurable code. -/
lemma measurable_encoded_image {Ω : Type*} [TopologicalSpace Ω] [T1Space Ω]
    [MeasurableSpace Ω] [StandardBorelSpace Ω] (A : ℕ → Set Ω)
    (hA : TopologicalSpace.IsTopologicalBasis (Set.range A)) (hAm : ∀ j, MeasurableSet (A j))
    (key : Ω → ℝ) {n : ℕ} (hn : 0 < n) {D : Set (ℝ × (Fin n → Ω))} (hD : MeasurableSet D)
    (hD' : ∀ p ∈ D, p.1 ≠ 0 ∧ StrictMono (key ∘ p.2)) :
    MeasurableSet ((fun p : ℝ × (Fin n → Ω) => (p.1, p.1 *
      (∑ i, repeatedCode A (p.2 i)) / n)) '' D) := by
  apply hD.image_of_measurable_injOn
  · have hC := repeatedCode_measurable A hAm
    exact measurable_fst.prodMk ((measurable_fst.mul
      (Finset.measurable_sum _ fun i _ => hC.comp ((measurable_pi_apply i).comp measurable_snd))).div_const _)
  · rintro ⟨b, x⟩ hx ⟨c, y⟩ hy h
    have h₁ : b = c := congrArg Prod.fst h
    subst c
    have hb := (hD' (b, x) hx).1
    have h₂ := congrArg Prod.snd h
    simp only [Prod.mk.injEq, true_and]
    exact repeatedCode_ordered_eq A hA key hn x y (hD' (b, x) hx).2 (hD' (b, y) hy).2
      ((mul_right_inj' hb).mp (by simpa only [mul_div_assoc] using h₂))


end TensorEngine.Programs.RankFree
