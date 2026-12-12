import TensorEngine.Proofs.BorelFeedback.DyadicCode
import TensorEngine.Proofs.BorelFeedback.FactorialDigits

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

private abbrev UnitPoint := Set.Ioo (0 : ℝ) 1

private def codeAddress (x : UnitPoint) (j : ℕ) : ℕ :=
  binIndex (j+1) ⌊(2 : ℝ)^(j+1) * x.val⌋₊

private lemma address_bounds (x : UnitPoint) (j : ℕ) :
    (2:ℕ)^(j+1) ≤ codeAddress x j ∧ codeAddress x j < (2:ℕ)^(j+2) := by
  have ht : (0:ℝ) < 2^(j+1) := by positivity
  have hx : 0 ≤ (2:ℝ)^(j+1) * x.val := mul_nonneg ht.le x.property.1.le
  have hf : ⌊(2:ℝ)^(j+1) * x.val⌋₊ < (2:ℕ)^(j+1) := by
    apply (Nat.floor_lt hx).2
    push_cast
    exact (mul_lt_mul_of_pos_left x.property.2 ht).trans_eq (mul_one _)
  unfold codeAddress binIndex
  rw [show j+2 = (j+1)+1 by omega, pow_succ]
  omega

private lemma address_level {x y : UnitPoint} {i j : ℕ} (h : codeAddress x i = codeAddress y j) :
    i = j := by
  have hlt {a b : UnitPoint} {k l : ℕ} (hkl : k < l) : codeAddress a k < codeAddress b l :=
    (address_bounds a k).2.trans_le ((Nat.pow_le_pow_right (by decide : 0 < (2:ℕ))
      (show k+2 ≤ l+1 by omega)).trans (address_bounds b l).1)
  rcases lt_trichotomy i j with hij | he | hji
  · exact ((hlt (a := x) (b := y) hij).ne h).elim
  · exact he
  · exact ((hlt (a := y) (b := x) hji).ne h.symm).elim

private lemma eventually_address_ne {x y : UnitPoint} (h : x ≠ y) :
    ∀ᶠ j in atTop, codeAddress x j ≠ codeAddress y j := by
  have hn : x.val ≠ y.val := fun he => h (Subtype.ext he)
  have hδ : 0 < |x.val-y.val| := abs_pos.mpr (sub_ne_zero.mpr hn)
  have hT : Tendsto (fun j : ℕ => (2:ℝ)^(j+1)) atTop atTop :=
    (tendsto_pow_atTop_atTop_of_one_lt (by norm_num : (1:ℝ) < 2)).comp (tendsto_add_atTop_nat 1)
  filter_upwards [(hT.atTop_mul_const hδ).eventually_gt_atTop 1] with j hj he
  let T : ℝ := (2:ℝ)^(j+1)
  have hT₀ : 0 ≤ T := by
    dsimp [T]
    positivity
  have h₁ := Nat.floor_le (mul_nonneg hT₀ x.property.1.le)
  have h₂ := Nat.floor_le (mul_nonneg hT₀ y.property.1.le)
  have h₃ := Nat.lt_floor_add_one (T*x.val)
  have h₄ := Nat.lt_floor_add_one (T*y.val)
  have he' : ⌊T*x.val⌋₊ = ⌊T*y.val⌋₊ := by
    change binIndex (j+1) ⌊T*x.val⌋₊ = binIndex (j+1) ⌊T*y.val⌋₊ at he
    unfold binIndex at he
    omega
  rw [he'] at h₁ h₃
  have hsmall : |T*x.val - T*y.val| ≤ 1 := abs_le.2 ⟨by linarith, by linarith⟩
  rw [← mul_sub, abs_mul, abs_of_nonneg hT₀] at hsmall
  exact (not_lt_of_ge hsmall) hj

private def activeWeight (x : UnitPoint) (m : ℕ) : ℝ :=
  if m ∈ Set.range (codeAddress x) then factorialWeight m else 0

private lemma activeWeight_nonneg (x : UnitPoint) (m : ℕ) : 0 ≤ activeWeight x m := by
  unfold activeWeight
  split_ifs
  · exact (factorialWeight_pos m).le
  · exact le_rfl

private lemma summable_activeWeight (x : UnitPoint) : Summable (activeWeight x) := by
  refine summable_factorialWeight.of_nonneg_of_le (activeWeight_nonneg x) fun m => ?_
  unfold activeWeight
  split_ifs
  · exact le_rfl
  · exact (factorialWeight_pos m).le

private lemma activeWeight_sum (x : UnitPoint) :
    (∑' m, activeWeight x m) = dyadicCode x.val := by
  have hi : Function.Injective (codeAddress x) := fun _ _ h => address_level h
  have hs : Function.support (activeWeight x) ⊆ Set.range (codeAddress x) := by
    intro m hm
    by_contra he
    exact hm (by simp [activeWeight, he])
  rw [← hi.tsum_eq hs]
  unfold dyadicCode
  refine tsum_congr fun i => ?_
  have hi' : codeAddress x i ∈ Set.range (codeAddress x) := Set.mem_range_self i
  rw [activeWeight, ite_eq_left hi']
  rfl

private lemma integer_code_relation (s : Finset UnitPoint) (c : UnitPoint → ℤ)
    (hz : ∑ x ∈ s, (c x : ℝ) * dyadicCode x.val = 0) : ∀ x ∈ s, c x = 0 := by
  let digit (m : ℕ) : ℤ := ∑ y ∈ s, if m ∈ Set.range (codeAddress y) then c y else 0
  let B : ℝ := ∑ y ∈ s, |(c y : ℝ)|
  have hB : 0 ≤ B := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hb (m : ℕ) : |(digit m : ℝ)| ≤ B := by
    simp only [digit, Int.cast_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun y _ => ?_)
    split_ifs
    · exact le_rfl
    · simpa only [Int.cast_zero, abs_zero] using abs_nonneg (c y : ℝ)
  have hterm (m : ℕ) :
      (digit m : ℝ) * factorialWeight m = ∑ y ∈ s, (c y : ℝ) * activeWeight y m := by
    simp only [digit, Int.cast_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun y _ => ?_
    unfold activeWeight
    split_ifs <;> simp
  have hsum : (∑' m, (digit m : ℝ) * factorialWeight m) = 0 := by
    simp_rw [hterm]
    rw [Summable.tsum_finsetSum (fun y _ => (summable_activeWeight y).mul_left (c y : ℝ))]
    simp_rw [tsum_mul_left, activeWeight_sum]
    exact hz
  obtain ⟨N, hN⟩ := eventually_atTop.1 (factorial_digits_eventually_zero digit hB hb hsum)
  intro x hx
  obtain ⟨i, hi⟩ := eventually_atTop.1 (eventually_all.2 fun y : s =>
    show ∀ᶠ j in atTop, y.val ≠ x → codeAddress y.val j ≠ codeAddress x j from by
      by_cases he : y.val = x
      · exact Eventually.of_forall fun _ h => (h he).elim
      · exact (eventually_address_ne he).mono fun _ hn _ => hn)
  let k := max N i
  have hkN : N ≤ codeAddress x k := by
    have hb := (address_bounds x k).1
    have hpow : k+1 < (2:ℕ)^(k+1) := Nat.lt_pow_self (by decide)
    exact (le_max_left _ _).trans ((le_of_lt (by omega : k < 2^(k+1))).trans hb)
  have hzero := hN _ hkN
  have hcoeff : digit (codeAddress x k) = c x := by
    unfold digit
    rw [Finset.sum_eq_single x]
    · simp [Set.mem_range_self]
    · intro y hy hyx
      have hne : codeAddress x k ∉ Set.range (codeAddress y) := by
        rintro ⟨j, hj⟩
        have he : j = k := address_level hj
        subst j
        exact (hi k (le_max_right _ _) ⟨y, hy⟩ hyx) hj
      simp [hne]
    · exact fun hn => (hn hx).elim
  exact hcoeff.symm.trans hzero

/-- Q-linear independence of the factorial-spaced code on the open unit interval. -/
def CodeIndependent : Prop := LinearIndependent ℚ (fun x : Set.Ioo (0 : ℝ) 1 => dyadicCode x.val)

lemma code_independent : CodeIndependent := by
  unfold CodeIndependent
  rw [linearIndependent_iff']
  intro s g hg x hx
  let D : ℕ := ∏ y ∈ s, (g y).den
  let c (y : UnitPoint) : ℤ := ((D / (g y).den : ℕ) : ℤ) * (g y).num
  have hD : 0 < D := Finset.prod_pos fun y _ => (g y).den_pos
  have hcoef (y) (hy : y ∈ s) : (c y:ℝ) = (D:ℝ) * (g y:ℝ) := by
    have hdiv : (g y).den ∣ D := Finset.dvd_prod_of_mem (fun i => (g i).den) hy
    have hmul : ((D / (g y).den : ℕ):ℝ) * ((g y).den:ℝ) = D := by
      exact_mod_cast Nat.div_mul_cancel hdiv
    have hd : ((g y).den : ℝ) ≠ 0 := by exact_mod_cast (g y).den_pos.ne'
    have he : ((D / (g y).den : ℕ):ℝ) = (D:ℝ) / ((g y).den:ℝ) := (eq_div_iff hd).2 hmul
    simp only [c, Int.cast_mul, Int.cast_natCast, he, Rat.cast_def]
    ring
  have hz : (∑ y ∈ s, (c y:ℝ) * dyadicCode y.val) = 0 := by
    calc
      _ = (D:ℝ) * ∑ y ∈ s, (g y:ℝ) * dyadicCode y.val := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun y hy => by rw [hcoef y hy, mul_assoc]
      _ = 0 := by
        simp only [Rat.smul_def] at hg
        rw [hg, mul_zero]
  have ha := integer_code_relation s c hz x hx
  have hr : (D:ℝ) * (g x:ℝ) = 0 := by rw [← hcoef x hx, ha, Int.cast_zero]
  have hDx : (D:ℝ) ≠ 0 := by exact_mod_cast hD.ne'
  exact_mod_cast (mul_eq_zero.mp hr).resolve_left hDx

end TensorEngine.BorelFeedback
