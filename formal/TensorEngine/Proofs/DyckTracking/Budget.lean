/- The price of probing shifts at the empirical radius is one extra CLT floor. -/
import TensorEngine.Proofs.DyckTracking.Movement

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}
local notation "outC" => U.skeleton.outputClass k
local notation "inC" => U.skeleton.inputClass k

variable {j : ℕ} {W : ℝ} {w : ℕ → ℝ}

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma path_cap (U : Usage C M) (hR : 0 ≤ R) (hk : k ≤ K) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ i : Region U K R, ∀ j < k, ∀ v, U.pathWeight i.val v j ≤ B := by
  induction k with
  | zero => exact ⟨0,le_rfl,fun _ _ hj => (Nat.not_lt_zero _ hj).elim⟩
  | succ k ih =>
    obtain ⟨B,hB,h⟩ := ih (Nat.le_of_succ_le hk)
    let L := fun r => (Fintype.card (Refocusing U k r) : ℝ) * R * ∑ _ ∈ U.reads r, B
    have hl : 0 ≤ ∑ r ∈ U.partners k, L r :=
      sum_nonneg fun r _ => mul_nonneg (by positivity) (sum_nonneg fun _ _ => hB)
    refine ⟨B + 1 + ∑ r ∈ U.partners k, L r, by positivity, fun i j hj v => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | he
    · exact (h i j hj v).trans (by linarith)
    subst j
    rw [Usage.pathWeight_rec]
    refine add_le_add (by split <;> linarith) (sum_le_sum fun r hr => ?_)
    exact mul_le_mul (refocus_upper i hk r) (sum_le_sum fun y hy =>
      h i y ((U.causal _ _ hy).1.trans (U.mem_partners.mp hr).1) _)
      (sum_nonneg fun _ _ => path_nonneg _ _ _ _) (by positivity)

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma touched_le (U : Usage C M) (t j) : touched U t j ≤ 1 := by
  unfold touched
  split <;> simp

lemma move_bounded (b : Band U K R k t) (hw : ∀ l, 0 ≤ w l) (hb : ∀ l, w l ≤ W)
    (i : Region U K R) (l) :
    movedTwice i k t w l ≤ W + b.B*W + b.B*(W + b.B*W) := by
  have hc := zero_le_one.trans b.big
  have hm (r) : span i k t * touched U t r ≤ b.B :=
    (mul_le_of_le_one_right (span_pos i k t).le (touched_le _ _ _)).trans (b.mass i)
  have he (r) : moved i k t w r ≤ W + b.B*W :=
    add_le_add (by
      unfold extendWeight
      split <;> exact hb _) (mul_le_mul (hm _) (hb _) (hw _) hc)
  have hn : 0 ≤ moved i k t w k := add_nonneg (by
      unfold extendWeight
      split <;> exact hw _)
    (mul_nonneg (mul_nonneg (span_pos _ _ _).le (b.osc.weights _)) (hw _))
  exact add_le_add (he _) (mul_le_mul (hm l) (he k) hn hc)

omit [Fintype C] [Nonempty C] [DecidableEq C] in
lemma Link.no_later_read (ht : Link U k t) : touched U t k = 0 := by
  have he : t ≤ k := ht.elim (fun h => h.1.le) (fun h => h.1.le)
  exact ite_eq_right fun hk => (U.causal _ _ hk).1.not_ge he

lemma move_gain (H : Step U K R k t) (b : Band U K R k t) (hj : j < k) (hW : 0 ≤ W) :
    ∃ D : ℝ, 0 < D ∧ ∀ (i : Region U K R) (w : ℕ → ℝ), (∀ l, 0 ≤ w l) → (∀ l, w l ≤ W) →
      gain i k j outC (movedTwice i k t w) ≤ D * gain i (k+1) j outC w := by
  obtain ⟨B,hB,hu⟩ := path_cap U H.radius H.bound.le
  let L : ℝ := ∑ _ ∈ range k, B
  have hL : 0 ≤ L := sum_nonneg fun _ _ => hB
  refine ⟨2 + 2*W*L, by positivity, fun i w hw hb => ?_⟩
  let ρ := floorScale i outC
  have hρ : 0 ≤ ρ := (floor_pos _ _).le
  have hcap : budget U i.val k j (touched U t) ≤ L := sum_le_sum fun r hr =>
    (mul_le_of_le_one_right (path_nonneg _ _ _ _) (touched_le _ _ _)).trans (hu i _ (mem_range.mp hr) j)
  have hsum : budget U i.val k j (movedTwice i k t w) ≤
      2 * budget U i.val (k+1) j w + 2 * ρ * w k * budget U i.val k j (touched U t) := by
    rw [← budget_step U i.val hj]
    unfold budget
    rw [mul_sum,mul_sum,← sum_add_distrib]
    refine sum_le_sum fun r hr => ?_
    have he : r ≠ k+1 := by
      have := mem_range.mp hr
      omega
    dsimp only
    rw [movedTwice,moved,moved,H.link.no_later_read,mul_zero,zero_mul,add_zero,
      extendWeight,ite_eq_right he,extendWeight,ite_self,H.link.transfer H.adm H.bound]
    change _ ≤ 2 * (_ * (w r + _)) + _
    unfold span ρ
    nlinarith only [mul_nonneg (path_nonneg U i.val j r) (hw r)]
  have he := budget_nonneg U i.val k j (b.osc.weights)
  have hz := budget_nonneg U i.val (k+1) j hw
  have h1 := mul_le_mul (hb k) hcap he hW
  have h2 := mul_le_mul_of_nonneg_left h1 (mul_nonneg zero_le_two hρ)
  have h3 := mul_nonneg (mul_nonneg hW hL) hz
  change _ + ρ ≤ _ * (_ + ρ)
  linarith

end TensorEngine.DyckTracking
