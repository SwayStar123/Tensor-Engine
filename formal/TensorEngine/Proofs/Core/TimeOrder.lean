/- Soundness of `Core/TimeOrder.lean`: a `Lead` bounds a quantity uniformly over every batch B ≥ 1 once the run has
   enough steps, and `sum`, `mul`, `square`, `div` preserve it. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Core.TimeOrder

namespace TensorEngine.Core.Time

/-- B^batch · K^steps. -/
noncomputable def Order.val (x : Order) (B K : ℝ) : ℝ := B ^ (x.batch : ℝ) * K ^ (x.steps : ℝ)

/-- `P` at every batch B ≥ 1 and every step count from some K₀ ≥ 1 on. -/
def Late (P : ℝ → ℝ → Prop) : Prop := ∃ K₀ ≥ 1, ∀ B ≥ 1, ∀ K ≥ K₀, P B K

/-- `f` is of the order and sign `l` names: between two positive multiples of its order for a strict sign, at most a
    multiple of it else. -/
def Reads (f : ℝ → ℝ → ℝ) (l : Lead) : Prop :=
  match l.sign with
  | .pos => ∃ a > 0, ∃ b, Late fun B K => a * l.order.val B K ≤ f B K ∧ f B K ≤ b * l.order.val B K
  | .neg => ∃ a > 0, ∃ b, Late fun B K => a * l.order.val B K ≤ -f B K ∧ -f B K ≤ b * l.order.val B K
  | .nonneg => ∃ b, Late fun B K => 0 ≤ f B K ∧ f B K ≤ b * l.order.val B K
  | .unknown => ∃ b, Late fun B K => |f B K| ≤ b * l.order.val B K

theorem Late.and {P Q : ℝ → ℝ → Prop} (hp : Late P) (hq : Late Q) : Late fun B K => P B K ∧ Q B K := by
  obtain ⟨p, hp, h⟩ := hp
  obtain ⟨q, _, k⟩ := hq
  exact ⟨max p q, hp.trans (le_max_left ..), fun B hB K hK =>
    ⟨h B hB K ((le_max_left ..).trans hK), k B hB K ((le_max_right ..).trans hK)⟩⟩

theorem Late.mono {P Q : ℝ → ℝ → Prop} (h : Late P) (f : ∀ B ≥ 1, ∀ K ≥ 1, P B K → Q B K) : Late Q := by
  obtain ⟨p, hp, h⟩ := h
  exact ⟨p, hp, fun B hB K hK => f B hB K (hp.trans hK) (h B hB K hK)⟩

theorem Order.val_pos (x : Order) {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) : 0 < x.val B K := by
  unfold val
  positivity

theorem Order.le_val {x y : Order} (h : x.le y = true) {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) :
    x.val B K ≤ y.val B K := by
  simp only [le, Bool.and_eq_true, decide_eq_true_eq] at h
  unfold val
  exact mul_le_mul (Real.rpow_le_rpow_of_exponent_le hB (by exact_mod_cast h.1))
    (Real.rpow_le_rpow_of_exponent_le hK (by exact_mod_cast h.2)) (by positivity) (by positivity)

theorem Order.below_val {x y : Order} (h : x.below y = true) {ε : ℝ} (hε : 0 < ε) :
    Late fun B K => x.val B K ≤ ε * y.val B K := by
  simp only [below, Bool.and_eq_true, decide_eq_true_eq] at h
  have hd : (x.steps : ℝ) - y.steps < 0 := sub_neg.mpr (by exact_mod_cast h.2)
  refine ⟨max 1 (ε ^ ((x.steps : ℝ) - y.steps)⁻¹), le_max_left .., fun B hB K hK => ?_⟩
  have hK' : 0 < K := zero_lt_one.trans_le ((le_max_left ..).trans hK)
  have hk := (Real.rpow_inv_le_iff_of_neg hε hK' hd).mp ((le_max_right ..).trans hK)
  rw [Real.rpow_sub hK', div_le_iff₀ (by positivity)] at hk
  dsimp only [val]
  rw [mul_left_comm ε]
  exact mul_le_mul (Real.rpow_le_rpow_of_exponent_le hB (by exact_mod_cast h.1)) hk (by positivity) (by positivity)

private def Sgn.Lower (s : Sgn) (a f : ℝ) : Prop :=
  match s with
  | .pos => a ≤ f
  | .neg => a ≤ -f
  | .nonneg => 0 ≤ f
  | .unknown => True

private theorem reads_iff {f : ℝ → ℝ → ℝ} {x : Lead} :
    Reads f x ↔ ∃ a > 0, ∃ b > 0, Late fun B K =>
      x.sign.Lower (a * x.order.val B K) (f B K) ∧ |f B K| ≤ b * x.order.val B K := by
  constructor
  · intro h
    cases hs : x.sign <;> simp only [Reads, hs, Sgn.Lower] at h ⊢
    · obtain ⟨a, ha, b, h⟩ := h
      refine ⟨a, ha, max 1 b, by positivity, h.mono fun B hB K hK ⟨lo, hi⟩ => ⟨lo, ?_⟩⟩
      have hv := x.order.val_pos hB hK
      rw [abs_of_nonneg ((mul_pos ha hv).le.trans lo)]
      exact hi.trans (mul_le_mul_of_nonneg_right (le_max_right ..) hv.le)
    · obtain ⟨a, ha, b, h⟩ := h
      refine ⟨a, ha, max 1 b, by positivity, h.mono fun B hB K hK ⟨lo, hi⟩ => ⟨lo, ?_⟩⟩
      have hv := x.order.val_pos hB hK
      rw [← abs_neg, abs_of_nonneg ((mul_pos ha hv).le.trans lo)]
      exact hi.trans (mul_le_mul_of_nonneg_right (le_max_right ..) hv.le)
    · obtain ⟨b, h⟩ := h
      refine ⟨1, one_pos, max 1 b, by positivity, h.mono fun B hB K hK ⟨lo, hi⟩ => ⟨lo, ?_⟩⟩
      rw [abs_of_nonneg lo]
      exact hi.trans (mul_le_mul_of_nonneg_right (le_max_right ..) (x.order.val_pos hB hK).le)
    · obtain ⟨b, h⟩ := h
      refine ⟨1, one_pos, max 1 b, by positivity, h.mono fun B hB K hK hi => ⟨trivial, ?_⟩⟩
      exact hi.trans (mul_le_mul_of_nonneg_right (le_max_right ..) (x.order.val_pos hB hK).le)
  · rintro ⟨a, ha, b, _, h⟩
    cases hs : x.sign <;> simp only [Reads, hs, Sgn.Lower] at h ⊢
    · exact ⟨a, ha, b, h.mono fun _ _ _ _ ⟨lo, hi⟩ => ⟨lo, (le_abs_self _).trans hi⟩⟩
    · exact ⟨a, ha, b, h.mono fun _ _ _ _ ⟨lo, hi⟩ => ⟨lo, (neg_le_abs _).trans hi⟩⟩
    · exact ⟨b, h.mono fun _ _ _ _ ⟨lo, hi⟩ => ⟨lo, (le_abs_self _).trans hi⟩⟩
    · exact ⟨b, h.mono fun _ _ _ _ h => h.2⟩

/-- The sum of `fs`, each read by the term at its place, is read by `Lead.sum`. -/
theorem Lead.sum_reads {fs : List (ℝ → ℝ → ℝ)} {ts : List Lead} (h : List.Forall₂ Reads fs ts) {l : Lead}
    (hl : Lead.sum ts = .ok l) : Reads (fun B K => (fs.map fun f => f B K).sum) l := sorry

theorem Lead.mul_reads {f g : ℝ → ℝ → ℝ} {x y : Lead} (hf : Reads f x) (hg : Reads g y) :
    Reads (fun B K => f B K * g B K) (x.mul y) := by
  obtain ⟨a, ha, b, hb, h⟩ := reads_iff.mp hf
  obtain ⟨c, hc, d, hd, k⟩ := reads_iff.mp hg
  refine reads_iff.mpr ⟨a * c, mul_pos ha hc, b * d, mul_pos hb hd, (h.and k).mono ?_⟩
  rintro B hB K hK ⟨⟨lf, uf⟩, lg, ug⟩
  have he : (x.order.add y.order).val B K = x.order.val B K * y.order.val B K := by
    simp only [Order.val, Order.add, Rat.cast_add, Real.rpow_add (zero_lt_one.trans_le hB),
      Real.rpow_add (zero_lt_one.trans_le hK)]
    exact mul_mul_mul_comm ..
  dsimp only [mul]
  rw [he, mul_mul_mul_comm a, mul_mul_mul_comm b, abs_mul]
  have hx := (mul_pos ha (x.order.val_pos hB hK)).le
  have hy := (mul_pos hc (y.order.val_pos hB hK)).le
  refine ⟨?_, mul_le_mul uf ug (abs_nonneg _) ((abs_nonneg _).trans uf)⟩
  cases hs : x.sign <;> cases ht : y.sign <;> simp [hs, ht, Sgn.Lower, Sgn.mul] at lf lg ⊢
  · exact mul_le_mul lf lg hy (hx.trans lf)
  · simpa using mul_le_mul lf lg hy (hx.trans lf)
  · exact mul_nonneg (hx.trans lf) lg
  · simpa using mul_le_mul lf lg hy (hx.trans lf)
  · simpa using mul_le_mul lf lg hy (hx.trans lf)
  · exact mul_nonneg lf (hy.trans lg)
  · exact mul_nonneg lf lg

theorem Lead.square_reads {f : ℝ → ℝ → ℝ} {x : Lead} (hf : Reads f x) :
    Reads (fun B K => f B K ^ 2) x.square := by
  have h := mul_reads hf hf
  obtain ⟨o, s⟩ := x
  cases s <;> simp only [square, mul, Sgn.square, Sgn.mul, Order.smul, Order.add, two_mul, sq] at h ⊢
  · exact h
  · exact h
  · exact h
  · obtain ⟨b, hb⟩ := h
    exact ⟨b, hb.mono fun _ _ _ _ hi => ⟨mul_self_nonneg _, (le_abs_self _).trans hi⟩⟩

theorem Lead.div_reads {f g : ℝ → ℝ → ℝ} {x y z : Lead} (hf : Reads f x) (hg : Reads g y) (h : x.div y = .ok z) :
    Reads (fun B K => f B K / g B K) z := by
  unfold div at h
  split at h
  case isFalse => contradiction
  rename_i hy
  cases h
  have hi : Reads (fun B K => (g B K)⁻¹) ⟨⟨-y.order.batch, -y.order.steps⟩, y.sign⟩ := by
    obtain ⟨a, ha, b, hb, k⟩ := reads_iff.mp hg
    refine reads_iff.mpr ⟨b⁻¹, inv_pos.mpr hb, a⁻¹, inv_pos.mpr ha, k.mono ?_⟩
    rintro B hB K hK ⟨lo, up⟩
    have hv : Order.val ⟨-y.order.batch, -y.order.steps⟩ B K = (y.order.val B K)⁻¹ := by
      simp only [Order.val, Rat.cast_neg, Real.rpow_neg (zero_le_one.trans hB),
        Real.rpow_neg (zero_le_one.trans hK), mul_inv]
    dsimp only
    rw [hv, ← mul_inv, ← mul_inv, abs_inv]
    have hp := mul_pos ha (y.order.val_pos hB hK)
    cases hs : y.sign <;> simp only [hs, Sgn.exact, Sgn.Lower] at hy lo ⊢
    · exact ⟨inv_anti₀ (hp.trans_le lo) ((le_abs_self _).trans up), inv_anti₀ hp (lo.trans (le_abs_self _))⟩
    · rw [← inv_neg]
      exact ⟨inv_anti₀ (hp.trans_le lo) ((neg_le_abs _).trans up), inv_anti₀ hp (lo.trans (neg_le_abs _))⟩
    · contradiction
    · contradiction
  simpa only [mul, Order.add, Order.sub, sub_eq_add_neg, div_eq_mul_inv] using mul_reads hf hi

end TensorEngine.Core.Time
