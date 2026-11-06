/- The convex reads (`TensorEngine/Ops/ConvexRead.lean`) over ℝ: their weights are sub-probability vectors (a softmax
   of at least one kept slot, or none), the blocks' slots read distinct positions, and the read is measurable in the
   values, logits and query. -/
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic
import TensorEngine.Ops.ConvexRead
import TensorEngine.OpsReal.SinkhornFacts

namespace TensorEngine.Ops

open MeasureTheory

/-- A row softmax over ℝ is a sub-probability vector, any length (empty: no weight). -/
theorem softmaxRow_subProb {n : ℕ} (x : Fin n → ℝ) : (∀ j, 0 ≤ softmaxRow x j) ∧
    ∑ j, softmaxRow x j ≤ 1 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · exact ⟨(softmaxRow_prob hn x).1, (softmaxRow_prob hn x).2.le⟩

/-- A causal softmax row over ℝ is a probability vector. -/
theorem causalSoftmaxRow_prob' {T : ℕ} (q : Fin T) (s : Fin T → ℝ) :
    (∀ k, 0 ≤ causalSoftmaxRow q s k) ∧ ∑ k, causalSoftmaxRow q s k = 1 := by
  refine ⟨fun k => ?_, causalSoftmaxRow_sum q s⟩
  rw [causalSoftmaxRow_eq]
  split_ifs
  · exact div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun j _ => by split_ifs <;> simp [(Real.exp_pos _).le])
  · exact le_rfl

/-- A block's slots read distinct positions. -/
theorem blockPos_inj {T r : ℕ} {i i' : Fin (T / r)} {s s' : Fin r} (h : blockPos i s = blockPos i' s') :
    i = i' ∧ s = s' := by
  have hv : i.val * r + s.val = i'.val * r + s'.val := congrArg Fin.val h
  have hr : 0 < r := Nat.pos_of_ne_zero fun h0 => by have := s.isLt; omega
  have key : ∀ a b : ℕ, b < r → (a * r + b) / r = a := fun a b hb => by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hr, Nat.div_eq_of_lt hb, zero_add]
  have hi : i.val = i'.val := by rw [← key i s s.isLt, hv, key _ _ s'.isLt]
  exact ⟨Fin.ext hi, Fin.ext (by rw [hi] at hv; omega)⟩

/-- With overlap, distinct slots of distinct outputs read distinct (position, channel) entries. -/
theorem overlapSlot_inj {T r H : ℕ} {i i' : Fin (T / r)} {j j' : Fin H} {s s' : Fin (r + r)} {t : Fin T}
    {b b' : Fin r} {c : Fin (H + H)} (h : overlapSlot i j s = some (t, b, c))
    (h' : overlapSlot i' j' s' = some (t, b', c)) : i = i' ∧ j = j' ∧ s = s' := by
  unfold overlapSlot at h h'
  split_ifs at h h' with hs hi hs' hi' hs' hi' <;>
    simp only [Option.some.injEq, Prod.mk.injEq] at h h' <;>
    obtain ⟨rfl, -, rfl⟩ := h <;> obtain ⟨hp, -, hc⟩ := h' <;> have hc' := congrArg Fin.val hc <;>
    simp only [Fin.val_natAdd, Fin.val_castAdd] at hc'
  · obtain ⟨rfl, hs2⟩ := blockPos_inj hp
    exact ⟨rfl, Fin.ext (by omega), Fin.ext (congrArg Fin.val hs2).symm⟩
  · omega
  · omega
  · obtain ⟨hi2, hs2⟩ := blockPos_inj hp
    have h1 := congrArg Fin.val hi2
    have h2 := congrArg Fin.val hs2
    simp only at h1 h2
    exact ⟨Fin.ext (by omega), Fin.ext (by omega), Fin.ext (by omega)⟩

/-- `rmsnorm` is measurable in its input (any σ-algebra). -/
theorem measurable_rmsnorm {Ω : Type*} {m : MeasurableSpace Ω} {n : ℕ} (eps : ℝ) {x : Ω → Fin n → ℝ}
    (hx : ∀ j, Measurable[m] fun ω => x ω j) (i : Fin n) : Measurable[m] fun ω => rmsnorm eps (x ω) i := by
  simp only [rmsnorm_apply, meanSquare_eq]
  exact (hx i).div (((Finset.measurable_sum _ fun j _ => (hx j).pow_const 2).div_const _).add_const _).sqrt

end TensorEngine.Ops
