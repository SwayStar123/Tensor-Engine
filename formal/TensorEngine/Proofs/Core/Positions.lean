/- Soundness of the P_eff the core derives (`Trust.positionsOf`): `1` only where the use's declared P_eff (`peff`) and
   the traced count of the dims it is applied along (`pprefix`) are fixed (`Exp.one`, a size bounded along the ray);
   and a count of positions its weight gradient sums, at least one and at most their product (a common part or rank cap
   only lowers it), is then bounded along the ray: exponent zero, the `1` the rules read. -/
import Mathlib.Basic.Real.Basic
import TensorEngine.Core.Trust

namespace TensorEngine.Core.Trust

open TensorEngine.Rules

theorem positionsOf_sound {f : Protocol.Fields} {v : String} (h : positionsOf f = some v) :
    v = "1" ∧ Protocol.parseMono (Protocol.str f "peff" "_") = .ok [] ∧
      Protocol.parseMono (Protocol.str f "pprefix" "_") = .ok [] := by
  unfold positionsOf at h
  cases hp : Protocol.parseMono (Protocol.str f "peff" "_") with
  | error e => simp [hp, Except.toOption] at h
  | ok peff =>
    cases ha : Protocol.parseMono (Protocol.str f "pprefix" "_") with
    | error e => simp [hp, ha, Except.toOption] at h
    | ok along =>
      simp only [hp, ha, Except.toOption, Option.bind_eq_bind, Option.bind_some] at h
      split at h
      · rename_i hz
        simp only [Bool.and_eq_true, List.isEmpty_iff] at hz
        exact ⟨(Option.some.inj h).symm, by rw [hz.1], by rw [hz.2]⟩
      · exact absurd h (by simp)

/-- A product of sizes each nonnegative and bounded along the ray is too. -/
theorem prod_bounded (sizes : List (ℕ → ℝ)) (hs : ∀ s ∈ sizes, ∃ K, ∀ n, 0 ≤ s n ∧ s n ≤ K) :
    ∃ K, ∀ n, 0 ≤ (sizes.map (· n)).prod ∧ (sizes.map (· n)).prod ≤ K := by
  induction sizes with
  | nil => exact ⟨1, fun n => by simp⟩
  | cons s rest ih =>
    obtain ⟨Ks, hKs⟩ := hs s (by simp)
    obtain ⟨Kr, hKr⟩ := ih fun t ht => hs t (by simp [ht])
    refine ⟨Ks * Kr, fun n => ?_⟩
    obtain ⟨h0, h1⟩ := hKs n
    obtain ⟨h2, h3⟩ := hKr n
    simp only [List.map_cons, List.prod_cons]
    exact ⟨mul_nonneg h0 h2, mul_le_mul h1 h3 h2 (h0.trans h1)⟩

/-- A count `P` at least one and at most a product of bounded sizes is bounded along the ray, so `Θ(1)`. -/
theorem count_bounded (P : ℕ → ℝ) (sizes : List (ℕ → ℝ)) (hs : ∀ s ∈ sizes, ∃ K, ∀ n, 0 ≤ s n ∧ s n ≤ K)
    (hP : ∀ n, 1 ≤ P n ∧ P n ≤ (sizes.map (· n)).prod) : ∃ K, ∀ n, 1 ≤ P n ∧ P n ≤ K := by
  obtain ⟨K, hK⟩ := prod_bounded sizes hs
  exact ⟨K, fun n => ⟨(hP n).1, (hP n).2.trans (hK n).2⟩⟩

end TensorEngine.Core.Trust
