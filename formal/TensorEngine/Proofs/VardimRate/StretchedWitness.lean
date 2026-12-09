/- P444 §4 item 4, necessity (A Thm 1.6, B Thm T1.B2): the witnesses W1 (one MatMul of the ones vector, test `x` or
   `|x|^(pψ+1)`) and W2 (`g² = B |A 1|^(p+1)`, test `min(|x|, 1)`) deviate with probability at least
   `exp (-a n^β)` for every `a > 0` at a small enough tolerance (Mills ratio, one big jump), so under the product
   coupling the second Borel–Cantelli lemma forces `Σ exp (-a w^β) < ∞`. A subsequence with bounded `w` keeps
   `n_{c₀}` bounded, where W1 deviates by 1 with probability bounded below, so a.s. convergence also forces
   `w → ∞`. -/
import TensorEngine.Proofs.VardimRate.SlowMin
import TensorEngine.Proofs.VardimRate.StretchedSchedule

open MeasureTheory ProbabilityTheory Filter Finset
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type}

/-- One big jump: off an event of probability at most one half the other coordinates keep the i.i.d. average near
    its mean, so one coordinate above `2 n t` lifts the average by `t`. -/
theorem iid_average_big_jump {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) (hf : Measurable f) (h2 : MemLp f 2 μ) {t : ℝ} (ht : 0 < t) :
    ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      μ {x | 2 * n * t ≤ f x} / 2 ≤ (Measure.pi fun _ : Fin n => μ) {x | (∫ y, f y ∂μ) + t ≤ (∑ i, f (x i)) / n} := by
  sorry

/-- P444 W1: one forward MatMul of the ones vector inside class `c₀`; its rows are i.i.d. `N(0, 1)`. -/
def onesSpec (c₀ : C) : Spec C where
  M := 1
  source := fun _ => c₀
  target := fun _ => c₀
  mat := fun _ => 0
  tr := fun _ => false
  σ := fun _ => 1
  φ := fun _ _ _ => 1
  ψ := fun _ _ _ => 0
  momentClass := fun _ => c₀

/-- P444 W2: `g¹ = A 1`, then `g² = B |g¹|^(p+1)`, both matrices inside class `c₀`. -/
def jumpSpec (c₀ : C) (p : ℕ) : Spec C where
  M := 2
  source := fun _ => c₀
  target := fun _ => c₀
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  σ := fun _ => 1
  φ := fun k _ u => if h : 0 < k then |u ⟨0, h⟩| ^ (p + 1) else 1
  ψ := fun _ _ _ => 0
  momentClass := fun _ => c₀

theorem onesSpec_program (c₀ : C) (p : ℕ) : PLProgram (onesSpec c₀) 1 0 p ∧ (onesSpec c₀).Forward 1 := by
  sorry

theorem jumpSpec_program (c₀ : C) (p : ℕ) : PLProgram (jumpSpec c₀ p) 2 (p + 1) p ∧ (jumpSpec c₀ p).Forward 2 := by
  sorry

variable [Fintype C] [Nonempty C] [DecidableEq C]

/-- W1 with the linear test: the class average is `N(0, 1/n_{c₀})`, so for every `a > 0` some tolerance deviates
    with probability at least `exp (-a n_{c₀})` (Mills ratio). -/
theorem onesSpec_linear_lower (c₀ : C) {a : ℝ} (ha : 0 < a) :
    ∃ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, (∀ c, 0 < n c) → N ≤ n c₀ →
      ENNReal.ofReal (Real.exp (-(a * n c₀))) ≤ law (onesSpec c₀) n {W | ε ≤
        |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0) -
          (onesSpec c₀).realLimit (fun _ => 1) c₀ (fun u => u 0)|} := by
  sorry

/-- W1 with the test `|x|^q`, `q ≥ 2`: one big jump `|g_1|^q ≥ 2 n ε` deviates with probability at least
    `exp (-a n_{c₀}^(2/q))` for every `a > 0` at a small enough `ε`. -/
theorem onesSpec_power_lower (c₀ : C) {q : ℕ} (hq : 2 ≤ q) {a : ℝ} (ha : 0 < a) :
    ∃ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, (∀ c, 0 < n c) → N ≤ n c₀ →
      ENNReal.ofReal (Real.exp (-(a * (n c₀ : ℝ) ^ (2 / (q : ℝ))))) ≤ law (onesSpec c₀) n {W | ε ≤
        |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => |u 0| ^ q) -
          (onesSpec c₀).realLimit (fun _ => 1) c₀ (fun u => |u 0| ^ q)|} := by
  sorry

/-- W2: one big jump in `|g¹|^(2p+2)` raises the variance `q̂` of the rows of `g²` and so the mean of `min(|g²|, 1)`;
    for every `a > 0` some tolerance deviates with probability at least `exp (-a n_{c₀}^(1/(p+1)))`. -/
theorem jumpSpec_lower (c₀ : C) (p : ℕ) {a : ℝ} (ha : 0 < a) :
    ∃ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, (∀ c, 0 < n c) → N ≤ n c₀ →
      ENNReal.ofReal (Real.exp (-(a * (n c₀ : ℝ) ^ (1 / ((p : ℝ) + 1))))) ≤ law (jumpSpec c₀ p) n {W | ε ≤
        |empiricalAverage (jumpSpec c₀ p) n (execute (jumpSpec c₀ p) n W 2) c₀ (fun u => min |u 1| 1) -
          (jumpSpec c₀ p).realLimit (fun _ => 1) c₀ (fun u => min |u 1| 1)|} := by
  sorry

/-- P444 §4 item 4, the iff (A Thm 1.6, B Thm T1.B2 (3), T1(c)): on a ratio schedule, every forward moment-free
    program of at most `D ≥ 1` MatMuls with gates of degree `p`, under every test of degree `pψ` and every coupling,
    converges a.s. iff `Σ exp (-a w^β) < ∞` for every `a > 0`, `β` the sharp forward exponent at `D`. Necessity
    uses W1 or W2 under the product coupling. -/
theorem vardim_forward_stretched_iff (D p pψ : ℕ) (hD : 1 ≤ D) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    (∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ forwardExponent D p pψ))) ↔
      ∀ (S : Spec C) (T : ℕ), T ≤ D → ∀ L : ℝ, PLProgram S T L p → S.Forward T →
        ∀ (ψ : (Fin T → ℝ) → ℝ) (Lψ : ℝ), Limits.PseudoLipschitz ψ Lψ pψ → ∀ (c : C)
        {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ),
        (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = law S (n m)) →
        ∀ᵐ ω ∂μ, Tendsto (fun m => empiricalAverage S (n m) (execute S (n m) (W m ω) T) c ψ) atTop
          (𝓝 (S.realLimit (fun _ => 1) c ψ)) := by
  sorry

end TensorEngine.VardimReal
