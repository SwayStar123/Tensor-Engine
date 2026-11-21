import TensorEngine.Proofs.Programs.OuterRate.Program
import TensorEngine.Proofs.Programs.Rate.Fourth

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- P74 (1), only index words using each of their labels at least twice can survive centering. -/
theorem card_repeated_words_le (n p : ℕ) (hp : 0 < p) :
    (Finset.univ.filter (fun a : Fin (2 * p) → Fin n =>
      ∀ i, ∃ j, i ≠ j ∧ a i = a j)).card ≤ (2 * p) ^ (2 * p) * n ^ p := by
  sorry

/-- P74 (1), in a form uniform in the test when conditioning on a finite set of rows. -/
theorem iid_mean_even_moment {A : Type*} [MeasurableSpace A] (ν : Measure A) [IsProbabilityMeasure ν]
    {f : A → ℝ} {p n : ℕ} (hp : 0 < p) (hn : 0 < n) (hf : MemLp f (2 * p : ℕ) ν) :
    Integrable (fun x : Fin n → A => |(∑ i, f (x i)) / n - ∫ a, f a ∂ν| ^ (2 * p))
      (Measure.pi fun _ : Fin n => ν) ∧
    (∫ x : Fin n → A, |(∑ i, f (x i)) / n - ∫ a, f a ∂ν| ^ (2 * p)
      ∂(Measure.pi fun _ : Fin n => ν)) ≤
      (2 * p : ℝ) ^ (2 * p) * (∫ a, |f a - ∫ b, f b ∂ν| ^ (2 * p) ∂ν) / (n : ℝ) ^ p := by
  sorry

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

/-- P74 (1)–(3), conditioning on the distinct pinned labels leaves an iid one-slot mean. -/
theorem pinned_mean_moment (hΦ : Outer.CoordPL Φ) {q : Rows s k × Rows 1 k → ℝ}
    {L : ℝ} {b p : ℕ} (hq : Limits.PLn q L b) (hp : 0 < p) : PinnedMoment Φ q p := by
  sorry

/-- Peeling a summed row trades it for one additional pinned argument in the inner residual. -/
theorem pinned_vstat_moment_succ (hΦ : Outer.CoordPL Φ) {p : ℕ} (hp : 0 < p)
    (ih : ∀ (t : ℕ) (g : Rows t k × Rows r k → ℝ) (L : ℝ) (b : ℕ),
      Limits.PLn g L b → PinnedMoment Φ g p)
    {q : Rows s k × Rows (r + 1) k → ℝ} {L : ℝ} {b : ℕ} (hq : Limits.PLn q L b) :
    PinnedMoment Φ q p := by
  sorry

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
  sorry

end TensorEngine.Programs.OuterRate
