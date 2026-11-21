import TensorEngine.Proofs.Programs.OuterRate.Program
import TensorEngine.Proofs.Programs.Rate.Fourth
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
    _ = ∑ _b ∈ Finset.univ.image a, 2 := by rw [Finset.sum_const, nsmul_eq_mul]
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
