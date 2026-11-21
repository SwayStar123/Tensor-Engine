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
    exact (pow_le_pow_left₀ (abs_nonneg _) (abs_add_le _ _) _).trans
      ((add_pow_le (abs_nonneg _) (abs_nonneg _) (2 * p)).trans
        (mul_le_mul_of_nonneg_left (add_le_add_right (havg E) _) hK))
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
  sorry

end TensorEngine.Programs.OuterRate
