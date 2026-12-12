import TensorEngine.Proofs.Programs.OuterRate.Complete
import TensorEngine.Proofs.Programs.OuterRate.Program
import TensorEngine.Proofs.StableDegree.Moments.Det

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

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

private lemma selected_row_moment (hΦ : Outer.CoordPL Φ) {g : Rows s k × Rows 1 k → ℝ}
    (hg : Continuous g) {B : ℝ} (hB : 0 ≤ B) {b : ℕ} (hb : ∀ v, |g v| ≤ B * (1 + ‖v‖) ^ b)
    (d : ℕ) : ∃ M : ℝ, 0 ≤ M ∧ ∀ {n : ℕ} (a : Fin s → Fin n) (i : Fin n),
      let Z := fun E : Rows n j => g (fun t => Φ (E (a t)), fun _ => Φ (E i))
      Integrable (fun E => |Z E| ^ d) (Limits.weightLaw n j) ∧
        (∫ E, |Z E| ^ d ∂(Limits.weightLaw n j)) ≤ M := by
  classical
  let H (z : Fin j → ℝ) := (1 + ‖Φ z‖) ^ (b * d)
  have hH : Integrable H (stdPi j) := hΦ.integrable_pow _
  refine ⟨B ^ d * ((s + 1 : ℕ) * ∫ z, H z ∂(stdPi j)), ?_, ?_⟩
  · have : 0 ≤ ∫ z, H z ∂(stdPi j) := integral_nonneg fun z => by
      dsimp [H]
      positivity
    positivity
  intro n a i
  let Z (E : Rows n j) := g (fun t => Φ (E (a t)), fun _ => Φ (E i))
  let idx : Fin (s + 1) → Fin n := Fin.cons i a
  have hrow (t : Fin (s + 1)) : Integrable (fun E : Rows n j => H (E (idx t))) (Limits.weightLaw n j) :=
    integrable_comp_eval (μ := fun _ : Fin n => stdPi j) (i := idx t) hH
  have hmajor : Integrable (fun E : Rows n j => B ^ d * ∑ t, H (E (idx t))) (Limits.weightLaw n j) :=
    (integrable_finsetSum _ fun t _ => hrow t).const_mul _
  -- Charge the polynomial weight to the largest selected row, including repeated labels.
  have hle (E : Rows n j) : |Z E| ^ d ≤ B ^ d * ∑ t, H (E (idx t)) := by
    obtain ⟨m, -, hm⟩ := Finset.exists_max_image Finset.univ
      (fun t : Fin (s + 1) => ‖Φ (E (idx t))‖) Finset.univ_nonempty
    set R := ‖Φ (E (idx m))‖
    have hR : 0 ≤ R := norm_nonneg _
    have hparams : ‖(fun t => Φ (E (a t)), fun _ : Fin 1 => Φ (E i))‖ ≤ R := by
      rw [Prod.norm_def]
      apply max_le
      · exact (pi_norm_le_iff_of_nonneg hR).mpr fun t => by simpa [idx] using hm t.succ (Finset.mem_univ _)
      · exact (pi_norm_le_iff_of_nonneg hR).mpr fun _ => by simpa [idx] using hm 0 (Finset.mem_univ _)
    calc
      |Z E| ^ d ≤ (B * (1 + R) ^ b) ^ d := by
        apply pow_le_pow_left₀ (abs_nonneg _)
        exact (hb _).trans (mul_le_mul_of_nonneg_left
          (pow_le_pow_left₀ (by positivity) (by linarith only [hparams]) b) hB)
      _ = B ^ d * H (E (idx m)) := by simp only [mul_pow, H, R, pow_mul]
      _ ≤ _ := mul_le_mul_of_nonneg_left
        (Finset.single_le_sum (f := fun t => H (E (idx t))) (fun t _ => by
          dsimp [H]
          positivity)
          (Finset.mem_univ m)) (pow_nonneg hB _)
  have hcont : Continuous Z :=
    hg.comp ((continuous_pi fun t => hΦ.continuous.comp (continuous_apply (a t))).prodMk
      (continuous_pi fun _ => hΦ.continuous.comp (continuous_apply i)))
  have hI : Integrable (fun E => |Z E| ^ d) (Limits.weightLaw n j) :=
    hmajor.mono' (hcont.abs.pow d).aestronglyMeasurable (ae_of_all _ fun E => by
      rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg (Z E)) d)]
      exact hle E)
  refine ⟨hI, (integral_mono hI hmajor hle).trans_eq ?_⟩
  rw [integral_const_mul, integral_finsetSum _ fun t _ => hrow t]
  have he (t : Fin (s + 1)) : (∫ E : Rows n j, H (E (idx t)) ∂(Limits.weightLaw n j)) =
      ∫ z, H z ∂(stdPi j) := integral_comp_eval (μ := fun _ : Fin n => stdPi j) (i := idx t) hH.aestronglyMeasurable
  simp only [he, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- P74 (1)–(3), conditioning on the distinct pinned labels leaves an iid one-slot mean. -/
theorem pinned_mean_moment (hΦ : Outer.CoordPL Φ) {q : Rows s k × Rows 1 k → ℝ}
    {L : ℝ} {b p : ℕ} (hq : Limits.PLn q L b) (hp : 0 < p) : PinnedMoment Φ q p := by
  classical
  let F (u : Rows s k) := Outer.vlim Φ 1 (fun w => q (u, w))
  obtain ⟨L', hF⟩ := Outer.vlim_pl hΦ 1 hq
  change Limits.PLn F L' b at hF
  let g (v : Rows s k × Rows 1 k) := q v - F v.1
  have hg : Continuous g := hq.continuous.sub (hF.continuous.comp continuous_fst)
  let B := (|q 0| + |L|) + (|F 0| + |L'|)
  have hB : 0 ≤ B := by
    dsimp [B]
    positivity
  -- The integrated kernel has the same growth degree as the original one.
  have hbound (v : Rows s k × Rows 1 k) : |g v| ≤ B * (1 + ‖v‖) ^ (b + 1) := by
    have hf : ‖v.1‖ ≤ ‖v‖ := by
      rw [Prod.norm_def]
      exact le_max_left _ _
    calc
      |g v| ≤ |q v| + |F v.1| := abs_sub _ _
      _ ≤ (|q 0| + |L|) * (1 + ‖v‖) ^ (b + 1) +
          (|F 0| + |L'|) * (1 + ‖v.1‖) ^ (b + 1) := add_le_add (hq.growth _) (hF.growth _)
      _ ≤ (|q 0| + |L|) * (1 + ‖v‖) ^ (b + 1) +
          (|F 0| + |L'|) * (1 + ‖v‖) ^ (b + 1) := add_le_add le_rfl
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith only [hf]) _) (by positivity))
      _ = B * (1 + ‖v‖) ^ (b + 1) := (add_mul _ _ _).symm
  obtain ⟨M, hM, hmoment⟩ := selected_row_moment hΦ hg hB hbound (2 * p)
  let W := fun (z : Fin j → ℝ) (_ : Fin 1) => Φ z
  have hW : Continuous W := continuous_pi fun _ => hΦ.continuous
  have hwI : Integrable (fun z => (1 + ‖W z‖) ^ (b + 1)) (stdPi j) := by
    simpa only [W, pi_norm_const] using hΦ.integrable_pow (b + 1)
  have hone (v : Fin k → ℝ) : Fin.cons v (Fin.elim0 : Rows 0 k) = fun _ : Fin 1 => v := by
    funext t
    exact Fin.cases rfl (fun l => l.elim0) t
  let G (u : Rows s j) (z : Fin j → ℝ) := g (fun t => Φ (u t), W z)
  have hcenter (u : Rows s j) : (∫ z, G u z ∂(stdPi j)) = 0 := by
    let v := fun t => Φ (u t)
    change (∫ z, q (v, W z) - F v ∂(stdPi j)) = 0
    rw [integral_sub (hq.integrable_kernel hW.aestronglyMeasurable hwI v) (integrable_const _)]
    simp [F, Outer.vlim, hone, W]
  refine ⟨((s + p) ^ (2 * p) : ℕ) * M, ?_⟩
  intro n hn a
  let X (i : Fin n) (E : Rows n j) := G (fun t => E (a t)) (E i)
  have hX (i : Fin n) : Continuous (X i) :=
    hg.comp ((continuous_pi fun t => hΦ.continuous.comp (continuous_apply (a t))).prodMk
      (hW.comp (continuous_apply i)))
  have hr := Rate.mean_moment_of_sections (stdPi j) hn hp a G hcenter hM
    (fun i => (hX i).aestronglyMeasurable) (fun i => (hmoment a i).1) (fun i => (hmoment a i).2)
  -- At order one, peeling the V-statistic exposes exactly the centered sum.
  have he (E : Rows n j) : pinnedResidual Φ q a E = (∑ i, X i E) / n := by
    simp only [pinnedResidual, Outer.vstat_succ, Outer.vstat_zero, hone, X, G, g, F, W,
      Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [show (n : ℝ) ≠ 0 by exact_mod_cast hn.ne'] <;> ring
  -- Express the residual under the product row law used by the section estimate.
  simp only [he, X, weightLaw_eq_pi]
  exact hr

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
    -- Apply Jensen to the first summand, carrying the one-slot moment through the bound.
    exact (pow_le_pow_left₀ (abs_nonneg _) (abs_add_le _ _) _).trans
      ((add_pow_le (abs_nonneg _) (abs_nonneg _) (2 * p)).trans
        (mul_le_mul_of_nonneg_left (add_le_add (havg E) le_rfl) hK))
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
theorem iid_anchored_vstat_rate {I : TailIdeal} (hΦ : Outer.CoordPL Φ)
    {q : (Fin k → ℝ) × Rows r k → ℝ} {L : ℝ} {b : ℕ} (hq : Limits.PLn q L b) :
    RootRate I (fun n => Limits.weightLaw n j) fun _ E => Real.sqrt (Stab.ms fun i =>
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
  change RootRate I (fun n => Limits.weightLaw n j) fun _ E => Real.sqrt (Stab.ms (R E))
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
